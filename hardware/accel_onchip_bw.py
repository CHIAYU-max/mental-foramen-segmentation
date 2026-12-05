"""On-chip activation read bandwidth as a cycle limit in the deployed accelerator model (2026-11-27, CPU).

accel_deploy.evaluate_tracked charges N:M sparsity for reading 4/N times the activations from the global buffer
(the `onchip` energy term), but its per-tile cycles are only M + 3 * array - 2: it assumes the buffer can deliver
those reads at any rate. Sparseloop's GlobalBuffer in timeloop_check.py has no bandwidth limit either, so the
2:4 cycle ratio of 0.500 that matched there does not test it. SST (Taka et al., FPGA 2025) gives each 2:4
processing element four activation banks for this reason, and measures AMD AIE-ML's hardware 2:4 at only 13% faster
because of load / store bandwidth.

This script repeats accel_deploy's tracked rule with the v2 tiling and adds one limit: the global buffer reads at
most B bytes of activations per cycle, so a tile takes max(M + 3a - 2, ceil(M * r * (4/N) * fa / B)) cycles.
B is given as a multiple of the dense need (r rows x 1 activation x fa bytes per cycle): 1x = one bank sized for
dense, 2x, 4x, and unlimited (which must reproduce accel_deploy --tiling v2). Weight loads and output writes are not
limited (as before). Everything else, including the assumptions of accel_lowbit, is unchanged.

Prediction written in EXPERIMENTS.md before the run: with B = 1x, INT8 2:4 at 12.8 GB/s is no more than 5% faster
than dense INT8; with B = 2x it is within 5% of the unlimited result.
Outputs: compare_results/roofline/accel_onchip_bw/(sweep.csv, summary.md).
"""
import csv
import math

from hardware.accel_deploy import POLICIES
from hardware.accel_explore import E_DRAM, ROOT, e_sram
from hardware.accel_lowbit import CONFIGS, MHZ, dram_traffic_lb2, factors
from hardware.skip_traffic import trace

OUT = ROOT / "compare_results" / "roofline" / "accel_onchip_bw"
ARRAY, SRAM_KB = 64, 1024
BW_GBS = [12.8, 4.0]
MULTS = [1.0, 2.0, 4.0, math.inf]


def evaluate(layers, lives, kept, array, sram_kb, bw, w_bits, a_bits, sparse, mult):
    fw, fa = factors(w_bits, a_bits, sparse)
    sram = sram_kb * 1024
    held = [0.0] * len(layers)
    for lv in lives:
        if lv["name"] in kept:
            for j in lv["layers"]:
                held[j] += lv["bytes"] * fa
    cycles = traffic_total = latency = mac_done = onchip = 0.0
    act_bound_layers = 0
    for i, l in enumerate(layers):
        avail = sram - held[i]
        if avail <= 0:
            return None
        k = math.ceil(l["K"] * sparse / 4) if sparse else l["K"]
        tiles = math.ceil(k / array) * math.ceil(l["N"] / array)
        r, c = min(array, k), min(array, l["N"])
        act_bytes = l["M"] * r * (4 / sparse if sparse else 1) * fa
        per_tile = l["M"] + 3 * array - 2
        if mult != math.inf:
            limit = math.ceil(act_bytes / (mult * r * fa))
            if limit > per_tile:
                act_bound_layers += 1
            per_tile = max(per_tile, limit)
        cyc = tiles * per_tile - 1
        wslot = (w_bits + 2) / 8 if sparse else w_bits / 8
        onchip += tiles * (r * c * wslot + act_bytes + l["M"] * c * 6)
        traffic = dram_traffic_lb2(l, avail, fw, fa)
        if traffic == math.inf:
            return None
        nxt = layers[i + 1] if i + 1 < len(layers) else None
        if (nxt and nxt["in_hw"] == l["out_hw"] and l["act_out"] <= nxt["act_in"]
                and (l["act_out"] + nxt["act_out"]) * fa + nxt["weights"] * fw <= sram - max(held[i], held[i + 1])):
            traffic -= 2 * l["act_out"] * fa
        latency += max(cyc / (MHZ * 1e6), traffic / (bw * 1e9))
        cycles += cyc
        traffic_total += traffic
        mac_done += l["mac"] * sparse / 4 if sparse else l["mac"]
    spill = sum(2 * lv["bytes"] * fa for lv in lives if lv["name"] not in kept)
    traffic_total += spill
    latency += spill / (bw * 1e9)
    e_mac = 0.2e-12 * w_bits * a_bits / 64 + 0.1e-12
    return {"utilization": mac_done / (cycles * array * array), "traffic_mb": traffic_total / 1e6,
            "latency_ms": latency * 1e3, "energy_mj": (mac_done * e_mac + onchip * e_sram(sram_kb)
                                                      + traffic_total * E_DRAM) * 1e3,
            "act_bound_layers": act_bound_layers}


def plan(layers, lives, *args):
    """Same greedy rule as accel_deploy.plan_tracked (smallest-first, kept only if it lowers DRAM traffic)."""
    kept = set()
    best = evaluate(layers, lives, kept, *args)
    for lv in sorted(lives, key=lambda lv: lv["bytes"]):
        r = evaluate(layers, lives, kept | {lv["name"]}, *args)
        if r and (best is None or r["traffic_mb"] < best["traffic_mb"]):
            kept.add(lv["name"])
            best = r
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    policy, cfg, runs = next(p for p in POLICIES if p[0] == "slim deployed cascade")
    layers, lives = trace(cfg)
    # check: unlimited bandwidth reproduces accel_deploy --tiling v2 (tracked rule)
    ref = {}
    with open(ROOT / "compare_results" / "roofline" / "accel_deploy" / "v2" / "sweep.csv") as f:
        for row in csv.DictReader(f):
            if (row["policy"], row["rule"], row["array"], row["sram_kb"]) == (policy, "tracked", str(ARRAY), str(SRAM_KB)):
                ref[(row["config"], float(row["bw_gbs"]))] = float(row["latency_ms"])
    rows = []
    for label, wb, ab, sp in CONFIGS:
        for bw in BW_GBS:
            for mult in MULTS:
                s = plan(layers, lives, ARRAY, SRAM_KB, bw, wb, ab, sp, mult)
                lat = s["latency_ms"] * runs
                if mult == math.inf:
                    assert math.isclose(lat, ref[(label, bw)], abs_tol=0.01), (label, bw, lat, ref[(label, bw)])
                rows.append({"config": label, "bw_gbs": bw, "act_read_mult": "inf" if mult == math.inf else mult,
                             "latency_ms": round(lat, 3), "energy_mj": round(s["energy_mj"] * runs, 3),
                             "utilization": round(s["utilization"], 4), "act_bound_layers": s["act_bound_layers"],
                             "n_layers": len(layers)})
    print("unlimited bandwidth reproduces accel_deploy --tiling v2")
    with open(OUT / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def lat(label, bw, mult):
        return next(r["latency_ms"] for r in rows if (r["config"], r["bw_gbs"], r["act_read_mult"]) == (label, bw, mult))

    lines = ["# 晶片上輸入讀取頻寬對 N:M 加速的影響（部署版本、64×64、SRAM 1 MB、v2 切塊、tracked）", "",
             f"由 `accel_onchip_bw.py` 產生；{MHZ} MHz、每個 ROI（× {runs} 個模型）。B = 全域 buffer 每週期能讀的輸入 bytes，"
             "以 dense 需要量（r 列 × 1 個輸入）的倍數表示；∞ = 原本的 accel_deploy（已核對相同）。權重載入與輸出寫回不設限。", ""]
    for bw in BW_GBS:
        lines += [f"## DRAM {bw} GB/s", "",
                  "| 設定 | B = 1× ms | 2× ms | 4× ms | ∞ ms | 1× 時受輸入頻寬限制的層 | 1× 對 dense INT8 加速 | ∞ 對 dense INT8 加速 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        d = lat("INT8", bw, 1.0)
        for label, *_ in CONFIGS:
            r1 = next(r for r in rows if (r["config"], r["bw_gbs"], r["act_read_mult"]) == (label, bw, 1.0))
            lines.append(f"| {label} | {lat(label, bw, 1.0):.1f} | {lat(label, bw, 2.0):.1f} | {lat(label, bw, 4.0):.1f} | "
                         f"{lat(label, bw, 'inf'):.1f} | {r1['act_bound_layers']} / {r1['n_layers']} | "
                         f"{d / lat(label, bw, 1.0):.2f}× | {lat('INT8', bw, 'inf') / lat(label, bw, 'inf'):.2f}× |")
        lines.append("")
    s1 = lat("INT8", 12.8, 1.0) / lat("INT8 2:4", 12.8, 1.0)
    s2 = abs(lat("INT8 2:4", 12.8, 2.0) / lat("INT8 2:4", 12.8, "inf") - 1)
    lines += ["## 預先寫下的預測", "",
              f"- B = 1× 時 INT8 2:4 比 dense INT8 最多快 5%（12.8 GB/s）：實際 {s1:.2f}× → {'成立' if s1 <= 1.05 else '不成立'}",
              f"- B = 2× 時 INT8 2:4 和不設限的差距在 5% 以內（12.8 GB/s）：實際差 {s2 * 100:.1f}% → {'成立' if s2 <= 0.05 else '不成立'}", ""]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
