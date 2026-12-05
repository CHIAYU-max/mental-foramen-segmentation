"""2026-12-01 準確率門檻下的硬體成本: 各候選模型 × 執行策略 × 數值格式(CPU,分析;使用者要求)

問題: 架構變大不會更準,那在「準確率不輸」的前提下,哪個組合的硬體成本最低?
硬體成本: accel_deploy 的 tracked 規則(逐層追蹤 skip / residual)+ v2 切塊(Timeloop 核對後修正),64×64 陣列、SRAM 1 MB、
          500 MHz,DRAM 12.8 與 4 GB/s;每個 ROI 的延遲、能耗、DRAM 流量 = 單一模型 × 平均跑的模型數。樂觀上限、不含面積。
準確率: policy_pareto.csv(11/14,測試集 137 ROI,FP32,5 種子,對 R34/512 串接式的配對差與 95% CI);
        R18/384 沒有串接式資料,用 10/27 compute curve(3 種子,測試多數決)另列,標「來源不同」。
「準確率不輸」(探索性,只用測試集): 命中差的 95% CI 下界 ≥ −1 點 且 mf Dice 差的 95% CI 下界 ≥ −0.01。
數值格式的準確率驗證狀態另外標(只有主模型做過 2:4 / 1:4 + INT8 的五種子 CV;瘦身解碼器只驗證過 INT8 PTQ)。
輸出: compare_results/roofline/hw_candidates/summary.md、candidates.csv
"""
import csv

import hardware.accel_deploy as AD
from hardware.accel_explore import ROOT
from hardware.accel_lowbit import dram_traffic_lb2
from hardware.skip_traffic import trace

OUT = ROOT / "compare_results" / "roofline" / "hw_candidates"
ARCH = {"r34": ("r34_imagenet_aug", "R34/512 主模型"), "slim": ("r34_imagenet_aug_slimhalf", "R34/512 瘦身解碼器"),
        "r384": ("r34_imagenet_aug_384", "R34/384"), "r18_384": ("r18_imagenet_aug_384", "R18/384")}
FORMATS = [("INT8", 8, 8, 0), ("INT8 2:4", 8, 8, 2), ("INT8 1:4", 8, 8, 1)]
VERIFIED = {("r34", "INT8"): "PTQ 5 種子", ("r34", "INT8 2:4"): "QAT 5 種子 CV", ("r34", "INT8 1:4"): "QAT 5 種子 CV",
            ("slim", "INT8"): "PTQ 5 種子(正式部署)"}
POLICY = {"single": "單一模型", "c2→5": "串接式(先 2 個,有分歧補到 5 個)", "full5": "五折全跑"}


def main():
    AD.TILING = dram_traffic_lb2
    OUT.mkdir(parents=True, exist_ok=True)
    acc = {r["policy"]: r for r in csv.DictReader(open(ROOT / "compare_results/kfold_pano_mf_559/policy_pareto.csv", newline=""))}
    rows = []
    for key, (cfg, label) in ARCH.items():
        layers, lives = trace(cfg)
        gmac = sum(l["mac"] for l in layers) / 1e9
        for pol in POLICY:
            a = acc.get(f"{key} {pol}")
            runs = float(a["gmac"]) / gmac if a else {"single": 1.0, "full5": 5.0}.get(pol)
            if runs is None:
                continue
            for fmt, wb, ab, sp in FORMATS:
                hw = {bw: AD.plan_tracked(layers, lives, 64, 1024, bw, wb, ab, sp) for bw in (12.8, 4.0)}
                r = {"arch": label, "policy": POLICY[pol], "format": fmt, "gmac_model": round(gmac, 2), "models_per_roi": round(runs, 2),
                     "ms_12.8": hw[12.8]["latency_ms"] * runs, "ms_4": hw[4.0]["latency_ms"] * runs,
                     "mj_12.8": (hw[12.8]["e_mac_mj"] + hw[12.8]["e_sram_mj"] + hw[12.8]["e_dram_mj"]) * runs,
                     "dram_mb_12.8": hw[12.8]["traffic_mb"] * runs, "verified": VERIFIED.get((key, fmt), "未驗證")}
                if a:
                    r.update(hit=float(a["mf_hit_1R"]), hit_d=float(a["mf_hit_1R_diff"]), hit_lo=float(a["mf_hit_1R_lo"]),
                             dice=float(a["mf_dice"]), dice_d=float(a["mf_dice_diff"]), dice_lo=float(a["mf_dice_lo"]))
                    r["non_inferior"] = r["hit_lo"] >= -0.01 and r["dice_lo"] >= -0.01
                rows.append(r)
    with open(OUT / "candidates.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    base = next(r for r in rows if r["arch"] == "R34/512 主模型" and r["policy"] == POLICY["c2→5"] and r["format"] == "INT8")
    L = ["# 準確率門檻下的硬體成本(hw_candidates.py)\n",
         "硬體: 64×64、SRAM 1 MB、500 MHz、tracked + v2 切塊,每個 ROI(× 平均模型數);樂觀上限、不含面積。",
         "準確率: 測試集 137 ROI、FP32、5 種子,對「R34/512 主模型 串接式」的差 [95% CI](policy_pareto.csv)。",
         "不輸 = 命中差 CI 下界 ≥ −1 點 且 mf Dice 差 CI 下界 ≥ −0.01(探索性,只用測試集)。能耗相對 = 對 R34/512 串接式 INT8。\n",
         "| 架構 | 策略 | 模型數 / ROI | 命中 | 命中差 [下界] | mf Dice 差 [下界] | 不輸 | 格式 | 準確率驗證 | ms @12.8 | ms @4 | 能耗相對 | DRAM MB |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(rows, key=lambda r: r["mj_12.8"]):
        if "hit" in r:
            accs = (f"{100 * r['hit']:.1f}% | {100 * r['hit_d']:+.1f} [{100 * r['hit_lo']:+.1f}] | {r['dice_d']:+.3f} [{r['dice_lo']:+.3f}] | "
                    f"{'是' if r['non_inferior'] else '否'}")
        else:
            accs = "— | — | — | —"
        L.append(f"| {r['arch']} | {r['policy']} | {r['models_per_roi']:.2f} | {accs} | {r['format']} | {r['verified']} | "
                 f"{r['ms_12.8']:.1f} | {r['ms_4']:.1f} | {r['mj_12.8'] / base['mj_12.8']:.2f} | {r['dram_mb_12.8']:.0f} |")
    L.append("\n- R18/384 沒有串接式的測試資料;10/27 compute curve(3 種子): CV 命中和 R34/512 相同,測試多數決少約 2–3 點,所以不列為「不輸」。")
    L.append("- 未驗證的格式(瘦身解碼器、R34/384、R18/384 的 2:4 / 1:4)只有硬體成本,準確率要另外做 QAT 確認。")
    text = "\n".join(L)
    (OUT / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
