# 2026-12-05 低秩分解空間分析(使用者要求「幫我試試看」;描述性、只看權重、不重訓、CPU)
#
# 問題: 瘦身解碼器 U-Net(正式部署版 r34_imagenet_aug_slimhalf,種子 0,五折)能不能用低秩分解壓縮?
#       和現在的加速器候選(INT8 + 1:4,權重 / 乘加減為 1/4;保守選項 2:4 減為 1/2)比,低秩要留多少能量?
# 設計(事先定,跑之前寫好):
#   - 每個 Conv2d 權重攤平成 (Cout, Cin·k·k),算奇異值。分解方式 = k×k 卷積 Cin→r 接 1×1 卷積 r→Cout,
#     乘加比 = r·(Cin·k² + Cout) / (Cout·Cin·k²)。
#   - 每層的乘加次數用 512×512 假輸入的 forward hook 算(與影像內容無關)。
#   - 報告: (a) 每層保留 90 / 95 / 99% 能量需要的秩與對應乘加比;
#           (b) 乘加比 = 1/2(對應 2:4)與 1/4(對應 1:4)時每層保留的能量(Frobenius 相對誤差 = sqrt(1 − 能量));
#           (c) 全模型以乘加加權的結果,編碼器 / 解碼器分開。
#   - 跳過 3 通道的 stem(和 sparse24.py 的剪枝範圍一致)。
#   - 判讀(事先定): 乘加加權後,乘加比 1/2 時保留能量 < 95% 的乘加佔多數 → 視為「低秩空間有限」,
#     不再做需要重訓的低秩實驗;否則再提一個重訓 + CV 的實驗(判準另定)。
#   - 參考: 同一層 2:4 剪枝(每 4 個輸入通道留絕對值最大的 2 個)的 Frobenius 相對誤差,一起列出
#     (只是權重層級的對照;2:4 / 1:4 實際是 QAT 微調過的,這裡用的是 dense 權重直接剪)。
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn

from stage2.kfold_unet_variants import CONFIGS as VARIANTS, build_model

TAG = "r34_imagenet_aug_slimhalf"
WDIR = "compare_results/kfold_pano_mf_559/weights"
OUT = "compare_results/kfold_pano_mf_559/lowrank"


def load(fold):
    cfg = dict(VARIANTS[TAG])
    cfg["pretrained"] = False
    model = build_model(cfg)
    sd = torch.load(f"{WDIR}/{TAG}_fold{fold}.pth", map_location="cpu")
    if "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd)
    return model.eval()


def conv_macs(model, size=512):
    macs = {}
    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            def hook(mod, inp, out, name=name):
                k = mod.kernel_size[0] * mod.kernel_size[1]
                macs[name] = out.shape[2] * out.shape[3] * mod.out_channels * (mod.in_channels // mod.groups) * k
            hooks.append(m.register_forward_hook(hook))
    with torch.no_grad():
        model(torch.zeros(1, 1, size, size))
    for h in hooks:
        h.remove()
    return macs


def nm_error(w2d_full, cin, keep):
    # w: (Cout, Cin, kh, kw) → 沿輸入通道每 4 個留 keep 個絕對值最大的
    w = w2d_full
    co, ci, kh, kw = w.shape
    g = w.permute(0, 2, 3, 1).reshape(-1, ci // 4, 4)
    idx = g.abs().argsort(dim=-1, descending=True)[..., keep:]
    pruned = g.clone().scatter_(-1, idx, 0.0)
    return float((g - pruned).norm() / g.norm())


def analyze(model):
    macs = conv_macs(model)
    rows = []
    for name, m in model.named_modules():
        if not isinstance(m, nn.Conv2d) or m.in_channels == 3:
            continue
        w = m.weight.detach().double()
        co, ci, kh, kw = w.shape
        k2 = kh * kw
        s = torch.linalg.svdvals(w.reshape(co, ci * k2)).numpy()
        e = np.cumsum(s ** 2) / np.sum(s ** 2)
        full_rank = len(s)

        def rank_for(th):
            return int(np.searchsorted(e, th) + 1)

        def ratio(r):
            return r * (ci * k2 + co) / (co * ci * k2)

        def energy_at(target):
            # 乘加比 ≤ target 的最大秩
            r = int(np.floor(target * co * ci * k2 / (ci * k2 + co)))
            r = min(r, full_rank)
            return (float(e[r - 1]) if r >= 1 else 0.0), r

        row = dict(layer=name, part="encoder" if name.startswith(("layers", "stem")) else "decoder",
                   cout=co, cin=ci, k=kh, macs=macs[name], full_rank=full_rank,
                   breakeven_rank=co * ci * k2 / (ci * k2 + co))
        for th in (0.90, 0.95, 0.99):
            r = rank_for(th)
            row[f"rank{int(th*100)}"] = r
            row[f"ratio{int(th*100)}"] = min(ratio(r), 1.0) if r < full_rank else 1.0
        for tgt, lab in ((0.5, "half"), (0.25, "quarter")):
            en, r = energy_at(tgt)
            row[f"energy_{lab}"] = en
            row[f"rank_{lab}"] = r
            row[f"relerr_lr_{lab}"] = float(np.sqrt(max(0.0, 1 - en)))
        if ci % 4 == 0:
            row["relerr_24"] = nm_error(w, ci, 2)
            row["relerr_14"] = nm_error(w, ci, 1)
        else:
            row["relerr_24"] = row["relerr_14"] = float("nan")
        rows.append(row)
    return rows


def summarize(rows, part=None):
    rs = [r for r in rows if part is None or r["part"] == part]
    tot = sum(r["macs"] for r in rs)
    out = dict(part=part or "all", macs_G=tot / 1e9)
    for th in (90, 95, 99):
        # 每層取 min(低秩, dense) 後的總乘加比
        out[f"mac_ratio{th}"] = sum(r["macs"] * r[f"ratio{th}"] for r in rs) / tot
    for lab in ("half", "quarter"):
        out[f"energy_{lab}_wavg"] = sum(r["macs"] * r[f"energy_{lab}"] for r in rs) / tot
        out[f"frac_macs_energy_{lab}_lt95"] = sum(r["macs"] for r in rs if r[f"energy_{lab}"] < 0.95) / tot
        out[f"relerr_lr_{lab}_wavg"] = sum(r["macs"] * r[f"relerr_lr_{lab}"] for r in rs) / tot
    ok = [r for r in rs if not np.isnan(r["relerr_24"])]
    t2 = sum(r["macs"] for r in ok)
    out["relerr_24_wavg"] = sum(r["macs"] * r["relerr_24"] for r in ok) / t2
    out["relerr_14_wavg"] = sum(r["macs"] * r["relerr_14"] for r in ok) / t2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(8)
    summ = []
    for f in args.folds:
        rows = analyze(load(f))
        with open(f"{OUT}/layers_{TAG}_fold{f}.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        for part in (None, "encoder", "decoder"):
            s = summarize(rows, part)
            s["fold"] = f
            summ.append(s)
    keys = ["fold"] + [k for k in summ[0] if k != "fold"]
    with open(f"{OUT}/summary_{TAG}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(summ)
    np.set_printoptions(precision=3)
    for part in ("all", "encoder", "decoder"):
        ss = [s for s in summ if s["part"] == part]
        print(f"== {part}  ({ss[0]['macs_G']:.2f} GMAC, 不含 stem)")
        for k in keys[2:]:
            if k == "macs_G":
                continue
            v = np.array([s[k] for s in ss])
            print(f"  {k:28s} mean {v.mean():.3f}  [{v.min():.3f}, {v.max():.3f}]")
    # fold0 逐層(乘加最大的 12 層)
    rows = list(csv.DictReader(open(f"{OUT}/layers_{TAG}_fold0.csv")))
    rows.sort(key=lambda r: -float(r["macs"]))
    print("== fold0 乘加最大的 12 層: layer cout cin k MMAC rank95/full ratio95 E@1/2 E@1/4 err_lr1/2 err_2:4 err_lr1/4 err_1:4")
    for r in rows[:12]:
        print(f"  {r['layer']:28s} {r['cout']:>4} {r['cin']:>4} {r['k']} {float(r['macs'])/1e6:8.1f} "
              f"{r['rank95']:>4}/{r['full_rank']:<4} {float(r['ratio95']):.2f} {float(r['energy_half']):.3f} "
              f"{float(r['energy_quarter']):.3f} {float(r['relerr_lr_half']):.3f} {float(r['relerr_24']):.3f} "
              f"{float(r['relerr_lr_quarter']):.3f} {float(r['relerr_14']):.3f}")
    print("LOWRANK_EXIT=0")


if __name__ == "__main__":
    main()
