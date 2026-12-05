import argparse
import csv
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

from stage2.compare_yolo_unet import NAMES
from stage2.kfold_unet_variants import fold_paths, predict_masks
from stage2.kfold_yolo_unet import load_samples
from stage2.mf_postproc import largest, mf_metrics
from analysis.paper_metrics import pixel_metrics
from stage2.predict_unet import DEVICE
from hardware.qat_fx import OUT, PANO, SIZE
from hardware.qat_int4 import load_fp32

warnings.filterwarnings("ignore")
# 逐層 N:M 稀疏敏感度(2026-11-21,伺服器 GPU,使用者要求;見 EXPERIMENTS.md 待辦「逐層 N:M 稀疏敏感度」,借鑑 ELSA)。
#   起點: sp24d_ft_fold<k>.pth(45 層 2:4、head.1 與 stem dense,種子 0,已微調),FP32。
#   每次只把一層從 2:4 改成 1:4(每組 4 個只留絕對值最大的 1 個),其餘不變,不微調(ELSA 也不微調)。
#   評估: 只用 CV(各折 val),與 val_dice 相同的 predict_masks 路徑;mf 先取最大連通區塊(lcc)再算命中(mf_hit_1R)與 Dice。
#   每層的 MAC 用 forward hook 在 SIZE 輸入上算;改成 1:4 省下的有效 MAC = dense MAC / 4。
#   事先定的「耐受層」: 單獨改 1:4 時 CV 命中掉不超過 0.5 點且 mf Dice 掉不超過 0.005;之後把所有耐受層一起改 1:4 再評一次。
#   這是加速器設計空間的輸入,不是部署設定;測試集不看。


def conv_macs(model):
    macs = {}
    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            def hook(mod, inp, out, name=name):
                o, i, kh, kw = mod.weight.shape
                macs[name] = out.shape[2] * out.shape[3] * o * (i // mod.groups) * kh * kw
            hooks.append(m.register_forward_hook(hook))
    with torch.no_grad():
        model(torch.zeros(1, 1, *SIZE, device=DEVICE))
    for h in hooks:
        h.remove()
    return macs


def sparse_layers(model):
    out = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d) and m.in_channels % 4 == 0 and m.groups == 1:
            g = m.weight.data.permute(0, 2, 3, 1).reshape(-1, 4)
            nz = (g != 0).sum(1)
            if (nz <= 2).all() and (nz == 2).float().mean() > 0.5:
                out.append(name)
    return out


def to_14(weight):
    o, i, kh, kw = weight.shape
    g = weight.permute(0, 2, 3, 1).reshape(-1, 4)
    idx = g.abs().argmax(1, keepdim=True)
    mask = torch.zeros_like(g).scatter_(1, idx, 1.0)
    return (g * mask).reshape(o, kh, kw, i).permute(0, 3, 1, 2).contiguous()


def evaluate(model, samples):
    model.eval()
    hits, mf_d, ian_d = [], [], []
    with torch.inference_mode():
        for _, image, gt in samples:
            masks = predict_masks(model, image, SIZE)
            row = mf_metrics(largest(masks["mf"]), gt["mf"])
            mf_d.append(row["mf_dice"])
            if "mf_hit_1R" in row:
                hits.append(row["mf_hit_1R"])
            ian_d.append(pixel_metrics(masks["ian"], gt["ian"])["dice"])
    return np.array(hits), np.array(mf_d), np.array(ian_d)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", default=str(OUT / "nm_sensitivity"))
    args = parser.parse_args()
    from pathlib import Path
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    models, samples = {}, {}
    for fold in args.folds:
        m = load_fp32(0, fold).to(DEVICE)
        m.load_state_dict(torch.load(OUT / "models" / f"sp24d_ft_fold{fold}.pth", map_location=DEVICE))
        models[fold] = m.eval()
        samples[fold] = load_samples(fold_paths(fold, "val", PANO))
    names = sparse_layers(models[args.folds[0]])
    macs = conv_macs(models[args.folds[0]])
    total_dense = sum(macs.values())
    print(f"2:4 層 {len(names)} 個;dense MAC 合計 {total_dense / 1e9:.2f} G", flush=True)

    def run(changed):
        per = []
        for fold in args.folds:
            m = models[fold]
            saved = {}
            mods = dict(m.named_modules())
            for n in changed:
                saved[n] = mods[n].weight.data.clone()
                mods[n].weight.data = to_14(mods[n].weight.data)
            per.append(evaluate(m, samples[fold]))
            for n, w in saved.items():
                mods[n].weight.data = w
        hits = np.concatenate([p[0] for p in per])
        mfd = np.concatenate([p[1] for p in per])
        iand = np.concatenate([p[2] for p in per])
        return hits, mfd, iand

    base = run([])
    print(f"基準(全部 2:4): CV 命中 {base[0].mean():.2%}(n={len(base[0])}),mf Dice {base[1].mean():.4f},"
          f"ian Dice {base[2].mean():.4f};{time.time() - start:.0f} s", flush=True)
    rng = np.random.default_rng(0)

    def paired(a, b, n_boot=2000):
        d = b - a
        idx = rng.integers(0, len(d), (n_boot, len(d)))
        bs = d[idx].mean(1)
        return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    rows = []
    for k, name in enumerate(names):
        r = run([name])
        dh, lo, hi = paired(base[0], r[0])
        dm = r[1].mean() - base[1].mean()
        di = r[2].mean() - base[2].mean()
        tol = dh >= -0.005 and dm >= -0.005
        rows.append({"layer": name, "dense_macs": macs[name], "mac_share": macs[name] / total_dense,
                     "saved_macs_14": macs[name] / 4, "d_hit_pt": 100 * dh, "d_hit_lo": 100 * lo, "d_hit_hi": 100 * hi,
                     "d_mf_dice": dm, "d_ian_dice": di, "tolerant": int(tol)})
        print(f"[{k + 1}/{len(names)}] {name}: MAC {macs[name] / total_dense:.1%},命中 {100 * dh:+.2f} 點 "
              f"[{100 * lo:+.2f}, {100 * hi:+.2f}],mf Dice {dm:+.4f},ian Dice {di:+.4f}{' 耐受' if tol else ''};"
              f"{time.time() - start:.0f} s", flush=True)
    with open(out / "per_layer.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    tolerant = [r["layer"] for r in rows if r["tolerant"]]
    summary = [f"基準(全部 2:4,種子 0,CV n={len(base[0])}): 命中 {base[0].mean():.2%},mf Dice {base[1].mean():.4f},ian Dice {base[2].mean():.4f}"]
    if tolerant:
        r = run(tolerant)
        dh, lo, hi = paired(base[0], r[0])
        saved = sum(macs[n] / 4 for n in tolerant)
        eff_24 = sum(macs[n] / 2 for n in names) + sum(v for n, v in macs.items() if n not in names)
        summary.append(f"耐受層 {len(tolerant)} 個一起改 1:4(不微調): 命中 {100 * dh:+.2f} 點 [{100 * lo:+.2f}, {100 * hi:+.2f}],"
                       f"mf Dice {r[1].mean() - base[1].mean():+.4f},ian Dice {r[2].mean() - base[2].mean():+.4f};"
                       f"有效 MAC 從 {eff_24 / 1e9:.2f} G 降到 {(eff_24 - saved) / 1e9:.2f} G(-{saved / eff_24:.1%})")
        summary.append("耐受層: " + ", ".join(tolerant))
    else:
        summary.append("沒有耐受層")
    summary.append(f"總時間 {time.time() - start:.0f} s")
    (out / "summary.md").write_text("\n\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary), flush=True)
    print("NM_SENS_EXIT=0", flush=True)


if __name__ == "__main__":
    main()
