# 2026-12-05 激活值全零 tile 比例(使用者要求「好」;描述性、CPU、只用 CV,測試集不看)
#
# 問題: 借 TileSkipper(arXiv 2610.09343)「跳過沒有貢獻的 tile」的想法,加速器能不能跳過整塊都是 0 的輸入 tile?
# 設計(事先定,跑之前寫好):
#   - 模型: 正式部署版 r34_imagenet_aug_slimhalf(種子 0,FP32),每折只跑自己的 CV 驗證影像(out-of-fold)。
#   - 每個 Conv2d(跳過 3 通道 stem)的輸入激活值切成 8×8(空間)× 16(通道)的 tile(RISC-V golden model 的 tile),
#     算「整塊都是 0」的比例。輸入 tile 全零時,它對所有輸出的乘加都可以跳過,所以可跳過的乘加 ≈ 該層全零 tile 比例。
#   - 兩種「零」: (a) FP32 剛好等於 0;(b) INT8 近似: |x| < s/2,s = 該層該張影像 max|x| / 255(ReLU 之後是非負,
#     用 uint8 刻度;實際 QAT 的刻度是校正集定的,這裡只是近似,通常比較寬鬆)。
#   - 也報告逐元素零比例(細粒度跳過的上限),以及 4×4×16、8×8×8 兩種 tile 大小的敏感度。
#   - 報告: 每層平均、乘加加權的全模型 / 編碼器 / 解碼器,和 12/9 上板層 decoders.3.block.0。
#   - 判讀(事先定): 乘加加權的全零 tile 比例(INT8 近似)< 10% → 不值得做 tile 跳過硬體;
#     10–25% → 記為可能的延伸、不排進主線;≥ 25% → 提一個硬體成本估計(另外定)。
import argparse
import csv
import os
import warnings

import cv2
import numpy as np
import torch
import torch.nn as nn

from deployment.int8_quant import read_split, unet_input
from stage2.kfold_unet_variants import CONFIGS, build_model

warnings.filterwarnings("ignore")
TAG = "r34_imagenet_aug_slimhalf"
WDIR = "compare_results/kfold_pano_mf_559/weights"
OUT = "compare_results/kfold_pano_mf_559/zero_tiles"
TILES = {"8x8x16": (8, 16), "4x4x16": (4, 16), "8x8x8": (8, 8)}


def load(fold):
    cfg = dict(CONFIGS[TAG])
    cfg["pretrained"] = False
    model = build_model(cfg)
    sd = torch.load(f"{WDIR}/{TAG}_fold{fold}.pth", map_location="cpu")
    model.load_state_dict(sd["model_state_dict"] if "model_state_dict" in sd else sd)
    return model.eval()


def zero_tile_frac(z, sp, ch):
    # z: (C, H, W) bool,True = 零;不整除的邊緣補 True(不影響: 補的部分本來就不用算)
    c, h, w = z.shape
    pc, ph, pw = (-c) % ch, (-h) % sp, (-w) % sp
    if pc or ph or pw:
        z = torch.nn.functional.pad(z.float(), (0, pw, 0, ph, 0, pc), value=1.0).bool()
    c, h, w = z.shape
    t = z.view(c // ch, ch, h // sp, sp, w // sp, sp).all(dim=5).all(dim=3).all(dim=1)
    return t.float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(16)
    size = CONFIGS[TAG]["size"]
    acc = {}  # layer → dict of sums
    macs = {}
    n_img = 0
    for fold in args.folds:
        model = load(fold)
        stats = {}
        hooks = []
        for name, m in model.named_modules():
            if isinstance(m, nn.Conv2d) and m.in_channels != 3:
                def hook(mod, inp, out, name=name):
                    x = inp[0][0]
                    k = mod.kernel_size[0] * mod.kernel_size[1]
                    macs[name] = out.shape[2] * out.shape[3] * mod.out_channels * mod.in_channels * k
                    s = x.abs().max().item() / 255.0
                    r = {"neg_frac": (x < 0).float().mean().item()}
                    for lab, z in (("fp", x == 0), ("int8", x.abs() < s / 2)):
                        r[f"elem_{lab}"] = z.float().mean().item()
                        for tl, (sp, ch) in TILES.items():
                            r[f"tile{tl}_{lab}"] = zero_tile_frac(z, sp, ch)
                    stats[name] = r
                hooks.append(m.register_forward_hook(hook))
        paths = read_split(f"fold{fold}_val")[:args.limit]
        with torch.no_grad():
            for p in paths:
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                x = unet_input(img, size)
                x = torch.from_numpy(np.asarray(x)).float()
                stats.clear()
                model(x)
                for name, r in stats.items():
                    a = acc.setdefault(name, {})
                    for k, v in r.items():
                        a[k] = a.get(k, 0.0) + v
                n_img += 1
        for h in hooks:
            h.remove()
        print(f"fold{fold}: {len(paths)} 張", flush=True)
    keys = list(next(iter(acc.values())).keys())
    rows = []
    for name, a in acc.items():
        row = {"layer": name, "part": "encoder" if name.startswith("layers") else "decoder", "macs": macs[name]}
        row.update({k: a[k] / n_img for k in keys})
        rows.append(row)
    with open(f"{OUT}/layers_{TAG}.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"共 {n_img} 張 CV 影像(out-of-fold)")
    for part in ("all", "encoder", "decoder"):
        rs = [r for r in rows if part == "all" or r["part"] == part]
        tot = sum(r["macs"] for r in rs)
        print(f"== {part}(乘加加權,{tot/1e9:.2f} GMAC)")
        for k in keys:
            print(f"  {k:20s} {sum(r['macs'] * r[k] for r in rs) / tot:.4f}")
    print("== 逐層(乘加最大的 12 層): layer MMAC elem_fp elem_int8 tile8x8x16_fp tile8x8x16_int8 tile4x4x16_int8 tile8x8x8_int8")
    for r in sorted(rows, key=lambda r: -r["macs"])[:12]:
        print(f"  {r['layer']:24s} {r['macs']/1e6:8.1f} {r['elem_fp']:.3f} {r['elem_int8']:.3f} "
              f"{r['tile8x8x16_fp']:.3f} {r['tile8x8x16_int8']:.3f} {r['tile4x4x16_int8']:.3f} {r['tile8x8x8_int8']:.3f}")
    print("ZEROTILE_EXIT=0")


if __name__ == "__main__":
    main()
