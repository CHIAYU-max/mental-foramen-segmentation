"""2026-12-02 全景片自監督預訓練(遮罩重建;使用者要求「排剛剛說可能有用的訓練」,方向 A;設計與判準在 run_ssl_nnunet.sh 開頭)

做法: 在沒有任何標註的 ROI 池(unlabeled_pool.py 的 datasets/20261028/unlabeled_mf851,1018 張;已排除與訓練 / 測試任何
      有標註影像相關的全景片與 ROI,所以 CV 與測試都沒有洩漏)上做遮罩影像建模:
  - 模型 = r34_imagenet_aug 的同一個 ResNetUNet(編碼器先載 ImageNet,解碼器隨機),輸出頭改成 1 通道重建影像
  - 輸入 512×512(與分割相同的縮放),套 strong 增強(翻轉、縮放、旋轉、平移、亮度對比);
    切成 32×32 的方塊,隨機遮掉 60%,遮掉的位置填該張影像的平均灰階
  - loss = 遮掉區域的 L1(目標是增強後、遮罩前的影像);AdamW lr 3e-4、weight decay 1e-4、cosine,400 epoch,batch 8
  - 存下最後 1×1 輸出卷積以外的全部權重(編碼器 + 解碼器 + 輸出頭的 DoubleConv),給 kfold_unet_variants 的 r34_imagenet_aug_ssl 當初始值
輸出: compare_results/ssl_pretrain/r34_mim.pth、loss.csv
"""
import argparse
import csv
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from stage2.compare_yolo_unet import ROOT
from stage2.kfold_unet_variants import CONFIGS, ResNetUNet, augment
from stage2.predict_unet import DEVICE
from analysis.unlabeled_pool import OUT_IMAGES

OUT = ROOT / "compare_results" / "ssl_pretrain"
PATCH, RATIO, SIZE = 32, 0.6, 512


def load_pool(limit=None):
    paths = sorted(OUT_IMAGES.glob("*.jpg")) + sorted(OUT_IMAGES.glob("*.png"))
    paths = paths[:limit] if limit else paths
    xs = [cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (SIZE, SIZE), interpolation=cv2.INTER_AREA) for p in paths]
    return torch.from_numpy(np.stack(xs)).float().div(255).unsqueeze(1), len(paths)


def random_mask(n, gen):
    g = SIZE // PATCH
    keep = torch.rand(n, 1, g, g, generator=gen) < RATIO
    return F.interpolate(keep.float(), scale_factor=PATCH, mode="nearest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--limit", type=int, default=None, help="試跑用: 只取前 N 張")
    ap.add_argument("--out", default="r34_mim.pth")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    x_all, n = load_pool(args.limit)
    print(f"無標註 ROI {n} 張,{args.epochs} epoch", flush=True)
    cfg = CONFIGS["r34_imagenet_aug"]
    model = ResNetUNet(cfg["arch"], True, 1).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    log, start = [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order, losses = torch.randperm(n), []
        for i in range(0, n, 8):
            idx = order[i:i + 8]
            if len(idx) < 2:
                continue
            x = x_all[idx].to(DEVICE)
            x, _ = augment(x, torch.zeros(len(idx), SIZE, SIZE, dtype=torch.long, device=DEVICE), True)
            m = random_mask(len(idx), gen).to(DEVICE)
            fill = x.mean((1, 2, 3), keepdim=True)
            inp = x * (1 - m) + fill * m
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                rec = model(inp)
            loss = ((rec.float() - x).abs() * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        log.append((epoch, float(np.mean(losses))))
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"[mim] epoch {epoch}/{args.epochs} L1 {log[-1][1]:.4f};{time.time() - start:.0f} s", flush=True)
    state = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("head.1.")}  # head.1 = 最後的 1×1 輸出卷積
    torch.save({"model_state_dict": state, "epochs": args.epochs, "n_images": n, "patch": PATCH, "ratio": RATIO}, OUT / args.out)
    with open(OUT / (args.out.replace(".pth", "") + "_loss.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("epoch", "l1"), *log])
    print(f"存檔 {OUT / args.out}({len(state)} 個張量,不含最後的輸出卷積)", flush=True)


if __name__ == "__main__":
    main()
