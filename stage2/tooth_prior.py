"""2026-12-01 牙齒遮罩當 U-Net 的額外輸入(使用者要求「都幫我嘗試」;事先定的設計與判準見 run_arch_prior.sh 開頭)

每個 ROI(訓練 559 + 測試 138)用第一階段牙齒模型(YOLOv8s-seg PyTorch FP32 @1024,原後處理 + FDI 中線修正,
與 deploy_pipeline.stage1 相同)跑它的來源全景片(roi_sources.csv),把下顎牙齒輪廓畫回 ROI 座標:
  bit 1 = 任何一顆下顎牙齒、bit 2 = x4 / x5(小臼齒,兩側都算)
ROI 像素 (u, v) 對應全景片 (x + u·scale, y + v·scale)(locate_roi_sources.py 的模板比對)。
沒有來源全景片的 ROI(訓練 29 張)沒有遮罩,讀取時全部為 0;部署時 ROI 本來就是第一階段裁的,遮罩一定有。

指令:
  python tooth_prior.py build    # GPU,寫 datasets/20261201/tooth_prior/<stem>.png 與 compare_results/arch_prior/prior_build.csv
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from stage2.compare_yolo_unet import IMAGES_DIR, ROOT, index_files

PRIOR_DIR = ROOT / "datasets" / "20261201" / "tooth_prior"
ROI_SOURCES = ROOT / "compare_results" / "same_patient_check" / "roi_sources.csv"
PANO_DIR = ROOT / "dental_project" / "original_pictures"
OUT = ROOT / "compare_results" / "arch_prior"
PRIOR_CH = 2


def load_prior(stem, shape):
    """(PRIOR_CH, h, w) float32,0/1;沒有遮罩檔時全部為 0。"""
    p = PRIOR_DIR / f"{stem}.png"
    if not p.exists():
        return np.zeros((PRIOR_CH, *shape), np.float32)
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m.shape != tuple(shape):
        raise SystemExit(f"牙齒遮罩尺寸 {m.shape} 與影像 {shape} 不同: {stem}")
    return np.stack([(m & 1) > 0, (m & 2) > 0]).astype(np.float32)


def roi_paths():
    from stage2.kfold_pano import EXCLUDE_TEST, PROJECT
    from stage2.kfold_unet_variants import fold_paths
    base = ROOT / "compare_results" / PROJECT
    paths = {}
    for fold in range(5):
        for p in fold_paths(fold, "val", base):
            paths[p.stem] = p
    for stem, p in index_files((ROOT / IMAGES_DIR).resolve()).items():
        paths[stem] = p
    return paths


def build():
    import torch
    from ultralytics import YOLO
    from stage1.fdi_cropped import assign_fdi_indices, process_and_separate_jaws
    from deployment.pipeline_timing import TEETH_MODEL
    from stage1.stage1_eval import Sized

    PRIOR_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    src = {r["stem"]: r for r in csv.DictReader(open(ROI_SOURCES, newline=""))}
    paths = roi_paths()
    model = Sized(YOLO(TEETH_MODEL), 1024)
    if torch.cuda.is_available():
        model.model.to("cuda")
    by_pano = {}
    for stem, r in src.items():
        if r["source_pano"]:
            by_pano.setdefault(r["source_pano"], []).append(stem)
    rows = []
    for i, (pano, stems) in enumerate(sorted(by_pano.items()), 1):
        img = cv2.imread(str(PANO_DIR / pano))
        if img is None:
            raise SystemExit(f"讀不到全景片 {pano}")
        _, lower = process_and_separate_jaws(img, model)
        lower = assign_fdi_indices(lower) if lower else []
        H, W = img.shape[:2]
        flag = np.zeros((H, W), np.uint8)
        for t in lower:
            flag[t["mask"] > 0] |= 1
            if t.get("fdi_id", "") in ("34", "35", "44", "45"):
                flag[t["mask"] > 0] |= 2
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for stem in stems:
            if stem not in paths:
                continue
            r = src[stem]
            roi = cv2.imread(str(paths[stem]), cv2.IMREAD_GRAYSCALE)
            x, y, w, h = (int(r[k]) for k in ("x", "y", "w", "h"))
            crop = flag[y:y + h, x:x + w]
            m = cv2.resize(crop, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(PRIOR_DIR / f"{stem}.png"), m)
            g = cv2.resize(gray[y:y + h, x:x + w], (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
            a = roi.astype(np.float32)
            ncc = float(((a - a.mean()) * (g - g.mean())).mean() / (a.std() * g.std() + 1e-6))
            rows.append({"stem": stem, "set": r["set"], "pano": pano, "n_lower": len(lower), "ncc": round(ncc, 4),
                         "tooth_frac": round(float((m & 1).astype(bool).mean()), 4), "premolar_frac": round(float((m & 2).astype(bool).mean()), 4)})
        if i % 50 == 0:
            print(f"{i} / {len(by_pano)} 張全景片", flush=True)
    missing = sorted(s for s in paths if s not in {r["stem"] for r in rows})
    with open(OUT / "prior_build.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    ncc = np.array([r["ncc"] for r in rows])
    print(f"ROI {len(paths)}: 有遮罩 {len(rows)}、沒有來源全景片 {len(missing)}({', '.join(missing[:5])}…)")
    print(f"對位檢查 NCC: 中位數 {np.median(ncc):.3f}、最小 {ncc.min():.3f}、< 0.8 有 {(ncc < 0.8).sum()} 個")
    print(f"有牙齒的 ROI {sum(r['tooth_frac'] > 0 for r in rows)}、有 x4/x5 的 ROI {sum(r['premolar_frac'] > 0 for r in rows)}")


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    else:
        raise SystemExit(__doc__)
