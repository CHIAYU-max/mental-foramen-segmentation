"""2026-12-05 fast_masks.masks2segments_fast 的逐點檢查(伺服器 CPU,PyTorch 第一階段,非測試集全景片)。
fast_masks.py 的 __main__ 要 OpenVINO / nncf(筆電環境),所以另寫這支: 每張圖跑 process_and_separate_jaws + assign_fdi_indices,
masks.xy 兩種做法都算、逐點比較(回傳原本的),再把整條第一階段的輸出(每顆牙的 FDI、框)和關掉 contours 時比一次。
輸出: compare_results/deploy_eval/fast_masks/contour_check.json
"""
import json
import sys

import cv2
import torch
from ultralytics import YOLO

import deployment.fast_masks
from deployment.deploy_pipeline import PANO_DIR
from stage2.compare_yolo_unet import ROOT
from stage1.fdi_cropped import assign_fdi_indices, process_and_separate_jaws
from deployment.pipeline_timing import TEETH_MODEL
from position.mf_position import KEY_CSV
from deployment.pipeline_timing import test_panos

torch.set_num_threads(8)
limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
import csv
test = {p.name for p in test_panos()} | {k["pano"] for k in csv.DictReader(open(KEY_CSV, newline="")) if k["set"] == "test"}
panos = sorted(p for p in PANO_DIR.iterdir() if p.suffix.lower() in (".jpg", ".png") and p.name not in test)[:limit]
yolo = YOLO(TEETH_MODEL)


def teeth(*a, **k):
    return yolo(*a, imgsz=1024, device="cpu", **k)


def summary(lower):
    return [(t.get("fdi_id"), t.get("quadrant"), tuple(int(v) for v in t["bbox"])) for t in lower]


diff_stage1 = 0
for i, p in enumerate(panos, 1):
    img = cv2.imread(str(p))
    out = {}
    for mode in ("check", "fast"):
        fast_masks.install(check=(mode == "check"), contours=True)
        _, lower = process_and_separate_jaws(img, teeth)
        out[mode] = summary(assign_fdi_indices(lower) if lower else [])
    diff_stage1 += out["check"] != out["fast"]
    if i % 100 == 0:
        print(i, fast_masks.SEG_STATS, "stage1_diff", diff_stage1, flush=True)
res = {"panos": len(panos), "contour_check": fast_masks.SEG_STATS, "stage1_output_diff_panos": diff_stage1,
       "pixel_check_fast_masks": fast_masks.STATS}
out = ROOT / "compare_results" / "deploy_eval" / "fast_masks"
out.mkdir(parents=True, exist_ok=True)
(out / "contour_check.json").write_text(json.dumps(res, indent=1))
print(res)
print("FASTCONTOUR_EXIT=0")
