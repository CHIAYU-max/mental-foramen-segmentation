"""2026-12-05 第一階段「專案自己的後處理」剖析(cProfile,伺服器 CPU,測試集前 N 張全景片,只看時間、不看結果)。
YOLO 推論本身(ultralytics 的 predict)另外計時、從總時間扣掉;fast_masks 照正式部署開著。
用法: CUDA_VISIBLE_DEVICES= python stage1_profile.py [N]
"""
import cProfile
import csv
import io
import pstats
import sys
import time

import cv2
import torch
from ultralytics import YOLO

import deployment.fast_masks
from deployment.deploy_pipeline import PANO_DIR
from stage1.fdi_cropped import assign_fdi_indices, process_and_separate_jaws
from position.mf_position import KEY_CSV
from deployment.pipeline_timing import TEETH_MODEL

fast_masks.install(contours="--contours" in sys.argv)
torch.set_num_threads(8)
n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 30
panos = sorted({k["pano"] for k in csv.DictReader(open(KEY_CSV, newline="")) if k["set"] == "test"})[:n]
yolo = YOLO(TEETH_MODEL)
T = {"yolo": 0.0}


def teeth(*a, **k):
    t0 = time.perf_counter()
    r = yolo(*a, imgsz=1024, device="cpu", **k)
    T["yolo"] += time.perf_counter() - t0
    return r


imgs = [cv2.imread(str(PANO_DIR / p)) for p in panos]
for img in imgs[:2]:  # 暖機
    process_and_separate_jaws(img, teeth)
T["yolo"] = 0.0
pr = cProfile.Profile()
t0 = time.perf_counter()
pr.enable()
for img in imgs:
    _, lower = process_and_separate_jaws(img, teeth)
    lower = assign_fdi_indices(lower) if lower else []
pr.disable()
total = time.perf_counter() - t0
print(f"{len(imgs)} 張: 每張總 {total / len(imgs) * 1000:.1f} ms,YOLO 呼叫 {T['yolo'] / len(imgs) * 1000:.1f} ms,"
      f"其餘(專案後處理){(total - T['yolo']) / len(imgs) * 1000:.1f} ms")
s = io.StringIO()
st = pstats.Stats(pr, stream=s)
st.sort_stats("cumulative").print_stats(45)
print(s.getvalue())
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(25)
print(s.getvalue())
