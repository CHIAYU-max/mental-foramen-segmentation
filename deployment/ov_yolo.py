"""2026-12-11 不用 torch / ultralytics 跑 YOLO 分割(OpenVINO + NumPy + OpenCV),給 deploy_app.py --backend notorch。

照 ultralytics 8.4.174 的預測流程逐步重現(deploy_pipeline 用到的部分):
  前處理 LetterBox(rect,auto = stride 對齊,補 114)→ BGR→RGB → /255
  → OpenVINO(與 ultralytics 相同設定: PERFORMANCE_HINT LATENCY、Windows 上 INFERENCE_PRECISION_HINT f32)
  → non_max_suppression(conf 0.25、iou 0.7、max_det 300、依類別偏移;NMS 與 torchvision.ops.nms 相同的貪婪法)
  → retina_masks: scale_boxes 後只在框內算原圖解析度的 mask(同 fast_masks.process_mask_native_fast),
     輪廓同 fast_masks.masks2segments_fast(只在 mask 範圍外加 1 px 裡找),不建 N × H × W 的整張 mask;
  → 非 retina(32 類模型): process_mask(upsample)只用來判斷框內有沒有 mask(ultralytics 會丟掉沒有 mask 的框),只算框內。
  mask 係數 × protos 的矩陣乘法用 NumPy(OpenBLAS),和 torch 的累加順序不同,邊界像素可能差一點,用 ov_yolo_check.py 量。
回傳的物件只模仿 deploy_pipeline 用到的欄位: results[0].boxes.{xyxy,conf,cls}.cpu().numpy()、results[0].masks.xy。
"""
import math
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
import yaml


class Arr(np.ndarray):
    # 讓 boxes.xyxy.cpu().numpy() 這種 torch 寫法照樣能用
    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def arr(a):
    return np.asarray(a).view(Arr)


class Boxes:
    def __init__(self, data):
        self.data = data
        self.xyxy, self.conf, self.cls = arr(data[:, :4]), arr(data[:, 4]), arr(data[:, 5])

    def __len__(self):
        return len(self.data)


class Masks:
    def __init__(self, xy):
        self.xy = xy

    def __len__(self):
        return len(self.xy)


class Result:
    def __init__(self, boxes, masks):
        self.boxes, self.masks = boxes, masks


# ---------------- 前處理 ----------------
def letterbox(img, new_shape, stride):
    # ultralytics LetterBox(auto=True, center=True, scaleup=True, padding 114, INTER_LINEAR)
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = round(w * r), round(h * r)
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    dw /= 2
    dh /= 2
    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))


def to_input(img):
    # BHWC uint8 → BCHW,BGR → RGB,float32 / 255(同 BasePredictor.preprocess)
    x = np.ascontiguousarray(img[None, :, :, ::-1].transpose(0, 3, 1, 2))
    return x.astype(np.float32) / np.float32(255)


# ---------------- NMS ----------------
def xywh2xyxy(b):
    xy, wh = b[:, :2], b[:, 2:] / np.float32(2)
    return np.concatenate([xy - wh, xy + wh], 1)


def nms(boxes, scores, thr):
    # torchvision.ops.nms(CPU)的貪婪法: 依分數由高到低,IoU > thr 的抑制;IoU 以 float32 計算,和 thr 用 double 比
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    suppressed = np.zeros(len(boxes), bool)
    keep = []
    for _i, i in enumerate(order):
        if suppressed[i]:
            continue
        keep.append(i)
        rest = order[_i + 1:]
        rest = rest[~suppressed[rest]]
        if not len(rest):
            continue
        w = np.maximum(np.float32(0), np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        h = np.maximum(np.float32(0), np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = w * h
        ovr = inter / (areas[i] + areas[rest] - inter)
        suppressed[rest[ovr.astype(np.float64) > thr]] = True
    return np.array(keep, dtype=np.int64)


def non_max_suppression(pred, conf_thres, iou_thres, nc, max_det=300, max_wh=7680, max_nms=30000):
    # pred: (4 + nc + nm, N);回傳 (n, 6 + nm): x1 y1 x2 y2 conf cls coeffs
    x = pred.T
    xc = x[:, 4:4 + nc].max(1) > conf_thres
    x = x[xc]
    if not len(x):
        return np.zeros((0, pred.shape[0] + 2 - nc), np.float32)
    box = xywh2xyxy(x[:, :4])
    cls, mask = x[:, 4:4 + nc], x[:, 4 + nc:]
    j = cls.argmax(1)
    conf = cls[np.arange(len(cls)), j]
    keep = conf > conf_thres
    x = np.concatenate([box, conf[:, None], j[:, None].astype(np.float32), mask], 1)[keep]
    if not len(x):
        return x
    if len(x) > max_nms:
        x = x[np.argsort(-x[:, 4], kind="stable")[:max_nms]]
    c = x[:, 5:6] * np.float32(max_wh)
    i = nms(x[:, :4] + c, x[:, 4], iou_thres)[:max_det]
    return x[i]


def scale_boxes(img1_shape, boxes, img0_shape):
    gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
    new_h, new_w = round(img0_shape[0] * gain), round(img0_shape[1] * gain)
    gain_y, gain_x = new_h / img0_shape[0], new_w / img0_shape[1]
    pad_x, pad_y = round((img1_shape[1] - new_w) / 2 - 0.1), round((img1_shape[0] - new_h) / 2 - 0.1)
    boxes = boxes.copy()
    boxes[:, [0, 2]] -= np.float32(pad_x)
    boxes[:, [1, 3]] -= np.float32(pad_y)
    boxes[:, [0, 2]] /= np.float32(gain_x)
    boxes[:, [1, 3]] /= np.float32(gain_y)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, img0_shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, img0_shape[0])
    return boxes


# ---------------- mask ----------------
def axis(a, b, src, dst):
    # F.interpolate(bilinear, align_corners=False)的來源座標與權重(同 fast_masks.axis,float32)
    s = ((np.arange(a, b, dtype=np.float32) + np.float32(0.5)) * np.float32(src / dst) - np.float32(0.5)).clip(min=0)
    i0 = np.minimum(np.floor(s).astype(np.int64), src - 1)
    return i0, np.minimum(i0 + 1, src - 1), (s - i0).astype(np.float32)


def region_values(m, ya, yb, xa, xb, dst_h, dst_w):
    # 低解析度 m(sh × sw)雙線性放大到 dst 時,第 ya:yb 列、xa:xb 欄的值(和 fast_masks 相同的運算順序)
    sh, sw = m.shape
    y0, y1, wy = axis(ya, yb, sh, dst_h)
    x0, x1, wx = axis(xa, xb, sw, dst_w)
    r0, r1 = m[y0], m[y1]
    one = np.float32(1)
    return (r0[:, x0] * (one - wx) + r0[:, x1] * wx) * (one - wy)[:, None] + (r1[:, x0] * (one - wx) + r1[:, x1] * wx) * wy[:, None]


def min_index(a, b):
    dis = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return np.unravel_index(np.argmin(dis, axis=None), dis.shape)


def merge_multi_segment(segments):
    # 照抄 ultralytics.data.converter.merge_multi_segment(8.4.174)
    s = []
    segments = [np.array(i).reshape(-1, 2) for i in segments]
    idx_list = [[] for _ in range(len(segments))]
    for i in range(1, len(segments)):
        idx1, idx2 = min_index(segments[i - 1], segments[i])
        idx_list[i - 1].append(idx1)
        idx_list[i].append(idx2)
    for k in range(2):
        if k == 0:
            for i, idx in enumerate(idx_list):
                if len(idx) == 2 and idx[0] > idx[1]:
                    idx = idx[::-1]
                    segments[i] = segments[i][::-1, :]
                segments[i] = np.roll(segments[i], -idx[0], axis=0)
                segments[i] = np.concatenate([segments[i], segments[i][:1]])
                if i in {0, len(idx_list) - 1}:
                    s.append(segments[i])
                else:
                    idx = [0, idx[1] - idx[0]]
                    s.append(segments[i][idx[0]: idx[1] + 1])
        else:
            for i in range(len(idx_list) - 1, -1, -1):
                if i not in {0, len(idx_list) - 1}:
                    idx = idx_list[i]
                    nidx = abs(idx[1] - idx[0])
                    s.append(segments[i][nidx:])
    return s


def segment(sub, ya, xa, h, w):
    # 同 fast_masks.masks2segments_fast(strategy="all"): sub 是框內的 0/1 mask,左上角在 (ya, xa)
    ys, xs = np.flatnonzero(sub.max(1)) + ya, np.flatnonzero(sub.max(0)) + xa
    if len(ys) == 0:
        return np.zeros((0, 2), dtype="float32")
    y0, y1 = max(0, ys[0] - 1), min(h, ys[-1] + 2)
    x0, x1 = max(0, xs[0] - 1), min(w, xs[-1] + 2)
    crop = np.zeros((y1 - y0, x1 - x0), np.uint8)
    # 框內區域放進外加 1 px 的範圍(超出框的部分本來就是 0)
    ys0, xs0 = max(y0, ya), max(x0, xa)
    ys1, xs1 = min(y1, ya + sub.shape[0]), min(x1, xa + sub.shape[1])
    crop[ys0 - y0: ys1 - y0, xs0 - x0: xs1 - x0] = sub[ys0 - ya: ys1 - ya, xs0 - xa: xs1 - xa]
    c = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(int(x0), int(y0)))[0]
    if c:
        c = np.concatenate(merge_multi_segment([x.reshape(-1, 2) for x in c])) if len(c) > 1 else c[0].reshape(-1, 2)
    else:
        c = np.zeros((0, 2))
    return c.astype("float32")


class OVSegModel:
    """deploy_pipeline 的 teeth / model32 替代品: model(img, imgsz=…, retina_masks=True) 與 model.predict(img, imgsz=…, conf=…)。"""

    def __init__(self, folder, imgsz, cache_dir=None, device="CPU", precision="f32", threads=0, core_type=None):
        # device: CPU / GPU.0(Iris Xe)/ GPU.1(4050,經 OpenCL);precision: f32 / f16(GPU 預設 f16,和 CPU 結果會不同)
        folder = Path(folder)
        xml = next(folder.glob("*.xml"))
        meta = yaml.safe_load((folder / "metadata.yaml").read_text(encoding="utf-8"))
        self.names, self.stride, self.imgsz = meta["names"], int(meta.get("stride", 32)), imgsz
        core = ov.Core()
        core.set_property("CPU", {"INFERENCE_PRECISION_HINT": ov.Type.f32})  # 同 ultralytics 在 Windows 上的設定
        if device != "CPU":
            core.set_property(device, {"INFERENCE_PRECISION_HINT": ov.Type.f32 if precision == "f32" else ov.Type.f16})
        self.device = device
        if cache_dir:
            core.set_property({"CACHE_DIR": str(cache_dir)})
        model = core.read_model(str(xml), str(xml.with_suffix(".bin")))
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if threads and device == "CPU":
            cfg["INFERENCE_NUM_THREADS"] = threads  # 多個 process 分核心時用
        if core_type and device == "CPU":
            cfg["SCHEDULING_CORE_TYPE"] = core_type  # 12/12: 流水線時第一階段放 E 核心(ECORE_ONLY),U-Net 留在 P 核心
        self.compiled = core.compile_model(model, device, cfg)
        self.speed = {}

    def __call__(self, img, imgsz=None, retina_masks=False, conf=0.25, iou=0.7, verbose=False, **kw):
        return self.predict(img, imgsz=imgsz, retina_masks=retina_masks, conf=conf, iou=iou)

    def predict(self, img, imgsz=None, retina_masks=False, conf=0.25, iou=0.7, verbose=False, **kw):
        import time
        t0 = time.perf_counter()
        size = imgsz or self.imgsz
        lb = letterbox(img, (size, size) if isinstance(size, int) else size, self.stride)
        x = to_input(lb)
        t1 = time.perf_counter()
        out = list(self.compiled(x).values())
        t2 = time.perf_counter()
        pred, protos = out[0][0], out[1][0]
        det = non_max_suppression(pred, conf, iou, len(self.names))
        res = self._masks(det, protos, x.shape[2:], img.shape[:2], retina_masks)
        self.speed = {"preprocess": (t1 - t0) * 1e3, "inference": (t2 - t1) * 1e3, "postprocess": (time.perf_counter() - t2) * 1e3}
        return [res]

    def _masks(self, det, protos, in_shape, orig_shape, retina):
        if not len(det):
            return Result(Boxes(np.zeros((0, 6), np.float32)), None)
        c, mh, mw = protos.shape
        if retina:
            det[:, :4] = scale_boxes(in_shape, det[:, :4], orig_shape)
            h, w = orig_shape
            low = (det[:, 6:] @ protos.reshape(c, -1)).reshape(-1, mh, mw)
            gain = min(mh / h, mw / w)
            pad_w, pad_h = (mw - round(w * gain)) / 2, (mh - round(h * gain)) / 2
            top, left = round(pad_h - 0.1), round(pad_w - 0.1)
            low = low[:, top:top + round(h * gain), left:left + round(w * gain)]
            keep, xy = [], []
            for i, (x1, y1, x2, y2) in enumerate(det[:, :4].tolist()):
                xa, xb = max(0, math.ceil(x1)), min(w, math.ceil(x2))
                ya, yb = max(0, math.ceil(y1)), min(h, math.ceil(y2))
                if xb <= xa or yb <= ya:
                    keep.append(False)
                    continue
                sub = (region_values(low[i], ya, yb, xa, xb, h, w) > 0).astype(np.uint8)
                if not sub.any():
                    keep.append(False)
                    continue
                keep.append(True)
                xy.append(segment(sub, ya, xa, h, w))
            det = det[np.array(keep, bool)]
            return Result(Boxes(det[:, :6]), Masks(xy))
        # 非 retina: process_mask(upsample=True)在輸入影像解析度上放大,框(輸入座標)內有 > 0 的像素才保留
        h, w = in_shape
        low = (det[:, 6:] @ protos.reshape(c, -1)).reshape(-1, mh, mw)
        keep = []
        for i, (x1, y1, x2, y2) in enumerate(det[:, :4].tolist()):
            xa, xb = max(0, math.ceil(x1)), min(w, math.ceil(x2))
            ya, yb = max(0, math.ceil(y1)), min(h, math.ceil(y2))
            keep.append(xb > xa and yb > ya and bool((region_values(low[i], ya, yb, xa, xb, h, w) > 0).any()))
        det = det[np.array(keep, bool)]
        det[:, :4] = scale_boxes(in_shape, det[:, :4], orig_shape)
        return Result(Boxes(det[:, :6]), None)
