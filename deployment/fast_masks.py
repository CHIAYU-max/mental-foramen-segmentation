"""2026-11-13 第一階段後處理加速: retina_masks 的原圖解析度 mask 只在每顆牙的框內計算。

ultralytics 的 ops.process_mask_native 會把 N 個 mask 全部雙線性放大到原圖(N × H × W 浮點)再用框裁掉,
筆電 CPU 上佔第一階段約 2/3 的時間(stage1_split.py)。框外本來就會被清成 0,所以只算框內的像素,
插值公式與 F.interpolate(bilinear, align_corners=False)相同,結果應該逐像素相同(只差浮點捨入)。

用法: fast_masks.install()(把 ultralytics.utils.ops.process_mask_native 換掉);install(check=True) 會兩種都算並統計不同的像素數。
驗證: python fast_masks.py → 開發集 303 張逐像素比較 + 牙位一致率,輸出 compare_results/deploy_eval/fast_masks/check.json
"""
import math

import torch
from ultralytics.utils import ops

ORIGINAL = ops.process_mask_native
LAST_REGIONS = {}
STATS = {"calls": 0, "masks": 0, "pixels": 0, "diff_pixels": 0, "masks_with_diff": 0}


def process_mask_native_fast(protos, masks_in, bboxes, shape):
    c, mh, mw = protos.shape
    h, w = shape
    n = masks_in.shape[0]
    out = torch.zeros((n, h, w), dtype=torch.uint8, device=masks_in.device)
    if n == 0:
        return out
    regions = [None] * n  # 2026-12-05: 每個 mask 可能非零的範圍(框內),給 masks2segments_fast 用
    low = (masks_in @ protos.float().view(c, -1)).view(n, mh, mw)
    # 與 ops.scale_masks 相同的 letterbox 邊界
    gain = min(mh / h, mw / w)
    pad_w, pad_h = (mw - round(w * gain)) / 2, (mh - round(h * gain)) / 2
    top, left = round(pad_h - 0.1), round(pad_w - 0.1)
    low = low[:, top:top + round(h * gain), left:left + round(w * gain)]
    sh, sw = low.shape[1:]

    def axis(a, b, src, dst):
        # F.interpolate(bilinear, align_corners=False)的來源座標與權重
        # 2026-11-15: 座標建在 mask 所在的裝置上(--device cuda 時 protos 在 GPU;CPU 上結果不變)
        s = ((torch.arange(a, b, dtype=torch.float32, device=low.device) + 0.5) * (src / dst) - 0.5).clamp_(min=0)
        i0 = s.floor().long().clamp_(max=src - 1)
        return i0, (i0 + 1).clamp_(max=src - 1), s - i0

    for i, (x1, y1, x2, y2) in enumerate(bboxes.tolist()):
        xa, xb = max(0, math.ceil(x1)), min(w, math.ceil(x2))  # crop_mask: x1 <= 欄 < x2
        ya, yb = max(0, math.ceil(y1)), min(h, math.ceil(y2))
        if xb <= xa or yb <= ya:
            continue
        regions[i] = (ya, yb, xa, xb)
        y0, y1i, wy = axis(ya, yb, sh, h)
        x0, x1i, wx = axis(xa, xb, sw, w)
        m = low[i]
        r0, r1 = m[y0], m[y1i]
        val = (r0[:, x0] * (1 - wx) + r0[:, x1i] * wx) * (1 - wy)[:, None] + (r1[:, x0] * (1 - wx) + r1[:, x1i] * wx) * wy[:, None]
        out[i, ya:yb, xa:xb] = val.gt(0)
    LAST_REGIONS.update(ptr=out.data_ptr(), shape=tuple(out.shape), regions=regions)
    return out


def checked(protos, masks_in, bboxes, shape):
    a = ORIGINAL(protos, masks_in, bboxes.clone(), shape)
    b = process_mask_native_fast(protos, masks_in, bboxes, shape)
    d = (a != b).flatten(1).sum(1)
    STATS["calls"] += 1
    STATS["masks"] += len(d)
    STATS["pixels"] += int(a.sum())
    STATS["diff_pixels"] += int(d.sum())
    STATS["masks_with_diff"] += int((d > 0).sum())
    return b


ORIGINAL_SEGMENTS = ops.masks2segments
SEG_STATS = {"calls": 0, "masks": 0, "diff_masks": 0}


def masks2segments_fast(masks, strategy="all"):
    # 2026-12-05: Results.masks.xy 會對每顆牙在原圖大小的 mask 上跑 findContours(第一階段專案後處理 46 ms 裡約 28 ms)。
    # 改成只在 mask 非零範圍外加 1 px(切到原圖邊界為止)裡找,再用 offset 移回原座標。輪廓追蹤只看 8 鄰域,
    # 範圍外一圈都是 0 → 找到的點與順序都和整張圖相同;碰到原圖邊界的 mask 裁切邊就是原圖邊,處理方式也相同。
    import cv2
    import numpy as np
    from ultralytics.data.converter import merge_multi_segment

    regions = None
    if isinstance(masks, torch.Tensor):
        # 同一個 tensor(ultralytics 沒有因為空 mask 而重新索引)→ 只在 process_mask_native_fast 寫過的框內找非零範圍
        if masks.data_ptr() == LAST_REGIONS.get("ptr") and tuple(masks.shape) == LAST_REGIONS.get("shape"):
            regions = LAST_REGIONS["regions"]
    n, h, w = masks.shape
    if regions is not None:
        # 2026-12-16: 只把每個 mask 框內那一塊搬回 CPU(原本整包 .cpu():約 30 個原圖大小的 mask、110 MB,伺服器 3090 上 54.6 ms;
        #   只搬框內 1.0 ms)。框外一定是 0(process_mask_native_fast 只寫框內),所以在 CPU 端補 0 組回的裁切區塊和
        #   arr[i, y0:y1, x0:x1] 逐像素相同,findContours 的結果也相同。
        def crops():
            for i in range(n):
                if regions[i] is None:
                    yield None
                    continue
                ya, yb, xa, xb = regions[i]
                sub = masks[i, ya:yb, xa:xb]
                sub = (sub if sub.dtype == torch.uint8 else sub.byte()).cpu().numpy()
                r, c = np.flatnonzero(sub.max(1)), np.flatnonzero(sub.max(0))
                if len(r) == 0:
                    yield None
                    continue
                y0, y1 = max(0, r[0] + ya - 1), min(h, r[-1] + ya + 2)
                x0, x1 = max(0, c[0] + xa - 1), min(w, c[-1] + xa + 2)
                crop = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                oy0, oy1, ox0, ox1 = max(y0, ya), min(y1, yb), max(x0, xa), min(x1, xb)
                crop[oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0] = sub[oy0 - ya:oy1 - ya, ox0 - xa:ox1 - xa]
                yield crop, x0, y0
    else:
        if isinstance(masks, torch.Tensor):
            m = masks.cpu()
            arr = (m if m.dtype == torch.uint8 else m.byte()).numpy()
        else:
            arr = masks.astype("uint8")
        rows, cols = arr.max(2) > 0, arr.max(1) > 0

        def crops():
            for i in range(n):
                ys, xs = np.flatnonzero(rows[i]), np.flatnonzero(cols[i])
                if len(ys) == 0:
                    yield None
                    continue
                y0, y1 = max(0, ys[0] - 1), min(h, ys[-1] + 2)
                x0, x1 = max(0, xs[0] - 1), min(w, xs[-1] + 2)
                yield np.ascontiguousarray(arr[i, y0:y1, x0:x1]), x0, y0
    segments = []
    for item in crops():
        if item is None:
            segments.append(np.zeros((0, 2), dtype="float32"))
            continue
        crop, x0, y0 = item
        c = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(int(x0), int(y0)))[0]
        if c:
            if strategy == "all":
                c = np.concatenate(merge_multi_segment([x.reshape(-1, 2) for x in c])) if len(c) > 1 else c[0].reshape(-1, 2)
            elif strategy == "largest":
                c = np.array(c[np.array([len(x) for x in c]).argmax()]).reshape(-1, 2)
        else:
            c = np.zeros((0, 2))
        segments.append(c.astype("float32"))
    return segments


def segments_checked(masks, strategy="all"):
    import numpy as np
    a = ORIGINAL_SEGMENTS(masks, strategy)
    b = masks2segments_fast(masks, strategy)
    SEG_STATS["calls"] += 1
    SEG_STATS["masks"] += len(a)
    SEG_STATS["diff_masks"] += sum(1 for x, y in zip(a, b) if x.shape != y.shape or not np.array_equal(x, y)) + abs(len(a) - len(b))
    return a


def install(check=False, contours=False):
    ops.process_mask_native = checked if check else process_mask_native_fast
    if contours:
        ops.masks2segments = segments_checked if check else masks2segments_fast


def uninstall():
    ops.process_mask_native = ORIGINAL
    ops.masks2segments = ORIGINAL_SEGMENTS


if __name__ == "__main__":
    import json

    import stage1.stage1_int8 as S
    out = S.ROOT / "compare_results" / "deploy_eval" / "fast_masks"
    out.mkdir(parents=True, exist_ok=True)
    ref = S.build_ref(S.dev_set())
    s1 = S.Stage1()
    install(check=True, contours=True)  # 2026-12-05: 一起檢查 masks2segments_fast(輪廓逐點相同)
    r, _ = S.evaluate(s1, ref)
    res = {"dev_agreement": r, "pixel_check": STATS, "contour_check": SEG_STATS}
    (out / "check.json").write_text(json.dumps(res, indent=1))
    print(res)
