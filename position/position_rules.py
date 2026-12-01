"""2026-11-18 牙位規則: 中線規則定案(使用者 11/18 決定換定義;依據 position_reports.py midline: 中線 18 對現行 4,p 0.004)。

事先固定(看任何新結果之前寫下,之後不依測試集調整):
  規則 = 11/5 的 midline_rule.classify_mid,frac = 0.5(疊圖判讀用的就是這個設定),v2 參考線(方法 A,牙根長軸)。
    d_k = 頦孔質心到 x_k 參考線的有號距離(往遠心為正),r_k = 頦孔沿該線法向的半寬。
    - 在 x_a 與 x_b 之間((a, b) = (4, 5) 或 (5, 6)): mid = (d_a + d_b) / 2,rr = (r_a + r_b) / 2;
      |mid| ≤ 0.5 rr → 兩牙之間(3 或 5),否則歸給較近的牙(x4 → 2、x5 → 4、x6 → 6)。
    - x4 近心: 用 x4–x5 間距鏡射估計 x3–x4 中線,mid = d_4 + (d_4 − d_5) / 2;|mid| ≤ 0.5 r_4 或 mid < 0 → 1(x4 前方),否則 → 2。
    - x6 遠心 → 6。x4–x6 任一參考線不在 → 無法判定。
  邊界距離(給轉介用) = 質心到最近判定邊界的距離 / 半寬: 各區間的 |(|mid| − 0.5 rr)| / rr,x4 近心為 |mid − 0.5 r_4| / r_4,取最小。
  邊界距離轉介門檻 = 開發集(CV,5 種子,單一模型)預測頦孔的第 10 百分位(與 11/14 中央一半的 0.138 同一個做法;`python position_rules.py threshold` 算出後寫進 MID_MARGIN)。
現行(中央一半)規則仍在 mf_position.classify(..., "center"),11/18 以前的數字都用它。
"""
import sys

import numpy as np

from position.mf_position import centroid

FRAC = 0.5
MID_MARGIN = 0.160  # `python position_rules.py threshold`(2026-11-18): 開發集 CV 預測頦孔 2,270 個的第 10 百分位 0.1600(中位數 0.971);不看測試集


def _dist(poly, lines):
    m = centroid(poly)
    d = {k: float((m - c) @ n) for k, (c, _, n) in lines.items()}
    r = {k: max(float(np.ptp((poly - m) @ n)) / 2, 1e-6) for k, (_, _, n) in lines.items()}
    return d, r


def classify_mid(poly, lines, frac=FRAC):
    # 與 midline_rule.classify_mid 相同(那支是 11/5 的試算腳本,這裡是定案版)
    if any(k not in lines for k in "456"):
        return None
    d, r = _dist(poly, lines)
    if d["4"] < 0:
        mid = d["4"] + (d["4"] - d["5"]) / 2
        if abs(mid) <= frac * r["4"]:
            return 1
        return 2 if mid > 0 else 1
    for a, b, under_a, between, under_b in (("4", "5", 2, 3, 4), ("5", "6", 4, 5, 6)):
        if d[b] <= 0:
            mid = (d[a] + d[b]) / 2
            rr = (r[a] + r[b]) / 2
            if abs(mid) <= frac * rr:
                return between
            return under_b if mid > 0 else under_a
    return 6


def margin_mid(poly, lines, frac=FRAC):
    if any(k not in lines for k in "456"):
        return None
    d, r = _dist(poly, lines)
    vals = [abs((d["4"] + (d["4"] - d["5"]) / 2) - frac * r["4"]) / r["4"]]
    for a, b in (("4", "5"), ("5", "6")):
        rr = (r[a] + r[b]) / 2
        vals.append(abs(abs((d[a] + d[b]) / 2) - frac * rr) / rr)
    return min(vals)


def threshold():
    # 與 referral_combo.dev_threshold 相同的資料與做法,只把 margin 換成中線規則的
    import csv
    import json

    import position.mf_position_eval as ev
    from position.mf_position import ITEMS_JSON, KEY_CSV
    from position.referral_combo import MAIN, RATE, TAGS

    items = json.loads(ITEMS_JSON.read_text(encoding="utf-8"))["items"]
    sources = {r["stem"]: r for r in csv.DictReader(open(ev.ROI_SOURCES, newline=""))}
    folds = {r["stem"]: int(r["fold"]) for r in csv.DictReader(open(MAIN / "folds.csv", newline=""))}
    vals = []
    for k in csv.DictReader(open(KEY_CSV, newline="")):
        if k["set"] == "test" or k["stem"] not in folds:
            continue
        lines = ev.lines_from_item(items[k["alias"]], int(k["crop_x"]), int(k["crop_y"]), "a")
        if any(q not in lines for q in "456"):
            continue
        for tag in TAGS:
            found, poly = ev.predicted_mf(MAIN, tag, k["stem"], "cv", folds[k["stem"]])
            if found and poly is not None:
                vals.append(margin_mid(poly + (int(sources[k["stem"]]["x"]), int(sources[k["stem"]]["y"])), lines))
    print(f"開發集 CV 預測頦孔 {len(vals)} 個;中線規則邊界距離第 {int(RATE * 100)} 百分位 = {np.percentile(vals, 100 * RATE):.4f} 個半寬"
          f"(中位數 {np.median(vals):.3f})")


def check():
    # 定案版與 11/5 試算版逐側相同(GT 頦孔,全部 595 個)
    import csv
    import json

    import position.mf_position_eval as ev
    from position.midline_rule import classify_mid as old
    from position.mf_position import ITEMS_JSON, KEY_CSV

    items = json.loads(ITEMS_JSON.read_text(encoding="utf-8"))["items"]
    same = n = 0
    for k in csv.DictReader(open(KEY_CSV, newline="")):
        item = items[k["alias"]]
        cx, cy = int(k["crop_x"]), int(k["crop_y"])
        lines = ev.lines_from_item(item, cx, cy, "a")
        gt = np.array(item["mf"], dtype=float) + (cx, cy)
        n += 1
        same += classify_mid(gt, lines) == old(gt, lines)
    print(f"定案版 vs 11/5 試算版(GT 頦孔): {same} / {n} 相同")


if __name__ == "__main__":
    {"threshold": threshold, "check": check}[sys.argv[1]]()
