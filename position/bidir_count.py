"""2026-12-02 雙向數牙(第一大臼齒錨點)一致性旗標(CPU,使用者要求「幫我試雙向數牙」;只用非測試集,測試集不看)

想法: 現行 FDI 是從中線往遠心數(第 4、5、6 顆 = x4、x5、x6),中間少一顆而空隙合起來時整排錯一號,牙距旗標也看不出來。
另一個方向: 從第一大臼齒往前數。第一大臼齒用形狀認: 牙冠近遠心寬度比前一顆(第二小臼齒)明顯大一截。
  w = 牙冠寬: 填滿輪廓,取像素主軸;牙冠 = 主軸上靠咬合面(影像上方)那一半的像素;寬 = 垂直主軸方向的第 95 − 第 5 百分位。
  錨點 x6' = 由近心往遠心(現行 FDI 序 2、3、4…),第一個 w[i] / w[i−1] ≥ T 的牙。
  旗標 = x6' 不存在,或 x6' 不是現行編號的 x6(前後不一致 = 中間多 / 少一顆,或中線數錯)。
另報兩個單純的寬度比旗標(對照): r5 = w5 / w4 太大(x5 像大臼齒)、r6 = w6 / w5 太小(x6 不像大臼齒)。

門檻只用正常牙(N)定、不看異常側: T 取正常牙「旗標比例」≤ 3% 的最大 T(即正常牙的 w6 / w5 第 3 百分位附近,另加錨點跑錯的情形);
r5、r6 取正常牙第 99 / 第 1 百分位。所以異常側的抓到率沒有用異常標註挑門檻的樂觀偏差(特徵與規則是事先想好的,不是看漏掉的側挑的)。
報: 正常牙誤標、缺牙(M)/ 編號錯(W)抓到率;單獨、與 32 類旗標合併、再加牙距旗標(1.8)合併;32 類旗標漏掉的異常側抓回幾側。
資料: 非測試集異常牙標註(dev_abnormal,N / M / W;X 排除)、items.json 現行牙齒輪廓。
輸出: compare_results/bidir_count/summary.md、per_side.csv
"""
import csv
import json

import cv2
import numpy as np

from stage2.compare_yolo_unet import ROOT
from position.gap_flag import THR as GAP_THR, gap_ratio

MP = ROOT / "mf_position"
FLAGS = ROOT / "compare_results" / "teeth32_adapt" / "per_side_dev18.csv"
OUT = ROOT / "compare_results" / "bidir_count"
NORMAL_RATE = 0.03


def crown_width(poly):
    p = np.array(poly, np.int32)
    x0, y0 = p.min(0)
    m = np.zeros((p[:, 1].max() - y0 + 3, p[:, 0].max() - x0 + 3), np.uint8)
    cv2.fillPoly(m, [p - (x0, y0) + 1], 1)
    ys, xs = np.nonzero(m)
    if len(xs) < 30:
        return None
    pts = np.stack([xs, ys], 1).astype(float)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    v = vt[0] if vt[0][1] < 0 else -vt[0]  # 主軸指向影像上方(下顎牙的咬合面)
    n = np.array([-v[1], v[0]])
    a = (pts - c) @ v
    crown = pts[a > 0]
    if len(crown) < 15:
        return None
    w = (crown - c) @ n
    return float(np.percentile(w, 95) - np.percentile(w, 5))


def side_widths(item):
    teeth = item["teeth"]
    teeth = eval(teeth) if isinstance(teeth, str) else teeth  # items.json 存成 Python 字面值字串
    q = str(item["quadrant"])
    S = {}
    for t in teeth:
        if t["fdi"][0] == q and t["fdi"][1] not in S:
            S[t["fdi"][1]] = crown_width(t["poly"])
    return [(k, S[k]) for k in sorted(S, key=int)]


def anchor(ws, T):
    # 由近心往遠心,第一個寬度比前一顆大 T 倍以上的牙(從第 4 顆起找,避開門牙 / 犬齒)
    for (k0, w0), (k1, w1) in zip(ws, ws[1:]):
        if int(k1) >= 4 and w0 and w1 and w1 / w0 >= T:
            return k1
    return None


def rates(rows, flag):
    out = {}
    for g in "NMW":
        s = [r for r in rows if r["group"] == g]
        out[g] = (sum(flag(r) for r in s), len(s))
    return out


def fmt(d):
    return "、".join(f"{g} {k} / {n}" for g, (k, n) in d.items())


def main():
    items = json.loads((MP / "items.json").read_text(encoding="utf-8"))["items"]
    key = {r["alias"]: r for r in csv.DictReader(open(MP / "key.csv", newline=""))}
    lab = {r["alias"]: r["position"] for r in csv.DictReader(open(MP / "dev_abnormal" / "labels_rater.csv", newline="", encoding="utf-8-sig"))}
    f32 = {r["alias"]: int(r["flag"]) for r in csv.DictReader(open(FLAGS, newline="", encoding="utf-8")) if r["model"].startswith("原本")}
    rows = []
    for a, g in lab.items():
        if g not in "NMW" or key[a]["set"] == "test" or a not in items:
            continue
        ws = side_widths(items[a])
        W = dict(ws)
        gr = gap_ratio(items[a])
        rows.append({"alias": a, "group": g, "ws": ws, "has6": "6" in W,
                     "r5": (W["5"] / W["4"]) if W.get("4") and W.get("5") else None,
                     "r6": (W["6"] / W["5"]) if W.get("5") and W.get("6") else None,
                     "f32": f32.get(a, 0), "gap": int(gr is not None and gr >= GAP_THR)})

    N = [r for r in rows if r["group"] == "N"]
    # 門檻(只用正常牙)
    grid = np.round(np.arange(1.05, 2.0, 0.01), 2)
    T = None
    for t in grid:
        fr = np.mean([anchor(r["ws"], t) != "6" for r in N])
        if fr <= NORMAL_RATE:
            T = float(t)
    r5_hi = float(np.percentile([r["r5"] for r in N if r["r5"]], 99))
    r6_lo = float(np.percentile([r["r6"] for r in N if r["r6"]], 1))
    for r in rows:
        r["anchor"] = anchor(r["ws"], T) if T else None
        r["bidir"] = int(r["anchor"] != "6")
        r["ratio"] = int((r["r5"] is not None and r["r5"] > r5_hi) or (r["r6"] is not None and r["r6"] < r6_lo) or r["r6"] is None)

    L = ["# 雙向數牙一致性旗標(bidir_count.py,非測試集,測試集不看)", "",
         f"- 側數: " + "、".join(f"{g} {sum(r['group'] == g for r in rows)}" for g in "NMW") + "(X 排除)",
         f"- 門檻(只用正常牙定): 錨點 T = {T}(正常牙旗標 ≤ {int(NORMAL_RATE * 100)}% 的最大值);r5 > {r5_hi:.3f}(正常牙 99 百分位)、r6 < {r6_lo:.3f}(1 百分位)",
         f"- 正常牙 w5 / w4 中位數 {np.median([r['r5'] for r in N if r['r5']]):.2f}、w6 / w5 中位數 {np.median([r['r6'] for r in N if r['r6']]):.2f}", "",
         "| 旗標 | 抓到(N = 誤標) |", "| --- | --- |"]
    combos = [("32 類旗標(現行)", lambda r: r["f32"]),
              ("雙向數牙", lambda r: r["bidir"]),
              ("寬度比(r5 / r6)", lambda r: r["ratio"]),
              ("牙距 1.8", lambda r: r["gap"]),
              ("32 類 或 雙向", lambda r: r["f32"] or r["bidir"]),
              ("32 類 或 牙距", lambda r: r["f32"] or r["gap"]),
              ("32 類 或 雙向 或 牙距", lambda r: r["f32"] or r["bidir"] or r["gap"]),
              ("雙向 或 牙距(不用 32 類)", lambda r: r["bidir"] or r["gap"]),
              ("雙向 或 寬度比 或 牙距(不用 32 類)", lambda r: r["bidir"] or r["ratio"] or r["gap"])]
    for name, f in combos:
        L.append(f"| {name} | {fmt(rates(rows, f))} |")
    miss = [r for r in rows if r["group"] in "MW" and not r["f32"]]
    miss2 = [r for r in rows if r["group"] in "MW" and not r["f32"] and not r["gap"]]
    L += ["", f"- 32 類旗標漏掉的異常側 {len(miss)}(M {sum(r['group'] == 'M' for r in miss)}、W {sum(r['group'] == 'W' for r in miss)}): "
              f"雙向數牙抓回 {sum(r['bidir'] for r in miss)}、寬度比 {sum(r['ratio'] for r in miss)}",
          f"- 32 類與牙距都漏掉的 {len(miss2)}: 雙向數牙抓回 {sum(r['bidir'] for r in miss2)}",
          f"- 雙向數牙的錨點分布(正常牙): " + "、".join(f"{k or '無'}: {sum(r['anchor'] == k for r in N)}" for k in sorted({r['anchor'] for r in N}, key=lambda x: (x is None, x or ""))),
          f"- 雙向數牙的錨點分布(缺牙): " + "、".join(f"{k or '無'}: {sum(r['anchor'] == k for r in rows if r['group'] == 'M')}" for k in sorted({r['anchor'] for r in rows if r['group'] == 'M'}, key=lambda x: (x is None, x or ""))),
          "", "門檻曲線(雙向數牙;T 越大越嚴格認大臼齒):", "", "| T | 正常牙誤標 | 缺牙抓到 | 編號錯抓到 |", "| --- | --- | --- | --- |"]
    for t in (1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.50):
        f = lambda r: anchor(r["ws"], t) != "6"
        d = rates(rows, f)
        L.append(f"| {t:.2f} | {d['N'][0]} / {d['N'][1]} | {d['M'][0]} / {d['M'][1]} | {d['W'][0]} / {d['W'][1]} |")
    L += ["", "說明: 門檻只用正常牙定,異常側抓到率沒有挑門檻的樂觀偏差;但同一批非測試集之前已用來設計 32 類旗標、牙距旗標與多特徵偵測器。",
          "要採用的話: 判準事先定好後,在第二批異常牙標註(mf_position_extra,目前 22 / 300)或測試集上只驗證一次。"]

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "per_side.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["alias", "group", "widths", "r5", "r6", "anchor", "bidir", "ratio", "f32", "gap"])
        for r in rows:
            w.writerow([r["alias"], r["group"], " ".join(f"{k}:{v:.0f}" if v else f"{k}:-" for k, v in r["ws"]),
                        r["r5"], r["r6"], r["anchor"], r["bidir"], r["ratio"], r["f32"], r["gap"]])
    text = "\n".join(L)
    (OUT / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
