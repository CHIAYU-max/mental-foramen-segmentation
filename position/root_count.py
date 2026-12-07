"""2026-12-02 牙根數當第一大臼齒錨點(CPU,使用者要求「好幫我嘗試」;接 bidir_count.py,只用非測試集,測試集不看)

bidir_count.py 用牙冠寬度認大臼齒失敗(全景片上小臼齒重疊、旋轉,寬度量不準)。這裡改用牙根數: 第一大臼齒兩根、小臼齒一根。
  每顆牙(items.json 現行輪廓填滿): 像素主軸(指向咬合面)→ 牙根 = 主軸上靠根尖那一半。
  在牙根長度的 30%、45%、60%(從牙頸往根尖)三個橫切面上,沿垂直主軸方向數連續像素段;兩段之間的空隙 ≥ g × 牙冠寬才算分開。
  兩根 = 三個切面中至少兩個切到 ≥ 2 段。
  錨點 x6' = 現行 FDI 序從第 4 顆起,第一顆兩根的牙;旗標 = x6' 不存在或不是 x6。
  另一個較寬鬆的版本: 錨點 = 第一顆「兩根 或 寬度比前一顆 ≥ 1.35」的牙(寬度門檻沿用 bidir_count 誤標最少的 T)。
門檻 g 只用正常牙定: 正常牙誤標 ≤ 3% 的 g 中,取缺牙抓到最多者之前,先只看正常牙 — 規則: 正常牙誤標最少的 g(同分取較小 g)。
報告同 bidir_count;另報正常牙 x4 / x5 / x6 被判成兩根的比例(輪廓本身分不分得出牙根)。
輸出: compare_results/root_count/summary.md、per_side.csv
"""
import csv
import json

import cv2
import numpy as np

from position.bidir_count import FLAGS, MP, crown_width, fmt, rates
from stage2.compare_yolo_unet import ROOT
from position.gap_flag import THR as GAP_THR, gap_ratio

OUT = ROOT / "compare_results" / "root_count"
LEVELS = (0.30, 0.45, 0.60)
GRID = (0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20)


def root_profile(poly):
    # 回傳 (牙冠寬, 每個切面的空隙列表〔單位 px〕);失敗回傳 None
    p = np.array(poly, np.int32)
    x0, y0 = p.min(0)
    m = np.zeros((p[:, 1].max() - y0 + 3, p[:, 0].max() - x0 + 3), np.uint8)
    cv2.fillPoly(m, [p - (x0, y0) + 1], 1)
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return None
    pts = np.stack([xs, ys], 1).astype(float)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    v = vt[0] if vt[0][1] < 0 else -vt[0]
    n = np.array([-v[1], v[0]])
    a = (pts - c) @ v
    b = (pts - c) @ n
    crown = b[a > 0]
    cw = float(np.percentile(crown, 95) - np.percentile(crown, 5)) if len(crown) > 15 else None
    root_len = -a.min()
    gaps = []
    for lv in LEVELS:
        s = np.sort(np.round(b[np.abs(a + lv * root_len) < 1.0]))
        if len(s) < 3:
            gaps.append([])
            continue
        d = np.diff(s)
        gaps.append([float(x - 1) for x in d if x > 1])
    return cw, gaps


def two_roots(prof, g):
    if prof is None or not prof[0]:
        return False
    cw, gaps = prof
    return sum(any(x >= g * cw for x in gl) for gl in gaps) >= 2


def side(item):
    teeth = item["teeth"]
    teeth = eval(teeth) if isinstance(teeth, str) else teeth
    q = str(item["quadrant"])
    S = {}
    for t in teeth:
        if t["fdi"][0] == q and t["fdi"][1] not in S:
            S[t["fdi"][1]] = root_profile(t["poly"])
    return [(k, S[k]) for k in sorted(S, key=int)]


def anchor(prof, g, wT=None):
    for (k0, p0), (k1, p1) in zip(prof, prof[1:]):
        if int(k1) < 4:
            continue
        if two_roots(p1, g):
            return k1
        if wT and p0 and p1 and p0[0] and p1[0] and p1[0] / p0[0] >= wT:
            return k1
    return None


def main():
    items = json.loads((MP / "items.json").read_text(encoding="utf-8"))["items"]
    key = {r["alias"]: r for r in csv.DictReader(open(MP / "key.csv", newline=""))}
    lab = {r["alias"]: r["position"] for r in csv.DictReader(open(MP / "dev_abnormal" / "labels_rater.csv", newline="", encoding="utf-8-sig"))}
    f32 = {r["alias"]: int(r["flag"]) for r in csv.DictReader(open(FLAGS, newline="", encoding="utf-8")) if r["model"].startswith("原本")}
    rows = []
    for a, grp in lab.items():
        if grp not in "NMW" or key[a]["set"] == "test" or a not in items:
            continue
        gr = gap_ratio(items[a])
        rows.append({"alias": a, "group": grp, "prof": side(items[a]), "f32": f32.get(a, 0), "gap": int(gr is not None and gr >= GAP_THR)})
    N = [r for r in rows if r["group"] == "N"]

    L = ["# 牙根數錨點(root_count.py,非測試集,測試集不看)", "",
         "## 輪廓分不分得出牙根(正常牙被判成兩根的比例)", "", "| g(空隙 / 牙冠寬) | x4 | x5 | x6 | x7 |", "| --- | --- | --- | --- | --- |"]
    for g in GRID:
        cells = []
        for k in "4567":
            ps = [dict(r["prof"]).get(k) for r in N if k in dict(r["prof"])]
            cells.append(f"{100 * np.mean([two_roots(p, g) for p in ps]):.0f}%")
        L.append(f"| {g:.2f} | " + " | ".join(cells) + " |")

    L += ["", "## 錨點旗標(錨點 ≠ x6 → 轉介)", "", "| 版本 | g | 正常牙誤標 | 缺牙抓到 | 編號錯抓到 |", "| --- | --- | --- | --- | --- |"]
    best = {}
    for name, wT in (("只看牙根", None), ("牙根 或 寬度比 1.35", 1.35)):
        res = []
        for g in GRID:
            d = rates(rows, lambda r: anchor(r["prof"], g, wT) != "6")
            res.append((d["N"][0], g, d))
            L.append(f"| {name} | {g:.2f} | {d['N'][0]} / {d['N'][1]} | {d['M'][0]} / {d['M'][1]} | {d['W'][0]} / {d['W'][1]} |")
        best[name] = min(res, key=lambda x: (x[0], x[1]))[1]
    L += ["", "## 與現行旗標合併(各版本取正常牙誤標最少的 g,只用正常牙選)", "", "| 旗標 | 抓到(N = 誤標) |", "| --- | --- |",
          f"| 32 類旗標(現行) | {fmt(rates(rows, lambda r: r['f32']))} |",
          f"| 32 類 或 牙距 | {fmt(rates(rows, lambda r: r['f32'] or r['gap']))} |"]
    miss = [r for r in rows if r["group"] in "MW" and not r["f32"] and not r["gap"]]
    for name, wT in (("只看牙根", None), ("牙根 或 寬度比 1.35", 1.35)):
        g = best[name]
        fl = lambda r: anchor(r["prof"], g, wT) != "6"
        L.append(f"| {name}(g {g}) | {fmt(rates(rows, fl))} |")
        L.append(f"| 32 類 或 牙距 或 {name} | {fmt(rates(rows, lambda r: r['f32'] or r['gap'] or fl(r)))} |")
        L.append(f"| 牙距 或 {name}(不用 32 類) | {fmt(rates(rows, lambda r: r['gap'] or fl(r)))} |")
        L.append(f"| ↳ 32 類與牙距都漏掉的 {len(miss)} 側中抓回 | {sum(fl(r) for r in miss)} |")
    L += ["", "說明: g 只用正常牙選;同一批非測試集之前已用來設計其他旗標。要採用需事先定判準,在第二批或測試集只驗證一次。"]

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "per_side.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["alias", "group", "f32", "gap"] + [f"anchor_g{g}" for g in GRID])
        for r in rows:
            w.writerow([r["alias"], r["group"], r["f32"], r["gap"]] + [anchor(r["prof"], g) for g in GRID])
    text = "\n".join(L)
    (OUT / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
