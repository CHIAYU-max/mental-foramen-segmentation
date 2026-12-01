"""2026-12-01 有統計保證的轉介門檻(conformal risk control;使用者要求,CPU,只讀已存遮罩;設計在跑之前寫在這裡)

借鑑: Angelopoulos et al. 的 conformal risk control(CRC,期望值保證)與 learn-then-test / RCPS(以 1 − δ 機率保證);
醫學分割上的用法見 Conformal Lesion Segmentation(arXiv 2510.17897)等。我們的轉介門檻(邊界距離 0.138 / 0.160、分歧度)原本是取開發集百分位,沒有保證。

控制的量 = 「被自動接受而且答錯」佔全部的比例(= 靜默錯誤率);門檻只用 CV(開發集)校正,測試集只驗證。
  (1) 第二階段: 分數 = 模型分歧度 u(5 個種子、同一折;u ≤ λ 才自動接受),答錯 = 5 種子多數決 + lcc 的頦孔沒命中。
      CV: 每個 ROI 用沒看過它的那一折。測試: 為了和 CV 同結構,每一折各自當一次「5 種子集成」(u、命中都只用那一折),5 折結果平均。
  (2) 牙位(中線規則,position_rules.classify_mid / margin_mid,v2 參考線): 單一模型的預測頦孔,分數 = 邊界距離(≥ τ 才自動接受;
      沒有預測頦孔一律轉介),答錯 = 預測頦孔套規則 ≠ GT 頦孔套規則(只量第二階段造成的牙位錯,不含規則本身與標註者的差異)。
      CV: 5 種子 × 沒看過它的那一折;測試: 5 種子 × 5 折各自當一次部署,平均。只用 x4–x6 參考線都在的側(同 position_rules.threshold)。
  α(事先定): 第二階段 0.02、0.03、0.05;牙位 0.01、0.02、0.03。δ = 0.05。
  CRC: λ̂ = 最寬鬆、且 (n·R̂ + 1) / (n + 1) ≤ α 的門檻。UCB: 由最嚴往寬鬆掃,Clopper-Pearson 單側 95% 上界 ≤ α 就繼續,第一次超過就停(固定順序檢定)。
  限制: 同一病人的左右側、同一張全景片不是獨立樣本,保證是近似的;CV(第一、二批)與測試(另一批)分布不同,測試的錯誤本來就較少。
  2026-12-01 看完 (2) 之後加的探索性版本 (3)(不是事先定的): (2) 只看邊界距離時,頦孔整個找錯的側邊界距離反而大,擋不掉。
      (3) 牙位改用和 (1) 相同的 5 種子集成(同一折,多數決 + lcc),先用 (1) 的分歧度門檻 U_GATE = 0.2514(α 0.05 的 UCB 門檻,看 (3) 之前固定)
      擋掉 u 較大的側,剩下的再依邊界距離校正;α 同 (2)。測試集排除 209_Left_roi(EXCLUDE_TEST,同主結果)。
輸出: compare_results/conformal_refer/summary.md
"""
import csv
import json

import cv2
import numpy as np
from scipy.stats import beta

from stage2.compare_yolo_unet import ROOT, load_gt
from stage2.kfold_pano import PROJECT
from stage2.kfold_unet_variants import fold_paths
from stage2.kfold_yolo_unet import K_FOLDS
from stage2.mf_postproc import apply_post
from analysis.pano_uncertainty import disagreement
from analysis.pano_visibility import load_test
from analysis.paper_metrics import image_metrics, read_masks

BASE = ROOT / "compare_results" / PROJECT
OUT = ROOT / "compare_results" / "conformal_refer"
TAGS = ["r34_imagenet_aug"] + [f"r34_imagenet_aug_s{s}" for s in range(1, 5)]
ALPHA_MF = [0.02, 0.03, 0.05]
ALPHA_POS = [0.01, 0.02, 0.03]
DELTA = 0.05
U_GATE = 0.2514


def cp_upper(k, n, delta=DELTA):
    return 1.0 if k >= n else float(beta.ppf(1 - delta, k + 1, n - k))


def calibrate(score, wrong, alpha, accept_low):
    """score: 越「安全」的方向由 accept_low 決定(True: score ≤ t 接受;False: score ≥ t 接受)。
    回傳 (CRC 門檻, UCB 門檻);門檻 None = 一個都不能接受。"""
    s = np.asarray(score, float)
    w = np.asarray(wrong, float)
    n = len(s)
    cands = np.unique(s[np.isfinite(s)])
    order = cands if accept_low else cands[::-1]  # 由最嚴(接受最少)到最寬
    crc = ucb = None
    ucb_alive = True
    for t in order:
        acc = s <= t if accept_low else s >= t
        k = int((acc & (w > 0)).sum())
        if (k + 1) / (n + 1) <= alpha:
            crc = t
        if ucb_alive:
            if cp_upper(k, n) <= alpha:
                ucb = t
            else:
                ucb_alive = False
    return crc, ucb


def apply(score, wrong, t, accept_low):
    s = np.asarray(score, float)
    w = np.asarray(wrong, float)
    if t is None:
        acc = np.zeros(len(s), bool)
    else:
        acc = (s <= t) if accept_low else (s >= t)
        acc &= np.isfinite(s)
    silent = float((acc & (w > 0)).mean())
    return {"accept": float(acc.mean()), "silent": silent, "sel_err": float(w[acc].mean()) if acc.any() else float("nan")}


# ---------------- (1) 第二階段 ----------------
def stage2():
    cal, test = [], {f: [] for f in range(K_FOLDS)}
    for fold in range(K_FOLDS):
        for path in fold_paths(fold, "val", BASE):
            shape = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).shape
            gt = load_gt(path.stem, shape, path.parent.parent / "labels", {})
            if not gt["mf"].any():
                continue
            vote, u = disagreement([read_masks(BASE, "cv", t, fold, path.stem) for t in TAGS])
            hit = image_metrics(apply_post(vote, "lcc"), gt).get("mf_hit_1R", float("nan"))
            if hit == hit:
                cal.append((u, 1 - hit))
    for stem, gt in load_test():
        if not gt["mf"].any():
            continue
        for fold in range(K_FOLDS):
            vote, u = disagreement([read_masks(BASE, "test", t, fold, stem) for t in TAGS])
            hit = image_metrics(apply_post(vote, "lcc"), gt).get("mf_hit_1R", float("nan"))
            if hit == hit:
                test[fold].append((u, 1 - hit))
    return cal, test


# ---------------- (2) 牙位(中線規則) ----------------
def stage3():
    import position.mf_position_eval as ev
    from stage2.kfold_pano import EXCLUDE_TEST
    from position.mf_position import ITEMS_JSON, KEY_CSV
    from position.position_rules import classify_mid, margin_mid

    items = json.loads(ITEMS_JSON.read_text(encoding="utf-8"))["items"]
    sources = {r["stem"]: r for r in csv.DictReader(open(ev.ROI_SOURCES, newline=""))}
    folds = {r["stem"]: int(r["fold"]) for r in csv.DictReader(open(BASE / "folds.csv", newline=""))}
    cal, test = [], {(t, f): [] for t in TAGS for f in range(K_FOLDS)}
    # (3) 5 種子集成: (u, margin, wrong)
    cal_e, test_e = [], {f: [] for f in range(K_FOLDS)}

    def ens(preds, off, lines, ref):
        vote, u = disagreement(preds)
        poly = largest(apply_post(vote, "lcc")["mf"])
        m, w = one(poly, off, lines, ref)
        return (u, m, w)

    def one(poly, off, lines, ref):
        if poly is None:
            return (float("-inf"), 1)  # 沒有預測頦孔: 一律轉介
        p = poly + off
        return (margin_mid(p, lines), int(classify_mid(p, lines) != ref))

    def largest(mask):
        if mask is None or not mask.any():
            return None
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        lab = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cs, _ = cv2.findContours((labels == lab).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)

    for k in csv.DictReader(open(KEY_CSV, newline="")):
        item = items[k["alias"]]
        cx, cy = int(k["crop_x"]), int(k["crop_y"])
        lines = ev.lines_from_item(item, cx, cy, "a")
        if any(q not in lines for q in "456"):
            continue
        ref = classify_mid(np.array(item["mf"], dtype=float) + (cx, cy), lines)
        if ref is None:
            continue
        src = sources.get(k["stem"])
        if src is None or not src["source_pano"]:
            continue
        off = (int(src["x"]), int(src["y"]))
        if k["set"] == "test":
            if k["stem"] in EXCLUDE_TEST:
                continue
            for f in range(K_FOLDS):
                preds = [read_masks(BASE, "test", t, f, k["stem"]) for t in TAGS]
                for t, m in zip(TAGS, preds):
                    test[(t, f)].append(one(largest(m["mf"]), off, lines, ref))
                test_e[f].append(ens(preds, off, lines, ref))
        elif k["stem"] in folds:
            f = folds[k["stem"]]
            preds = [read_masks(BASE, "cv", t, f, k["stem"]) for t in TAGS]
            if any(p is None for p in preds):
                continue
            for m in preds:
                cal.append(one(largest(m["mf"]), off, lines, ref))
            cal_e.append(ens(preds, off, lines, ref))
    return cal, test, cal_e, test_e


def report(title, cal, test_runs, alphas, accept_low, extra=None):
    cs, cw = zip(*cal)
    L = [f"\n## {title}\n", f"校正集(CV)n = {len(cal)},整體錯誤率 {np.mean(cw):.4f};測試: {len(test_runs)} 次部署平均,每次 n = {len(next(iter(test_runs.values())))}。\n",
         "| α | 方法 | 門檻 | CV 接受 | CV 靜默錯誤 | 測試 接受 | 測試 靜默錯誤(各次範圍) | 測試 自動接受中錯誤 | 測試 靜默錯誤 > α 的次數 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows = []
    thresholds = [(a, name, t) for a in alphas for name, t in zip(("CRC", "UCB 95%"), calibrate(cs, cw, a, accept_low))]
    for a, name, t in thresholds + ([(None, extra[0], extra[1])] if extra else []):
        c = apply(cs, cw, t, accept_low)
        res = [apply(*zip(*r), t, accept_low) for r in test_runs.values()]
        sil = [r["silent"] for r in res]
        over = sum(s > a for s in sil) if a is not None else "—"
        L.append(f"| {a if a is not None else '—'} | {name} | {('—' if t is None else f'{t:.4f}')} | {100 * c['accept']:.1f}% | {100 * c['silent']:.2f}% | "
                 f"{100 * np.mean([r['accept'] for r in res]):.1f}% | {100 * np.mean(sil):.2f}%({100 * min(sil):.2f}–{100 * max(sil):.2f}) | "
                 f"{100 * np.nanmean([r['sel_err'] for r in res]):.2f}% | {over} / {len(res)} |")
        rows.append({"part": title, "alpha": a, "method": name, "threshold": t, "cv_accept": c["accept"], "cv_silent": c["silent"],
                     "test_accept": float(np.mean([r["accept"] for r in res])), "test_silent": float(np.mean(sil))})
    return L, rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["# 有統計保證的轉介門檻(conformal_refer.py)\n", "設計與限制見程式開頭(跑之前寫好)。靜默錯誤 = 被自動接受而且答錯 / 全部。\n"]
    cal, test = stage2()
    l, r1 = report("(1) 第二階段: 依模型分歧度 u 接受(答錯 = 頦孔沒命中)", cal, test, ALPHA_MF, True)
    L += l
    cal, test, cal_e, test_e = stage3()
    from position.position_rules import MID_MARGIN
    l, r2 = report("(2) 牙位(中線規則): 依邊界距離接受(答錯 = 和 GT 頦孔套規則不同;沒有預測頦孔一律轉介)", cal, test, ALPHA_POS, False,
                   extra=("現行門檻(開發集第 10 百分位)", MID_MARGIN))
    L += l
    gate = lambda recs: [(m if u <= U_GATE else float("-inf"), w) for u, m, w in recs]
    plain = lambda recs: [(m, w) for u, m, w in recs]
    l, r3 = report("(3a,探索性) 牙位,5 種子集成: 只依邊界距離", plain(cal_e), {f: plain(v) for f, v in test_e.items()}, ALPHA_POS, False,
                   extra=("現行門檻", MID_MARGIN))
    L += l
    l, r4 = report(f"(3b,探索性) 牙位,5 種子集成: 先擋分歧度 u > {U_GATE},再依邊界距離", gate(cal_e), {f: gate(v) for f, v in test_e.items()},
                   ALPHA_POS, False, extra=("分歧度門檻 + 現行邊界門檻", MID_MARGIN))
    L += l
    r2 += r3 + r4
    L.append("\n- CRC 保證的是期望值(多次部署平均 ≤ α);UCB 95% 是單次部署以 95% 機率 ≤ α(比較保守)。")
    text = "\n".join(L)
    (OUT / "summary.md").write_text(text + "\n", encoding="utf-8")
    with open(OUT / "thresholds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r1[0]))
        w.writeheader()
        w.writerows(r1 + r2)
    print(text)


if __name__ == "__main__":
    main()
