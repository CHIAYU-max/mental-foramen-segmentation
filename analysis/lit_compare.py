"""2026-12-01 和文獻比較用的兩項分析(CPU,只讀已存結果;使用者要求)

(A) 風險-覆蓋率(selective prediction 的報法,Geifman & El-Yaniv;分割版見 Borges et al. 2024):
    依模型分歧度 u(pano_uncertainty.py --post lcc,5 種子;CV 每張 5 個成員、測試 25 個)由低到高保留 ROI,
    風險 = 沒命中(1 − mf_hit_1R)。報 AURC(各覆蓋率風險的平均)、oracle AURC(照真正對錯排序)、E-AURC = AURC − oracle、
    隨機排序 = 整體風險;另報以 1 − mf Dice 當風險的版本。CI: CV 以 folds.csv 的組、測試以來源全景片編號為組 bootstrap 2000 次。
    並在「覆蓋率 = 人工判定看得出頦孔的比例」時,比較兩種挑法: 模型分歧度最低的 vs 人工判定看得出來的(文獻排除看不出頦孔的做法)。
(B) 模擬文獻的排除規則: 同一批預測,分別報 全部 / 只留看得出頦孔(Tromsø7、Diagnostics 2025 排除認不出頦孔的影像)的命中與 Dice,
    說明我們的數字和排除後的文獻數字差多少。

輸出: compare_results/lit_compare/summary.md
"""
import csv
import random
from collections import defaultdict

import numpy as np

from stage2.compare_yolo_unet import ROOT

BASE = ROOT / "compare_results" / "kfold_pano_mf_559"
OUT = ROOT / "compare_results" / "lit_compare"
N_BOOT = 2000


def load():
    groups = {r["stem"]: r["group"] for r in csv.DictReader(open(BASE / "folds.csv", newline=""))}
    rows = []
    for r in csv.DictReader(open(BASE / "uncertainty_per_roi_lcc.csv", newline="")):
        g = groups[r["stem"]] if r["setting"] == "cv" else r["stem"].split("_")[0]
        rows.append({"setting": r["setting"], "stem": r["stem"], "group": g, "u": float(r["u"]),
                     "hit": float(r["hit"]), "dice": float(r["dice"]), "visible": int(r["mf_visible"])})
    return rows


def aurc(score, risk):
    # 依 score 由低到高保留;同分照原順序(穩定排序)。回傳 (AURC, oracle AURC)
    order = np.argsort(score, kind="stable")
    r = risk[order]
    k = np.arange(1, len(r) + 1)
    a = float(np.mean(np.cumsum(r) / k))
    o = np.sort(risk)
    return a, float(np.mean(np.cumsum(o) / k))


def boot(rows, fn, seed=0):
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    keys = list(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(N_BOOT):
        sample = [r for k in (rng.choice(keys) for _ in keys) for r in by[k]]
        vals.append(fn(sample))
    vals = np.array(vals)
    return np.percentile(vals, 2.5, axis=0), np.percentile(vals, 97.5, axis=0)


def metrics(rows, risk_key):
    u = np.array([r["u"] for r in rows])
    risk = 1 - np.array([r[risk_key] for r in rows])
    a, o = aurc(u, risk)
    return np.array([a, o, a - o, risk.mean()])


def select_compare(rows):
    # 覆蓋率 = 看得出頦孔的比例;模型分歧度最低的同樣張數 vs 看得出來的
    vis = [r for r in rows if r["visible"] == 1]
    n = len(vis)
    low_u = sorted(rows, key=lambda r: r["u"])[:n]
    return np.array([np.mean([r["hit"] for r in vis]), np.mean([r["hit"] for r in low_u]),
                     np.mean([r["dice"] for r in vis]), np.mean([r["dice"] for r in low_u]),
                     len({r["stem"] for r in vis} & {r["stem"] for r in low_u}) / n])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load()
    L = ["# 和文獻比較: 風險-覆蓋率與模擬排除規則(lit_compare.py)\n",
         "預測 = U-Net R34/512 主結果 5 種子多數決 + lcc(CV 每張 5 個成員、測試 25 個,同 `uncertainty_per_roi_lcc.csv`);",
         "u = 成員與多數決的平均 1 − IoU(不需要 GT);看得出頦孔 = `visibility_grading/visibility.csv`(使用者判定)。",
         f"95% CI: CV 以組、測試以來源全景片 bootstrap {N_BOOT} 次。\n"]

    L += ["## (A) 風險-覆蓋率\n",
          "| 集合 | 風險 | n | 整體風險(= 隨機排序的 AURC) | AURC(依 u)[95% CI] | oracle AURC | E-AURC [95% CI] |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for setting in ("cv", "test"):
        sub = [r for r in rows if r["setting"] == setting]
        for key, name in (("hit", "沒命中"), ("dice", "1 − mf Dice")):
            m = metrics(sub, key)
            lo, hi = boot(sub, lambda s: metrics(s, key))
            L.append(f"| {setting} | {name} | {len(sub)} | {m[3]:.4f} | {m[0]:.4f} [{lo[0]:.4f}, {hi[0]:.4f}] | {m[1]:.4f} | "
                     f"{m[2]:.4f} [{lo[2]:.4f}, {hi[2]:.4f}] |")
    L += ["\n- AURC 越低越好;E-AURC 是和「完美排序」的差距。AURC 低於整體風險越多,代表 u 越能把錯的排到後面。\n",
          "### 同樣覆蓋率下: 模型分歧度挑 vs 人工判定看得出頦孔(文獻的排除做法)\n",
          "| 集合 | 保留張數(= 看得出的張數)/ 全部 | 命中: 看得出的 | 命中: u 最低的 | 差 [95% CI] | Dice: 看得出的 | Dice: u 最低的 | 兩組重疊 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for setting in ("cv", "test"):
        sub = [r for r in rows if r["setting"] == setting]
        m = select_compare(sub)
        lo, hi = boot(sub, lambda s: select_compare(s)[1] - select_compare(s)[0])
        n = sum(r["visible"] for r in sub)
        L.append(f"| {setting} | {n} / {len(sub)}({100 * n / len(sub):.0f}%) | {100 * m[0]:.1f}% | {100 * m[1]:.1f}% | "
                 f"{100 * (m[1] - m[0]):+.1f} 點 [{100 * lo:+.1f}, {100 * hi:+.1f}] | {m[2]:.3f} | {m[3]:.3f} | {100 * m[4]:.0f}% |")
    L.append("\n- 差 = u 最低的 − 看得出的;bootstrap 每次重新決定保留張數(= 該樣本看得出的張數)。")

    L += ["\n## (B) 模擬文獻的排除規則(同一批預測)\n",
          "| 集合 | 規則 | n | 命中 [95% CI] | mf Dice [95% CI] |", "| --- | --- | --- | --- | --- |"]
    for setting in ("cv", "test"):
        sub = [r for r in rows if r["setting"] == setting]
        for name, s in (("全部(我們的報法)", sub), ("排除看不出頦孔(Tromsø7 / Diagnostics 2025 的做法)", [r for r in sub if r["visible"] == 1]),
                        ("只看看不出頦孔的(被文獻排除的部分)", [r for r in sub if r["visible"] == 0])):
            f = lambda x: np.array([np.mean([r["hit"] for r in x]), np.mean([r["dice"] for r in x])])
            m = f(s)
            lo, hi = boot(s, f)
            L.append(f"| {setting} | {name} | {len(s)} | {100 * m[0]:.1f}% [{100 * lo[0]:.1f}, {100 * hi[0]:.1f}] | "
                     f"{m[1]:.3f} [{lo[1]:.3f}, {hi[1]:.3f}] |")
    L.append("\n- 文獻排除比例參考: Tromsø7 7,902 個裁切留 5,197(含裁切沒涵蓋下顎、變形、偽影、專家認不出頦孔);Diagnostics 2025 有 198 / 500 張兩側都沒標頦孔、沒標的側不進分析。")
    text = "\n".join(L)
    (OUT / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
