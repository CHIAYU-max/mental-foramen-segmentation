"""2026-12-01 架構與輸入的評估(CPU,讀已存遮罩;輸出 compare_results/arch_prior/summary.md、per_roi.csv)

比較 kfold_pano 的 --unet-config mit_b2_aug(hybrid U-Net)/ r34_imagenet_aug_tooth(牙齒遮罩當輸入)(種子 0)與主結果 r34_imagenet_aug 種子 0。
做法同 quality_train_eval.py: CV = 該折模型、測試 = 五折多數決,頦孔都做 lcc;配對差以 folds.csv 的組 bootstrap 2000 次(測試以來源全景片編號為組)。
事先定的判準(run_arch_prior.sh 開頭): CV 命中差的 95% CI 下界 > 0 才算有改善、才補種子 1–4;測試集只記錄。
"""
import csv
import sys

import cv2
import numpy as np

from stage2.compare_yolo_unet import GT_DIR, IMAGES_DIR, ROOT, index_files, load_gt, pixel_metrics
from stage2.kfold_pano import EXCLUDE_TEST, PROJECT
from stage2.kfold_unet_variants import fold_paths
from stage2.kfold_yolo_unet import K_FOLDS
from stage2.mf_postproc import largest
from analysis.paper_metrics import read_masks
from analysis.pano_visibility import VISIBILITY_CSV
from stage2.quality_methods import group_boot, score

MASKS = ROOT / "compare_results" / PROJECT
OUT = ROOT / "compare_results" / "arch_prior"
BASE = "r34_imagenet_aug"
TAGS = sys.argv[1:] or ["mit_b2_aug", "r34_imagenet_aug_tooth"]
if TAGS and TAGS[0].startswith("--out="):  # 2026-12-01: 其他實驗共用這支評分(例如 --out=heatmap r34_imagenet_aug_heat)
    OUT = ROOT / "compare_results" / TAGS[0].split("=", 1)[1]
    TAGS = TAGS[1:]


def add(row, tag, pred, gt):
    row[tag + "|hit"], row[tag + "|dice"], row[tag + "|type"] = score(largest(pred["mf"]), gt["mf"])
    row[tag + "|ian"] = pixel_metrics(pred["ian"], gt["ian"])["dice"] if gt["ian"].any() else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    folds = {r["stem"]: r for r in csv.DictReader(open(MASKS / "folds.csv", newline=""))}
    visible = {r["stem"]: r["mf_visible"] for r in csv.DictReader(open(VISIBILITY_CSV, newline=""))}
    rows = []
    for fold in range(K_FOLDS):
        for path in fold_paths(fold, "val", MASKS):
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            gt = load_gt(path.stem, img.shape, path.parent.parent / "labels", {})
            if not gt["mf"].any():
                continue
            row = {"setting": "cv", "stem": path.stem, "group": folds[path.stem]["group"], "visible": visible.get(path.stem, "")}
            for tag in [BASE] + TAGS:
                add(row, tag, read_masks(MASKS, "cv", tag, fold, path.stem), gt)
            rows.append(row)
    test_gt = (ROOT / GT_DIR).resolve()
    for stem, path in sorted(index_files((ROOT / IMAGES_DIR).resolve()).items()):
        if stem in EXCLUDE_TEST:
            continue
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        gt = load_gt(stem, img.shape, test_gt, {})
        if not gt["mf"].any():
            continue
        row = {"setting": "test", "stem": stem, "group": stem.split("_")[0], "visible": visible.get(stem, "")}
        for tag in [BASE] + TAGS:
            preds = [read_masks(MASKS, "test", tag, f, stem) for f in range(K_FOLDS)]
            vote = {c: np.sum([p[c] for p in preds], axis=0) > K_FOLDS / 2 for c in ("mf", "ian")}
            add(row, tag, vote, gt)
        rows.append(row)
    with open(OUT / "per_roi.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["# 架構與輸入: hybrid U-Net(MiT-b2)與牙齒遮罩輸入(arch_prior_eval.py,種子 0)\n",
             "判準(事先定): CV 命中差的 95% CI 下界 > 0 才算有改善;測試集只記錄。\n"]
    for setting in ("cv", "test"):
        sub = [r for r in rows if r["setting"] == setting]
        strata = {"全部": sub, "看得出頦孔": [r for r in sub if r["visible"] == "1"], "看不出頦孔": [r for r in sub if r["visible"] == "0"]}
        lines.append(f"\n## {setting}({len(sub)} 個)\n")
        lines.append("| 設定 | 分層 | n | 命中 | 命中差(− 主結果)[95% CI] | p | mf Dice | mf Dice 差 [95% CI] | ian Dice 差 | 沒命中 empty / near / far |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for tag in [BASE] + TAGS:
            for name, s in strata.items():
                if not s:
                    continue
                g = [r["group"] for r in s]
                h = np.array([r[tag + "|hit"] for r in s], float); h0 = np.array([r[BASE + "|hit"] for r in s], float)
                d = np.array([r[tag + "|dice"] for r in s], float); d0 = np.array([r[BASE + "|dice"] for r in s], float)
                ian = np.array([r[tag + "|ian"] for r in s], float); ian0 = np.array([r[BASE + "|ian"] for r in s], float)
                if tag == BASE:
                    hit_ci, dice_ci, ian_d = "— | —", "—", "—"
                else:
                    lo, hi, p = group_boot(h - h0, g)
                    hit_ci = f"{100 * (h - h0).mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] | {p:.3f}"
                    dlo, dhi, _ = group_boot(d - d0, g)
                    dice_ci = f"{(d - d0).mean():+.4f} [{dlo:+.4f}, {dhi:+.4f}]"
                    ian_d = f"{np.nanmean(ian - ian0):+.4f}"
                t = [r[tag + "|type"] for r in s]
                lines.append(f"| {tag} | {name} | {len(s)} | {100 * h.mean():.2f}% | {hit_ci} | {d.mean():.4f} | {dice_ci} | {ian_d} | "
                             f"{t.count('empty')} / {t.count('near')} / {t.count('far')} |")
    text = "\n".join(lines)
    (OUT / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
