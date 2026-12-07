"""2026-12-06 現行部署版本與加速器候選的壓力測試(使用者「好幫我做」;伺服器 CPU,5 種子;判準在跑之前寫進 EXPERIMENTS.md
「2026-12-06 壓力測試、GPU 瘦身版與部署選項」)。

11/14 的 robust_stress.py / robust_defense.py 只測了主模型(R34/512 INT8)。這裡用同一組合成變化(robust_stress.CONDITIONS,
同一個亂數種子規則 default_rng(1000 * seed + 1)、同樣依測試 ROI 順序抽)比較:
  main          主模型 R34/512 INT8 串接式聯集(= robust_stress 的 none,用來對照 11/14 的數字)
  slim          正式部署版本的第二階段(瘦身解碼器 INT8,r34_imagenet_aug_slimhalf)
  slim_median3  slim + 推論前 3×3 中值濾波(--pre median3)
  accel         加速器候選(瘦身 + INT8 1:4 QAT + 11/11 RTL 定點,deploy_pipeline --accel nm14_rtl)
用法: python robust_deploy.py run --variant slim --seed 0 --threads 3   → compare_results/deploy_eval/robust/deploy/<variant>_s<seed>.csv
      python robust_deploy.py merge                                     → summary.md、results.csv、diff.csv
"""
import argparse
import csv
import os
from collections import defaultdict

import cv2
import numpy as np

from stage2.compare_yolo_unet import IMAGES_DIR, ROOT, index_files
from analysis.e2e_seeds import SIDE
from analysis.seed_bootstrap import cluster_test

OUT = ROOT / "compare_results" / "deploy_eval" / "robust" / "deploy"
VARIANTS = ["main", "slim", "slim_median3", "accel"]


class Pre:
    def __init__(self, model, fn):
        self.model, self.fn = model, fn

    def __call__(self, gray):
        return self.model(self.fn(gray))


def run(variant, seed, threads):
    import torch
    torch.set_num_threads(threads)
    import deployment.deploy_pipeline as D
    from analysis.paper_metrics import image_metrics
    from analysis.pano_visibility import load_test
    from analysis.robust_stress import CONDITIONS
    D.CASCADE_OUT = "union"
    paths = index_files((ROOT / IMAGES_DIR).resolve())
    test = [(stem, gt, cv2.imread(str(paths[stem]), cv2.IMREAD_GRAYSCALE)) for stem, gt in load_test() if gt["mf"].any()]
    if variant == "main":
        models = D.load_models(seed, threads)
    elif variant in ("slim", "slim_median3"):
        models = D.load_models(seed, threads, tag=D.DEPLOY_UNET_TAG)
        if variant == "slim_median3":
            models = [Pre(m, lambda im: cv2.medianBlur(im, 3)) for m in models]
    else:
        D.ACCEL = "nm14_rtl"
        models = D.load_models(seed, threads)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.inference_mode():
        for name, fn in CONDITIONS.items():
            rng = np.random.default_rng(1000 * seed + 1)
            for stem, gt, img in test:
                x = fn(img, rng)
                pred, n = D.cascade(models, x, D.Clock())
                m = image_metrics(pred, gt)
                rows.append({"variant": variant, "seed": seed, "condition": name, "stem": stem, "hit": m["mf_hit_1R"],
                             "mf_dice": m["mf_dice"], "mf_found": int(pred["mf"].any()), "models_run": n})
            print(f"{variant} s{seed} {name}: hit {np.mean([r['hit'] for r in rows if r['condition'] == name]):.4f}", flush=True)
    tmp = OUT / f"{variant}_s{seed}.csv.part"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, OUT / f"{variant}_s{seed}.csv")


def cluster_diff(d, rng):
    # d: stem → 差;以全景片為組(stem 去掉左右側),同 robust_stress.py
    clusters = {}
    for stem, v in d.items():
        if v == v:
            c = SIDE.sub("", stem)
            s0, n0 = clusters.get(c, (0.0, 0))
            clusters[c] = (s0 + v, n0 + 1)
    return cluster_test(list(clusters.values()), rng)


def merge():
    from analysis.robust_stress import CONDITIONS
    per = defaultdict(lambda: defaultdict(list))  # (variant, cond) → stem → [(hit, dice, found, n)]
    seeds = defaultdict(set)
    for v in VARIANTS:
        for s in range(5):
            p = OUT / f"{v}_s{s}.csv"
            if not p.exists():
                continue
            seeds[v].add(s)
            for r in csv.DictReader(open(p, newline="")):
                dice = float(r["mf_dice"]) if r["mf_dice"] not in ("", "nan") else np.nan
                per[(v, r["condition"])][r["stem"]].append((float(r["hit"]), dice, float(r["mf_found"]), float(r["models_run"])))
    mean = {k: {stem: np.nanmean(np.array(x, float), axis=0) for stem, x in d.items()} for k, d in per.items()}
    have = [v for v in VARIANTS if len(seeds[v]) == 5]
    rng = np.random.default_rng(0)
    rows, diffs = [], []
    for v in have:
        for c in CONDITIONS:
            d = mean[(v, c)]
            rows.append({"variant": v, "condition": c, "hit": np.mean([x[0] for x in d.values()]), "mf_dice": np.nanmean([x[1] for x in d.values()]),
                         "mf_found": np.mean([x[2] for x in d.values()]), "models_run": np.mean([x[3] for x in d.values()])})
    # 判準 1: 各版本相對主模型的「額外下降」= (v[c] − v[orig]) − (main[c] − main[orig]),逐 ROI
    # 判準 2: slim_median3 − slim(同一條件),逐 ROI
    pairs = [(v, "main", "extra_drop") for v in ("slim", "accel", "slim_median3") if v in have] + \
            ([("slim_median3", "slim", "same_condition")] if {"slim", "slim_median3"} <= set(have) else [])
    for a, b, kind in pairs:
        for c in CONDITIONS:
            if kind == "extra_drop":
                d = {s: (mean[(a, c)][s][0] - mean[(a, "original")][s][0]) - (mean[(b, c)][s][0] - mean[(b, "original")][s][0]) for s in mean[(a, c)]}
            else:
                d = {s: mean[(a, c)][s][0] - mean[(b, c)][s][0] for s in mean[(a, c)]}
            est, lo, hi, p = cluster_diff(d, rng)
            diffs.append({"a": a, "b": b, "kind": kind, "condition": c, "diff": est, "ci_lo": lo, "ci_hi": hi, "p": p,
                          "worse": int(kind == "extra_drop" and est <= -0.02 and hi < 0)})
    for name, data in (("results.csv", rows), ("diff.csv", diffs)):
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    L = ["# 壓力測試: 現行部署版本與加速器候選(robust_deploy.py,測試集 137 ROI,5 種子平均)", "",
         "## 頦孔命中(%)", "", "| 條件 | " + " | ".join(have) + " |", "|---" * (len(have) + 1) + "|"]
    tab = {(r["variant"], r["condition"]): r for r in rows}
    for c in CONDITIONS:
        L.append(f"| {c} | " + " | ".join(f"{100 * tab[v, c]['hit']:.1f}" for v in have) + " |")
    for a, b, kind in pairs:
        title = f"{a} 相對 {b} 的額外下降(點)" if kind == "extra_drop" else f"{a} − {b}(同一條件,點)"
        L += ["", f"## {title}", "", "| 條件 | 差 | 95% CI | p | 判準 |", "|---|---|---|---|---|"]
        for r in diffs:
            if (r["a"], r["b"], r["kind"]) == (a, b, kind) and not (kind == "extra_drop" and r["condition"] == "original"):
                mark = "**明顯變差**" if r["worse"] else ""
                L.append(f"| {r['condition']} | {100 * r['diff']:+.2f} | [{100 * r['ci_lo']:+.2f}, {100 * r['ci_hi']:+.2f}] | {r['p']:.3f} | {mark} |")
    L += ["", f"種子: " + "、".join(f"{v} {sorted(seeds[v])}" for v in VARIANTS)]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "merge"])
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    run(a.variant, a.seed, a.threads) if a.mode == "run" else merge()
