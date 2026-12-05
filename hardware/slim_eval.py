import argparse
import csv
import statistics
from multiprocessing import Pool

import cv2
import numpy as np

from stage2.compare_yolo_unet import GT_DIR, IMAGES_DIR, ROOT, index_files, load_gt
from stage2.kfold_pano import EXCLUDE_TEST, build_groups
from stage2.kfold_unet_variants import fold_paths
from stage2.kfold_yolo_unet import K_FOLDS
from stage2.mf_postproc import OUT_DIR, largest, mf_metrics
from analysis.paper_metrics import SIDE, pixel_metrics, read_masks
from analysis.seed_bootstrap import cluster_test

# 瘦 decoder 與主結果的配對比較(2026-10-31,CPU,只讀已存遮罩): 與 mf_postproc.py 相同的 lcc 流程;
#   每張先對 --seeds 取平均再算 瘦 − 主結果,CV 以 kfold_pano.build_groups 為組、測試以病人為組,同 seed_bootstrap.py。
#   獨立輸出 slim_eval_s<種子>.csv,不動 summary_postproc.csv。
#   2026-10-31 加 --base / --other / --base-project / --project / --name: 同一流程比較任兩組遮罩(量化實驗用),輸出放在 --project、檔名加 --name。
BASE = "r34_imagenet_aug"
SLIM = "r34_imagenet_aug_slimhalf"
DATA = {}


MASKS = {}


def tag_of(model, seed):
    return model if seed == 0 else f"{model}_s{seed}"


def scored(mask_mf, mask_ian, gt):
    return {**mf_metrics(largest(mask_mf), gt["mf"]), "ian_dice": pixel_metrics(mask_ian, gt["ian"])["dice"]}


def run(args):
    model, seed = args
    tag = tag_of(model, seed)
    rows = []
    for fold, stem, gt in DATA["cv"]:
        p = read_masks(MASKS[model], "cv", tag, fold, stem)
        if p is None:  # tq_qat_fx 只跑測試集
            continue
        rows.append({"model": model, "seed": seed, "setting": "cv", "stem": stem, **scored(p["mf"], p["ian"], gt)})
    for stem, gt in DATA["test"]:
        preds = [read_masks(MASKS[model], "test", tag, f, stem) for f in range(K_FOLDS)]
        single = [scored(p["mf"], p["ian"], gt) for p in preds]
        rows.append({"model": model, "seed": seed, "setting": "test single", "stem": stem,
                     **{k: float(np.nanmean([s[k] for s in single if k in s])) for k in single[0]}})
        mf = sum(p["mf"].astype(int) for p in preds) > K_FOLDS / 2
        ian = sum(p["ian"].astype(int) for p in preds) > K_FOLDS / 2
        rows.append({"model": model, "seed": seed, "setting": "test ensemble", "stem": stem, **scored(mf, ian, gt)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--other", default=SLIM)
    parser.add_argument("--base-project", default=OUT_DIR.name)
    parser.add_argument("--project", default=OUT_DIR.name)
    parser.add_argument("--name", default="")
    args = parser.parse_args()
    base, slim = args.base, args.other
    MASKS[base], MASKS[slim] = ROOT / "compare_results" / args.base_project, ROOT / "compare_results" / args.project
    out_dir, name = MASKS[slim], f"{args.name}_" if args.name else ""
    for fold in range(K_FOLDS):
        for path in fold_paths(fold, "val", OUT_DIR):
            shape = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).shape
            DATA.setdefault("cv", []).append((fold, path.stem, load_gt(path.stem, shape, path.parent.parent / "labels", {})))
    test_gt = (ROOT / GT_DIR).resolve()
    for stem, path in index_files((ROOT / IMAGES_DIR).resolve()).items():
        if stem not in EXCLUDE_TEST:
            shape = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).shape
            DATA.setdefault("test", []).append((stem, load_gt(stem, shape, test_gt, {})))
    with Pool(8) as pool:
        rows = [r for part in pool.map(run, [(m, s) for m in (base, slim) for s in args.seeds]) for r in part]
    with open(out_dir / f"slim_eval_{name}s{''.join(map(str, args.seeds))}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "seed", "setting", "stem", "mf_dice", "mf_predicted", "mf_hit_1R", "ian_dice"])
        writer.writeheader()
        writer.writerows(rows)

    cv_stems = [r["stem"] for r in rows if r["setting"] == "cv" and r["model"] == base and r["seed"] == args.seeds[0]]
    groups, _, _, _ = build_groups(cv_stems)
    cluster_cv = {s: i for i, members in enumerate(groups) for s in members}
    rng = np.random.default_rng(0)
    summary = []
    print(f"種子 {args.seeds};差 = 瘦 − 主結果")
    for setting in ("cv", "test single", "test ensemble"):
        for key in ("mf_hit_1R", "mf_dice", "ian_dice"):
            table = {}
            for r in rows:
                if r["setting"] == setting and key in r and r[key] == r[key]:
                    table.setdefault(r["stem"], {}).setdefault(r["model"], []).append(r[key])
            pairs = {s: (statistics.mean(v[base]), statistics.mean(v[slim])) for s, v in table.items() if base in v and slim in v}
            if not pairs:
                continue
            clusters = {}
            for stem, (a, b) in pairs.items():
                c = cluster_cv[stem] if setting == "cv" else SIDE.sub("", stem)
                s, n = clusters.get(c, (0.0, 0))
                clusters[c] = (s + b - a, n + 1)
            est, low, high, p = cluster_test(list(clusters.values()), rng)
            gain = sum(1 for a, b in pairs.values() if b > a) if key == "mf_hit_1R" else ""
            lost = sum(1 for a, b in pairs.values() if b < a) if key == "mf_hit_1R" else ""
            summary.append({"setting": setting, "metric": key, "base": np.mean([a for a, _ in pairs.values()]),
                            "slim": np.mean([b for _, b in pairs.values()]), "diff": est, "ci_low": low, "ci_high": high,
                            "p": p, "n": len(pairs), "gain": gain, "lost": lost})
            print(f"{setting:14s}{key:10s} 主 {np.mean([a for a, _ in pairs.values()]):.4f} 瘦 {np.mean([b for _, b in pairs.values()]):.4f} "
                  f"差 {est:+.4f} [{low:+.4f}, {high:+.4f}] p {p:.4f} n {len(pairs)} 得/失 {gain}/{lost}")

    # 串接式(cascade_stats.py 的輸出): 兩個模型都用先 2 折、tau 0.5、交集
    tables = [{r["stem"]: r for r in csv.DictReader(open(MASKS[m] / f"cascade_stats_{m}.csv"))} for m in (base, slim)]
    for key, metric in (("cascade_hit", "mf_hit_1R"), ("cascade_dice", "mf_dice")):
        clusters = {}
        for stem, r in tables[0].items():
            c = SIDE.sub("", stem)
            s, n = clusters.get(c, (0.0, 0))
            clusters[c] = (s + float(tables[1][stem][key]) - float(r[key]), n + 1)
        est, low, high, p = cluster_test(list(clusters.values()), rng)
        a = np.mean([float(r[key]) for r in tables[0].values()])
        b = np.mean([float(r[key]) for r in tables[1].values()])
        summary.append({"setting": "test cascade", "metric": metric, "base": a, "slim": b, "diff": est, "ci_low": low,
                        "ci_high": high, "p": p, "n": len(tables[0]), "gain": "", "lost": ""})
        print(f"test cascade  {metric:10s} 主 {a:.4f} 瘦 {b:.4f} 差 {est:+.4f} [{low:+.4f}, {high:+.4f}] p {p:.4f}")
    with open(out_dir / f"slim_eval_{name}summary_s{''.join(map(str, args.seeds))}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
