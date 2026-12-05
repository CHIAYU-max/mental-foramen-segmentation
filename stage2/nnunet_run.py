"""2026-12-02 nnU-Net v2 2D 當外部基準(方向 D;使用者要求「排剛剛說可能有用的訓練」;設計與判準在 run_ssl_nnunet.sh 開頭)

問題: 我們自己的訓練配方(R34 U-Net、100 epoch、strong 增強)有沒有漏掉「標準配方」拿得到的分數?
      nnU-Net Revisited(MICCAI 2024)的結論是調好的 CNN U-Net 配方仍是最強基準,所以拿它來對照。
做法(全部照 nnU-Net 預設,只改兩處並寫明):
  - 資料: 與主結果相同的 559 張 CV ROI、相同的 5 折(splits_final.json 直接寫我們的切分)、相同的 137 張測試 ROI;
    標註 = 與 kfold_yolo_unet.to_tensors 相同的類別圖(0 背景、1 mf、2 ian;重疊處為 ian),原始解析度,PNG。
  - nnUNetv2_plan_and_preprocess -c 2d -pl nnUNetPlannerResEncM(nnU-Net Revisited 建議的 ResEnc 預設,自動決定 patch / batch /
    網路深度;舊的預設 PlainConvUNet 規劃 nnU-Net 已不再建議),nnUNetv2_train 2d -p nnUNetResEncUNetMPlans。
  - 改 1: 訓練長度用 nnUNetTrainer_100epochs(預設 1000;每 epoch 250 iteration,100 epoch = 25k iteration、batch 14,
    約是我們每折的 4.5 倍 iteration / 7.8 倍樣本)。12/2 試跑: 與其他 GPU 工作共用時 1 epoch 238 s,單獨估約 120 s,
    250 epoch 五折要 40 h 以上,所以改 100(約 17 h)。
  - 改 2: torch 2.9.1 不在 nnunetv2 允許的版本內(它排除 2.9.*,問題在 3D 卷積),以 --no-deps 安裝在 ~/venvs/nnunet。
  - 推論照預設(含鏡像 TTA)。CV = 該折模型對該折驗證集(nnU-Net 訓練結束時的 validation 輸出);測試 = 各折模型分別預測。
  - 輸出寫成我們的位元旗標遮罩: compare_results/kfold_pano_mf_559/masks/{cv,test}/nnunet_2d/fold<k>/<stem>.png,
    之後用 arch_prior_eval.py 評分(頦孔 lcc,同 12/1 判準)。
用法: ~/venvs/nnunet/bin/python nnunet_run.py prepare | train <fold> | export | all
"""
import csv
import json
import os
import subprocess
import sys

import cv2
import numpy as np

from stage2.compare_yolo_unet import IMAGES_DIR, NAMES, ROOT, index_files
from stage2.kfold_pano import EXCLUDE_TEST, PROJECT
from stage2.kfold_patient import save_masks
from stage2.kfold_unet_variants import fold_paths
from stage2.kfold_yolo_unet import K_FOLDS, load_samples

PANO = ROOT / "compare_results" / PROJECT

DATASET_ID, DATASET = 801, "Dataset801_MF"
TRAINER, CONF, TAG = "nnUNetTrainer_100epochs", "2d", "nnunet_2d"
PLANNER, PLANS = "nnUNetPlannerResEncM", "nnUNetResEncUNetMPlans"  # nnU-Net Revisited 建議的 ResEnc 預設(M: 約 9–11 GB)
BASE = ROOT / "nnunet_data"
ENV = {**os.environ, "nnUNet_raw": str(BASE / "raw"), "nnUNet_preprocessed": str(BASE / "preprocessed"),
       "nnUNet_results": str(BASE / "results"), "nnUNet_n_proc_DA": "12"}
RAW = BASE / "raw" / DATASET
BIN = os.path.dirname(sys.executable)


def sh(*cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=ENV, check=True)


def label_map(gt, shape):
    m = np.zeros(shape, dtype=np.uint8)
    for c, cls in NAMES.items():
        m[gt[cls]] = c + 1
    return m


def prepare():
    (RAW / "imagesTr").mkdir(parents=True, exist_ok=True)
    (RAW / "labelsTr").mkdir(parents=True, exist_ok=True)
    (RAW / "imagesTs").mkdir(parents=True, exist_ok=True)
    rows, splits, case_of = [], [], {}
    for fold in range(K_FOLDS):
        for path, image, gt in load_samples(fold_paths(fold, "val", PANO)):
            case = f"cv_{len(case_of):04d}"
            case_of[path.stem] = case
            cv2.imwrite(str(RAW / "imagesTr" / f"{case}_0000.png"), image)
            cv2.imwrite(str(RAW / "labelsTr" / f"{case}.png"), label_map(gt, image.shape))
            rows.append({"case": case, "stem": path.stem, "set": "cv", "fold": fold})
    for fold in range(K_FOLDS):
        val = [case_of[p.stem] for p in fold_paths(fold, "val", PANO)]
        train = [case_of[p.stem] for p in fold_paths(fold, "train", PANO)]
        assert not set(val) & set(train)
        splits.append({"train": train, "val": val})
    test = {s: p for s, p in index_files((ROOT / IMAGES_DIR).resolve()).items() if s not in EXCLUDE_TEST}
    for i, (stem, path) in enumerate(sorted(test.items())):
        case = f"ts_{i:04d}"
        cv2.imwrite(str(RAW / "imagesTs" / f"{case}_0000.png"), cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
        rows.append({"case": case, "stem": stem, "set": "test", "fold": ""})
    labels = {"background": 0, **{cls: c + 1 for c, cls in NAMES.items()}}
    (RAW / "dataset.json").write_text(json.dumps({"channel_names": {"0": "gray"}, "labels": labels, "numTraining": len(case_of),
                                                   "file_ending": ".png"}, indent=1))
    with open(BASE / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "stem", "set", "fold"])
        w.writeheader()
        w.writerows(rows)
    print(f"CV {len(case_of)} 張(各折驗證 {[len(s['val']) for s in splits]}),測試 {len(test)} 張;labels {labels}", flush=True)
    sh(f"{BIN}/nnUNetv2_plan_and_preprocess", "-d", str(DATASET_ID), "-c", CONF, "-pl", PLANNER, "--verify_dataset_integrity")
    (BASE / "preprocessed" / DATASET / "splits_final.json").write_text(json.dumps(splits, indent=1))


def fold_dir(fold):
    return BASE / "results" / DATASET / f"{TRAINER}__{PLANS}__{CONF}" / f"fold_{fold}"


def train(fold):
    if (fold_dir(fold) / "checkpoint_final.pth").exists() and (fold_dir(fold) / "validation").exists():
        print(f"[已完成] fold {fold}", flush=True)
    else:
        resume = ["--c"] if (fold_dir(fold) / "checkpoint_latest.pth").exists() else []
        sh(f"{BIN}/nnUNetv2_train", str(DATASET_ID), CONF, str(fold), "-tr", TRAINER, "-p", PLANS, *resume)
    out = BASE / "test_pred" / f"fold_{fold}"
    if not out.exists() or len(list(out.glob("*.png"))) < len(list((RAW / "imagesTs").glob("*.png"))):
        sh(f"{BIN}/nnUNetv2_predict", "-i", str(RAW / "imagesTs"), "-o", str(out), "-d", str(DATASET_ID), "-c", CONF,
           "-f", str(fold), "-tr", TRAINER, "-p", PLANS)


def export():
    cases = list(csv.DictReader(open(BASE / "cases.csv", newline="")))
    n = 0
    for fold in range(K_FOLDS):
        for r in cases:
            if r["set"] == "cv" and int(r["fold"]) != fold:
                continue
            src = (fold_dir(fold) / "validation" if r["set"] == "cv" else BASE / "test_pred" / f"fold_{fold}") / f"{r['case']}.png"
            lab = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
            if lab is None:
                raise SystemExit(f"缺少預測 {src}")
            masks = {cls: lab == c + 1 for c, cls in NAMES.items()}
            save_masks(masks, PANO / "masks" / r["set"] / TAG / f"fold{fold}" / f"{r['stem']}.png")
            n += 1
    print(f"匯出 {n} 張遮罩到 {PANO / 'masks'}/{{cv,test}}/{TAG}", flush=True)


def main():
    sys.stdout.reconfigure(line_buffering=True)
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare()
    elif cmd == "train":
        train(int(sys.argv[2]))
    elif cmd == "export":
        export()
    elif cmd == "all":
        if not (BASE / "preprocessed" / DATASET / "splits_final.json").exists():
            prepare()
        for k in range(K_FOLDS):
            train(k)
        export()


if __name__ == "__main__":
    main()
