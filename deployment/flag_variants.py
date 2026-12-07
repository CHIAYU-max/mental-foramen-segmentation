"""2026-12-06 從同一次部署評分(--root-flag,第二階段與第一階段都相同)的 per_side.csv 重算不同旗標組合的轉介,
寫成新的評分資料夾,再用 score_from_csv.py 統計與配對比較(判準見 EXPERIMENTS.md「2026-12-06 壓力測試、GPU 瘦身版與部署選項」)。
  <src>_noroot  : 32 類 + 牙距(= 新的正式部署版本;應與 score_gap 逐側相同,用來核對)
  <src>_add     : 32 類 + 牙距 + 牙根(R-add)
  <src>_replace : 牙距 + 牙根,不用 32 類旗標(R-replace)
用法: python flag_variants.py score_gap_root
"""
import csv
import shutil
import sys

import deployment.deploy_pipeline as dp

FLAGS = {"noroot": ("flag_fdi", "flag_side", "flag_flip", "flag_gap", "flag_margin"),
         "add": ("flag_fdi", "flag_side", "flag_flip", "flag_gap", "flag_root", "flag_margin"),
         "replace": ("flag_side", "flag_flip", "flag_gap", "flag_root", "flag_margin")}

src = dp.OUT / sys.argv[1]
rows = list(csv.DictReader(open(src / "per_side.csv", newline="", encoding="utf-8")))
for name, flags in FLAGS.items():
    out = dp.OUT / f"{sys.argv[1]}_{name}"
    out.mkdir(exist_ok=True)
    with open(out / "per_side.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            refer = r["pred"] == "" or any(r.get(k, "0") not in ("", "0") for k in flags)
            w.writerow({**r, "refer": int(refer)})
    shutil.copy(src / "per_roi.csv", out / "per_roi.csv")
    print(out)
