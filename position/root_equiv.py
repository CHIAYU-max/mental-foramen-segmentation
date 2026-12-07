"""2026-12-06 即時 flag_root(deploy_pipeline --root-flag)與 root_count.py(items.json 輪廓)在測試側上是否相同(不看標註)。"""
import csv
import json
import sys

import deployment.deploy_pipeline as dp
from position.bidir_count import MP
from position.root_count import anchor, side

items = json.loads((MP / "items.json").read_text(encoding="utf-8"))["items"]
live = {r["alias"]: int(r["flag_root"]) for r in csv.DictReader(open(dp.OUT / sys.argv[1] / "per_side.csv", newline="", encoding="utf-8")) if r["seed"] == "0"}
both = [a for a in live if a in items]
same = sum(live[a] == int(anchor(side(items[a]), 0.03) != "6") for a in both)
print(f"flag_root 即時 vs items.json: 相同 {same} / {len(both)},即時旗標 {sum(live[a] for a in both)} 側")
