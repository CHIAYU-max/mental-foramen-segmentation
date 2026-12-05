import argparse
import csv
import json
import os
import time
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F

from stage2.kfold_unet_variants import augment, fold_paths, to_tensors, val_dice
from stage2.kfold_yolo_unet import UNET_ARGS, dice_loss, load_samples
from hardware.nm_sensitivity import conv_macs, evaluate, sparse_layers, to_14
from stage2.predict_unet import DEVICE
from hardware.qat_fx import OUT, PANO, SIZE
from hardware.qat_int4 import load_fp32

warnings.filterwarnings("ignore")
# 逐層 1:4 的兩個後續實驗(2026-11-21,伺服器 GPU,使用者要求,事先定;見 EXPERIMENTS.md「2026-11-21 逐層 N:M 稀疏敏感度」)。
#   起點同 nm_sensitivity.py: sp24d_ft_fold<k>.pth(45 層 2:4,種子 0)。只用 CV,測試集不看、不存遮罩。
#   greedy: 依單層結果(per_layer.csv)由 mf Dice 掉最少排到最多(同分看命中),一層一層累加改 1:4、不微調,
#     每加一層就評一次;CV 命中比基準掉超過 1 點或 mf Dice 掉超過 0.01 就停,報最後一個合格的集合。
#   finetune --set tolerant|all: 把集合改 1:4 後微調,預算同 sparse24.py(15 epoch、AdamW lr 3e-5 cosine、
#     batch / weight decay 同主結果、strong 增強),每步之後重新套遮罩(原本的 2:4 零與新的 1:4 零);
#     取驗證 Dice 最佳的 epoch(含 epoch 0)。判準: CV 命中比 2:4 基準掉不超過 1 點,且各折驗證 Dice 都 >= 0.6。
SENS = OUT / "nm_sensitivity"


RT = "kfold_pano_mf_559_rt"   # 種子 1–4 的重訓 FP32(補種子,2026-11-10)


def suffix_of(seed=0, rt=False):
    return ("_rt" if rt else "") + (f"_s{seed}" if seed else "")


def load_base(fold, seed=0, rt=False):
    # 2:4 起點: 種子 0 = sp24d_ft_fold<k>;種子 1–4 = sp24d_ft_rt_s<種子>_fold<k>(run_seeds_rt.sh)
    m = load_fp32(seed, fold, RT if rt else None).to(DEVICE)
    m.load_state_dict(torch.load(OUT / "models" / f"sp24d_ft{suffix_of(seed, rt)}_fold{fold}.pth", map_location=DEVICE))
    return m.eval()


def set_14(model, names):
    mods = dict(model.named_modules())
    for n in names:
        mods[n].weight.data = to_14(mods[n].weight.data)


def cv_eval(models, samples, folds):
    per = [evaluate(models[f], samples[f]) for f in folds]
    import numpy as np
    return [np.concatenate([p[i] for p in per]) for i in range(3)]


def paired(a, b, rng, n_boot=2000):
    d = b - a
    bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    import numpy as np
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def greedy(args):
    import numpy as np
    rng = np.random.default_rng(0)
    rows = list(csv.DictReader(open(SENS / "per_layer.csv")))
    order = [r["layer"] for r in sorted(rows, key=lambda r: (-float(r["d_mf_dice"]), -float(r["d_hit_pt"])))]
    samples = {f: load_samples(fold_paths(f, "val", PANO)) for f in args.folds}
    base_models = {f: load_base(f) for f in args.folds}
    macs = conv_macs(base_models[args.folds[0]])
    names = sparse_layers(base_models[args.folds[0]])
    eff_24 = sum(macs[n] / 2 for n in names) + sum(v for n, v in macs.items() if n not in names)
    base = cv_eval(base_models, samples, args.folds)
    states = {f: {k: v.clone() for k, v in base_models[f].state_dict().items()} for f in args.folds}
    chosen, log, start = [], [], time.time()
    for layer in order:
        trial = chosen + [layer]
        for f in args.folds:
            base_models[f].load_state_dict(states[f])
            set_14(base_models[f], trial)
        r = cv_eval(base_models, samples, args.folds)
        dh, lo, hi = paired(base[0], r[0], rng)
        dm = r[1].mean() - base[1].mean()
        saved = sum(macs[n] / 4 for n in trial)
        ok = dh >= -0.01 and dm >= -0.01
        log.append({"step": len(trial), "layer": layer, "d_hit_pt": 100 * dh, "d_hit_lo": 100 * lo, "d_hit_hi": 100 * hi,
                    "d_mf_dice": dm, "d_ian_dice": r[2].mean() - base[2].mean(), "eff_mac_cut": saved / eff_24, "ok": int(ok)})
        print(f"[greedy {len(trial)}] +{layer}: 命中 {100 * dh:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}],mf Dice {dm:+.4f},"
              f"有效 MAC -{saved / eff_24:.1%}{'' if ok else ' → 停'};{time.time() - start:.0f} s", flush=True)
        if not ok:
            break
        chosen = trial
    with open(SENS / "greedy.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    last = [r for r in log if r["ok"]]
    msg = (f"greedy(不微調): 合格 {len(chosen)} 層" + (f",命中 {last[-1]['d_hit_pt']:+.2f} 點,mf Dice {last[-1]['d_mf_dice']:+.4f},"
           f"有效 MAC -{last[-1]['eff_mac_cut']:.1%}" if last else "") + ";層: " + ", ".join(chosen))
    (SENS / "greedy.json").write_text(json.dumps({"chosen": chosen, "log": log}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(msg, flush=True)
    return msg


def finetune(args):
    import numpy as np
    rng = np.random.default_rng(0)
    rows = [] if os.environ.get("DENTAL_UNET_TAG") and args.set == "all" else list(csv.DictReader(open(SENS / "per_layer.csv")))
    SENS.mkdir(parents=True, exist_ok=True)
    if args.set == "tolerant":
        names = [r["layer"] for r in rows if r["tolerant"] == "1"]
    elif os.environ.get("DENTAL_UNET_TAG"):
        # 2026-12-01 其他 U-Net 設定(瘦身解碼器): 「全部」= 2:4 起點裡所有 2:4 的層(主模型時就是 per_layer.csv 的 45 層)
        names = sparse_layers(load_base(args.folds[0], args.seed, args.rt))
        print(f"{len(names)} 層改 1:4(偵測自 2:4 起點)", flush=True)
    else:
        names = [r["layer"] for r in rows]
    tag = f"nm14_{args.set}" + suffix_of(args.seed, args.rt)
    return run_finetune(names, tag, args, rng)


def run_finetune(names, tag, args, rng=None, out_dir=SENS):
    # 2026-11-21 拆出來給 auto_compress.py 共用(nm14_* 的行為不變);names = 改成 1:4 的層,其餘維持 2:4
    import numpy as np
    rng = rng if rng is not None else np.random.default_rng(0)
    (OUT / "models").mkdir(exist_ok=True)
    base_models, tuned, samples, vlog = {}, {}, {}, {}
    start = time.time()
    for fold in args.folds:
        torch.manual_seed(args.seed)
        model = load_base(fold, args.seed, args.rt)
        set_14(model, names)
        masks = {n: (m.weight.data != 0).float() for n, m in model.named_modules()
                 if isinstance(m, torch.nn.Conv2d) and (m.weight.data == 0).any()}
        train_x, train_y = to_tensors(load_samples(fold_paths(fold, "train", PANO)), SIZE)
        samples[fold] = load_samples(fold_paths(fold, "val", PANO))
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=UNET_ARGS["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
        best = val_dice(model, samples[fold], SIZE)
        best_state, log = {k: v.detach().clone() for k, v in model.state_dict().items()}, [best]
        mods = dict(model.named_modules())
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = torch.randperm(len(train_x))
            for i in range(0, len(order), UNET_ARGS["batch"]):
                idx = order[i:i + UNET_ARGS["batch"]]
                if len(idx) < 2:
                    continue
                x, y = augment(train_x[idx].to(DEVICE), train_y[idx].to(DEVICE), True)
                logits = model(x)
                loss = F.cross_entropy(logits, y) + dice_loss(logits, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                with torch.no_grad():
                    for n, mk in masks.items():
                        mods[n].weight.mul_(mk)
            sched.step()
            d = val_dice(model, samples[fold], SIZE)
            log.append(d)
            if d > best:
                best, best_state = d, {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        torch.save({k: v.cpu() for k, v in best_state.items()}, OUT / "models" / f"{tag}_fold{fold}.pth")
        tuned[fold], vlog[fold] = model.eval(), log
        base_models[fold] = load_base(fold, args.seed, args.rt)
        print(f"[{tag} fold{fold}] val dice 改 1:4 {log[0]:.4f} → 最佳 {best:.4f};{time.time() - start:.0f} s", flush=True)
    base = cv_eval(base_models, samples, args.folds)
    r = cv_eval(tuned, samples, args.folds)
    dh, lo, hi = paired(base[0], r[0], rng)
    macs = conv_macs(base_models[args.folds[0]])
    all24 = sparse_layers(base_models[args.folds[0]])
    eff_24 = sum(macs[n] / 2 for n in all24) + sum(v for n, v in macs.items() if n not in all24)
    cut = sum(macs[n] / 4 for n in names) / eff_24
    best_v = [max(vlog[f]) for f in args.folds]
    ok = dh >= -0.01 and min(best_v) >= 0.6
    msg = (f"{tag}({len(names)} 層 1:4 + 微調 {args.epochs} epoch): CV 命中 {100 * dh:+.2f} 點 [{100 * lo:+.2f}, {100 * hi:+.2f}],"
           f"mf Dice {r[1].mean() - base[1].mean():+.4f},ian Dice {r[2].mean() - base[2].mean():+.4f};"
           f"各折最佳驗證 Dice {', '.join(f'{v:.3f}' for v in best_v)};有效 MAC -{cut:.1%};{'通過' if ok else '不通過'}判準")
    with open(out_dir / f"{tag}_val_log.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerows((f, e, round(d, 5)) for f in args.folds for e, d in enumerate(vlog[f]))
    (out_dir / f"{tag}.md").write_text(msg + "\n", encoding="utf-8")
    print(msg, flush=True)
    for m in list(tuned.values()) + list(base_models.values()):
        del m
    torch.cuda.empty_cache()
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["greedy", "finetune"])
    ap.add_argument("--set", choices=["tolerant", "all"], default="tolerant")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=0, help="finetune 的種子(1–4 搭配 --rt 用重訓的起點)")
    ap.add_argument("--rt", action="store_true", help="起點改成 sp24d_ft_rt_s<種子>(補種子的 2:4 模型)")
    args = ap.parse_args()
    greedy(args) if args.mode == "greedy" else finetune(args)


if __name__ == "__main__":
    main()
