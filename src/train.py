"""Reference training script for PC-GAT with multi-seed reporting.

    python -m src.train --data data/twinsense_dataset.npz --seeds 0 1 2 3 4

* Trains on Split 0 (a --val-frac slice is held out for model selection) and reports on
  Split 1 (unseen intersection). The test split is never used to pick checkpoints.
* Loss = SmoothL1(position) + lambda_vel * SmoothL1(velocity) + lambda_ho * BCE(handover).
  Raise --lambda-vel if velocity error is too high; lower it if position error degrades.
  These defaults are a starting point, not the exact recipe behind the reported numbers.
* Existing checkpoints are never overwritten unless --overwrite is passed.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common import compute_metrics, get_norm_stats, load_npz
from src.model import PCGATModel


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(n, batch_size, rng=None):
    idx = np.arange(n)
    if rng is not None:
        rng.shuffle(idx)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


def total_loss(model, x, pos, vel, ho, lam_vel, lam_ho, use_phys):
    pp, vp, hl = model(x, use_phys=use_phys)
    l_pos = F.smooth_l1_loss(pp, pos)
    l_vel = F.smooth_l1_loss(vp, vel)
    l_ho = F.binary_cross_entropy_with_logits(hl, ho)
    return l_pos + lam_vel * l_vel + lam_ho * l_ho


@torch.no_grad()
def predict(model, x, use_phys):
    model.eval()
    pp, vp, hl = model(x, use_phys=use_phys)
    return pp.numpy(), vp.numpy(), hl


def run_seed(seed, data, args):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    mean, std = get_norm_stats(data)
    X = torch.tensor((data["X"] - mean) / std, dtype=torch.float32)
    P, V, H = (torch.tensor(data[k]) for k in ("pos", "vel", "ho"))

    tr_idx = np.where(data["split"] == 0)[0]
    te_idx = np.where(data["split"] == 1)[0]
    if len(tr_idx) == 0 or len(te_idx) == 0:
        raise SystemExit("Dataset needs both Split 0 (train) and Split 1 (test) samples.")
    rng.shuffle(tr_idx)
    n_val = max(1, int(len(tr_idx) * args.val_frac))
    val_idx, fit_idx = tr_idx[:n_val], tr_idx[n_val:]

    model = PCGATModel()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_phys = not args.no_phys

    best_val, best_state = float("inf"), None
    for epoch in range(args.epochs):
        model.train()
        for b in batches(len(fit_idx), args.batch_size, rng):
            i = fit_idx[b]
            opt.zero_grad()
            loss = total_loss(model, X[i], P[i], V[i], H[i], args.lambda_vel, args.lambda_ho, use_phys)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            val = total_loss(model, X[val_idx], P[val_idx], V[val_idx], H[val_idx],
                             args.lambda_vel, args.lambda_ho, use_phys).item()
        if val < best_val:
            best_val = val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    pp, vp, hl = predict(model, X[te_idx], use_phys)
    m = compute_metrics(pp, vp, hl, data["pos"][te_idx], data["vel"][te_idx], data["ho"][te_idx])
    m.update(seed=seed, best_val_loss=best_val, n_test=int(len(te_idx)))
    return model, m


def save_checkpoint(state_dict, path, overwrite):
    if os.path.exists(path) and not overwrite:
        raise SystemExit(f"Refusing to overwrite existing {path} (pass --overwrite to allow).")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model_state_dict": state_dict}, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/twinsense_dataset.npz")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lambda-vel", type=float, default=1.0)
    p.add_argument("--lambda-ho", type=float, default=1.0)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--no-phys", action="store_true", help="Train/eval without the physics bias (ablation)")
    p.add_argument("--out", default="models/pc_gat_retrained.pt",
                   help="Seed-0 checkpoint path; every seed also saves <out>_seed<N>.pt")
    p.add_argument("--results", default="results/multiseed.json")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    data = load_npz(args.data)
    stem, ext = os.path.splitext(args.out)
    rows = []
    for k, seed in enumerate(args.seeds):
        model, m = run_seed(seed, data, args)
        rows.append(m)
        save_checkpoint(model.state_dict(), f"{stem}_seed{seed}{ext}", args.overwrite)
        if k == 0:
            save_checkpoint(model.state_dict(), args.out, args.overwrite)
        print(f"seed {seed}: median {m['median_pos_err_m']:.2f} m | mean L2 {m['mean_l2_pos_err_m']:.2f} m | "
              f"vel {m['mean_vel_err_mps']:.2f} m/s | handover {m['handover_acc_pct']:.1f}%")

    summary = {}
    for key in ("median_pos_err_m", "mean_l2_pos_err_m", "mean_vel_err_mps", "handover_acc_pct"):
        vals = np.array([r[key] for r in rows])
        summary[key] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
    print(f"\nMulti-seed ({len(rows)} seeds, mean ± std):")
    for key, v in summary.items():
        print(f"  {key:18s}: {v['mean']:.2f} ± {v['std']:.2f}")

    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    with open(args.results, "w") as f:
        json.dump({"args": vars(args), "per_seed": rows, "summary": summary}, f, indent=2)


if __name__ == "__main__":
    main()
