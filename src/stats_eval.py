"""Bootstrap confidence intervals and paired significance tests on the Split-1 test set.

    python -m src.stats_eval --checkpoint models/pc_gat_twinsense_tuned.pt \
        --data data/twinsense_dataset.npz --baseline-preds results/mlp_preds.npz

``--baseline-preds`` is an .npz exported from your MLP baseline, in the SAME order as the
Split-1 samples in the dataset, with:
    pos       (N, 2)  predicted position in metres
    and one of:  ho_pred (N,) 0/1  |  ho_prob (N,) probability  |  ho_logit (N,)
Without it, only the PC-GAT confidence intervals are reported.

What this shows: how uncertain the numbers are on 150 samples of ONE unseen intersection.
What it does not show: generalisation to other intersections, seeds or real-world data.
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy.stats import binomtest

from src.common import get_norm_stats, load_npz
from src.model import PCGATModel


def bootstrap_ci(values, stat_fn, n_boot=10000, alpha=0.05, seed=0):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    stats = stat_fn(values[idx], axis=1)
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": float(stat_fn(values, axis=0)), "ci_low": float(lo), "ci_high": float(hi)}


def paired_bootstrap_diff(a, b, stat_fn, n_boot=10000, alpha=0.05, seed=0):
    """Bootstrap of stat(a) - stat(b) over the same resampled samples."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = stat_fn(a[idx], axis=1) - stat_fn(b[idx], axis=1)
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "estimate": float(stat_fn(a, axis=0) - stat_fn(b, axis=0)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "frac_resamples_a_lower": float((diffs < 0).mean()),
    }


def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test on paired correctness (A vs B)."""
    correct_a, correct_b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    only_a = int((correct_a & ~correct_b).sum())  # A right, B wrong
    only_b = int((~correct_a & correct_b).sum())  # B right, A wrong
    n = only_a + only_b
    p = 1.0 if n == 0 else float(binomtest(min(only_a, only_b), n, 0.5, alternative="two-sided").pvalue)
    return {"a_right_b_wrong": only_a, "b_right_a_wrong": only_b, "p_value": p}


def pcgat_predictions(checkpoint, data):
    ckpt = torch.load(checkpoint, map_location="cpu")
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = PCGATModel()
    model.load_state_dict(state, strict=False)
    model.eval()
    te = data["split"] == 1
    mean, std = get_norm_stats(data)
    x = torch.tensor((data["X"][te] - mean) / std, dtype=torch.float32)
    with torch.no_grad():
        pos, _, hl = model(x)
    return te, pos.numpy(), (torch.sigmoid(hl).numpy() >= 0.5)


def load_baseline(path, n):
    d = np.load(path)
    pos = d["pos"].astype(np.float32)
    if "ho_pred" in d.files:
        ho = d["ho_pred"] >= 0.5
    elif "ho_prob" in d.files:
        ho = d["ho_prob"] >= 0.5
    elif "ho_logit" in d.files:
        ho = d["ho_logit"] >= 0.0
    else:
        raise SystemExit("baseline preds need one of: ho_pred, ho_prob, ho_logit")
    if pos.shape != (n, 2) or ho.shape != (n,):
        raise SystemExit(f"baseline preds must have pos {(n, 2)} and handover {(n,)}; got {pos.shape}, {ho.shape}")
    return pos, ho


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="models/pc_gat_twinsense_tuned.pt")
    ap.add_argument("--data", default="data/twinsense_dataset.npz")
    ap.add_argument("--baseline-preds", default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/stats.json")
    args = ap.parse_args(argv)

    data = load_npz(args.data)
    te, pos, ho_ok_pred = pcgat_predictions(args.checkpoint, data)
    n = int(te.sum())
    if n < 100:
        print(f"WARNING: only {n} Split-1 samples; confidence intervals will be very wide.")

    err = np.linalg.norm(pos - data["pos"][te], axis=1)
    correct = (ho_ok_pred.astype(np.float32) == data["ho"][te])
    res = {
        "n_test": n, "n_boot": args.n_boot,
        "pcgat": {
            "median_pos_err_m": bootstrap_ci(err, np.median, args.n_boot, seed=args.seed),
            "mean_l2_pos_err_m": bootstrap_ci(err, np.mean, args.n_boot, seed=args.seed),
            "handover_acc": bootstrap_ci(correct.astype(float), np.mean, args.n_boot, seed=args.seed),
        },
    }

    if args.baseline_preds:
        bpos, bho = load_baseline(args.baseline_preds, n)
        berr = np.linalg.norm(bpos - data["pos"][te], axis=1)
        bcorrect = (bho.astype(np.float32) == data["ho"][te])
        res["baseline"] = {
            "median_pos_err_m": bootstrap_ci(berr, np.median, args.n_boot, seed=args.seed),
            "mean_l2_pos_err_m": bootstrap_ci(berr, np.mean, args.n_boot, seed=args.seed),
            "handover_acc": bootstrap_ci(bcorrect.astype(float), np.mean, args.n_boot, seed=args.seed),
        }
        res["paired_pcgat_minus_baseline"] = {
            "median_pos_err_m": paired_bootstrap_diff(err, berr, np.median, args.n_boot, seed=args.seed),
            "mean_l2_pos_err_m": paired_bootstrap_diff(err, berr, np.mean, args.n_boot, seed=args.seed),
            "handover_acc": paired_bootstrap_diff(correct.astype(float), bcorrect.astype(float), np.mean,
                                                  args.n_boot, seed=args.seed),
            "handover_mcnemar_exact": mcnemar_exact(correct, bcorrect),
        }

    def line(name, d, unit=""):
        return f"  {name:22s}: {d['estimate']:.3f}{unit}  95% CI [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"

    print(f"PC-GAT on {n} Split-1 samples ({args.n_boot} bootstrap resamples)")
    for k, u in (("median_pos_err_m", " m"), ("mean_l2_pos_err_m", " m"), ("handover_acc", "")):
        print(line(k, res["pcgat"][k], u))
    if "paired_pcgat_minus_baseline" in res:
        print("Paired difference, PC-GAT minus baseline (negative error difference = PC-GAT better):")
        for k, u in (("median_pos_err_m", " m"), ("mean_l2_pos_err_m", " m"), ("handover_acc", "")):
            print(line(k, res["paired_pcgat_minus_baseline"][k], u))
        m = res["paired_pcgat_minus_baseline"]["handover_mcnemar_exact"]
        print(f"  McNemar exact: PC-GAT-only correct={m['a_right_b_wrong']}, baseline-only correct="
              f"{m['b_right_a_wrong']}, two-sided p={m['p_value']:.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    main()
