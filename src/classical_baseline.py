"""Simple non-learned-network baseline: ridge regression on hand-built ray-set features.

    python -m src.classical_baseline --data data/twinsense_dataset.npz

Features per sample (all computed from the raw X_rays, no neural network):
  * the K earliest rays (sorted by delay, zero-padded) with all 7 features each,
  * mean / std / min / max of every feature over the rays.
Position and velocity use closed-form ridge regression. Handover uses a linear probability
model (ridge on the 0/1 label, threshold 0.5). The ridge strength is picked on a validation
slice of Split 0; Split 1 is only used for the final report.

This is NOT a physical range/bearing solver: that would need the base-station position, the
scene geometry, the azimuth convention and the delay units, none of which are in this repo.
CHECK before trusting the sort: COL_DELAY (src/common.py) must be the delay column.
"""
import argparse
import json
import os

import numpy as np

from src.common import COL_DELAY, compute_metrics, load_npz


def build_features(X, k=8, col_delay=COL_DELAY):
    n, r, f = X.shape
    order = np.argsort(X[:, :, col_delay], axis=1)
    Xs = np.take_along_axis(X, order[:, :, None], axis=1)[:, :k]
    if Xs.shape[1] < k:
        Xs = np.concatenate([Xs, np.zeros((n, k - Xs.shape[1], f), X.dtype)], axis=1)
    stats = np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1)], axis=1)
    return np.concatenate([Xs.reshape(n, -1), stats], axis=1)


def fit_ridge(F, Y, alpha):
    Fb = np.concatenate([F, np.ones((len(F), 1))], axis=1)
    reg = alpha * np.eye(Fb.shape[1])
    reg[-1, -1] = 0.0  # do not penalise the intercept
    return np.linalg.solve(Fb.T @ Fb + reg, Fb.T @ Y)


def predict_ridge(F, W):
    return np.concatenate([F, np.ones((len(F), 1))], axis=1) @ W


def run(data, k=8, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0), val_frac=0.1, seed=0):
    tr = np.where(data["split"] == 0)[0]
    te = np.where(data["split"] == 1)[0]
    if len(tr) == 0 or len(te) == 0:
        raise ValueError("Need Split 0 and Split 1 samples.")
    rng = np.random.default_rng(seed)
    rng.shuffle(tr)
    n_val = max(1, int(len(tr) * val_frac))
    val, fit = tr[:n_val], tr[n_val:]

    F = build_features(data["X"])
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    F = (F - mu) / sd
    Y = np.concatenate([data["pos"], data["vel"], data["ho"][:, None]], axis=1).astype(np.float64)

    best = (np.inf, None)
    for a in alphas:
        W = fit_ridge(F[fit], Y[fit], a)
        err = np.mean((predict_ridge(F[val], W) - Y[val]) ** 2)
        if err < best[0]:
            best = (err, a)
    alpha = best[1]
    W = fit_ridge(F[np.concatenate([fit, val])], Y[np.concatenate([fit, val])], alpha)
    P = predict_ridge(F[te], W)
    m = compute_metrics(P[:, 0:2], P[:, 2:4], (P[:, 4] - 0.5).astype(np.float32),
                        data["pos"][te], data["vel"][te], data["ho"][te])
    m.update(alpha=alpha, k_rays=k, n_test=int(len(te)))
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/twinsense_dataset.npz")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", default="results/classical_baseline.json")
    args = ap.parse_args(argv)
    m = run(load_npz(args.data), k=args.k)
    print(f"Ridge baseline (alpha={m['alpha']}, K={m['k_rays']}) on {m['n_test']} Split-1 samples")
    print(f"  Median Pos Err : {m['median_pos_err_m']:.2f} m")
    print(f"  Mean L2 Pos Err: {m['mean_l2_pos_err_m']:.2f} m")
    print(f"  Mean Vel Err   : {m['mean_vel_err_mps']:.2f} m/s")
    print(f"  Handover Acc   : {m['handover_acc_pct']:.1f}%")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(m, f, indent=2)


if __name__ == "__main__":
    main()
