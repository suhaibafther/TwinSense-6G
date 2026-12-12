"""Export a small Split-1 verification slice so the repo can be evaluated out of the box.

    python scripts/make_sample_slice.py --data data/twinsense_dataset.npz --out data/sample_split1_30.npz

The slice is a seeded random draw (not cherry-picked) from Split 1, stratified by handover
label. It also stores the normalisation statistics computed on the FULL Split 0, because a
slice that contains only test samples could not reproduce them.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import load_npz, train_norm_stats  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/twinsense_dataset.npz")
    ap.add_argument("--out", default="data/sample_split1_30.npz")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = load_npz(args.data)
    mean, std = train_norm_stats(d)
    rng = np.random.default_rng(args.seed)
    te = np.where(d["split"] == 1)[0]
    pos_idx, neg_idx = te[d["ho"][te] >= 0.5], te[d["ho"][te] < 0.5]
    n_pos = int(round(args.n * len(pos_idx) / max(len(te), 1)))
    pick = np.concatenate([
        rng.choice(pos_idx, size=min(n_pos, len(pos_idx)), replace=False),
        rng.choice(neg_idx, size=min(args.n - n_pos, len(neg_idx)), replace=False),
    ])
    pick.sort()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out,
        X_rays=d["X"][pick], Y_pos=d["pos"][pick], Y_vel=d["vel"][pick],
        Y_handover=d["ho"][pick], Split_id=np.ones(len(pick), dtype=d["split"].dtype),
        norm_mean=mean, norm_std=std, source_indices=pick,
    )
    print(f"Wrote {args.out}: {len(pick)} samples (handover positives: {int(d['ho'][pick].sum())})")


if __name__ == "__main__":
    main()
