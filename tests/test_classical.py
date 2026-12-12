import numpy as np

from src.classical_baseline import build_features, run


def _data(n=240, rays=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, rays, 7)).astype(np.float32)
    w = rng.normal(size=(X[:, :, 1].shape[1],))
    pos = np.stack([X[:, :, 1].mean(1) * 5 + 2, X[:, :, 3].mean(1) * -4], axis=1).astype(np.float32)
    vel = np.stack([X[:, :, 5].mean(1), X[:, :, 6].mean(1)], axis=1).astype(np.float32)
    ho = (X[:, :, 1].mean(1) > 0).astype(np.float32)
    split = np.r_[np.zeros(160), np.ones(80)].astype(int)
    return {"X": X, "pos": pos, "vel": vel, "ho": ho, "split": split}


def test_features_shape_and_padding():
    X = np.random.default_rng(0).normal(size=(5, 3, 7)).astype(np.float32)
    F = build_features(X, k=8)
    assert F.shape == (5, 8 * 7 + 4 * 7)


def test_ridge_beats_constant_on_linear_data():
    d = _data()
    m = run(d, k=6)
    const = np.median(np.linalg.norm(d["pos"][d["split"] == 1] - d["pos"][d["split"] == 0].mean(0), axis=1))
    assert m["median_pos_err_m"] < const
    assert m["handover_acc_pct"] > 80
