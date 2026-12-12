import json

import numpy as np

from src.train import main


def _synthetic(path, n=60, rays=8):
    rng = np.random.default_rng(0)
    split = np.array([0] * (n * 2 // 3) + [1] * (n - n * 2 // 3))
    np.savez(
        path,
        X_rays=rng.normal(size=(n, rays, 7)).astype(np.float32),
        Y_pos=rng.normal(size=(n, 2)).astype(np.float32),
        Y_vel=rng.normal(size=(n, 2)).astype(np.float32),
        Y_handover=rng.integers(0, 2, size=n).astype(np.float32),
        Split_id=split,
    )


def test_train_two_seeds_and_no_overwrite(tmp_path, capsys):
    data = tmp_path / "d.npz"
    _synthetic(data)
    out = tmp_path / "m.pt"
    res = tmp_path / "r.json"
    args = ["--data", str(data), "--seeds", "0", "1", "--epochs", "2", "--out", str(out), "--results", str(res)]
    main(args)
    summary = json.load(open(res))["summary"]
    assert set(summary) == {"median_pos_err_m", "mean_l2_pos_err_m", "mean_vel_err_mps", "handover_acc_pct"}
    assert out.exists() and (tmp_path / "m_seed0.pt").exists() and (tmp_path / "m_seed1.pt").exists()
    try:
        main(args)
        raised = False
    except SystemExit:
        raised = True
    assert raised  # existing checkpoints are protected
