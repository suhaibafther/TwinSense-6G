import numpy as np
import pytest

from src.stats_eval import bootstrap_ci, mcnemar_exact, paired_bootstrap_diff


def test_bootstrap_ci_brackets_estimate_and_is_reproducible():
    x = np.random.default_rng(0).normal(5, 1, 150)
    a = bootstrap_ci(x, np.median, n_boot=2000, seed=1)
    b = bootstrap_ci(x, np.median, n_boot=2000, seed=1)
    assert a == b
    assert a["ci_low"] <= a["estimate"] <= a["ci_high"]
    assert 0 < a["ci_high"] - a["ci_low"] < 1.0


def test_paired_bootstrap_detects_clear_improvement():
    rng = np.random.default_rng(0)
    base = rng.normal(7, 1, 150)
    better = base - 2.0 + rng.normal(0, 0.1, 150)
    d = paired_bootstrap_diff(better, base, np.median, n_boot=2000)
    assert d["ci_high"] < 0 and d["frac_resamples_a_lower"] > 0.99


def test_mcnemar_exact_known_value():
    # 10 discordant pairs in favour of A, 2 in favour of B: p = 2 * P(X <= 2 | n=12, 0.5) = 0.0386
    a = np.array([1] * 10 + [0] * 2 + [1] * 20, bool)
    b = np.array([0] * 10 + [1] * 2 + [1] * 20, bool)
    r = mcnemar_exact(a, b)
    assert (r["a_right_b_wrong"], r["b_right_a_wrong"]) == (10, 2)
    assert r["p_value"] == pytest.approx(0.03857421875)


def test_mcnemar_no_discordant_pairs():
    c = np.ones(10, bool)
    assert mcnemar_exact(c, c)["p_value"] == 1.0
