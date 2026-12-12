"""Shared data loading, normalisation and metrics."""
import numpy as np
import torch

# ---- X_rays feature columns (shape: samples x rays x 7) ------------------------------------
# COL_DELAY / COL_DOPPLER / COL_BOUNCES are the three columns the model's physics bias uses,
# in the order [0, 4, 2] that the released checkpoints were trained with (per the paper draft).
# VERIFY these against how your dataset was generated, including units (e.g. delay in s vs ns).
COL_DELAY = 0
COL_DOPPLER = 2
COL_BOUNCES = 4
# The remaining columns (1, 3, 5, 6) are not identified in this repo. Fill these in if you want
# to use them; no current code reads them.
COL_GAIN_DB = None
COL_AZ_RAD = None


def load_npz(path):
    d = np.load(path)
    out = {
        "X": d["X_rays"].astype(np.float32),
        "pos": d["Y_pos"].astype(np.float32),
        "vel": d["Y_vel"].astype(np.float32),
        "ho": d["Y_handover"].astype(np.float32),
        "split": d["Split_id"],
    }
    if "norm_mean" in d.files and "norm_std" in d.files:
        out["norm_mean"] = d["norm_mean"].astype(np.float32)
        out["norm_std"] = d["norm_std"].astype(np.float32)
    return out


def train_norm_stats(data):
    """Per-feature mean/std over all Split 0 (training) rays, shape (1, 1, F)."""
    tr = data["split"] == 0
    if tr.sum() == 0:
        raise ValueError("No Split 0 samples to compute normalisation statistics from.")
    mean = data["X"][tr].mean(axis=(0, 1), keepdims=True)
    std = data["X"][tr].std(axis=(0, 1), keepdims=True) + 1e-6
    return mean.astype(np.float32), std.astype(np.float32)


def get_norm_stats(data):
    if "norm_mean" in data:
        return data["norm_mean"], data["norm_std"]
    return train_norm_stats(data)


def compute_metrics(pos_pred, vel_pred, ho_logit, pos_true, vel_true, ho_true):
    pos_pred, vel_pred = np.asarray(pos_pred), np.asarray(vel_pred)
    pos_err = np.linalg.norm(pos_pred - pos_true, axis=1)
    vel_err = np.linalg.norm(vel_pred - vel_true, axis=1)
    ho_pred = (torch.sigmoid(torch.as_tensor(ho_logit)).numpy() >= 0.5).astype(np.float32)
    return {
        "median_pos_err_m": float(np.median(pos_err)),
        "mean_l2_pos_err_m": float(np.mean(pos_err)),
        "mean_vel_err_mps": float(np.mean(vel_err)),
        "handover_acc_pct": float((ho_pred == ho_true).mean() * 100.0),
    }
