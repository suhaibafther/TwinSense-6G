import argparse
import os

import numpy as np
import torch

from src.common import compute_metrics, get_norm_stats, load_npz
from src.model import PCGATModel

FULL_DATA = "data/twinsense_dataset.npz"
SAMPLE_DATA = "data/sample_split1_30.npz"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="models/pc_gat_twinsense_tuned.pt",
        help="Path to .pt checkpoint (e.g., models/pc_gat_twinsense.pt or models/pc_gat_twinsense_tuned.pt)",
    )
    parser.add_argument(
        "--data",
        default=None,
        help=f"Dataset .npz. Defaults to {FULL_DATA} if present, otherwise the bundled {SAMPLE_DATA}.",
    )
    parser.add_argument("--no-phys", action="store_true", help="Disable the physics bias (ablation)")
    args = parser.parse_args()

    data_path = args.data or (FULL_DATA if os.path.exists(FULL_DATA) else SAMPLE_DATA)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    model = PCGATModel()
    result = model.load_state_dict(state_dict, strict=False)
    if result.missing_keys or result.unexpected_keys:
        print("WARNING: checkpoint does not fully match PCGATModel")
        print("  Missing keys   :", result.missing_keys)
        print("  Unexpected keys:", result.unexpected_keys)
    model.eval()

    data = load_npz(data_path)
    te_mask = data["split"] == 1
    if te_mask.sum() == 0:
        raise SystemExit("No Split 1 samples found in dataset.")
    mean_x, std_x = get_norm_stats(data)
    x_te = torch.tensor((data["X"][te_mask] - mean_x) / std_x, dtype=torch.float32)

    with torch.no_grad():
        pp, vp, hl = model(x_te, use_phys=not args.no_phys)

    m = compute_metrics(pp.numpy(), vp.numpy(), hl, data["pos"][te_mask], data["vel"][te_mask], data["ho"][te_mask])

    print(f"Checkpoint       : {args.checkpoint}")
    print(f"Data             : {data_path}")
    print(f"Samples (Split 1): {te_mask.sum()}")
    print(f"Median Pos Err   : {m['median_pos_err_m']:.2f} m")
    print(f"Mean L2 Pos Err  : {m['mean_l2_pos_err_m']:.2f} m")
    print(f"Mean Vel Err     : {m['mean_vel_err_mps']:.2f} m/s")
    print(f"Handover Acc     : {m['handover_acc_pct']:.1f}%")
    if te_mask.sum() < 100:
        print("Note: small verification slice; numbers will differ from the 150-sample table in the README.")


if __name__ == "__main__":
    main()
