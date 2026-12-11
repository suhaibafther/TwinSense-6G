import argparse
import numpy as np
import torch
import torch.nn as nn


class RayAttentionBlock(nn.Module):
    def __init__(self, d_model=64, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, h, physics_bias, use_phys=True):
        h_att, _ = self.attn(h, h, h)
        bias = (0.1 * physics_bias) if use_phys else 0.0
        h = self.norm1(h + h_att + bias)
        h = self.norm2(h + self.ffn(h))
        return h


class PCGATModel(nn.Module):
    def __init__(self, in_dim=7, d_model=64):
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.physics_proj = nn.Linear(3, d_model)
        self.block1 = RayAttentionBlock(d_model=d_model, heads=4)
        self.block2 = RayAttentionBlock(d_model=d_model, heads=4)
        self.pos_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 2))
        self.vel_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 2))
        self.ho_head = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x, use_phys=True):
        phys_feat = x[:, :, [0, 4, 2]]
        phys_bias = self.physics_proj(phys_feat)
        h = self.node_proj(x)
        h = self.block1(h, phys_bias, use_phys=use_phys)
        h = self.block2(h, phys_bias, use_phys=use_phys)
        pooled = h.mean(dim=1)
        return self.pos_head(pooled), self.vel_head(pooled), self.ho_head(pooled).squeeze(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="models/pc_gat_twinsense_tuned.pt",
        help="Path to .pt checkpoint (e.g., models/pc_gat_twinsense.pt or models/pc_gat_twinsense_tuned.pt)",
    )
    parser.add_argument("--data", default="data/twinsense_dataset.npz", help="Path to dataset .npz")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    model = PCGATModel()
    result = model.load_state_dict(state_dict, strict=False)
    if result.missing_keys or result.unexpected_keys:
        print("WARNING: checkpoint does not fully match PCGATModel")
        print("  Missing keys   :", result.missing_keys)
        print("  Unexpected keys:", result.unexpected_keys)
    model.eval()

    data = np.load(args.data)
    X_rays = data["X_rays"].astype(np.float32)
    Y_pos = data["Y_pos"].astype(np.float32)
    Y_vel = data["Y_vel"].astype(np.float32)
    Y_ho = data["Y_handover"].astype(np.float32)
    split_id = data["Split_id"]

    tr_mask = split_id == 0
    te_mask = split_id == 1

    mean_x = X_rays[tr_mask].mean(axis=(0, 1), keepdims=True)
    std_x = X_rays[tr_mask].std(axis=(0, 1), keepdims=True) + 1e-6
    if te_mask.sum() == 0:
        raise SystemExit("No Split 1 samples found in dataset.")
    x_te = torch.tensor((X_rays[te_mask] - mean_x) / std_x, dtype=torch.float32)

    with torch.no_grad():
        pp, vp, hl = model(x_te)

    pos_err = np.linalg.norm(pp.numpy() - Y_pos[te_mask], axis=1)
    vel_err = np.linalg.norm(vp.numpy() - Y_vel[te_mask], axis=1)
    ho_pred = (torch.sigmoid(hl).numpy() >= 0.5).astype(np.float32)
    ho_acc = (ho_pred == Y_ho[te_mask]).mean() * 100.0

    print(f"Checkpoint      : {args.checkpoint}")
    print(f"Samples (Split 1): {te_mask.sum()}")
    print(f"Median Pos Err  : {np.median(pos_err):.2f} m")
    print(f"Mean Pos Err    : {np.mean(pos_err):.2f} m")
    print(f"Mean Vel Err    : {np.mean(vel_err):.2f} m/s")
    print(f"Handover Acc    : {ho_acc:.1f}%")


if __name__ == "__main__":
    main()
