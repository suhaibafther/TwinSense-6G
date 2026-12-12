"""PC-GAT model definition.

This is the architecture that the released ``pc_gat_twinsense*.pt`` checkpoints were
trained with (parameter names are unchanged, so existing checkpoints load as-is).

How the physics prior enters the network
----------------------------------------
Input ``x`` has shape ``(batch, n_rays, 7)``: one node per multipath ray.

* Node embedding : ``node_proj`` maps all 7 ray features to ``d_model``.
* Physics prior  : three of the features (columns ``PHYS_COLS = [0, 4, 2]``) are projected
  by ``physics_proj`` into a per-ray vector ``b``. According to the project write-up these
  columns are delay, bounce count and Doppler. Verify against your dataset's column order.
* Attention block: ``h <- LayerNorm(h + MHA(h, h, h) + 0.1 * b)`` followed by a feed-forward
  residual. So the prior is added to the *residual stream of every ray node* (scaled by 0.1).
  It is NOT added to the attention logits and it is NOT a pairwise (ray-to-ray) term.
* Readout        : mean-pool over rays, then three heads for position (2), velocity (2)
  and a handover logit (1).

``use_phys=False`` removes the prior (used for the physics-bias ablation).
"""
import torch.nn as nn

from src.common import COL_BOUNCES, COL_DELAY, COL_DOPPLER

N_FEATURES = 7
PHYS_COLS = [COL_DELAY, COL_BOUNCES, COL_DOPPLER]  # = [0, 4, 2]; delay, bounces, doppler
PHYS_SCALE = 0.1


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
        bias = (PHYS_SCALE * physics_bias) if use_phys else 0.0
        h = self.norm1(h + h_att + bias)
        h = self.norm2(h + self.ffn(h))
        return h


class PCGATModel(nn.Module):
    def __init__(self, in_dim=N_FEATURES, d_model=64):
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.physics_proj = nn.Linear(len(PHYS_COLS), d_model)
        self.block1 = RayAttentionBlock(d_model=d_model, heads=4)
        self.block2 = RayAttentionBlock(d_model=d_model, heads=4)
        self.pos_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 2))
        self.vel_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 2))
        self.ho_head = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x, use_phys=True):
        """Returns (position[B,2], velocity[B,2], handover_logit[B])."""
        phys_bias = self.physics_proj(x[:, :, PHYS_COLS])
        h = self.node_proj(x)
        h = self.block1(h, phys_bias, use_phys=use_phys)
        h = self.block2(h, phys_bias, use_phys=use_phys)
        pooled = h.mean(dim=1)
        return self.pos_head(pooled), self.vel_head(pooled), self.ho_head(pooled).squeeze(-1)


PCGAT = PCGATModel  # alias
