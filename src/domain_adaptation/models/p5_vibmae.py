"""Step 4: Self-Supervised Vib-MAE Pretraining + Reference-Conditioned Fine-Tuning.

Stage 1 (VibMAE): 75% patch masking over 64 angular tokens (24x8 patches) across
all 18 dev datasets (~320k windows, including unlabeled RTF sets).
Stage 2: Transfers pretrained patch_embed, pos_embed, and Self-Attention+MLP blocks
into InContextCrossAttnTransformer for episodic LOGO fine-tuning.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from domain_adaptation.models.p5_models import InContextCrossAttnTransformer


class MAEBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 3.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.norm1(x)
        x = x + self.attn(x1, x1, x1, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class VibMAE(nn.Module):
    """Masked Autoencoder for (1, 24, 512) angle-aligned log-STFTs."""

    def __init__(self, dim: int = 256, depth: int = 4, num_heads: int = 8,
                 dec_dim: int = 128, dec_depth: int = 2, dec_heads: int = 4) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(1, dim, kernel_size=(24, 8), stride=(24, 8))  # 64 tokens
        self.pos_embed = nn.Parameter(torch.randn(1, 64, dim) * 0.02)
        self.blocks = nn.ModuleList([MAEBlock(dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

        self.dec_proj = nn.Linear(dim, dec_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, dec_dim) * 0.02)
        self.dec_pos_embed = nn.Parameter(torch.randn(1, 64, dec_dim) * 0.02)
        self.dec_blocks = nn.ModuleList([MAEBlock(dec_dim, dec_heads, mlp_ratio=2.0) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dec_dim)
        self.pred_head = nn.Linear(dec_dim, 24 * 8)

    @staticmethod
    def patchify(x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 24, 512) -> (B, 64, 192)
        B = x.size(0)
        return x.squeeze(1).view(B, 24, 64, 8).permute(0, 2, 1, 3).reshape(B, 64, 192)

    def forward(self, x: torch.Tensor, mask_ratio: float = 0.75) -> torch.Tensor:
        B = x.size(0)
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed  # (B, 64, D)
        N = 64
        len_keep = int(N * (1.0 - mask_ratio))

        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]

        x_vis = torch.gather(tokens, 1, ids_keep.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
        for blk in self.blocks:
            x_vis = blk(x_vis)
        x_vis = self.norm(x_vis)

        # Decoder
        d_vis = self.dec_proj(x_vis)
        mask_tokens = self.mask_token.expand(B, N - len_keep, -1)
        d_full = torch.cat([d_vis, mask_tokens], dim=1)
        d_full = torch.gather(d_full, 1, ids_restore.unsqueeze(-1).expand(-1, -1, d_full.size(-1)))
        d_full = d_full + self.dec_pos_embed
        for blk in self.dec_blocks:
            d_full = blk(d_full)
        pred = self.pred_head(self.dec_norm(d_full))  # (B, 64, 192)

        # Per-patch normalized MSE loss on masked patches only
        target = self.patchify(x).float()
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target_norm = (target - mean) / torch.sqrt(var + 1e-5)

        mask = torch.ones(B, N, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, 1, ids_restore)
        loss = ((pred.float() - target_norm) ** 2).mean(dim=-1)
        return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def load_mae_into_transformer(mae_state: dict, model: InContextCrossAttnTransformer) -> None:
    """Transfer pretrained VibMAE encoder weights into InContextCrossAttnTransformer."""
    own = model.state_dict()
    own["patch_embed.weight"].copy_(mae_state["patch_embed.weight"])
    own["patch_embed.bias"].copy_(mae_state["patch_embed.bias"])
    own["pos_embed"].copy_(mae_state["pos_embed"])
    for i in range(len(model.blocks)):
        # norm1, self_attn, norm3, mlp
        for k in ("norm1.weight", "norm1.bias",
                  "attn.in_proj_weight", "attn.in_proj_bias",
                  "attn.out_proj.weight", "attn.out_proj.bias",
                  "norm2.weight", "norm2.bias",
                  "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias"):
            dst_k = k.replace("attn.", "self_attn.").replace("norm2.", "norm3.").replace("mlp.2.", "mlp.3.")
            own[f"blocks.{i}.{dst_k}"].copy_(mae_state[f"blocks.{i}.{k}"])
