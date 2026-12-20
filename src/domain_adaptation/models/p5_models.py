"""Path 2 Architectures (v2, for angle-aligned (1, 24, 512) log-STFT):
  - NaiveConvNeXt (Step 1 Control: query-only, no healthy support)
  - RefConditionedConvNeXt (Arch 1: latent subtraction + latent rfft order branch + FiLM + GRL)
  - InContextCrossAttnTransformer (Arch 2: 64 angular tokens + meta tokens + Cross-Attn + SupCon/Cosine)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return GradReverse.apply(x, lambd)


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, k: tuple[int, int] = (3, 7)) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=k, padding=(k[0] // 2, k[1] // 2), groups=dim)
        self.norm = LayerNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, 4 * dim, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(4 * dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.dw(x)
        x = self.norm(x)
        x = self.pw2(self.act(self.pw1(x)))
        return res + x


class ConvNeXtBackbone(nn.Module):
    """(B, 1, 24, 512) -> (B, dims[-1], 6, 64)."""

    def __init__(self, dims: tuple[int, int, int] = (48, 96, 192), depths: tuple[int, int, int] = (2, 2, 2)) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, dims[0], kernel_size=(3, 4), stride=(1, 2), padding=(1, 1)),
            LayerNorm2d(dims[0]),
        )
        stages = []
        for i, (d, dep) in enumerate(zip(dims, depths)):
            if i > 0:
                stages.append(nn.Sequential(
                    LayerNorm2d(dims[i - 1]),
                    nn.Conv2d(dims[i - 1], d, kernel_size=2, stride=2),
                ))
            stages.append(nn.Sequential(*[ConvNeXtBlock(d) for _ in range(dep)]))
        self.stages = nn.Sequential(*stages)
        self.out_dim = dims[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stages(self.stem(x))


class NaiveConvNeXt(nn.Module):
    """Step 1 Control: classifies query log-STFT in isolation (no healthy support)."""

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.backbone = ConvNeXtBackbone()
        self.head = nn.Sequential(
            nn.LayerNorm(self.backbone.out_dim),
            nn.Linear(self.backbone.out_dim, num_classes),
        )

    def forward(self, q_x: torch.Tensor, *args, **kwargs) -> dict[str, torch.Tensor]:
        f = self.backbone(q_x).mean(dim=(-2, -1))
        return {"logits": self.head(f)}


class RefConditionedConvNeXt(nn.Module):
    """Architecture 1: Shared ConvNeXt + Latent Subtraction + Latent Order FFT + FiLM + GRL."""

    def __init__(self, num_classes: int = 5, num_rigs: int = 20, meta_dim: int = 7) -> None:
        super().__init__()
        self.backbone = ConvNeXtBackbone(dims=(48, 96, 192), depths=(2, 2, 2))
        D = self.backbone.out_dim
        self.res_proj = nn.Sequential(
            nn.Conv2d(3 * D, D, kernel_size=1),
            LayerNorm2d(D),
            nn.GELU(),
            ConvNeXtBlock(D),
        )
        # Differentiable order-spectrum branch on latent residual (along angle axis 64 -> rfft 33 bins)
        self.order_net = nn.Sequential(
            nn.Conv1d(D, D, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(D, D, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.film = nn.Sequential(
            nn.Linear(meta_dim, 128),
            nn.GELU(),
            nn.Linear(128, 4 * D),
        )
        self.proj = nn.Sequential(
            nn.LayerNorm(2 * D),
            nn.Linear(2 * D, D),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(D, D),
        )
        self.prototypes = nn.Parameter(torch.randn(num_classes, D) * 0.02)
        self.scale = nn.Parameter(torch.tensor(16.0))
        self.rig_disc = nn.Sequential(
            nn.Linear(2 * D, 128),
            nn.GELU(),
            nn.Linear(128, num_rigs),
        )

    def forward(
        self,
        q_x: torch.Tensor,
        s_x: torch.Tensor,
        meta_vec: torch.Tensor,
        gmask: torch.Tensor,
        grl_lambda: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        B, K, C, H, W = s_x.shape
        f_q = self.backbone(q_x)  # (B, D, 6, 64)
        _, D, Hf, Wf = f_q.shape
        f_s = self.backbone(s_x.view(B * K, C, H, W)).view(B, K, D, Hf, Wf)

        mu_s = f_s.mean(dim=1)
        sd_s = f_s.std(dim=1).clamp(min=0.05)
        diff = f_q - mu_s
        norm_diff = torch.clamp(diff / sd_s, -10.0, 10.0)
        res = torch.cat([diff, norm_diff, mu_s], dim=1)  # (B, 3D, 6, 64)
        h_ang = self.res_proj(res).mean(dim=(-2, -1))  # (B, D)

        # Latent order-spectrum magnitude of normalized residual along angle axis
        r_spec = torch.fft.rfft(norm_diff.float().mean(dim=2), dim=-1).abs()  # (B, D, 33)
        r_spec = torch.log1p(r_spec)
        h_ord = self.order_net(r_spec).mean(dim=-1)  # (B, D)

        emb = torch.cat([h_ang, h_ord], dim=1)  # (B, 2D)
        m_in = torch.cat([meta_vec, gmask.unsqueeze(1)], dim=1)
        gamma, beta = self.film(m_in).chunk(2, dim=1)
        emb = emb * (1.0 + gamma) + beta

        z = F.normalize(self.proj(emb), dim=-1)
        protos = F.normalize(self.prototypes, dim=-1)
        logits = self.scale.clamp(min=1.0, max=64.0) * (z @ protos.t())
        rig_logits = self.rig_disc(grad_reverse(emb, grl_lambda)) if grl_lambda > 0 else None
        return {"logits": logits, "emb": z, "rig_logits": rig_logits}


class CrossAttnBlock(nn.Module):
    """Alternating Self-Attention (query+meta) and Cross-Attention (query -> support)."""

    def __init__(self, dim: int = 256, num_heads: int = 8, mlp_ratio: float = 3.0, drop: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hid, dim),
            nn.Dropout(drop),
        )

    def forward(self, q_tokens: torch.Tensor, s_tokens: torch.Tensor) -> torch.Tensor:
        q1 = self.norm1(q_tokens)
        q_tokens = q_tokens + self.self_attn(q1, q1, q1, need_weights=False)[0]
        q2 = self.norm2(q_tokens)
        q_tokens = q_tokens + self.cross_attn(q2, s_tokens, s_tokens, need_weights=False)[0]
        q_tokens = q_tokens + self.mlp(self.norm3(q_tokens))
        return q_tokens


class InContextCrossAttnTransformer(nn.Module):
    """Architecture 2: 64 Angular Tokens (24x8 patches) + Metadata Tokens + Cross-Attention + Cosine Head."""

    def __init__(self, dim: int = 256, depth: int = 4, num_heads: int = 8, num_classes: int = 5, num_rigs: int = 20) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(1, dim, kernel_size=(24, 8), stride=(24, 8))  # -> 64 angular tokens
        self.pos_embed = nn.Parameter(torch.randn(1, 64, dim) * 0.02)
        self.meta_proj = nn.Sequential(
            nn.Linear(7, dim),
            nn.GELU(),
            nn.Linear(dim, 2 * dim),
        )
        self.support_proj = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([CrossAttnBlock(dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.prototypes = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.scale = nn.Parameter(torch.tensor(16.0))
        self.rig_disc = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, num_rigs))

    def _encode_patches(self, x: torch.Tensor) -> torch.Tensor:
        p = self.patch_embed(x).flatten(2).transpose(1, 2)  # (N, 64, dim)
        return p + self.pos_embed

    def forward(
        self,
        q_x: torch.Tensor,
        s_x: torch.Tensor,
        meta_vec: torch.Tensor,
        gmask: torch.Tensor,
        grl_lambda: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        B, K, C, H, W = s_x.shape
        q_tok = self._encode_patches(q_x)  # (B, 64, D)
        s_tok = self._encode_patches(s_x.reshape(B * K, C, H, W)).reshape(B, K * 64, -1)
        s_tok = self.support_proj(s_tok)

        m_in = torch.cat([meta_vec, gmask.unsqueeze(1)], dim=1)
        m_tok = self.meta_proj(m_in).view(B, 2, -1)  # (B, 2, D)
        x_tok = torch.cat([m_tok, q_tok], dim=1)  # (B, 66, D)

        for blk in self.blocks:
            x_tok = blk(x_tok, s_tok)

        emb = self.norm(x_tok[:, 2:, :]).mean(dim=1)
        z = F.normalize(emb, dim=-1)
        protos = F.normalize(self.prototypes, dim=-1)
        logits = self.scale.clamp(min=1.0, max=64.0) * (z @ protos.t())
        rig_logits = self.rig_disc(grad_reverse(emb, grl_lambda)) if grl_lambda > 0 else None
        return {"logits": logits, "emb": z, "rig_logits": rig_logits}
