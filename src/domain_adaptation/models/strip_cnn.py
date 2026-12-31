"""Step 2 & 3 Architecture: Geometry-Aligned 4-Strip CNN + Cross-Strip Attention.

Extracts 4 aligned 2D local order-spectrum strips (BPFO, BPFI, BSF, FTF):
  Each strip covers H=5 harmonics x W=33 order bins (+-0.5 orders) x B=6 frequency bands
  (supporting up to 48 kHz with a per-band validity mask).
A shared 2D ConvNeXt strip encoder processes all 4 strips identically, followed by
Cross-Strip Self-Attention and dual outputs (3/4-class Cosine Prototypes + multi-label sigmoid).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from domain_adaptation.bearings import BearingGeometry, bsf_of
from domain_adaptation.features.cot import time_envelope
from domain_adaptation.features.geofree import _spectrum

STRIP_BANDS: list[tuple[float, float] | None] = [
    None,
    (500.0, 2000.0),
    (2000.0, 4000.0),
    (4000.0, 6500.0),
    (6500.0, 16000.0),
    (16000.0, 48000.0),
]


def extract_4strips_window(
    signal: np.ndarray,
    fs_hz: float,
    rpm: float,
    geom: BearingGeometry,
    bands: list[tuple[float, float] | None] = STRIP_BANDS,
    n_harm: int = 5,
    half_w: float = 0.5,
    n_bins: int = 33,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (C, 4, B, H, W) masked local-SNR order strips and (B,) band_mask."""
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim == 1:
        sig = sig[:, None]
    n_ch = sig.shape[1]
    n_b = len(bands)
    f_shaft = float(rpm) / 60.0

    bsf_val = float(geom.bsf) if hasattr(geom, "bsf") and geom.bsf is not None else bsf_of(geom)
    base_orders = np.array([geom.bpfo, geom.bpfi, bsf_val, geom.ftf], dtype=np.float64)
    # Mask centers for background exclusion (+-0.12 around 1..5x fault harmonics + 1..3x shaft)
    mask_centers = []
    for bo in base_orders:
        for h in range(1, n_harm + 1):
            mask_centers.append(h * bo)
    mask_centers.extend([1.0, 2.0, 3.0])
    mask_centers_arr = np.asarray(mask_centers, dtype=np.float64)

    offsets = np.linspace(-half_w, half_w, n_bins, dtype=np.float64)
    strips = np.zeros((n_ch, 4, n_b, n_harm, n_bins), dtype=np.float32)
    band_mask = np.zeros(n_b, dtype=np.float32)

    for bi, b in enumerate(bands):
        if b is not None and b[1] >= 0.5 * fs_hz:
            continue
        band_mask[bi] = 1.0
        for ch in range(n_ch):
            env = time_envelope(sig[:, ch], fs_hz, band_hz=b, whiten=True, squared=True)
            f, sp = _spectrum(env, 1.0 / fs_hz)
            order_axis = f / f_shaft
            spec_pos = np.maximum(sp, 1e-30)

            fault_mask = np.zeros_like(order_axis, dtype=bool)
            for mc in mask_centers_arr:
                fault_mask |= np.abs(order_axis - mc) <= 0.12

            max_ord = float(order_axis[-1])
            for fi, bo in enumerate(base_orders):
                for hi in range(n_harm):
                    center = (hi + 1) * bo
                    if center <= 0.2 or center >= max_ord - half_w:
                        continue
                    bg_m = (np.abs(order_axis - center) <= 1.0) & (~fault_mask) & (order_axis > 0.25)
                    bg = float(np.median(spec_pos[bg_m])) if np.sum(bg_m) >= 5 else float(np.median(spec_pos))
                    grid = center + offsets
                    vals = np.interp(grid, order_axis, spec_pos, left=bg, right=bg)
                    strips[ch, fi, bi, hi] = np.log1p(vals / max(bg, 1e-30)).astype(np.float32)

    return strips, band_mask


def normalize_strips(
    raw_healthy: np.ndarray,
    raw_target: np.ndarray,
    band_mask: np.ndarray,
    ch_mode: str = "top2",
) -> np.ndarray:
    """Reference Z-score + top2 channel consensus + per-band centering -> (N, 4, B, H, W)."""
    mu = np.mean(raw_healthy, axis=0)
    sd = np.maximum(np.std(raw_healthy, axis=0), 1e-4)
    z_ch = (raw_target - mu[None]) / sd[None]
    if z_ch.shape[1] == 1:
        z_mb = z_ch[:, 0]
    elif ch_mode == "top2":
        z_mb = np.partition(z_ch, -2, axis=1)[:, -2]
    else:
        z_mb = np.median(z_ch, axis=1)

    z_mb = np.clip(z_mb, -4.0, 20.0)
    # Per-band cross-order centering across (4, H, W)
    for bi in range(z_mb.shape[2]):
        if band_mask[bi] > 0.5:
            med = np.median(z_mb[:, :, bi, :, :], axis=(1, 2, 3), keepdims=True)
            z_mb[:, :, bi, :, :] = z_mb[:, :, bi, :, :] - med
        else:
            z_mb[:, :, bi, :, :] = 0.0
    return z_mb.astype(np.float32)


class _StripBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=(3, 5), padding=(1, 2), groups=dim)
        self.norm = nn.GroupNorm(1, dim)
        self.pw1 = nn.Conv2d(dim, 2 * dim, kernel_size=1)
        self.pw2 = nn.Conv2d(2 * dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.norm(h)
        h = F.gelu(self.pw1(h))
        h = self.pw2(h)
        return x + h


class StripCrossAttnNet(nn.Module):
    """Shared 2D Strip-CNN + Cross-Strip Attention + Cosine Prototype & Multi-Label Heads."""

    def __init__(self, in_bands: int = 6, dim: int = 64, n_cls: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_bands, dim, kernel_size=(1, 5), padding=(0, 2)),
            nn.GroupNorm(1, dim),
            nn.GELU(),
        )
        self.enc = nn.Sequential(_StripBlock(dim), _StripBlock(dim))
        self.tok_proj = nn.Linear(2 * dim, dim)
        self.role_emb = nn.Parameter(torch.randn(1, 4, dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=2 * dim, dropout=0.1, activation="gelu", batch_first=True
        )
        self.cross_attn = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head_proj = nn.Sequential(
            nn.LayerNorm(4 * dim),
            nn.Linear(4 * dim, dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(dim, dim),
        )
        self.prototypes = nn.Parameter(torch.randn(n_cls, dim) * 0.1)
        self.scale = 12.0
        self.ml_head = nn.Linear(dim, n_cls)

    def encode(self, strips: torch.Tensor, band_mask: torch.Tensor | None = None) -> torch.Tensor:
        """strips: (B, 4, in_bands, H, W). Returns L2-normalized (B, dim) embedding."""
        B, S, C, H, W = strips.shape
        x = strips
        if band_mask is not None:
            x = x * band_mask[:, None, :, None, None]
        x = x.view(B * S, C, H, W)
        h = self.enc(self.stem(x))  # (B*S, dim, H, W)
        h_mean = h.mean(dim=(-2, -1))
        h_max = h.amax(dim=(-2, -1))
        tok = self.tok_proj(torch.cat([h_mean, h_max], dim=-1)).view(B, S, -1)
        tok = self.cross_attn(tok + self.role_emb)
        emb = self.head_proj(tok.reshape(B, -1))
        return F.normalize(emb, dim=-1)

    def forward(
        self, strips: torch.Tensor, band_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (cos_logits, ml_logits, emb)."""
        z = self.encode(strips, band_mask)
        p = F.normalize(self.prototypes, dim=-1)
        cos_logits = self.scale * (z @ p.t())
        ml_logits = self.ml_head(z)
        return cos_logits, ml_logits, z
