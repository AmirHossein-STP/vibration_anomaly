"""End-to-End Zero-Shot Bearing Fault Typing Pipeline (WP32 v17).

Combines:
  1. Fault-order-masked local order-line SNR extraction across frequency bands
  2. Multi-channel top-2 consensus + per-band cross-order centering (top2_bctr)
  3. 2xBSF-balanced + L2-normalized 24-order shape features (shape_44)
  4. 5-seed CosineMLP + healthy-adapted prototype ensemble (ens50) with
     detection gating (max_z > det_thr) and confidence margin gating (abstain).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from domain_adaptation.bearings import BearingGeometry, bsf_of
from domain_adaptation.features.cot import time_envelope
from domain_adaptation.features.geofree import _spectrum

DEFAULT_BANDS: list[tuple[float, float] | None] = [
    None,
    (500.0, 2000.0),
    (2000.0, 4000.0),
    (4000.0, 6500.0),
]
FAULT_CLASSES = {1: "IR", 2: "OR", 3: "Ball"}


def _fault_orders_24(geom: BearingGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Return 24 target order positions and mask centers around fault harmonics."""
    bpfo = geom.bpfo
    bpfi = geom.bpfi
    bsf = float(geom.bsf) if hasattr(geom, "bsf") and geom.bsf is not None else bsf_of(geom)
    ftf = geom.ftf
    orders = np.array([
        bpfo, 2 * bpfo, 3 * bpfo, 4 * bpfo, 5 * bpfo,
        bpfi, 2 * bpfi, 3 * bpfi, 4 * bpfi, 5 * bpfi,
        bpfi - 1.0, bpfi + 1.0, bpfi - 2.0, bpfi + 2.0,
        bpfo - 1.0, bpfo + 1.0,
        bsf, 2 * bsf, 3 * bsf,
        2 * bsf - ftf, 2 * bsf + ftf,
        ftf, 2 * ftf,
        1.0,
    ], dtype=np.float64)
    mask_centers = np.array([
        bpfo, 2 * bpfo, 3 * bpfo, 4 * bpfo, 5 * bpfo,
        bpfi, 2 * bpfi, 3 * bpfi, 4 * bpfi, 5 * bpfi,
        bsf, 2 * bsf, 3 * bsf, 4 * bsf,
        ftf, 2 * ftf,
        1.0, 2.0, 3.0,
    ], dtype=np.float64)
    return orders, mask_centers


def read_24_orders_masked_snr(
    order_axis: np.ndarray,
    spec: np.ndarray,
    geom: BearingGeometry,
    peak_tol: float = 0.12,
    bg_half_width: float = 1.0,
    mask_tol: float = 0.12,
) -> np.ndarray:
    """Extract 24 raw log-energies and 24 fault-order-masked local log-SNRs (48 dims)."""
    orders, mask_centers = _fault_orders_24(geom)
    spec_pos = np.maximum(spec, 1e-30)
    total = float(np.sum(spec_pos) + 1e-30)

    fault_mask = np.zeros_like(order_axis, dtype=bool)
    for mc in mask_centers:
        fault_mask |= np.abs(order_axis - mc) <= mask_tol

    raw_e = np.zeros(24, dtype=np.float64)
    loc_snr = np.zeros(24, dtype=np.float64)
    for i, ord_val in enumerate(orders):
        if ord_val <= 0.1 or ord_val >= order_axis[-1] - peak_tol:
            continue
        pm = np.abs(order_axis - ord_val) <= peak_tol
        if not np.any(pm):
            continue
        peak = float(np.max(spec_pos[pm]))
        raw_e[i] = np.log1p(peak / total * 1e4)

        bg_m = (np.abs(order_axis - ord_val) <= bg_half_width) & (~fault_mask) & (order_axis > 0.25)
        if np.sum(bg_m) >= 5:
            bg = float(np.median(spec_pos[bg_m]))
        else:
            fb = (np.abs(order_axis - ord_val) <= bg_half_width) & (~pm) & (order_axis > 0.25)
            bg = float(np.median(spec_pos[fb])) if np.any(fb) else float(np.median(spec_pos))
        loc_snr[i] = np.log1p(peak / max(bg, 1e-30))
    return np.concatenate([raw_e, loc_snr]).astype(np.float32)


def extract_window_orders(
    signal: np.ndarray,
    fs_hz: float,
    rpm: float,
    geom: BearingGeometry,
    bands: list[tuple[float, float] | None] = DEFAULT_BANDS,
) -> np.ndarray:
    """Extract (C, B, 48) masked-SNR features for one window of shape (N,) or (N, C)."""
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim == 1:
        sig = sig[:, None]
    f_shaft = float(rpm) / 60.0
    n_ch = sig.shape[1]
    out = np.full((n_ch, len(bands), 48), np.nan, dtype=np.float32)
    for ch in range(n_ch):
        w = sig[:, ch]
        for bi, b in enumerate(bands):
            if b is not None and b[1] >= 0.5 * fs_hz:
                continue
            env = time_envelope(w, fs_hz, band_hz=b, whiten=True, squared=True)
            f, sp = _spectrum(env, 1.0 / fs_hz)
            out[ch, bi] = read_24_orders_masked_snr(f / f_shaft, sp, geom)
    return out


def build_shape44_features(
    z_ch: np.ndarray,
    ch_mode: str = "top2",
    band_center: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert reference-normalized (N, C, B, 48) to (feats_44, det_score)."""
    if z_ch.shape[1] == 1:
        z_mb = z_ch[:, 0, :, :]
    elif ch_mode == "top2":
        z_mb = np.partition(z_ch, -2, axis=1)[:, -2, :, :]
    elif ch_mode == "median":
        z_mb = np.median(z_ch, axis=1)
    else:
        raise ValueError(f"Unsupported ch_mode: {ch_mode}")

    if band_center:
        z_mb = z_mb.copy()
        snr_raw = z_mb[:, :, 24:]
        z_mb[:, :, 24:] = snr_raw - np.median(snr_raw, axis=2, keepdims=True)

    snr = np.clip(z_mb[:, :, 24:], -3.0, 20.0)
    s = np.partition(snr, -2, axis=1)[:, -2, :] if snr.shape[1] >= 2 else snr[:, 0, :]
    s_pos = np.maximum(s, 0.0)

    or_sum = np.sort(s_pos[:, 0:3], axis=1)[:, -2:].sum(axis=1)
    ir_sum = np.sort(s_pos[:, 5:8], axis=1)[:, -2:].sum(axis=1)
    ba_sum = np.maximum(s_pos[:, 17] * 1.5, np.sort(s_pos[:, 16:19], axis=1)[:, -2:].sum(axis=1))
    ca_sum = s_pos[:, 21:23].sum(axis=1)

    or_max = np.max(s[:, 0:5], axis=1)
    ir_max = np.max(s[:, 5:10], axis=1)
    ba_max = np.max(s[:, 16:19], axis=1)
    ca_max = np.max(s[:, 21:23], axis=1)

    ir_sb = np.max(s[:, 10:14], axis=1)
    or_sb = np.max(s[:, 14:16], axis=1)
    ba_sb = np.max(s[:, 19:21], axis=1)

    sums = np.column_stack([ir_sum, or_sum, ba_sum, ca_sum])
    shares = sums / (sums.sum(axis=1, keepdims=True) + 1e-4)
    bsf2_dom = s_pos[:, 17] / (s_pos[:, 16] + s_pos[:, 17] + 1e-4)
    s_dir = s_pos / (np.linalg.norm(s_pos, axis=1, keepdims=True) + 1e-4)

    feats_44 = np.hstack([
        shares,
        sums,
        np.column_stack([ir_max, or_max, ba_max, ca_max]),
        np.column_stack([ir_sb, or_sb, ba_sb, ir_sb - or_sb]),
        np.column_stack([ba_sum - or_sum, ba_sum - ir_sum, ir_sum - or_sum, bsf2_dom]),
        s_dir,
    ]).astype(np.float32)
    det_score = np.max(np.column_stack([ir_max, or_max, ba_max, ca_max]), axis=1)
    return feats_44, det_score


class CosineMLP(nn.Module):
    def __init__(self, in_dim: int = 44, n_cls: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
        )
        self.prototypes = nn.Parameter(torch.randn(n_cls, 32) * 0.1)
        self.scale = 12.0

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        p = F.normalize(self.prototypes, dim=-1)
        return self.scale * (z @ p.t()), z


def _supcon_loss(z: torch.Tensor, y: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    sim = (z @ z.t()) / temp
    mask = (y.unsqueeze(0) == y.unsqueeze(1)) & (~torch.eye(len(y), dtype=torch.bool, device=z.device))
    sim = sim - torch.eye(len(y), device=z.device) * 1e9
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_cnt = mask.sum(dim=1).clamp(min=1)
    return -(mask * log_prob).sum(dim=1).div(pos_cnt).mean()


@dataclass
class TypingResult:
    probs: np.ndarray
    det_score: np.ndarray
    det_mask: np.ndarray
    confident_mask: np.ndarray
    window_preds: np.ndarray
    summary_probs: np.ndarray
    summary_label: str


class ZeroShotFaultTyper:
    """5-seed CosineMLP + healthy-adapted prototype ensemble (WP32 v17)."""

    def __init__(self, in_dim: int = 44, n_seeds: int = 5) -> None:
        self.in_dim = in_dim
        self.n_seeds = n_seeds
        self.models: list[CosineMLP] = []
        self.class_samples: dict[int, np.ndarray] = {}

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        g_tr: np.ndarray | None = None,
        epochs: int = 500,
    ) -> "ZeroShotFaultTyper":
        """Train 5-seed CosineMLP on shape_44 features (y_tr in {1, 2, 3})."""
        y0 = np.asarray(y_tr, dtype=int) - 1
        if g_tr is None:
            g_tr = np.zeros(len(y0), dtype=int)
        pair_pools = {
            c: [p for p in [np.where((y0 == c) & (g_tr == sg))[0] for sg in np.unique(g_tr)] if len(p)]
            for c in range(3)
        }
        self.class_samples = {c: X_tr[y0 == c].copy() for c in range(3)}
        self.models = []
        for seed in range(self.n_seeds):
            torch.manual_seed(seed)
            srng = np.random.default_rng(seed)
            m = CosineMLP(self.in_dim, n_cls=3)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
            m.train()
            for _ in range(epochs):
                b_idx = np.array([
                    p[srng.integers(len(p))]
                    for c in range(3)
                    for p in [pair_pools[c][srng.integers(len(pair_pools[c]))] for _ in range(16)]
                ])
                xb = torch.from_numpy(X_tr[b_idx].astype(np.float32))
                xb = xb * (0.8 + 0.4 * torch.rand(xb.size(0), 1)) + torch.randn_like(xb) * 0.08
                yb = torch.from_numpy(y0[b_idx])
                opt.zero_grad()
                lg, z = m(xb)
                loss = F.cross_entropy(lg, yb, label_smoothing=0.05) + 0.3 * _supcon_loss(z, yb, 0.1)
                loss.backward()
                opt.step()
            m.eval()
            self.models.append(m)
        return self

    def predict(
        self,
        raw_healthy: np.ndarray,
        raw_target: np.ndarray,
        det_thr: float = 2.5,
        margin_thr: float = 0.30,
    ) -> TypingResult:
        """Predict fault types from raw (N, C, B, 48) healthy reference & target windows."""
        if not self.models:
            raise RuntimeError("ZeroShotFaultTyper must be fit() before predict().")
        active = [k for k in range(raw_healthy.shape[2]) if np.isfinite(raw_healthy[:, :, k, :]).any()]
        rh = np.nan_to_num(raw_healthy[:, :, active, :], nan=0.0).astype(np.float64)
        rt = np.nan_to_num(raw_target[:, :, active, :], nan=0.0).astype(np.float64)

        mu = np.mean(rh, axis=0)
        sd = np.maximum(np.std(rh, axis=0), 1e-4)
        feats_h, _ = build_shape44_features((rh - mu[None]) / sd[None])
        feats_t, det_score = build_shape44_features((rt - mu[None]) / sd[None])

        srng = np.random.default_rng(0)
        p_mlp_l, p_tr_l = [], []
        with torch.no_grad():
            xt = torch.from_numpy(feats_t)
            for m in self.models:
                lg, z_te = m(xt)
                p_mlp_l.append(F.softmax(lg, dim=-1).numpy())
                protos = []
                for c in range(3):
                    pool = self.class_samples[c]
                    x_aug = feats_h[srng.integers(len(feats_h), size=128)] + np.maximum(
                        pool[srng.integers(len(pool), size=128)], 0.0
                    ) * srng.uniform(0.5, 1.5, size=(128, 1)).astype(np.float32)
                    protos.append(F.normalize(m.encode(torch.from_numpy(x_aug)).mean(0), dim=0))
                P = torch.stack(protos, dim=0)
                p_tr_l.append(F.softmax(12.0 * (z_te @ P.t()), dim=-1).numpy())

        probs = 0.5 * np.mean(p_mlp_l, axis=0) + 0.5 * np.mean(p_tr_l, axis=0)
        psort = np.sort(probs, axis=1)
        margin = psort[:, -1] - psort[:, -2]
        det_mask = det_score > det_thr
        conf_mask = det_mask & (margin >= margin_thr)

        raw_cls = np.argmax(probs, axis=1) + 1
        win_preds = np.where(~det_mask, 0, np.where(conf_mask, raw_cls, -1))

        if conf_mask.any():
            sum_probs = probs[conf_mask].mean(axis=0)
            sum_lbl = FAULT_CLASSES[int(np.argmax(sum_probs) + 1)]
        elif det_mask.any():
            sum_probs = probs[det_mask].mean(axis=0)
            sum_lbl = "Abstain"
        else:
            sum_probs = np.zeros(3, dtype=np.float32)
            sum_lbl = "Healthy/Undetected"

        return TypingResult(
            probs=probs,
            det_score=det_score,
            det_mask=det_mask,
            confident_mask=conf_mask,
            window_preds=win_preds,
            summary_probs=sum_probs,
            summary_label=sum_lbl,
        )

    def save(self, path: str | Path) -> None:
        torch.save({
            "in_dim": self.in_dim,
            "n_seeds": self.n_seeds,
            "state_dicts": [m.state_dict() for m in self.models],
            "class_samples": self.class_samples,
        }, path)

    @classmethod
    def load(cls, path: str | Path) -> "ZeroShotFaultTyper":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(in_dim=ckpt["in_dim"], n_seeds=ckpt["n_seeds"])
        obj.class_samples = ckpt["class_samples"]
        obj.models = []
        for sd in ckpt["state_dicts"]:
            m = CosineMLP(obj.in_dim, n_cls=3)
            m.load_state_dict(sd)
            m.eval()
            obj.models.append(m)
        return obj
