"""WP36 v2: Band-Invariant StripCrossAttnNet + Strip-Shape Fusion + 4-Class Multi-Label (Step 2 & 3).

Fixes the 12 kHz vs 50 kHz band-count domain shift by collapsing active bands via top2
BEFORE the shared Strip-CNN, and fuses the learned Cross-Strip Attention embedding
with scale-invariant strip-order features (including 2xBSF parity fix).
Also evaluates 4-class multi-label sigmoid (IR, OR, Ball, Cage) for Step 3.

Usage:
    python scripts/analysis/p5_wp36_strip_v2.py --n-cls 3
    python scripts/analysis/p5_wp36_strip_v2.py --n-cls 4
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from p5_geom_cg_push import metrics_for
from p5_geom_snr_v4 import supcon_loss
from p5_wp36_strip_cnn import load_strip_bank


def collapse_active_bands(strips: np.ndarray, bmask: np.ndarray) -> np.ndarray:
    """strips: (N, 4, B, H, W), bmask: (B,). Returns top2 active band (N, 4, 1, H, W)."""
    active = np.where(bmask > 0.5)[0]
    s_act = strips[:, :, active, :, :]  # (N, 4, B_act, H, W)
    if len(active) >= 2:
        s_top2 = np.partition(s_act, -2, axis=2)[:, :, -2, :, :]
    else:
        s_top2 = s_act[:, :, 0, :, :]
    return s_top2[:, :, None, :, :].astype(np.float32)


def strip_shape_features(s_1ch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract 32-D scale-invariant features + det_score from (N, 4, 1, H=5, W=33) strips.

    W=33 spans [-0.5, +0.5] orders -> center [-0.15, +0.15] is indices 11:22.
    """
    s = np.clip(s_1ch[:, 0 if s_1ch.ndim == 4 else slice(None), ...], -3.0, 20.0)
    if s.ndim == 5:
        s = s[:, :, 0, :, :]  # (N, 4, 5, 33)
    # Peak within +-0.15 orders of each harmonic center -> (N, 4, 5)
    pk = np.max(s[:, :, :, 11:22], axis=3)
    pk_pos = np.maximum(pk, 0.0)

    # Family sums (0=OR, 1=IR, 2=Ball, 3=Cage) with 2*BSF parity fix (harmonic idx 1 = 2*BSF)
    or_sum = np.sort(pk_pos[:, 0, 0:3], axis=1)[:, -2:].sum(axis=1)
    ir_sum = np.sort(pk_pos[:, 1, 0:3], axis=1)[:, -2:].sum(axis=1)
    ba_sum = np.maximum(pk_pos[:, 2, 1] * 1.5, np.sort(pk_pos[:, 2, 0:3], axis=1)[:, -2:].sum(axis=1))
    ca_sum = pk_pos[:, 3, 0:2].sum(axis=1)

    sums = np.column_stack([ir_sum, or_sum, ba_sum, ca_sum])
    shares = sums / (sums.sum(axis=1, keepdims=True) + 1e-4)
    max_fam = np.column_stack([
        pk[:, 1, :].max(axis=1),
        pk[:, 0, :].max(axis=1),
        pk[:, 2, 0:3].max(axis=1),
        pk[:, 3, 0:2].max(axis=1),
    ])
    det_score = max_fam.max(axis=1)

    # L2-normalized 20-harmonic profile (4 families x 5 harmonics)
    flat_pos = pk_pos.reshape(len(s), -1)
    shape20 = flat_pos / (np.linalg.norm(flat_pos, axis=1, keepdims=True) + 1e-4)
    contrast = np.column_stack([
        ba_sum - or_sum,
        ba_sum - ir_sum,
        ir_sum - or_sum,
        pk_pos[:, 2, 1] / (pk_pos[:, 2, 0] + pk_pos[:, 2, 1] + 1e-4),
    ])
    feats = np.hstack([shares, sums, max_fam, contrast, shape20]).astype(np.float32)  # 36D
    return feats, det_score


class BandInvariantStripNet(nn.Module):
    """1-channel Shared Strip-CNN + Cross-Strip Attention + Shape36 Fusion."""

    def __init__(self, shape_dim: int = 36, dim: int = 64, n_cls: int = 3) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 5), padding=(0, 2)),
            nn.GroupNorm(1, 32),
            nn.GELU(),
            nn.Conv2d(32, dim, kernel_size=(3, 5), padding=(1, 2)),
            nn.GroupNorm(1, dim),
            nn.GELU(),
        )
        self.tok_proj = nn.Linear(2 * dim, dim)
        self.role_emb = nn.Parameter(torch.randn(1, 4, dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=2 * dim, dropout=0.15, activation="gelu", batch_first=True
        )
        self.cross_attn = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.shape_net = nn.Sequential(
            nn.LayerNorm(shape_dim),
            nn.Linear(shape_dim, dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(dim, dim),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(5 * dim),
            nn.Linear(5 * dim, dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(dim, dim),
        )
        self.prototypes = nn.Parameter(torch.randn(n_cls, dim) * 0.1)
        self.scale = 12.0
        self.ml_head = nn.Linear(dim, n_cls)

    def encode(self, s_1ch: torch.Tensor, shp: torch.Tensor) -> torch.Tensor:
        B, S, C, H, W = s_1ch.shape
        h = self.stem(s_1ch.view(B * S, C, H, W))
        tok = self.tok_proj(torch.cat([h.mean(dim=(-2, -1)), h.amax(dim=(-2, -1))], dim=-1)).view(B, S, -1)
        tok = self.cross_attn(tok + self.role_emb)
        hs = self.shape_net(shp)
        emb = self.fuse(torch.cat([tok.reshape(B, -1), hs], dim=-1))
        return F.normalize(emb, dim=-1)

    def forward(self, s_1ch: torch.Tensor, shp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode(s_1ch, shp)
        p = F.normalize(self.prototypes, dim=-1)
        return self.scale * (z @ p.t()), self.ml_head(z), z


def run_benchmark(bank: pd.DataFrame, n_cls: int) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Collapse bands + compute shape_36 once per row
    s1_f, s1_h, sh_f, sh_h, dets = [], [], [], [], []
    for _, r in bank.iterrows():
        sf = collapse_active_bands(r["strips"], r["bmask"])
        sh = collapse_active_bands(r["strips_h"], r["bmask"])
        f_vec, d_sc = strip_shape_features(sf)
        h_vec, _ = strip_shape_features(sh)
        s1_f.append(sf); s1_h.append(sh)
        sh_f.append(f_vec); sh_h.append(h_vec)
        dets.append(d_sc)
    bank = bank.copy()
    bank["s1_f"], bank["s1_h"] = s1_f, s1_h
    bank["sh_f"], bank["sh_h"] = sh_f, sh_h
    bank["det"] = dets

    rows, gate_rows = [], []
    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        for grp in sorted(sub["group"].unique()):
            if regime == "CG" and grp == "G12_saarland":
                continue
            tr = sub[sub["group"] != grp]
            te = sub[sub["group"] == grp]

            X_tr = np.concatenate(tr["s1_f"].to_list(), axis=0)
            S_tr = np.concatenate(tr["sh_f"].to_list(), axis=0)
            y_tr = np.concatenate(tr["labels"].to_list()) - 1
            g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr.iterrows()])
            if n_cls == 3:
                keep = y_tr < 3
                X_tr, S_tr, y_tr, g_tr = X_tr[keep], S_tr[keep], y_tr[keep], g_tr[keep]

            X_te = np.concatenate(te["s1_f"].to_list(), axis=0)
            S_te = np.concatenate(te["sh_f"].to_list(), axis=0)
            X_te_h = np.concatenate(te["s1_h"].to_list(), axis=0)
            S_te_h = np.concatenate(te["sh_h"].to_list(), axis=0)
            y_te = np.concatenate(te["labels"].to_list())
            det = np.concatenate(te["det"].to_list()) > 2.5

            pair_pools = {
                c: [p for p in [np.where((y_tr == c) & (g_tr == sg))[0] for sg in np.unique(g_tr)] if len(p)]
                for c in range(n_cls)
            }
            present_c = [c for c in range(n_cls) if len(pair_pools[c]) > 0]

            X_tr_t, S_tr_t, y_tr_t = torch.from_numpy(X_tr).to(device), torch.from_numpy(S_tr).to(device), torch.from_numpy(y_tr).to(device)
            X_te_t, S_te_t = torch.from_numpy(X_te).to(device), torch.from_numpy(S_te).to(device)
            X_teh_t, S_teh_t = torch.from_numpy(X_te_h).to(device), torch.from_numpy(S_te_h).to(device)

            p_cos_l, p_adp_l, p_ml_l = [], [], []
            for seed in range(5):
                torch.manual_seed(seed)
                srng = np.random.default_rng(seed)
                net = BandInvariantStripNet(shape_dim=S_tr.shape[1], dim=64, n_cls=n_cls).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=2e-2)
                net.train()
                for _ in range(350):
                    b_idx = np.array([
                        p[srng.integers(len(p))]
                        for c in present_c
                        for p in [pair_pools[c][srng.integers(len(pair_pools[c]))] for _ in range(14)]
                    ])
                    xb = X_tr_t[b_idx] * torch.empty((len(b_idx), 1, 1, 1, 1), device=device).uniform_(0.7, 1.3) + torch.randn_like(X_tr_t[b_idx]) * 0.08
                    sb = S_tr_t[b_idx] * torch.empty((len(b_idx), 1), device=device).uniform_(0.8, 1.2) + torch.randn_like(S_tr_t[b_idx]) * 0.06
                    yb = y_tr_t[b_idx]

                    opt.zero_grad()
                    cos_lg, ml_lg, z = net(xb, sb)
                    y_oh = F.one_hot(yb, num_classes=n_cls).float()
                    loss = F.cross_entropy(cos_lg, yb, label_smoothing=0.05) + 0.3 * supcon_loss(z, yb, 0.1) + 0.5 * F.binary_cross_entropy_with_logits(ml_lg, y_oh)
                    loss.backward()
                    opt.step()

                net.eval()
                with torch.no_grad():
                    cos_te, ml_te, z_te = net(X_te_t, S_te_t)
                    p4 = np.zeros((len(X_te), 4)); p4[:, :n_cls] = F.softmax(cos_te, dim=-1).cpu().numpy()
                    p_cos_l.append(p4)
                    pm4 = np.zeros((len(X_te), 4)); pm4[:, :n_cls] = torch.sigmoid(ml_te).cpu().numpy()
                    p_ml_l.append(pm4)

                    protos = []
                    for c in range(n_cls):
                        if c in present_c:
                            c_idx = np.concatenate(pair_pools[c])
                            hi = torch.from_numpy(srng.integers(len(X_te_h), size=128)).to(device)
                            fi = torch.from_numpy(c_idx[srng.integers(len(c_idx), size=128)]).to(device)
                            sc = torch.empty((128, 1, 1, 1, 1), device=device).uniform_(0.5, 1.5)
                            x_syn = X_teh_t[hi] + torch.clamp(X_tr_t[fi], min=0.0) * sc
                            s_syn = S_teh_t[hi] + torch.clamp(S_tr_t[fi], min=0.0) * sc.view(128, 1)
                            protos.append(F.normalize(net.encode(x_syn, s_syn).mean(0), dim=0))
                        else:
                            protos.append(torch.zeros(64, device=device))
                    P = torch.stack(protos, dim=0)
                    pt4 = np.zeros((len(X_te), 4)); pt4[:, :n_cls] = F.softmax(12.0 * (z_te @ P.t()), dim=-1).cpu().numpy()
                    p_adp_l.append(pt4)

            p_cos = np.mean(p_cos_l, axis=0)
            p_adp = np.mean(p_adp_l, axis=0)
            p_ens = 0.5 * p_cos + 0.5 * p_adp

            for name, parr in (("v2_cos", p_cos), ("v2_adp", p_adp), ("v2_ens50", p_ens)):
                yp = np.argmax(parr, axis=1) + 1
                rows.append({"group": grp, "regime": regime, "method": f"{name}_win", **metrics_for(y_te, yp)})
                if det.sum() >= 10:
                    rows.append({"group": grp, "regime": regime, "method": f"{name}_det", **metrics_for(y_te[det], yp[det])})

            psort = np.sort(p_ens, axis=1)
            margin = psort[:, -1] - psort[:, -2]
            yp = np.argmax(p_ens, axis=1) + 1
            for thr in (0.0, 0.15, 0.30, 0.45):
                mask = det & (margin >= thr)
                if mask.sum() >= 5:
                    gate_rows.append({
                        "regime": regime, "group": grp, "margin_thr": thr,
                        "cov_of_det": float(mask.sum() / max(det.sum(), 1)),
                        **metrics_for(y_te[mask], yp[mask]),
                    })

    out_dir = ROOT / "outputs" / "p5" / "wp36_strip_cnn"
    out_dir.mkdir(parents=True, exist_ok=True)
    rdf = pd.DataFrame(rows)
    rdf.to_csv(out_dir / f"logo_strip_v2_{n_cls}cls.csv", index=False, float_format="%.4f")
    gdf = pd.DataFrame(gate_rows)
    gdf.to_csv(out_dir / f"logo_strip_v2_{n_cls}cls_gating.csv", index=False, float_format="%.4f")

    print(f"\n=== WP36 v2 Band-Invariant Strip+Shape ({n_cls}-Class LOGO) ===")
    print(rdf[rdf["method"].isin(["v2_cos_det", "v2_adp_det", "v2_ens50_det"])].groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].mean().round(4).to_string())
    print(f"\n=== WP36 v2 Confidence Gating ({n_cls}-Class, v2_ens50_det) ===")
    print(gdf.groupby(["regime", "margin_thr"])[["cov_of_det", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].mean().round(4).to_string())
    return rdf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cls", type=int, default=3)
    args = ap.parse_args()
    bank = load_strip_bank()
    run_benchmark(bank, args.n_cls)


if __name__ == "__main__":
    main()
