"""WP32 v6: 3-class (IR, OR, Ball) CosineMLP + WP32c Transplant on Order-SNR features.

Combines:
  - Local Order-Line SNR + symmetric sidebands (from cache_p5_geom_snr)
  - 3-class CosineMLP + SupCon + WP32c Target-Calibrated Transplant Prototypes
  - Hybrid with parameter-free Harmonic-Sum Order-SNR physics (phys_v5)

Usage:
    python scripts/analysis/p5_geom_snr_v4.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))

from p4_baselines import reference_condition  # noqa: E402
from p4_v111 import cap  # noqa: E402
from p5_bank_parity import PARITY_MAP, prepare_meta  # noqa: E402
from p5_geom_snr import CACHE_DIR, GEOM_SETS  # noqa: E402
from p5_geom_snr_v2 import compact_16_features, metrics_for  # noqa: E402
from p5_geom_snr_v3 import phys_probs  # noqa: E402
from p5_geom_typing import supcon_loss  # noqa: E402


class CosineMLP3(nn.Module):
    def __init__(self, in_dim: int = 16) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 64), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, 64), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, 32),
        )
        self.prototypes = nn.Parameter(torch.randn(3, 32) * 0.02)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.enc(x), dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        p = F.normalize(self.prototypes, dim=-1)
        return 12.0 * (z @ p.t()), z


def main() -> None:
    records = []
    for ds in GEOM_SETS:
        meta = pd.read_parquet(CACHE_DIR / f"{ds}_meta.parquet")
        X_all = np.load(CACHE_DIR / f"{ds}.npz")["X"]
        active = [k for k in range(X_all.shape[1]) if np.isfinite(X_all[:, k, :]).any()]
        X = np.nan_to_num(X_all[:, active, :], nan=0.0).astype(np.float64)
        df = prepare_meta(ds, meta)
        wp_ds = PARITY_MAP.get(ds, ds)

        for u, d in df.groupby("unit"):
            h, f = d[d.label == 0], d[(d.label >= 1) & (d.label <= 4)]
            if h.empty or f.empty:
                continue
            R = reference_condition(wp_ds, h)
            refR = cap(h[h.condition.isin(R) & (h.half == 1)])
            for regime in ("SC", "CG"):
                for c in sorted(set(d.condition)):
                    if regime == "CG" and c in R and len(set(h.condition)) > 1:
                        continue
                    ref = cap(h[(h.condition == c) & (h.half == 1)]) if regime == "SC" else refR
                    neg = cap(h[(h.condition == c) & (h.half == 2)])
                    pos = cap(f[f.condition == c])
                    if len(ref) < 9 or pos.empty:
                        continue
                    mu = np.mean(X[ref.index], axis=0)
                    sd = np.maximum(np.std(X[ref.index], axis=0), 1e-4)
                    for sub_df, is_h in ((neg, True), (pos, False)):
                        if sub_df.empty:
                            continue
                        z_mb = (X[sub_df.index] - mu[None]) / sd[None]
                        feats, _, _ = compact_16_features(z_mb)
                        pp = phys_probs(z_mb)
                        records.append({
                            "group": df["group"].iloc[0], "regime": regime, "is_healthy": is_h,
                            "recordings": sub_df["recording"].to_numpy(),
                            "labels": sub_df["label"].to_numpy(dtype=np.int64),
                            "feats": feats, "p_phys": pp,
                        })

    bank = pd.DataFrame(records)
    groups = sorted(bank["group"].unique())
    rows = []
    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        for grp in groups:
            tr_df = sub[(sub["group"] != grp) & (~sub["is_healthy"])]
            te_df = sub[(sub["group"] == grp) & (~sub["is_healthy"])]
            te_h_df = sub[(sub["group"] == grp) & (sub["is_healthy"])]
            if tr_df.empty or te_df.empty:
                continue

            X_tr = np.vstack(tr_df["feats"].to_list())
            y_tr = np.concatenate(tr_df["labels"].to_list()) - 1
            g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr_df.iterrows()])
            X_te = np.vstack(te_df["feats"].to_list())
            y_te = np.concatenate(te_df["labels"].to_list())
            rec_te = np.concatenate(te_df["recordings"].to_list())
            p_phys = np.vstack(te_df["p_phys"].to_list())
            X_te_h = np.vstack(te_h_df["feats"].to_list()) if len(te_h_df) else np.zeros((16, X_tr.shape[1]), dtype=np.float32)

            pair_pools = {}
            for c in range(3):
                for sg in np.unique(g_tr):
                    idx = np.where((y_tr == c) & (g_tr == sg))[0]
                    if len(idx):
                        pair_pools.setdefault(c, []).append(idx)

            p_mlp_l, p_tr_l = [], []
            for seed in range(5):
                torch.manual_seed(seed)
                srng = np.random.default_rng(seed)
                m = CosineMLP3(X_tr.shape[1])
                opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
                m.train()
                for _ in range(400):
                    b_idx = []
                    for c in range(3):
                        pools = pair_pools[c]
                        for _ in range(16):
                            p = pools[srng.integers(len(pools))]
                            b_idx.append(p[srng.integers(len(p))])
                    b_idx = np.array(b_idx)
                    xb = torch.from_numpy(X_tr[b_idx])
                    xb = xb * (0.8 + 0.4 * torch.rand(xb.size(0), 1)) + torch.randn_like(xb) * 0.1
                    yb = torch.from_numpy(y_tr[b_idx])
                    opt.zero_grad()
                    lg, z = m(xb)
                    loss = F.cross_entropy(lg, yb, label_smoothing=0.05) + 0.3 * supcon_loss(z, yb, 0.1)
                    loss.backward()
                    opt.step()
                m.eval()
                with torch.no_grad():
                    lg_te, z_te = m(torch.from_numpy(X_te))
                    p3 = F.softmax(lg_te, dim=-1).numpy()
                    p4 = np.zeros((len(X_te), 4))
                    p4[:, :3] = p3
                    p_mlp_l.append(p4)

                    protos = []
                    for c in range(3):
                        c_idx = np.concatenate(pair_pools[c])
                        sel_src = c_idx[srng.integers(len(c_idx), size=128)]
                        sel_h = srng.integers(len(X_te_h), size=128)
                        scale = srng.uniform(0.5, 1.5, size=(128, 1)).astype(np.float32)
                        x_tr = X_te_h[sel_h] + np.maximum(X_tr[sel_src], 0.0) * scale
                        protos.append(F.normalize(m.encode(torch.from_numpy(x_tr)).mean(0), dim=0))
                    P = torch.stack(protos, dim=0)
                    pt3 = F.softmax(12.0 * (z_te @ P.t()), dim=-1).numpy()
                    pt4 = np.zeros((len(X_te), 4))
                    pt4[:, :3] = pt3
                    p_tr_l.append(pt4)

            p_mlp = np.mean(p_mlp_l, axis=0)
            p_tr = np.mean(p_tr_l, axis=0)
            p_hyb = 0.5 * p_phys + 0.25 * p_mlp + 0.25 * p_tr
            det = np.max(X_te[:, 8:12], axis=1) > 2.5

            for name, parr in (("cos_mlp3", p_mlp), ("wp32c_snr3", p_tr), ("hybrid_v6", p_hyb)):
                yp = np.argmax(parr, axis=1) + 1
                rows.append({"group": grp, "regime": regime, "method": f"{name}_win", **metrics_for(y_te, yp)})
                if det.sum() >= 10:
                    rows.append({"group": grp, "regime": regime, "method": f"{name}_det", **metrics_for(y_te[det], yp[det])})
                rdf_rec = pd.DataFrame({"rec": rec_te, "y": y_te, "p0": parr[:, 0], "p1": parr[:, 1], "p2": parr[:, 2], "p3": parr[:, 3]})
                grec = rdf_rec.groupby("rec").mean()
                yp_rec = np.argmax(grec[["p0", "p1", "p2", "p3"]].to_numpy(), axis=1) + 1
                rows.append({"group": grp, "regime": regime, "method": f"{name}_rec", **metrics_for(grec["y"].to_numpy(int), yp_rec)})

    rdf = pd.DataFrame(rows)
    print("\n=== WP32 v6 3-Class CosineMLP + WP32c + Harmonic-Sum SNR (6 LOGO Groups) ===")
    print(rdf.groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
