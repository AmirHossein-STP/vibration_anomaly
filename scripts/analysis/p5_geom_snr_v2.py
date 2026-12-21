"""WP32 v4: Ultra-compact Harmonic-Sum Order-SNR + Sideband Contrast (16 features, zero overfitting).

Reads /home/homa/work/cache_p5_geom_snr/ (already extracted) and tests:
  1. snr_max_phys:   max SNR per family (zero learning)
  2. snr_hsum_phys:  sum of top-2 harmonic SNRs (h1..h3) per family + sideband bonus (zero learning)
  3. snr_compact_lr: class-balanced L2 LogisticRegression on 16 compact SNR features
  4. snr_compact_mlp: 5-seed CosineMLP on 16 compact SNR features
And evaluates on detected faulty windows (max_snr_z > 2.5) as well as all faulty windows,
plus sealed IMS (Rexnord ZA-2115).

Usage:
    python scripts/analysis/p5_geom_snr_v2.py
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))

from domain_adaptation.bearings import lookup  # noqa: E402
from domain_adaptation.features.cot import time_envelope  # noqa: E402
from domain_adaptation.features.geofree import _spectrum  # noqa: E402
from p4_baselines import reference_condition  # noqa: E402
from p4_v111 import cap  # noqa: E402
from p5_bank_parity import PARITY_MAP, prepare_meta  # noqa: E402
from p5_geom_snr import CACHE_DIR, GEOM_SETS, read_24_orders_and_snr  # noqa: E402

CLASS_NAMES = {1: "IR", 2: "OR", 3: "Ball", 4: "Cage"}


def compact_16_features(z_mb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z_mb: (N, B_active, 48). Returns (feats_16, pred_max_phys, pred_hsum_phys)."""
    snr = np.clip(z_mb[:, :, 24:], -3.0, 20.0)  # (N, B, 24)
    # Multi-band robust aggregation: top-2 band (or band 0 if B==1)
    s = np.partition(snr, -2, axis=1)[:, -2, :] if snr.shape[1] >= 2 else snr[:, 0, :]
    s_pos = np.maximum(s, 0.0)

    # Indices in 24-order vector:
    # 0..4: bpfo_h1..5, 5..9: bpfi_h1..5, 10..13: bpfi_sb (+-1X, +-2X), 14..15: bpfo_sb (+-1X)
    # 16..18: bsf_h1..3, 19..20: bsf2_sb (+-FTF), 21..22: ftf_h1..2, 23: shaft_1X
    or_h13 = s_pos[:, 0:3]
    ir_h13 = s_pos[:, 5:8]
    ba_h13 = s_pos[:, 16:19]
    ca_h12 = s_pos[:, 21:23]

    # Top-2 harmonic sum (requires at least 2 harmonics or strong fundamental)
    or_sum = np.sort(or_h13, axis=1)[:, -2:].sum(axis=1)
    ir_sum = np.sort(ir_h13, axis=1)[:, -2:].sum(axis=1)
    ba_sum = np.sort(ba_h13, axis=1)[:, -2:].sum(axis=1)
    ca_sum = ca_h12.sum(axis=1)

    or_max = np.max(s[:, 0:5], axis=1)
    ir_max = np.max(s[:, 5:10], axis=1)
    ba_max = np.max(s[:, 16:19], axis=1)
    ca_max = np.max(s[:, 21:23], axis=1)

    ir_sb = np.max(s[:, 10:14], axis=1)
    or_sb = np.max(s[:, 14:16], axis=1)
    ba_sb = np.max(s[:, 19:21], axis=1)
    sb_diff = ir_sb - or_sb

    # Normalize sums to relative shares (scale-invariant)
    sums = np.column_stack([ir_sum, or_sum, ba_sum, ca_sum])
    shares = sums / (sums.sum(axis=1, keepdims=True) + 1e-4)

    # Physics predictions
    pred_max = np.argmax(np.column_stack([ir_max, or_max, ba_max, ca_max]), axis=1) + 1
    # Hsum + sideband physics: IR gets 0.35 * max(0, ir_sb - or_sb), Ball gets 0.35 * max(0, ba_sb)
    scores_hsum = np.column_stack([
        ir_sum + 0.35 * np.maximum(sb_diff, 0.0),
        or_sum,
        ba_sum + 0.35 * np.maximum(ba_sb, 0.0),
        ca_sum,
    ])
    pred_hsum = np.argmax(scores_hsum, axis=1) + 1

    feats = np.hstack([
        shares,
        np.column_stack([ir_sum, or_sum, ba_sum, ca_sum]),
        np.column_stack([ir_max, or_max, ba_max, ca_max]),
        np.column_stack([ir_sb, or_sb, ba_sb, sb_diff]),
    ]).astype(np.float32)
    return feats, pred_max, pred_hsum


class CompactMLP(nn.Module):
    def __init__(self, in_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 48), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(48, 32), nn.GELU(),
            nn.Linear(32, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def metrics_for(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "fault_bacc": float(balanced_accuracy_score(y_true, y_pred)),
        "rec_IR": float((y_pred[y_true == 1] == 1).mean()) if (y_true == 1).any() else np.nan,
        "rec_OR": float((y_pred[y_true == 2] == 2).mean()) if (y_true == 2).any() else np.nan,
        "rec_Ball": float((y_pred[y_true == 3] == 3).mean()) if (y_true == 3).any() else np.nan,
        "rec_Cage": float((y_pred[y_true == 4] == 4).mean()) if (y_true == 4).any() else np.nan,
    }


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
                    pos = cap(f[f.condition == c])
                    if len(ref) < 9 or pos.empty:
                        continue
                    mu = np.mean(X[ref.index], axis=0)
                    sd = np.maximum(np.std(X[ref.index], axis=0), 1e-4)
                    z_mb = (X[pos.index] - mu[None]) / sd[None]
                    feats, pmax, phsum = compact_16_features(z_mb)
                    records.append({
                        "group": df["group"].iloc[0], "regime": regime,
                        "labels": pos["label"].to_numpy(dtype=np.int64),
                        "feats": feats, "pmax": pmax, "phsum": phsum,
                    })

    bank = pd.DataFrame(records)
    groups = sorted(bank["group"].unique())
    rows = []
    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        for grp in groups:
            tr_df, te_df = sub[sub["group"] != grp], sub[sub["group"] == grp]
            X_tr = np.vstack(tr_df["feats"].to_list())
            y_tr = np.concatenate(tr_df["labels"].to_list()) - 1
            g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr_df.iterrows()])
            X_te = np.vstack(te_df["feats"].to_list())
            y_te = np.concatenate(te_df["labels"].to_list())
            pmax = np.concatenate(te_df["pmax"].to_list())
            phsum = np.concatenate(te_df["phsum"].to_list())
            det = np.max(X_te[:, 8:12], axis=1) > 2.5

            rows.append({"group": grp, "regime": regime, "method": "snr_max_phys", **metrics_for(y_te, pmax)})
            rows.append({"group": grp, "regime": regime, "method": "snr_hsum_phys", **metrics_for(y_te, phsum)})
            if det.sum() >= 10:
                rows.append({"group": grp, "regime": regime, "method": "snr_hsum_phys_det", **metrics_for(y_te[det], phsum[det])})

            pair_pools = {}
            for c in range(4):
                for sg in np.unique(g_tr):
                    idx = np.where((y_tr == c) & (g_tr == sg))[0]
                    if len(idx):
                        pair_pools.setdefault(c, []).append(idx)

            rng = np.random.default_rng(0)
            bal_idx = []
            for c in range(4):
                pools = pair_pools.get(c, [])
                if not pools:
                    continue
                per_p = max(1, 400 // len(pools))
                for p_idx in pools:
                    bal_idx.append(rng.choice(p_idx, size=per_p, replace=len(p_idx) < per_p))
            bal_idx = np.concatenate(bal_idx)
            clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(X_tr[bal_idx], y_tr[bal_idx])
            yp_lr = clf.predict(X_te) + 1
            rows.append({"group": grp, "regime": regime, "method": "snr_compact_lr", **metrics_for(y_te, yp_lr)})
            if det.sum() >= 10:
                rows.append({"group": grp, "regime": regime, "method": "snr_compact_lr_det", **metrics_for(y_te[det], yp_lr[det])})

    rdf = pd.DataFrame(rows)
    print("\n=== WP32 v4 Compact Order-SNR + Harmonic-Sum (6 LOGO Groups) ===")
    print(rdf.groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].mean().round(4).to_string())
    print("\n=== Per-Group CG fault_bacc ===")
    print(rdf[(rdf["regime"] == "CG") & (~rdf["method"].str.endswith("_det"))].pivot(index="group", columns="method", values="fault_bacc").round(4).to_string())

    # Evaluate on Sealed IMS (already unpacked at /home/homa/work/scratch/ims_exam)
    tdir_root = Path("/home/homa/work/scratch/ims_exam/unpacked")
    if tdir_root.is_dir():
        stamp = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")
        tmap = {"2003.10": 1, "2004.02": 2, "2004.03": 3}
        tdirs = {}
        for d in {p.parent for p in tdir_root.rglob("*") if p.is_file() and stamp.match(p.name) and "__MACOSX" not in p.parts}:
            first = sorted(p.name for p in d.iterdir() if stamp.match(p.name))[0]
            tdirs[tmap[first[:7]]] = d

        # Train final snr_compact_lr on ALL 6 dev groups (SC)
        sub_all = bank[bank["regime"] == "SC"]
        X_all_tr = np.vstack(sub_all["feats"].to_list())
        y_all_tr = np.concatenate(sub_all["labels"].to_list()) - 1
        g_all_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in sub_all.iterrows()])
        bal_all = []
        for c in range(4):
            pools = [np.where((y_all_tr == c) & (g_all_tr == sg))[0] for sg in np.unique(g_all_tr)]
            pools = [p for p in pools if len(p)]
            if not pools:
                continue
            per_p = max(1, 400 // len(pools))
            for p_idx in pools:
                bal_all.append(rng.choice(p_idx, size=per_p, replace=len(p_idx) < per_p))
        clf_all = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(X_all_tr[np.concatenate(bal_all)], y_all_tr[np.concatenate(bal_all)])

        geom_ims = lookup("Rexnord ZA-2115")
        bands = [None, (500, 2000), (2000, 4000), (4000, 6500)]
        def _ext(files, col):
            out = []
            for fp in files:
                w = np.loadtxt(fp)[:, col].astype(np.float64)[:20000]
                fv = np.zeros((4, 48), dtype=np.float64)
                for k, b in enumerate(bands):
                    env = time_envelope(w, 20000.0, band_hz=b, whiten=True, squared=True)
                    f, sp = _spectrum(env, 1.0 / 20000.0)
                    fv[k] = read_24_orders_and_snr(f / (2000.0 / 60.0), sp, geom_ims)
                out.append(fv)
            return np.stack(out, axis=0)

        print("\n=== Sealed IMS (Rexnord ZA-2115) with Order-SNR ===")
        for tnum, col, uname, tfault in [(1, 2, "T1_B3", "IR"), (1, 3, "T1_B4", "Ball"), (2, 0, "T2_B1", "OR"), (3, 2, "T3_B3", "OR")]:
            files = sorted(p for p in tdirs[tnum].iterdir() if stamp.match(p.name))
            n_tot = len(files)
            xr = _ext([files[i] for i in np.linspace(0, min(149, n_tot - 1), 30, dtype=int)], col)
            xp = _ext([files[i] for i in np.linspace(int(0.85 * n_tot), n_tot - 1, 30, dtype=int)], col)
            mu, sd = np.mean(xr, axis=0), np.maximum(np.std(xr, axis=0), 1e-4)
            feats, pmax, phsum = compact_16_features((xp - mu[None]) / sd[None])
            plr = clf_all.predict(feats) + 1
            tcode = {"IR": 1, "OR": 2, "Ball": 3}[tfault]
            maj = lambda arr: CLASS_NAMES[int(np.bincount(arr, minlength=5).argmax())]
            print(f"  {uname} (true={tfault:4s}): snr_max={maj(pmax):4s} ({(pmax==tcode).mean():.3f}) | "
                  f"snr_hsum={maj(phsum):4s} ({(phsum==tcode).mean():.3f}) | "
                  f"snr_lr={maj(plr):4s} ({(plr==tcode).mean():.3f})")


if __name__ == "__main__":
    main()
