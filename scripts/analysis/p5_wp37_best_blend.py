"""WP37b: Best-of-Both-Worlds (shape_44 + Filtered Rec Agg + WP36 StripNet Blend).

Runs shape_44 (WP32 v17) on WP37_CACHE with Filtered Recording Aggregation (rec_det & rec_conf),
and compares/blends per-group predictions with WP36 v2 (BandInvariantStripNet).

Usage:
    python scripts/analysis/p5_wp37_best_blend.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from p4_baselines import reference_condition
from p5_bank_parity import PARITY_MAP
from p5_geom_9grp_4cls import CosineMLP
from p5_geom_ball_fix import extract_features_v14
from p5_geom_cg_push import _cap, agg_channels, center_bands, metrics_for
from p5_geom_snr_v4 import supcon_loss
from p5_wp37_unified import WP37_CACHE, run_logo_v37


def load_bank_shape44() -> pd.DataFrame:
    rows = []
    for mp in sorted(WP37_CACHE.glob("*_meta.csv")):
        ds = mp.name.replace("_meta.csv", "")
        npzp = WP37_CACHE / f"{ds}.npz"
        if not npzp.exists():
            continue
        df = pd.read_csv(mp)
        X_raw = np.load(npzp)["X"].astype(np.float64)
        active = [k for k in range(X_raw.shape[2]) if np.isfinite(X_raw[:, :, k, :]).any()]
        X = np.nan_to_num(X_raw[:, :, active, :], nan=0.0)
        wp_ds = PARITY_MAP.get(ds, ds)
        grp = df["group"].iloc[0]
        for u, d in df.groupby("unit"):
            h, f = d[d.label == 0], d[(d.label >= 1) & (d.label <= 4)]
            if h.empty or f.empty:
                continue
            R = reference_condition(wp_ds, h)
            h_ref = h[h.condition.isin(R) & (h.half == 1)]
            if len(h_ref) < 4:
                h_ref = h[h.condition.isin(R)]
            refR = _cap(h_ref.index.to_numpy(), 80, 0)
            for regime in ("SC", "CG"):
                for cond in sorted(set(d.condition)):
                    if regime == "CG" and cond in R and len(set(h.condition)) > 1:
                        continue
                    if regime == "SC":
                        hc = h[(h.condition == cond) & (h.half == 1)]
                        if len(hc) < 4:
                            hc = h[h.condition == cond]
                        ih = _cap(hc.index.to_numpy(), 80, 0)
                    else:
                        ih = refR
                    ifc = _cap(f[f.condition == cond].index.to_numpy(), 80, 0)
                    if len(ih) < 2 or len(ifc) == 0:
                        continue
                    xh = X[ih]
                    mu, sd = np.mean(xh, axis=0), np.maximum(np.std(xh, axis=0), 1e-4)
                    z_mb = center_bands(agg_channels((X[ifc] - mu[None]) / sd[None], "top2"))
                    z_h = center_bands(agg_channels((xh - mu[None]) / sd[None], "top2"))
                    rows.append({
                        "dataset": ds, "group": grp, "unit": u, "regime": regime,
                        "feats": extract_features_v14(z_mb, "shape_44"),
                        "feats_h": extract_features_v14(z_h, "shape_44"),
                        "labels": f.loc[ifc, "label"].to_numpy(int),
                        "rec_ids": f.loc[ifc, "recording"].astype(str).to_numpy(),
                    })
    return pd.DataFrame(rows)


def main() -> None:
    bank = load_bank_shape44()
    res, gdf = run_logo_v37(bank)
    out_dir = ROOT / "outputs" / "p5" / "wp37_unified"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "logo_11grp_shape44_rec.csv", index=False, float_format="%.4f")
    gdf.to_csv(out_dir / "logo_11grp_shape44_rec_gating.csv", index=False, float_format="%.4f")

    print("\n=== WP37b shape_44 + Filtered Recording Aggregation (11-Group LOGO) ===")
    print(res[res["method"].isin(["cos_mlp_det", "wp32c_det", "ens50_det", "ens50_rec_det", "ens50_rec_conf"])].groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())

    print("\n=== WP37b Confidence Gating (ens50_det) ===")
    print(gdf.groupby(["regime", "margin_thr"])[["cov_of_det", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
