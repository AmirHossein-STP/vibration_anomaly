"""WP32 v14: Fix 2xBSF Ball Feature Bias + Normalized 24-Order Shape + Pure Learned Ensemble.

Tests on the cached 9-group bank (SC_CACHE + MC_CACHE, zero extraction time):
  1. baseline_16: current compact_16_features (top2_bctr, 3-class)
  2. ballfix_20:  fixes ba_sum = max(1.5*bsf_h2, top2_bsf) + adds contrast & 2*BSF dominance (20 dims)
  3. shape_44:    ballfix_20 + L2-normalized 24-order SNR direction (44 dims)
  4. Pure learned ensemble: ens_mlp_tr = 0.5 * cos_mlp + 0.5 * wp32c (dropping weak phys_probs)

Usage:
    python scripts/analysis/p5_geom_ball_fix.py
"""
from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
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
from p5_bank_parity import PARITY_MAP, prepare_meta
from p5_geom_9grp_4cls import CosineMLP
from p5_geom_cg_push import MC_SETS, _cap, agg_channels, center_bands, metrics_for
from p5_geom_snr import GEOM_SETS
from p5_geom_snr_mc import MC_CACHE, SC_CACHE
from p5_geom_snr_v2 import compact_16_features
from p5_geom_snr_v4 import supcon_loss


def extract_features_v14(z_mb: np.ndarray, mode: str) -> np.ndarray:
    """z_mb: (N, B, 48). Returns feature matrix for mode in {baseline_16, ballfix_20, shape_44}."""
    f16, _, _ = compact_16_features(z_mb)
    if mode == "baseline_16":
        return f16

    snr = np.clip(z_mb[:, :, 24:], -3.0, 20.0)
    s = np.partition(snr, -2, axis=1)[:, -2, :] if snr.shape[1] >= 2 else snr[:, 0, :]
    s_pos = np.maximum(s, 0.0)

    or_sum = np.sort(s_pos[:, 0:3], axis=1)[:, -2:].sum(axis=1)
    ir_sum = np.sort(s_pos[:, 5:8], axis=1)[:, -2:].sum(axis=1)
    # Fix Ball: 2*BSF (idx 17) is the primary even harmonic; scale by 1.5 to match 2-harmonic sums
    ba_sum_v2 = np.maximum(s_pos[:, 17] * 1.5, np.sort(s_pos[:, 16:19], axis=1)[:, -2:].sum(axis=1))
    ca_sum = s_pos[:, 21:23].sum(axis=1)

    sums = np.column_stack([ir_sum, or_sum, ba_sum_v2, ca_sum])
    shares = sums / (sums.sum(axis=1, keepdims=True) + 1e-4)

    f20 = f16.copy()
    f20[:, 0:4] = shares
    f20[:, 6] = ba_sum_v2
    # Add 4 contrast/dominance features: ba_vs_or, ba_vs_ir, ir_vs_or, 2xBSF/(1x+2xBSF)
    bsf2_dom = s_pos[:, 17] / (s_pos[:, 16] + s_pos[:, 17] + 1e-4)
    extra4 = np.column_stack([
        ba_sum_v2 - or_sum,
        ba_sum_v2 - ir_sum,
        ir_sum - or_sum,
        bsf2_dom,
    ]).astype(np.float32)
    f20 = np.hstack([f20, extra4]).astype(np.float32)
    if mode == "ballfix_20":
        return f20

    # shape_44: append L2-normalized 24-order SNR profile (speed/scale-invariant)
    s_dir = s_pos / (np.linalg.norm(s_pos, axis=1, keepdims=True) + 1e-4)
    return np.hstack([f20, s_dir]).astype(np.float32)


def build_bank_v14(raw_cache: dict, mode: str) -> pd.DataFrame:
    rows = []
    for ds, (df, X) in raw_cache.items():
        wp_ds = PARITY_MAP.get(ds, ds)
        grp = df["group"].iloc[0]
        for u, d in df.groupby("unit"):
            h, f = d[d.label == 0], d[(d.label >= 1) & (d.label <= 4)]
            if h.empty or f.empty:
                continue
            R = reference_condition(wp_ds, h)
            refR = _cap(h[h.condition.isin(R) & (h.half == 1)].index.to_numpy(), 80, 0)
            for regime in ("SC", "CG"):
                for cond in sorted(set(d.condition)):
                    if regime == "CG" and cond in R and len(set(h.condition)) > 1:
                        continue
                    ih = _cap(h[(h.condition == cond) & (h.half == 1)].index.to_numpy(), 80, 0) if regime == "SC" else refR
                    ifc = _cap(f[f.condition == cond].index.to_numpy(), 80, 0)
                    if len(ih) < 9 or len(ifc) == 0:
                        continue
                    xh = X[ih]
                    mu = np.mean(xh, axis=0)
                    sd = np.maximum(np.std(xh, axis=0), 1e-4)
                    z_mb = center_bands(agg_channels((X[ifc] - mu[None]) / sd[None], "top2"))
                    z_h = center_bands(agg_channels((xh - mu[None]) / sd[None], "top2"))
                    rows.append({
                        "dataset": ds, "group": grp, "unit": u, "regime": regime,
                        "feats": extract_features_v14(z_mb, mode),
                        "feats_h": extract_features_v14(z_h, mode),
                        "labels": f.loc[ifc, "label"].to_numpy(int),
                        "rec_ids": f.loc[ifc, "recording"].astype(str).to_numpy(),
                    })
    return pd.DataFrame(rows)


def run_mode(args: tuple) -> tuple[pd.DataFrame, list[dict]]:
    torch.set_num_threads(2)
    raw_cache, mode = args
    bank = build_bank_v14(raw_cache, mode)
    rows, gate_rows = [], []
    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        for grp in sorted(sub["group"].unique()):
            if regime == "CG" and grp == "G12_saarland":
                continue
            tr = sub[sub["group"] != grp]
            te = sub[sub["group"] == grp]
            X_tr = np.vstack(tr["feats"].to_list())
            y_tr = np.concatenate(tr["labels"].to_list()) - 1
            g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr.iterrows()])
            X_te = np.vstack(te["feats"].to_list())
            X_te_h = np.vstack(te["feats_h"].to_list())
            y_te = np.concatenate(te["labels"].to_list())
            rec_te = np.concatenate(te["rec_ids"].to_list())

            pair_pools = {
                c: [p for p in [np.where((y_tr == c) & (g_tr == sg))[0] for sg in np.unique(g_tr)] if len(p)]
                for c in range(3)
            }

            p_mlp_l, p_tr_l = [], []
            for seed in range(5):
                torch.manual_seed(seed)
                srng = np.random.default_rng(seed)
                m = CosineMLP(X_tr.shape[1], n_cls=3)
                opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
                m.train()
                for _ in range(500):
                    b_idx = np.array([
                        p[srng.integers(len(p))]
                        for c in range(3)
                        for p in [pair_pools[c][srng.integers(len(pair_pools[c]))] for _ in range(16)]
                    ])
                    xb = torch.from_numpy(X_tr[b_idx])
                    xb = xb * (0.8 + 0.4 * torch.rand(xb.size(0), 1)) + torch.randn_like(xb) * 0.08
                    yb = torch.from_numpy(y_tr[b_idx])
                    opt.zero_grad()
                    lg, z = m(xb)
                    loss = F.cross_entropy(lg, yb, label_smoothing=0.05) + 0.3 * supcon_loss(z, yb, 0.1)
                    loss.backward()
                    opt.step()
                m.eval()
                with torch.no_grad():
                    lg_te, z_te = m(torch.from_numpy(X_te))
                    p4 = np.zeros((len(X_te), 4)); p4[:, :3] = F.softmax(lg_te, dim=-1).numpy()
                    p_mlp_l.append(p4)

                    protos = []
                    for c in range(3):
                        c_idx = np.concatenate(pair_pools[c])
                        x_tr = X_te_h[srng.integers(len(X_te_h), size=128)] + np.maximum(
                            X_tr[c_idx[srng.integers(len(c_idx), size=128)]], 0.0
                        ) * srng.uniform(0.5, 1.5, size=(128, 1)).astype(np.float32)
                        protos.append(F.normalize(m.encode(torch.from_numpy(x_tr)).mean(0), dim=0))
                    P = torch.stack(protos, dim=0)
                    pt4 = np.zeros((len(X_te), 4)); pt4[:, :3] = F.softmax(12.0 * (z_te @ P.t()), dim=-1).numpy()
                    p_tr_l.append(pt4)

            p_mlp = np.mean(p_mlp_l, axis=0)
            p_tr = np.mean(p_tr_l, axis=0)
            p_ens = 0.5 * p_mlp + 0.5 * p_tr
            det = np.max(X_te[:, 8:12], axis=1) > 2.5

            for name, parr in (("cos_mlp", p_mlp), ("wp32c", p_tr), ("ens50", p_ens)):
                yp = np.argmax(parr, axis=1) + 1
                rows.append({"mode": mode, "group": grp, "regime": regime, "method": f"{name}_win", **metrics_for(y_te, yp)})
                if det.sum() >= 10:
                    rows.append({"mode": mode, "group": grp, "regime": regime, "method": f"{name}_det", **metrics_for(y_te[det], yp[det])})
                rdf_rec = pd.DataFrame({"rec": rec_te, "y": y_te, "p0": parr[:, 0], "p1": parr[:, 1], "p2": parr[:, 2], "p3": parr[:, 3]})
                grec = rdf_rec.groupby("rec").mean()
                yp_rec = np.argmax(grec[["p0", "p1", "p2", "p3"]].to_numpy(), axis=1) + 1
                rows.append({"mode": mode, "group": grp, "regime": regime, "method": f"{name}_rec", **metrics_for(grec["y"].to_numpy(int), yp_rec)})

            psort = np.sort(p_ens, axis=1)
            margin = psort[:, -1] - psort[:, -2]
            yp = np.argmax(p_ens, axis=1) + 1
            for thr in (0.0, 0.15, 0.30, 0.45):
                mask = det & (margin >= thr)
                if mask.sum() >= 5:
                    gate_rows.append({
                        "mode": mode, "regime": regime, "group": grp,
                        "margin_thr": thr, "cov_of_det": float(mask.sum() / max(det.sum(), 1)),
                        **metrics_for(y_te[mask], yp[mask]),
                    })
    return pd.DataFrame(rows), gate_rows


def main() -> None:
    all_sets = list(dict.fromkeys(list(GEOM_SETS) + ["saarland_hr_full", "xjtu_sy", "upm_ac_hr"]))
    mc_sets = set(MC_SETS) | {"xjtu_sy"}
    raw_cache = {}
    for ds in all_sets:
        is_mc = ds in mc_sets
        cdir = MC_CACHE if is_mc else SC_CACHE
        mp, npzp = cdir / f"{ds}_meta.parquet", cdir / f"{ds}.npz"
        if not mp.exists() or not npzp.exists():
            continue
        meta = pd.read_parquet(mp)
        X_raw = np.load(npzp)["X"]
        if X_raw.ndim == 3:
            X_raw = X_raw[:, None, :, :]
        active = [k for k in range(X_raw.shape[2]) if np.isfinite(X_raw[:, :, k, :]).any()]
        X = np.nan_to_num(X_raw[:, :, active, :], nan=0.0).astype(np.float64)
        if ds in ("xjtu_sy", "upm_ac_hr"):
            df = meta.copy()
            for col, val in (("speed", 35.0), ("load_n", 10000.0), ("position", "0")):
                if col not in df.columns:
                    df[col] = val
        else:
            df = prepare_meta(ds, meta)
        raw_cache[ds] = (df, X)

    modes = ["baseline_16", "ballfix_20", "shape_44"]
    all_dfs, all_gates = [], []
    with ProcessPoolExecutor(max_workers=3) as ex:
        for df_r, g_r in ex.map(run_mode, [(raw_cache, m) for m in modes]):
            all_dfs.append(df_r)
            all_gates.extend(g_r)

    res = pd.concat(all_dfs, ignore_index=True)
    out_dir = ROOT / "outputs" / "p5" / "wp32_geom_snr"
    res.to_csv(out_dir / "ball_fix_9grp.csv", index=False, float_format="%.4f")

    print("\n=== WP32 v14: Ball-Fix + Shape-44 + Ens50 (9-Group LOGO) ===")
    print(res[res["method"].isin(["cos_mlp_det", "wp32c_det", "ens50_det", "ens50_rec"])].groupby(["regime", "mode", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())

    gdf = pd.DataFrame(all_gates)
    gdf.to_csv(out_dir / "ball_fix_gating.csv", index=False, float_format="%.4f")
    print("\n=== Confidence Gating (ens50_det) ===")
    print(gdf.groupby(["regime", "mode", "margin_thr"])[["cov_of_det", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
