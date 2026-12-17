"""Step 1: Fix the Multi-Band Baseline (v1.2-hand), diagnose FA, test robust aggregations,
multi-channel consensus, and WP30 speed-coverage abstain rule.

Usage:
    python scripts/analysis/p5_step1_baseline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))

from domain_adaptation.features.geofree import BIN_CENTRES  # noqa: E402
from domain_adaptation.method import conformal_threshold, default_groups, fit_baseline  # noqa: E402
from p4_baselines import halves, reference_condition  # noqa: E402
from p4_v111 import cap, cond_order  # noqa: E402
from p5_bank_parity import PARITY_MAP, prepare_meta  # noqa: E402

BANK_DIR = Path("outputs/p5/bank_v1")
OUT = Path("outputs/p5/step1")

SCORABLE = [
    "cwru", "paderborn", "sqv_hr", "mafaulda_hr", "mfpt",
    "dirg_hr_full", "saarland_hr_full", "sdust_hr_full", "jnu_hr",
    "nln_emp", "upm_a_hr", "upm_b_hr", "upm_c_hr", "arkansas", "seu",
]
MC_SETS = ["dirg_hr_full", "sdust_hr_full", "saarland_hr_full", "nln_emp", "arkansas", "mafaulda_hr", "seu"]

# Precompute 2x harmonic index map in BIN_CENTRES (0.5..20 orders)
_C = np.asarray(BIN_CENTRES)
_H2_IDX = np.array([int(np.argmin(np.abs(_C - 2.0 * c))) if 2.0 * c <= _C[-1] + 0.1 else -1 for c in _C])
_H1_MASK = _H2_IDX >= 0


def _agg_score(z: np.ndarray, mask: np.ndarray, mode: str, band_scale: np.ndarray | None = None) -> np.ndarray:
    """z: (N, B, 135), mask: (B, 135) bool."""
    N, B, D = z.shape
    zm = np.where(mask[None, :, :], z, -1e9)
    if band_scale is not None:
        # band_scale: (B,) median/90th-pct of per-band max-z on healthy ref
        zm = zm / band_scale[None, :, None]

    flat = zm.reshape(N, -1)
    if mode in ("max", "band_norm_max"):
        return np.max(flat, axis=1)
    if mode in ("topk5", "band_norm_topk5"):
        k = min(5, int(mask.sum()))
        if k == 0:
            return np.zeros(N)
        part = np.partition(flat, -k, axis=1)[:, -k:]
        return np.mean(np.where(part > -1e8, part, 0.0), axis=1)
    if mode == "lse":
        # Smooth LogSumExp over valid bins (tau=2.0)
        m = np.max(flat, axis=1, keepdims=True)
        return (m[:, 0] + 2.0 * np.log(np.mean(np.exp(np.clip((flat - m) / 2.0, -40.0, 0.0)), axis=1) + 1e-12))
    if mode == "comb":
        # Harmonic comb: min(z[o], z[2*o]) where both valid, plus 0.5 * max_z fallback
        z1 = zm[:, :, _H1_MASK]
        z2 = zm[:, :, _H2_IDX[_H1_MASK]]
        m1 = mask[:, _H1_MASK] & mask[:, _H2_IDX[_H1_MASK]]
        comb = np.where(m1[None, :, :], 0.5 * (z1 + z2) + 0.5 * np.minimum(z1, z2), -1e9)
        return np.max(comb.reshape(N, -1), axis=1)
    raise ValueError(mode)


def fit_and_score_agg(ref_X: np.ndarray, ref_groups: np.ndarray, neg_X: np.ndarray, pos_X: np.ndarray, mode: str) -> dict | None:
    """ref_X: (N_ref, B, 135)."""
    if len(ref_X) < 9 or len(np.unique(ref_groups)) < 2:
        return None
    N_ref, B, D = ref_X.shape

    def _fit_params(X):
        mu = np.mean(X, axis=0)
        sd = np.std(X, axis=0)
        mask = sd > 1e-4
        bscale = None
        if mode.startswith("band_norm"):
            z_tr = (X - mu[None]) / np.where(mask[None], sd[None], 1.0)
            bscale = np.ones(B, dtype=np.float64)
            for b in range(B):
                if mask[b].any():
                    bmax = np.max(np.where(mask[b][None, :], z_tr[:, b, :], -1e9), axis=1)
                    bscale[b] = max(float(np.percentile(bmax, 90)), 1.0)
        return mu, sd, mask, bscale

    # Cross-fitted conformal threshold
    oof = np.empty(N_ref)
    for g in np.unique(ref_groups):
        tr = ref_groups != g
        te = ~tr
        if tr.sum() < 2:
            oof[te] = np.nan
            continue
        mu_g, sd_g, mask_g, bs_g = _fit_params(ref_X[tr])
        if not mask_g.any():
            oof[te] = 0.0
        else:
            zg = (ref_X[te] - mu_g[None]) / np.where(mask_g[None], sd_g[None], 1.0)
            oof[te] = _agg_score(zg, mask_g, mode, bs_g)
    oof = oof[np.isfinite(oof)]
    if len(oof) < 9:
        return None
    thr = conformal_threshold(oof, 0.10)

    mu, sd, mask, bs = _fit_params(ref_X)
    if not mask.any():
        return None
    def _sc(X):
        z = (X - mu[None]) / np.where(mask[None], sd[None], 1.0)
        return _agg_score(z, mask, mode, bs)

    sn = _sc(neg_X) if len(neg_X) else np.zeros(0)
    sp = _sc(pos_X) if len(pos_X) else np.zeros(0)
    auc = float(roc_auc_score(np.r_[np.zeros(len(sn)), np.ones(len(sp))], np.r_[sn, sp])) if len(sn) and len(sp) else np.nan
    return {
        "auc": auc,
        "fa": float((sn > thr).mean()) if len(sn) else np.nan,
        "recall": float((sp > thr).mean()) if len(sp) else np.nan,
    }


def eval_dataset(ds: str, modes: list[str], use_band0_only: bool = False) -> list[dict]:
    meta = pd.read_parquet(BANK_DIR / f"{ds}_meta.parquet")
    X = np.load(BANK_DIR / f"{ds}.npz")["X_bins"]
    active = [0] if use_band0_only else [k for k in range(X.shape[1]) if np.isfinite(X[:, k, :]).any()]
    X = np.nan_to_num(X[:, active, :], nan=0.0).astype(np.float64)
    df = prepare_meta(ds, meta)
    wp_ds = PARITY_MAP.get(ds, ds)

    rows = []
    for u, d in df.groupby("unit"):
        h, f = d[d.label == 0], d[d.label > 0]
        if h.empty or f.empty:
            continue
        R = reference_condition(wp_ds, h)
        rest = [c for c in cond_order(wp_ds, h) if c not in R]
        R2 = rest[0] if rest else None
        refR = cap(h[h.condition.isin(R) & (h.half == 1)])
        refP2 = cap(h[h.condition.isin(set(R) | {R2}) & (h.half == 1)]) if R2 else None

        for c in sorted(set(d.condition)):
            neg = cap(h[(h.condition == c) & (h.half == 2)])
            pos = cap(f[f.condition == c])
            if neg.empty or pos.empty:
                continue
            folds_to_run = [("SC", cap(h[(h.condition == c) & (h.half == 1)]))]
            if c not in R:
                folds_to_run.append(("CG", refR))
            if refP2 is not None and c not in (set(R) | {R2}):
                folds_to_run.append(("P2", refP2))

            for fold_name, ref in folds_to_run:
                if ref.empty:
                    continue
                groups = default_groups(ref.recording.to_numpy(), ref.t0.to_numpy())
                for m in modes:
                    res = fit_and_score_agg(X[ref.index], groups, X[neg.index], X[pos.index], m)
                    if res:
                        rows.append({"dataset": ds, "unit": u, "condition": c, "fold": fold_name, "mode": m, **res})
    return rows


def diagnose_per_band(ds: str, fold_target: str = "P2") -> pd.DataFrame:
    meta = pd.read_parquet(BANK_DIR / f"{ds}_meta.parquet")
    X = np.load(BANK_DIR / f"{ds}.npz")["X_bins"]
    active = [k for k in range(X.shape[1]) if np.isfinite(X[:, k, :]).any()]
    df = prepare_meta(ds, meta)
    wp_ds = PARITY_MAP.get(ds, ds)
    rows = []
    for k in active:
        Xk = np.nan_to_num(X[:, [k], :], nan=0.0).astype(np.float64)
        for u, d in df.groupby("unit"):
            h, f = d[d.label == 0], d[d.label > 0]
            if h.empty or f.empty:
                continue
            R = reference_condition(wp_ds, h)
            rest = [c for c in cond_order(wp_ds, h) if c not in R]
            R2 = rest[0] if rest else None
            ref_base = cap(h[h.condition.isin(set(R) | {R2}) & (h.half == 1)]) if (fold_target == "P2" and R2) else cap(h[h.condition.isin(R) & (h.half == 1)])
            for c in sorted(set(d.condition)):
                if fold_target == "P2" and (R2 is None or c in (set(R) | {R2})):
                    continue
                if fold_target == "CG" and c in R:
                    continue
                ref = cap(h[(h.condition == c) & (h.half == 1)]) if fold_target == "SC" else ref_base
                neg = cap(h[(h.condition == c) & (h.half == 2)])
                pos = cap(f[f.condition == c])
                if ref.empty or neg.empty or pos.empty:
                    continue
                groups = default_groups(ref.recording.to_numpy(), ref.t0.to_numpy())
                res = fit_and_score_agg(Xk[ref.index], groups, Xk[neg.index], Xk[pos.index], "max")
                if res:
                    rows.append({"dataset": ds, "band": k, "unit": u, "condition": c, **res})
    return pd.DataFrame(rows)


def eval_multichannel(ds: str, mode: str = "band_norm_topk5") -> pd.DataFrame:
    meta = pd.read_parquet(BANK_DIR / f"{ds}_meta.parquet")
    X_mc = np.load(BANK_DIR / f"{ds}_mc.npz")["X_bins_mc"]  # (N, C, 7, 135)
    active = [k for k in range(X_mc.shape[2]) if np.isfinite(X_mc[:, 0, k, :]).any()]
    X_mc = np.nan_to_num(X_mc[:, :, active, :], nan=0.0).astype(np.float64)
    N, C, B, D = X_mc.shape
    df = prepare_meta(ds, meta)
    wp_ds = PARITY_MAP.get(ds, ds)

    rows = []
    for u, d in df.groupby("unit"):
        h, f = d[d.label == 0], d[d.label > 0]
        if h.empty or f.empty:
            continue
        R = reference_condition(wp_ds, h)
        rest = [c for c in cond_order(wp_ds, h) if c not in R]
        R2 = rest[0] if rest else None
        refR = cap(h[h.condition.isin(R) & (h.half == 1)])
        refP2 = cap(h[h.condition.isin(set(R) | {R2}) & (h.half == 1)]) if R2 else None

        for c in sorted(set(d.condition)):
            neg = cap(h[(h.condition == c) & (h.half == 2)])
            pos = cap(f[f.condition == c])
            if neg.empty or pos.empty:
                continue
            folds_to_run = [("SC", cap(h[(h.condition == c) & (h.half == 1)]))]
            if c not in R:
                folds_to_run.append(("CG", refR))
            if refP2 is not None and c not in (set(R) | {R2}):
                folds_to_run.append(("P2", refP2))

            for fold_name, ref in folds_to_run:
                if ref.empty:
                    continue
                groups = default_groups(ref.recording.to_numpy(), ref.t0.to_numpy())
                if len(ref) < 9 or len(np.unique(groups)) < 2:
                    continue
                # Score each channel independently against its own healthy ref, then fuse
                ch_oof, ch_sn, ch_sp = [], [], []
                for ch in range(C):
                    Xc = X_mc[:, ch]
                    # Fit per-channel
                    mu = np.mean(Xc[ref.index], axis=0)
                    sd = np.std(Xc[ref.index], axis=0)
                    mask = sd > 1e-4
                    if not mask.any():
                        continue
                    bscale = np.ones(B, dtype=np.float64)
                    if mode.startswith("band_norm"):
                        z_tr = (Xc[ref.index] - mu[None]) / np.where(mask[None], sd[None], 1.0)
                        for b in range(B):
                            if mask[b].any():
                                bmax = np.max(np.where(mask[b][None, :], z_tr[:, b, :], -1e9), axis=1)
                                bscale[b] = max(float(np.percentile(bmax, 90)), 1.0)
                    # OOF
                    oof_c = np.empty(len(ref))
                    for g in np.unique(groups):
                        tr = groups != g
                        te = ~tr
                        if tr.sum() < 2:
                            oof_c[te] = np.nan; continue
                        mg, sg = np.mean(Xc[ref.index[tr]], axis=0), np.std(Xc[ref.index[tr]], axis=0)
                        mkg = sg > 1e-4
                        bsg = bscale  # approx
                        zg = (Xc[ref.index[te]] - mg[None]) / np.where(mkg[None], sg[None], 1.0)
                        oof_c[te] = _agg_score(zg, mkg, mode, bsg)
                    ch_oof.append(oof_c)
                    ch_sn.append(_agg_score((Xc[neg.index] - mu[None]) / np.where(mask[None], sd[None], 1.0), mask, mode, bscale))
                    ch_sp.append(_agg_score((Xc[pos.index] - mu[None]) / np.where(mask[None], sd[None], 1.0), mask, mode, bscale))

                if not ch_oof:
                    continue
                oof_m = np.stack(ch_oof, axis=1)  # (N_ref, C)
                sn_m = np.stack(ch_sn, axis=1)
                sp_m = np.stack(ch_sp, axis=1)

                for ch_agg in ("ch0", "ch_median", "ch_2nd_max"):
                    if ch_agg == "ch0":
                        o, n_, p_ = oof_m[:, 0], sn_m[:, 0], sp_m[:, 0]
                    elif ch_agg == "ch_median":
                        o, n_, p_ = np.nanmedian(oof_m, axis=1), np.median(sn_m, axis=1), np.median(sp_m, axis=1)
                    else:
                        idx2 = -2 if C >= 2 else -1
                        o = np.sort(oof_m, axis=1)[:, idx2]
                        n_ = np.sort(sn_m, axis=1)[:, idx2]
                        p_ = np.sort(sp_m, axis=1)[:, idx2]
                    o = o[np.isfinite(o)]
                    if len(o) < 9:
                        continue
                    thr = conformal_threshold(o, 0.10)
                    auc = float(roc_auc_score(np.r_[np.zeros(len(n_)), np.ones(len(p_))], np.r_[n_, p_]))
                    rows.append({"dataset": ds, "unit": u, "condition": c, "fold": fold_name, "ch_agg": ch_agg,
                                 "auc": auc, "fa": float((n_ > thr).mean()), "recall": float((p_ > thr).mean())})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    modes = ["max", "topk5", "lse", "comb", "band_norm_max", "band_norm_topk5"]

    print("=== 1. Per-band diagnostic (sdust P2 & upm_a/b/c SC) ===")
    for ds, fld in [("sdust_hr_full", "P2"), ("upm_a_hr", "SC"), ("upm_b_hr", "SC"), ("upm_c_hr", "SC")]:
        bdf = diagnose_per_band(ds, fld)
        if len(bdf):
            print(f"\n[{ds} {fld}]")
            print(bdf.groupby("band").agg(auc=("auc", "mean"), fa_mean=("fa", "mean"), fa_worst=("fa", "max")).round(4))

    print("\n=== 2. Aggregation comparison across all 15 scorable datasets ===")
    all_rows = []
    # Full-band-only control (band 0)
    for ds in SCORABLE:
        all_rows.extend([{**r, "mode": "full_band0"} for r in eval_dataset(ds, ["max"], use_band0_only=True)])
        all_rows.extend(eval_dataset(ds, modes, use_band0_only=False))
        print(f"  scored {ds}", flush=True)

    rdf = pd.DataFrame(all_rows)
    rdf.to_csv(OUT / "agg_rows.csv", index=False, float_format="%.5g")

    # Summary: unit-weighted then dataset-weighted
    pu = rdf.groupby(["mode", "fold", "dataset", "unit"]).agg(auc=("auc", "mean"), fa=("fa", "mean"), fw=("fa", "max"), rec=("recall", "mean"))
    pd_ds = pu.groupby(["mode", "fold", "dataset"]).mean().reset_index()
    summ = pd_ds.groupby(["mode", "fold"]).agg(auc=("auc", "mean"), fa=("fa", "mean"), worst_fa=("fw", "mean"), recall=("rec", "mean")).round(4)
    print("\n--- Summary by (mode, fold) across all scorable datasets ---")
    print(summ.to_string())
    summ.to_csv(OUT / "agg_summary.csv")

    # Also check multi-channel consensus
    print("\n=== 3. Multi-channel consensus (mode=band_norm_topk5) ===")
    mc_rows = []
    for ds in MC_SETS:
        mc_rows.append(eval_multichannel(ds, mode="band_norm_topk5"))
        print(f"  mc scored {ds}", flush=True)
    mcdf = pd.concat(mc_rows, ignore_index=True)
    mcdf.to_csv(OUT / "mc_rows.csv", index=False, float_format="%.5g")
    mc_pu = mcdf.groupby(["ch_agg", "fold", "dataset", "unit"]).agg(auc=("auc", "mean"), fa=("fa", "mean"), fw=("fa", "max"), rec=("recall", "mean"))
    mc_ds = mc_pu.groupby(["ch_agg", "fold", "dataset"]).mean().reset_index()
    mc_summ = mc_ds.groupby(["ch_agg", "fold"]).agg(auc=("auc", "mean"), fa=("fa", "mean"), worst_fa=("fw", "mean"), recall=("rec", "mean")).round(4)
    print(mc_summ.to_string())
    mc_summ.to_csv(OUT / "mc_summary.csv")


if __name__ == "__main__":
    main()
