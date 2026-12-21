"""WP32 v11: Ablate Channel Consensus, Per-Band Centering, & Confidence Gating on 7-Group LOGO.

Tests on cached SC_CACHE + MC_CACHE (zero extraction time, ~20s total):
  1. Channel consensus: median vs mean vs top2 (2nd-max) vs max
  2. Per-band centering: subtract per-(window, band) median across 24 orders to remove CG broadband shift
  3. Confidence gating: margin = p_top1 - p_top2 thresholds (0.0, 0.15, 0.30, 0.45)

Usage:
    python scripts/analysis/p5_geom_cg_push.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from p4_baselines import reference_condition
from p5_bank_parity import prepare_meta
from p5_geom_snr import GEOM_SETS
from p5_geom_snr_mc import MC_CACHE, SC_CACHE
from p5_geom_snr_v2 import compact_16_features
from p5_geom_snr_v3 import phys_probs
from p5_geom_snr_v4 import CosineMLP3, supcon_loss

MC_SETS = {"dirg_hr_full", "sdust_hr_full", "mafaulda_hr", "saarland_hr_full"}


def _cap(idx: np.ndarray, n: int = 80, seed: int = 0) -> np.ndarray:
    if len(idx) <= n:
        return idx
    return np.random.default_rng(seed).choice(idx, n, replace=False)


def metrics_for(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    cls = [1, 2, 3, 4]
    rec = {}
    for c, name in ((1, "IR"), (2, "OR"), (3, "Ball"), (4, "Cage")):
        m = y_true == c
        rec[f"rec_{name}"] = float((y_pred[m] == c).mean()) if m.any() else np.nan
    present = [c for c in cls if (y_true == c).any()]
    bacc = float(balanced_accuracy_score(y_true, y_pred)) if len(present) >= 2 else float((y_true == y_pred).mean())
    return {"fault_bacc": bacc, **rec}


def agg_channels(z_ch: np.ndarray, mode: str) -> np.ndarray:
    """z_ch: (N, C, B, 48) -> (N, B, 48)."""
    C = z_ch.shape[1]
    if C == 1:
        return z_ch[:, 0, :, :]
    if mode == "median":
        return np.median(z_ch, axis=1)
    if mode == "mean":
        return np.mean(z_ch, axis=1)
    if mode == "top2":
        return np.partition(z_ch, -2, axis=1)[:, -2, :, :]
    if mode == "max":
        return np.max(z_ch, axis=1)
    raise ValueError(mode)


def center_bands(z_mb: np.ndarray) -> np.ndarray:
    """Subtract per-(window, band) median across the 24 masked-SNR orders (24:48)."""
    out = z_mb.copy()
    snr = out[:, :, 24:]
    med = np.median(snr, axis=2, keepdims=True)
    out[:, :, 24:] = snr - med
    return out


def build_bank(raw_cache: dict, ch_mode: str, band_center: bool) -> pd.DataFrame:
    rows = []
    for ds, (df, X) in raw_cache.items():
        for u, d in df.groupby("unit"):
            h, f = d[d.label == 0], d[(d.label >= 1) & (d.label <= 4)]
            if h.empty or f.empty:
                continue
            grp = d["group"].iloc[0]

            # SC regime
            for cond, fc in f.groupby("condition"):
                hc = h[h.condition == cond]
                if hc.empty:
                    continue
                ih = _cap(hc.index.to_numpy(), 80, 0)
                ifc = _cap(fc.index.to_numpy(), 80, 0)
                xh = X[ih]
                mu = np.mean(xh, axis=0)
                sd = np.maximum(np.std(xh, axis=0), 1e-4)
                z_mb = agg_channels((X[ifc] - mu[None]) / sd[None], ch_mode)
                z_h = agg_channels((xh - mu[None]) / sd[None], ch_mode)
                if band_center:
                    z_mb = center_bands(z_mb)
                    z_h = center_bands(z_h)
                feats, _, _ = compact_16_features(z_mb)
                feats_h, _, _ = compact_16_features(z_h)
                rows.append({
                    "dataset": ds, "group": grp, "unit": u, "regime": "SC",
                    "feats": feats, "feats_h": feats_h, "p_phys": phys_probs(z_mb),
                    "labels": fc.loc[ifc, "label"].to_numpy(int),
                    "rec_ids": fc.loc[ifc, "recording"].astype(str).to_numpy(),
                })

            # CG regime (lowest-speed healthy reference)
            ref_cond = reference_condition(h)
            hc = h[h.condition == ref_cond]
            fc = f[f.condition != ref_cond]
            if not hc.empty and not fc.empty:
                ih = _cap(hc.index.to_numpy(), 80, 0)
                ifc = _cap(fc.index.to_numpy(), 120, 0)
                xh = X[ih]
                mu = np.mean(xh, axis=0)
                sd = np.maximum(np.std(xh, axis=0), 1e-4)
                z_mb = agg_channels((X[ifc] - mu[None]) / sd[None], ch_mode)
                z_h = agg_channels((xh - mu[None]) / sd[None], ch_mode)
                if band_center:
                    z_mb = center_bands(z_mb)
                    z_h = center_bands(z_h)
                feats, _, _ = compact_16_features(z_mb)
                feats_h, _, _ = compact_16_features(z_h)
                rows.append({
                    "dataset": ds, "group": grp, "unit": u, "regime": "CG",
                    "feats": feats, "feats_h": feats_h, "p_phys": phys_probs(z_mb),
                    "labels": fc.loc[ifc, "label"].to_numpy(int),
                    "rec_ids": fc.loc[ifc, "recording"].astype(str).to_numpy(),
                })
    return pd.DataFrame(rows)


def eval_logo(bank: pd.DataFrame, tag: str, gate_analysis: bool = False) -> tuple[pd.DataFrame, list[dict]]:
    rows = []
    gate_rows = []
    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        groups = sorted(sub["group"].unique())
        for grp in groups:
            if regime == "CG" and grp == "G12_saarland":
                continue
            tr = sub[sub["group"] != grp]
            te = sub[sub["group"] == grp]
            X_tr = np.vstack(tr["feats"].to_list())
            y_tr = np.concatenate(tr["labels"].to_list()) - 1
            g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr.iterrows()])

            X_te = np.vstack(te["feats"].to_list())
            X_te_h = np.vstack(te["feats_h"].to_list())
            p_phys = np.vstack(te["p_phys"].to_list())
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
                m = CosineMLP3(X_tr.shape[1])
                opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
                m.train()
                for _ in range(450):
                    b_idx = np.array([
                        p[srng.integers(len(p))]
                        for c in range(3)
                        for p in [pair_pools[c][srng.integers(len(pair_pools[c]))] for _ in range(16)]
                    ])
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
            p_hyb = 0.5 * p_phys + 0.25 * p_mlp + 0.25 * p_tr
            det = np.max(X_te[:, 8:12], axis=1) > 2.5

            for name, parr in (("phys", p_phys), ("cos_mlp3", p_mlp), ("wp32c", p_tr), ("hybrid", p_hyb)):
                yp = np.argmax(parr, axis=1) + 1
                rows.append({"tag": tag, "group": grp, "regime": regime, "method": f"{name}_win", **metrics_for(y_te, yp)})
                if det.sum() >= 10:
                    rows.append({"tag": tag, "group": grp, "regime": regime, "method": f"{name}_det", **metrics_for(y_te[det], yp[det])})
                rdf_rec = pd.DataFrame({"rec": rec_te, "y": y_te, "p0": parr[:, 0], "p1": parr[:, 1], "p2": parr[:, 2], "p3": parr[:, 3]})
                grec = rdf_rec.groupby("rec").mean()
                yp_rec = np.argmax(grec[["p0", "p1", "p2", "p3"]].to_numpy(), axis=1) + 1
                rows.append({"tag": tag, "group": grp, "regime": regime, "method": f"{name}_rec", **metrics_for(grec["y"].to_numpy(int), yp_rec)})

            if gate_analysis:
                for name, parr in (("cos_mlp3", p_mlp), ("wp32c", p_tr), ("hybrid", p_hyb)):
                    psort = np.sort(parr, axis=1)
                    margin = psort[:, -1] - psort[:, -2]
                    yp = np.argmax(parr, axis=1) + 1
                    for thr in (0.0, 0.15, 0.30, 0.45):
                        mask = det & (margin >= thr)
                        if mask.sum() >= 5:
                            m_res = metrics_for(y_te[mask], yp[mask])
                            gate_rows.append({
                                "tag": tag, "regime": regime, "group": grp, "method": name,
                                "margin_thr": thr, "cov_of_det": float(mask.sum() / max(det.sum(), 1)),
                                "n": int(mask.sum()), **m_res,
                            })
    return pd.DataFrame(rows), gate_rows


def main() -> None:
    all_sets = list(dict.fromkeys(list(GEOM_SETS) + ["saarland_hr_full"]))
    raw_cache = {}
    for ds in all_sets:
        is_mc = ds in MC_SETS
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
        df = prepare_meta(ds, meta)
        raw_cache[ds] = (df, X)

    configs = [
        ("median_raw", "median", False),
        ("top2_raw", "top2", False),
        ("mean_raw", "mean", False),
        ("median_bctr", "median", True),
        ("top2_bctr", "top2", True),
    ]
    all_dfs = []
    all_gates = []
    for tag, ch_mode, bctr in configs:
        bank = build_bank(raw_cache, ch_mode, bctr)
        df_res, g_res = eval_logo(bank, tag, gate_analysis=(tag in ("median_raw", "top2_bctr", "median_bctr")))
        all_dfs.append(df_res)
        all_gates.extend(g_res)

    res = pd.concat(all_dfs, ignore_index=True)
    out_dir = ROOT / "outputs" / "p5" / "wp32_geom_snr"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "cg_push_ablation.csv", index=False, float_format="%.4f")

    print("\n=== WP32 v11 Ablation Summary (fault_bacc across LOGO groups) ===")
    piv = res[res["method"].isin(["cos_mlp3_det", "wp32c_det", "hybrid_det", "cos_mlp3_rec", "wp32c_rec"])].groupby(["regime", "tag", "method"])["fault_bacc"].mean().unstack("method").round(4)
    print(piv.to_string())

    if all_gates:
        gdf = pd.DataFrame(all_gates)
        gdf.to_csv(out_dir / "cg_push_gating.csv", index=False, float_format="%.4f")
        print("\n=== Confidence Gating (Det + Margin Threshold) ===")
        print(gdf.groupby(["regime", "tag", "method", "margin_thr"])[["cov_of_det", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
