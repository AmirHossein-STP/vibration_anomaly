"""WP32 v5: Recording-Level Fusion + Hybrid (Harmonic-Sum Order-SNR + Learned LogReg/MLP).

Tests on /home/homa/work/cache_p5_geom_snr/ (6 LOGO groups, SC and CG) and Sealed IMS:
  - Window-level vs Recording-level (mean probability across windows of a recording)
  - Hybrid = 0.5 * softmax(snr_hsum_phys) + 0.5 * P(snr_compact_lr)
  - Reports both 4-class and 3-class (IR, OR, Ball) balanced accuracy.

Usage:
    python scripts/analysis/p5_geom_snr_v3.py
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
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
from p5_geom_snr_v2 import compact_16_features, metrics_for  # noqa: E402

CLASS_NAMES = {1: "IR", 2: "OR", 3: "Ball", 4: "Cage"}


def phys_probs(z_mb: np.ndarray) -> np.ndarray:
    """Convert Harmonic-Sum + Sideband SNR scores into calibrated 4-class probabilities."""
    snr = np.clip(z_mb[:, :, 24:], -3.0, 20.0)
    s = np.partition(snr, -2, axis=1)[:, -2, :] if snr.shape[1] >= 2 else snr[:, 0, :]
    s_pos = np.maximum(s, 0.0)

    or_sum = np.sort(s_pos[:, 0:3], axis=1)[:, -2:].sum(axis=1)
    ir_sum = np.sort(s_pos[:, 5:8], axis=1)[:, -2:].sum(axis=1)
    # Ball: 2*BSF is primary; use max(bsf_h2, 0.5*(bsf_h1+bsf_h2)) + 2*BSF+-FTF sidebands
    ba_sum = np.maximum(s_pos[:, 17] * 1.35, np.sort(s_pos[:, 16:19], axis=1)[:, -2:].sum(axis=1))
    ca_sum = s_pos[:, 21:23].sum(axis=1)

    ir_sb = np.max(s[:, 10:14], axis=1)
    or_sb = np.max(s[:, 14:16], axis=1)
    ba_sb = np.max(s[:, 19:21], axis=1)

    scores = np.column_stack([
        ir_sum + 0.35 * np.maximum(ir_sb - or_sb, 0.0),
        or_sum,
        ba_sum + 0.35 * np.maximum(ba_sb, 0.0),
        ca_sum * 0.7,  # damp low-freq FTF noise
    ])
    ex = np.exp(np.clip(scores - scores.max(axis=1, keepdims=True), -20.0, 0.0))
    return ex / ex.sum(axis=1, keepdims=True)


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
                    feats, _, _ = compact_16_features(z_mb)
                    pp = phys_probs(z_mb)
                    records.append({
                        "group": df["group"].iloc[0], "regime": regime,
                        "recordings": pos["recording"].to_numpy(),
                        "labels": pos["label"].to_numpy(dtype=np.int64),
                        "feats": feats, "p_phys": pp,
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
            rec_te = np.concatenate(te_df["recordings"].to_list())
            p_phys = np.vstack(te_df["p_phys"].to_list())

            # Train 3-class (IR, OR, Ball) LogReg so Cage doesn't hijack unseen rigs
            rng = np.random.default_rng(0)
            bal_idx = []
            for c in range(3):
                pools = [np.where((y_tr == c) & (g_tr == sg))[0] for sg in np.unique(g_tr)]
                pools = [p for p in pools if len(p)]
                per_p = max(1, 400 // len(pools))
                for p_idx in pools:
                    bal_idx.append(rng.choice(p_idx, size=per_p, replace=len(p_idx) < per_p))
            bal_idx = np.concatenate(bal_idx)
            clf3 = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(X_tr[bal_idx], y_tr[bal_idx])
            p_lr3 = np.zeros((len(X_te), 4))
            p_lr3[:, :3] = clf3.predict_proba(X_te)

            p_hyb = 0.55 * p_phys + 0.45 * p_lr3
            det = np.max(X_te[:, 8:12], axis=1) > 2.5

            for name, parr in (("phys_v5", p_phys), ("lr3", p_lr3), ("hybrid_v5", p_hyb)):
                yp = np.argmax(parr, axis=1) + 1
                rows.append({"group": grp, "regime": regime, "method": f"{name}_win", **metrics_for(y_te, yp)})
                if det.sum() >= 10:
                    rows.append({"group": grp, "regime": regime, "method": f"{name}_det", **metrics_for(y_te[det], yp[det])})
                # Recording-level aggregation
                rdf_rec = pd.DataFrame({"rec": rec_te, "y": y_te, "p0": parr[:, 0], "p1": parr[:, 1], "p2": parr[:, 2], "p3": parr[:, 3]})
                grec = rdf_rec.groupby("rec").mean()
                yp_rec = np.argmax(grec[["p0", "p1", "p2", "p3"]].to_numpy(), axis=1) + 1
                y_rec = grec["y"].to_numpy(dtype=int)
                rows.append({"group": grp, "regime": regime, "method": f"{name}_rec", **metrics_for(y_rec, yp_rec)})

    rdf = pd.DataFrame(rows)
    print("\n=== WP32 v5 Window vs Detected vs Recording-Level (6 LOGO Groups) ===")
    print(rdf.groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].mean().round(4).to_string())
    print("\n=== Per-Group CG hybrid_v5 (win vs rec) ===")
    print(rdf[(rdf["regime"] == "CG") & (rdf["method"].isin(["phys_v5_rec", "lr3_rec", "hybrid_v5_win", "hybrid_v5_rec"]))].pivot(index="group", columns="method", values="fault_bacc").round(4).to_string())

    # Sealed IMS
    tdir_root = Path("/home/homa/work/scratch/ims_exam/unpacked")
    if tdir_root.is_dir():
        stamp = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")
        tmap = {"2003.10": 1, "2004.02": 2, "2004.03": 3}
        tdirs = {}
        for d in {p.parent for p in tdir_root.rglob("*") if p.is_file() and stamp.match(p.name) and "__MACOSX" not in p.parts}:
            first = sorted(p.name for p in d.iterdir() if stamp.match(p.name))[0]
            tdirs[tmap[first[:7]]] = d

        sub_all = bank[bank["regime"] == "SC"]
        X_all = np.vstack(sub_all["feats"].to_list())
        y_all = np.concatenate(sub_all["labels"].to_list()) - 1
        g_all = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in sub_all.iterrows()])
        rng = np.random.default_rng(0)
        bal_all = []
        for c in range(3):
            pools = [np.where((y_all == c) & (g_all == sg))[0] for sg in np.unique(g_all)]
            pools = [p for p in pools if len(p)]
            per_p = max(1, 400 // len(pools))
            for p_idx in pools:
                bal_all.append(rng.choice(p_idx, size=per_p, replace=len(p_idx) < per_p))
        clf_all = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(X_all[np.concatenate(bal_all)], y_all[np.concatenate(bal_all)])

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

        print("\n=== Sealed IMS (Rexnord ZA-2115) with hybrid_v5 ===")
        for tnum, col, uname, tfault in [(1, 2, "T1_B3", "IR"), (1, 3, "T1_B4", "Ball"), (2, 0, "T2_B1", "OR"), (3, 2, "T3_B3", "OR")]:
            files = sorted(p for p in tdirs[tnum].iterdir() if stamp.match(p.name))
            n_tot = len(files)
            xr = _ext([files[i] for i in np.linspace(0, min(149, n_tot - 1), 30, dtype=int)], col)
            xp = _ext([files[i] for i in np.linspace(int(0.85 * n_tot), n_tot - 1, 30, dtype=int)], col)
            mu, sd = np.mean(xr, axis=0), np.maximum(np.std(xr, axis=0), 1e-4)
            z_mb = (xp - mu[None]) / sd[None]
            feats, _, _ = compact_16_features(z_mb)
            pp = phys_probs(z_mb)
            plr = np.zeros((len(feats), 4))
            plr[:, :3] = clf_all.predict_proba(feats)
            ph = 0.55 * pp + 0.45 * plr
            yp = np.argmax(ph, axis=1) + 1
            tcode = {"IR": 1, "OR": 2, "Ball": 3}[tfault]
            maj = CLASS_NAMES[int(np.argmax(ph.mean(axis=0)) + 1)]
            print(f"  {uname} (true={tfault:4s}): hybrid_v5={maj:4s} (win_acc={(yp==tcode).mean():.3f}) probs={np.round(ph.mean(0), 3).tolist()}")


if __name__ == "__main__":
    main()
