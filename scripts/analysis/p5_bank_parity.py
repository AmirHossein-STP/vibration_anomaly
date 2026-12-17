"""Step 0 Gate 0: Audit p5bank-v1 summary, duplicate hashes, and parity vs notes/40 (WP31).

Usage:
    python scripts/analysis/p5_bank_parity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))

from domain_adaptation.method import fit_geofree  # noqa: E402
from p4_baselines import halves, reference_condition  # noqa: E402
from p4_v111 import cap  # noqa: E402
from p5_bank_build import ALL_DATASETS, DATASET_META  # noqa: E402

BANK_DIR = Path("outputs/p5/bank_v1")
WP31_ROWS = Path("outputs/p5/wp31/rows.csv")

# Mapping from bank_v1 dataset name to wp31 dataset name
PARITY_MAP = {
    "jnu_hr": "jnu",
    "dirg_hr_full": "dirg",
    "sqv_hr": "sqv",
    "mafaulda_hr": "mafaulda",
    "sdust_hr_full": "sdust",
    "saarland_hr_full": "saarland",
    "upm_a_hr": "upm_a",
    "upm_b_hr": "upm_b",
    "upm_c_hr": "upm_c",
}


def prepare_meta(ds: str, meta: pd.DataFrame) -> pd.DataFrame:
    df = meta.copy()
    df["recording"] = df["recording"].astype(str)
    df["condition"] = df["condition"].astype(str)
    df["load_n"] = pd.to_numeric(df.get("load", np.nan), errors="coerce")
    df["speed"] = pd.to_numeric(df.get("rpm_nominal", df["rpm"]), errors="coerce")
    wp_ds = PARITY_MAP.get(ds, ds)
    df = halves(wp_ds, df)
    return df


def score_fold(ref_X: np.ndarray, ref_groups: np.ndarray, neg_X: np.ndarray, pos_X: np.ndarray) -> dict | None:
    if len(ref_X) < 9 or len(np.unique(ref_groups)) < 2:
        return None
    sc, thr = fit_geofree(ref_X, ref_groups)
    sn = sc(neg_X) if len(neg_X) else np.zeros(0)
    sp = sc(pos_X) if len(pos_X) else np.zeros(0)
    auc = float(roc_auc_score(np.r_[np.zeros(len(sn)), np.ones(len(sp))], np.r_[sn, sp])) if len(sn) and len(sp) else np.nan
    return {
        "auc": auc,
        "fa": float((sn > thr).mean()) if len(sn) else np.nan,
        "recall": float((sp > thr).mean()) if len(sp) else np.nan,
    }


def eval_sc_multi(ds: str, meta: pd.DataFrame, X_bins: np.ndarray) -> float:
    df = prepare_meta(ds, meta)
    # Flatten active bands
    active = [k for k in range(X_bins.shape[1]) if np.isfinite(X_bins[:, k, :]).any()]
    X_flat = X_bins[:, active, :].reshape(len(df), -1).astype(np.float64)
    # Replace any remaining NaNs (e.g. mixed-fs recordings) with 0
    X_flat = np.nan_to_num(X_flat, nan=0.0)

    aucs = []
    for u, d in df.groupby("unit"):
        h, f = d[d.label == 0], d[d.label > 0]
        if h.empty or f.empty:
            continue
        u_aucs = []
        for c in sorted(set(d.condition)):
            ref = cap(h[(h.condition == c) & (h.half == 1)])
            neg = cap(h[(h.condition == c) & (h.half == 2)])
            pos = cap(f[f.condition == c])
            if ref.empty or neg.empty or pos.empty:
                continue
            from domain_adaptation.method import default_groups
            groups = default_groups(ref.recording.to_numpy(), ref.t0.to_numpy())
            res = score_fold(X_flat[ref.index], groups, X_flat[neg.index], X_flat[pos.index])
            if res and np.isfinite(res["auc"]):
                u_aucs.append(res["auc"])
        if u_aucs:
            aucs.append(float(np.mean(u_aucs)))
    return float(np.mean(aucs)) if aucs else np.nan


def main() -> None:
    print("=== p5bank-v1 Inventory ===")
    summary_rows = []
    for ds in ALL_DATASETS:
        mp = BANK_DIR / f"{ds}_meta.parquet"
        npzp = BANK_DIR / f"{ds}.npz"
        if not mp.is_file() or not npzp.is_file():
            print(f"MISSING: {ds}")
            continue
        meta = pd.read_parquet(mp)
        z = np.load(npzp)
        xb = z["X_bins"]
        xg = z["X_geom"]
        has_mc = (BANK_DIR / f"{ds}_mc.npz").is_file()
        n_bands = int(meta["n_bands"].max())
        fs = float(meta["fs_used"].max())
        has_geom = bool(np.isfinite(xg).any())
        summary_rows.append({
            "dataset": ds,
            "group": DATASET_META[ds][0],
            "units": int(meta["unit"].nunique()),
            "conds": int(meta["condition"].nunique()),
            "n_healthy": int((meta["label"] == 0).sum()),
            "n_faulty": int((meta["label"] > 0).sum()),
            "fs_max": int(fs),
            "n_bands": n_bands,
            "geom": has_geom,
            "mc": has_mc,
            "size_mb": round(npzp.stat().st_size / 1e6, 1),
        })
    sdf = pd.DataFrame(summary_rows)
    print(sdf.to_string(index=False))
    sdf.to_csv(BANK_DIR / "inventory.csv", index=False)

    # Duplicate check
    dup_p = BANK_DIR / "duplicates.csv"
    if dup_p.is_file():
        ddf = pd.read_csv(dup_p)
        cross = ddf.groupby("sha256_head5s")["dataset"].nunique()
        cross_dups = cross[cross > 1]
        print(f"\nCross-dataset duplicates: {len(cross_dups)}")
        if len(cross_dups):
            print(ddf[ddf["sha256_head5s"].isin(cross_dups.index)][["dataset", "recording", "kind"]])
    else:
        print("\nCross-dataset duplicates: 0 (no duplicates.csv)")

    # Parity check against WP31 multi 51200
    if WP31_ROWS.is_file():
        wp = pd.read_csv(WP31_ROWS)
        wp_sc = wp[(wp["arm"] == "multi") & (wp["rho"] == 51200) & (wp["fold"] == "SC")]
        wp_ds = wp_sc.groupby(["dataset", "unit"])["auc_all"].mean().groupby("dataset").mean()
        print("\n=== Gate 0 Parity (bank_v1 vs WP31 multi 51200 SC AUC) ===")
        for ds, wds in PARITY_MAP.items():
            meta = pd.read_parquet(BANK_DIR / f"{ds}_meta.parquet")
            xb = np.load(BANK_DIR / f"{ds}.npz")["X_bins"]
            auc = eval_sc_multi(ds, meta, xb)
            ref = float(wp_ds.get(wds, np.nan))
            diff = auc - ref
            flag = "OK" if abs(diff) <= 0.002 else ("NOTE(full-duration)" if "full" in ds else "WARN")
            print(f"  {ds:18s}: bank_v1={auc:.4f}  wp31={ref:.4f}  diff={diff:+.4f}  [{flag}]")


if __name__ == "__main__":
    main()
