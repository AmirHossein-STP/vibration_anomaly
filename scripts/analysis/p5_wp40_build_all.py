"""WP40 (Steps 1-3): Extend WP37_CACHE (11 datasets) with sqv_hr and paderborn_ldm -> WP40_CACHE (13 datasets).

Usage:
    python scripts/analysis/p5_wp40_build_all.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from domain_adaptation.bearings import lookup
from domain_adaptation.data.public_datasets import LDM_OPCOLS
from domain_adaptation.zero_shot_typer import extract_window_orders
from p5_wp37_unified import _hr_worker

WP40_CACHE = Path("/home/homa/work/cache_p5_wp40")
LDM_SINGLE = {"B02": 1, "B03": 1, "B07": 1, "B05": 3, "B14": 3, "B17": 3}


def build_sqv_hr() -> None:
    ds = "sqv_hr"
    mp, npzp = WP40_CACHE / f"{ds}_meta.csv", WP40_CACHE / f"{ds}.npz"
    if mp.exists() and npzp.exists():
        print(f"[{ds}] already in WP40_CACHE")
        return
    p_csv = ROOT / "data" / ds / "records.csv"
    df = pd.read_csv(p_csv)
    df = df[df["label"].isin([0, 1, 2, 3, 4])].copy()
    tasks = [(ds, "G03_spectraquest", "NSK 6203ZZ", row) for _, row in df.iterrows()]
    all_rows, all_x = [], []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for rows, xs in ex.map(_hr_worker, tasks, chunksize=8):
            if rows:
                all_rows.extend(rows)
                all_x.append(xs)
    X = np.concatenate(all_x, axis=0).astype(np.float16)
    pd.DataFrame(all_rows).to_csv(mp, index=False)
    np.savez_compressed(npzp, X=X)
    print(f"[{ds}] built {X.shape} -> {npzp}")


def _ldm_worker_wp40(bearing: str) -> tuple[list[dict], np.ndarray]:
    lbl_f = LDM_SINGLE[bearing]
    geom = lookup("61806-2RS")
    bdir = ROOT / "data" / "paderborn_ldm" / bearing
    meta = json.loads((bdir / "meta.json").read_text())
    codes = np.load(bdir / "vibration_12k.npy", mmap_mode="r", allow_pickle=False)
    op = pd.read_csv(bdir / f"{bearing}_operatingConditions.csv").rename(columns=LDM_OPCOLS)
    n_tot = len(op)
    fs = 12000.0
    gpv = float(meta["g_per_volt"])

    n_h = max(20, int(0.15 * n_tot))
    n_f_start = min(n_tot - 20, int(0.85 * n_tot))
    idx_h = np.linspace(0, n_h - 1, min(40, n_h), dtype=int)
    idx_f = np.linspace(n_f_start, n_tot - 1, min(40, n_tot - n_f_start), dtype=int)

    meta_rows, feats = [], []
    for phase, indices, lbl in (("healthy", idx_h, 0), ("fault", idx_f, lbl_f)):
        for k_pos, idx in enumerate(indices):
            rpm = float(op.iloc[idx]["speed_rpm"])
            if not np.isfinite(rpm) or rpm < 600.0:
                continue
            sig = np.column_stack([
                (float(meta["offset_volts"][ch]) + float(meta["step_volts"][ch]) * np.asarray(codes[idx, ch], dtype=np.float64)) * gpv
                for ch in range(2)
            ])
            fv = extract_window_orders(sig, fs, rpm, geom).astype(np.float16)
            feats.append(fv)
            meta_rows.append({
                "dataset": "paderborn_ldm",
                "group": "G02_paderborn",
                "unit": bearing,
                "condition": "varying",
                "recording": f"{bearing}_{phase}_{int(idx):05d}",
                "label": int(lbl),
                "half": 1 if (lbl == 0 and k_pos < len(indices) // 2 + 10) else 2,
                "speed": rpm / 60.0,
                "load_n": float(op.iloc[idx]["stat_N"]),
                "position": "0",
            })
    return meta_rows, np.stack(feats, axis=0)


def build_paderborn_ldm() -> None:
    ds = "paderborn_ldm"
    mp, npzp = WP40_CACHE / f"{ds}_meta.csv", WP40_CACHE / f"{ds}.npz"
    if mp.exists() and npzp.exists():
        print(f"[{ds}] already in WP40_CACHE")
        return
    all_rows, all_x = [], []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for rows, xs in ex.map(_ldm_worker_wp40, sorted(LDM_SINGLE.keys())):
            if rows:
                all_rows.extend(rows)
                all_x.append(xs)
    X = np.concatenate(all_x, axis=0).astype(np.float16)
    pd.DataFrame(all_rows).to_csv(mp, index=False)
    np.savez_compressed(npzp, X=X)
    print(f"[{ds}] built {X.shape} -> {npzp}")


def main() -> None:
    WP40_CACHE.mkdir(parents=True, exist_ok=True)
    build_sqv_hr()
    build_paderborn_ldm()
    print("\n=== WP40_CACHE Inventory (13 Verified Datasets) ===")
    tot = 0
    for mp in sorted(WP40_CACHE.glob("*_meta.csv")):
        ds = mp.name.replace("_meta.csv", "")
        df = pd.read_csv(mp)
        X = np.load(WP40_CACHE / f"{ds}.npz")["X"]
        tot += len(df)
        print(f"  {ds:18s} | group={df['group'].iloc[0]:16s} | shape={str(X.shape):18s} | labels={df['label'].value_counts().to_dict()}")
    print(f"Total windows across 13 datasets: {tot}")


if __name__ == "__main__":
    main()
