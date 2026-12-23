"""WP32 v12: Expand to 8 Geometry-Known LOGO Groups (+ G07_xjtu LDK UER204, 2ch RTF).

1. Extracts 2-channel masked local SNR features for single-fault XJTU-SY bearings
   (first 15% healthy, last 15% faulty; max 40 windows per phase per bearing) into
   /home/homa/work/cache_p5_geom_snr_mc/xjtu_sy.{npz,parquet}.
2. Evaluates 8-group LOGO (SC & CG) comparing median_raw (v10) vs top2_bctr (v11),
   plus per-group breakdown and confidence gating.

Usage:
    python scripts/analysis/p5_geom_8grp_xjtu.py
"""
from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import domain_adaptation.data.public_datasets as pdx
from domain_adaptation.bearings import lookup
from domain_adaptation.features.cot import time_envelope
from domain_adaptation.features.geofree import _spectrum
from p5_bank_parity import prepare_meta
from p5_geom_cg_push import MC_SETS, build_bank, eval_logo
from p5_geom_snr import GEOM_SETS
from p5_geom_snr_clean import read_24_orders_masked_snr
from p5_geom_snr_mc import MC_CACHE, SC_CACHE

BANDS = [None, (500, 2000), (2000, 4000), (4000, 6500)]
FAULT_MAP = {"inner": 1, "outer": 2, "ball": 3, "cage": 4}


def _xjtu_worker(row: dict) -> tuple[list[dict], np.ndarray]:
    failed = str(row["failed"]).strip().lower()
    if failed not in FAULT_MAP:
        return [], np.empty((0, 2, len(BANDS), 48), dtype=np.float32)
    lbl_f = FAULT_MAP[failed]
    geom = lookup("LDK UER204")
    fs = float(row["fs_hz"])
    f_shaft = float(row["rpm"]) / 60.0
    arr = np.load(ROOT / row["path"], mmap_mode="r")
    n_tot = arr.shape[0]

    n_h = max(12, int(0.15 * n_tot))
    n_f_start = min(n_tot - 12, int(0.85 * n_tot))
    idx_h = np.linspace(0, n_h - 1, min(40, n_h), dtype=int)
    idx_f = np.linspace(n_f_start, n_tot - 1, min(40, n_tot - n_f_start), dtype=int)

    meta_rows = []
    feats = []
    for phase, indices, lbl in (("healthy", idx_h, 0), ("fault", idx_f, lbl_f)):
        for k_pos, idx in enumerate(indices):
            sig = np.asarray(arr[idx], dtype=np.float64)  # (32768, 2)
            fv = np.zeros((2, len(BANDS), 48), dtype=np.float32)
            for ch in range(2):
                w = sig[:25600, ch]
                for bi, b in enumerate(BANDS):
                    env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
                    f, sp = _spectrum(env, 1.0 / fs)
                    fv[ch, bi] = read_24_orders_masked_snr(f / f_shaft, sp, geom)
            feats.append(fv)
            meta_rows.append({
                "dataset": "xjtu_sy",
                "group": "G07_xjtu",
                "unit": str(row["bearing"]),
                "condition": str(row["condition"]),
                "recording": f"{row['bearing']}_{phase}_{int(idx):04d}",
                "label": int(lbl),
                "half": 1 if (lbl == 0 and k_pos < len(indices) // 2 + 10) else 2,
            })
    return meta_rows, np.stack(feats, axis=0)


def ensure_xjtu_cache() -> None:
    mp = MC_CACHE / "xjtu_sy_meta.parquet"
    npzp = MC_CACHE / "xjtu_sy.npz"
    if mp.exists() and npzp.exists():
        print("xjtu_sy cache already exists.")
        return
    df = pdx.xjtu_bearings(ROOT / "data" / "xjtu_sy")
    rows = df.to_dict("records")
    all_meta, all_x = [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for m, x in ex.map(_xjtu_worker, rows):
            if m:
                all_meta.extend(m)
                all_x.append(x)
    mdf = pd.DataFrame(all_meta)
    X = np.concatenate(all_x, axis=0)
    MC_CACHE.mkdir(parents=True, exist_ok=True)
    mdf.to_parquet(mp, index=False)
    np.savez_compressed(npzp, X=X)
    print(f"Built xjtu_sy cache: {X.shape}, labels={mdf['label'].value_counts().to_dict()}")


def main() -> None:
    ensure_xjtu_cache()

    all_sets = list(dict.fromkeys(list(GEOM_SETS) + ["saarland_hr_full", "xjtu_sy"]))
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
        if ds == "xjtu_sy":
            df = meta.copy()
            for col, val in (("speed", 35.0), ("load_n", 10000.0), ("position", "0")):
                if col not in df.columns:
                    df[col] = val
        else:
            df = prepare_meta(ds, meta)
        raw_cache[ds] = (df, X)

    configs = [
        ("median_raw", "median", False),
        ("top2_bctr", "top2", True),
    ]
    all_dfs, all_gates = [], []
    for tag, ch_mode, bctr in configs:
        bank = build_bank(raw_cache, ch_mode, bctr)
        df_res, g_res = eval_logo(bank, tag, gate_analysis=True)
        all_dfs.append(df_res)
        all_gates.extend(g_res)

    res = pd.concat(all_dfs, ignore_index=True)
    out_dir = ROOT / "outputs" / "p5" / "wp32_geom_snr"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "logo_8grp_xjtu.csv", index=False, float_format="%.4f")

    print("\n=== WP32 v12: 8-Group LOGO Summary (with G07_xjtu) ===")
    piv = res[res["method"].isin(["phys_det", "cos_mlp3_det", "wp32c_det", "hybrid_det", "cos_mlp3_rec", "wp32c_rec"])].groupby(["regime", "tag", "method"])["fault_bacc"].mean().unstack("method").round(4)
    print(piv.to_string())

    print("\n=== Per-Group Breakdown (top2_bctr, *_det) ===")
    sub_det = res[(res["tag"] == "top2_bctr") & (res["method"].isin(["cos_mlp3_det", "wp32c_det", "hybrid_det"]))]
    print(sub_det.pivot(index=["regime", "group"], columns="method", values="fault_bacc").round(4).to_string())

    if all_gates:
        gdf = pd.DataFrame(all_gates)
        gdf.to_csv(out_dir / "logo_8grp_gating.csv", index=False, float_format="%.4f")
        print("\n=== 8-Group Confidence Gating (top2_bctr) ===")
        print(gdf[gdf["tag"] == "top2_bctr"].groupby(["regime", "method", "margin_thr"])[["cov_of_det", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
