"""WP32 v16: 11-Group LOGO (+ G17_nln_emp 5ch & G16_jnu) + Relaxed Cap (200/cond) + Sealed IMS.

1. Extracts 5-channel masked local SNR for nln_emp (G17_nln_emp, SKF 6308/6309, label in 0..3)
   into /home/homa/work/cache_p5_geom_snr_mc/nln_emp.{npz,parquet}.
2. Extracts 1-channel masked local SNR for jnu_hr (G16_jnu, JNU NU205)
   into /home/homa/work/cache_p5_geom_snr_v3/jnu_hr.{npz,parquet}.
3. Runs 11-group LOGO (SC & CG) with shape_44 + top2_bctr + ens50 (cap=200/cond) and evaluates
   on Sealed IMS (Rexnord ZA-2115).

Usage:
    python scripts/analysis/p5_geom_11grp_nln_jnu.py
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

from domain_adaptation.bearings import lookup
from domain_adaptation.features.cot import time_envelope
from domain_adaptation.features.geofree import _spectrum
from p4_baselines import reference_condition
from p5_bank_parity import PARITY_MAP, prepare_meta
from p5_geom_ball_fix import extract_features_v14, run_mode
from p5_geom_cg_push import MC_SETS, _cap, agg_channels, center_bands
from p5_geom_ldm_and_ims import eval_sealed_ims
from p5_geom_snr import GEOM_SETS
from p5_geom_snr_clean import read_24_orders_masked_snr
from p5_geom_snr_mc import MC_CACHE, SC_CACHE

BANDS = [None, (500, 2000), (2000, 4000), (4000, 6500)]


def _nln_worker(row: dict) -> tuple[list[dict], np.ndarray]:
    geom = lookup("SKF 6308/6309 (NLN)")
    sig = np.load(ROOT / "data" / "nln_emp" / "sig" / f"{row['rec_id']}.npy")
    if sig.ndim == 1:
        sig = sig[:, None]
    fs = float(row["fs"])
    f_shaft = float(row["rpm"]) / 60.0
    win = int(round(1.0 * fs))
    n_ch = sig.shape[1]
    n_win = min(4, max(1, sig.shape[0] // win))
    step = max(win, (sig.shape[0] - win) // max(1, n_win - 1)) if n_win > 1 else win
    starts = [i * step for i in range(n_win) if i * step + win <= sig.shape[0]]

    meta_rows, feats = [], []
    for k_pos, s0 in enumerate(starts):
        fv = np.zeros((n_ch, len(BANDS), 48), dtype=np.float32)
        for ch in range(n_ch):
            w = sig[s0 : s0 + win, ch].astype(np.float64)
            for bi, b in enumerate(BANDS):
                env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
                f, sp = _spectrum(env, 1.0 / fs)
                fv[ch, bi] = read_24_orders_masked_snr(f / f_shaft, sp, geom)
        feats.append(fv)
        meta_rows.append({
            "dataset": "nln_emp",
            "group": "G17_nln_emp",
            "unit": str(row["unit"]),
            "condition": str(row["condition"]),
            "recording": str(row["rec_id"]),
            "label": int(row["label"]),
            "half": 1 if (int(row["label"]) == 0 and k_pos < max(1, len(starts) // 2)) else 2,
            "speed": f_shaft,
            "load_n": 1000.0,
            "position": str(row.get("position", "0")),
        })
    if not feats:
        return [], np.empty((0, n_ch, len(BANDS), 48), dtype=np.float32)
    return meta_rows, np.stack(feats, axis=0)


def ensure_nln_cache() -> None:
    mp = MC_CACHE / "nln_emp_meta.parquet"
    npzp = MC_CACHE / "nln_emp.npz"
    if mp.exists() and npzp.exists():
        print("nln_emp cache already exists.")
        return
    df = pd.read_csv(ROOT / "data" / "nln_emp" / "records.csv")
    df = df[df["label"].isin([0, 1, 2, 3])].copy()
    # Cap healthy recordings per condition to 60 so cache stays compact & balanced
    kept = []
    for (u, cond, lbl), g in df.groupby(["unit", "condition", "label"]):
        kept.append(g.iloc[:60] if lbl == 0 else g)
    df_sub = pd.concat(kept, ignore_index=True)

    all_meta, all_x = [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for m, x in ex.map(_nln_worker, df_sub.to_dict("records")):
            if m:
                all_meta.extend(m)
                all_x.append(x)
    mdf = pd.DataFrame(all_meta)
    X = np.concatenate(all_x, axis=0)
    mdf.to_parquet(mp, index=False)
    np.savez_compressed(npzp, X=X)
    print(f"Built nln_emp cache: {X.shape}, labels={mdf['label'].value_counts().to_dict()}")


def ensure_jnu_cache() -> None:
    mp = SC_CACHE / "jnu_hr_meta.parquet"
    npzp = SC_CACHE / "jnu_hr.npz"
    if mp.exists() and npzp.exists():
        print("jnu_hr cache already exists.")
        return
    geom = lookup("JNU NU205")
    df = pd.read_csv(ROOT / "data" / "jnu_hr" / "records.csv")
    all_meta, all_x = [], []
    for _, row in df.iterrows():
        sig = np.load(ROOT / "data" / "jnu_hr" / "sig" / f"{row['rec_id']}.npy").ravel().astype(np.float64)
        fs = float(row["fs"])
        # JNU motor runs ~1.013x nominal rpm as verified from BPFO=5.40 / BPFI=7.77
        f_shaft = (float(row["rpm"]) * 1.013) / 60.0
        win = int(round(1.0 * fs))
        n_win = min(10, max(1, len(sig) // win))
        for k_pos in range(n_win):
            w = sig[k_pos * win : (k_pos + 1) * win]
            fv = np.zeros((len(BANDS), 48), dtype=np.float32)
            for bi, b in enumerate(BANDS):
                env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
                f, sp = _spectrum(env, 1.0 / fs)
                fv[bi] = read_24_orders_masked_snr(f / f_shaft, sp, geom)
            all_x.append(fv)
            all_meta.append({
                "dataset": "jnu_hr",
                "group": "G16_jnu",
                "unit": "jnu/rig",
                "condition": str(row["condition"]),
                "recording": str(row["rec_id"]),
                "label": int(row["label"]),
                "half": 1 if (int(row["label"]) == 0 and k_pos < max(1, n_win // 2)) else 2,
                "speed": f_shaft,
                "load_n": 0.0,
                "position": "0",
            })
    mdf = pd.DataFrame(all_meta)
    X = np.stack(all_x, axis=0)
    mdf.to_parquet(mp, index=False)
    np.savez_compressed(npzp, X=X)
    print(f"Built jnu_hr cache: {X.shape}, labels={mdf['label'].value_counts().to_dict()}")


def main() -> None:
    ensure_nln_cache()
    ensure_jnu_cache()

    all_sets = list(dict.fromkeys(list(GEOM_SETS) + [
        "saarland_hr_full", "xjtu_sy", "upm_ac_hr", "paderborn_ldm", "nln_emp", "jnu_hr"
    ]))
    mc_sets = set(MC_SETS) | {"xjtu_sy", "paderborn_ldm", "nln_emp"}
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
        if ds in ("xjtu_sy", "upm_ac_hr", "paderborn_ldm", "nln_emp", "jnu_hr"):
            df = meta.copy()
            for col, val in (("speed", 35.0), ("load_n", 10000.0), ("position", "0")):
                if col not in df.columns:
                    df[col] = val
        else:
            df = prepare_meta(ds, meta)
        raw_cache[ds] = (df, X)

    df_res, g_res = run_mode((raw_cache, "shape_44"))
    out_dir = ROOT / "outputs" / "p5" / "wp32_geom_snr"
    df_res.to_csv(out_dir / "logo_11grp_shape44.csv", index=False, float_format="%.4f")
    print("\n=== WP32 v16: 11-Group LOGO (shape_44, top2_bctr) ===")
    print(df_res[df_res["method"].isin(["cos_mlp_det", "wp32c_det", "ens50_det", "ens50_rec"])].groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())

    print("\n=== Per-Group Breakdown (ens50_det) ===")
    print(df_res[df_res["method"].isin(["cos_mlp_det", "wp32c_det", "ens50_det"])].pivot(index=["regime", "group"], columns="method", values="fault_bacc").round(4).to_string())

    gdf = pd.DataFrame(g_res)
    print("\n=== Confidence Gating (ens50_det, 11 groups) ===")
    print(gdf.groupby(["regime", "margin_thr"])[["cov_of_det", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())

    # Sealed IMS with all 11 dev groups
    from p5_geom_ball_fix import build_bank_v14
    bank_sc = build_bank_v14(raw_cache, "shape_44")
    eval_sealed_ims(bank_sc[bank_sc["regime"] == "SC"], "shape_44")


if __name__ == "__main__":
    main()
