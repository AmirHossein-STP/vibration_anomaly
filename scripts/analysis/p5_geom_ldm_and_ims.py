"""WP32 v15: Add Paderborn LDM (61806-2RS, 2ch RTF) & Evaluate Best WP32 on Sealed IMS.

1. Extracts 2-channel masked local SNR for single-fault Paderborn LDM bearings:
   IR (B02, B03, B07) and Ball (B05, B14, B17), first 15% healthy / last 15% faulty,
   into /home/homa/work/cache_p5_geom_snr_mc/paderborn_ldm.{npz,parquet}.
2. Runs 9-group LOGO (+paderborn_ldm in G02_paderborn) with shape_44 + top2_bctr + ens50.
3. Trains final 5-seed shape_44 + top2_bctr CosineMLP & wp32c on all 9 dev groups (SC)
   and evaluates on Sealed IMS (Rexnord ZA-2115).

Usage:
    python scripts/analysis/p5_geom_ldm_and_ims.py
"""
from __future__ import annotations

import json
import re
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

from domain_adaptation.bearings import lookup
from domain_adaptation.data.public_datasets import LDM_DEFECTS, LDM_OPCOLS
from domain_adaptation.features.cot import time_envelope
from domain_adaptation.features.geofree import _spectrum
from p5_bank_parity import prepare_meta
from p5_geom_9grp_4cls import CosineMLP
from p5_geom_ball_fix import build_bank_v14, extract_features_v14, run_mode
from p5_geom_cg_push import MC_SETS, agg_channels, center_bands
from p5_geom_snr import GEOM_SETS
from p5_geom_snr_clean import read_24_orders_masked_snr
from p5_geom_snr_mc import MC_CACHE, SC_CACHE
from p5_geom_snr_v2 import CLASS_NAMES
from p5_geom_snr_v4 import supcon_loss

BANDS = [None, (500, 2000), (2000, 4000), (4000, 6500)]
LDM_SINGLE = {"B02": 1, "B03": 1, "B07": 1, "B05": 3, "B14": 3, "B17": 3}


def _ldm_worker(bearing: str) -> tuple[list[dict], np.ndarray]:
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
            f_shaft = rpm / 60.0
            fv = np.full((2, len(BANDS), 48), np.nan, dtype=np.float32)
            for ch in range(2):
                w = (float(meta["offset_volts"][ch]) + float(meta["step_volts"][ch]) * np.asarray(codes[idx, ch], dtype=np.float64)) * gpv
                for bi, b in enumerate(BANDS):
                    if b is not None and b[1] >= 0.5 * fs:
                        continue
                    env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
                    f, sp = _spectrum(env, 1.0 / fs)
                    fv[ch, bi] = read_24_orders_masked_snr(f / f_shaft, sp, geom)
            feats.append(fv)
            meta_rows.append({
                "dataset": "paderborn_ldm",
                "group": "G02_paderborn",
                "unit": bearing,
                "condition": "varying",
                "recording": f"{bearing}_{phase}_{int(idx):05d}",
                "label": int(lbl),
                "half": 1 if (lbl == 0 and k_pos < len(indices) // 2 + 10) else 2,
                "speed": f_shaft,
                "load_n": float(op.iloc[idx]["stat_N"]),
                "position": "0",
            })
    if not feats:
        return [], np.empty((0, 2, len(BANDS), 48), dtype=np.float32)
    return meta_rows, np.stack(feats, axis=0)


def ensure_ldm_cache() -> None:
    mp = MC_CACHE / "paderborn_ldm_meta.parquet"
    npzp = MC_CACHE / "paderborn_ldm.npz"
    if mp.exists() and npzp.exists():
        print("paderborn_ldm cache already exists.")
        return
    all_meta, all_x = [], []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for m, x in ex.map(_ldm_worker, sorted(LDM_SINGLE.keys())):
            if m:
                all_meta.extend(m)
                all_x.append(x)
    mdf = pd.DataFrame(all_meta)
    X = np.concatenate(all_x, axis=0)
    mdf.to_parquet(mp, index=False)
    np.savez_compressed(npzp, X=X)
    print(f"Built paderborn_ldm cache: {X.shape}, labels={mdf['label'].value_counts().to_dict()}")


def eval_sealed_ims(bank_sc: pd.DataFrame, mode: str = "shape_44") -> None:
    X_all = np.vstack(bank_sc["feats"].to_list())
    y_all = np.concatenate(bank_sc["labels"].to_list()) - 1
    g_all = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in bank_sc.iterrows()])
    pools_all = {
        c: [p for p in [np.where((y_all == c) & (g_all == sg))[0] for sg in np.unique(g_all)] if len(p)]
        for c in range(3)
    }

    models_all = []
    for seed in range(5):
        torch.manual_seed(seed)
        srng = np.random.default_rng(seed)
        m = CosineMLP(X_all.shape[1], n_cls=3)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
        m.train()
        for _ in range(500):
            b_idx = np.array([
                p[srng.integers(len(p))]
                for c in range(3)
                for p in [pools_all[c][srng.integers(len(pools_all[c]))] for _ in range(16)]
            ])
            xb = torch.from_numpy(X_all[b_idx])
            xb = xb * (0.8 + 0.4 * torch.rand(xb.size(0), 1)) + torch.randn_like(xb) * 0.08
            yb = torch.from_numpy(y_all[b_idx])
            opt.zero_grad()
            lg, z = m(xb)
            loss = F.cross_entropy(lg, yb, label_smoothing=0.05) + 0.3 * supcon_loss(z, yb, 0.1)
            loss.backward()
            opt.step()
        m.eval()
        models_all.append(m)

    tdir_root = Path("/home/homa/work/scratch/ims_exam/unpacked")
    stamp = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")
    tmap = {"2003.10": 1, "2004.02": 2, "2004.03": 3}
    tdirs = {}
    for d in {p.parent for p in tdir_root.rglob("*") if p.is_file() and stamp.match(p.name) and "__MACOSX" not in p.parts}:
        first = sorted(p.name for p in d.iterdir() if stamp.match(p.name))[0]
        tdirs[tmap[first[:7]]] = d

    geom_ims = lookup("Rexnord ZA-2115")
    f_shaft = 2000.0 / 60.0

    def _ext(files: list[Path], cols: list[int]) -> np.ndarray:
        out = np.zeros((len(files), len(cols), len(BANDS), 48), dtype=np.float32)
        for i, fp in enumerate(files):
            arr = np.loadtxt(fp, dtype=np.float64)[:20000]
            for ci, col in enumerate(cols):
                w = arr[:, col]
                for bi, b in enumerate(BANDS):
                    env = time_envelope(w, 20000.0, band_hz=b, whiten=True, squared=True)
                    f, sp = _spectrum(env, 1.0 / 20000.0)
                    out[i, ci, bi] = read_24_orders_masked_snr(f / f_shaft, sp, geom_ims)
        return out

    cases = [(1, [4, 5], "T1_B3", "IR"), (1, [6, 7], "T1_B4", "Ball"), (2, [0], "T2_B1", "OR"), (3, [2], "T3_B3", "OR")]
    print(f"\n=== Sealed IMS (Rexnord ZA-2115) with WP32 v15 ({mode} + top2_bctr + 9-group) ===")
    for tnum, cols, uname, tfault in cases:
        files = sorted(p for p in tdirs[tnum].iterdir() if stamp.match(p.name))
        n_tot = len(files)
        xr = _ext([files[i] for i in np.linspace(0, min(149, n_tot - 1), 30, dtype=int)], cols)
        xn = _ext([files[i] for i in np.linspace(150, min(299, n_tot - 1), 30, dtype=int)], cols)
        xp = _ext([files[i] for i in np.linspace(int(0.85 * n_tot), n_tot - 1, 30, dtype=int)], cols)
        mu, sd = np.mean(xr, axis=0), np.maximum(np.std(xr, axis=0), 1e-4)
        z_n = center_bands(agg_channels((xn - mu[None]) / sd[None], "top2"))
        z_p = center_bands(agg_channels((xp - mu[None]) / sd[None], "top2"))
        fn = extract_features_v14(z_n, mode)
        fp = extract_features_v14(z_p, mode)
        det = np.max(fp[:, 8:12], axis=1) > 2.5

        pm_l, pt_l = [], []
        srng = np.random.default_rng(0)
        with torch.no_grad():
            for m in models_all:
                lg, z_te = m(torch.from_numpy(fp))
                p4 = np.zeros((len(fp), 4)); p4[:, :3] = F.softmax(lg, dim=-1).numpy()
                pm_l.append(p4)
                protos = []
                for c in range(3):
                    c_idx = np.concatenate(pools_all[c])
                    x_tr = fn[srng.integers(len(fn), size=128)] + np.maximum(
                        X_all[c_idx[srng.integers(len(c_idx), size=128)]], 0.0
                    ) * srng.uniform(0.5, 1.5, size=(128, 1)).astype(np.float32)
                    protos.append(F.normalize(m.encode(torch.from_numpy(x_tr)).mean(0), dim=0))
                P = torch.stack(protos, dim=0)
                pt4 = np.zeros((len(fp), 4)); pt4[:, :3] = F.softmax(12.0 * (z_te @ P.t()), dim=-1).numpy()
                pt_l.append(pt4)

        p_mlp = np.mean(pm_l, axis=0)
        p_tr = np.mean(pt_l, axis=0)
        p_ens = 0.5 * p_mlp + 0.5 * p_tr
        tcode = {"IR": 1, "OR": 2, "Ball": 3}[tfault]
        det_str = (
            f"det_ens={CLASS_NAMES[int(np.argmax(p_ens[det].mean(0))+1)]:4s} ({(np.argmax(p_ens[det],1)+1==tcode).mean():.3f})"
            if det.sum() > 0 else "det_ens=N/A"
        )
        print(
            f"  {uname} (true={tfault:4s}, n_det={int(det.sum())}/30): "
            f"cos_mlp={CLASS_NAMES[int(np.argmax(p_mlp.mean(0))+1)]:4s} ({(np.argmax(p_mlp,1)+1==tcode).mean():.3f}) | "
            f"wp32c={CLASS_NAMES[int(np.argmax(p_tr.mean(0))+1)]:4s} ({(np.argmax(p_tr,1)+1==tcode).mean():.3f}) | "
            f"ens50={CLASS_NAMES[int(np.argmax(p_ens.mean(0))+1)]:4s} ({(np.argmax(p_ens,1)+1==tcode).mean():.3f}) | {det_str}"
        )


def main() -> None:
    ensure_ldm_cache()

    all_sets = list(dict.fromkeys(list(GEOM_SETS) + ["saarland_hr_full", "xjtu_sy", "upm_ac_hr", "paderborn_ldm"]))
    mc_sets = set(MC_SETS) | {"xjtu_sy", "paderborn_ldm"}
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
        if ds in ("xjtu_sy", "upm_ac_hr", "paderborn_ldm"):
            df = meta.copy()
            for col, val in (("speed", 35.0), ("load_n", 10000.0), ("position", "0")):
                if col not in df.columns:
                    df[col] = val
        else:
            df = prepare_meta(ds, meta)
        raw_cache[ds] = (df, X)

    df_res, g_res = run_mode((raw_cache, "shape_44"))
    out_dir = ROOT / "outputs" / "p5" / "wp32_geom_snr"
    df_res.to_csv(out_dir / "logo_9grp_ldm_shape44.csv", index=False, float_format="%.4f")
    print("\n=== WP32 v15: 9-Group LOGO + Paderborn LDM (shape_44, top2_bctr) ===")
    print(df_res[df_res["method"].isin(["cos_mlp_det", "wp32c_det", "ens50_det", "ens50_rec"])].groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())

    gdf = pd.DataFrame(g_res)
    print("\n=== Confidence Gating (ens50_det, +paderborn_ldm) ===")
    print(gdf.groupby(["regime", "margin_thr"])[["cov_of_det", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())

    bank_sc = build_bank_v14(raw_cache, "shape_44")
    eval_sealed_ims(bank_sc[bank_sc["regime"] == "SC"], "shape_44")


if __name__ == "__main__":
    main()
