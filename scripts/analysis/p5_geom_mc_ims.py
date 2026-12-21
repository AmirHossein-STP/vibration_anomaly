"""Evaluate 7-group WP32 v10 (Multi-Channel Consensus + Masked SNR) on Sealed IMS.

Usage:
    python scripts/analysis/p5_geom_mc_ims.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from domain_adaptation.bearings import lookup
from domain_adaptation.features.cot import time_envelope
from domain_adaptation.features.geofree import _spectrum
from p5_bank_parity import PARITY_MAP, prepare_meta
from p5_geom_snr import GEOM_SETS
from p5_geom_snr_clean import read_24_orders_masked_snr
from p5_geom_snr_mc import MC_CACHE, SC_CACHE
from p5_geom_snr_v2 import CLASS_NAMES, compact_16_features
from p5_geom_snr_v3 import phys_probs
from p5_geom_snr_v4 import CosineMLP3, supcon_loss

BANDS = [None, (500, 2000), (2000, 4000), (4000, 6500)]
MC_SETS = {"dirg_hr_full", "sdust_hr_full", "mafaulda_hr", "saarland_hr_full"}


def load_7grp_sc() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load 7-group SC training features (median MC consensus) from cached banks."""
    Xs, ys, gs = [], [], []
    all_sets = list(dict.fromkeys(list(GEOM_SETS) + ["saarland_hr_full"]))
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
        wp_ds = PARITY_MAP.get(ds, ds)
        for u, d in df.groupby("unit"):
            h, f = d[d.label == 0], d[(d.label >= 1) & (d.label <= 4)]
            if h.empty or f.empty:
                continue
            for cond, fc in f.groupby("condition"):
                hc = h[h.condition == cond]
                if hc.empty:
                    continue
                rng_c = np.random.default_rng(0)
                ih = hc.index.to_numpy()
                ifc = fc.index.to_numpy()
                idx_h = rng_c.choice(ih, min(80, len(ih)), replace=False) if len(ih) > 80 else ih
                idx_f = rng_c.choice(ifc, min(80, len(ifc)), replace=False) if len(ifc) > 80 else ifc
                xh = X[idx_h]
                mu = np.mean(xh, axis=0)
                sd = np.maximum(np.std(xh, axis=0), 1e-4)
                z_ch = (X[idx_f] - mu[None]) / sd[None]
                z_mb = np.median(z_ch, axis=1)
                feats, _, _ = compact_16_features(z_mb)
                Xs.append(feats)
                ys.append(fc.loc[idx_f, "label"].to_numpy(int) - 1)
                gs.append(np.full(len(idx_f), d["group"].iloc[0]))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)


def extract_ims_mc(files: list[Path], cols: list[int], geom) -> np.ndarray:
    """Extract (N, C, 4, 48) masked SNR features at fixed 2000 rpm."""
    f_shaft = 2000.0 / 60.0
    out = np.zeros((len(files), len(cols), len(BANDS), 48), dtype=np.float32)
    for i, fp in enumerate(files):
        arr = np.loadtxt(fp, dtype=np.float64)[:20000]
        for ci, col in enumerate(cols):
            w = arr[:, col]
            for bi, b in enumerate(BANDS):
                env = time_envelope(w, 20000.0, band_hz=b, whiten=True, squared=True)
                f, sp = _spectrum(env, 1.0 / 20000.0)
                out[i, ci, bi] = read_24_orders_masked_snr(f / f_shaft, sp, geom)
    return out


def main() -> None:
    X_all, y_all, g_all = load_7grp_sc()
    pools_all = {
        c: [p for p in [np.where((y_all == c) & (g_all == sg))[0] for sg in np.unique(g_all)] if len(p)]
        for c in range(3)
    }

    models_all = []
    for seed in range(5):
        torch.manual_seed(seed)
        srng = np.random.default_rng(seed)
        m = CosineMLP3(X_all.shape[1])
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
        m.train()
        for _ in range(450):
            b_idx = np.array([
                p[srng.integers(len(p))]
                for c in range(3)
                for p in [pools_all[c][srng.integers(len(pools_all[c]))] for _ in range(16)]
            ])
            xb = torch.from_numpy(X_all[b_idx])
            xb = xb * (0.8 + 0.4 * torch.rand(xb.size(0), 1)) + torch.randn_like(xb) * 0.1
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
    # Correct IMS bearing channel mapping:
    # Test 1: 8 cols (B1=0,1; B2=2,3; B3=4,5 IR; B4=6,7 Ball)
    # Test 2: 4 cols (B1=0 OR)
    # Test 3: 4 cols (B3=2 OR)
    cases = [
        (1, [4, 5], "T1_B3", "IR"),
        (1, [6, 7], "T1_B4", "Ball"),
        (2, [0], "T2_B1", "OR"),
        (3, [2], "T3_B3", "OR"),
    ]

    rows = []
    print("\n=== Sealed IMS (Rexnord ZA-2115) with WP32 v10 (7-group MC) ===")
    for tnum, cols, uname, tfault in cases:
        files = sorted(p for p in tdirs[tnum].iterdir() if stamp.match(p.name))
        n_tot = len(files)
        xr = extract_ims_mc([files[i] for i in np.linspace(0, min(149, n_tot - 1), 30, dtype=int)], cols, geom_ims)
        xn = extract_ims_mc([files[i] for i in np.linspace(150, min(299, n_tot - 1), 30, dtype=int)], cols, geom_ims)
        xp = extract_ims_mc([files[i] for i in np.linspace(int(0.85 * n_tot), n_tot - 1, 30, dtype=int)], cols, geom_ims)

        mu = np.mean(xr, axis=0)
        sd = np.maximum(np.std(xr, axis=0), 1e-4)
        z_n = np.median((xn - mu[None]) / sd[None], axis=1)
        z_p = np.median((xp - mu[None]) / sd[None], axis=1)

        fn, _, _ = compact_16_features(z_n)
        fp, _, _ = compact_16_features(z_p)
        p_phys = phys_probs(z_p)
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
        p_hyb = 0.5 * p_phys + 0.25 * p_mlp + 0.25 * p_tr
        tcode = {"IR": 1, "OR": 2, "Ball": 3}[tfault]

        for mname, parr in (("phys_mc", p_phys), ("cos_mlp3_mc", p_mlp), ("wp32c_mc", p_tr), ("hybrid_mc", p_hyb)):
            yp = np.argmax(parr, axis=1) + 1
            win_acc = float((yp == tcode).mean())
            det_acc = float((yp[det] == tcode).mean()) if det.sum() > 0 else float("nan")
            maj = CLASS_NAMES[int(np.argmax(parr.mean(axis=0)) + 1)]
            maj_det = CLASS_NAMES[int(np.argmax(parr[det].mean(axis=0)) + 1)] if det.sum() > 0 else "N/A"
            rows.append({
                "case": uname, "true": tfault, "method": mname,
                "win_acc": win_acc, "det_acc": det_acc, "n_det": int(det.sum()),
                "maj_all": maj, "maj_det": maj_det,
                "p_IR": float(parr[:, 0].mean()), "p_OR": float(parr[:, 1].mean()), "p_Ball": float(parr[:, 2].mean()),
            })
        print(
            f"  {uname} (true={tfault:4s}, n_det={int(det.sum())}/30): "
            f"cos_mlp3={CLASS_NAMES[int(np.argmax(p_mlp.mean(0))+1)]:4s} ({(np.argmax(p_mlp,1)+1==tcode).mean():.3f}) | "
            f"wp32c={CLASS_NAMES[int(np.argmax(p_tr.mean(0))+1)]:4s} ({(np.argmax(p_tr,1)+1==tcode).mean():.3f}) | "
            f"hybrid={CLASS_NAMES[int(np.argmax(p_hyb.mean(0))+1)]:4s} ({(np.argmax(p_hyb,1)+1==tcode).mean():.3f})"
        )

    out_dir = ROOT / "outputs" / "p5" / "wp32_geom_snr"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "ims_mc_7grp.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
