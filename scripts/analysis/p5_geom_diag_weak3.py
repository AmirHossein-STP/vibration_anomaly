"""Diagnose why G15_sdust, G10_dirg, and G01_cwru underperform in WP32 v16.

Prints 3x3 confusion matrices (IR/OR/Ball) and per-class mean SNR feature profiles
for G15_sdust, G10_dirg, G01_cwru vs strong groups (G02_paderborn, G18_upm).

Usage:
    python scripts/analysis/p5_geom_diag_weak3.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from p5_bank_parity import prepare_meta
from p5_geom_9grp_4cls import CosineMLP
from p5_geom_ball_fix import build_bank_v14
from p5_geom_cg_push import MC_SETS
from p5_geom_snr import GEOM_SETS
from p5_geom_snr_mc import MC_CACHE, SC_CACHE
from p5_geom_snr_v4 import supcon_loss

TARGETS = ["G15_sdust", "G10_dirg", "G01_cwru", "G02_paderborn", "G18_upm"]


def main() -> None:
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

    bank = build_bank_v14(raw_cache, "shape_44")
    feat_names = ["ir_sh", "or_sh", "ba_sh", "ca_sh", "ir_sum", "or_sum", "ba_sum", "ca_sum",
                  "ir_max", "or_max", "ba_max", "ca_max", "ir_sb", "or_sb", "ba_sb", "sb_diff",
                  "ba_or", "ba_ir", "ir_or", "bsf2_dom"]

    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        for grp in TARGETS:
            if grp not in sub["group"].values:
                continue
            tr = sub[sub["group"] != grp]
            te = sub[sub["group"] == grp]
            X_tr = np.vstack(tr["feats"].to_list())
            y_tr = np.concatenate(tr["labels"].to_list()) - 1
            g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr.iterrows()])
            X_te = np.vstack(te["feats"].to_list())
            X_te_h = np.vstack(te["feats_h"].to_list())
            y_te = np.concatenate(te["labels"].to_list())

            pair_pools = {
                c: [p for p in [np.where((y_tr == c) & (g_tr == sg))[0] for sg in np.unique(g_tr)] if len(p)]
                for c in range(3)
            }
            p_mlp_l, p_tr_l = [], []
            for seed in range(3):
                torch.manual_seed(seed)
                srng = np.random.default_rng(seed)
                m = CosineMLP(X_tr.shape[1], n_cls=3)
                opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
                m.train()
                for _ in range(400):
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
                    p_mlp_l.append(F.softmax(lg_te, dim=-1).numpy())
                    protos = []
                    for c in range(3):
                        c_idx = np.concatenate(pair_pools[c])
                        x_tr = X_te_h[srng.integers(len(X_te_h), size=128)] + np.maximum(
                            X_tr[c_idx[srng.integers(len(c_idx), size=128)]], 0.0
                        ) * srng.uniform(0.5, 1.5, size=(128, 1)).astype(np.float32)
                        protos.append(F.normalize(m.encode(torch.from_numpy(x_tr)).mean(0), dim=0))
                    P = torch.stack(protos, dim=0)
                    p_tr_l.append(F.softmax(12.0 * (z_te @ P.t()), dim=-1).numpy())

            p_ens = 0.5 * np.mean(p_mlp_l, axis=0) + 0.5 * np.mean(p_tr_l, axis=0)
            det = np.max(X_te[:, 8:12], axis=1) > 2.5
            yp = np.argmax(p_ens, axis=1) + 1
            print(f"\n=== {regime} | {grp} | det={det.sum()}/{len(det)} ===")
            cm = confusion_matrix(y_te[det], yp[det], labels=[1, 2, 3])
            print("CM (rows=true IR,OR,Ball; cols=pred IR,OR,Ball):\n", cm)
            if grp in ("G15_sdust", "G10_dirg", "G01_cwru"):
                for c, cname in ((1, "IR"), (2, "OR"), (3, "Ball")):
                    mc = det & (y_te == c)
                    if mc.any():
                        vals = X_te[mc, :20].mean(axis=0)
                        print(f"  true={cname:4s} (n={mc.sum():3d}): ir_sum={vals[4]:.2f} or_sum={vals[5]:.2f} ba_sum={vals[6]:.2f} | ir_max={vals[8]:.2f} or_max={vals[9]:.2f} ba_max={vals[10]:.2f} | ir_sb={vals[12]:.2f} or_sb={vals[13]:.2f} ba_sb={vals[14]:.2f}")


if __name__ == "__main__":
    main()
