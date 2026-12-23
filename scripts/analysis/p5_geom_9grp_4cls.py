"""WP32 v13: 9-Group LOGO (+ G18_upm FAG 22205E1KC3) & 4-Class CosineMLP4/wp32c_4 (IR, OR, Ball, Cage).

1. Extracts 2s masked-SNR windows for upm_a_hr + upm_c_hr (G18_upm, FAG 22205E1KC3) into
   /home/homa/work/cache_p5_geom_snr_v3/upm_ac_hr.{npz,parquet}.
2. Compares 3-class (IR/OR/Ball) vs 4-class (IR/OR/Ball/Cage) CosineMLP & wp32c on 9-group LOGO
   using top2_bctr, including Cage recall and confidence gating.

Usage:
    python scripts/analysis/p5_geom_9grp_4cls.py
"""
from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from domain_adaptation.bearings import lookup
from domain_adaptation.features.cot import time_envelope
from domain_adaptation.features.geofree import _spectrum
from p5_bank_parity import prepare_meta
from p5_geom_cg_push import MC_SETS, build_bank, metrics_for
from p5_geom_snr import GEOM_SETS
from p5_geom_snr_clean import read_24_orders_masked_snr
from p5_geom_snr_mc import MC_CACHE, SC_CACHE
from p5_geom_snr_v4 import supcon_loss

BANDS = [None, (500, 2000), (2000, 4000), (4000, 6500)]


class CosineMLP(nn.Module):
    def __init__(self, in_dim: int, n_cls: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
        )
        self.prototypes = nn.Parameter(torch.randn(n_cls, 32) * 0.1)
        self.scale = 12.0

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        p = F.normalize(self.prototypes, dim=-1)
        return self.scale * (z @ p.t()), z


def _upm_worker(item: tuple[str, dict]) -> tuple[list[dict], np.ndarray]:
    ds_name, row = item
    geom = lookup("FAG 22205E1KC3")
    sig_path = ROOT / "data" / ds_name / "sig" / f"{row['rec_id']}.npy"
    sig = np.load(sig_path).ravel().astype(np.float64)
    fs = float(row["fs"])
    f_shaft = float(row["rpm"]) / 60.0
    win = int(round(2.0 * fs))
    step = max(win, (len(sig) - win) // 14)
    starts = list(range(0, max(1, len(sig) - win + 1), step))[:15]

    meta_rows, feats = [], []
    for k_pos, s0 in enumerate(starts):
        w = sig[s0 : s0 + win]
        if len(w) < win:
            continue
        fv = np.zeros((len(BANDS), 48), dtype=np.float32)
        for bi, b in enumerate(BANDS):
            env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
            f, sp = _spectrum(env, 1.0 / fs)
            fv[bi] = read_24_orders_masked_snr(f / f_shaft, sp, geom)
        feats.append(fv)
        meta_rows.append({
            "dataset": "upm_ac_hr",
            "group": "G18_upm",
            "unit": "upm/rig",
            "condition": str(row["condition"]),
            "recording": str(row["rec_id"]),
            "label": int(row["label"]),
            "half": 1 if (int(row["label"]) == 0 and k_pos < len(starts) // 2 + 1) else 2,
            "speed": f_shaft,
            "load_n": 1400.0 if ds_name == "upm_a_hr" else 3920.0,
            "position": str(row.get("position", "1")),
        })
    if not feats:
        return [], np.empty((0, len(BANDS), 48), dtype=np.float32)
    return meta_rows, np.stack(feats, axis=0)


def ensure_upm_cache() -> None:
    mp = SC_CACHE / "upm_ac_hr_meta.parquet"
    npzp = SC_CACHE / "upm_ac_hr.npz"
    if mp.exists() and npzp.exists():
        print("upm_ac_hr cache already exists.")
        return
    items = []
    for ds_name in ("upm_a_hr", "upm_c_hr"):
        df = pd.read_csv(ROOT / "data" / ds_name / "records.csv")
        for _, r in df.iterrows():
            if int(r["label"]) in (0, 1, 2, 3, 4):
                items.append((ds_name, r.to_dict()))
    all_meta, all_x = [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for m, x in ex.map(_upm_worker, items):
            if m:
                all_meta.extend(m)
                all_x.append(x)
    mdf = pd.DataFrame(all_meta)
    X = np.concatenate(all_x, axis=0)
    mdf.to_parquet(mp, index=False)
    np.savez_compressed(npzp, X=X)
    print(f"Built upm_ac_hr cache: {X.shape}, labels={mdf['label'].value_counts().to_dict()}")


def eval_logo_ncls(bank: pd.DataFrame, n_cls: int) -> tuple[pd.DataFrame, list[dict]]:
    rows, gate_rows = [], []
    tag = f"{n_cls}cls_top2_bctr"
    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        for grp in sorted(sub["group"].unique()):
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
                for c in range(n_cls)
            }
            present_c = [c for c in range(n_cls) if len(pair_pools[c]) > 0]

            p_mlp_l, p_tr_l = [], []
            for seed in range(5):
                torch.manual_seed(seed)
                srng = np.random.default_rng(seed)
                m = CosineMLP(X_tr.shape[1], n_cls=n_cls)
                opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
                m.train()
                for _ in range(500):
                    b_idx = np.array([
                        p[srng.integers(len(p))]
                        for c in present_c
                        for p in [pair_pools[c][srng.integers(len(pair_pools[c]))] for _ in range(14)]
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
                    p4 = np.zeros((len(X_te), 4))
                    p4[:, :n_cls] = F.softmax(lg_te, dim=-1).numpy()
                    p_mlp_l.append(p4)

                    protos = []
                    for c in range(n_cls):
                        if c in present_c:
                            c_idx = np.concatenate(pair_pools[c])
                            x_tr = X_te_h[srng.integers(len(X_te_h), size=128)] + np.maximum(
                                X_tr[c_idx[srng.integers(len(c_idx), size=128)]], 0.0
                            ) * srng.uniform(0.5, 1.5, size=(128, 1)).astype(np.float32)
                            protos.append(F.normalize(m.encode(torch.from_numpy(x_tr)).mean(0), dim=0))
                        else:
                            protos.append(torch.zeros(32))
                    P = torch.stack(protos, dim=0)
                    logits_pt = 12.0 * (z_te @ P.t())
                    for c in range(n_cls):
                        if c not in present_c:
                            logits_pt[:, c] = -1e9
                    pt4 = np.zeros((len(X_te), 4))
                    pt4[:, :n_cls] = F.softmax(logits_pt, dim=-1).numpy()
                    p_tr_l.append(pt4)

            p_mlp = np.mean(p_mlp_l, axis=0)
            p_tr = np.mean(p_tr_l, axis=0)
            p_hyb = 0.5 * p_phys + 0.25 * p_mlp + 0.25 * p_tr
            det = np.max(X_te[:, 8:12], axis=1) > 2.5

            for name, parr in (("phys", p_phys), ("cos_mlp", p_mlp), ("wp32c", p_tr), ("hybrid", p_hyb)):
                yp = np.argmax(parr, axis=1) + 1
                rows.append({"tag": tag, "group": grp, "regime": regime, "method": f"{name}_win", **metrics_for(y_te, yp)})
                if det.sum() >= 10:
                    rows.append({"tag": tag, "group": grp, "regime": regime, "method": f"{name}_det", **metrics_for(y_te[det], yp[det])})
                rdf_rec = pd.DataFrame({"rec": rec_te, "y": y_te, "p0": parr[:, 0], "p1": parr[:, 1], "p2": parr[:, 2], "p3": parr[:, 3]})
                grec = rdf_rec.groupby("rec").mean()
                yp_rec = np.argmax(grec[["p0", "p1", "p2", "p3"]].to_numpy(), axis=1) + 1
                rows.append({"tag": tag, "group": grp, "regime": regime, "method": f"{name}_rec", **metrics_for(grec["y"].to_numpy(int), yp_rec)})

            for name, parr in (("cos_mlp", p_mlp), ("wp32c", p_tr), ("hybrid", p_hyb)):
                psort = np.sort(parr, axis=1)
                margin = psort[:, -1] - psort[:, -2]
                yp = np.argmax(parr, axis=1) + 1
                for thr in (0.0, 0.15, 0.30, 0.45):
                    mask = det & (margin >= thr)
                    if mask.sum() >= 5:
                        gate_rows.append({
                            "tag": tag, "regime": regime, "group": grp, "method": name,
                            "margin_thr": thr, "cov_of_det": float(mask.sum() / max(det.sum(), 1)),
                            "n": int(mask.sum()), **metrics_for(y_te[mask], yp[mask]),
                        })
    return pd.DataFrame(rows), gate_rows


def main() -> None:
    ensure_upm_cache()

    all_sets = list(dict.fromkeys(list(GEOM_SETS) + ["saarland_hr_full", "xjtu_sy", "upm_ac_hr"]))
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
        if ds in ("xjtu_sy", "upm_ac_hr"):
            df = meta.copy()
            for col, val in (("speed", 35.0), ("load_n", 10000.0), ("position", "0")):
                if col not in df.columns:
                    df[col] = val
        else:
            df = prepare_meta(ds, meta)
        raw_cache[ds] = (df, X)

    bank = build_bank(raw_cache, "top2", True)
    df3, g3 = eval_logo_ncls(bank, 3)
    df4, g4 = eval_logo_ncls(bank, 4)

    res = pd.concat([df3, df4], ignore_index=True)
    out_dir = ROOT / "outputs" / "p5" / "wp32_geom_snr"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "logo_9grp_4cls.csv", index=False, float_format="%.4f")

    print("\n=== WP32 v13: 9-Group LOGO (3-Class vs 4-Class, top2_bctr) ===")
    piv = res[res["method"].isin(["phys_det", "cos_mlp_det", "wp32c_det", "hybrid_det", "cos_mlp_rec", "wp32c_rec"])].groupby(["regime", "tag", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].mean().round(4)
    print(piv.to_string())

    print("\n=== Per-Group Breakdown (4cls_top2_bctr, *_det) ===")
    sub_det = res[(res["tag"] == "4cls_top2_bctr") & (res["method"].isin(["cos_mlp_det", "wp32c_det", "hybrid_det"]))]
    print(sub_det.pivot(index=["regime", "group"], columns="method", values="fault_bacc").round(4).to_string())

    gdf = pd.DataFrame(g3 + g4)
    gdf.to_csv(out_dir / "logo_9grp_4cls_gating.csv", index=False, float_format="%.4f")
    print("\n=== 9-Group 4-Class Confidence Gating ===")
    print(gdf[gdf["tag"] == "4cls_top2_bctr"].groupby(["regime", "method", "margin_thr"])[["cov_of_det", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
