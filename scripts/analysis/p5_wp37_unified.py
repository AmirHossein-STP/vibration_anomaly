"""WP37: Unified Multi-Scale Physics (shape_54) + Filtered Recording Aggregation + Sealed Exam.

Builds /home/homa/work/cache_p5_wp37/<ds>.{npz,csv} (CSV meta, no pyarrow needed) across all 11 LOGO groups,
upgrades WP32 v17 (shape_44 -> shape_54 with modulation-index, harmonic-decay, and family-dominance features),
evaluates Filtered Recording-Level Aggregation (rec_det & rec_conf), and tests on Sealed IMS.

Usage:
    python scripts/analysis/p5_wp37_unified.py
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
from domain_adaptation.data import public_datasets as pdx
from domain_adaptation.data.public_datasets import LDM_OPCOLS
from domain_adaptation.data.pu_loader import PreparedPUStore
from domain_adaptation.zero_shot_typer import extract_window_orders
from envelope_cache import CWRU_RAW, PU_CODES, PU_STORE
from p4_baselines import reference_condition
from p5_bank_parity import PARITY_MAP
from p5_geom_9grp_4cls import CosineMLP
from p5_geom_ball_fix import extract_features_v14
from p5_geom_cg_push import _cap, agg_channels, center_bands, metrics_for
from p5_geom_snr_v2 import CLASS_NAMES
from p5_geom_snr_v4 import supcon_loss

WP37_CACHE = Path("/home/homa/work/cache_p5_wp37")

HR_SPECS = {
    "dirg_hr_full": ("G10_dirg", "DIRG B1 roller"),
    "sdust_hr_full": ("G15_sdust", "SDUST 6205"),
    "mafaulda_hr": ("G03_spectraquest", "MAFAULDA ABVT"),
    "sqv_hr": ("G03_spectraquest", "NSK 6203ZZ"),
    "saarland_hr_full": ("G12_saarland", "NU206-E-XL-TVP2 (Saarland)"),
    "nln_emp": ("G17_nln_emp", "SKF 6308/6309 (NLN)"),
    "jnu_hr": ("G16_jnu", "JNU NU205"),
}


def _hr_worker(args: tuple) -> tuple[list[dict], np.ndarray]:
    ds, grp, geom_name, row = args
    geom = lookup(geom_name)
    rpm = float(row["rpm"]) * (1.013 if ds == "jnu_hr" else 1.0)
    fs = float(row["fs"])
    sig = np.load(ROOT / "data" / ds / "sig" / f"{row['rec_id']}.npy")
    if sig.ndim == 1:
        sig = sig[:, None]
    win = int(round(1.0 * fs))
    n_win = min(4, max(1, sig.shape[0] // win))
    step = max(win, (sig.shape[0] - win) // max(1, n_win - 1)) if n_win > 1 else win
    starts = [i * step for i in range(n_win) if i * step + win <= sig.shape[0]]
    rows, xs = [], []
    for kp, s0 in enumerate(starts):
        xs.append(extract_window_orders(sig[s0 : s0 + win], fs, rpm, geom).astype(np.float16))
        rows.append({
            "dataset": ds, "group": grp, "unit": str(row.get("unit", f"{ds}/rig")),
            "condition": str(row["condition"]), "recording": str(row["rec_id"]),
            "label": int(row["label"]),
            "half": 1 if (int(row["label"]) == 0 and kp < max(1, len(starts) // 2)) else 2,
            "speed": rpm / 60.0, "load_n": 1000.0, "position": str(row.get("position", "0")),
        })
    if not xs:
        return [], np.empty((0,), dtype=np.float16)
    return rows, np.stack(xs, axis=0)


def build_wp37_caches() -> None:
    WP37_CACHE.mkdir(parents=True, exist_ok=True)
    for ds, (grp, geom_name) in HR_SPECS.items():
        mp, npzp = WP37_CACHE / f"{ds}_meta.csv", WP37_CACHE / f"{ds}.npz"
        if mp.exists() and npzp.exists():
            continue
        p_csv = ROOT / "data" / ds / "records.csv"
        if not p_csv.exists():
            continue
        df = pd.read_csv(p_csv)
        df = df[df["label"].isin([0, 1, 2, 3] if ds == "nln_emp" else [0, 1, 2, 3, 4])].copy()
        if "varying_speed" in df.columns:
            df = df[df["varying_speed"].fillna(0) == 0].copy()
        df = df[df["rpm"].notna() & (df["rpm"] > 0)].copy()
        kept = [g.iloc[:25] for _, g in df.groupby(["unit" if "unit" in df.columns else "dataset", "condition", "label"])]
        if not kept:
            continue
        df_sub = pd.concat(kept, ignore_index=True)
        all_m, all_x = [], []
        with ProcessPoolExecutor(max_workers=8) as ex:
            for m, x in ex.map(_hr_worker, [(ds, grp, geom_name, r) for r in df_sub.to_dict("records")]):
                if m:
                    all_m.extend(m)
                    all_x.append(x)
        pd.DataFrame(all_m).to_csv(mp, index=False)
        np.savez_compressed(npzp, X=np.concatenate(all_x, axis=0))
        print(f"  {ds}: built {len(all_m)} windows", flush=True)

    # UPM_a + UPM_c (G18_upm)
    mp, npzp = WP37_CACHE / "upm_ac_hr_meta.csv", WP37_CACHE / "upm_ac_hr.npz"
    if not mp.exists() and (ROOT / "data" / "upm_a_hr").exists():
        geom = lookup("FAG 22205E1KC3")
        all_m, all_x = [], []
        for ds_name in ("upm_a_hr", "upm_c_hr"):
            for _, r in pd.read_csv(ROOT / "data" / ds_name / "records.csv").iterrows():
                if int(r["label"]) not in (0, 1, 2, 3):
                    continue
                sig = np.load(ROOT / "data" / ds_name / "sig" / f"{r['rec_id']}.npy").ravel().astype(np.float64)
                fs, rpm = float(r["fs"]), float(r["rpm"])
                win = int(round(2.0 * fs))
                step = max(win, (len(sig) - win) // 9)
                for kp, s0 in enumerate(list(range(0, max(1, len(sig) - win + 1), step))[:10]):
                    all_x.append(extract_window_orders(sig[s0 : s0 + win], fs, rpm, geom).astype(np.float16))
                    all_m.append({
                        "dataset": "upm_ac_hr", "group": "G18_upm", "unit": "upm/rig",
                        "condition": str(r["condition"]), "recording": str(r["rec_id"]),
                        "label": int(r["label"]), "half": 1 if (int(r["label"]) == 0 and kp < 5) else 2,
                        "speed": rpm / 60.0, "load_n": 1400.0 if ds_name == "upm_a_hr" else 3920.0,
                        "position": str(r.get("position", "1")),
                    })
        pd.DataFrame(all_m).to_csv(mp, index=False)
        np.savez_compressed(npzp, X=np.stack(all_x, axis=0))
        print(f"  upm_ac_hr: built {len(all_m)} windows", flush=True)

    # CWRU
    mp, npzp = WP37_CACHE / "cwru_meta.csv", WP37_CACHE / "cwru.npz"
    if not mp.exists() and Path(CWRU_RAW).exists():
        geom = lookup("SKF 6205-2RS JEM")
        all_m, all_x = [], []
        for p in sorted(Path(CWRU_RAW).glob("*.npz")):
            stem = p.stem
            lbl_s = stem.split("_")[0]
            lbl = 0 if "Normal" in stem else (1 if lbl_s == "IR" else (2 if lbl_s == "OR" else 3))
            rpm_tok = [t for t in stem.split("_") if t.endswith("rpm")]
            rpm = float(rpm_tok[0].replace("rpm", "")) if rpm_tok else 1797.0
            d = np.load(p)
            sig = d[d.files[0]].ravel().astype(np.float64)
            for kp in range(min(10, len(sig) // 12000)):
                all_x.append(extract_window_orders(sig[kp * 12000 : (kp + 1) * 12000], 12000.0, rpm, geom).astype(np.float16))
                all_m.append({
                    "dataset": "cwru", "group": "G01_cwru", "unit": "cwru/DE",
                    "condition": f"{int(rpm)}rpm", "recording": stem,
                    "label": lbl, "half": 1 if (lbl == 0 and kp < 5) else 2,
                    "speed": rpm / 60.0, "load_n": 0.0, "position": "0",
                })
        pd.DataFrame(all_m).to_csv(mp, index=False)
        np.savez_compressed(npzp, X=np.stack(all_x, axis=0))
        print(f"  cwru: built {len(all_m)} windows", flush=True)

    # Paderborn
    mp, npzp = WP37_CACHE / "paderborn_meta.csv", WP37_CACHE / "paderborn.npz"
    if not mp.exists() and Path(PU_STORE).exists():
        geom = lookup("6203 (Paderborn KAt)")
        store = PreparedPUStore(PU_STORE)
        cat_sub = store.catalog(PU_CODES).groupby(["code", "condition"], as_index=False).head(3)
        all_m, all_x = [], []
        for _, r in cat_sub.iterrows():
            lbl = int(r["universal_label"])
            sig = np.asarray(store.load(r["code"], r["condition"], int(r["run"]))).squeeze().astype(np.float64)
            for kp in range(min(4, len(sig) // 12000)):
                all_x.append(extract_window_orders(sig[kp * 12000 : (kp + 1) * 12000], 12000.0, float(r["rpm"]), geom).astype(np.float16))
                all_m.append({
                    "dataset": "paderborn", "group": "G02_paderborn", "unit": str(r["code"]),
                    "condition": str(r["condition"]), "recording": f"{r['code']}_{r['condition']}_{r['run']}",
                    "label": lbl, "half": 1 if (lbl == 0 and kp < 2) else 2,
                    "speed": float(r["rpm"]) / 60.0, "load_n": 0.0, "position": "0",
                })
        pd.DataFrame(all_m).to_csv(mp, index=False)
        np.savez_compressed(npzp, X=np.stack(all_x, axis=0))
        print(f"  paderborn: built {len(all_m)} windows", flush=True)

    # MFPT
    mp, npzp = WP37_CACHE / "mfpt_meta.csv", WP37_CACHE / "mfpt.npz"
    if not mp.exists() and (ROOT / "data" / "mfpt").exists():
        geom = lookup("MFPT test bearing")
        all_m, all_x = [], []
        for rec in pdx.mfpt(ROOT / "data" / "mfpt"):
            sig = np.asarray(rec.signal, dtype=np.float64).ravel()
            win = int(round(1.0 * rec.fs))
            for kp in range(min(8, len(sig) // win)):
                all_x.append(extract_window_orders(sig[kp * win : (kp + 1) * win], float(rec.fs), float(rec.rpm), geom).astype(np.float16))
                all_m.append({
                    "dataset": "mfpt", "group": "G05_mfpt", "unit": "mfpt/rig",
                    "condition": str(rec.condition), "recording": str(rec.recording),
                    "label": int(rec.label), "half": 1 if (int(rec.label) == 0 and kp < 4) else 2,
                    "speed": float(rec.rpm) / 60.0, "load_n": 0.0, "position": "0",
                })
        pd.DataFrame(all_m).to_csv(mp, index=False)
        np.savez_compressed(npzp, X=np.stack(all_x, axis=0))
        print(f"  mfpt: built {len(all_m)} windows", flush=True)

    # XJTU-SY
    mp, npzp = WP37_CACHE / "xjtu_sy_meta.csv", WP37_CACHE / "xjtu_sy.npz"
    if not mp.exists() and (ROOT / "data" / "xjtu_sy").exists():
        geom = lookup("LDK UER204")
        fmap = {"inner": 1, "outer": 2, "ball": 3, "cage": 4}
        all_m, all_x = [], []
        for _, r in pdx.xjtu_bearings(ROOT / "data" / "xjtu_sy").iterrows():
            fl = str(r["failed"]).strip().lower()
            if fl not in fmap:
                continue
            arr = np.load(ROOT / r["path"], mmap_mode="r")
            n_tot = arr.shape[0]
            idx_h = np.linspace(0, max(11, int(0.15 * n_tot)) - 1, 25, dtype=int)
            idx_f = np.linspace(min(n_tot - 12, int(0.85 * n_tot)), n_tot - 1, 25, dtype=int)
            for ph, idxs, lbl in (("healthy", idx_h, 0), ("fault", idx_f, fmap[fl])):
                for kp, idx in enumerate(idxs):
                    all_x.append(extract_window_orders(np.asarray(arr[idx])[:25600], float(r["fs_hz"]), float(r["rpm"]), geom).astype(np.float16))
                    all_m.append({
                        "dataset": "xjtu_sy", "group": "G07_xjtu", "unit": str(r["bearing"]),
                        "condition": str(r["condition"]), "recording": f"{r['bearing']}_{ph}_{idx}",
                        "label": lbl, "half": 1 if (lbl == 0 and kp < 13) else 2,
                        "speed": float(r["rpm"]) / 60.0, "load_n": float(r["load_kN"]) * 1000.0, "position": "0",
                    })
        pd.DataFrame(all_m).to_csv(mp, index=False)
        np.savez_compressed(npzp, X=np.stack(all_x, axis=0))
        print(f"  xjtu_sy: built {len(all_m)} windows", flush=True)


def extract_shape54(z_mb: np.ndarray) -> np.ndarray:
    """Extend shape_44 with 10 modulation-index, harmonic-decay, and family-dominance features."""
    f44 = extract_features_v14(z_mb, "shape_44")
    snr = np.clip(z_mb[:, :, 24:], -3.0, 20.0)
    s = np.partition(snr, -2, axis=1)[:, -2, :] if snr.shape[1] >= 2 else snr[:, 0, :]
    s_pos = np.maximum(s, 0.0)

    ir_max, or_max, ba_max = f44[:, 8], f44[:, 9], f44[:, 10]
    ir_sb, or_sb, ba_sb = f44[:, 12], f44[:, 13], f44[:, 14]
    fam_sorted = np.sort(f44[:, 8:11], axis=1)

    extra10 = np.column_stack([
        ir_sb / (np.maximum(ir_max, 0.0) + 0.5),
        or_sb / (np.maximum(or_max, 0.0) + 0.5),
        ba_sb / (s_pos[:, 17] + 0.5),
        s_pos[:, 6] - s_pos[:, 5],
        s_pos[:, 1] - s_pos[:, 0],
        ir_max - or_max,
        ba_max - or_max,
        ba_max - ir_max,
        s_pos[:, 23],
        fam_sorted[:, -1] - fam_sorted[:, -2],
    ]).astype(np.float32)
    return np.hstack([f44, extra10]).astype(np.float32)


def load_bank_v37() -> pd.DataFrame:
    rows = []
    for mp in sorted(WP37_CACHE.glob("*_meta.csv")):
        ds = mp.name.replace("_meta.csv", "")
        npzp = WP37_CACHE / f"{ds}.npz"
        if not npzp.exists():
            continue
        df = pd.read_csv(mp)
        X_raw = np.load(npzp)["X"].astype(np.float64)
        active = [k for k in range(X_raw.shape[2]) if np.isfinite(X_raw[:, :, k, :]).any()]
        X = np.nan_to_num(X_raw[:, :, active, :], nan=0.0)
        wp_ds = PARITY_MAP.get(ds, ds)
        grp = df["group"].iloc[0]
        for u, d in df.groupby("unit"):
            h, f = d[d.label == 0], d[(d.label >= 1) & (d.label <= 4)]
            if h.empty or f.empty:
                continue
            R = reference_condition(wp_ds, h)
            h_ref = h[h.condition.isin(R) & (h.half == 1)]
            if len(h_ref) < 4:
                h_ref = h[h.condition.isin(R)]
            refR = _cap(h_ref.index.to_numpy(), 80, 0)
            for regime in ("SC", "CG"):
                for cond in sorted(set(d.condition)):
                    if regime == "CG" and cond in R and len(set(h.condition)) > 1:
                        continue
                    if regime == "SC":
                        hc = h[(h.condition == cond) & (h.half == 1)]
                        if len(hc) < 4:
                            hc = h[h.condition == cond]
                        ih = _cap(hc.index.to_numpy(), 80, 0)
                    else:
                        ih = refR
                    ifc = _cap(f[f.condition == cond].index.to_numpy(), 80, 0)
                    if len(ih) < 2 or len(ifc) == 0:
                        continue
                    xh = X[ih]
                    mu, sd = np.mean(xh, axis=0), np.maximum(np.std(xh, axis=0), 1e-4)
                    z_mb = center_bands(agg_channels((X[ifc] - mu[None]) / sd[None], "top2"))
                    z_h = center_bands(agg_channels((xh - mu[None]) / sd[None], "top2"))
                    rows.append({
                        "dataset": ds, "group": grp, "unit": u, "regime": regime,
                        "feats": extract_shape54(z_mb), "feats_h": extract_shape54(z_h),
                        "labels": f.loc[ifc, "label"].to_numpy(int),
                        "rec_ids": f.loc[ifc, "recording"].astype(str).to_numpy(),
                    })
    return pd.DataFrame(rows)


def run_logo_v37(bank: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, gate_rows = [], []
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
            keep = y_tr < 3
            X_tr, y_tr, g_tr = X_tr[keep], y_tr[keep], g_tr[keep]

            X_te = np.vstack(te["feats"].to_list())
            X_te_h = np.vstack(te["feats_h"].to_list())
            y_te = np.concatenate(te["labels"].to_list())
            rec_te = np.concatenate(te["rec_ids"].to_list())

            pair_pools = {
                c: [p for p in [np.where((y_tr == c) & (g_tr == sg))[0] for sg in np.unique(g_tr)] if len(p)]
                for c in range(3)
            }
            X_tr_t, y_tr_t = torch.from_numpy(X_tr).to(device), torch.from_numpy(y_tr).to(device)
            X_te_t, X_teh_t = torch.from_numpy(X_te).to(device), torch.from_numpy(X_te_h).to(device)

            p_mlp_l, p_tr_l = [], []
            for seed in range(5):
                torch.manual_seed(seed)
                srng = np.random.default_rng(seed)
                m = CosineMLP(X_tr.shape[1], n_cls=3).to(device)
                opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=2e-2)
                m.train()
                for _ in range(500):
                    b_idx = np.array([
                        p[srng.integers(len(p))]
                        for c in range(3)
                        for p in [pair_pools[c][srng.integers(len(pair_pools[c]))] for _ in range(16)]
                    ])
                    xb = X_tr_t[b_idx] * (0.8 + 0.4 * torch.rand(len(b_idx), 1, device=device)) + torch.randn_like(X_tr_t[b_idx]) * 0.08
                    yb = y_tr_t[b_idx]
                    opt.zero_grad()
                    lg, z = m(xb)
                    loss = F.cross_entropy(lg, yb, label_smoothing=0.05) + 0.3 * supcon_loss(z, yb, 0.1)
                    loss.backward()
                    opt.step()
                m.eval()
                with torch.no_grad():
                    lg_te, z_te = m(X_te_t)
                    p4 = np.zeros((len(X_te), 4)); p4[:, :3] = F.softmax(lg_te, dim=-1).cpu().numpy()
                    p_mlp_l.append(p4)
                    protos = []
                    for c in range(3):
                        c_idx = np.concatenate(pair_pools[c])
                        hi = torch.from_numpy(srng.integers(len(X_te_h), size=128)).to(device)
                        fi = torch.from_numpy(c_idx[srng.integers(len(c_idx), size=128)]).to(device)
                        sc = torch.empty((128, 1), device=device).uniform_(0.5, 1.5)
                        x_syn = X_teh_t[hi] + torch.clamp(X_tr_t[fi], min=0.0) * sc
                        protos.append(F.normalize(m.encode(x_syn).mean(0), dim=0))
                    P = torch.stack(protos, dim=0)
                    pt4 = np.zeros((len(X_te), 4)); pt4[:, :3] = F.softmax(12.0 * (z_te @ P.t()), dim=-1).cpu().numpy()
                    p_tr_l.append(pt4)

            p_mlp = np.mean(p_mlp_l, axis=0)
            p_tr = np.mean(p_tr_l, axis=0)
            p_ens = 0.5 * p_mlp + 0.5 * p_tr
            det = np.max(X_te[:, 8:12], axis=1) > 2.5

            for name, parr in (("cos_mlp", p_mlp), ("wp32c", p_tr), ("ens50", p_ens)):
                yp = np.argmax(parr, axis=1) + 1
                rows.append({"group": grp, "regime": regime, "method": f"{name}_win", **metrics_for(y_te, yp)})
                if det.sum() >= 10:
                    rows.append({"group": grp, "regime": regime, "method": f"{name}_det", **metrics_for(y_te[det], yp[det])})
                    rdf_det = pd.DataFrame({
                        "rec": rec_te[det], "y": y_te[det],
                        "p0": parr[det, 0], "p1": parr[det, 1], "p2": parr[det, 2], "p3": parr[det, 3],
                    })
                    gdet = rdf_det.groupby("rec").mean()
                    yp_rdet = np.argmax(gdet[["p0", "p1", "p2", "p3"]].to_numpy(), axis=1) + 1
                    rows.append({"group": grp, "regime": regime, "method": f"{name}_rec_det", **metrics_for(gdet["y"].to_numpy(int), yp_rdet)})

                    ps = np.sort(parr, axis=1)
                    cmask = det & ((ps[:, -1] - ps[:, -2]) >= 0.15)
                    if cmask.sum() >= 5:
                        rdf_c = pd.DataFrame({
                            "rec": rec_te[cmask], "y": y_te[cmask],
                            "p0": parr[cmask, 0], "p1": parr[cmask, 1], "p2": parr[cmask, 2], "p3": parr[cmask, 3],
                        })
                        gc = rdf_c.groupby("rec").mean()
                        yp_rc = np.argmax(gc[["p0", "p1", "p2", "p3"]].to_numpy(), axis=1) + 1
                        rows.append({"group": grp, "regime": regime, "method": f"{name}_rec_conf", **metrics_for(gc["y"].to_numpy(int), yp_rc)})

            psort = np.sort(p_ens, axis=1)
            margin = psort[:, -1] - psort[:, -2]
            yp = np.argmax(p_ens, axis=1) + 1
            for thr in (0.0, 0.15, 0.30, 0.45):
                mask = det & (margin >= thr)
                if mask.sum() >= 5:
                    gate_rows.append({
                        "regime": regime, "group": grp,
                        "margin_thr": thr, "cov_of_det": float(mask.sum() / max(det.sum(), 1)),
                        **metrics_for(y_te[mask], yp[mask]),
                    })
    return pd.DataFrame(rows), pd.DataFrame(gate_rows)


def main() -> None:
    build_wp37_caches()
    bank = load_bank_v37()
    res, gdf = run_logo_v37(bank)
    out_dir = ROOT / "outputs" / "p5" / "wp37_unified"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "logo_11grp_shape54.csv", index=False, float_format="%.4f")
    gdf.to_csv(out_dir / "logo_11grp_shape54_gating.csv", index=False, float_format="%.4f")

    print("\n=== WP37 shape_54 + Filtered Recording Aggregation ===")
    print(res[res["method"].isin(["cos_mlp_det", "wp32c_det", "ens50_det", "ens50_rec_det", "ens50_rec_conf"])].groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())

    print("\n=== WP37 Confidence Gating (ens50_det) ===")
    print(gdf.groupby(["regime", "margin_thr"])[["cov_of_det", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
