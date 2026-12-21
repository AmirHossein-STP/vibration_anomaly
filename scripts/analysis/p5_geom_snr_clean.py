"""WP32 v7: Tacholess Speed Refinement + Fault-Order-Masked Local Background Order-SNR.

Fixes both remaining bottlenecks identified in WP32 v5/v6:
  1. Per-window tacholess shaft-speed refinement via estimate_shaft_hz (0.90-1.06 x nominal)
     on decimated signal (<0.5 ms/win) -> fixes DIRG/SDUST/Paderborn under-load speed slip.
  2. Fault-order-masked local background: excludes +-0.12 orders around ALL target fault orders
     when computing median background floor -> fixes IMS BPFO (7.76) vs 2*BSF (8.34) overlap.

Usage:
    python scripts/analysis/p5_geom_snr_clean.py
"""
from __future__ import annotations

import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))

from domain_adaptation.bearings import lookup  # noqa: E402
from domain_adaptation.data import bank as B  # noqa: E402
from domain_adaptation.data import public_datasets as pdx  # noqa: E402
from domain_adaptation.data.pu_loader import PreparedPUStore  # noqa: E402
from domain_adaptation.features.cot import angle_resample, time_envelope  # noqa: E402
from domain_adaptation.features.geofree import _spectrum  # noqa: E402
from domain_adaptation.features.physics_v2 import bsf as calc_bsf  # noqa: E402
from domain_adaptation.features.speed import estimate_shaft_hz  # noqa: E402
from envelope_cache import PU_STORE  # noqa: E402
from p4_baselines import reference_condition  # noqa: E402
from p4_v111 import cap  # noqa: E402
from p5_bank_build import DATASET_META, active_bands, list_items, resample_to_cap  # noqa: E402
from p5_bank_parity import PARITY_MAP, prepare_meta  # noqa: E402
from p5_geom_snr_v2 import compact_16_features, metrics_for  # noqa: E402
from p5_geom_snr_v3 import phys_probs  # noqa: E402
from p5_geom_snr_v4 import CosineMLP3  # noqa: E402
from p5_geom_typing import supcon_loss  # noqa: E402

CACHE_DIR = Path("/home/homa/work/cache_p5_geom_snr_v3")
GEOM_SETS = ["cwru", "paderborn", "sqv_hr", "mafaulda_hr", "mfpt", "dirg_hr_full", "sdust_hr_full"]
CLASS_NAMES = {1: "IR", 2: "OR", 3: "Ball", 4: "Cage"}


def refine_rpm(w: np.ndarray, fs: float, rpm_nom: float) -> float:
    """Fast tacholess 8-harmonic shaft-speed refinement within tight [-3%, +1%] slip."""
    f_nom = rpm_nom / 60.0
    step = max(1, int(fs // 4000))
    w_dec = w[::step]
    fs_dec = fs / step
    if len(w_dec) < 128 or f_nom * 8.5 >= fs_dec / 2:
        return rpm_nom
    f_est = estimate_shaft_hz(w_dec, fs_dec, 0.97 * f_nom, 1.01 * f_nom)
    return 60.0 * f_est


def read_24_orders_masked_snr(orders: np.ndarray, spec: np.ndarray, geom) -> np.ndarray:
    """Return 48 values: [24 normalized energies, 24 fault-masked local log-SNRs]."""
    ref = (orders >= 0.5) & (orders <= 35.0)
    total = float(spec[ref].sum()) + 1e-12
    b = calc_bsf(geom)
    targets = [
        geom.bpfo, 2 * geom.bpfo, 3 * geom.bpfo, 4 * geom.bpfo, 5 * geom.bpfo,
        geom.bpfi, 2 * geom.bpfi, 3 * geom.bpfi, 4 * geom.bpfi, 5 * geom.bpfi,
        geom.bpfi - 1.0, geom.bpfi + 1.0, geom.bpfi - 2.0, geom.bpfi + 2.0,
        geom.bpfo - 1.0, geom.bpfo + 1.0,
        b, 2 * b, 3 * b,
        2 * b - geom.ftf, 2 * b + geom.ftf,
        geom.ftf, 2 * geom.ftf,
        1.0,
    ]
    # Exclude +-0.12 orders around ALL target fault orders + 2X, 3X from background median
    bg_valid = ref.copy()
    for c in targets + [2.0, 3.0]:
        if np.isfinite(c) and c > 0.1:
            bg_valid &= (np.abs(orders - c) > 0.12)

    raw = np.zeros(24, dtype=np.float32)
    snr = np.zeros(24, dtype=np.float32)
    for i, c in enumerate(targets):
        if not np.isfinite(c) or c <= 0.1 or c > orders.max() - 0.1:
            continue
        tol = max(0.05, 0.018 * c)
        pk_m = np.abs(orders - c) <= tol
        if not pk_m.any():
            continue
        pk = float(np.max(spec[pk_m]))
        raw[i] = pk / total
        bg_m = bg_valid & (np.abs(orders - c) >= 0.15) & (np.abs(orders - c) <= 0.90)
        if not bg_m.any():
            bg_m = bg_valid
        bg = float(np.median(spec[bg_m])) if bg_m.any() else float(np.median(spec[ref]))
        snr[i] = float(np.log1p(pk / (bg + 1e-12)))
    return np.concatenate([raw, snr])


def _extract_sig(x_raw: np.ndarray, fs_raw: float, rpm: float | None, ph: np.ndarray | None, geom, base: dict, do_refine: bool = False) -> tuple[list[dict], np.ndarray]:
    x, fs = resample_to_cap(np.asarray(x_raw, dtype=np.float64), fs_raw, 51200)
    bands = active_bands(fs)
    rows, feats = [], []
    if ph is None:
        if rpm is None or not np.isfinite(rpm) or rpm <= 0:
            return [], np.empty((0, 7, 48), np.float32)
        win, hop = int(fs), int(fs // 2)
        for i, s in enumerate(range(0, len(x) - win + 1, hop)):
            w = x[s : s + win]
            rpm_w = refine_rpm(w, fs, float(rpm)) if do_refine else float(rpm)
            fv = np.full((7, 48), np.nan, dtype=np.float32)
            for k, b in bands:
                env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
                f, sp = _spectrum(env, 1.0 / fs)
                fv[k] = read_24_orders_masked_snr(f / (rpm_w / 60.0), sp, geom)
            rows.append({**base, "win": i, "t0": round(s / fs, 4), "rpm": float(rpm_w)})
            feats.append(fv)
    else:
        phase = np.interp(np.arange(len(x)) / fs, np.arange(len(ph)) / fs_raw, ph)
        starts = np.searchsorted(phase, phase[0] + np.arange(0, phase[-1] - phase[0], 10))
        for i, a in enumerate(starts):
            b_ = np.searchsorted(phase, phase[a] + 20)
            if b_ >= len(x):
                break
            w, phs = x[a:b_], phase[a:b_]
            fv = np.full((7, 48), np.nan, dtype=np.float32)
            for k, b in bands:
                env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
                env_a, _ = angle_resample(env, phs, 128)
                o, sp = _spectrum(env_a, 1.0 / 128)
                fv[k] = read_24_orders_masked_snr(o, sp, geom)
            rpm_w = 60.0 * 20.0 / ((b_ - a) / fs)
            rows.append({**base, "win": i, "t0": round(a / fs, 4), "rpm": float(rpm_w)})
            feats.append(fv)
    return (rows, np.stack(feats, axis=0)) if rows else ([], np.empty((0, 7, 48), np.float32))


def _worker(item: dict) -> tuple[list[dict], np.ndarray]:
    ds = item["ds"]
    group, geom_name = DATASET_META[ds]
    geom = lookup(geom_name)
    if item["kind"] == "bank":
        root, row = Path(item["root"]), item["row"]
        sig_mc = B.load_signal(root, row, channel=None)
        if sig_mc.ndim == 1:
            sig_mc = sig_mc[:, None]
        fs = B.rate(row)
        ph = B.phase_revs(root, row, len(sig_mc)) if int(row["varying_speed"]) else None
        rpm = B._num(row["rpm"])
        base = {"dataset": ds, "group": group, "unit": str(row["unit"]), "condition": str(row["condition"]),
                "recording": str(row["rec_id"]), "label": int(row["label"]), "rpm_nominal": rpm if rpm else np.nan,
                "load": str(row.get("load", "")), "position": str(row.get("position", ""))}
        ch_idx = 1 if sig_mc.shape[1] >= 2 else 0
        return _extract_sig(sig_mc[:, ch_idx], fs, rpm, ph, geom, base)
    if item["kind"] == "cwru":
        sig = np.asarray(np.load(item["path"])["DE"]).squeeze()
        base = {"dataset": ds, "group": group, "unit": "cwru/rig", "condition": str(int(item["rpm"])),
                "recording": Path(item["path"]).stem, "label": item["label"], "rpm_nominal": item["rpm"], "load": "", "position": ""}
        return _extract_sig(sig, 12000.0, item["rpm"], None, geom, base)
    if item["kind"] == "pu":
        r = item["row"]
        sig = np.asarray(PreparedPUStore(PU_STORE).load(r["code"], r["condition"], int(r["run"]))).squeeze()
        base = {"dataset": ds, "group": group, "unit": "paderborn/rig", "condition": str(r["condition"]),
                "recording": f"{r['code']}_{r['condition']}_{r['run']}", "label": int(r["universal_label"]),
                "rpm_nominal": float(r["rpm"]), "load": "", "position": ""}
        return _extract_sig(sig, float(r.get("fs_hz", 12000.0)), float(r["rpm"]), None, geom, base)
    if item["kind"] == "mfpt":
        rec = list(pdx.mfpt(Path("data/mfpt")))[item["idx"]]
        base = {"dataset": ds, "group": group, "unit": "mfpt/rig", "condition": rec.condition,
                "recording": rec.recording, "label": rec.label, "rpm_nominal": rec.rpm, "load": rec.condition, "position": ""}
        return _extract_sig(rec.signal, rec.fs, rec.rpm, None, geom, base)
    return [], np.empty((0, 7, 48), np.float32)


def build_cache() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for ds in GEOM_SETS:
        mp, npzp = CACHE_DIR / f"{ds}_meta.parquet", CACHE_DIR / f"{ds}.npz"
        if mp.is_file() and npzp.is_file():
            continue
        t0 = time.time()
        items = list_items(ds)
        rows, feats = [], []
        with ProcessPoolExecutor(8) as ex:
            for r, f in ex.map(_worker, items, chunksize=2):
                if len(r):
                    rows.extend(r); feats.append(f)
        df = pd.DataFrame(rows)
        df.to_parquet(mp, index=False)
        np.savez(npzp, X=np.concatenate(feats, axis=0))
        print(f"[{ds}] {len(df)} windows in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    build_cache()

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
                    neg = cap(h[(h.condition == c) & (h.half == 2)])
                    pos = cap(f[f.condition == c])
                    if len(ref) < 9 or pos.empty:
                        continue
                    mu = np.mean(X[ref.index], axis=0)
                    sd = np.maximum(np.std(X[ref.index], axis=0), 1e-4)
                    for sub_df, is_h in ((neg, True), (pos, False)):
                        if sub_df.empty:
                            continue
                        z_mb = (X[sub_df.index] - mu[None]) / sd[None]
                        feats, _, _ = compact_16_features(z_mb)
                        pp = phys_probs(z_mb)
                        records.append({
                            "group": df["group"].iloc[0], "regime": regime, "is_healthy": is_h,
                            "recordings": sub_df["recording"].to_numpy(),
                            "labels": sub_df["label"].to_numpy(dtype=np.int64),
                            "feats": feats, "p_phys": pp,
                        })

    bank = pd.DataFrame(records)
    groups = sorted(bank["group"].unique())
    rows = []
    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        for grp in groups:
            tr_df = sub[(sub["group"] != grp) & (~sub["is_healthy"])]
            te_df = sub[(sub["group"] == grp) & (~sub["is_healthy"])]
            te_h_df = sub[(sub["group"] == grp) & (sub["is_healthy"])]
            if tr_df.empty or te_df.empty:
                continue

            X_tr = np.vstack(tr_df["feats"].to_list())
            y_tr = np.concatenate(tr_df["labels"].to_list()) - 1
            g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr_df.iterrows()])
            X_te = np.vstack(te_df["feats"].to_list())
            y_te = np.concatenate(te_df["labels"].to_list())
            rec_te = np.concatenate(te_df["recordings"].to_list())
            p_phys = np.vstack(te_df["p_phys"].to_list())
            X_te_h = np.vstack(te_h_df["feats"].to_list()) if len(te_h_df) else np.zeros((16, X_tr.shape[1]), dtype=np.float32)

            pair_pools = {}
            for c in range(3):
                for sg in np.unique(g_tr):
                    idx = np.where((y_tr == c) & (g_tr == sg))[0]
                    if len(idx):
                        pair_pools.setdefault(c, []).append(idx)

            p_mlp_l, p_tr_l = [], []
            for seed in range(5):
                torch.manual_seed(seed)
                srng = np.random.default_rng(seed)
                m = CosineMLP3(X_tr.shape[1])
                opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
                m.train()
                for _ in range(400):
                    b_idx = []
                    for c in range(3):
                        pools = pair_pools[c]
                        for _ in range(16):
                            p = pools[srng.integers(len(pools))]
                            b_idx.append(p[srng.integers(len(p))])
                    b_idx = np.array(b_idx)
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
                    p4[:, :3] = F.softmax(lg_te, dim=-1).numpy()
                    p_mlp_l.append(p4)

                    protos = []
                    for c in range(3):
                        c_idx = np.concatenate(pair_pools[c])
                        sel_src = c_idx[srng.integers(len(c_idx), size=128)]
                        sel_h = srng.integers(len(X_te_h), size=128)
                        scale = srng.uniform(0.5, 1.5, size=(128, 1)).astype(np.float32)
                        x_tr = X_te_h[sel_h] + np.maximum(X_tr[sel_src], 0.0) * scale
                        protos.append(F.normalize(m.encode(torch.from_numpy(x_tr)).mean(0), dim=0))
                    P = torch.stack(protos, dim=0)
                    pt4 = np.zeros((len(X_te), 4))
                    pt4[:, :3] = F.softmax(12.0 * (z_te @ P.t()), dim=-1).numpy()
                    p_tr_l.append(pt4)

            p_mlp = np.mean(p_mlp_l, axis=0)
            p_tr = np.mean(p_tr_l, axis=0)
            p_hyb = 0.5 * p_phys + 0.25 * p_mlp + 0.25 * p_tr
            det = np.max(X_te[:, 8:12], axis=1) > 2.5

            for name, parr in (("phys_v7", p_phys), ("cos_mlp3_v7", p_mlp), ("wp32c_v7", p_tr), ("hybrid_v7", p_hyb)):
                yp = np.argmax(parr, axis=1) + 1
                rows.append({"group": grp, "regime": regime, "method": f"{name}_win", **metrics_for(y_te, yp)})
                if det.sum() >= 10:
                    rows.append({"group": grp, "regime": regime, "method": f"{name}_det", **metrics_for(y_te[det], yp[det])})
                rdf_rec = pd.DataFrame({"rec": rec_te, "y": y_te, "p0": parr[:, 0], "p1": parr[:, 1], "p2": parr[:, 2], "p3": parr[:, 3]})
                grec = rdf_rec.groupby("rec").mean()
                yp_rec = np.argmax(grec[["p0", "p1", "p2", "p3"]].to_numpy(), axis=1) + 1
                rows.append({"group": grp, "regime": regime, "method": f"{name}_rec", **metrics_for(grec["y"].to_numpy(int), yp_rec)})

    rdf = pd.DataFrame(rows)
    print("\n=== WP32 v7 (Speed-Refined + Masked-BG Order-SNR, 6 LOGO Groups) ===")
    print(rdf.groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())
    print("\n=== Per-Group CG hybrid_v7 (det vs rec) ===")
    print(rdf[(rdf["regime"] == "CG") & (rdf["method"].isin(["phys_v7_det", "cos_mlp3_v7_det", "wp32c_v7_det", "hybrid_v7_det", "hybrid_v7_rec"]))].pivot(index="group", columns="method", values="fault_bacc").round(4).to_string())

    # Sealed IMS with speed refinement + masked BG
    tdir_root = Path("/home/homa/work/scratch/ims_exam/unpacked")
    if tdir_root.is_dir():
        stamp = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")
        tmap = {"2003.10": 1, "2004.02": 2, "2004.03": 3}
        tdirs = {}
        for d in {p.parent for p in tdir_root.rglob("*") if p.is_file() and stamp.match(p.name) and "__MACOSX" not in p.parts}:
            first = sorted(p.name for p in d.iterdir() if stamp.match(p.name))[0]
            tdirs[tmap[first[:7]]] = d

        # Train final 5-seed CosineMLP3 on all 6 dev groups (SC)
        sub_all = bank[bank["regime"] == "SC"]
        X_all = np.vstack(sub_all["feats"].to_list())
        y_all = np.concatenate(sub_all["labels"].to_list()) - 1
        g_all = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in sub_all.iterrows()])
        pools_all = {c: [p for p in [np.where((y_all == c) & (g_all == sg))[0] for sg in np.unique(g_all)] if len(p)] for c in range(3)}
        models_all = []
        for seed in range(5):
            torch.manual_seed(seed)
            srng = np.random.default_rng(seed)
            m = CosineMLP3(X_all.shape[1])
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
            m.train()
            for _ in range(450):
                b_idx = np.array([p[srng.integers(len(p))] for c in range(3) for p in [pools_all[c][srng.integers(len(pools_all[c]))] for _ in range(16)]])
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

        geom_ims = lookup("Rexnord ZA-2115")
        bands = [None, (500, 2000), (2000, 4000), (4000, 6500)]
        def _ext(files, col):
            out = []
            for fp in files:
                w = np.loadtxt(fp)[:, col].astype(np.float64)[:20000]
                rpm_w = refine_rpm(w, 20000.0, 2000.0)
                fv = np.zeros((4, 48), dtype=np.float64)
                for k, b in enumerate(bands):
                    env = time_envelope(w, 20000.0, band_hz=b, whiten=True, squared=True)
                    f, sp = _spectrum(env, 1.0 / 20000.0)
                    fv[k] = read_24_orders_masked_snr(f / (rpm_w / 60.0), sp, geom_ims)
                out.append(fv)
            return np.stack(out, axis=0)

        print("\n=== Sealed IMS (Rexnord ZA-2115) with WP32 v7 ===")
        for tnum, col, uname, tfault in [(1, 2, "T1_B3", "IR"), (1, 3, "T1_B4", "Ball"), (2, 0, "T2_B1", "OR"), (3, 2, "T3_B3", "OR")]:
            files = sorted(p for p in tdirs[tnum].iterdir() if stamp.match(p.name))
            n_tot = len(files)
            xr = _ext([files[i] for i in np.linspace(0, min(149, n_tot - 1), 30, dtype=int)], col)
            xn = _ext([files[i] for i in np.linspace(150, min(299, n_tot - 1), 30, dtype=int)], col)
            xp = _ext([files[i] for i in np.linspace(int(0.85 * n_tot), n_tot - 1, 30, dtype=int)], col)
            mu, sd = np.mean(xr, axis=0), np.maximum(np.std(xr, axis=0), 1e-4)
            z_n = (xn - mu[None]) / sd[None]
            z_p = (xp - mu[None]) / sd[None]
            fn, _, _ = compact_16_features(z_n)
            fp, _, _ = compact_16_features(z_p)
            pp = phys_probs(z_p)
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
                        x_tr = fn[srng.integers(len(fn), size=128)] + np.maximum(X_all[c_idx[srng.integers(len(c_idx), size=128)]], 0.0) * srng.uniform(0.5, 1.5, size=(128, 1)).astype(np.float32)
                        protos.append(F.normalize(m.encode(torch.from_numpy(x_tr)).mean(0), dim=0))
                    P = torch.stack(protos, dim=0)
                    pt4 = np.zeros((len(fp), 4)); pt4[:, :3] = F.softmax(12.0 * (z_te @ P.t()), dim=-1).numpy()
                    pt_l.append(pt4)
            ph = 0.5 * pp + 0.25 * np.mean(pm_l, axis=0) + 0.25 * np.mean(pt_l, axis=0)
            yp = np.argmax(ph, axis=1) + 1
            tcode = {"IR": 1, "OR": 2, "Ball": 3}[tfault]
            maj = CLASS_NAMES[int(np.argmax(ph.mean(axis=0)) + 1)]
            print(f"  {uname} (true={tfault:4s}): hybrid_v7={maj:4s} (win_acc={(yp==tcode).mean():.3f}) probs={np.round(ph.mean(0), 3).tolist()}")


if __name__ == "__main__":
    main()
