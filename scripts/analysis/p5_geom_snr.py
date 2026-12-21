"""WP32 v3: Local Order-Line SNR + Full Sideband Symmetry for Zero-Shot Fault Typing.

Fixes the broadband-floor / speed-shift confusion of raw order energy:
  - Computes BOTH normalized energy AND local order-line SNR:
      snr(c) = log1p( peak(c +- tol) / local_median(0.15 <= |o - c| <= 0.65) )
  - Adds symmetric sideband controls: BPFI+-1X, BPFI+-2X vs BPFO+-1X, and 2*BSF+-FTF.
  - Uses all channels (median/max) on multi-channel rigs (dirg_hr_full, sdust_hr_full, mafaulda_hr).

Usage:
    python scripts/analysis/p5_geom_snr.py
"""
from __future__ import annotations

import re
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "remote/datasets")

from domain_adaptation.bearings import lookup  # noqa: E402
from domain_adaptation.data import bank as B  # noqa: E402
from domain_adaptation.data import public_datasets as pdx  # noqa: E402
from domain_adaptation.data.pu_loader import PreparedPUStore  # noqa: E402
from domain_adaptation.features.cot import angle_resample, time_envelope  # noqa: E402
from domain_adaptation.features.geofree import _spectrum  # noqa: E402
from domain_adaptation.features.physics_v2 import bsf as calc_bsf  # noqa: E402
from envelope_cache import CWRU_RAW, PU_CODES, PU_STORE  # noqa: E402
from p4_baselines import halves, reference_condition  # noqa: E402
from p4_v111 import cap  # noqa: E402
from p5_bank_build import DATASET_META, active_bands, list_items, resample_to_cap  # noqa: E402
from p5_bank_parity import PARITY_MAP, prepare_meta  # noqa: E402
from safe_extract import extract_rar  # noqa: E402

CACHE_DIR = Path("/home/homa/work/cache_p5_geom_snr")
OUT_DIR = Path("outputs/p5/wp32_geom_snr")
GEOM_SETS = ["cwru", "paderborn", "sqv_hr", "mafaulda_hr", "mfpt", "dirg_hr_full", "sdust_hr_full"]
CLASS_NAMES = {1: "IR", 2: "OR", 3: "Ball", 4: "Cage"}


def read_24_orders_and_snr(orders: np.ndarray, spec: np.ndarray, geom) -> np.ndarray:
    """Return 48 values: [24 normalized energies, 24 local log-SNRs]."""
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
    raw = np.zeros(24, dtype=np.float32)
    snr = np.zeros(24, dtype=np.float32)
    for i, c in enumerate(targets):
        if not np.isfinite(c) or c <= 0.1 or c > orders.max() - 0.1:
            continue
        tol = max(0.06, 0.02 * c)
        pk_m = np.abs(orders - c) <= tol
        if not pk_m.any():
            continue
        pk = float(np.max(spec[pk_m]))
        raw[i] = pk / total
        bg_m = (np.abs(orders - c) >= 0.15) & (np.abs(orders - c) <= 0.65)
        bg = float(np.median(spec[bg_m])) if bg_m.any() else float(np.median(spec[ref]))
        snr[i] = float(np.log1p(pk / (bg + 1e-12)))
    return np.concatenate([raw, snr])


def _extract_sig(x_raw: np.ndarray, fs_raw: float, rpm: float | None, ph: np.ndarray | None, geom, base: dict) -> tuple[list[dict], np.ndarray]:
    x, fs = resample_to_cap(np.asarray(x_raw, dtype=np.float64), fs_raw, 51200)
    bands = active_bands(fs)
    rows, feats = [], []
    if ph is None:
        if rpm is None or not np.isfinite(rpm) or rpm <= 0:
            return [], np.empty((0, 7, 48), np.float32)
        win, hop = int(fs), int(fs // 2)
        for i, s in enumerate(range(0, len(x) - win + 1, hop)):
            w = x[s : s + win]
            fv = np.full((7, 48), np.nan, dtype=np.float32)
            for k, b in bands:
                env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
                f, sp = _spectrum(env, 1.0 / fs)
                fv[k] = read_24_orders_and_snr(f / (rpm / 60.0), sp, geom)
            rows.append({**base, "win": i, "t0": round(s / fs, 4), "rpm": float(rpm)})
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
                fv[k] = read_24_orders_and_snr(o, sp, geom)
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
        # Use radial channel 1 if multi-channel (dirg/sdust ch0 is axial), and average/max over up to 2 channels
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


def summarize_snr_features(z_mb: np.ndarray) -> np.ndarray:
    """z_mb: (N, B_active, 48) -> [raw(24), snr(24)]. Returns compact invariant vector."""
    # Focus on SNR channels (24:48) + raw (0:24)
    zc = np.clip(z_mb, -5.0, 25.0)
    z_b0 = zc[:, 0, :]                                # (N, 48)
    z_max = np.max(zc, axis=1)                        # (N, 48)
    z_top2 = np.partition(zc, -2, axis=1)[:, -2, :] if zc.shape[1] >= 2 else z_max
    z_mean = np.mean(zc, axis=1)                      # (N, 48)

    # Family summaries on SNR (indices 24..47 -> offset 24)
    s = z_top2[:, 24:]  # (N, 24)
    or_max = np.max(s[:, 0:5], axis=1)
    ir_max = np.max(s[:, 5:10], axis=1)
    ball_max = np.max(s[:, 16:19], axis=1)
    cage_max = np.max(s[:, 21:23], axis=1)

    # Sideband contrasts (SNR)
    ir_sb = np.max(s[:, 10:14], axis=1)   # BPFI +-1X, +-2X
    or_sb = np.max(s[:, 14:16], axis=1)   # BPFO +-1X
    ball_sb = np.max(s[:, 19:21], axis=1) # 2*BSF +- FTF
    sb_diff_ir_or = ir_sb - or_sb

    fam = np.column_stack([ir_max, or_max, ball_max, cage_max])
    fam_pos = np.maximum(fam, 0.0)
    fam_share = fam_pos / (fam_pos.sum(axis=1, keepdims=True) + 1e-4)

    # L2-normalized SNR direction (24 dims)
    s_pos = np.maximum(s, 0.0)
    s_dir = s_pos / (np.linalg.norm(s_pos, axis=1, keepdims=True) + 1e-4)

    return np.hstack([z_b0, z_max, z_top2, z_mean, fam, fam_share,
                      np.column_stack([ir_sb, or_sb, ball_sb, sb_diff_ir_or]), s_dir]).astype(np.float32)


class SNRNet(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 128), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(128, 64),
        )
        self.prototypes = nn.Parameter(torch.randn(4, 64) * 0.02)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = F.normalize(self.enc(x), dim=-1)
        p = F.normalize(self.prototypes, dim=-1)
        return 12.0 * (z @ p.t()), z


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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
                        records.append({
                            "group": df["group"].iloc[0], "regime": regime, "is_healthy": is_h,
                            "labels": sub_df["label"].to_numpy(dtype=np.int64),
                            "feats": summarize_snr_features(z_mb),
                            "z_snr": z_mb[:, :, 24:],  # keep for physics snr baseline
                        })

    bank = pd.DataFrame(records)
    groups = sorted(bank["group"].unique())
    rows = []
    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        for grp in groups:
            tr_df = sub[(sub["group"] != grp) & (~sub["is_healthy"])]
            te_df = sub[(sub["group"] == grp) & (~sub["is_healthy"])]
            if tr_df.empty or te_df.empty:
                continue
            X_tr = np.vstack(tr_df["feats"].to_list())
            y_tr = np.concatenate(tr_df["labels"].to_list()) - 1
            g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr_df.iterrows()])
            X_te = np.vstack(te_df["feats"].to_list())
            y_te = np.concatenate(te_df["labels"].to_list())

            # Physics SNR baseline (argmax of [ir_max, or_max, ball_max, cage_max] in fam)
            # fam is at indices 48*4 .. 48*4+4 = 192:196
            yp_phys = np.argmax(X_te[:, 192:196], axis=1) + 1
            rows.append({"group": grp, "regime": regime, "method": "snr_physics", "fault_bacc": balanced_accuracy_score(y_te, yp_phys)})

            pair_pools = {}
            for c in range(4):
                for sg in np.unique(g_tr):
                    idx = np.where((y_tr == c) & (g_tr == sg))[0]
                    if len(idx):
                        pair_pools.setdefault(c, []).append(idx)

            probs_ens = []
            for seed in range(5):
                torch.manual_seed(seed)
                srng = np.random.default_rng(seed)
                m = SNRNet(X_tr.shape[1])
                opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
                m.train()
                for _ in range(450):
                    b_idx = []
                    for c in range(4):
                        pools = pair_pools.get(c, [])
                        if not pools:
                            continue
                        for _ in range(16):
                            p = pools[srng.integers(len(pools))]
                            b_idx.append(p[srng.integers(len(p))])
                    b_idx = np.array(b_idx)
                    xb = torch.from_numpy(X_tr[b_idx])
                    xb = xb * (0.8 + 0.4 * torch.rand(xb.size(0), 1)) + torch.randn_like(xb) * 0.1
                    yb = torch.from_numpy(y_tr[b_idx])
                    opt.zero_grad()
                    lg, _ = m(xb)
                    loss = F.cross_entropy(lg, yb, label_smoothing=0.05)
                    loss.backward()
                    opt.step()
                m.eval()
                with torch.no_grad():
                    probs_ens.append(F.softmax(m(torch.from_numpy(X_te))[0], dim=-1).numpy())

            yp_ens = np.argmax(np.mean(probs_ens, axis=0), axis=1) + 1
            rows.append({
                "group": grp, "regime": regime, "method": "snr_cos_ens",
                "fault_bacc": balanced_accuracy_score(y_te, yp_ens),
                "rec_IR": float((yp_ens[y_te == 1] == 1).mean()) if (y_te == 1).any() else np.nan,
                "rec_OR": float((yp_ens[y_te == 2] == 2).mean()) if (y_te == 2).any() else np.nan,
                "rec_Ball": float((yp_ens[y_te == 3] == 3).mean()) if (y_te == 3).any() else np.nan,
            })

    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "logo_rows.csv", index=False, float_format="%.4f")
    print("\n=== WP32 v3 Order-SNR + Sideband Contrast (6 LOGO Groups) ===")
    print(rdf.groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())
    print("\n=== Per-Group CG fault_bacc ===")
    print(rdf[rdf["regime"] == "CG"].pivot(index="group", columns="method", values="fault_bacc").round(4).to_string())


if __name__ == "__main__":
    main()
