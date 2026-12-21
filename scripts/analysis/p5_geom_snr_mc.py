"""WP32 v10: Multi-Channel Consensus + 7-Group Masked-BG Order-SNR Zero-Shot Typing.

Adds:
  1. Saarland (NU206-E-XL-TVP2, 3ch, 23k windows) -> 7 LOGO groups.
  2. Multi-channel per-axis z-scoring + cross-channel consensus (median & 2nd-max)
     on dirg_hr_full (6ch), sdust_hr_full (6ch), saarland_hr_full (3ch), mafaulda_hr (2ch).
  3. Reuses /home/homa/work/cache_p5_geom_snr_v3 for single-channel sets (cwru, paderborn, sqv_hr, mfpt).

Usage:
    python scripts/analysis/p5_geom_snr_mc.py
"""
from __future__ import annotations

import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))

from domain_adaptation.bearings import lookup  # noqa: E402
from domain_adaptation.data import bank as B  # noqa: E402
from domain_adaptation.features.cot import time_envelope  # noqa: E402
from domain_adaptation.features.geofree import _spectrum  # noqa: E402
from p4_baselines import reference_condition  # noqa: E402
from p4_v111 import cap  # noqa: E402
from p5_bank_build import DATASET_META, active_bands, list_items, resample_to_cap  # noqa: E402
from p5_bank_parity import PARITY_MAP, prepare_meta  # noqa: E402
from p5_geom_snr_clean import read_24_orders_masked_snr  # noqa: E402
from p5_geom_snr_v2 import compact_16_features, metrics_for  # noqa: E402
from p5_geom_snr_v3 import phys_probs  # noqa: E402
from p5_geom_snr_v4 import CosineMLP3  # noqa: E402
from p5_geom_typing import supcon_loss  # noqa: E402

SC_CACHE = Path("/home/homa/work/cache_p5_geom_snr_v3")
MC_CACHE = Path("/home/homa/work/cache_p5_geom_snr_mc")
MC_SETS = ["dirg_hr_full", "sdust_hr_full", "mafaulda_hr", "saarland_hr_full"]
ALL_7_SETS = ["cwru", "paderborn", "sqv_hr", "mfpt"] + MC_SETS


def _mc_worker(item: dict) -> tuple[list[dict], np.ndarray]:
    ds = item["ds"]
    group, geom_name = DATASET_META[ds]
    geom = lookup(geom_name)
    root, row = Path(item["root"]), item["row"]
    sig_mc = B.load_signal(root, row, channel=None)
    if sig_mc.ndim == 1:
        sig_mc = sig_mc[:, None]
    fs_raw = B.rate(row)
    rpm = B._num(row["rpm"])
    if rpm is None or not np.isfinite(rpm) or rpm <= 0 or int(row["varying_speed"]):
        return [], np.empty((0, 1, 7, 48), np.float32)

    n_ch = min(sig_mc.shape[1], 6)
    base = {"dataset": ds, "group": group, "unit": str(row["unit"]), "condition": str(row["condition"]),
            "recording": str(row["rec_id"]), "label": int(row["label"]), "rpm_nominal": float(rpm),
            "load": str(row.get("load", "")), "position": str(row.get("position", ""))}

    # Cap windows per recording on saarland (60s -> 20 windows/rec)
    x0, fs = resample_to_cap(np.asarray(sig_mc[:, 0], dtype=np.float64), fs_raw, 51200)
    bands = active_bands(fs)
    win, hop = int(fs), int(fs // 2)
    starts = list(range(0, len(x0) - win + 1, hop))
    if ds == "saarland_hr_full" and len(starts) > 20:
        idx = np.linspace(0, len(starts) - 1, 20, dtype=int)
        starts = [starts[j] for j in idx]

    rows = [{**base, "win": i, "t0": round(s / fs, 4), "rpm": float(rpm)} for i, s in enumerate(starts)]
    if not rows:
        return [], np.empty((0, n_ch, 7, 48), np.float32)

    feats = np.full((len(starts), n_ch, 7, 48), np.nan, dtype=np.float32)
    for c in range(n_ch):
        xc = x0 if c == 0 else resample_to_cap(np.asarray(sig_mc[:, c], dtype=np.float64), fs_raw, 51200)[0]
        for i, s in enumerate(starts):
            w = xc[s : s + win]
            for k, b in bands:
                env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
                f, sp = _spectrum(env, 1.0 / fs)
                feats[i, c, k] = read_24_orders_masked_snr(f / (rpm / 60.0), sp, geom)
    return rows, feats


def build_mc_cache() -> None:
    MC_CACHE.mkdir(parents=True, exist_ok=True)
    for ds in MC_SETS:
        mp, npzp = MC_CACHE / f"{ds}_meta.parquet", MC_CACHE / f"{ds}.npz"
        if mp.is_file() and npzp.is_file():
            continue
        t0 = time.time()
        items = list_items(ds)
        rows, feats = [], []
        with ProcessPoolExecutor(8) as ex:
            for r, f in ex.map(_mc_worker, items, chunksize=2):
                if len(r):
                    rows.extend(r); feats.append(f)
        df = pd.DataFrame(rows)
        df.to_parquet(mp, index=False)
        np.savez(npzp, X=np.concatenate(feats, axis=0))
        print(f"[{ds} MC] {len(df)} windows, shape={feats[0].shape[1:]} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    build_mc_cache()

    records = []
    for ds in ALL_7_SETS:
        is_mc = ds in MC_SETS
        cdir = MC_CACHE if is_mc else SC_CACHE
        meta = pd.read_parquet(cdir / f"{ds}_meta.parquet")
        X_all = np.load(cdir / f"{ds}.npz")["X"]  # (N, C, 7, 48) if is_mc else (N, 7, 48)
        if not is_mc:
            X_all = X_all[:, None, :, :]  # (N, 1, 7, 48)
        active = [k for k in range(X_all.shape[2]) if np.isfinite(X_all[:, 0, k, :]).any()]
        X = np.nan_to_num(X_all[:, :, active, :], nan=0.0).astype(np.float64)  # (N, C, B, 48)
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
                    mu = np.mean(X[ref.index], axis=0)                      # (C, B, 48)
                    sd = np.maximum(np.std(X[ref.index], axis=0), 1e-4)    # (C, B, 48)
                    for sub_df, is_h in ((neg, True), (pos, False)):
                        if sub_df.empty:
                            continue
                        z_mc = (X[sub_df.index] - mu[None]) / sd[None]     # (N, C, B, 48)
                        # Cross-channel consensus: median across channels (or 2nd-max if C >= 3)
                        z_cons = np.median(z_mc, axis=1) if z_mc.shape[1] >= 2 else z_mc[:, 0]
                        feats, _, _ = compact_16_features(z_cons)
                        pp = phys_probs(z_cons)
                        records.append({
                            "group": df["group"].iloc[0], "regime": regime, "is_healthy": is_h,
                            "recordings": sub_df["recording"].to_numpy(),
                            "labels": sub_df["label"].to_numpy(dtype=np.int64),
                            "feats": feats, "p_phys": pp,
                        })

    bank = pd.DataFrame(records)
    groups = sorted(bank["group"].unique())
    print(f"Loaded {len(bank)} condition-blocks across {len(groups)} LOGO groups: {groups}", flush=True)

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
                    b_idx = np.array([p[srng.integers(len(p))] for c in range(3) for p in [pair_pools[c][srng.integers(len(pair_pools[c]))] for _ in range(16)]])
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
                    p4 = np.zeros((len(X_te), 4)); p4[:, :3] = F.softmax(lg_te, dim=-1).numpy()
                    p_mlp_l.append(p4)

                    protos = []
                    for c in range(3):
                        c_idx = np.concatenate(pair_pools[c])
                        x_tr = X_te_h[srng.integers(len(X_te_h), size=128)] + np.maximum(X_tr[c_idx[srng.integers(len(c_idx), size=128)]], 0.0) * srng.uniform(0.5, 1.5, size=(128, 1)).astype(np.float32)
                        protos.append(F.normalize(m.encode(torch.from_numpy(x_tr)).mean(0), dim=0))
                    P = torch.stack(protos, dim=0)
                    pt4 = np.zeros((len(X_te), 4)); pt4[:, :3] = F.softmax(12.0 * (z_te @ P.t()), dim=-1).numpy()
                    p_tr_l.append(pt4)

            p_mlp = np.mean(p_mlp_l, axis=0)
            p_tr = np.mean(p_tr_l, axis=0)
            p_hyb = 0.5 * p_phys + 0.25 * p_mlp + 0.25 * p_tr
            det = np.max(X_te[:, 8:12], axis=1) > 2.5

            for name, parr in (("phys_mc", p_phys), ("cos_mlp3_mc", p_mlp), ("wp32c_mc", p_tr), ("hybrid_mc", p_hyb)):
                yp = np.argmax(parr, axis=1) + 1
                rows.append({"group": grp, "regime": regime, "method": f"{name}_win", **metrics_for(y_te, yp)})
                if det.sum() >= 10:
                    rows.append({"group": grp, "regime": regime, "method": f"{name}_det", **metrics_for(y_te[det], yp[det])})
                rdf_rec = pd.DataFrame({"rec": rec_te, "y": y_te, "p0": parr[:, 0], "p1": parr[:, 1], "p2": parr[:, 2], "p3": parr[:, 3]})
                grec = rdf_rec.groupby("rec").mean()
                yp_rec = np.argmax(grec[["p0", "p1", "p2", "p3"]].to_numpy(), axis=1) + 1
                rows.append({"group": grp, "regime": regime, "method": f"{name}_rec", **metrics_for(grec["y"].to_numpy(int), yp_rec)})

    rdf = pd.DataFrame(rows)
    rdf.to_csv("outputs/p5/wp32_geom_snr/mc_7grp_rows.csv", index=False, float_format="%.4f")
    print("\n=== WP32 v10 Multi-Channel Consensus + 7 LOGO Groups ===")
    print(rdf.groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())
    print("\n=== Per-Group CG (det) ===")
    print(rdf[(rdf["regime"] == "CG") & (rdf["method"].isin(["phys_mc_det", "cos_mlp3_mc_det", "wp32c_mc_det", "hybrid_mc_det"]))].pivot(index="group", columns="method", values="fault_bacc").round(4).to_string())


if __name__ == "__main__":
    main()
