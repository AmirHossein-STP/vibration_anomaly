"""WP36 (Step 2 & 3): Geometry-Aligned 4-Strip CNN + Cross-Strip Attention on 11-Group LOGO.

1. Builds /home/homa/work/cache_p5_wp36_strips/<ds>.{npz,parquet} (float16) across all 11 groups.
2. Trains StripCrossAttnNet on RTX 3090 GPU with:
   - Coherent band-EQ randomization
   - Condition-Gap support sampling
   - SupCon + Cosine Prototype + Multi-label Sigmoid (Step 3: Cage & combined faults)
   - Target-Adapted Prototypes at test time
3. Benchmarks 11-group LOGO (SC & CG, ungated & margin-gated) against WP32 v17.

Usage:
    python scripts/analysis/p5_wp36_strip_cnn.py --build-only
    python scripts/analysis/p5_wp36_strip_cnn.py --train-only
    python scripts/analysis/p5_wp36_strip_cnn.py
"""
from __future__ import annotations

import argparse
import json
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
from domain_adaptation.data.pu_loader import PreparedPUStore
from domain_adaptation.models.strip_cnn import (
    StripCrossAttnNet,
    extract_4strips_window,
    normalize_strips,
)
from envelope_cache import CWRU_RAW, PU_CODES, PU_STORE
from p4_baselines import reference_condition
from p5_bank_parity import PARITY_MAP, prepare_meta
from p5_geom_cg_push import _cap, metrics_for
from p5_geom_snr_v4 import supcon_loss

STRIP_CACHE = Path("/home/homa/work/cache_p5_wp36_strips")

HR_SPECS = {
    "dirg_hr_full": ("G10_dirg", "DIRG B1 roller"),
    "sdust_hr_full": ("G15_sdust", "SDUST 6205"),
    "mafaulda_hr": ("G03_spectraquest", "MAFAULDA ABVT"),
    "sqv_hr": ("G03_spectraquest", "NSK 6203ZZ"),
    "saarland_hr_full": ("G12_saarland", "NU206-E-XL-TVP2 (Saarland)"),
    "nln_emp": ("G17_nln_emp", "SKF 6308/6309 (NLN)"),
    "jnu_hr": ("G16_jnu", "JNU NU205"),
}


def _extract_hr_worker(args: tuple) -> tuple[list[dict], np.ndarray, np.ndarray]:
    ds, grp, geom_name, row = args
    geom = lookup(geom_name)
    rpm = float(row["rpm"])
    if ds == "jnu_hr":
        rpm *= 1.013
    fs = float(row["fs"])
    sig = np.load(ROOT / "data" / ds / "sig" / f"{row['rec_id']}.npy")
    if sig.ndim == 1:
        sig = sig[:, None]
    win = int(round(1.0 * fs))
    n_win = min(4, max(1, sig.shape[0] // win))
    step = max(win, (sig.shape[0] - win) // max(1, n_win - 1)) if n_win > 1 else win
    starts = [i * step for i in range(n_win) if i * step + win <= sig.shape[0]]

    rows, xs = [], []
    bmask = None
    for k_pos, s0 in enumerate(starts):
        st, bm = extract_4strips_window(sig[s0 : s0 + win], fs, rpm, geom)
        bmask = bm
        xs.append(st.astype(np.float16))
        rows.append({
            "dataset": ds, "group": grp, "unit": str(row.get("unit", f"{ds}/rig")),
            "condition": str(row["condition"]), "recording": str(row["rec_id"]),
            "label": int(row["label"]),
            "half": 1 if (int(row["label"]) == 0 and k_pos < max(1, len(starts) // 2)) else 2,
            "speed": rpm / 60.0, "load_n": 1000.0, "position": str(row.get("position", "0")),
        })
    if not xs:
        return [], np.empty((0,), dtype=np.float16), np.zeros(6, dtype=np.float32)
    return rows, np.stack(xs, axis=0), bmask


def build_hr_cache(ds: str) -> None:
    mp, npzp = STRIP_CACHE / f"{ds}_meta.csv", STRIP_CACHE / f"{ds}.npz"
    if mp.exists() and npzp.exists():
        print(f"  {ds}: cached")
        return
    grp, geom_name = HR_SPECS[ds]
    df = pd.read_csv(ROOT / "data" / ds / "records.csv")
    df = df[df["label"].isin([0, 1, 2, 3, 4])].copy()
    if ds == "nln_emp":
        df = df[df["label"].isin([0, 1, 2, 3])].copy()
    if "varying_speed" in df.columns:
        df = df[df["varying_speed"].fillna(0) == 0].copy()
    df = df[df["rpm"].notna() & (df["rpm"] > 0)].copy()

    kept = []
    for (_, cond, lbl), g in df.groupby(["unit" if "unit" in df.columns else "dataset", "condition", "label"]):
        kept.append(g.iloc[:20])
    if not kept:
        print(f"  {ds}: skipped (no matching rows)")
        return
    df_sub = pd.concat(kept, ignore_index=True)

    all_m, all_x = [], []
    bmask = np.zeros(6, dtype=np.float32)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for m, x, bm in ex.map(_extract_hr_worker, [(ds, grp, geom_name, r) for r in df_sub.to_dict("records")]):
            if m:
                all_m.extend(m)
                all_x.append(x)
                bmask = bm
    mdf = pd.DataFrame(all_m)
    X = np.concatenate(all_x, axis=0)
    mdf.to_csv(mp, index=False)
    np.savez_compressed(npzp, X=X, band_mask=bmask)
    print(f"  {ds}: built {X.shape}, labels={mdf['label'].value_counts().to_dict()}")


def build_all_caches() -> None:
    STRIP_CACHE.mkdir(parents=True, exist_ok=True)
    for ds in HR_SPECS:
        if (ROOT / "data" / ds / "records.csv").exists():
            build_hr_cache(ds)

    # UPM_a + UPM_c (G18_upm, FAG 22205E1KC3, 2s windows at 40kHz)
    mp, npzp = STRIP_CACHE / "upm_ac_hr_meta.csv", STRIP_CACHE / "upm_ac_hr.npz"
    if not mp.exists() and (ROOT / "data" / "upm_a_hr").exists():
        geom = lookup("FAG 22205E1KC3")
        all_m, all_x, bm = [], [], np.zeros(6, dtype=np.float32)
        for ds_name in ("upm_a_hr", "upm_c_hr"):
            df_u = pd.read_csv(ROOT / "data" / ds_name / "records.csv")
            for _, r in df_u[df_u["label"].isin([0, 1, 2, 3])].iterrows():
                sig = np.load(ROOT / "data" / ds_name / "sig" / f"{r['rec_id']}.npy").ravel().astype(np.float64)
                fs, rpm = float(r["fs"]), float(r["rpm"])
                win = int(round(2.0 * fs))
                step = max(win, (len(sig) - win) // 9)
                for kp, s0 in enumerate(list(range(0, max(1, len(sig) - win + 1), step))[:10]):
                    st, bm = extract_4strips_window(sig[s0 : s0 + win], fs, rpm, geom)
                    all_x.append(st.astype(np.float16))
                    all_m.append({
                        "dataset": "upm_ac_hr", "group": "G18_upm", "unit": "upm/rig",
                        "condition": str(r["condition"]), "recording": str(r["rec_id"]),
                        "label": int(r["label"]), "half": 1 if (int(r["label"]) == 0 and kp < 5) else 2,
                        "speed": rpm / 60.0, "load_n": 1400.0 if ds_name == "upm_a_hr" else 3920.0,
                        "position": str(r.get("position", "1")),
                    })
        pd.DataFrame(all_m).to_csv(mp, index=False)
        np.savez_compressed(npzp, X=np.stack(all_x, axis=0), band_mask=bm)
        print(f"  upm_ac_hr: built {len(all_x)} windows")

    # CWRU (G01_cwru, SKF 6205-2RS JEM)
    mp, npzp = STRIP_CACHE / "cwru_meta.csv", STRIP_CACHE / "cwru.npz"
    if not mp.exists() and Path(CWRU_RAW).exists():
        geom = lookup("SKF 6205-2RS JEM")
        all_m, all_x, bm = [], [], np.zeros(6, dtype=np.float32)
        for p in sorted(Path(CWRU_RAW).glob("*.npz")):
            stem = p.stem
            lbl_s = stem.split("_")[0]
            lbl = 0 if "Normal" in stem else (1 if lbl_s == "IR" else (2 if lbl_s == "OR" else 3))
            rpm_tok = [t for t in stem.split("_") if t.endswith("rpm")]
            rpm = float(rpm_tok[0].replace("rpm", "")) if rpm_tok else 1797.0
            d = np.load(p)
            sig = d[d.files[0]].ravel().astype(np.float64)
            win = 12000
            for kp in range(min(8, len(sig) // win)):
                st, bm = extract_4strips_window(sig[kp * win : (kp + 1) * win], 12000.0, rpm, geom)
                all_x.append(st.astype(np.float16))
                all_m.append({
                    "dataset": "cwru", "group": "G01_cwru", "unit": "cwru/DE",
                    "condition": f"{int(rpm)}rpm", "recording": stem,
                    "label": lbl, "half": 1 if (lbl == 0 and kp < 4) else 2,
                    "speed": rpm / 60.0, "load_n": 0.0, "position": "0",
                })
        pd.DataFrame(all_m).to_csv(mp, index=False)
        np.savez_compressed(npzp, X=np.stack(all_x, axis=0), band_mask=bm)
        print(f"  cwru: built {len(all_x)} windows")

    # Paderborn (G02_paderborn, 6203)
    mp, npzp = STRIP_CACHE / "paderborn_meta.csv", STRIP_CACHE / "paderborn.npz"
    if not mp.exists() and Path(PU_STORE).exists():
        geom = lookup("6203 (Paderborn KAt)")
        store = PreparedPUStore(PU_STORE)
        cat = store.catalog(PU_CODES)
        # Cap runs per (code, condition) to 3 for compact cache
        cat_sub = cat.groupby(["code", "condition"], as_index=False).head(3)
        all_m, all_x, bm = [], [], np.zeros(6, dtype=np.float32)
        for _, r in cat_sub.iterrows():
            lbl = int(r["universal_label"])
            sig = np.asarray(store.load(r["code"], r["condition"], int(r["run"]))).squeeze().astype(np.float64)
            win = 12000
            for kp in range(min(4, len(sig) // win)):
                st, bm = extract_4strips_window(sig[kp * win : (kp + 1) * win], 12000.0, float(r["rpm"]), geom)
                all_x.append(st.astype(np.float16))
                all_m.append({
                    "dataset": "paderborn", "group": "G02_paderborn", "unit": str(r["code"]),
                    "condition": str(r["condition"]), "recording": f"{r['code']}_{r['condition']}_{r['run']}",
                    "label": lbl, "half": 1 if (lbl == 0 and kp < 2) else 2,
                    "speed": float(r["rpm"]) / 60.0, "load_n": 0.0, "position": "0",
                })
        pd.DataFrame(all_m).to_csv(mp, index=False)
        np.savez_compressed(npzp, X=np.stack(all_x, axis=0), band_mask=bm)
        print(f"  paderborn: built {len(all_x)} windows")

    # MFPT (G05_mfpt)
    mp, npzp = STRIP_CACHE / "mfpt_meta.csv", STRIP_CACHE / "mfpt.npz"
    if not mp.exists() and (ROOT / "data" / "mfpt").exists():
        geom = lookup("MFPT test bearing")
        all_m, all_x, bm = [], [], np.zeros(6, dtype=np.float32)
        for rec in pdx.mfpt(ROOT / "data" / "mfpt"):
            sig = np.asarray(rec.signal, dtype=np.float64).ravel()
            win = int(round(1.0 * rec.fs))
            for kp in range(min(6, len(sig) // win)):
                st, bm = extract_4strips_window(sig[kp * win : (kp + 1) * win], float(rec.fs), float(rec.rpm), geom)
                all_x.append(st.astype(np.float16))
                all_m.append({
                    "dataset": "mfpt", "group": "G05_mfpt", "unit": "mfpt/rig",
                    "condition": str(rec.condition), "recording": str(rec.recording),
                    "label": int(rec.label), "half": 1 if (int(rec.label) == 0 and kp < 3) else 2,
                    "speed": float(rec.rpm) / 60.0, "load_n": 0.0, "position": "0",
                })
        pd.DataFrame(all_m).to_csv(mp, index=False)
        np.savez_compressed(npzp, X=np.stack(all_x, axis=0), band_mask=bm)
        print(f"  mfpt: built {len(all_x)} windows")

    # XJTU-SY (2ch RTF)
    mp, npzp = STRIP_CACHE / "xjtu_sy_meta.csv", STRIP_CACHE / "xjtu_sy.npz"
    if not mp.exists() and (ROOT / "data" / "xjtu_sy").exists():
        df = pdx.xjtu_bearings(ROOT / "data" / "xjtu_sy")
        geom = lookup("LDK UER204")
        fmap = {"inner": 1, "outer": 2, "ball": 3, "cage": 4}
        all_m, all_x, bm = [], [], np.zeros(6, dtype=np.float32)
        for _, r in df.iterrows():
            fl = str(r["failed"]).strip().lower()
            if fl not in fmap:
                continue
            arr = np.load(ROOT / r["path"], mmap_mode="r")
            n_tot = arr.shape[0]
            idx_h = np.linspace(0, max(11, int(0.15 * n_tot)) - 1, 20, dtype=int)
            idx_f = np.linspace(min(n_tot - 12, int(0.85 * n_tot)), n_tot - 1, 20, dtype=int)
            for ph, idxs, lbl in (("healthy", idx_h, 0), ("fault", idx_f, fmap[fl])):
                for kp, idx in enumerate(idxs):
                    st, bm = extract_4strips_window(np.asarray(arr[idx])[:25600], float(r["fs_hz"]), float(r["rpm"]), geom)
                    all_x.append(st.astype(np.float16))
                    all_m.append({
                        "dataset": "xjtu_sy", "group": "G07_xjtu", "unit": str(r["bearing"]),
                        "condition": str(r["condition"]), "recording": f"{r['bearing']}_{ph}_{idx}",
                        "label": lbl, "half": 1 if (lbl == 0 and kp < 10) else 2,
                        "speed": float(r["rpm"]) / 60.0, "load_n": float(r["load_kN"]) * 1000.0, "position": "0",
                    })
        pd.DataFrame(all_m).to_csv(mp, index=False)
        np.savez_compressed(npzp, X=np.stack(all_x, axis=0), band_mask=bm)
        print(f"  xjtu_sy: built {len(all_x)} windows")


def load_strip_bank() -> pd.DataFrame:
    rows = []
    for mp in sorted(STRIP_CACHE.glob("*_meta.csv")):
        ds = mp.name.replace("_meta.csv", "")
        npzp = STRIP_CACHE / f"{ds}.npz"
        if not npzp.exists():
            continue
        df = pd.read_csv(mp)
        dat = np.load(npzp)
        X = dat["X"].astype(np.float32)
        bmask = dat["band_mask"].astype(np.float32)
        wp_ds = PARITY_MAP.get(ds, ds)
        grp = df["group"].iloc[0]
        for u, d in df.groupby("unit"):
            h, f = d[d.label == 0], d[(d.label >= 1) & (d.label <= 4)]
            if h.empty or f.empty:
                continue
            R = reference_condition(wp_ds, h)
            h_ref_pool = h[h.condition.isin(R) & (h.half == 1)]
            if len(h_ref_pool) < 4:
                h_ref_pool = h[h.condition.isin(R)]
            refR = _cap(h_ref_pool.index.to_numpy(), 40, 0)
            for regime in ("SC", "CG"):
                for cond in sorted(set(d.condition)):
                    if regime == "CG" and cond in R and len(set(h.condition)) > 1:
                        continue
                    if regime == "SC":
                        hc = h[(h.condition == cond) & (h.half == 1)]
                        if len(hc) < 4:
                            hc = h[h.condition == cond]
                        ih = _cap(hc.index.to_numpy(), 40, 0)
                    else:
                        ih = refR
                    ifc = _cap(f[f.condition == cond].index.to_numpy(), 40, 0)
                    if len(ih) < 2 or len(ifc) == 0:
                        continue
                    xh = X[ih]
                    z_h = normalize_strips(xh, xh, bmask, ch_mode="top2")
                    z_f = normalize_strips(xh, X[ifc], bmask, ch_mode="top2")
                    rows.append({
                        "dataset": ds, "group": grp, "unit": u, "regime": regime,
                        "strips": z_f, "strips_h": z_h, "bmask": bmask,
                        "labels": f.loc[ifc, "label"].to_numpy(int),
                        "rec_ids": f.loc[ifc, "recording"].astype(str).to_numpy(),
                    })
    return pd.DataFrame(rows)


def train_and_eval_logo(bank: pd.DataFrame, n_cls: int = 3) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training StripCrossAttnNet (n_cls={n_cls}) on {device}...")
    rows = []
    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        for grp in sorted(sub["group"].unique()):
            if regime == "CG" and grp == "G12_saarland":
                continue
            tr = sub[sub["group"] != grp]
            te = sub[sub["group"] == grp]

            X_tr = np.concatenate(tr["strips"].to_list(), axis=0)
            M_tr = np.concatenate([np.repeat(r["bmask"][None], len(r["labels"]), axis=0) for _, r in tr.iterrows()], axis=0)
            y_tr = np.concatenate(tr["labels"].to_list()) - 1
            g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr.iterrows()])
            if n_cls == 3:
                keep = y_tr < 3
                X_tr, M_tr, y_tr, g_tr = X_tr[keep], M_tr[keep], y_tr[keep], g_tr[keep]

            X_te = np.concatenate(te["strips"].to_list(), axis=0)
            M_te = np.concatenate([np.repeat(r["bmask"][None], len(r["labels"]), axis=0) for _, r in te.iterrows()], axis=0)
            X_te_h = np.concatenate(te["strips_h"].to_list(), axis=0)
            M_te_h = np.concatenate([np.repeat(r["bmask"][None], len(r["strips_h"]), axis=0) for _, r in te.iterrows()], axis=0)
            y_te = np.concatenate(te["labels"].to_list())

            pair_pools = {
                c: [p for p in [np.where((y_tr == c) & (g_tr == sg))[0] for sg in np.unique(g_tr)] if len(p)]
                for c in range(n_cls)
            }
            present_c = [c for c in range(n_cls) if len(pair_pools[c]) > 0]

            X_tr_t = torch.from_numpy(X_tr).to(device)
            M_tr_t = torch.from_numpy(M_tr).to(device)
            y_tr_t = torch.from_numpy(y_tr).to(device)
            X_te_t = torch.from_numpy(X_te).to(device)
            M_te_t = torch.from_numpy(M_te).to(device)
            X_teh_t = torch.from_numpy(X_te_h).to(device)
            M_teh_t = torch.from_numpy(M_te_h).to(device)

            p_cos_l, p_adp_l = [], []
            for seed in range(3):
                torch.manual_seed(seed)
                srng = np.random.default_rng(seed)
                net = StripCrossAttnNet(in_bands=6, dim=64, n_cls=n_cls).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
                net.train()
                for _ in range(350):
                    b_idx = np.array([
                        p[srng.integers(len(p))]
                        for c in present_c
                        for p in [pair_pools[c][srng.integers(len(pair_pools[c]))] for _ in range(12)]
                    ])
                    xb = X_tr_t[b_idx]
                    mb = M_tr_t[b_idx]
                    yb = y_tr_t[b_idx]
                    # Coherent band-EQ randomization + mild Gaussian jitter
                    eq = torch.exp(torch.empty((xb.size(0), 1, 6, 1, 1), device=device).uniform_(-0.4, 0.4))
                    xb = xb * eq + torch.randn_like(xb) * 0.08

                    opt.zero_grad()
                    cos_lg, ml_lg, z = net(xb, mb)
                    loss_ce = F.cross_entropy(cos_lg, yb, label_smoothing=0.05)
                    loss_sc = supcon_loss(z, yb, 0.1)
                    y_oh = F.one_hot(yb, num_classes=n_cls).float()
                    loss_ml = F.binary_cross_entropy_with_logits(ml_lg, y_oh)
                    loss = loss_ce + 0.3 * loss_sc + 0.5 * loss_ml
                    loss.backward()
                    opt.step()

                net.eval()
                with torch.no_grad():
                    cos_te, _, z_te = net(X_te_t, M_te_t)
                    p4 = np.zeros((len(X_te), 4))
                    p4[:, :n_cls] = F.softmax(cos_te, dim=-1).cpu().numpy()
                    p_cos_l.append(p4)

                    # Target-Adapted Prototypes
                    protos = []
                    for c in range(n_cls):
                        if c in present_c:
                            c_idx = np.concatenate(pair_pools[c])
                            hi = torch.from_numpy(srng.integers(len(X_te_h), size=96)).to(device)
                            fi = torch.from_numpy(c_idx[srng.integers(len(c_idx), size=96)]).to(device)
                            sc = torch.empty((96, 1, 1, 1, 1), device=device).uniform_(0.5, 1.5)
                            x_syn = X_teh_t[hi] + torch.clamp(X_tr_t[fi], min=0.0) * sc
                            m_syn = M_teh_t[hi]
                            protos.append(F.normalize(net.encode(x_syn, m_syn).mean(0), dim=0))
                        else:
                            protos.append(torch.zeros(64, device=device))
                    P = torch.stack(protos, dim=0)
                    pt4 = np.zeros((len(X_te), 4))
                    pt4[:, :n_cls] = F.softmax(12.0 * (z_te @ P.t()), dim=-1).cpu().numpy()
                    p_adp_l.append(pt4)

            p_cos = np.mean(p_cos_l, axis=0)
            p_adp = np.mean(p_adp_l, axis=0)
            p_ens = 0.5 * p_cos + 0.5 * p_adp
            det = np.amax(X_te[:, :, :, :, 10:23], axis=(1, 2, 3, 4)) > 2.5

            for name, parr in (("strip_cos", p_cos), ("strip_adp", p_adp), ("strip_ens50", p_ens)):
                yp = np.argmax(parr, axis=1) + 1
                rows.append({"group": grp, "regime": regime, "method": f"{name}_win", **metrics_for(y_te, yp)})
                if det.sum() >= 10:
                    rows.append({"group": grp, "regime": regime, "method": f"{name}_det", **metrics_for(y_te[det], yp[det])})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--n-cls", type=int, default=3)
    args = ap.parse_args()

    if not args.train_only:
        build_all_caches()
    if not args.build_only:
        bank = load_strip_bank()
        res = train_and_eval_logo(bank, n_cls=args.n_cls)
        out_dir = ROOT / "outputs" / "p5" / "wp36_strip_cnn"
        out_dir.mkdir(parents=True, exist_ok=True)
        res.to_csv(out_dir / f"logo_strip_{args.n_cls}cls.csv", index=False, float_format="%.4f")
        print(f"\n=== WP36 StripCrossAttnNet ({args.n_cls}-Class LOGO) ===")
        print(res[res["method"].isin(["strip_cos_det", "strip_adp_det", "strip_ens50_det"])].groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
