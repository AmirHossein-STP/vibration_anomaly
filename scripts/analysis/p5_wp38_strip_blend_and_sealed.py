"""WP38: StripNet (WP36 v2) + Shape44 (WP37) Blend + Filtered Rec Agg + Sealed IMS Exam.

Evaluates on the exact same 10-group (11-dataset) LOGO windows:
  - WP36 v2 (BandInvariantStripNet)
  - WP37 (shape_44 CosineMLP + target-adapted prototype)
  - Blend (0.5 * StripNet + 0.5 * Shape44)
with single-window (_det), recording (_rec_det), and confident recording (_rec_conf)
aggregation, plus Sealed IMS exam of StripNet + Shape44 + Blend.

Usage:
    python scripts/analysis/p5_wp38_strip_blend_and_sealed.py
"""
from __future__ import annotations

import re
import sys
import warnings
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
from domain_adaptation.models.strip_cnn import extract_4strips_window, normalize_strips
from domain_adaptation.zero_shot_typer import ZeroShotFaultTyper
from p4_baselines import reference_condition
from p5_bank_parity import PARITY_MAP
from p5_geom_9grp_4cls import CosineMLP
from p5_geom_ball_fix import extract_features_v14
from p5_geom_cg_push import _cap, agg_channels, center_bands, metrics_for
from p5_geom_snr_v4 import supcon_loss
from p5_wp36_strip_v2 import BandInvariantStripNet, collapse_active_bands, strip_shape_features

STRIP_CACHE = Path("/home/homa/work/cache_p5_wp36_strips")
S44_CACHE = Path("/home/homa/work/cache_p5_wp37")


def load_aligned_bank() -> pd.DataFrame:
    rows = []
    for mp in sorted(STRIP_CACHE.glob("*_meta.csv")):
        ds = mp.name.replace("_meta.csv", "")
        mp_s44 = S44_CACHE / f"{ds}_meta.csv"
        npz_s44 = S44_CACHE / f"{ds}.npz"
        npz_str = STRIP_CACHE / f"{ds}.npz"
        if not mp_s44.exists() or not npz_s44.exists() or not npz_str.exists():
            continue
        df_str = pd.read_csv(mp)
        df_s44 = pd.read_csv(mp_s44)
        key_cols = ["unit", "condition", "recording", "half", "label"]
        df_str["_occ"] = df_str.groupby(key_cols).cumcount()
        df_s44["_occ"] = df_s44.groupby(key_cols).cumcount()
        df_s44["_s44_idx"] = np.arange(len(df_s44))
        df_str["_str_idx"] = np.arange(len(df_str))
        merged = df_str.merge(df_s44[key_cols + ["_occ", "_s44_idx"]], on=key_cols + ["_occ"], how="inner")

        X_s44_raw = np.load(npz_s44)["X"].astype(np.float64)
        active = [k for k in range(X_s44_raw.shape[2]) if np.isfinite(X_s44_raw[:, :, k, :]).any()]
        X_s44 = np.nan_to_num(X_s44_raw[:, :, active, :], nan=0.0)

        st_npz = np.load(npz_str)
        S_raw = st_npz["X"].astype(np.float32)
        bmask = st_npz["band_mask"].astype(np.float32)

        wp_ds = PARITY_MAP.get(ds, ds)
        grp = merged["group"].iloc[0]
        for u, d in merged.groupby("unit"):
            h, f = d[d.label == 0], d[(d.label >= 1) & (d.label <= 4)]
            if h.empty or f.empty:
                continue
            R = reference_condition(wp_ds, h)
            h_ref = h[h.condition.isin(R) & (h.half == 1)]
            if len(h_ref) < 4:
                h_ref = h[h.condition.isin(R)]
            refR_pos = _cap(h_ref.index.to_numpy(), 80, 0)
            for regime in ("SC", "CG"):
                for cond in sorted(set(d.condition)):
                    if regime == "CG" and cond in R and len(set(h.condition)) > 1:
                        continue
                    if regime == "SC":
                        hc = h[(h.condition == cond) & (h.half == 1)]
                        if len(hc) < 4:
                            hc = h[h.condition == cond]
                        ih_pos = _cap(hc.index.to_numpy(), 80, 0)
                    else:
                        ih_pos = refR_pos
                    ifc_pos = _cap(f[f.condition == cond].index.to_numpy(), 80, 0)
                    if len(ih_pos) < 2 or len(ifc_pos) == 0:
                        continue
                    ih_s44 = merged.loc[ih_pos, "_s44_idx"].to_numpy()
                    ifc_s44 = merged.loc[ifc_pos, "_s44_idx"].to_numpy()
                    ih_str = merged.loc[ih_pos, "_str_idx"].to_numpy()
                    ifc_str = merged.loc[ifc_pos, "_str_idx"].to_numpy()

                    xh = X_s44[ih_s44]
                    mu, sd = np.mean(xh, axis=0), np.maximum(np.std(xh, axis=0), 1e-4)
                    z_mb = center_bands(agg_channels((X_s44[ifc_s44] - mu[None]) / sd[None], "top2"))
                    z_h = center_bands(agg_channels((xh - mu[None]) / sd[None], "top2"))

                    sf_n = normalize_strips(S_raw[ih_str], S_raw[ifc_str], bmask)
                    sh_n = normalize_strips(S_raw[ih_str], S_raw[ih_str], bmask)
                    s1_f = collapse_active_bands(sf_n, bmask)
                    s1_h = collapse_active_bands(sh_n, bmask)
                    sh36_f, det_sc = strip_shape_features(s1_f)
                    sh36_h, _ = strip_shape_features(s1_h)

                    rows.append({
                        "dataset": ds, "group": grp, "unit": u, "regime": regime,
                        "s1_f": s1_f, "s1_h": s1_h,
                        "sh36_f": sh36_f, "sh36_h": sh36_h,
                        "det": det_sc,
                        "s44_f": extract_features_v14(z_mb, "shape_44"),
                        "s44_h": extract_features_v14(z_h, "shape_44"),
                        "labels": merged.loc[ifc_pos, "label"].to_numpy(int),
                        "rec_ids": (merged.loc[ifc_pos, "unit"].astype(str) + "|" + merged.loc[ifc_pos, "recording"].astype(str)).to_numpy(),
                    })
    return pd.DataFrame(rows)


def eval_probs(rows: list, grp: str, regime: str, name: str, parr: np.ndarray, y_te: np.ndarray, det: np.ndarray, rec_ids: np.ndarray) -> None:
    yp = np.argmax(parr, axis=1) + 1
    rows.append({"group": grp, "regime": regime, "method": f"{name}_win", **metrics_for(y_te, yp)})
    if det.sum() >= 10:
        rows.append({"group": grp, "regime": regime, "method": f"{name}_det", **metrics_for(y_te[det], yp[det])})
    psort = np.sort(parr, axis=1)
    margin = psort[:, -1] - psort[:, -2]
    for mode, mask_fn in (("rec_det", lambda idx: idx[det[idx]]), ("rec_conf", lambda idx: idx[det[idx] & (margin[idx] >= 0.15)])):
        ry, ryp = [], []
        for rid in np.unique(rec_ids):
            idx = np.where(rec_ids == rid)[0]
            sub = mask_fn(idx)
            if len(sub) == 0:
                sub = idx[det[idx]] if det[idx].any() else idx
            ry.append(int(np.bincount(y_te[idx]).argmax()))
            ryp.append(int(np.argmax(parr[sub].mean(axis=0)) + 1))
        rows.append({"group": grp, "regime": regime, "method": f"{name}_{mode}", **metrics_for(np.array(ry), np.array(ryp))})


def train_strip_ensemble(
    X_tr: np.ndarray, S_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray,
    X_te: np.ndarray, S_te: np.ndarray, X_teh: np.ndarray, S_teh: np.ndarray,
    device: torch.device, n_cls: int = 3, n_seeds: int = 5,
) -> np.ndarray:
    pair_pools = {c: [p for p in [np.where((y_tr == c) & (g_tr == sg))[0] for sg in np.unique(g_tr)] if len(p)] for c in range(n_cls)}
    present_c = [c for c in range(n_cls) if len(pair_pools[c]) > 0]
    X_tr_t, S_tr_t, y_tr_t = torch.from_numpy(X_tr).to(device), torch.from_numpy(S_tr).to(device), torch.from_numpy(y_tr).to(device)
    X_te_t, S_te_t = torch.from_numpy(X_te).to(device), torch.from_numpy(S_te).to(device)
    X_teh_t, S_teh_t = torch.from_numpy(X_teh).to(device), torch.from_numpy(S_teh).to(device)

    p_cos_l, p_adp_l = [], []
    for seed in range(n_seeds):
        torch.manual_seed(seed)
        srng = np.random.default_rng(seed)
        net = BandInvariantStripNet(shape_dim=S_tr.shape[1], dim=64, n_cls=n_cls).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=2e-2)
        net.train()
        for _ in range(350):
            b_idx = np.array([p[srng.integers(len(p))] for c in present_c for p in [pair_pools[c][srng.integers(len(pair_pools[c]))] for _ in range(14)]])
            xb = X_tr_t[b_idx] * torch.empty((len(b_idx), 1, 1, 1, 1), device=device).uniform_(0.7, 1.3) + torch.randn_like(X_tr_t[b_idx]) * 0.08
            sb = S_tr_t[b_idx] * torch.empty((len(b_idx), 1), device=device).uniform_(0.8, 1.2) + torch.randn_like(S_tr_t[b_idx]) * 0.06
            yb = y_tr_t[b_idx]
            opt.zero_grad()
            cos_lg, ml_lg, z = net(xb, sb)
            y_oh = F.one_hot(yb, num_classes=n_cls).float()
            loss = F.cross_entropy(cos_lg, yb, label_smoothing=0.05) + 0.3 * supcon_loss(z, yb, 0.1) + 0.5 * F.binary_cross_entropy_with_logits(ml_lg, y_oh)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            cos_te, _, z_te = net(X_te_t, S_te_t)
            p_cos_l.append(F.softmax(cos_te, dim=-1).cpu().numpy())
            protos = []
            for c in range(n_cls):
                c_idx = np.concatenate(pair_pools[c])
                hi = torch.from_numpy(srng.integers(len(X_teh), size=128)).to(device)
                fi = torch.from_numpy(c_idx[srng.integers(len(c_idx), size=128)]).to(device)
                sc = torch.empty((128, 1, 1, 1, 1), device=device).uniform_(0.5, 1.5)
                x_syn = X_teh_t[hi] + torch.clamp(X_tr_t[fi], min=0.0) * sc
                s_syn = S_teh_t[hi] + torch.clamp(S_tr_t[fi], min=0.0) * sc.view(128, 1)
                protos.append(F.normalize(net.encode(x_syn, s_syn).mean(0), dim=0))
            P = torch.stack(protos, dim=0)
            p_adp_l.append(F.softmax(12.0 * (z_te @ P.t()), dim=-1).cpu().numpy())
    return 0.5 * np.mean(p_cos_l, axis=0) + 0.5 * np.mean(p_adp_l, axis=0)


def train_s44_ensemble(
    X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray,
    X_te: np.ndarray, X_teh: np.ndarray,
    device: torch.device, n_cls: int = 3, n_seeds: int = 5,
) -> np.ndarray:
    pair_pools = {c: [p for p in [np.where((y_tr == c) & (g_tr == sg))[0] for sg in np.unique(g_tr)] if len(p)] for c in range(n_cls)}
    present_c = [c for c in range(n_cls) if len(pair_pools[c]) > 0]
    X_tr_t, y_tr_t = torch.from_numpy(X_tr).float().to(device), torch.from_numpy(y_tr).to(device)
    X_te_t = torch.from_numpy(X_te).float().to(device)
    X_teh_t = torch.from_numpy(X_teh).float().to(device)

    p_cos_l, p_adp_l = [], []
    for seed in range(n_seeds):
        torch.manual_seed(seed)
        srng = np.random.default_rng(seed)
        net = CosineMLP(X_tr.shape[1], n_cls=n_cls).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-2)
        net.train()
        for _ in range(400):
            b_idx = np.array([p[srng.integers(len(p))] for c in present_c for p in [pair_pools[c][srng.integers(len(pair_pools[c]))] for _ in range(16)]])
            xb = X_tr_t[b_idx] * torch.empty((len(b_idx), 1), device=device).uniform_(0.7, 1.3) + torch.randn_like(X_tr_t[b_idx]) * 0.08
            yb = y_tr_t[b_idx]
            opt.zero_grad()
            lg, z = net(xb)
            loss = F.cross_entropy(lg, yb, label_smoothing=0.05) + 0.3 * supcon_loss(z, yb, 0.1)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lg_te, z_te = net(X_te_t)
            p_cos_l.append(F.softmax(lg_te, dim=-1).cpu().numpy())
            protos = []
            for c in range(n_cls):
                c_idx = np.concatenate(pair_pools[c])
                hi = torch.from_numpy(srng.integers(len(X_teh), size=128)).to(device)
                fi = torch.from_numpy(c_idx[srng.integers(len(c_idx), size=128)]).to(device)
                sc = torch.empty((128, 1), device=device).uniform_(0.5, 1.5)
                x_syn = X_teh_t[hi] + torch.clamp(X_tr_t[fi], min=0.0) * sc
                protos.append(F.normalize(net.encode(x_syn).mean(0), dim=0))
            P = torch.stack(protos, dim=0)
            p_adp_l.append(F.softmax(12.0 * (z_te @ P.t()), dim=-1).cpu().numpy())
    return 0.5 * np.mean(p_cos_l, axis=0) + 0.5 * np.mean(p_adp_l, axis=0)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = load_aligned_bank()
    rows, gate_rows = [], []

    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        for grp in sorted(sub["group"].unique()):
            if regime == "CG" and grp == "G12_saarland":
                continue
            tr, te = sub[sub["group"] != grp], sub[sub["group"] == grp]
            y_tr_all = np.concatenate(tr["labels"].to_list()) - 1
            keep = y_tr_all < 3
            y_tr = y_tr_all[keep]
            g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr.iterrows()])[keep]

            S1_tr = np.concatenate(tr["s1_f"].to_list(), axis=0)[keep]
            SH36_tr = np.concatenate(tr["sh36_f"].to_list(), axis=0)[keep]
            S44_tr = np.concatenate(tr["s44_f"].to_list(), axis=0)[keep]

            S1_te = np.concatenate(te["s1_f"].to_list(), axis=0)
            S1_teh = np.concatenate(te["s1_h"].to_list(), axis=0)
            SH36_te = np.concatenate(te["sh36_f"].to_list(), axis=0)
            SH36_teh = np.concatenate(te["sh36_h"].to_list(), axis=0)
            S44_te = np.concatenate(te["s44_f"].to_list(), axis=0)
            S44_teh = np.concatenate(te["s44_h"].to_list(), axis=0)

            y_te = np.concatenate(te["labels"].to_list())
            rec_ids = np.concatenate(te["rec_ids"].to_list())
            det = np.concatenate(te["det"].to_list()) > 2.5

            p_strip = train_strip_ensemble(S1_tr, SH36_tr, y_tr, g_tr, S1_te, SH36_te, S1_teh, SH36_teh, device)
            p_s44 = train_s44_ensemble(S44_tr, y_tr, g_tr, S44_te, S44_teh, device)
            p_blend = 0.5 * p_strip + 0.5 * p_s44

            for name, parr in (("strip_v2", p_strip), ("s44_ens", p_s44), ("blend_v21", p_blend)):
                eval_probs(rows, grp, regime, name, parr, y_te, det, rec_ids)

            psort = np.sort(p_blend, axis=1)
            margin = psort[:, -1] - psort[:, -2]
            yp = np.argmax(p_blend, axis=1) + 1
            for thr in (0.0, 0.15, 0.30, 0.45):
                mask = det & (margin >= thr)
                if mask.sum() >= 5:
                    gate_rows.append({"regime": regime, "group": grp, "margin_thr": thr, "cov_of_det": float(mask.sum() / max(det.sum(), 1)), **metrics_for(y_te[mask], yp[mask])})

    out_dir = ROOT / "outputs" / "p5" / "wp38_blend"
    out_dir.mkdir(parents=True, exist_ok=True)
    rdf = pd.DataFrame(rows)
    rdf.to_csv(out_dir / "logo_11grp_blend.csv", index=False, float_format="%.4f")
    gdf = pd.DataFrame(gate_rows)
    gdf.to_csv(out_dir / "logo_11grp_blend_gating.csv", index=False, float_format="%.4f")

    print("\n=== WP38: StripNet vs Shape44 vs Blend (11-Group LOGO) ===")
    m_show = ["strip_v2_det", "s44_ens_det", "blend_v21_det", "strip_v2_rec_conf", "s44_ens_rec_conf", "blend_v21_rec_conf"]
    print(rdf[rdf["method"].isin(m_show)].groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())
    print("\n=== WP38 Blend Margin Gating (blend_v21_det) ===")
    print(gdf.groupby(["regime", "margin_thr"])[["cov_of_det", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())

    # Sealed IMS exam of StripNet vs Shape44 vs Blend (trained on all 10 source groups)
    sc = bank[bank["regime"] == "SC"]
    y_all = np.concatenate(sc["labels"].to_list()) - 1
    keep = y_all < 3
    y_all = y_all[keep]
    g_all = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in sc.iterrows()])[keep]
    S1_all = np.concatenate(sc["s1_f"].to_list(), axis=0)[keep]
    SH36_all = np.concatenate(sc["sh36_f"].to_list(), axis=0)[keep]
    typer = ZeroShotFaultTyper(device=str(device)).fit(S44_CACHE)

    ims_scratch = Path("/home/homa/work/scratch/ims_exam")
    stamp = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")
    tmap = {"2003.10": 1, "2004.02": 2, "2004.03": 3}
    tdirs = {}
    for d in {p.parent for p in (ims_scratch / "unpacked").rglob("*") if p.is_file() and stamp.match(p.name) and "__MACOSX" not in p.parts}:
        first = sorted(p.name for p in d.iterdir() if stamp.match(p.name))[0]
        tdirs[tmap[first[:7]]] = d

    geom_ims = lookup("Rexnord ZA-2115")
    cases = [(1, [4, 5], "T1_B3", "IR"), (1, [6, 7], "T1_B4", "Ball"), (2, [0], "T2_B1", "OR"), (3, [2], "T3_B3", "OR")]
    ims_rows = []
    print("\n=== WP38 Sealed IMS Exam (StripNet vs Shape44 vs Blend) ===")
    for tnum, cols, uname, tfault in cases:
        files = sorted(p for p in tdirs[tnum].iterdir() if stamp.match(p.name))
        n_tot = len(files)
        def _load(idxs):
            return [np.loadtxt(files[i], dtype=np.float64)[:20000, cols] for i in idxs]
        xr = _load(np.linspace(0, min(149, n_tot - 1), 25, dtype=int))
        xp = _load(np.linspace(int(0.88 * n_tot), n_tot - 1, 25, dtype=int))

        # Shape44 probs from ZeroShotFaultTyper
        res_s44 = typer.predict_unit(xr, xp, 20000.0, 2000.0, geom_ims)
        p_s44 = res_s44.probs

        # StripNet probs
        sr_list = [extract_4strips_window(w, 20000.0, 2000.0, geom_ims) for w in xr]
        sp_list = [extract_4strips_window(w, 20000.0, 2000.0, geom_ims) for w in xp]
        Sr = np.stack([x[0] for x in sr_list], axis=0)
        Sp = np.stack([x[0] for x in sp_list], axis=0)
        bmask = sr_list[0][1]
        sp_n = normalize_strips(Sr, Sp, bmask)
        sr_n = normalize_strips(Sr, Sr, bmask)
        s1_p, s1_r = collapse_active_bands(sp_n, bmask), collapse_active_bands(sr_n, bmask)
        sh36_p, _ = strip_shape_features(s1_p)
        sh36_r, _ = strip_shape_features(s1_r)
        p_strip = train_strip_ensemble(S1_all, SH36_all, y_all, g_all, s1_p, sh36_p, s1_r, sh36_r, device)
        p_blend = 0.5 * p_strip + 0.5 * p_s44

        lbls = ["IR", "OR", "Ball"]
        tcode = {"IR": 0, "OR": 1, "Ball": 2}[tfault]
        rec_s44 = lbls[int(np.argmax(p_s44.mean(0)))]
        rec_str = lbls[int(np.argmax(p_strip.mean(0)))]
        rec_bld = lbls[int(np.argmax(p_blend.mean(0)))]
        acc_str = float((np.argmax(p_strip, 1) == tcode).mean())
        acc_bld = float((np.argmax(p_blend, 1) == tcode).mean())
        print(f"  IMS {uname} (true={tfault:4s}): s44={rec_s44:4s} | strip={rec_str:4s} ({acc_str:.2f}) | blend={rec_bld:4s} ({acc_bld:.2f})")
        ims_rows.append({"case": uname, "true": tfault, "s44_pred": rec_s44, "strip_pred": rec_str, "strip_win_acc": acc_str, "blend_pred": rec_bld, "blend_win_acc": acc_bld})
    pd.DataFrame(ims_rows).to_csv(out_dir / "sealed_ims_blend.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
