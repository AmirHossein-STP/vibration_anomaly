"""Phase 2 (WP39): BandInvariantStripNet(shape_44) + Confidence-Weighted Routing + Sealed IMS.

Tests:
  1. StripNet upgraded with shape_44 (instead of shape_36) on 11-group LOGO (SC & CG)
  2. Shape44 (CosineMLP + target-adapted prototype)
  3. Max-margin routing & margin-weighted blend (zero-leakage per-window confidence routing)
  4. Sealed IMS exam of StripNet(shape_44) vs Shape44 vs Routed

Usage:
    python scripts/analysis/p5_wp39_phase2_strip44_routing.py
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from domain_adaptation.bearings import lookup
from domain_adaptation.models.strip_cnn import extract_4strips_window, normalize_strips
from domain_adaptation.zero_shot_typer import ZeroShotFaultTyper, extract_window_orders
from p5_geom_cg_push import metrics_for
from p5_wp36_strip_v2 import collapse_active_bands
from p5_wp38_strip_blend_and_sealed import (
    S44_CACHE,
    eval_probs,
    load_aligned_bank,
    train_s44_ensemble,
    train_strip_ensemble,
)


def margin_route(p_a: np.ndarray, p_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (max_margin_routed_probs, margin_weighted_probs)."""
    sa = np.sort(p_a, axis=1)
    sb = np.sort(p_b, axis=1)
    ma = (sa[:, -1] - sa[:, -2])[:, None]
    mb = (sb[:, -1] - sb[:, -2])[:, None]
    p_max = np.where(ma >= mb, p_a, p_b)
    wa = np.maximum(ma, 0.05)
    wb = np.maximum(mb, 0.05)
    p_wt = (wa * p_a + wb * p_b) / (wa + wb)
    return p_max, p_wt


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
            S44_tr = np.concatenate(tr["s44_f"].to_list(), axis=0)[keep]

            S1_te = np.concatenate(te["s1_f"].to_list(), axis=0)
            S1_teh = np.concatenate(te["s1_h"].to_list(), axis=0)
            S44_te = np.concatenate(te["s44_f"].to_list(), axis=0)
            S44_teh = np.concatenate(te["s44_h"].to_list(), axis=0)

            y_te = np.concatenate(te["labels"].to_list())
            rec_ids = np.concatenate(te["rec_ids"].to_list())
            det = np.concatenate(te["det"].to_list()) > 2.5

            p_str44 = train_strip_ensemble(S1_tr, S44_tr, y_tr, g_tr, S1_te, S44_te, S1_teh, S44_teh, device)
            p_s44 = train_s44_ensemble(S44_tr, y_tr, g_tr, S44_te, S44_teh, device)
            p_max, p_wt = margin_route(p_str44, p_s44)

            for name, parr in (("strip44", p_str44), ("s44_ens", p_s44), ("route_max", p_max), ("route_wt", p_wt)):
                eval_probs(rows, grp, regime, name, parr, y_te, det, rec_ids)

            psort = np.sort(p_wt, axis=1)
            margin = psort[:, -1] - psort[:, -2]
            yp = np.argmax(p_wt, axis=1) + 1
            for thr in (0.0, 0.15, 0.30, 0.45):
                mask = det & (margin >= thr)
                if mask.sum() >= 5:
                    gate_rows.append({
                        "regime": regime, "group": grp, "margin_thr": thr,
                        "cov_of_det": float(mask.sum() / max(det.sum(), 1)),
                        **metrics_for(y_te[mask], yp[mask]),
                    })

    out_dir = ROOT / "outputs" / "p5" / "wp39_phase2"
    out_dir.mkdir(parents=True, exist_ok=True)
    rdf = pd.DataFrame(rows)
    rdf.to_csv(out_dir / "logo_11grp_strip44_routing.csv", index=False, float_format="%.4f")
    gdf = pd.DataFrame(gate_rows)
    gdf.to_csv(out_dir / "logo_11grp_strip44_gating.csv", index=False, float_format="%.4f")

    print("\n=== Phase 2 (WP39): StripNet(shape44) vs Shape44 vs Margin Routing (11-Group LOGO) ===")
    m_show = [
        "strip44_det", "s44_ens_det", "route_max_det", "route_wt_det",
        "strip44_rec_conf", "s44_ens_rec_conf", "route_max_rec_conf", "route_wt_rec_conf",
    ]
    print(rdf[rdf["method"].isin(m_show)].groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())
    print("\n=== Phase 2 Margin Gating (route_wt_det) ===")
    print(gdf.groupby(["regime", "margin_thr"])[["cov_of_det", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())

    # Sealed IMS exam
    sc = bank[bank["regime"] == "SC"]
    y_raw = np.concatenate(sc["labels"].to_list())
    keep = (y_raw >= 1) & (y_raw <= 3)
    y_all = y_raw[keep] - 1
    g_all = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in sc.iterrows()])[keep]
    S1_all = np.concatenate(sc["s1_f"].to_list(), axis=0)[keep]
    S44_all = np.concatenate(sc["s44_f"].to_list(), axis=0)[keep]
    typer = ZeroShotFaultTyper(in_dim=44, n_seeds=5).fit(S44_all, y_raw[keep], g_all, epochs=500)

    ims_scratch = Path("/home/homa/work/scratch/ims_exam")
    stamp = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")
    tmap = {"2003.10": 1, "2004.02": 2, "2004.03": 3}
    tdirs = {}
    for d in {p.parent for p in (ims_scratch / "unpacked").rglob("*") if p.is_file() and stamp.match(p.name) and "__MACOSX" not in p.parts}:
        first = sorted(p.name for p in d.iterdir() if stamp.match(p.name))[0]
        tdirs[tmap[first[:7]]] = d

    geom_ims = lookup("Rexnord ZA-2115")
    cases = [(1, [4, 5], "T1_B3", "IR"), (1, [6, 7], "T1_B4", "Ball"), (2, [0], "T2_B1", "OR"), (3, [2], "T3_B3", "OR")]
    lbls = ["IR", "OR", "Ball"]
    ims_rows = []
    print("\n=== Phase 2 Sealed IMS Exam ===")
    for tnum, cols, uname, tfault in cases:
        files = sorted(p for p in tdirs[tnum].iterdir() if stamp.match(p.name))
        n_tot = len(files)
        def _load(idxs):
            return [np.loadtxt(files[i], dtype=np.float64)[:20000, cols] for i in idxs]
        xr = _load(np.linspace(0, min(149, n_tot - 1), 25, dtype=int))
        xp = _load(np.linspace(int(0.88 * n_tot), n_tot - 1, 25, dtype=int))

        rh_ord = np.stack([extract_window_orders(w, 20000.0, 2000.0, geom_ims) for w in xr], axis=0)
        rp_ord = np.stack([extract_window_orders(w, 20000.0, 2000.0, geom_ims) for w in xp], axis=0)
        res_s44 = typer.predict(rh_ord, rp_ord)
        p_s44 = res_s44.probs

        from domain_adaptation.zero_shot_typer import build_shape44_features
        mu_o, sd_o = rh_ord.mean(0), np.maximum(rh_ord.std(0), 1e-4)
        s44_p, _ = build_shape44_features((rp_ord - mu_o[None]) / sd_o[None])
        s44_r, _ = build_shape44_features((rh_ord - mu_o[None]) / sd_o[None])

        sr_list = [extract_4strips_window(w, 20000.0, 2000.0, geom_ims) for w in xr]
        sp_list = [extract_4strips_window(w, 20000.0, 2000.0, geom_ims) for w in xp]
        Sr = np.stack([x[0] for x in sr_list], axis=0)
        Sp = np.stack([x[0] for x in sp_list], axis=0)
        bmask = sr_list[0][1]
        s1_p = collapse_active_bands(normalize_strips(Sr, Sp, bmask), bmask)
        s1_r = collapse_active_bands(normalize_strips(Sr, Sr, bmask), bmask)

        p_str44 = train_strip_ensemble(S1_all, S44_all, y_all, g_all, s1_p, s44_p, s1_r, s44_r, device)
        p_max, p_wt = margin_route(p_str44, p_s44)

        tcode = {"IR": 0, "OR": 1, "Ball": 2}[tfault]
        dm = res_s44.det_mask if res_s44.det_mask.any() else np.ones(len(xp), dtype=bool)
        def _pred(p):
            return lbls[int(np.argmax(p[dm].mean(0)))], float((np.argmax(p[dm], 1) == tcode).mean())
        ps, as44 = _pred(p_s44)
        pstr, astr = _pred(p_str44)
        pmx, amx = _pred(p_max)
        pwt, awt = _pred(p_wt)
        print(f"  IMS {uname} (true={tfault:4s}, det={int(dm.sum())}/25): s44={ps:4s}({as44:.2f}) | str44={pstr:4s}({astr:.2f}) | max={pmx:4s}({amx:.2f}) | wt={pwt:4s}({awt:.2f})")
        ims_rows.append({"case": uname, "true": tfault, "n_det": int(dm.sum()), "s44": ps, "s44_acc": as44, "str44": pstr, "str44_acc": astr, "route_max": pmx, "max_acc": amx, "route_wt": pwt, "wt_acc": awt})

    pd.DataFrame(ims_rows).to_csv(out_dir / "sealed_ims_phase2.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
