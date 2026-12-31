"""WP38b: Fast Sealed IMS Exam comparing StripNet (WP36 v2) vs Shape44 (ZeroShotFaultTyper) vs Blend."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from domain_adaptation.bearings import lookup
from domain_adaptation.models.strip_cnn import extract_4strips_window, normalize_strips
from domain_adaptation.zero_shot_typer import ZeroShotFaultTyper, extract_window_orders
from p5_wp36_strip_v2 import collapse_active_bands, strip_shape_features
from p5_wp38_strip_blend_and_sealed import load_aligned_bank, train_strip_ensemble


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = load_aligned_bank()
    sc = bank[bank["regime"] == "SC"]

    y_raw = np.concatenate(sc["labels"].to_list())
    keep = (y_raw >= 1) & (y_raw <= 3)
    y_all = y_raw[keep] - 1
    g_all = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in sc.iterrows()])[keep]
    S1_all = np.concatenate(sc["s1_f"].to_list(), axis=0)[keep]
    SH36_all = np.concatenate(sc["sh36_f"].to_list(), axis=0)[keep]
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
    print("\n=== WP38 Sealed IMS Exam (StripNet vs Shape44 vs Blend) ===")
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

        sr_list = [extract_4strips_window(w, 20000.0, 2000.0, geom_ims) for w in xr]
        sp_list = [extract_4strips_window(w, 20000.0, 2000.0, geom_ims) for w in xp]
        Sr = np.stack([x[0] for x in sr_list], axis=0)
        Sp = np.stack([x[0] for x in sp_list], axis=0)
        bmask = sr_list[0][1]
        sp_n = normalize_strips(Sr, Sp, bmask)
        sr_n = normalize_strips(Sr, Sr, bmask)
        s1_p, s1_r = collapse_active_bands(sp_n, bmask), collapse_active_bands(sr_n, bmask)
        sh36_p, det_p = strip_shape_features(s1_p)
        sh36_r, _ = strip_shape_features(s1_r)

        p_strip = train_strip_ensemble(S1_all, SH36_all, y_all, g_all, s1_p, sh36_p, s1_r, sh36_r, device)
        p_blend = 0.5 * p_strip + 0.5 * p_s44

        tcode = {"IR": 0, "OR": 1, "Ball": 2}[tfault]
        det_mask = res_s44.det_mask if res_s44.det_mask.any() else np.ones(len(xp), dtype=bool)
        rec_s44 = lbls[int(np.argmax(p_s44[det_mask].mean(0)))]
        rec_str = lbls[int(np.argmax(p_strip[det_mask].mean(0)))]
        rec_bld = lbls[int(np.argmax(p_blend[det_mask].mean(0)))]
        acc_s44 = float((np.argmax(p_s44[det_mask], 1) == tcode).mean())
        acc_str = float((np.argmax(p_strip[det_mask], 1) == tcode).mean())
        acc_bld = float((np.argmax(p_blend[det_mask], 1) == tcode).mean())
        print(f"  IMS {uname} (true={tfault:4s}, det={int(det_mask.sum())}/25): s44={rec_s44:4s} ({acc_s44:.2f}) | strip={rec_str:4s} ({acc_str:.2f}) | blend={rec_bld:4s} ({acc_bld:.2f})")
        ims_rows.append({"case": uname, "true": tfault, "n_det": int(det_mask.sum()), "s44_pred": rec_s44, "s44_acc": acc_s44, "strip_pred": rec_str, "strip_acc": acc_str, "blend_pred": rec_bld, "blend_acc": acc_bld})

    out_dir = ROOT / "outputs" / "p5" / "wp38_blend"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ims_rows).to_csv(out_dir / "sealed_ims_blend.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
