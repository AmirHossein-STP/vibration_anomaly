"""WP40 (Steps 4-5): 13-Dataset LOGO Benchmark + Retrained v2.1 Checkpoint + Sealed Exam.

Usage:
    python scripts/analysis/p5_wp40_logo_and_sealed.py
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

import p5_wp37_best_blend as wb
from domain_adaptation.bearings import lookup
from domain_adaptation.hybrid_pipeline import HybridDiagnosisPipeline
from domain_adaptation.zero_shot_typer import ZeroShotFaultTyper
from p5_wp37_unified import run_logo_v37

WP40_CACHE = Path("/home/homa/work/cache_p5_wp40")


def main() -> None:
    wb.WP37_CACHE = WP40_CACHE
    out_dir = ROOT / "outputs" / "p5" / "wp40_all13"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full 13-dataset LOGO benchmark
    bank = wb.load_bank_shape44()
    res, gdf = run_logo_v37(bank)
    res.to_csv(out_dir / "logo_13ds_shape44_rec.csv", index=False, float_format="%.4f")
    gdf.to_csv(out_dir / "logo_13ds_shape44_rec_gating.csv", index=False, float_format="%.4f")

    print("\n=== WP40 13-Dataset LOGO Summary (ens50) ===")
    m_show = ["ens50_win", "ens50_det", "ens50_rec_det", "ens50_rec_conf"]
    print(res[res["method"].isin(m_show)].groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())
    print("\n=== WP40 Confidence Gating (ens50_det) ===")
    print(gdf.groupby(["regime", "margin_thr"])[["cov_of_det", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball"]].mean().round(4).to_string())

    # 2. Train & save frozen v2.1 checkpoint on all 13 datasets
    sub = bank[bank["regime"] == "SC"]
    X_tr = np.vstack(sub["feats"].to_list())
    y_tr = np.concatenate(sub["labels"].to_list())
    g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in sub.iterrows()])
    keep = (y_tr >= 1) & (y_tr <= 3)
    X_tr, y_tr, g_tr = X_tr[keep], y_tr[keep], g_tr[keep]

    print(f"\nTraining HybridDiagnosisPipeline v2.1 on {len(X_tr)} windows across {len(np.unique(g_tr))} groups (13 datasets)...")
    typer = ZeroShotFaultTyper(in_dim=44, n_seeds=5).fit(X_tr, y_tr, g_tr, epochs=500)
    pipe = HybridDiagnosisPipeline(typer=typer, det_z_thr=2.5, margin_thr=0.15, gate_mode="decoupled")
    ckpt_path = ROOT / "outputs" / "checkpoints" / "hybrid_v21_typer.pt"
    pipe.save(ckpt_path)
    print(f"Saved updated v2.1 checkpoint -> {ckpt_path} ({ckpt_path.stat().st_size / 1024:.1f} KB)")

    # 3. Sealed Exam (wind_turbine + IMS)
    rows = []
    wt_dir = Path("/mnt/vault/datasets/wind_turbine/mathworks-github-main/raw")
    wt_files = sorted(wt_dir.glob("data-*.mat"))
    if wt_files:
        def _wt_win(fps: list[Path]) -> tuple[list[np.ndarray], float]:
            wins, rpms = [], []
            for fp in fps:
                m = sio.loadmat(fp)
                sig = m["vibration"].ravel()[:97656].astype(np.float64)
                tach = m["tach"].ravel().astype(np.float64)
                rpm = float(60.0 / np.median(np.diff(tach))) if len(tach) > 2 else 1800.0
                wins.append(sig)
                rpms.append(rpm)
            return wins, float(np.median(rpms))

        wt_ref, wt_rpm = _wt_win(wt_files[:10])
        wt_neg, _ = _wt_win(wt_files[10:25])
        wt_pos, _ = _wt_win(wt_files[25:50])
        res_neg = pipe.diagnose(wt_ref, wt_neg, 97656.0, wt_rpm, geom=None)
        res_pos = pipe.diagnose(wt_ref, wt_pos, 97656.0, wt_rpm, geom=None)
        auc = float(roc_auc_score(np.r_[np.zeros(len(wt_neg)), np.ones(len(wt_pos))], np.r_[res_neg.anomaly_score, res_pos.anomaly_score]))
        print(f"\n  wind_turbine (97.6kHz, geom=None): AUC={auc:.4f} | FA={res_neg.is_faulty.mean():.3f} | Recall={res_pos.is_faulty.mean():.3f} | pred={res_pos.summary_label}")
        rows.append({"dataset": "wind_turbine", "case": "HSS_bearing", "true": "IR", "mode": res_pos.mode, "auc": auc, "pred": res_pos.summary_label, "recall": float(res_pos.is_faulty.mean()), "fa": float(res_neg.is_faulty.mean())})

    ims_scratch = Path("/home/homa/work/scratch/ims_exam")
    if not (ims_scratch / "unpacked").is_dir():
        import zipfile
        sys.path.insert(0, str(ROOT / "remote" / "datasets"))
        from safe_extract import extract_rar
        ims_scratch.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile("/mnt/vault/datasets/ims/nasa-legacy-ims-zip/raw/IMS.zip") as z:
            z.extractall(ims_scratch / "raw")
        for rar in sorted((ims_scratch / "raw").rglob("*.rar")):
            if "__MACOSX" in rar.parts or rar.name.startswith("._"):
                continue
            extract_rar(rar, ims_scratch / "unpacked" / rar.stem)

    stamp = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")
    tmap = {"2003.10": 1, "2004.02": 2, "2004.03": 3}
    tdirs = {}
    for d in {p.parent for p in (ims_scratch / "unpacked").rglob("*") if p.is_file() and stamp.match(p.name) and "__MACOSX" not in p.parts}:
        first = sorted(p.name for p in d.iterdir() if stamp.match(p.name))[0]
        tdirs[tmap[first[:7]]] = d

    geom_ims = lookup("Rexnord ZA-2115")
    cases = [(1, [4, 5], "T1_B3", "IR"), (1, [6, 7], "T1_B4", "Ball"), (2, [0], "T2_B1", "OR"), (3, [2], "T3_B3", "OR")]
    for tnum, cols, uname, tfault in cases:
        files = sorted(p for p in tdirs[tnum].iterdir() if stamp.match(p.name))
        n_tot = len(files)
        def _load(idxs):
            return [np.loadtxt(files[i], dtype=np.float64)[:20000, cols] for i in idxs]
        xr = _load(np.linspace(0, min(149, n_tot - 1), 25, dtype=int))
        xn = _load(np.linspace(150, min(299, n_tot - 1), 25, dtype=int))
        xp = _load(np.linspace(int(0.88 * n_tot), n_tot - 1, 25, dtype=int))

        res_n = pipe.diagnose(xr, xn, 20000.0, 2000.0, geom=geom_ims)
        res_p = pipe.diagnose(xr, xp, 20000.0, 2000.0, geom=geom_ims)
        auc = float(roc_auc_score(np.r_[np.zeros(len(xn)), np.ones(len(xp))], np.r_[res_n.anomaly_score, res_p.anomaly_score]))
        tcode = {"IR": 1, "OR": 2, "Ball": 3}[tfault]
        conf = res_p.confident_mask
        conf_acc = float((res_p.window_preds[conf] == tcode).mean()) if conf.any() else float("nan")
        print(f"  IMS {uname} (true={tfault:4s}): AUC={auc:.4f} | det={int(res_p.is_faulty.sum())}/25 | conf={int(conf.sum())}/25 | summary={res_p.summary_label:7s} | conf_win_acc={conf_acc:.3f}")
        rows.append({"dataset": "ims", "case": uname, "true": tfault, "mode": res_p.mode, "auc": auc, "pred": res_p.summary_label, "conf_win_acc": conf_acc, "n_conf": int(conf.sum())})

    pd.DataFrame(rows).to_csv(out_dir / "sealed_exam_wp40.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
