"""Train and save the frozen HybridDiagnosisPipeline v2.1 production checkpoint.

Usage:
    python scripts/train_hybrid_v21.py --cache-dir /home/homa/work/cache_p5_wp37 \
        --out outputs/checkpoints/hybrid_v21_typer.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from domain_adaptation.hybrid_pipeline import HybridDiagnosisPipeline
from domain_adaptation.zero_shot_typer import ZeroShotFaultTyper
from p5_wp37_best_blend import load_bank_shape44


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=Path("/home/homa/work/cache_p5_wp37"))
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "checkpoints" / "hybrid_v21_typer.pt")
    ap.add_argument("--epochs", type=int, default=500)
    args = ap.parse_args()

    import p5_wp37_best_blend as wb
    wb.WP37_CACHE = args.cache_dir

    bank = load_bank_shape44()
    sub = bank[bank["regime"] == "SC"]
    X_tr = np.vstack(sub["feats"].to_list())
    y_tr = np.concatenate(sub["labels"].to_list())
    g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in sub.iterrows()])
    keep = (y_tr >= 1) & (y_tr <= 3)
    X_tr, y_tr, g_tr = X_tr[keep], y_tr[keep], g_tr[keep]

    print(f"Training HybridDiagnosisPipeline v2.1 on {len(X_tr)} windows across {len(np.unique(g_tr))} groups...")
    typer = ZeroShotFaultTyper(in_dim=44, n_seeds=5).fit(X_tr, y_tr, g_tr, epochs=args.epochs)
    pipe = HybridDiagnosisPipeline(typer=typer, det_z_thr=2.5, margin_thr=0.15, gate_mode="decoupled")
    pipe.save(args.out)
    print(f"Saved frozen v2.1 checkpoint -> {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
