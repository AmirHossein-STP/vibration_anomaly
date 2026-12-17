"""Compute Path 1 (v1.1 physics typing) baseline on p5bank-v1 for Gate 2 comparison.

Usage:
    python scripts/analysis/p5_path1_typing.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))

from domain_adaptation.features.physics_v2 import FAMILIES, V2_NAMES  # noqa: E402
from domain_adaptation.method import fit_baseline  # noqa: E402
from p4_baselines import halves, reference_condition  # noqa: E402
from p4_v111 import cap  # noqa: E402
from p5_bank_parity import PARITY_MAP, prepare_meta  # noqa: E402

BANK_DIR = Path("outputs/p5/bank_v1")
GEOM_SETS = ["cwru", "paderborn", "sqv_hr", "mafaulda_hr", "mfpt", "dirg_hr_full", "sdust_hr_full"]

# Map V2_NAMES indices to fault classes: 1=IR, 2=OR, 3=Ball, 4=Cage
IDX_IR = [V2_NAMES.index(n) for n in FAMILIES["inner"]]
IDX_OR = [V2_NAMES.index(n) for n in FAMILIES["outer"]]
IDX_BALL = [V2_NAMES.index(n) for n in FAMILIES["ball"]]
IDX_CAGE = [V2_NAMES.index(n) for n in FAMILIES["cage"]]


def main() -> None:
    rows = []
    for ds in GEOM_SETS:
        meta = pd.read_parquet(BANK_DIR / f"{ds}_meta.parquet")
        xg = np.load(BANK_DIR / f"{ds}.npz")["X_geom"]  # (N, 7, 17)
        df = prepare_meta(ds, meta)
        if ds == "paderborn":
            df["unit"] = "paderborn/rig"
        wp_ds = PARITY_MAP.get(ds, ds)
        # Band 0 (whitened full band)
        X0 = np.nan_to_num(xg[:, 0, :], nan=0.0).astype(np.float64)

        for u, d in df.groupby("unit"):
            h, f = d[d.label == 0], d[(d.label >= 1) & (d.label <= 4)]
            if h.empty or f.empty:
                continue
            R = reference_condition(wp_ds, h)
            refR = cap(h[h.condition.isin(R) & (h.half == 1)])
            for regime in ("SC", "CG"):
                y_true_all, y_pred_all = [], []
                for c in sorted(set(f.condition)):
                    if regime == "CG" and c in R and len(set(h.condition)) > 1:
                        continue
                    ref = cap(h[(h.condition == c) & (h.half == 1)]) if regime == "SC" else refR
                    pos = cap(f[f.condition == c])
                    if len(ref) < 9 or pos.empty:
                        continue
                    mu = np.mean(X0[ref.index], axis=0)
                    sd = np.maximum(np.std(X0[ref.index], axis=0), 1e-4)
                    z = (X0[pos.index] - mu) / sd
                    scores = np.column_stack([
                        np.max(z[:, IDX_IR], axis=1),
                        np.max(z[:, IDX_OR], axis=1),
                        np.max(z[:, IDX_BALL], axis=1),
                        np.max(z[:, IDX_CAGE], axis=1),
                    ])
                    pred = np.argmax(scores, axis=1) + 1
                    y_true_all.append(pos["label"].to_numpy())
                    y_pred_all.append(pred)
                if y_true_all:
                    yt = np.concatenate(y_true_all)
                    yp = np.concatenate(y_pred_all)
                    rows.append({
                        "dataset": ds,
                        "group": df["group"].iloc[0],
                        "regime": regime,
                        "fault_bacc": float(balanced_accuracy_score(yt, yp)),
                        "rec_IR": float((yp[yt == 1] == 1).mean()) if (yt == 1).any() else np.nan,
                        "rec_OR": float((yp[yt == 2] == 2).mean()) if (yt == 2).any() else np.nan,
                        "rec_Ball": float((yp[yt == 3] == 3).mean()) if (yt == 3).any() else np.nan,
                        "rec_Cage": float((yp[yt == 4] == 4).mean()) if (yt == 4).any() else np.nan,
                    })

    res = pd.DataFrame(rows)
    res.to_csv("outputs/p5/path1_typing_v11.csv", index=False, float_format="%.4f")
    print("=== Path 1 (v1.1 Physics Typing) on Geometry-Known Sets ===")
    print(res.groupby("regime")[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].mean().round(4).to_string())
    print("\nPer group (CG):")
    print(res[res["regime"] == "CG"][["dataset", "fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].to_string(index=False))


if __name__ == "__main__":
    main()
