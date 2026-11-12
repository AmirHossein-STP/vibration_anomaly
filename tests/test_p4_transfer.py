"""WP25-A transfer (scripts/analysis/p4_transfer.py) on synthetic units whose
healthy log bins shift linearly with log speed."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import p4_transfer as T  # noqa: E402
from domain_adaptation.features.geofree import BIN_NAMES  # noqa: E402
from domain_adaptation.method import conformal_threshold, default_groups, fit_baseline  # noqa: E402

NB = len(BIN_NAMES)
SLOPE = np.linspace(-1.5, 1.5, NB)


def unit_frame(u: str, speeds, rng, n=60, base=None) -> pd.DataFrame:
    base = rng.normal(0, 1, NB) if base is None else base
    rows = []
    for v in speeds:
        L = base + SLOPE * np.log(v / speeds[0]) + rng.normal(0, 0.2, (n, NB))
        for i, l in enumerate(np.exp(L)):
            rows.append({"unit": u, "condition": f"{v}", "label": 0, "rpm": v, "recording": f"{u}_{v}_{i // 20}",
                         "t0": float(i % 20), **dict(zip(BIN_NAMES, l))})
    return pd.DataFrame(rows)


def test_b1_recovers_slopes_from_sources():
    rng = np.random.default_rng(0)
    stats = []
    for k in range(6):
        stats += T.condition_stats(unit_frame(f"u{k}", [600, 900, 1500], rng))
    x, dm, ds_, w = T.b1_pairs(stats)
    a = T.fit_slopes(x, dm, w)
    assert np.max(np.abs(a - SLOPE)) < 0.1
    assert abs(w.sum() - 6) < 1e-9                     # each unit weighs 1


def test_b1_brings_condition_gap_false_alarms_to_alpha_and_zero_slope_is_v11():
    rng = np.random.default_rng(1)
    df = unit_frame("t", [600, 1500], rng, n=200)
    ref, test = df[df.rpm == 600], df[df.rpm == 1500]
    X = ref[BIN_NAMES].to_numpy()
    b = fit_baseline(X, default_groups(ref.recording.to_numpy(), ref.t0.to_numpy()))
    score0, thr0 = T.adjust_b1(np.zeros(NB), np.zeros(NB))(b, ref)
    assert np.allclose(score0(test), b.score(test[BIN_NAMES].to_numpy()))       # floor == v1.1
    assert thr0 == conformal_threshold(b.cal_scores)
    assert (score0(test) > thr0).mean() > 0.9                                    # raw CG: alarms everywhere
    score1, thr1 = T.adjust_b1(SLOPE, np.zeros(NB))(b, ref)
    assert (score1(test) > thr1).mean() < 0.25                                   # carried reference: ~alpha


def test_b3_fit_recovers_known_threshold_law():
    x = np.linspace(-1, 1, 41)
    y = 0.4 * x + 0.8 * np.abs(x)
    k = T.fit_b3(x, y, np.ones_like(x))
    assert np.allclose(k, [0.4, 0.8], atol=1e-9)
