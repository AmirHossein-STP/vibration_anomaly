"""B4 (notes/37) on a synthetic bank with two rig types whose healthy spectra
move with speed in opposite directions; the type is visible in the reference
spectrum. An averaged slope (B1) cannot fix both; reading the reference can."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import p4_b4 as B4  # noqa: E402
import p4_transfer as T  # noqa: E402
from domain_adaptation.features.geofree import BIN_NAMES  # noqa: E402
from domain_adaptation.method import default_groups, fit_baseline  # noqa: E402

NB = len(BIN_NAMES)
SLOPE = np.linspace(-1.0, 1.0, NB)
SPEEDS = [600, 900, 1200, 1500]


def rig(u: str, sign: int, rng, n=40):
    base = np.where(np.arange(NB) < NB // 2, 2.0 * sign, 0.0) + rng.normal(0, 0.3, NB)
    rows = []
    import pandas as pd
    for v in SPEEDS:
        L = base + sign * SLOPE * np.log(v / SPEEDS[0]) + rng.normal(0, 0.15, (n, NB))
        for i, l in enumerate(np.exp(L)):
            rows.append({"unit": u, "condition": f"{v}", "label": 0, "rpm": v, "recording": f"{u}_{v}_{i // 10}",
                         "t0": float(i % 10), **dict(zip(BIN_NAMES, l))})
    return pd.DataFrame(rows)


def test_b4_reads_the_reference_where_an_averaged_slope_cannot():
    rng = np.random.default_rng(0)
    stats = []
    for k in range(12):
        stats += T.condition_stats(rig(f"s{k}", 1 if k % 2 else -1, rng))
    net = B4.train(B4.Source(stats), seed=0, steps=B4.STEPS)   # notes/37 §5
    tgt = rig("t", -1, rng, n=120)
    ref, test = tgt[tgt.rpm == 600], tgt[tgt.rpm == 1500]
    b = fit_baseline(ref[BIN_NAMES].to_numpy(), default_groups(ref.recording.to_numpy(), ref.t0.to_numpy()))
    s0, thr = B4.adjust_b4(None)(b, ref)
    s4, thr4 = B4.adjust_b4(net)(b, ref)
    assert thr == thr4
    fa0, fa4 = (s0(test) > thr).mean(), (s4(test) > thr4).mean()
    assert fa0 > 0.9            # raw reference: alarms everywhere at the far speed
    assert fa4 < 0.3            # carried by reading the reference
    x, dm, _, w = T.b1_pairs(stats)
    assert np.abs(T.fit_slopes(x, dm, w)).max() < 0.3     # the population average is ~0: B1 has nothing to carry
