"""WP30 helpers (scripts/analysis/p5_coverage.py)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import p5_coverage as C  # noqa: E402


def test_speed_levels_group_within_two_percent():
    v = pd.Series({"a": 1000.0, "b": 1015.0, "c": 1500.0, "d": 3000.0, "e": 2990.0})
    assert C.speed_levels(v) == [["a", "b"], ["c"], ["e", "d"]]


def test_designs_pick_the_documented_levels():
    lv = [[str(i)] for i in range(6)]
    assert C.pick(lv, "low") == [0] and C.pick(lv, "high") == [5] and C.pick(lv, "mid") == [3]
    assert C.pick(lv, "adj") == [0, 1] and C.pick(lv, "span") == [0, 5] and C.pick(lv, "three") == [0, 3, 5]


def test_budget_keeps_the_earliest_windows():
    f = pd.DataFrame({"recording": ["r"] * 8 + ["s"] * 4, "t0": list(range(8)) + list(range(4))})
    kept = C.budget_cut(f, 0.25)
    assert sorted(kept[kept.recording == "r"].t0) == [0, 1] and sorted(kept[kept.recording == "s"].t0) == [0]
