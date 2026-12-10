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


def test_equal_time_report_uses_shared_conditions_and_whole_windows(tmp_path, monkeypatch):
    import json
    from p4_v111 import BIN_NAMES

    # Three speeds, one healthy and one fault record per speed. One second per
    # window, half-second hop, 40 s available per healthy first half.
    records = []
    for rpm in (600, 900, 1200):
        for label in (0, 1):
            for win in range(159):
                t0 = win / 2
                row = dict(dataset="fixture", unit="rig", condition=str(rpm), recording=f"{rpm}_{label}",
                           win=win, t0=t0, rpm=rpm, rpm_nominal=rpm, label=label, position="")
                row.update(dict.fromkeys(BIN_NAMES, 0.1 + (win % 7) / 10 + label))
                records.append(row)
    frame = pd.DataFrame(records)
    monkeypatch.setattr(C, "load_frozen", lambda ds: frame.copy())
    monkeypatch.setattr(C, "SETS", ["fixture"])
    monkeypatch.setattr(C, "OUT", tmp_path)
    # Exercise the report writer independently of the separate Phase 4 parity test.
    monkeypatch.setattr(C, "parity", lambda rows: (1, 1))
    monkeypatch.setattr(sys, "argv", ["p5_coverage.py"])
    C.main()

    summary = json.loads((tmp_path / "summary.json").read_text())
    pair = summary["paired"]["equal_time:D1-low/D2-span"]
    assert {s["conditions"] for s in pair.values()} == {1}
    assert {s["units"] for s in pair.values()} == {1}
    assert all(0 <= s["recall"] <= 1 for s in pair.values())
    assert summary["paired"]["registered:D1-low/D3"] == {}
    costs = pd.read_csv(tmp_path / "reference_minutes.csv").query("experiment == 'equal_time'").set_index("design")
    assert costs.allocated_minutes.nunique() == 1
    assert (costs.minutes_total <= costs.allocated_minutes + 1e-8).all()
    assert json.loads(costs.loc["D2-span", "minutes_by_speed"]) == [1 / 3, 1 / 3]
    assert "worst-unit FA | recall" in (tmp_path / "report.md").read_text()


def test_recording_minutes_count_overlap_and_order_tracked_duration():
    f = pd.DataFrame({"recording": ["a", "a", "b"], "t0": [0, 0.5, 0],
                      "rpm": [600, 600, 600], "varying_speed": [0, 0, 1]})
    timed = C.add_end_times("sqv", f)
    assert timed.end_s.tolist() == [1, 1.5, 2]
    assert C.acquisition_seconds(timed) == 3.5


def test_parity_rejects_missing_and_different_conditions(monkeypatch):
    import pytest

    p2 = pd.read_csv("outputs/p4/v111/p2.csv")
    rows = p2.query("features == 'v1.1.1' and variant == 'single'").copy()
    rows = rows[~rows.dataset.isin(C.INELIGIBLE)].assign(design="D1-low", scorer="pooled", budget=1.0)
    assert C.parity(rows) == (243, 243)
    with pytest.raises(ValueError, match="Missing Phase 4 conditions"):
        C.parity(rows[rows.dataset != "pla"])
    rows.loc[rows.dataset == "pla", "n_neg"] += 1
    with pytest.raises(ValueError, match="baseline mismatch"):
        C.parity(rows)
