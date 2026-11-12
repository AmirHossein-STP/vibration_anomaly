"""Phase 4 data bank: writer (remote/datasets/bank.py) and reader
(src/domain_adaptation/data/bank.py). No network, no real data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "remote" / "datasets"))
import bank as W  # noqa: E402

from domain_adaptation.data import bank as R  # noqa: E402


def _pulses(fs, rpm_of_t, dur, width=0.0005, amp=-5.0, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * fs)) / fs
    phase = np.cumsum(rpm_of_t(t) / 60.0) / fs
    p = rng.normal(0, noise, t.size)
    rev_t = np.interp(np.arange(1, int(phase[-1])), phase, t)
    for r in rev_t:
        p[(t >= r) & (t < r + width)] += amp
    return p, rev_t


def test_rev_times_constant_and_ramp():
    fs = 25600
    p, true = _pulses(fs, lambda t: 1200 + 0 * t, 5.0)
    got = W.rev_times_from_pulses(p, fs)
    assert len(got) == len(true)
    assert np.max(np.abs(got - true)) < 2 / fs
    p, true = _pulses(fs, lambda t: 300 + 500 * t, 4.0, amp=+3.0)   # positive pulses, run-up
    got = W.rev_times_from_pulses(p, fs)
    assert len(got) == len(true) and np.max(np.abs(got - true)) < 2 / fs


def test_spurious_pulse_is_dropped():
    t = np.arange(50) * 0.025
    glitch = np.sort(np.append(t, t[20] + 0.004))
    assert np.allclose(W.drop_spurious_pulses(glitch), t)


def test_quantise_keeps_peak_and_resolution():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (10000, 2)) * [1.0, 0.01]
    q, scale = W.quantise(x)
    assert q.dtype == np.int16 and np.abs(q).max() == 32767
    err = np.abs(q * np.array(scale) - x).max(axis=0)
    assert np.all(err <= np.array(scale) / 2 + 1e-12)


def test_to_bank_rate_preserves_a_tone():
    fs = 25600
    t = np.arange(fs) / fs
    y = W.to_bank_rate(np.sin(2 * np.pi * 1000 * t), fs)[:, 0]
    assert y.shape[0] == W.FS
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    assert abs(np.argmax(spec) - 1000) <= 1


def test_round_trip_through_reader(tmp_path):
    fs = 25600
    p, true = _pulses(fs, lambda t: 600 + 300 * t, 6.0)
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.3, (p.size, 2))
    b = W.Bank(tmp_path, "toy", {"lab": "test"})
    rows = [W.write_record(tmp_path, "r1", x, fs,
                           {"source_file": "r1.txt", "dataset": "toy", "unit": "toy/rig", "condition": "ramp",
                            "varying_speed": 1, "label": 2, "other_fault": ""},
                           ["a", "b"], W.rev_times_from_pulses(p, fs)),
            W.write_record(tmp_path, "r2", x[:, 0], fs,
                           {"source_file": "r2.txt", "dataset": "toy", "unit": "toy/rig", "condition": "c",
                            "varying_speed": 0, "rpm": 900, "label": 0, "other_fault": "gear"}, ["a"])]
    b.finish(rows)
    df = R.records(tmp_path)
    assert list(df["rec_id"]) == ["r1", "r2"]
    recs = list(R.recordings(tmp_path))                 # r2 has other_fault -> skipped
    assert [r.recording for r in recs] == ["r1"]
    r1 = recs[0]
    assert r1.fs == 12000 and r1.label == 2 and r1.meta["channel"] == "a"
    assert abs(len(r1.signal) - 6.0 * 12000) <= 1
    # phase at a true revolution instant is (almost) an integer
    k = 10
    i = int(round(true[k] * 12000))
    assert abs(r1.phase_revs[i] - k) < 0.02
    assert len(list(R.recordings(tmp_path, include_other=True))) == 2


def test_bad_rec_id_refused(tmp_path):
    (tmp_path / "sig").mkdir()
    with pytest.raises(ValueError):
        W.write_record(tmp_path, "../x", np.zeros(100), 12000, {}, ["a"])


def test_native_mode_keeps_the_rate(tmp_path):
    fs = 51200
    x = np.random.default_rng(3).normal(0, 1, (fs * 2, 1))
    W.configure("native")
    try:
        b = W.Bank(tmp_path, "toy", {})
        b.finish([W.write_record(tmp_path, "r1", x, fs, {"source_file": "r1", "dataset": "toy", "unit": "u",
                                                         "condition": "c", "varying_speed": 0, "rpm": 600,
                                                         "label": 0, "other_fault": ""}, ["a"])])
    finally:
        W.configure(W.FS)
    assert R.info(tmp_path)["format"] == "p4bank-2"
    rec = next(R.recordings(tmp_path))
    assert rec.fs == fs and len(rec.signal) == 2 * fs
