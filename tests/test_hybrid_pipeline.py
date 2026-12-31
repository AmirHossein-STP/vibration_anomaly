"""Unit tests for the v2.0 HybridDiagnosisPipeline (Step 1)."""
from __future__ import annotations

import numpy as np

from domain_adaptation.bearings import lookup
from domain_adaptation.hybrid_pipeline import HybridDiagnosisPipeline
from domain_adaptation.zero_shot_typer import (
    ZeroShotFaultTyper,
    build_shape44_features,
    extract_window_orders,
)


def _synth_sig(fs: float, dur: float, f_imp: float, n_ch: int = 2, amp: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    sig = 0.05 * rng.standard_normal((len(t), n_ch))
    if amp > 0.0:
        carrier = rng.standard_normal(len(t))
        env = np.maximum(np.cos(2 * np.pi * f_imp * t), 0.0) ** 12
        burst = amp * env * carrier
        sig[:, 0] += burst
        if n_ch > 1:
            sig[:, 1] += 0.8 * burst
    return sig


def test_hybrid_pipeline_typed_and_fallback() -> None:
    geom = lookup("SKF 6205-2RS JEM")
    fs, rpm = 20000.0, 1800.0
    f_shaft = rpm / 60.0

    h_wins = [_synth_sig(fs, 1.0, geom.bpfo * f_shaft, amp=0.0, seed=i) for i in range(12)]
    or_wins = [_synth_sig(fs, 1.0, geom.bpfo * f_shaft, amp=3.0, seed=20 + i) for i in range(4)]
    ir_wins = [_synth_sig(fs, 1.0, geom.bpfi * f_shaft, amp=3.0, seed=40 + i) for i in range(4)]

    rh = np.stack([extract_window_orders(w, fs, rpm, geom) for w in h_wins])
    r_or = np.stack([extract_window_orders(w, fs, rpm, geom) for w in or_wins])
    r_ir = np.stack([extract_window_orders(w, fs, rpm, geom) for w in ir_wins])
    mu, sd = rh.mean(0), np.maximum(rh.std(0), 1e-4)
    f_or, _ = build_shape44_features((r_or - mu[None]) / sd[None])
    f_ir, _ = build_shape44_features((r_ir - mu[None]) / sd[None])

    X_tr = np.vstack([f_ir, f_or, np.zeros_like(f_or)])
    X_tr[8:, 2] = 0.9
    X_tr[8:, 6] = 6.0
    X_tr[8:, 10] = 6.0
    y_tr = np.array([1] * 4 + [2] * 4 + [3] * 4)
    g_tr = np.array(["G1", "G2", "G1", "G2"] * 3)

    typer = ZeroShotFaultTyper(n_seeds=2).fit(X_tr, y_tr, g_tr, epochs=80)
    pipe = HybridDiagnosisPipeline(typer=typer, det_z_thr=2.5, margin_thr=0.20)

    # 1. Geometry-known path
    res_or = pipe.diagnose(h_wins, or_wins, fs, rpm, geom=geom)
    assert res_or.mode == "hybrid_typed"
    assert res_or.is_faulty.all()
    assert res_or.summary_label == "OR"

    res_h = pipe.diagnose(h_wins, h_wins[:4], fs, rpm, geom=geom)
    assert res_h.summary_label == "Healthy/Undetected"

    # 2. Geometry-free fallback path (geom=None)
    res_fb = pipe.diagnose(h_wins, or_wins, fs, rpm, geom=None)
    assert res_fb.mode == "geometry_free_fallback"
    assert res_fb.is_faulty.any()
    assert res_fb.summary_label == "Fault (Unknown Geometry)"

    # 3. Decoupled gate: non-bearing anomaly (impulses at non-bearing order 13.7x) -> Fault (Unresolved Type)
    non_bearing_wins = [_synth_sig(fs, 1.0, 13.7 * f_shaft, amp=3.0, seed=60 + i) for i in range(4)]
    res_unres = pipe.diagnose(h_wins, non_bearing_wins, fs, rpm, geom=geom)
    assert res_unres.is_faulty.any()
    assert res_unres.summary_label == "Fault (Unresolved Type)"

    # 4. Save / load round-trip
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "hybrid_v21.pt"
        pipe.save(ckpt)
        pipe2 = HybridDiagnosisPipeline.load(ckpt)
        res_rt = pipe2.diagnose(h_wins, or_wins, fs, rpm, geom=geom)
        assert res_rt.summary_label == "OR"
