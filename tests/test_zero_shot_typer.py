"""Unit tests for the end-to-end ZeroShotFaultTyper pipeline (WP32 v17)."""
from __future__ import annotations

import numpy as np

from domain_adaptation.bearings import lookup
from domain_adaptation.zero_shot_typer import (
    ZeroShotFaultTyper,
    build_shape44_features,
    extract_window_orders,
)


def _synth_bearing_signal(fs: float, dur: float, f_imp: float, n_ch: int = 2, amp: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    sig = 0.05 * rng.standard_normal((len(t), n_ch))
    if amp > 0.0:
        # Modulate broadband carrier with periodic impacts at f_imp (excites all bands)
        carrier = rng.standard_normal(len(t))
        env = np.maximum(np.cos(2 * np.pi * f_imp * t), 0.0) ** 12
        burst = amp * env * carrier
        sig[:, 0] += burst
        if n_ch > 1:
            sig[:, 1] += 0.8 * burst
    return sig


def test_extract_and_predict_end_to_end(tmp_path) -> None:
    geom = lookup("SKF 6205-2RS JEM")
    fs, rpm = 20000.0, 1800.0
    f_shaft = rpm / 60.0

    # Extract healthy reference & synthetic OR (BPFO) / IR (BPFI) windows
    rh = np.stack([extract_window_orders(_synth_bearing_signal(fs, 1.0, geom.bpfo * f_shaft, amp=0.0, seed=i), fs, rpm, geom) for i in range(12)])
    r_or = np.stack([extract_window_orders(_synth_bearing_signal(fs, 1.0, geom.bpfo * f_shaft, amp=3.0, seed=20 + i), fs, rpm, geom) for i in range(4)])
    r_ir = np.stack([extract_window_orders(_synth_bearing_signal(fs, 1.0, geom.bpfi * f_shaft, amp=3.0, seed=40 + i), fs, rpm, geom) for i in range(4)])

    mu = rh.mean(0)
    sd = np.maximum(rh.std(0), 1e-4)
    f_or, det_or = build_shape44_features((r_or - mu[None]) / sd[None])
    f_ir, det_ir = build_shape44_features((r_ir - mu[None]) / sd[None])
    assert f_or.shape == (4, 44)
    assert np.all(det_or > 2.5)
    assert np.all(det_ir > 2.5)

    # Train ZeroShotFaultTyper on synthetic 3-class features, save/load, and predict
    rng = np.random.default_rng(1)
    X_tr = np.vstack([
        f_ir + 0.05 * rng.standard_normal((12, 44)).astype(np.float32)[:4],
        f_or + 0.05 * rng.standard_normal((12, 44)).astype(np.float32)[:4],
        rng.standard_normal((4, 44)).astype(np.float32) * 0.1,
    ])
    X_tr = np.vstack([f_ir, f_or, np.zeros_like(f_or)])
    X_tr[8:, 2] = 0.9
    X_tr[8:, 6] = 6.0
    X_tr[8:, 10] = 6.0
    y_tr = np.array([1] * 4 + [2] * 4 + [3] * 4)
    g_tr = np.array(["G1", "G2", "G1", "G2"] * 3)

    typer = ZeroShotFaultTyper(n_seeds=2).fit(X_tr, y_tr, g_tr, epochs=80)
    ckpt = tmp_path / "typer.pt"
    typer.save(ckpt)
    loaded = ZeroShotFaultTyper.load(ckpt)

    res_or = loaded.predict(rh, r_or, det_thr=2.5, margin_thr=0.20)
    assert res_or.summary_label == "OR"
    assert res_or.det_mask.all()

    res_h = loaded.predict(rh, rh, det_thr=2.5, margin_thr=0.20)
    assert res_h.summary_label == "Healthy/Undetected"
