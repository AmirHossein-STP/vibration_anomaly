"""v1.1.1 geometry-free reading (notes/38 P1): bins that are never empty.
Kept apart from geofree.py so the committed v1.1 caches keep their fingerprints."""
from __future__ import annotations

import numpy as np

from domain_adaptation.features.cot import angle_resample, time_envelope
from domain_adaptation.features.geofree import BIN_CENTRES, BIN_NAMES, EDGES, _spectrum


def read_bins_interp(orders: np.ndarray, spec: np.ndarray) -> dict[str, float]:
    """v1.1's reading, except that a bin holding no spectral line (low speed:
    lines wider than 0.1 order) takes the spectrum interpolated at its centre.
    Bins above the spectrum's highest order (Nyquist at high speed) stay 0 and
    are left out of the score by the reference-sd mask (notes/38)."""
    ref = (orders >= 0.5) & (orders <= 12.0)
    total = float(spec[ref].sum()) + 1e-12
    idx = np.searchsorted(EDGES, orders, side="right") - 1
    out = np.zeros(len(BIN_NAMES))
    ok = (idx >= 0) & (idx < len(BIN_NAMES))
    np.maximum.at(out, idx[ok], spec[ok])
    has = np.zeros(len(BIN_NAMES), bool)
    has[idx[ok]] = True
    fill = ~has & (BIN_CENTRES <= orders.max())
    if fill.any():
        out[fill] = np.interp(BIN_CENTRES[fill], orders, spec)
    return dict(zip(BIN_NAMES, out / total))


def geofree2_features(signal: np.ndarray, fs_hz: float, rpm: float, geometry=None) -> dict[str, float]:
    env = time_envelope(signal, fs_hz, band_hz=None, whiten=True, squared=True)
    freqs, spec = _spectrum(env, 1.0 / fs_hz)
    return read_bins_interp(freqs / (rpm / 60.0), spec)


def geofree2_features_cot(signal: np.ndarray, fs_hz: float, phase_revs: np.ndarray, geometry=None,
                          samples_per_rev: int = 128) -> dict[str, float]:
    env = time_envelope(signal, fs_hz, band_hz=None, whiten=True, squared=True)
    env_a, _ = angle_resample(env, phase_revs, samples_per_rev)
    orders, spec = _spectrum(env_a, 1.0 / samples_per_rev)
    return read_bins_interp(orders, spec)
