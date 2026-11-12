"""v1.1.1 reading (notes/38 P1): identical to v1.1 when every bin holds a line;
interpolated, never empty, at low speed; zero above the spectrum."""
import numpy as np

from domain_adaptation.features.geofree import BIN_CENTRES, BIN_NAMES, geofree_features, read_bins
from domain_adaptation.features.geofree2 import geofree2_features, read_bins_interp


def _sig(seed=0, n=12000):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 12000
    return rng.normal(0, 1, n) * (1 + 0.5 * np.sin(2 * np.pi * 107 * t))


def test_identical_to_v11_at_normal_speed():
    x = _sig()
    a, b = geofree_features(x, 12000, 1797), geofree2_features(x, 12000, 1797)
    assert all(a[k] == b[k] for k in BIN_NAMES)


def test_no_empty_bins_at_low_speed():
    x = _sig(1)
    a, b = geofree_features(x, 12000, 60), geofree2_features(x, 12000, 60)    # 1 Hz lines = 1 order
    va, vb = np.array([a[k] for k in BIN_NAMES]), np.array([b[k] for k in BIN_NAMES])
    assert (va == 0).sum() > 100 and (vb == 0).sum() == 0
    assert np.all(vb[va > 0] == va[va > 0])                                   # occupied bins unchanged


def test_bins_above_the_spectrum_stay_zero():
    orders = np.linspace(0, 10, 2001)
    v = read_bins_interp(orders, np.ones_like(orders))
    vals = np.array([v[k] for k in BIN_NAMES])
    assert np.all(vals[BIN_CENTRES > 10.1] == 0) and np.all(vals[BIN_CENTRES < 9.9] > 0)
    assert read_bins(orders, np.ones_like(orders)) == read_bins_interp(orders, np.ones_like(orders))
