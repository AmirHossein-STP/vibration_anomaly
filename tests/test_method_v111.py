"""method.fit_geofree (v1.1.1) equals v1.1's fit_baseline when no bin is empty,
and ignores bins that are empty in the reference."""
import numpy as np

from domain_adaptation.method import conformal_threshold, fit_baseline, fit_geofree


def test_equals_v11_without_empty_bins():
    rng = np.random.default_rng(0)
    X = np.exp(rng.normal(0, 1, (90, 135)))
    g = np.repeat(np.arange(3), 30)
    b = fit_baseline(X, g)
    score, thr = fit_geofree(X, g)
    T = np.exp(rng.normal(0, 1, (20, 135)))
    assert np.allclose(score(T), b.score(T)) and thr == conformal_threshold(b.cal_scores)


def test_empty_reference_bin_is_ignored():
    rng = np.random.default_rng(1)
    X = np.exp(rng.normal(0, 1, (90, 135)))
    X[:, 10] = 0.0                                   # empty in the reference
    g = np.repeat(np.arange(3), 30)
    score, thr = fit_geofree(X, g)
    T = np.exp(rng.normal(0, 1, (50, 135)))          # energy appears in bin 10 at test
    assert (score(T) > thr).mean() < 0.4             # v1.1 would alarm on every window
    assert (fit_baseline(X, g).score(T) > thr).mean() == 1.0
