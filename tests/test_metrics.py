import numpy as np
import pytest

from selab.metrics import bootstrap_ci, si_sdr, stoi_scores


def tone(n=16000, f=220.0, rate=16000):
    return np.sin(2 * np.pi * f * np.arange(n) / rate)


def test_si_sdr_ignores_scale():
    s = tone()
    assert si_sdr(0.3 * s, s) > 100
    assert si_sdr(-2.0 * s, s) > 100


def test_si_sdr_equals_snr_for_orthogonal_noise():
    rate = 16000
    s = tone(rate, 200.0)
    n = tone(rate, 1000.0)  # orthogonal to s over whole periods
    for snr_db in (-5.0, 0.0, 10.0):
        scale = np.sqrt(np.sum(s**2) / np.sum(n**2) / 10 ** (snr_db / 10))
        assert si_sdr(s + scale * n, s) == pytest.approx(snr_db, abs=1e-6)


def test_si_sdr_ignores_dc_offset():
    s = tone()
    assert si_sdr(s + 0.5, s) > 100


def test_si_sdr_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        si_sdr(np.zeros(10), np.zeros(11))


def test_stoi_is_high_for_clean_and_lower_for_noisy():
    rng = np.random.default_rng(0)
    rate = 16000
    t = np.arange(3 * rate) / rate
    s = np.sin(2 * np.pi * 300 * t) * (np.sin(2 * np.pi * 4 * t) > 0)
    clean = stoi_scores(s, s, rate)
    noisy = stoi_scores(s + rng.normal(0, 1.0, len(s)), s, rate)
    assert clean[0] > 0.99 and clean[1] > 0.99
    assert noisy[0] < clean[0] and noisy[1] < clean[1]


def test_bootstrap_interval_contains_mean_and_shrinks_with_n():
    rng = np.random.default_rng(1)
    small = rng.normal(1.0, 1.0, 50)
    large = rng.normal(1.0, 1.0, 2000)
    m, lo, hi = bootstrap_ci(small)
    assert lo < m < hi
    _, lo2, hi2 = bootstrap_ci(large)
    assert (hi2 - lo2) < (hi - lo)
    assert lo2 < 1.0 < hi2
