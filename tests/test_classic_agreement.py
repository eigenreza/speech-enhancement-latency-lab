"""The C++ processors and the pure-Python reference give the same output."""

import numpy as np
import pytest

from selab.reference.classic import ClassicParams, ClassicSuppressor, StftConfig, Stft

core = pytest.importorskip("selab._core", reason="C++ module not built")


def make_signal(seconds=4.0, rate=16000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    gate = (np.floor(t / 0.5) % 2).astype(float)
    tone = 0.2 * gate * np.sin(2 * np.pi * 440 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    noise = rng.normal(0, 0.02, len(t)) * (1 + 0.5 * np.sin(2 * np.pi * 0.25 * t))
    return (tone + noise).astype(np.float32)


@pytest.mark.parametrize("rule", ["wiener", "specsub"])
@pytest.mark.parametrize("stft", [StftConfig(), StftConfig(16000, 512, 256, 512)])
def test_cpp_matches_python_reference(rule, stft):
    x = make_signal()
    params = ClassicParams(rule=rule, oversubtraction=1.5, dd_alpha=0.97, gain_floor=0.15)
    ref = ClassicSuppressor(stft, params).process(x)
    cpp = core.Processor(
        rule, window=stft.window, hop=stft.hop, nfft=stft.nfft, oversubtraction=1.5, dd_alpha=0.97, gain_floor=0.15
    ).process(x)
    assert cpp.shape == ref.shape
    err = np.max(np.abs(cpp - ref))
    assert err < 1e-4 * np.max(np.abs(x)), err


def test_passthrough_reconstructs_input():
    x = make_signal(seconds=1.0)
    y = core.Processor("passthrough").process(x)
    d = Stft(StftConfig()).cfg.window
    np.testing.assert_allclose(y[d:-d], x[d:-d], atol=1e-5)


def test_processor_reports_latency():
    p = core.Processor("wiener")
    assert (p.sample_rate, p.hop, p.delay_samples, p.latency_samples) == (16000, 160, 160, 320)


def test_unknown_option_is_rejected():
    with pytest.raises(ValueError):
        core.Processor("wiener", not_a_setting=1.0)
