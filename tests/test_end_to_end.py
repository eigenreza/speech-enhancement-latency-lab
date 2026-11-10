"""End-to-end check on two committed test clips: every own method improves SI-SDR.

Runs in CI without the datasets. The thresholds are deliberately loose: the test
guards against a broken chain (silence, misalignment, a wrong model), not against
small changes in quality.
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from selab.metrics import si_sdr
from selab.reference.classic import ClassicParams, ClassicSuppressor

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ["p232_112", "p257_026"]
MODEL = ROOT / "models" / "neural_mask_gru.onnx"


def load(name: str):
    clean, rate = sf.read(ROOT / "tests" / "data" / f"{name}_clean.wav", dtype="float32")
    noisy, _ = sf.read(ROOT / "tests" / "data" / f"{name}_noisy.wav", dtype="float32")
    assert rate == 16000
    return clean, noisy


@pytest.mark.parametrize("name", CLIPS)
def test_python_reference_wiener_improves(name):
    clean, noisy = load(name)
    out = ClassicSuppressor(params=ClassicParams(rule="wiener", dd_alpha=0.95, gain_floor=0.1)).process(noisy)
    assert si_sdr(out, clean) > si_sdr(noisy, clean) + 1.0


@pytest.mark.parametrize("name", CLIPS)
def test_cpp_methods_improve(name):
    core = pytest.importorskip("selab._core", reason="C++ module not built")
    clean, noisy = load(name)
    base = si_sdr(noisy, clean)
    for method in ("specsub", "wiener"):
        out = core.Processor(method).process(noisy)
        assert np.isfinite(out).all()
        assert si_sdr(out, clean) > base + 1.0, method
    if core.has_onnxruntime and MODEL.exists():
        out = core.Processor("neural", model=str(MODEL)).process(noisy)
        assert si_sdr(out, clean) > base + 3.0
