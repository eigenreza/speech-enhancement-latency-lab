"""All compared methods behind one call: noisy audio in, enhanced 16 kHz audio out.

Own methods run at 16 kHz through the C++ processors (the code that is benchmarked).
The 48 kHz reference models take the native 48 kHz input where it exists, and their
output is resampled to 16 kHz before scoring.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[3]
CLASSIC_PARAMS = ROOT / "config" / "classic.json"
NEURAL_MODEL = ROOT / "models" / "neural_mask_gru.onnx"


@dataclass
class Method:
    name: str
    label: str
    native_rate: int
    run: Callable[[np.ndarray, np.ndarray | None], np.ndarray]
    latency_ms: float
    extra: object = None  # the underlying model object, where one exists


def _to16(y48: np.ndarray, n: int) -> np.ndarray:
    y = resample_poly(y48, 1, 3).astype(np.float32)
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def _to48(x16: np.ndarray) -> np.ndarray:
    return resample_poly(x16, 3, 1).astype(np.float32)


def classic_params() -> dict:
    return json.loads(CLASSIC_PARAMS.read_text()) if CLASSIC_PARAMS.exists() else {"specsub": {}, "wiener": {}}


def build_methods(names: list[str] | None = None, classic: dict | None = None) -> dict[str, Method]:
    from selab import _core

    classic = classic or classic_params()
    methods: dict[str, Method] = {}

    def cpp16(method: str, **options):
        def run(noisy16, _noisy48):
            return _core.Processor(method, **options).process(np.asarray(noisy16, dtype=np.float32))
        latency = _core.Processor(method, **options)
        return run, 1000.0 * latency.latency_samples / latency.sample_rate

    methods["noisy"] = Method("noisy", "Noisy input", 16000, lambda x, _: np.asarray(x, dtype=np.float32), 0.0)
    run, lat = cpp16("specsub", **classic.get("specsub", {}))
    methods["specsub"] = Method("specsub", "Spectral subtraction", 16000, run, lat)
    run, lat = cpp16("wiener", **classic.get("wiener", {}))
    methods["wiener"] = Method("wiener", "Wiener filter", 16000, run, lat)
    if _core.has_onnxruntime and NEURAL_MODEL.exists():
        run, lat = cpp16("neural", model=str(NEURAL_MODEL))
        methods["neural"] = Method("neural", "Small neural model", 16000, run, lat)
    try:
        probe = _core.Processor("rnnoise")

        def rnnoise(noisy16, noisy48):
            x48 = noisy48 if noisy48 is not None else _to48(noisy16)
            return _to16(_core.Processor("rnnoise").process(np.asarray(x48, dtype=np.float32)), len(noisy16))

        methods["rnnoise"] = Method("rnnoise", "RNNoise", 48000, rnnoise, 1000.0 * probe.latency_samples / probe.sample_rate)
    except ValueError:
        pass
    from selab.refmodels.dfn3 import MODEL_DIR, DeepFilterNet3

    if MODEL_DIR.exists():
        dfn = DeepFilterNet3()

        def dfn3(noisy16, noisy48):
            x48 = noisy48 if noisy48 is not None else _to48(noisy16)
            return _to16(dfn.enhance(x48), len(noisy16))

        methods["dfn3"] = Method("dfn3", "DeepFilterNet3", 48000, dfn3, dfn.latency_ms, dfn)
    if names:
        methods = {k: v for k, v in methods.items() if k in names}
    return methods
