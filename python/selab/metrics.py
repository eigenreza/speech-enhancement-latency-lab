"""Speech quality metrics and paired bootstrap confidence intervals.

SI-SDR (scale-invariant signal-to-distortion ratio, Le Roux et al., 2019) is implemented
here. STOI and ESTOI (short-time objective intelligibility and its extended version) come
from pystoi.
"""

from __future__ import annotations

import numpy as np
from pystoi import stoi


def si_sdr(estimate: np.ndarray, reference: np.ndarray, eps: float = 1e-12) -> float:
    """SI-SDR in dB. Both signals are made zero-mean; the estimate may have any scale.

    The reference is scaled to best match the estimate (alpha = <s', s> / <s, s>); the
    rest of the estimate counts as distortion.
    """
    s = np.asarray(reference, dtype=np.float64)
    e = np.asarray(estimate, dtype=np.float64)
    if s.shape != e.shape:
        raise ValueError(f"shape mismatch: {e.shape} vs {s.shape}")
    s = s - s.mean()
    e = e - e.mean()
    alpha = np.dot(e, s) / (np.dot(s, s) + eps)
    target = alpha * s
    distortion = e - target
    return float(10.0 * np.log10((np.dot(target, target) + eps) / (np.dot(distortion, distortion) + eps)))


def stoi_scores(estimate: np.ndarray, reference: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Returns (STOI, ESTOI)."""
    e = np.asarray(estimate, dtype=np.float64)
    s = np.asarray(reference, dtype=np.float64)
    return float(stoi(s, e, sample_rate, extended=False)), float(stoi(s, e, sample_rate, extended=True))


def all_metrics(estimate: np.ndarray, reference: np.ndarray, sample_rate: int) -> dict[str, float]:
    st, est = stoi_scores(estimate, reference, sample_rate)
    return {"si_sdr": si_sdr(estimate, reference), "stoi": st, "estoi": est}


def bootstrap_ci(values: np.ndarray, n_resamples: int = 10000, level: float = 0.95, seed: int = 0):
    """Mean and percentile bootstrap interval over items (for example utterances).

    For a paired comparison, pass the per-item differences between two methods.
    """
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_resamples, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(v.mean()), float(lo), float(hi)
