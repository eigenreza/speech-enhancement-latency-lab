"""Pure-Python reference of the classic noise suppressors.

Mirrors the C++ processors step by step in float64 NumPy: square-root Hann STFT with
overlap-add, minimum-statistics noise tracking, and the spectral subtraction and Wiener
(decision-directed) gain rules. Tests check that both give the same output to numerical
tolerance. Being pure Python, it also runs where the C++ module is not built.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


@dataclass
class StftConfig:
    sample_rate: int = 16000
    window: int = 320
    hop: int = 160
    nfft: int = 512


@dataclass
class TrackerParams:
    smoothing: float = 0.85
    window_seconds: float = 1.5
    subwindows: int = 6
    bias: float = 2.1


@dataclass
class ClassicParams:
    rule: str = "wiener"  # "wiener" or "specsub"
    tracker: TrackerParams = field(default_factory=TrackerParams)
    oversubtraction: float = 2.0
    dd_alpha: float = 0.98
    gain_floor: float = 0.1


def sqrt_hann(n: int) -> np.ndarray:
    i = np.arange(n)
    return np.sqrt(0.5 - 0.5 * np.cos(2.0 * np.pi * i / n))


class Stft:
    def __init__(self, cfg: StftConfig):
        if cfg.window != 2 * cfg.hop or cfg.nfft < cfg.window:
            raise ValueError("STFT needs window == 2 * hop and nfft >= window")
        self.cfg = cfg
        self.win = sqrt_hann(cfg.window)
        self.bins = cfg.nfft // 2 + 1
        self.reset()

    def reset(self) -> None:
        self.inp = np.zeros(self.cfg.window)
        self.out = np.zeros(self.cfg.window)

    def analyze(self, block: np.ndarray) -> np.ndarray:
        h = self.cfg.hop
        self.inp = np.concatenate([self.inp[h:], block])
        return np.fft.rfft(self.inp * self.win, n=self.cfg.nfft)

    def synthesize(self, spectrum: np.ndarray) -> np.ndarray:
        h, w = self.cfg.hop, self.cfg.window
        frame = np.fft.irfft(spectrum, n=self.cfg.nfft)[:w]
        self.out += frame * self.win
        result = self.out[:h].copy()
        self.out = np.concatenate([self.out[h:], np.zeros(h)])
        return result


class NoiseTracker:
    """Minimum statistics with fixed smoothing and a constant bias factor."""

    def __init__(self, bins: int, frames_per_second: float, p: TrackerParams):
        self.p = p
        self.bins = bins
        self.subwindow_frames = max(1, int(round(p.window_seconds * frames_per_second / p.subwindows)))
        self.reset()

    def reset(self) -> None:
        self.first = True
        self.frame_in_sub = 0
        self.ring_pos = 0
        self.smoothed = np.zeros(self.bins)
        self.current_min = np.full(self.bins, np.inf)
        self.ring = np.full((self.p.subwindows, self.bins), np.inf)

    def update(self, power: np.ndarray) -> np.ndarray:
        a = self.p.smoothing
        self.smoothed = power.copy() if self.first else a * self.smoothed + (1 - a) * power
        self.first = False
        self.current_min = np.minimum(self.current_min, self.smoothed)
        noise = self.p.bias * np.minimum(self.current_min, self.ring.min(axis=0))
        self.frame_in_sub += 1
        if self.frame_in_sub == self.subwindow_frames:
            self.ring[self.ring_pos] = self.current_min
            self.current_min = np.full(self.bins, np.inf)
            self.ring_pos = (self.ring_pos + 1) % self.p.subwindows
            self.frame_in_sub = 0
        return noise


def spectral_subtraction_gain(noisy_power, noise_power, oversubtraction, gain_floor):
    g2 = 1.0 - oversubtraction * noise_power / (noisy_power + EPS)
    return np.sqrt(np.maximum(g2, gain_floor**2))


def wiener_gain(a_priori_snr, gain_floor):
    return np.maximum(a_priori_snr / (1.0 + a_priori_snr), gain_floor)


class ClassicSuppressor:
    def __init__(self, stft: StftConfig | None = None, params: ClassicParams | None = None):
        self.cfg = stft or StftConfig()
        self.p = params or ClassicParams()
        self.stft = Stft(self.cfg)
        self.tracker = NoiseTracker(self.stft.bins, self.cfg.sample_rate / self.cfg.hop, self.p.tracker)
        self.reset()

    @property
    def hop(self) -> int:
        return self.cfg.hop

    @property
    def delay_samples(self) -> int:
        return self.cfg.window - self.cfg.hop

    def reset(self) -> None:
        self.stft.reset()
        self.tracker.reset()
        self.prev_gain = np.ones(self.stft.bins)
        self.prev_posterior = np.ones(self.stft.bins)

    def gains(self, power: np.ndarray, noise: np.ndarray) -> np.ndarray:
        if self.p.rule == "specsub":
            return spectral_subtraction_gain(power, noise, self.p.oversubtraction, self.p.gain_floor)
        posterior = power / (noise + EPS)
        previous = self.prev_gain**2 * self.prev_posterior
        prior = self.p.dd_alpha * previous + (1 - self.p.dd_alpha) * np.maximum(posterior - 1.0, 0.0)
        gain = wiener_gain(prior, self.p.gain_floor)
        self.prev_gain, self.prev_posterior = gain, posterior
        return gain

    def process_block(self, block: np.ndarray) -> np.ndarray:
        spectrum = self.stft.analyze(np.asarray(block, dtype=np.float64))
        power = np.abs(spectrum) ** 2
        noise = self.tracker.update(power)
        return self.stft.synthesize(spectrum * self.gains(power, noise))

    def process(self, signal: np.ndarray, align: bool = True) -> np.ndarray:
        """Streams a signal hop by hop. With align=True the delay is removed."""
        x = np.asarray(signal, dtype=np.float64)
        h, d = self.hop, (self.delay_samples if align else 0)
        blocks = -(-(len(x) + d) // h)
        padded = np.zeros(blocks * h)
        padded[: len(x)] = x
        out = np.concatenate([self.process_block(padded[b * h : (b + 1) * h]) for b in range(blocks)])
        return out[d : d + len(x)]
