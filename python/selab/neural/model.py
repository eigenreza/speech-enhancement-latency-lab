"""Small causal mask-estimation network and the STFT it is trained with.

The STFT here matches the C++ chain sample for sample: a 20 ms square-root Hann window
at the start of a 512-point frame, a 10 ms hop, and overlap-add synthesis. So the model
sees in training exactly the features it sees when it runs frame by frame from C++.

Network: log power spectrum (257 bins) -> per-bin normalization -> linear layer -> two
GRU layers -> linear layer -> sigmoid mask (one gain per bin). It is causal: each output
frame depends only on the current and past frames.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class StreamingStft(nn.Module):
    def __init__(self, window: int = 320, hop: int = 160, nfft: int = 512):
        super().__init__()
        if window != 2 * hop or nfft < window:
            raise ValueError("needs window == 2 * hop and nfft >= window")
        self.window, self.hop, self.nfft = window, hop, nfft
        i = torch.arange(window, dtype=torch.float64)
        self.register_buffer("win", torch.sqrt(0.5 - 0.5 * torch.cos(2 * math.pi * i / window)).float())

    @property
    def bins(self) -> int:
        return self.nfft // 2 + 1

    @property
    def delay(self) -> int:
        return self.window - self.hop

    def analyze(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, N] -> complex spectrum [B, T, F]. Frame t ends at sample (t + 1) * hop."""
        padded = F.pad(x, (self.window - self.hop, 0))
        frames = padded.unfold(-1, self.window, self.hop) * self.win
        return torch.fft.rfft(frames, n=self.nfft)

    def synthesize(self, spec: torch.Tensor, length: int) -> torch.Tensor:
        """Overlap-add, then remove the chain delay so output aligns with the input."""
        frames = torch.fft.irfft(spec, n=self.nfft)[..., : self.window] * self.win  # [B, T, W]
        b, t, w = frames.shape
        out = F.fold(
            frames.transpose(1, 2), output_size=(1, (t - 1) * self.hop + w), kernel_size=(1, w), stride=(1, self.hop)
        ).reshape(b, -1)
        return out[:, self.delay : self.delay + length]


class MaskGru(nn.Module):
    def __init__(self, bins: int = 257, hidden: int = 192, layers: int = 2):
        super().__init__()
        self.bins, self.hidden, self.layers = bins, hidden, layers
        self.register_buffer("feat_mean", torch.zeros(bins))
        self.register_buffer("feat_std", torch.ones(bins))
        self.inp = nn.Linear(bins, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
        self.out = nn.Linear(hidden, bins)

    @staticmethod
    def features(spec: torch.Tensor) -> torch.Tensor:
        return torch.log(spec.real**2 + spec.imag**2 + 1e-10)

    def forward(self, logpow: torch.Tensor, state: torch.Tensor | None = None):
        """logpow: [B, T, F]. Returns mask [B, T, F] and the GRU state [layers, B, hidden]."""
        z = (logpow - self.feat_mean) / self.feat_std
        z = F.relu(self.inp(z))
        z, state = self.gru(z, state)
        return torch.sigmoid(self.out(z)), state


class Enhancer(nn.Module):
    """Noisy waveform -> enhanced waveform, for training and offline evaluation."""

    def __init__(self, stft: StreamingStft, net: MaskGru):
        super().__init__()
        self.stft, self.net = stft, net

    def forward(self, noisy: torch.Tensor):
        """Returns the enhanced waveform and the enhanced spectrum of the input frames.

        One extra hop of zeros is processed at the end, as the streaming chain does when
        it is flushed, so the last output samples are complete.
        """
        spec = self.stft.analyze(F.pad(noisy, (0, self.stft.hop)))
        mask, _ = self.net(self.net.features(spec))
        enhanced_spec = spec * mask
        return self.stft.synthesize(enhanced_spec, noisy.shape[-1]), enhanced_spec[:, :-1]


def parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
