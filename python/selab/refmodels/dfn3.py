"""DeepFilterNet3 (Schröter et al., 2023) from its published ONNX export.

The ONNX files hold the three networks (encoder, ERB-mask decoder, deep-filter decoder).
The surrounding signal processing follows the reference implementation: libdf STFT and
feature extraction at 48 kHz, features shifted by the 2-frame convolution look-ahead, an
ERB-band gain on the whole spectrum, and a 5-tap complex deep filter (2 frames of
look-ahead) on the lowest 96 bins.

It runs over a whole file at once. The model is causal apart from its fixed look-ahead,
so the output matches frame-by-frame processing. Algorithmic latency is 40 ms: a 20 ms
window plus 20 ms of look-ahead.
"""

from __future__ import annotations

import configparser
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from libdf import DF, erb, erb_norm, unit_norm

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "models" / "pretrained" / "DeepFilterNet3_onnx" / "export"
SAMPLE_RATE = 48000


def norm_alpha(sr: int, hop: int, tau: float) -> float:
    """Feature normalization decay, rounded as in the reference implementation."""
    raw = math.exp(-(hop / sr) / tau)
    precision, a = 3, 1.0
    while a >= 1.0:
        a = round(raw, precision)
        precision += 1
    return a


class DeepFilterNet3:
    latency_ms = 40.0

    def __init__(self, model_dir: Path = MODEL_DIR, threads: int = 1):
        cfg = configparser.ConfigParser()
        cfg.read(model_dir / "config.ini")
        df = cfg["df"]
        self.sr = df.getint("sr")
        self.fft_size = df.getint("fft_size")
        self.hop = df.getint("hop_size")
        self.nb_erb = df.getint("nb_erb")
        self.nb_df = df.getint("nb_df")
        self.df_order = df.getint("df_order")
        self.df_lookahead = df.getint("df_lookahead")
        self.conv_lookahead = cfg["deepfilternet"].getint("conv_lookahead")
        self.alpha = norm_alpha(self.sr, self.hop, df.getfloat("norm_tau"))
        self.min_nb_erb_freqs = df.getint("min_nb_erb_freqs")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.sessions = {
            name: ort.InferenceSession(str(model_dir / f"{name}.onnx"), options, providers=["CPUExecutionProvider"])
            for name in ("enc", "erb_dec", "df_dec")
        }

    def _state(self) -> DF:
        return DF(sr=self.sr, fft_size=self.fft_size, hop_size=self.hop, nb_bands=self.nb_erb,
                  min_nb_erb_freqs=self.min_nb_erb_freqs)

    def _shift(self, x: np.ndarray, axis: int) -> np.ndarray:
        """Drop the first `conv_lookahead` frames and append as many zero frames."""
        la = self.conv_lookahead
        pad = [(0, 0)] * x.ndim
        pad[axis] = (0, la)
        return np.pad(np.take(x, np.arange(la, x.shape[axis]), axis=axis), pad)

    def enhance(self, audio: np.ndarray) -> np.ndarray:
        """audio: mono float array at 48 kHz. Returns enhanced audio of the same length."""
        state = self._state()
        n = len(audio)
        x = np.pad(np.asarray(audio, dtype=np.float32), (0, self.fft_size))[None]
        spec = state.analysis(x)  # [1, T, F] complex64
        erb_feat = erb_norm(erb(spec, state.erb_widths()), self.alpha)[:, None]  # [1, 1, T, E]
        spec_feat = unit_norm(spec[..., : self.nb_df], self.alpha)  # [1, T, Fdf] complex
        spec_feat = np.stack([spec_feat.real, spec_feat.imag], axis=1).astype(np.float32)  # [1, 2, T, Fdf]

        feat_erb = self._shift(erb_feat.astype(np.float32), axis=2)
        feat_spec = self._shift(spec_feat, axis=2)
        e0, e1, e2, e3, emb, c0, _ = self.sessions["enc"].run(None, {"feat_erb": feat_erb, "feat_spec": feat_spec})
        (mask,) = self.sessions["erb_dec"].run(None, {"emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0})
        coefs = self.sessions["df_dec"].run(None, {"emb": emb, "c0": c0})[0]  # [1, T, Fdf, 2 * order]

        spec0 = spec[0]  # [T, F]
        gains = np.repeat(mask[0, 0], state.erb_widths().astype(np.int64), axis=-1)  # [T, F]
        enhanced = spec0 * gains

        t = spec0.shape[0]
        coefs = coefs[0].reshape(t, self.nb_df, self.df_order, 2)
        coefs = coefs[..., 0] + 1j * coefs[..., 1]  # [T, Fdf, order]
        past = self.df_order - 1 - self.df_lookahead
        padded = np.pad(spec0[:, : self.nb_df], ((past, self.df_lookahead), (0, 0)))
        filtered = np.zeros((t, self.nb_df), dtype=np.complex128)
        for k in range(self.df_order):
            filtered += padded[k : k + t] * coefs[:, :, k]
        enhanced[:, : self.nb_df] = filtered

        out = state.synthesis(enhanced[None].astype(np.complex64))[0]
        d = self.fft_size - self.hop
        return out[d : d + n].astype(np.float32)
