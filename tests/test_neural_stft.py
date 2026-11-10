"""The training STFT matches the C++ and reference STFT used at inference time."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from selab.neural.model import Enhancer, MaskGru, StreamingStft  # noqa: E402
from selab.reference.classic import Stft, StftConfig  # noqa: E402


def test_training_stft_matches_streaming_reference_frames():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, 160 * 50)
    ref = Stft(StftConfig())
    frames = np.stack([ref.analyze(x[i * 160 : (i + 1) * 160]) for i in range(50)])
    got = StreamingStft().analyze(torch.from_numpy(x)[None]).numpy()[0]
    np.testing.assert_allclose(got, frames, atol=1e-5)


def test_training_stft_reconstructs_aligned_signal():
    x = torch.randn(2, 16000, dtype=torch.float64)
    stft = StreamingStft().double()
    y = stft.synthesize(stft.analyze(x), x.shape[-1])
    torch.testing.assert_close(y[:, :-320], x[:, :-320], atol=1e-6, rtol=0)  # window stored in float32


def test_enhancer_with_open_mask_returns_input():
    stft = StreamingStft()
    net = MaskGru()
    with torch.no_grad():
        net.out.weight.zero_()
        net.out.bias.fill_(30.0)  # sigmoid(30) is 1 to float precision
    x = torch.randn(1, 8000)
    y, _ = Enhancer(stft, net)(x)
    torch.testing.assert_close(y[:, :-320], x[:, :-320], atol=1e-5, rtol=0)


def test_cpp_neural_matches_pytorch(tmp_path):
    core = pytest.importorskip("selab._core")
    if not core.has_onnxruntime:
        pytest.skip("C++ module built without ONNX Runtime")
    from selab.neural.export import export, load_network

    torch.manual_seed(0)
    stft, net = StreamingStft(), MaskGru()
    torch.save({"model": Enhancer(stft, net).state_dict(), "config": {"stft": {"window": 320, "hop": 160, "nfft": 512},
                "model": {"hidden": 192, "layers": 2}}}, tmp_path / "m.pt")
    export(tmp_path / "m.pt", tmp_path / "m.onnx")
    x = np.random.default_rng(0).normal(0, 0.1, 16000).astype(np.float32)
    y_cpp = core.Processor("neural", model=str(tmp_path / "m.onnx")).process(x)
    net, _ = load_network(tmp_path / "m.pt")
    with torch.no_grad():
        y_torch, _ = Enhancer(StreamingStft(), net)(torch.from_numpy(x)[None])
    np.testing.assert_allclose(y_cpp, y_torch.numpy()[0], atol=1e-5)
