"""Export one step of the trained network to ONNX for frame-by-frame inference.

The exported graph maps (log power [1, 1, F], GRU state [L, 1, H]) to (mask [1, 1, F],
new GRU state). STFT settings and sizes are stored as model metadata, which the C++
processor reads. The export is checked against PyTorch on random input.

    python -m selab.neural.export [--checkpoint checkpoints/neural/best.pt] [--out models/neural_mask_gru.onnx]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from selab.neural.model import MaskGru, StreamingStft

ROOT = Path(__file__).resolve().parents[3]


class Step(nn.Module):
    def __init__(self, net: MaskGru):
        super().__init__()
        self.net = net

    def forward(self, logpow: torch.Tensor, state: torch.Tensor):
        mask, new_state = self.net(logpow, state)
        return mask, new_state


def load_network(checkpoint: Path) -> tuple[MaskGru, dict]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    stft = StreamingStft(**cfg["stft"])
    net = MaskGru(stft.bins, **cfg["model"])
    prefix = "net."
    net.load_state_dict({k[len(prefix) :]: v for k, v in state["model"].items() if k.startswith(prefix)})
    return net.eval(), cfg


def export(checkpoint: Path, out: Path) -> None:
    net, cfg = load_network(checkpoint)
    step = Step(net).eval()
    bins, layers, hidden = net.bins, net.layers, net.hidden
    logpow = torch.randn(1, 1, bins)
    state = torch.zeros(layers, 1, hidden)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        step, (logpow, state), str(out), input_names=["logpow", "state"], output_names=["mask", "state_out"],
        opset_version=17, dynamo=False,
    )
    model = onnx.load(str(out))
    meta = {"sample_rate": 16000, "layers": layers, "hidden": hidden, **cfg["stft"]}
    for key, value in meta.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, str(value)
    model.producer_name = "selab"
    onnx.save(model, str(out))

    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    h_t = torch.zeros(layers, 1, hidden)
    h_o = np.zeros((layers, 1, hidden), dtype=np.float32)
    worst = 0.0
    for _ in range(50):
        x = rng.normal(0, 3, (1, 1, bins)).astype(np.float32)
        with torch.no_grad():
            m_t, h_t = step(torch.from_numpy(x), h_t)
        m_o, h_o = session.run(None, {"logpow": x, "state": h_o})
        worst = max(worst, float(np.max(np.abs(m_o - m_t.numpy()))))
    if worst > 1e-4:
        raise RuntimeError(f"ONNX and PyTorch disagree: max mask difference {worst}")
    print(f"exported {out.name} ({out.stat().st_size / 1e6:.2f} MB), max mask difference {worst:.2e}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "neural" / "best.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "neural_mask_gru.onnx")
    args = parser.parse_args()
    export(args.checkpoint, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
