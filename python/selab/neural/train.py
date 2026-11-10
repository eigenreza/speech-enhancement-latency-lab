"""Train the small mask-estimation network on the Valentini training speakers.

Reproducible: fixed seeds, one config file, batches drawn in the main process from a
seeded generator. Resumable: the full training state is saved after every epoch and the
run continues from it when restarted. The best epoch on the development speakers (mean
SI-SDR) is kept separately.

    python -m selab.neural.train                # full run (resumes if a checkpoint exists)
    python -m selab.neural.train --dry-run 50   # time 50 steps and print an estimate
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from selab.neural.model import Enhancer, MaskGru, StreamingStft, parameter_count

ROOT = Path(__file__).resolve().parents[3]
PACKED = ROOT / "data" / "prepared" / "packed"
CONFIG = ROOT / "config" / "neural.json"
OUT = ROOT / "checkpoints" / "neural"
RATE = 16000


class PackedSplit:
    def __init__(self, split: str):
        self.clean = np.load(PACKED / f"{split}_clean.int16.npy", mmap_mode="r")
        self.noisy = np.load(PACKED / f"{split}_noisy.int16.npy", mmap_mode="r")
        self.offsets = np.load(PACKED / f"{split}_offsets.npy")

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @property
    def seconds(self) -> float:
        return float(self.offsets[-1]) / RATE

    def utterance(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.noisy[a:b].astype(np.float32) / 32768, self.clean[a:b].astype(np.float32) / 32768

    def batch(self, rng: np.random.Generator, size: int, length: int) -> tuple[np.ndarray, np.ndarray]:
        noisy = np.zeros((size, length), dtype=np.float32)
        clean = np.zeros((size, length), dtype=np.float32)
        for row, i in enumerate(rng.integers(0, len(self), size)):
            a, b = int(self.offsets[i]), int(self.offsets[i + 1])
            start = a + int(rng.integers(0, max(1, b - a - length + 1)))
            stop = min(b, start + length)
            noisy[row, : stop - start] = self.noisy[start:stop]
            clean[row, : stop - start] = self.clean[start:stop]
        return noisy / 32768, clean / 32768


def spectral_loss(est: torch.Tensor, ref: torch.Tensor, c: float, complex_weight: float) -> torch.Tensor:
    """Compressed magnitude loss plus compressed complex loss (common in speech enhancement)."""
    est_mag = est.abs().clamp_min(1e-8)
    ref_mag = ref.abs().clamp_min(1e-8)
    mag = torch.mean((est_mag**c - ref_mag**c) ** 2)
    cplx = torch.mean(torch.abs(est * est_mag ** (c - 1) - ref * ref_mag ** (c - 1)) ** 2)
    return mag + complex_weight * cplx


def batch_si_sdr(est: torch.Tensor, ref: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    mask = (torch.arange(est.shape[-1], device=est.device)[None, :] < lengths[:, None]).float()
    n = lengths.float()
    est = (est - (est * mask).sum(-1, keepdim=True) / n[:, None]) * mask
    ref = (ref - (ref * mask).sum(-1, keepdim=True) / n[:, None]) * mask
    alpha = (est * ref).sum(-1) / (ref.pow(2).sum(-1) + 1e-12)
    target = alpha[:, None] * ref
    noise = est - target
    return 10 * torch.log10((target.pow(2).sum(-1) + 1e-12) / (noise.pow(2).sum(-1) + 1e-12))


@torch.no_grad()
def evaluate(model: Enhancer, split: PackedSplit, device: torch.device, batch: int = 16) -> float:
    model.eval()
    order = sorted(range(len(split)), key=lambda i: split.offsets[i + 1] - split.offsets[i])
    scores = []
    for k in range(0, len(order), batch):
        items = [split.utterance(i) for i in order[k : k + batch]]
        lengths = torch.tensor([len(n) for n, _ in items])
        width = int(lengths.max())
        noisy = torch.zeros(len(items), width)
        clean = torch.zeros(len(items), width)
        for row, (n, c) in enumerate(items):
            noisy[row, : len(n)] = torch.from_numpy(n)
            clean[row, : len(c)] = torch.from_numpy(c)
        est, _ = model(noisy.to(device))
        scores.append(batch_si_sdr(est, clean.to(device), lengths.to(device)).cpu())
    model.train()
    return float(torch.cat(scores).mean())


@torch.no_grad()
def feature_stats(stft: StreamingStft, split: PackedSplit, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    noisy, _ = split.batch(rng, 256, int(4.0 * RATE))
    feats = MaskGru.features(stft.analyze(torch.from_numpy(noisy))).reshape(-1, stft.bins)
    return feats.mean(0), feats.std(0).clamp_min(1e-3)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", type=int, default=0, help="time this many steps, then stop")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = json.loads(CONFIG.read_text())
    tc = cfg["train"]
    seed_everything(cfg["seed"])
    device = torch.device(args.device)

    train, dev = PackedSplit("train"), PackedSplit("dev")
    stft = StreamingStft(**cfg["stft"])
    net = MaskGru(stft.bins, **cfg["model"])
    rng = np.random.default_rng(cfg["seed"])
    mean, std = feature_stats(stft, train, rng)
    net.feat_mean.copy_(mean)
    net.feat_std.copy_(std)
    model = Enhancer(stft, net).to(device)

    segment = int(tc["segment_seconds"] * RATE)
    steps_per_epoch = math.ceil(train.seconds / tc["segment_seconds"] / tc["batch_size"])
    total_steps = steps_per_epoch * tc["epochs"]
    opt = torch.optim.Adam(model.parameters(), lr=tc["learning_rate"])
    gamma = (tc["final_learning_rate"] / tc["learning_rate"]) ** (1 / max(1, total_steps))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)

    OUT.mkdir(parents=True, exist_ok=True)
    last, best = OUT / "last.pt", OUT / "best.pt"
    start_epoch, best_score, history = 0, -math.inf, []
    if last.exists() and not args.dry_run:
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_epoch, best_score, history = state["epoch"], state["best_score"], state["history"]
        print(f"resuming after epoch {start_epoch}", flush=True)

    print(
        f"params {parameter_count(net)}, train {train.seconds / 3600:.2f} h in {len(train)} utterances, "
        f"dev {len(dev)} utterances, {steps_per_epoch} steps per epoch, device {device}",
        flush=True,
    )

    model.train()
    for epoch in range(start_epoch, tc["epochs"]):
        epoch_rng = np.random.default_rng([cfg["seed"], epoch])
        t0, losses = time.perf_counter(), []
        steps = args.dry_run or steps_per_epoch
        for step in range(steps):
            noisy, clean = train.batch(epoch_rng, tc["batch_size"], segment)
            noisy, clean = torch.from_numpy(noisy).to(device), torch.from_numpy(clean).to(device)
            _, est_spec = model(noisy)
            loss = spectral_loss(est_spec, stft.analyze(clean), tc["compression"], tc["complex_weight"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            sched.step()
            losses.append(loss.item())
            if args.dry_run and step == 4:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_warm = time.perf_counter()
        if args.dry_run:
            if device.type == "cuda":
                torch.cuda.synchronize()
            per_step = (time.perf_counter() - t_warm) / (steps - 5)
            t1 = time.perf_counter()
            score = evaluate(model, dev, device)
            eval_s = time.perf_counter() - t1
            epoch_s = per_step * steps_per_epoch + eval_s
            print(
                f"dry run: {per_step * 1000:.1f} ms per step, dev evaluation {eval_s:.1f} s, "
                f"about {epoch_s / 60:.1f} min per epoch, {epoch_s * tc['epochs'] / 3600:.2f} h for "
                f"{tc['epochs']} epochs (dev SI-SDR after {steps} steps: {score:.2f} dB)",
                flush=True,
            )
            return 0
        score = evaluate(model, dev, device)
        elapsed = time.perf_counter() - t0
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "dev_si_sdr": score, "seconds": round(elapsed, 1)})
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch + 1, "dev_si_sdr": score}, best)
        torch.save(
            {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch + 1,
             "best_score": best_score, "history": history},
            last,
        )
        print(f"epoch {epoch + 1}/{tc['epochs']}: loss {np.mean(losses):.4f}, dev SI-SDR {score:.2f} dB, {elapsed:.0f} s", flush=True)

    manifest = {
        "stage": "train",
        "config_sha256": file_sha256(CONFIG),
        "data_manifest_sha256": file_sha256(ROOT / "data" / "prepared" / "stage_prepare.json"),
        "parameters": parameter_count(net),
        "best_dev_si_sdr": best_score,
        "history": history,
    }
    (OUT / "stage_train.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
