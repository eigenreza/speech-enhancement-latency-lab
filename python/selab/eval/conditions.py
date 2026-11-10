"""Test conditions: the official Valentini test set and two controlled sweeps.

Noise sweep: test utterances mixed with DEMAND noise from environments never used in
training, at 0, 5, 10 and 15 dB SNR. The environments are split into stationary and
non-stationary by a measured stationarity index (see `stationarity_index`).

Reverberation sweep: test utterances convolved with simulated room impulse responses
(pyroomacoustics, image-source method) at RT60 0.2, 0.4 and 0.7 s, plus an anechoic
point, with held-out noise at 10 dB SNR. The reference is the dry speech, aligned to the
direct path, so the score shows how much reverberation remains in the output.

Every mixture is generated from a fixed seed, so the sweeps are identical on every run.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
RATE = 16000
SWEEP_UTTERANCES = 120
SNRS_DB = (0, 5, 10, 15)
RT60S = (0.0, 0.2, 0.4, 0.7)
REVERB_SNR_DB = 10
NOISE_CONFIG = json.loads((ROOT / "config" / "noise.json").read_text())


@dataclass
class Item:
    set: str
    key: str            # unique per item within the set
    utterance: str
    speaker: str
    noise: str
    category: str
    snr_db: float
    rt60_s: float
    seed: int


def stationarity_index(x: np.ndarray, rate: int = RATE) -> float:
    """Mean over 16 log-spaced bands (100 Hz to 7.9 kHz) of the standard deviation over
    time of the band level in dB, with levels averaged over 128 ms. Higher means the
    noise level changes more over time. White Gaussian noise scores about 1.2."""
    f, _, z = stft(x, rate, nperseg=512, noverlap=0)
    p = np.abs(z) ** 2
    edges = np.geomspace(100, 7900, 17)
    bands = np.array([p[(f >= a) & (f < b)].sum(0) for a, b in zip(edges[:-1], edges[1:])])
    n = bands.shape[1] // 4 * 4
    levels = 10 * np.log10(bands[:, :n].reshape(16, -1, 4).mean(2) + 1e-12)
    return float(np.mean(np.std(levels, axis=1)))


def demand_noise(env: str) -> np.ndarray:
    x, rate = sf.read(DATA / "extracted" / "demand" / env / "ch01.wav", dtype="float32")
    assert rate == RATE
    return x


def select_sweep_noises() -> dict:
    """Rank the held-out environments by stationarity; take the 3 lowest and 3 highest."""
    scores = {env: round(stationarity_index(demand_noise(env)[: RATE * 120]), 3)
              for env in NOISE_CONFIG["sweep_candidate_environments"]}
    ranked = sorted(scores, key=scores.get)
    return {"index": scores, "stationary": ranked[:3], "non_stationary": ranked[-3:]}


def test_rows() -> list[dict]:
    return list(csv.DictReader((DATA / "prepared" / "manifests" / "test.csv").open(encoding="utf-8")))


def sweep_rows() -> list[dict]:
    rows = test_rows()
    idx = np.random.default_rng(7).choice(len(rows), SWEEP_UTTERANCES, replace=False)
    return [rows[i] for i in sorted(idx)]


def build_items(selection: dict) -> list[Item]:
    items = []
    for r in test_rows():
        items.append(Item("test", r["id"], r["id"], r["speaker"], r["noise"], "", float(r["snr_db"]), 0.0, 0))
    category = {env: "stationary" for env in selection["stationary"]}
    category.update({env: "non_stationary" for env in selection["non_stationary"]})
    envs = selection["stationary"] + selection["non_stationary"]
    rows = sweep_rows()
    for u, r in enumerate(rows):
        for e, env in enumerate(envs):
            for snr in SNRS_DB:
                seed = 100000 + 1000 * u + 10 * e + SNRS_DB.index(snr)
                items.append(Item("noise_sweep", f"{r['id']}_{env}_{snr}", r["id"], r["speaker"], env, category[env],
                                  float(snr), 0.0, seed))
        env = envs[u % len(envs)]
        for k, rt60 in enumerate(RT60S):
            seed = 500000 + 1000 * u + k
            items.append(Item("reverb_sweep", f"{r['id']}_rt{rt60}", r["id"], r["speaker"], env, category[env],
                              float(REVERB_SNR_DB), rt60, seed))
    return items


def _mix(speech: np.ndarray, noise_track: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    start = int(rng.integers(0, len(noise_track) - len(speech)))
    noise = noise_track[start : start + len(speech)].astype(np.float64)
    gain = np.sqrt(np.mean(speech**2) / (np.mean(noise**2) + 1e-12) / 10 ** (snr_db / 10))
    return speech + gain * noise


def _room_rir(rt60: float, rng: np.random.Generator) -> np.ndarray:
    import pyroomacoustics as pra

    dims = np.array([rng.uniform(4, 8), rng.uniform(3, 6), rng.uniform(2.5, 3.5)])
    absorption, max_order = pra.inverse_sabine(rt60, dims)
    room = pra.ShoeBox(dims, fs=RATE, materials=pra.Material(absorption), max_order=max_order)
    mic = np.array([rng.uniform(1, dims[0] - 1), rng.uniform(1, dims[1] - 1), 1.0])
    angle, distance = rng.uniform(0, 2 * np.pi), rng.uniform(1.0, 2.5)
    src = mic + np.array([np.cos(angle) * distance, np.sin(angle) * distance, 0.4])
    src = np.clip(src, 0.3, dims - 0.3)
    room.add_source(src)
    room.add_microphone(mic)
    room.compute_rir()
    return np.asarray(room.rir[0][0], dtype=np.float64)


def load_item(item: Item, cache: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Returns (noisy 16 kHz, reference 16 kHz, noisy 48 kHz or None)."""
    if item.set == "test":
        r = cache.setdefault("test_rows", {x["id"]: x for x in test_rows()})[item.utterance]
        clean, _ = sf.read(DATA / r["clean"], dtype="float32")
        noisy, _ = sf.read(DATA / r["noisy"], dtype="float32")
        noisy48, _ = sf.read(DATA / r["noisy_48k"], dtype="float32")
        return noisy, clean, noisy48
    rows = cache.setdefault("test_rows", {x["id"]: x for x in test_rows()})
    clean, _ = sf.read(DATA / rows[item.utterance]["clean"], dtype="float64")
    track = cache.setdefault(item.noise, None)
    if track is None:
        track = cache[item.noise] = demand_noise(item.noise)
    rng = np.random.default_rng(item.seed)
    if item.set == "noise_sweep":
        noisy = _mix(clean, track, item.snr_db, rng)
        reference = clean
    else:
        if item.rt60_s > 0:
            rir = _room_rir(item.rt60_s, rng)
            direct = int(np.argmax(np.abs(rir)))
            wet = np.convolve(clean, rir)[direct : direct + len(clean)]
        else:
            wet = clean
        noisy = _mix(wet, track, item.snr_db, rng)
        reference = clean
    peak = np.max(np.abs(noisy))
    scale = 0.9 / peak if peak > 0.9 else 1.0  # avoid clipping in the rare loud mixture
    return (noisy * scale).astype(np.float32), (reference * scale).astype(np.float32), None
