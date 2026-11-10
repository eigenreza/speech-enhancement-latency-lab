"""Simulated echo scenarios and evaluation of the echo canceller.

Each scenario is a 24 s call in a simulated room (pyroomacoustics, image-source method):
the far-end talker plays from a loudspeaker near the microphone, the near-end talker
sits further away. Timeline: far end only (0 to 8 s), double talk (8 to 14 s), near end
only (14 to 18 s), far end only again (18 to 24 s). Far-end and near-end talkers are
different test speakers. Each scenario is run with a linear loudspeaker and with mild
loudspeaker saturation (tanh soft clipping).

Measured per scenario and variant: ERLE (echo return loss enhancement) during far-end
single talk and during double talk, ERLE over time, and SI-SDR and ESTOI of the output
against the near-end speech during double talk.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
import soundfile as sf

from selab.metrics import si_sdr, stoi_scores

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
RATE = 16000
SEGMENTS = {"far1": (0.0, 8.0), "double": (8.0, 14.0), "near": (14.0, 18.0), "far2": (18.0, 24.0)}
DURATION = 24.0
FRAME = int(0.1 * RATE)  # ERLE-over-time resolution

VARIANTS = {
    "mic": None,
    "linear_no_dtd": {"post_filter": False, "double_talk_detector": False},
    "linear": {"post_filter": False, "double_talk_detector": True},
    "linear_postfilter": {"post_filter": True, "double_talk_detector": True},
}


def _speech_stream(rows: list[dict], rng: np.random.Generator, seconds: float, log: list | None = None) -> np.ndarray:
    """Concatenate random utterances of one speaker until `seconds` are filled.
    If `log` is given, (utterance id, start sample, length) of each utterance is appended to it."""
    out, n = [], int(seconds * RATE)
    while sum(len(x) for x in out) < n:
        r = rows[int(rng.integers(len(rows)))]
        x, _ = sf.read(DATA / r["clean"], dtype="float32")
        if log is not None:
            log.append((r["id"], sum(len(y) for y in out), len(x)))
        out.append(x)
    x = np.concatenate(out)[:n]
    return x / (np.sqrt(np.mean(x**2)) + 1e-9)


def _room(rng: np.random.Generator):
    dims = np.array([rng.uniform(4, 7), rng.uniform(3, 5), rng.uniform(2.5, 3.2)])
    rt60 = rng.uniform(0.2, 0.5)
    absorption, max_order = pra.inverse_sabine(rt60, dims)
    room = pra.ShoeBox(dims, fs=RATE, materials=pra.Material(absorption), max_order=max_order)
    mic = np.array([rng.uniform(1, dims[0] - 1), rng.uniform(1, dims[1] - 1), rng.uniform(0.8, 1.2)])
    direction = rng.normal(size=2)
    direction /= np.linalg.norm(direction)
    speaker = mic + np.array([*(direction * rng.uniform(0.2, 0.5)), rng.uniform(-0.1, 0.1)])
    angle = rng.uniform(0, 2 * np.pi)
    talker = mic + np.array([np.cos(angle), np.sin(angle), 0.0]) * rng.uniform(0.6, 1.5) + [0, 0, 0.3]
    for p in (speaker, talker):
        np.clip(p, 0.3, dims - 0.3, out=p)
    room.add_source(speaker)
    room.add_source(talker)
    room.add_microphone(mic)
    room.compute_rir()
    return room.rir[0][0], room.rir[0][1], float(rt60)


def build_scenario(index: int, far_rows: list[dict], near_rows: list[dict]) -> dict:
    rng = np.random.default_rng(1000 + index)
    n = int(DURATION * RATE)
    far_log: list = []
    near_log: list = []
    far = 0.1 * _speech_stream(far_rows, rng, DURATION, far_log)  # -20 dBFS RMS
    near = np.zeros(n, dtype=np.float32)
    a, b = (int(t * RATE) for t in (SEGMENTS["double"][0], SEGMENTS["near"][1]))
    near[a:b] = _speech_stream(near_rows, rng, (b - a) / RATE, near_log)
    a2, b2 = (int(t * RATE) for t in SEGMENTS["near"])
    far[a2:b2] = 0.0  # far end silent while only the near end talks
    rir_speaker, rir_talker, rt60 = _room(rng)
    ser_db = rng.uniform(-5, 5)  # near-end speech to echo level during double talk
    result = {"index": index, "rt60_s": rt60, "ser_db": float(ser_db), "far": far,
              "utterances": {"far": far_log, "near": [(u, start + a, length) for u, start, length in near_log]}}
    near_mic = np.convolve(near, rir_talker)[:n]
    for condition in ("linear", "nonlinear"):
        driven = far if condition == "linear" else np.tanh(3.0 * far) / 3.0
        echo = np.convolve(driven, rir_speaker)[:n]
        da, db_ = (int(t * RATE) for t in SEGMENTS["double"])
        echo_rms = np.sqrt(np.mean(echo[da:db_] ** 2)) + 1e-12
        near_rms = np.sqrt(np.mean(near_mic[da:db_] ** 2)) + 1e-12
        near_scaled = near_mic * (echo_rms / near_rms) * 10 ** (ser_db / 20)
        noise = rng.normal(0, 1, n) * echo_rms * 10 ** (-45 / 20)
        result[condition] = {
            "echo": echo.astype(np.float32),
            "near": near_scaled.astype(np.float32),
            "noise": noise.astype(np.float32),
            "mic": (echo + near_scaled + noise).astype(np.float32),
        }
    return result


def erle_db(echo: np.ndarray, residual: np.ndarray) -> float:
    return float(10 * np.log10((np.sum(echo.astype(np.float64) ** 2) + 1e-12) / (np.sum(residual.astype(np.float64) ** 2) + 1e-12)))


def erle_curve(echo: np.ndarray, residual: np.ndarray) -> np.ndarray:
    frames = len(echo) // FRAME
    e = echo[: frames * FRAME].reshape(frames, FRAME).astype(np.float64)
    r = residual[: frames * FRAME].reshape(frames, FRAME).astype(np.float64)
    pe, pr = (e**2).sum(1), (r**2).sum(1)
    curve = 10 * np.log10((pe + 1e-12) / (pr + 1e-12))
    curve[pe < 1e-3 * pe.max()] = np.nan  # no meaningful ERLE where the echo is 30 dB below its peak
    return curve


def evaluate(n_scenarios: int, out_dir: Path) -> None:
    from selab import _core

    rows = list(csv.DictReader((DATA / "prepared" / "manifests" / "test.csv").open(encoding="utf-8")))
    far_rows = [r for r in rows if r["speaker"] == "p232"]
    near_rows = [r for r in rows if r["speaker"] == "p257"]
    records, curves = [], {}
    for i in range(n_scenarios):
        sc = build_scenario(i, far_rows, near_rows)
        for condition in ("linear", "nonlinear"):
            sig = sc[condition]
            for variant, options in VARIANTS.items():
                if options is None:
                    out = sig["mic"]
                    dt = np.zeros_like(out, dtype=bool)
                else:
                    res = _core.run_echo_canceller(sig["mic"], sc["far"], **options)
                    out, dt = res["output"], res["double_talk"]
                residual = out - sig["near"] - sig["noise"]
                rec = {"scenario": i, "condition": condition, "variant": variant, "rt60_s": round(sc["rt60_s"], 3),
                       "ser_db": round(sc["ser_db"], 2)}
                for seg in ("far1", "double", "far2"):
                    a, b = (int(t * RATE) for t in SEGMENTS[seg])
                    if seg == "far1":
                        a = int(4.0 * RATE)  # after the first 4 s of convergence
                    rec[f"erle_{seg}_db"] = round(erle_db(sig["echo"][a:b], residual[a:b]), 3)
                a, b = (int(t * RATE) for t in SEGMENTS["double"])
                rec["near_si_sdr_db"] = round(si_sdr(out[a:b], sig["near"][a:b]), 3)
                st, est = stoi_scores(out[a:b], sig["near"][a:b], RATE)
                rec["near_stoi"], rec["near_estoi"] = round(st, 4), round(est, 4)
                rec["double_talk_detected"] = round(float(dt[a:b].mean()), 4)
                fa, fb = int(SEGMENTS["far1"][0] * RATE), int(SEGMENTS["far1"][1] * RATE)
                rec["double_talk_false_alarm"] = round(float(dt[fa:fb].mean()), 4)
                records.append(rec)
                curves.setdefault((condition, variant), []).append(erle_curve(sig["echo"], residual))
        print(f"echo scenario {i + 1}/{n_scenarios}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "echo_scenarios.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    t = (np.arange(int(DURATION * RATE) // FRAME) + 0.5) * FRAME / RATE
    with (out_dir / "echo_erle_curves.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "variant", "time_s", "erle_median_db", "erle_p25_db", "erle_p75_db"])
        for (condition, variant), cs in curves.items():
            if variant == "mic":
                continue
            stack = np.vstack(cs)
            with np.errstate(all="ignore"):
                med, p25, p75 = (np.nanpercentile(stack, q, axis=0) for q in (50, 25, 75))
            for k in range(len(t)):
                if np.isfinite(med[k]):
                    writer.writerow([condition, variant, round(t[k], 2), round(med[k], 2), round(p25[k], 2), round(p75[k], 2)])
    (out_dir / "echo_setup.json").write_text(json.dumps({
        "scenarios": n_scenarios, "sample_rate": RATE, "segments_s": SEGMENTS,
        "far_end_speaker": "p232", "near_end_speaker": "p257",
        "room": "pyroomacoustics shoebox, 4-7 m x 3-5 m x 2.5-3.2 m, RT60 0.2-0.5 s",
        "loudspeaker_to_mic_m": [0.2, 0.5], "talker_to_mic_m": [0.6, 1.5],
        "nonlinear_loudspeaker": "tanh(3x)/3 on far-end audio at -20 dBFS RMS",
        "near_to_echo_ratio_db": [-5, 5], "noise_below_echo_db": 45,
        "variants": {k: v for k, v in VARIANTS.items()},
    }, indent=2) + "\n", encoding="utf-8")
