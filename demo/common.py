"""Shared pieces of the demo: header, method names and colors, data loading, charts."""

from __future__ import annotations

import csv
import gzip
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "demo" / "assets"
REPO_URL = "https://github.com/eigenreza/speech-enhancement-latency-lab"

METHODS = ["specsub", "wiener", "neural", "rnnoise", "dfn3"]
NAMES = {
    "clean": "Clean speech (reference)",
    "noisy": "Noisy input",
    "specsub": "Spectral subtraction",
    "wiener": "Wiener filter",
    "neural": "Small neural model",
    "rnnoise": "RNNoise",
    "dfn3": "DeepFilterNet3",
}
FAMILY = {"specsub": "Classic signal processing", "wiener": "Classic signal processing",
          "neural": "Small neural model (this project)", "rnnoise": "Open pretrained neural model",
          "dfn3": "Open pretrained neural model"}
FAMILY_COLORS = {"Classic signal processing": "#2a78d6", "Small neural model (this project)": "#eb6834",
                 "Open pretrained neural model": "#1baf7a"}
SHORT_FAMILY = {"specsub": "classic", "wiener": "classic", "neural": "neural, trained here",
                "rnnoise": "neural, open model", "dfn3": "neural, open model"}
SHAPES = {"specsub": "square", "wiener": "circle", "neural": "diamond", "rnnoise": "triangle-up", "dfn3": "triangle-down"}
NOISE_NAMES = {"bus": "Bus", "cafe": "Cafe (babble)", "living": "Living room", "office": "Office",
               "psquare": "Public square"}
ENVIRONMENT_NAMES = {"DLIVING": "living room", "DWASHING": "laundry room with a washing machine", "NFIELD": "open field",
                     "NPARK": "park", "NRIVER": "river bank", "OHALLWAY": "office hallway", "OOFFICE": "office",
                     "SPSQUARE": "public square", "TBUS": "bus"}


def method_info() -> dict[str, tuple[str, str]]:
    """One plain sentence and one technical sentence per method. Values come from config/ and results/."""
    classic = json.loads((ROOT / "config" / "classic.json").read_text(encoding="utf-8"))
    cost = summary()["cost"]["methods"]
    ss, wf = classic["specsub"], classic["wiener"]
    floor_db = lambda g: 20 * np.log10(g)  # noqa: E731
    return {
        "specsub": (
            "Estimates the background noise from the quietest moments of the recording, such as pauses between "
            "words, then subtracts that much noise from every frequency band of the sound.",
            f"Power spectral subtraction (Boll, 1979) with a minimum-statistics noise tracker; over-subtraction "
            f"{ss['oversubtraction']:g}, gain floor {floor_db(ss['gain_floor']):.0f} dB, tuned on development speakers."),
        "wiener": (
            "Uses the same noise estimate, but turns each frequency band down smoothly according to how much "
            "speech it probably holds. This is meant to leave fewer of the watery, chirping leftovers that plain "
            "subtraction tends to produce.",
            f"Wiener gain with a decision-directed a priori SNR (Ephraim and Malah, 1984), smoothing "
            f"{wf['dd_alpha']:g}, gain floor {floor_db(wf['gain_floor']):.0f} dB, same noise tracker."),
        "neural": (
            "A small neural network trained in this project on public recordings of noisy and clean speech. "
            "Every 10 ms it decides how far to turn down each frequency band.",
            f"Two GRU layers of 192 units predicting one gain per frequency bin from the log power spectrum; "
            f"{cost['neural']['parameters']:,} stored values; exported to ONNX and run frame by frame from C++ "
            f"with ONNX Runtime."),
        "rnnoise": (
            "A widely used open-source noise suppressor that combines classic signal processing with a neural "
            "network. Used as published.",
            f"RNNoise (Valin, 2018), current release with its published weights "
            f"({cost['rnnoise']['parameters']:,} weights), compiled into the same C++ interface; works at 48 kHz."),
        "dfn3": (
            f"A larger open-source neural model. It listens slightly ahead in time before deciding, which helps "
            f"quality but means it waits {cost['dfn3']['latency_ms']:.0f} ms before it can output sound. Used as "
            f"published.",
            f"DeepFilterNet3 (Schröter et al., 2023), published ONNX export ({cost['dfn3']['parameters']:,} "
            f"weights): band gains plus a complex deep filter on the low frequencies; works at 48 kHz."),
    }


GLOSSARY = [
    ("dB (decibel)", "A ratio on a logarithmic scale. A gain of +3 dB means the remaining noise and distortion "
     "carry about half as much energy as before; +10 dB means a tenth."),
    ("SNR", "Signal-to-noise ratio: how much louder the speech is than the noise. At 0 dB both are equally "
     "loud; at 15 dB the noise is clearly in the background."),
    ("SI-SDR", "Scale-invariant signal-to-distortion ratio, in dB: how close a recording is to the clean speech. "
     "It counts both leftover noise and damage done to the speech. Higher is better."),
    ("ESTOI", "Extended short-time objective intelligibility: a predicted score from 0 to 1 for how easy the "
     "speech is to understand. Higher is better. The charts show it as points from 0 to 100."),
    ("Latency", "How long a method waits before its output can start. It adds to the delay of the call, so "
     "less is better for conversation."),
    ("Real-time factor and CPU share", "Processing time divided by the length of the audio. A real-time factor "
     "of 0.01 means the method uses 1% of one processor core."),
    ("95% interval", "The range in which the true average very likely lies, given these test recordings. A "
     "narrow range means a precise result."),
    ("Spectrogram", "A picture of sound: time runs left to right, pitch goes up, darker means louder."),
    ("Reverberation", "Echoes of the voice off the walls of a room. RT60 is the time the echo takes to fade by "
     "60 dB: about 0.2 s in a small, well-damped room, 0.7 s or more in a large room with hard walls."),
    ("Echo canceller", "Removes the far-end caller's voice when it comes back from the loudspeaker into the "
     "microphone. ERLE (echo return loss enhancement) says how many dB quieter that echo becomes."),
    ("Double talk", "Both people speaking at once, the hardest moment for an echo canceller."),
]


def sidebar() -> None:
    info = method_info()
    with st.sidebar:
        with st.expander("The five methods", expanded=False):
            for m in METHODS:
                plain, detail = info[m]
                st.markdown(f"**{NAMES[m]}** ({SHORT_FAMILY[m]}). {plain}")
                st.caption(detail)
        with st.expander("Terms used here", expanded=False):
            for term, text in GLOSSARY:
                st.markdown(f"**{term}.** {text}")


# Where the audio comes from, for the "Where the audio comes from" lines of each page.
VALENTINI = ("the [Valentini noisy speech dataset](https://doi.org/10.7488/ds/2117) (University of Edinburgh, built "
             "on the VCTK corpus; CC BY 4.0)")
DEMAND = "the [DEMAND noise database](https://doi.org/10.5281/zenodo.1227121) (CC BY-SA 3.0)"
PYROOM = "[pyroomacoustics](https://github.com/LCAV/pyroomacoustics) (image-source method)"


def page(title: str, intro: tuple[str, str], guide: tuple[str, str], sources: list[tuple[str, str]] | None = None) -> None:
    """Page setup, header with the project line and repository link, two labelled intro paragraphs, where the
    audio comes from (speech, noise, room: only those present), and the sidebar with method descriptions and a
    glossary."""
    st.set_page_config(page_title=f"{title} · Speech Enhancement Latency Lab", layout="wide")
    st.markdown(
        f"<div style='font-size:0.9rem;color:#52514e;margin-bottom:0.2rem'>"
        f"Speech Enhancement Latency Lab: classic signal processing and small neural networks that remove "
        f"background noise from calls in real time, measured in C++. "
        f"<a href='{REPO_URL}' target='_blank'>Source code on GitHub</a></div>",
        unsafe_allow_html=True,
    )
    st.title(title)
    for heading, text in (intro, guide):
        st.markdown(f"**{heading}.** {text}")
    if sources:
        st.markdown("**Where the audio comes from.**\n" + "\n".join(f"- **{k}:** {v}" for k, v in sources))
    st.caption("New to the terms? Open **The five methods** and **Terms used here** in the menu on the left.")
    st.divider()
    sidebar()


# Data files are cached per file version (modification time), so a long-running app picks up new
# results and assets without a restart.
def _version(path: Path) -> int:
    return path.stat().st_mtime_ns


@lru_cache(maxsize=8)
def _json(path: Path, version: int) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def summary() -> dict:
    path = RESULTS / "summary.json"
    return _json(path, _version(path))


def manifest() -> dict:
    path = ASSETS / "manifest.json"
    return _json(path, _version(path))


@lru_cache(maxsize=16)
def _per_item(path: Path, version: int) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def per_item(name: str) -> list[dict]:
    path = RESULTS / "per_item" / f"{name}.csv.gz"
    return _per_item(path, _version(path))


def audio_bytes(rel: str) -> bytes:
    return (ASSETS / rel).read_bytes()


def spectrogram_png(rel: str) -> bytes:
    """A small log-magnitude spectrogram image of an asset file."""
    return _spectrogram_png(rel, _version(ASSETS / rel))


@st.cache_data(show_spinner=False)
def _spectrogram_png(rel: str, version: int) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf
    from scipy.signal import stft

    x, rate = sf.read(io.BytesIO(audio_bytes(rel)), dtype="float32")
    f, t, z = stft(x, rate, nperseg=512, noverlap=384)
    db = 20 * np.log10(np.abs(z) + 1e-6)
    fig, ax = plt.subplots(figsize=(3.2, 1.6), dpi=110)
    ax.pcolormesh(t, f / 1000, db, vmin=db.max() - 70, vmax=db.max(), cmap="Blues", shading="auto")
    ax.set_ylabel("kHz", fontsize=7)
    ax.set_xlabel("s", fontsize=7)
    ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()


def fmt_gain(c: dict, digits: int = 1, unit: str = " dB") -> str:
    return f"{c['mean']:+.{digits}f}{unit} (95% interval {c['lo']:+.{digits}f} to {c['hi']:+.{digits}f})"


def pareto_rows(gains: dict[str, dict], metric: str) -> list[dict]:
    """One row per method: cost from results/cost.json and the chosen gain with its interval.
    ESTOI gains are shown in points on a 0 to 100 scale (the 0 to 1 score times 100)."""
    cost = summary()["cost"]["methods"]
    scale = 100.0 if metric == "estoi" else 1.0
    rows = []
    for m in METHODS:
        g = gains[m][f"{metric}_gain"]
        rows.append({
            "method": NAMES[m], "family": FAMILY[m], "shape": SHAPES[m],
            "rtf": cost[m]["rtf"], "cpu_percent": 100 * cost[m]["rtf"], "latency_ms": cost[m]["latency_ms"],
            "gain": scale * g["mean"], "lo": scale * g["lo"], "hi": scale * g["hi"],
            "measured": "offline over whole files (lower bound)" if m == "dfn3" else "per 10 ms frame in C++",
        })
    return rows


def metric_label(metric: str) -> str:
    return "Quality gain (SI-SDR, dB)" if metric == "si_sdr" else "Intelligibility gain (ESTOI, points of 100)"


def pareto_chart(rows: list[dict], x: str, y_title: str):
    import altair as alt
    import pandas as pd

    df = pd.DataFrame(rows)
    lo_y = min(0.0, float(df["lo"].min()))
    hi_y = float(df["hi"].max())
    pad = 0.12 * (hi_y - lo_y)
    y_scale = alt.Scale(domain=[lo_y - pad / 2, hi_y + pad])
    if x == "cpu":
        x_enc = alt.X("cpu_percent:Q", title="Share of one CPU core in % (log scale; left is cheaper)",
                      scale=alt.Scale(type="log", domain=[float(df["cpu_percent"].min()) / 1.6,
                                                          float(df["cpu_percent"].max()) * 6]),
                      axis=alt.Axis(format="~g"))
    else:
        x_enc = alt.X("latency_ms:Q", title="Delay before output in ms (algorithmic latency; left is faster)",
                      scale=alt.Scale(domain=[0, float(df["latency_ms"].max()) + 25]))
    color = alt.Color("family:N", title=None, scale=alt.Scale(domain=list(FAMILY_COLORS), range=list(FAMILY_COLORS.values())),
                      legend=alt.Legend(orient="top", labelLimit=400))
    shape = alt.Shape("shape:N", scale=None)
    tooltip = [alt.Tooltip("method:N", title="Method"), alt.Tooltip("gain:Q", title=y_title, format="+.2f"),
               alt.Tooltip("lo:Q", title="95% interval, low", format="+.2f"),
               alt.Tooltip("hi:Q", title="95% interval, high", format="+.2f"),
               alt.Tooltip("latency_ms:Q", title="Delay before output (ms)"),
               alt.Tooltip("cpu_percent:Q", title="Share of one CPU core (%)", format=".2f"),
               alt.Tooltip("rtf:Q", title="Real-time factor", format=".4f"),
               alt.Tooltip("measured:N", title="Cost measured")]
    base = alt.Chart(df).encode(x=x_enc)
    bars = base.mark_rule(strokeWidth=2).encode(y=alt.Y("lo:Q", scale=y_scale), y2="hi:Q", color=color)
    points = base.mark_point(size=140, filled=True, stroke="#fcfcfb", strokeWidth=2).encode(
        y=alt.Y("gain:Q", title=y_title, scale=y_scale), color=color, shape=shape, tooltip=tooltip)
    # The two classic methods sit close together: one label above its point, one below.
    below = alt.datum.method == "Spectral subtraction"
    text = {"align": "left", "dx": 10, "fontSize": 12, "color": "#0b0b0b"}
    labels_up = base.transform_filter(~below).mark_text(dy=-10, **text).encode(y=alt.Y("gain:Q", scale=y_scale), text="method:N")
    labels_down = base.transform_filter(below).mark_text(dy=12, **text).encode(y=alt.Y("gain:Q", scale=y_scale), text="method:N")
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#52514e").encode(y=alt.Y("y:Q", scale=y_scale))
    chart = (zero + bars + points + labels_up + labels_down).properties(height=420)
    return chart.configure_axis(gridColor="#e4e3df").configure_view(strokeWidth=0)


def pareto_table(rows: list[dict], y_title: str):
    import pandas as pd

    return pd.DataFrame([{
        "Method": r["method"], y_title: round(r["gain"], 2), "95% interval": f"{r['lo']:+.2f} to {r['hi']:+.2f}",
        "Delay before output (ms)": r["latency_ms"], "Share of one CPU core (%)": round(r["cpu_percent"], 2),
        "Real-time factor": round(r["rtf"], 5), "Cost measured": r["measured"],
    } for r in rows])


MAX_UPLOAD_SECONDS = 20


def clean_upload(data: bytes) -> tuple[np.ndarray, np.ndarray, bool]:
    """Read an uploaded WAV file, keep the first channel and at most 20 s, resample to 16 kHz,
    and run the pure-Python Wiener filter with the tuned settings. Returns (input, output, truncated)."""
    import sys

    import soundfile as sf
    from scipy.signal import resample_poly

    sys.path.insert(0, str(ROOT / "python"))
    from selab.reference.classic import ClassicParams, ClassicSuppressor

    try:
        x, rate = sf.read(io.BytesIO(data), dtype="float64", always_2d=True)
    except (RuntimeError, sf.LibsndfileError) as error:
        raise ValueError("This file could not be read as WAV audio.") from error
    x = x[:, 0]
    truncated = len(x) > MAX_UPLOAD_SECONDS * rate
    x = x[: MAX_UPLOAD_SECONDS * rate]
    if len(x) < rate // 10:
        raise ValueError("This recording is too short.")
    if rate != 16000:
        g = int(np.gcd(int(rate), 16000))
        x = resample_poly(x, 16000 // g, int(rate) // g)
    tuned = json.loads((ROOT / "config" / "classic.json").read_text())["wiener"]
    y = ClassicSuppressor(params=ClassicParams(rule="wiener", **tuned)).process(x)
    return x, y, truncated


def wav_bytes(x: np.ndarray, rate: int = 16000) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1, 1).astype(np.float32), rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()
