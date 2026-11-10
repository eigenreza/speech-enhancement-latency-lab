"""Summaries with confidence intervals, figures and the README tables, from results/ only.

    python -m selab.eval.summarize            # write results/summary.json, docs/figures/, README tables
    python -m selab.eval.summarize --check    # fail if the README tables differ from results/

Uncertainty: 95% percentile bootstrap over utterances (10,000 resamples), on paired
per-utterance differences wherever two methods or a method and the noisy input are
compared. Echo results are bootstrapped over scenarios.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from selab.metrics import bootstrap_ci

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
README = ROOT / "README.md"

METHODS = ["specsub", "wiener", "neural", "rnnoise", "dfn3"]
LABELS = {
    "noisy": "Noisy input",
    "specsub": "Spectral subtraction",
    "wiener": "Wiener filter",
    "neural": "Small neural model (this project)",
    "rnnoise": "RNNoise",
    "dfn3": "DeepFilterNet3",
}
SHORT = {"specsub": "Spectral subtraction", "wiener": "Wiener filter", "neural": "Small neural model",
         "rnnoise": "RNNoise", "dfn3": "DeepFilterNet3", "noisy": "Noisy input"}
FAMILY = {"specsub": "classic", "wiener": "classic", "neural": "own", "rnnoise": "reference", "dfn3": "reference"}
MARKER = {"specsub": "s", "wiener": "o", "neural": "D", "rnnoise": "^", "dfn3": "v"}
LINESTYLE = {"specsub": (0, (4, 2)), "wiener": "solid", "neural": "solid", "rnnoise": (0, (4, 2)), "dfn3": "solid"}
ECHO_VARIANTS = {"linear_no_dtd": "Adaptive filter, no double-talk detector", "linear": "Adaptive filter",
                 "linear_postfilter": "Adaptive filter + post-filter"}

THEMES = {
    "light": {"surface": "#fcfcfb", "text": "#0b0b0b", "text2": "#52514e", "grid": "#e4e3df", "shade": "#ecebe7",
              "classic": "#2a78d6", "own": "#eb6834", "reference": "#1baf7a", "noisy": "#8b8a85",
              "series1": "#2a78d6", "series2": "#eb6834",
              "ramp": ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]},
    "dark": {"surface": "#1a1a19", "text": "#f0efec", "text2": "#c3c2b7", "grid": "#33332f", "shade": "#2a2a27",
             "classic": "#3987e5", "own": "#d95926", "reference": "#199e70", "noisy": "#8b8a85",
             "series1": "#3987e5", "series2": "#d95926",
             "ramp": ["#0d366b", "#184f95", "#256abf", "#2a78d6", "#5598e7", "#86b6ef", "#cde2fb"]},
}


# ---------------------------------------------------------------- loading and statistics

def read_csv(path: Path) -> list[dict]:
    if not path.exists() and path.with_suffix(path.suffix + ".gz").exists():
        path = path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pivot(rows: list[dict], metric: str) -> dict[str, dict[str, float]]:
    """{key: {method: value}} for one metric."""
    table: dict[str, dict[str, float]] = defaultdict(dict)
    for r in rows:
        table[r["key"]][r["method"]] = float(r[metric])
    return table


def ci(values) -> dict:
    mean, lo, hi = bootstrap_ci(np.asarray(values, dtype=float))
    return {"mean": round(mean, 3), "lo": round(lo, 3), "hi": round(hi, 3), "n": int(len(values))}


def gains(rows: list[dict], metric: str, method: str, base: str = "noisy", keys=None) -> dict:
    table = pivot(rows, metric)
    keys = keys if keys is not None else sorted(table)
    return ci([table[k][method] - table[k][base] for k in keys])


def means(rows: list[dict], metric: str, method: str, keys=None) -> dict:
    table = pivot(rows, metric)
    keys = keys if keys is not None else sorted(table)
    return ci([table[k][method] for k in keys])


# ---------------------------------------------------------------- summary

def summarize() -> dict:
    test = read_csv(RESULTS / "per_item" / "test.csv")
    noise = read_csv(RESULTS / "per_item" / "noise_sweep.csv")
    reverb = read_csv(RESULTS / "per_item" / "reverb_sweep.csv")
    native = read_csv(RESULTS / "per_item" / "test_48k.csv")
    cost = json.loads((RESULTS / "cost.json").read_text())
    selection = json.loads((RESULTS / "noise_selection.json").read_text())
    echo = read_csv(RESULTS / "echo" / "echo_scenarios.csv")

    s: dict = {"test": {}, "test_by_noise": {}, "noise_sweep": {}, "reverb_sweep": {}, "native_48k": {},
               "comparisons": {}, "echo": {}, "cost": cost, "noise_selection": selection}
    for m in ["noisy"] + METHODS:
        s["test"][m] = {metric: means(test, metric, m) for metric in ("si_sdr", "stoi", "estoi")}
        if m != "noisy":
            for metric in ("si_sdr", "stoi", "estoi"):
                s["test"][m][f"{metric}_gain"] = gains(test, metric, m)

    by_noise = defaultdict(list)
    for r in test:
        if r["method"] == "noisy":
            by_noise[r["noise"]].append(r["key"])
    for noise_type, keys in sorted(by_noise.items()):
        s["test_by_noise"][noise_type] = {m: {"si_sdr_gain": gains(test, "si_sdr", m, keys=keys),
                                              "estoi_gain": gains(test, "estoi", m, keys=keys)} for m in METHODS}

    pairs = [("neural", "wiener"), ("neural", "specsub"), ("dfn3", "neural"), ("rnnoise", "wiener"), ("wiener", "specsub")]
    for a, b in pairs:
        s["comparisons"][f"{a}_minus_{b}"] = {metric: gains(test, metric, a, base=b) for metric in ("si_sdr", "estoi")}

    cells = defaultdict(list)
    for r in noise:
        if r["method"] == "noisy":
            cells[(r["category"], int(float(r["snr_db"])))].append(r["key"])
    for (cat, snr), keys in sorted(cells.items()):
        s["noise_sweep"].setdefault(cat, {})[str(snr)] = {
            m: {"si_sdr_gain": gains(noise, "si_sdr", m, keys=keys), "estoi_gain": gains(noise, "estoi", m, keys=keys)}
            for m in METHODS}
    for cat in ("stationary", "non_stationary"):
        keys = [k for (c, _), ks in cells.items() if c == cat for k in ks]
        s["noise_sweep"].setdefault(cat, {})["all"] = {
            m: {"si_sdr_gain": gains(noise, "si_sdr", m, keys=keys), "estoi_gain": gains(noise, "estoi", m, keys=keys)}
            for m in METHODS}
        s["comparisons"][f"neural_minus_wiener_{cat}"] = {
            metric: gains(noise, metric, "neural", base="wiener", keys=keys) for metric in ("si_sdr", "estoi")}

    rooms = defaultdict(list)
    for r in reverb:
        if r["method"] == "noisy":
            rooms[float(r["rt60_s"])].append(r["key"])
    for rt60, keys in sorted(rooms.items()):
        s["reverb_sweep"][str(rt60)] = {m: {"si_sdr": means(reverb, "si_sdr", m, keys=keys),
                                            "estoi": means(reverb, "estoi", m, keys=keys),
                                            **({"si_sdr_gain": gains(reverb, "si_sdr", m, keys=keys)} if m != "noisy" else {})}
                                        for m in ["noisy"] + METHODS}

    for m in ("noisy", "rnnoise", "dfn3"):
        s["native_48k"][m] = {metric: means(native, metric, m) for metric in ("si_sdr", "estoi")}
        if m != "noisy":
            s["native_48k"][m]["si_sdr_gain"] = gains(native, "si_sdr", m)
            s["native_48k"][m]["estoi_gain"] = gains(native, "estoi", m)

    groups = defaultdict(list)
    for r in echo:
        groups[(r["condition"], r["variant"])].append(r)
    for (cond, variant), rs in sorted(groups.items()):
        entry = {}
        for field in ("erle_far1_db", "erle_double_db", "erle_far2_db", "near_si_sdr_db", "near_estoi",
                      "double_talk_detected", "double_talk_false_alarm"):
            entry[field] = ci([float(r[field]) for r in rs])
        s["echo"].setdefault(cond, {})[variant] = entry
    return s


# ---------------------------------------------------------------- tables

def fmt_ci(c: dict, digits: int = 2, signed: bool = True) -> str:
    sign = "+" if signed else ""
    return f"{c['mean']:{sign}.{digits}f} [{c['lo']:.{digits}f}, {c['hi']:.{digits}f}]"


def rtf_text(m: str, cost: dict) -> str:
    r = cost["methods"][m]
    text = f"{r['rtf']:.4f}"
    return text + " *" if m == "dfn3" else text


def tables(s: dict) -> dict[str, str]:
    cost = s["cost"]
    n = s["test"]["noisy"]["si_sdr"]["n"]
    t = {}
    lines = [f"Valentini test set, {n} utterances, 16 kHz. Gains are paired differences from the noisy input, "
             "mean [95% bootstrap interval]. Cost: one CPU core.",
             "",
             "| Method | Latency (ms) | Real-time factor | Parameters | SI-SDR gain (dB) | ESTOI gain |",
             "|---|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        c = cost["methods"][m]
        params = f"{c['parameters']:,}" if c["parameters"] else "none"
        lines.append(f"| {LABELS[m]} | {c['latency_ms']:.0f} | {rtf_text(m, cost)} | {params} | "
                     f"{fmt_ci(s['test'][m]['si_sdr_gain'])} | {fmt_ci(s['test'][m]['estoi_gain'], 3)} |")
    noisy = s["test"]["noisy"]
    lines += ["", f"Noisy input: SI-SDR {noisy['si_sdr']['mean']:.2f} dB, ESTOI {noisy['estoi']['mean']:.3f}. "
              "\\* DeepFilterNet3 cost is measured offline over whole files with ONNX Runtime on one thread, "
              "a lower bound on its streaming cost."]
    t["main"] = "\n".join(lines)

    per_cell = s["noise_sweep"]["stationary"]["0"]["neural"]["si_sdr_gain"]["n"]
    lines = ["SI-SDR gain over the noisy input (dB), controlled sweep with noise never used in training, "
             f"{per_cell} mixtures per cell (test utterances times 3 noise environments).",
             "",
             "| Method | Stationary, 0 dB | Stationary, 15 dB | Non-stationary, 0 dB | Non-stationary, 15 dB |",
             "|---|---:|---:|---:|---:|"]
    for m in METHODS:
        row = [fmt_ci(s["noise_sweep"][cat][snr][m]["si_sdr_gain"], 1)
               for cat in ("stationary", "non_stationary") for snr in ("0", "15")]
        lines.append(f"| {LABELS[m]} | " + " | ".join(row) + " |")
    t["noise"] = "\n".join(lines)

    rts = sorted(s["reverb_sweep"], key=float)
    lines = ["SI-SDR (dB) against the dry speech, simulated rooms, noise at 10 dB SNR.", "",
             "| Method | " + " | ".join("anechoic" if float(r) == 0 else f"RT60 {float(r):.1f} s" for r in rts) + " |",
             "|---|" + "---:|" * len(rts)]
    for m in ["noisy"] + METHODS:
        lines.append(f"| {LABELS[m]} | " + " | ".join(f"{s['reverb_sweep'][r][m]['si_sdr']['mean']:.2f}" for r in rts) + " |")
    t["reverb"] = "\n".join(lines)

    lines = ["Echo canceller, simulated rooms, mean [95% bootstrap interval] over scenarios. ERLE: echo return loss "
             "enhancement. Near-end scores are measured during double talk.", "",
             "| Loudspeaker | Variant | ERLE, far end only (dB) | ERLE, double talk (dB) | ERLE after double talk (dB) | Near-end SI-SDR (dB) |",
             "|---|---|---:|---:|---:|---:|"]
    for cond, name in (("linear", "Linear"), ("nonlinear", "Mild saturation")):
        for v in ("mic", "linear_no_dtd", "linear", "linear_postfilter"):
            e = s["echo"][cond][v]
            label = "Microphone (no processing)" if v == "mic" else ECHO_VARIANTS[v]
            erle = [fmt_ci(e[f], 1, False) if v != "mic" else "0" for f in ("erle_far1_db", "erle_double_db", "erle_far2_db")]
            lines.append(f"| {name} | {label} | " + " | ".join(erle) + f" | {fmt_ci(e['near_si_sdr_db'], 1, False)} |")
    t["echo"] = "\n".join(lines)
    t.update(extra_blocks(s))
    return t


def extra_blocks(s: dict) -> dict[str, str]:
    """Generated prose and tables for README.md and docs/, so every number there comes from results/."""
    cost = s["cost"]["methods"]
    test = s["test"]
    g = {m: test[m]["si_sdr_gain"] for m in METHODS}
    c = s["comparisons"]
    sw = s["noise_sweep"]
    out = {}
    n = test["noisy"]["si_sdr"]["n"]
    out["headline"] = "\n".join([
        f"- On {n} test recordings, the small neural model ({cost['neural']['parameters'] / 1000:.0f}k parameters) improves SI-SDR by "
        f"{g['neural']['mean']:+.1f} dB over the noisy input; the best classic method, a Wiener filter, by "
        f"{g['wiener']['mean']:+.1f} dB. Paired difference: {fmt_ci(c['neural_minus_wiener']['si_sdr'], 1)} dB.",
        f"- Both run at {cost['neural']['latency_ms']:.0f} ms algorithmic latency. The neural model costs "
        f"{cost['neural']['mean_us_per_frame']:.0f} µs per 10 ms frame on one CPU core (real-time factor "
        f"{cost['neural']['rtf']:.4f}), the Wiener filter {cost['wiener']['mean_us_per_frame']:.0f} µs "
        f"({cost['wiener']['rtf']:.4f}).",
        f"- The gap is about the same for stationary and non-stationary noise "
        f"({c['neural_minus_wiener_stationary']['si_sdr']['mean']:+.1f} and "
        f"{c['neural_minus_wiener_non_stationary']['si_sdr']['mean']:+.1f} dB in the controlled sweep).",
        f"- DeepFilterNet3 gains {g['dfn3']['mean']:+.1f} dB at {cost['dfn3']['latency_ms']:.0f} ms latency. "
        f"RNNoise gains {g['rnnoise']['mean']:+.1f} dB on average, with large gains at low SNR and small losses "
        f"on nearly clean input (15 dB: {sw['stationary']['15']['rnnoise']['si_sdr_gain']['mean']:+.1f} and "
        f"{sw['non_stationary']['15']['rnnoise']['si_sdr_gain']['mean']:+.1f} dB).",
        "- Reverberation lowers every method's score; none of them removes it.",
        f"- The echo canceller reduces echo by {s['echo']['linear']['linear_postfilter']['erle_far1_db']['mean']:.0f} dB "
        f"with only the far end talking (linear loudspeaker, with post-filter); double talk remains the hard case.",
    ])

    lines = [f"CPU: {s['cost']['cpu']}. One thread pinned to one core, {s['cost']['build']}. "
             f"Median of {s['cost']['repeats']} runs of {s['cost']['frames_per_run']:,} frames each.", "",
             "| Method | Sample rate | Hop | Latency (ms) | Mean per frame (µs) | 99th percentile (µs) | Real-time factor | Peak memory (MB) | Parameters | Model file (MB) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    labels = dict(LABELS, aec_linear="Echo canceller, adaptive filter", aec="Echo canceller with post-filter")
    for m in ["specsub", "wiener", "neural", "rnnoise", "dfn3", "aec_linear", "aec"]:
        r = cost[m]
        mean = f"{r['mean_us_per_frame']:.1f}" if r.get("mean_us_per_frame") is not None else "n/a"
        p99 = f"{r['p99_us_per_frame']:.1f}" if r.get("p99_us_per_frame") is not None else "n/a"
        mem = f"{r['peak_memory_mb']:.1f}" if r.get("peak_memory_mb") is not None else "n/a"
        mb = f"{r['model_file_mb']:.2f}" if r.get("model_file_mb") else ("n/a" if r["parameters"] else "none")
        params = f"{r['parameters']:,}" if r["parameters"] else "none"
        lines.append(f"| {labels[m]} | {r['sample_rate'] // 1000} kHz | {r['hop']} | {r['latency_ms']:.0f} | {mean} | "
                     f"{p99} | {r['rtf']:.5f} | {mem} | {params} | {mb} |")
    lines += ["", "DeepFilterNet3: real-time factor measured offline over whole files with ONNX Runtime on one thread "
              "(a lower bound on streaming cost); no per-frame numbers. RNNoise model size: the weights are compiled "
              "into the library."]
    out["cost"] = "\n".join(lines)

    lines = ["SI-SDR gain over the noisy input (dB) on the Valentini test set, by noise type.", "",
             "| Method | " + " | ".join(sorted(s["test_by_noise"])) + " |", "|---|" + "---:|" * len(s["test_by_noise"])]
    for m in METHODS:
        lines.append(f"| {LABELS[m]} | " + " | ".join(fmt_ci(s["test_by_noise"][k][m]["si_sdr_gain"], 1)
                                                 for k in sorted(s["test_by_noise"])) + " |")
    out["by_noise"] = "\n".join(lines)

    names = {"neural_minus_wiener": "Small neural model minus Wiener filter",
             "neural_minus_specsub": "Small neural model minus spectral subtraction",
             "dfn3_minus_neural": "DeepFilterNet3 minus small neural model",
             "rnnoise_minus_wiener": "RNNoise minus Wiener filter",
             "wiener_minus_specsub": "Wiener filter minus spectral subtraction",
             "neural_minus_wiener_stationary": "Small neural model minus Wiener filter, sweep, stationary noise",
             "neural_minus_wiener_non_stationary": "Small neural model minus Wiener filter, sweep, non-stationary noise"}
    lines = ["Paired differences per utterance, mean [95% bootstrap interval].", "",
             "| Comparison | SI-SDR (dB) | ESTOI |", "|---|---:|---:|"]
    for k, label in names.items():
        lines.append(f"| {label} | {fmt_ci(c[k]['si_sdr'], 2)} | {fmt_ci(c[k]['estoi'], 3)} |")
    out["comparisons"] = "\n".join(lines)

    nat = s["native_48k"]
    lines = ["The two 48 kHz reference models scored at their native rate against the 48 kHz clean speech, full test set.", "",
             "| Method | SI-SDR (dB) | SI-SDR gain (dB) | ESTOI gain |", "|---|---:|---:|---:|",
             f"| Noisy input | {nat['noisy']['si_sdr']['mean']:.2f} | | |"]
    for m in ("rnnoise", "dfn3"):
        lines.append(f"| {LABELS[m]} | {nat[m]['si_sdr']['mean']:.2f} | {fmt_ci(nat[m]['si_sdr_gain'])} | "
                     f"{fmt_ci(nat[m]['estoi_gain'], 3)} |")
    out["native"] = "\n".join(lines)

    sel = s["noise_selection"]
    lines = ["| Environment | Stationarity index | Used as |", "|---|---:|---|"]
    for env, v in sorted(sel["index"].items(), key=lambda kv: kv[1]):
        use = "stationary" if env in sel["stationary"] else "non-stationary" if env in sel["non_stationary"] else "not used"
        lines.append(f"| {env} | {v:.2f} | {use} |")
    out["noise_selection"] = "\n".join(lines)

    e = s["echo"]
    lines = ["| Loudspeaker | Variant | Double talk detected | False alarms, far end only | Near-end ESTOI in double talk |",
             "|---|---|---:|---:|---:|"]
    for cond, name in (("linear", "Linear"), ("nonlinear", "Mild saturation")):
        for v in ("mic", "linear", "linear_postfilter"):
            r = e[cond][v]
            label = "Microphone (no processing)" if v == "mic" else ECHO_VARIANTS[v]
            det = "" if v == "mic" else f"{100 * r['double_talk_detected']['mean']:.0f}%"
            fa = "" if v == "mic" else f"{100 * r['double_talk_false_alarm']['mean']:.0f}%"
            lines.append(f"| {name} | {label} | {det} | {fa} | {r['near_estoi']['mean']:.3f} |")
    out["echo_detail"] = "\n".join(lines)
    return out


DOC_FILES = [ROOT / "README.md", ROOT / "docs" / "experiment.md", ROOT / "docs" / "realtime.md"]


def update_docs(t: dict[str, str], check: bool) -> bool:
    """Replace every <!-- table:NAME:start --> ... <!-- table:NAME:end --> block with generated text."""
    ok = True
    for path in DOC_FILES:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        new = text
        for name, body in t.items():
            pattern = re.compile(rf"(<!-- table:{name}:start -->)\n.*?(<!-- table:{name}:end -->)", re.S)
            new = pattern.sub(lambda m: m.group(1) + "\n" + body + "\n" + m.group(2), new)
        if check:
            ok &= new == text
        elif new != text:
            path.write_text(new, encoding="utf-8")
    return ok


# ---------------------------------------------------------------- figures

def _setup(theme: dict):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": theme["surface"], "axes.facecolor": theme["surface"], "savefig.facecolor": theme["surface"],
        "text.color": theme["text"], "axes.labelcolor": theme["text2"], "xtick.color": theme["text2"],
        "ytick.color": theme["text2"], "axes.edgecolor": theme["grid"], "axes.grid": True, "grid.color": theme["grid"],
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
    })
    return plt


def _save(fig, name: str, mode: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}_{mode}.png", dpi=160, bbox_inches="tight", metadata={"Software": None})


def place_labels(ax, items: list[tuple[float, float, str]], color: str, dx_px: float = 10, gap_px: float = 15) -> None:
    """Direct labels to the right of points, pushed apart vertically where they would overlap.

    items: (x, y, text) in data coordinates. Labels whose anchors are within 160 px
    horizontally form a group; within a group they keep at least gap_px between them.
    """
    if not items:
        return
    to_px = ax.transData.transform
    pts = [(*to_px((x, y)), x, y, text) for x, y, text in items]
    pts.sort(key=lambda p: p[1])
    placed: list[tuple[float, float]] = []
    for px, py, x, y, text in pts:
        ty = py
        for qx, qy in placed:
            if abs(qx - px) < 160 and ty < qy + gap_px:
                ty = qy + gap_px
        placed.append((px, ty))
        moved = abs(ty - py) > 6
        ax.annotate(text, (x, y), textcoords="offset pixels", xytext=(dx_px + (14 if moved else 0), ty - py),
                    va="center", fontsize=8.5, color=color,
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.6, "shrinkA": 1, "shrinkB": 4}
                    if moved else None)


def fig_pareto(s: dict, mode: str) -> None:
    theme = THEMES[mode]
    plt = _setup(theme)
    cost = s["cost"]["methods"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4))
    for row, metric, unit in ((0, "si_sdr", "SI-SDR gain (dB)"), (1, "estoi", "ESTOI gain")):
        for col, xkey, xlabel in ((0, "rtf", "Real-time factor on one CPU core (log scale)"),
                                  (1, "latency_ms", "Algorithmic latency (ms)")):
            ax = axes[row][col]
            labels = []
            for m in METHODS:
                g = s["test"][m][f"{metric}_gain"]
                x = cost[m][xkey]
                color = theme[FAMILY[m]]
                ax.errorbar(x, g["mean"], yerr=[[g["mean"] - g["lo"]], [g["hi"] - g["mean"]]], fmt=MARKER[m],
                            color=color, markersize=8, capsize=0, elinewidth=1.5,
                            markeredgecolor=theme["surface"], markeredgewidth=2, zorder=3)
                hollow = m == "dfn3" and xkey == "rtf"
                if hollow:
                    ax.plot(x, g["mean"], MARKER[m], markersize=8, color=theme["surface"], zorder=4)
                    ax.plot(x, g["mean"], MARKER[m], markersize=8, markerfacecolor="none", markeredgecolor=color,
                            markeredgewidth=1.8, zorder=5)
                labels.append((x, g["mean"], SHORT[m] + (" (offline)" if hollow else "")))
            if xkey == "rtf":
                ax.set_xscale("log")
                lo_x = min(cost[m][xkey] for m in METHODS)
                hi_x = max(cost[m][xkey] for m in METHODS)
                ax.set_xlim(lo_x / 1.6, hi_x * 6)
            else:
                ax.set_xlim(15, max(cost[m][xkey] for m in METHODS) + 12)
            ax.figure.canvas.draw()
            place_labels(ax, labels, theme["text"])
            ax.axhline(0, color=theme["text2"], linewidth=1)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(unit)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker="o", linestyle="none", color=theme["classic"], markersize=8, label="Classic DSP"),
               Line2D([], [], marker="D", linestyle="none", color=theme["own"], markersize=8, label="Small neural model (this project)"),
               Line2D([], [], marker="^", linestyle="none", color=theme["reference"], markersize=8, label="Open pretrained models")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Quality gain against cost, Valentini test set", y=1.04, fontweight="bold")
    fig.text(0.5, -0.02, "Up is better quality; left is cheaper or faster. Bars: 95% bootstrap intervals. "
             "The hollow marker is measured offline over whole files.", ha="center", color=theme["text2"], fontsize=9)
    fig.tight_layout()
    _save(fig, "quality_vs_cost", mode)
    plt.close(fig)


def fig_noise_heatmap(s: dict, mode: str) -> None:
    theme = THEMES[mode]
    plt = _setup(theme)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("ramp", theme["ramp"])
    cats = [("stationary", "Stationary noise"), ("non_stationary", "Non-stationary noise")]
    snrs = ["0", "5", "10", "15"]
    data = np.array([[s["noise_sweep"][c][snr][m]["si_sdr_gain"]["mean"] for c, _ in cats for snr in snrs] for m in METHODS])
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    vmax = float(np.ceil(np.nanmax(data)))
    im = ax.imshow(data, cmap=cmap, vmin=min(0.0, float(np.floor(np.nanmin(data)))), vmax=vmax, aspect="auto")
    ax.grid(False)
    ax.set_yticks(range(len(METHODS)), [SHORT[m] for m in METHODS])
    ax.set_xticks(range(8), [f"{snr} dB" for _ in cats for snr in snrs])
    for x in (3.5,):
        ax.axvline(x, color=theme["surface"], linewidth=4)
    for i, label in enumerate(c[1] for c in cats):
        ax.text(1.5 + 4 * i, -0.85, label, ha="center", va="bottom", fontweight="bold", color=theme["text"])
    norm = im.norm
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            light_cell = norm(v) < 0.55
            ink = (theme["text"] if light_cell else theme["surface"]) if mode == "light" else (theme["surface"] if not light_cell else theme["text"])
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=9, color=ink)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("SI-SDR gain (dB)")
    cb.outline.set_visible(False)
    ax.set_xlabel("Input SNR")
    fig.suptitle("SI-SDR gain by noise type and input SNR (held-out DEMAND noise)", y=1.08, fontweight="bold")
    fig.text(0.5, -0.06, "Each cell: mean gain over the noisy input. Darker means a larger gain.", ha="center",
             color=theme["text2"], fontsize=9)
    _save(fig, "gain_by_noise_and_snr", mode)
    plt.close(fig)


def fig_reverb(s: dict, mode: str) -> None:
    theme = THEMES[mode]
    plt = _setup(theme)
    rts = sorted(s["reverb_sweep"], key=float)
    x = [float(r) for r in rts]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    labels = []
    for m in ["noisy"] + METHODS:
        y = [s["reverb_sweep"][r][m]["si_sdr"]["mean"] for r in rts]
        color = theme["noisy"] if m == "noisy" else theme[FAMILY[m]]
        style = "dotted" if m == "noisy" else LINESTYLE[m]
        ax.plot(x, y, linestyle=style, color=color, marker=MARKER.get(m, "o"), markersize=6,
                markeredgecolor=theme["surface"], markeredgewidth=1.5)
        labels.append((x[-1], y[-1], SHORT[m]))
    ax.set_xticks(x, ["anechoic" if v == 0 else f"{v:.1f} s" for v in x])
    ax.set_xlabel("Reverberation time (RT60) of the simulated room")
    ax.set_ylabel("SI-SDR against the dry speech (dB)")
    ax.set_xlim(-0.05, x[-1] + 0.3)
    fig.canvas.draw()
    place_labels(ax, labels, theme["text"])
    fig.suptitle("Reverberation lowers every method's score", fontweight="bold")
    fig.text(0.5, -0.03, "None of the methods removes reverberation; the remaining room echo counts as distortion. "
             "Noise at 10 dB SNR.", ha="center", color=theme["text2"], fontsize=9)
    _save(fig, "reverberation", mode)
    plt.close(fig)


def fig_echo(mode: str) -> None:
    theme = THEMES[mode]
    plt = _setup(theme)
    rows = read_csv(RESULTS / "echo" / "echo_erle_curves.csv")
    setup = json.loads((RESULTS / "echo" / "echo_setup.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (cond, title) in zip(axes, (("linear", "Linear loudspeaker"), ("nonlinear", "Loudspeaker with mild saturation"))):
        a, b = setup["segments_s"]["double"]
        ax.axvspan(a, b, color=theme["shade"], zorder=0)
        ax.text((a + b) / 2, 0.98, "double talk", transform=ax.get_xaxis_transform(), ha="center", va="top",
                color=theme["text2"], fontsize=9)
        na, nb = setup["segments_s"]["near"]
        ax.text((na + nb) / 2, 0.98, "near end only\n(no echo)", transform=ax.get_xaxis_transform(), ha="center",
                va="top", color=theme["text2"], fontsize=9)
        for variant, color in (("linear", theme["series1"]), ("linear_postfilter", theme["series2"])):
            pts = [r for r in rows if r["condition"] == cond and r["variant"] == variant]
            t = np.array([float(r["time_s"]) for r in pts])
            med = np.array([float(r["erle_median_db"]) for r in pts])
            lo = np.array([float(r["erle_p25_db"]) for r in pts])
            hi = np.array([float(r["erle_p75_db"]) for r in pts])
            gaps = np.where(np.diff(t) > 0.15)[0] + 1
            for seg in np.split(np.arange(len(t)), gaps):
                ax.fill_between(t[seg], lo[seg], hi[seg], color=color, alpha=0.18, linewidth=0)
                ax.plot(t[seg], med[seg], color=color, linewidth=1.6,
                        label=ECHO_VARIANTS[variant] if seg[0] == 0 else None)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Time (s)")
        ax.axhline(0, color=theme["text2"], linewidth=1)
    axes[0].set_ylabel("ERLE (dB), median over scenarios")
    axes[0].legend(loc="lower left")
    fig.suptitle("Echo reduction over time", fontweight="bold", y=1.02)
    fig.text(0.5, -0.04, "ERLE: how much quieter the echo is after processing. Lines: median over "
             f"{setup['scenarios']} simulated calls; bands: middle half of the calls. During double talk the "
             "post-filter's speech distortion also counts against it.", ha="center", color=theme["text2"], fontsize=9,
             wrap=True)
    fig.tight_layout()
    _save(fig, "echo_erle", mode)
    plt.close(fig)


def figures(s: dict) -> None:
    for mode in ("light", "dark"):
        fig_pareto(s, mode)
        fig_noise_heatmap(s, mode)
        fig_reverb(s, mode)
        fig_echo(mode)


def main() -> int:
    global RESULTS, FIGURES
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only check that README tables match results/")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--results", type=Path, default=ROOT / "results", help="results folder (default: results/)")
    parser.add_argument("--figures", type=Path, default=ROOT / "docs" / "figures", help="figure folder (default: docs/figures/)")
    args = parser.parse_args()
    RESULTS, FIGURES = args.results, args.figures
    s = summarize()
    t = tables(s)
    if args.check:
        ok = update_docs(t, check=True)
        print("generated tables in README.md and docs/ match results/" if ok else "generated tables differ from results/; run python -m selab.eval.summarize")
        return 0 if ok else 1
    (RESULTS / "summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    (RESULTS / "tables.md").write_text("\n\n".join(f"## {k}\n\n{v}" for k, v in t.items()) + "\n", encoding="utf-8")
    update_docs(t, check=False)
    if not args.no_figures:
        figures(s)
    print("wrote results/summary.json, results/tables.md" + ("" if args.no_figures else ", docs/figures/"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
