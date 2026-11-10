"""Quality versus cost: the trade-off chart with filters by condition, and what it means."""

import streamlit as st

from common import DEMAND, ENVIRONMENT_NAMES, VALENTINI, METHODS, NAMES, NOISE_NAMES, metric_label, page, pareto_chart, pareto_rows, \
    pareto_table, summary

page(
    "Quality versus cost",
    ("What is measured", "Every method as one point: how much it improves the recording against how much computing it needs or how "
    "long it delays the sound. The menus above the chart pick which recordings the scores come from."),
    ("How to read the chart", "Higher is better quality. Further left is cheaper (processor time) or faster (delay before output). A method "
    "is worth considering only if no other point sits both higher and further left. The vertical bar through "
    "each point is its 95% interval: the range in which the true average very likely lies."),
    [("Speech", f"{VALENTINI}, test set."),
     ("Noise", f"for all test recordings and for one noise type: real recordings of five places from {DEMAND}, "
               f"mixed in by the dataset's authors. For the controlled test: six DEMAND recordings, mixed in by "
               f"this project at 0, 5, 10 and 15 dB SNR; the line under the chart names them.")],
)

s = summary()
sel = s["noise_selection"]
steady = ", ".join(ENVIRONMENT_NAMES.get(e, e) for e in sel["stationary"])
changing = ", ".join(ENVIRONMENT_NAMES.get(e, e) for e in sel["non_stationary"])

f1, f2, f3, f4 = st.columns(4)
sets = {"All test recordings": "all", "Test recordings with one noise type": "noise",
        "Controlled test: chosen noise and noise level": "sweep"}
condition = sets[f1.selectbox("Recordings", list(sets))]
gains = {m: s["test"][m] for m in METHODS}
label = "All Valentini test recordings: five noise types, four noise levels"
if condition == "noise":
    by_label = {NOISE_NAMES.get(k, k): k for k in sorted(s["test_by_noise"])}
    noise = by_label[f2.selectbox("Noise type", list(by_label))]
    gains = s["test_by_noise"][noise]
    label = f"Valentini test recordings with {NOISE_NAMES.get(noise, noise).lower()} noise"
elif condition == "sweep":
    cats = {"Steady noise": "stationary", "Changing noise": "non_stationary"}
    snrs = {"All levels": "all", "Very loud (0 dB SNR)": "0", "Loud (5 dB)": "5", "Moderate (10 dB)": "10",
            "Quiet (15 dB)": "15"}
    cat = cats[f2.selectbox("Noise", list(cats))]
    snr = snrs[f3.selectbox("Noise level", list(snrs))]
    gains = s["noise_sweep"][cat][snr]
    kind = f"steady noise ({steady})" if cat == "stationary" else f"changing noise ({changing})"
    label = (f"Controlled test: test speech mixed with {kind}, recordings never used in training, at "
             + ("all four levels" if snr == "all" else f"{snr} dB SNR"))
measures = {"Quality (SI-SDR)": "si_sdr", "Intelligibility (ESTOI)": "estoi"}
key = measures[f4.selectbox("Measure", list(measures))]
axes = {"Processor time": "cpu", "Delay before output": "latency"}
x = axes[st.radio("Cost shown on the horizontal axis", list(axes), horizontal=True)]
rows = pareto_rows(gains, key)
st.altair_chart(pareto_chart(rows, x, metric_label(key)), width="stretch")
st.caption(f"{label}. Gains are differences from the noisy input, measured on the same recordings.")
st.caption("Each point is an average over many recordings. A method that is good on average can still do badly "
           "on a single recording; the Hard cases page shows three examples.")
with st.expander("Table view"):
    st.dataframe(pareto_table(rows, metric_label(key)), hide_index=True, width="stretch")

cost = s["cost"]["methods"]
mean = {m: gains[m][f"{key}_gain"]["mean"] * (100 if key == "estoi" else 1) for m in METHODS}
unit, digits = (" dB", 1) if key == "si_sdr" else (" points", 1)
best = max(METHODS, key=mean.get)
best_classic = max(("specsub", "wiener"), key=mean.get)
ratio = cost["neural"]["rtf"] / cost[best_classic]["rtf"]
lines = [
    f"On these recordings the highest gain comes from **{NAMES[best]}** ({mean[best]:+.{digits}f}{unit}).",
    f"The small neural model gains {mean['neural']:+.{digits}f}{unit}, the better classic method "
    f"({NAMES[best_classic]}) {mean[best_classic]:+.{digits}f}{unit}. Both wait "
    f"{cost['neural']['latency_ms']:.0f} ms before output; the network needs about {ratio:.0f} times more processing "
    f"({100 * cost['neural']['rtf']:.1f}% of one core against {100 * cost[best_classic]['rtf']:.2f}%).",
    f"DeepFilterNet3 gains {mean['dfn3']:+.{digits}f}{unit} but waits {cost['dfn3']['latency_ms']:.0f} ms. "
    f"RNNoise gains {mean['rnnoise']:+.{digits}f}{unit} and needs the most processing of the five as measured "
    f"here ({100 * cost['rnnoise']['rtf']:.1f}% of one core; DeepFilterNet3 was timed over whole files, which "
    f"understates its cost when streaming)." if cost["rnnoise"]["rtf"] == max(cost[m]["rtf"] for m in METHODS)
    else f"DeepFilterNet3 gains {mean['dfn3']:+.{digits}f}{unit} but waits {cost['dfn3']['latency_ms']:.0f} ms. "
         f"RNNoise gains {mean['rnnoise']:+.{digits}f}{unit}.",
    "In practice: where processing power is very scarce, such as a small headset chip, the classic filters remain "
    "the practical choice. On a laptop the small network's cost is small, and it is clearly better. If a little "
    "more delay is acceptable, the larger open model is better still.",
]
with st.container(border=True):
    st.markdown("**What this means**")
    st.markdown("\n".join(f"- {line}" for line in lines))
