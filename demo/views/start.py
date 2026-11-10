"""Start here: what the system does, the short answer, the methods, and the main chart."""

import streamlit as st

from common import DEMAND, ENVIRONMENT_NAMES, METHODS, NAMES, PYROOM, SHORT_FAMILY, VALENTINI, metric_label, \
    method_info, page, pareto_chart, pareto_rows, pareto_table, summary

s = summary()
n = s["test"]["noisy"]["si_sdr"]["n"]
sweep = s["noise_selection"]["stationary"] + s["noise_selection"]["non_stationary"]

page(
    "Start here",
    ("What this study is", "A study of cleaning up speech in calls and online meetings, live, while people talk. Five methods remove "
    "background noise: two classic signal-processing filters, a small neural network trained in this project, and "
    "two well-known open neural models. All five were scored on the same recordings and timed on one laptop "
    "processor core."),
    ("How to read this page", "Read the short answer first. The chart below then places each method by how much it improves the speech "
    "(higher is better) and how much computing it needs (further left is cheaper). Hover over a point, or open the "
    "table under the chart, for the exact numbers."),
    [("Speech", f"{VALENTINI}, test set: {n} recordings of two speakers, one with a lower and one with a higher "
                f"voice."),
     ("Noise", f"real recordings of five places from {DEMAND}, mixed in by the dataset's authors. The controlled "
               f"tests use {['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'][len(sweep)]} "
               f"DEMAND recordings, mixed in by this project "
               f"({', '.join(ENVIRONMENT_NAMES.get(k, k) for k in sweep)})."),
     ("Room", f"only for the reverberation results and the Echo page: simulated with {PYROOM}. Everything else has "
              f"no added room."),
     ("Training", "the small model learned from the dataset's training set, 26 other speakers. RNNoise and "
                  "DeepFilterNet3 come pretrained by their authors.")],
)

cost = s["cost"]["methods"]
g = {m: s["test"][m]["si_sdr_gain"]["mean"] for m in METHODS}
nw = s["comparisons"]["neural_minus_wiener"]["si_sdr"]
times_less = 10 ** (nw["mean"] / 10)

st.subheader("The short answer")
st.markdown(
    f"- **The small neural network cleans speech clearly better than the classic filters.** On {n} test recordings "
    f"with real background noise it improved quality by **{g['neural']:+.1f} dB**, the best classic method (the "
    f"Wiener filter) by **{g['wiener']:+.1f} dB**. The difference, {nw['mean']:+.1f} dB, means about "
    f"**{times_less:.1f} times less** leftover noise and distortion relative to the speech (95% interval of the difference: "
    f"{nw['lo']:+.1f} to {nw['hi']:+.1f} dB).\n"
    f"- **It costs more computing, but little in absolute terms.** Both wait **{cost['neural']['latency_ms']:.0f} ms** "
    f"before they output sound. The network needs about **{cost['neural']['rtf'] / cost['wiener']['rtf']:.0f} times** "
    f"more processing than the Wiener filter, which is still only **{100 * cost['neural']['rtf']:.1f}%** of one "
    f"processor core.\n"
    f"- **A larger open model does better still, at a cost in delay.** DeepFilterNet3 gains "
    f"**{g['dfn3']:+.1f} dB** but waits **{cost['dfn3']['latency_ms']:.0f} ms**. RNNoise gains "
    f"**{g['rnnoise']:+.1f} dB** on average: a lot when the noise is loud, and it can harm speech that is "
    f"already nearly clean.\n"
    f"- **Room echo (reverberation) defeats all five.** None of them is built to remove it.\n"
    f"- An **echo canceller** for the far-end caller's voice coming back from the loudspeaker into the microphone is on the "
    f"**Echo** page."
)

peak = max(METHODS, key=lambda k: cost[k]["rtf"])
with st.container(border=True):
    st.markdown(
        "**What is measured, and how.**\n"
        "- The speech is read English sentences, and the noise was mixed into the clean recordings digitally. "
        "That is why the clean original is known and every output can be scored exactly.\n"
        "- The scores are computed measures of quality (SI-SDR) and intelligibility (ESTOI). No listening test "
        "with people was run, so your own ears are a useful second opinion.\n"
        f"- \"Real time\" means each method was timed on one processor core: in 10 ms steps, as in a live call "
        f"(DeepFilterNet3 over whole files). Each needs only a small part of the core, at most "
        f"{100 * cost[peak]['rtf']:.1f}% ({NAMES[peak]}). The audio on these pages was processed in advance; only "
        f"the upload on the Listen page is processed while you wait."
    )

st.subheader("The five methods")
info = method_info()
for m in METHODS:
    st.markdown(f"- **{NAMES[m]}** ({SHORT_FAMILY[m]}): {info[m][0]}")
st.caption("Technical details of each method are in the menu on the left, under The five methods.")

st.subheader("Quality against computing cost")
choice = st.radio("Quality measure", ["Quality (SI-SDR)", "Intelligibility (ESTOI)"], horizontal=True)
key = "si_sdr" if choice.startswith("Quality") else "estoi"
rows = pareto_rows(s["test"], key)
st.altair_chart(pareto_chart(rows, "cpu", metric_label(key)), width="stretch")
st.caption(
    f"Gains over the noisy input on the {n} test recordings at 16 kHz; bars show 95% intervals. Cost: one thread on "
    f"one core of an {s['cost']['cpu'].replace('(R)', '').replace('(TM)', '')}. DeepFilterNet3's cost was measured "
    f"over whole files rather than frame by frame, so its real cost when streaming is somewhat higher."
)
with st.expander("Table view"):
    st.dataframe(pareto_table(rows, metric_label(key)), hide_index=True, width="stretch")

st.markdown(
    "**Where to go next:** **Listen** to the methods on real recordings, compare **Quality versus cost** under "
    "different noise, hear the **Hard cases** where methods fail, and see the **Echo** canceller at work."
)
