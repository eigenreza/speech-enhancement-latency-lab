"""Echo: one simulated call with the echo canceller, echo reduction over time, audio before and after."""

import altair as alt
import pandas as pd
import streamlit as st

import csv
import json

from common import PYROOM, RESULTS, VALENTINI, audio_bytes, manifest, page, summary

_e = manifest()["echo"]
_setup = json.loads((RESULTS / "echo" / "echo_setup.json").read_text(encoding="utf-8"))
with (RESULTS / "echo" / "echo_scenarios.csv").open(encoding="utf-8") as _f:
    _rt60 = next(float(r["rt60_s"]) for r in csv.DictReader(_f) if int(r["scenario"]) == _e["scenario"])
_ls, _tk = _setup["loudspeaker_to_mic_m"], _setup["talker_to_mic_m"]

page(
    "Echo",
    ("The simulated call", "A simulated call between two people: the person in the room (the near end) and the caller at the other "
    "end (the far end). The caller's voice plays from the loudspeaker in the room, and the microphone in the room "
    "picks it up again, so without help the caller would hear themselves as an echo. The echo canceller "
    "knows what the loudspeaker played, learns how the room changes it on its way to the microphone, and "
    "subtracts that predicted echo."),
    ("How to read the chart", "Read who says what and when, then follow the chart and the step-by-step notes under it while you play the "
    "recordings. The chart shows how many dB quieter the echo is after processing (ERLE, echo return loss "
    "enhancement). Higher is better; 0 dB means no reduction, below 0 dB means the processing made the echo louder."),
    [("Speech", f"{VALENTINI}, test set: speaker {_setup['far_end_speaker']} is the caller, "
                f"{_setup['near_end_speaker']} the person in the room."),
     ("Noise", f"no background noise, only a faint synthetic hiss {_setup['noise_below_echo_db']:g} dB below the "
               f"echo, standing in for the microphone's own noise."),
     ("Room", f"simulated with {PYROOM}: a box-shaped room whose echo takes {_rt60:.2f} s to fade (RT60), the "
              f"loudspeaker {_ls[0]:g} to {_ls[1]:g} m from the microphone and the person {_tk[0]:g} to {_tk[1]:g} m "
              f"away (drawn at random for each call); an ideal loudspeaker without distortion.")],
)

e = manifest()["echo"]
s = summary()["echo"]["linear"]
seg = e["segments_s"]
ph = e["phases"]
story = e["double_talk_story"]
cuts = sum(1 for r in e["sentences"] if r["note"])


def t(x: float) -> str:
    return f"{x:g} s"


with st.container(border=True):
    st.markdown(
        f"**Who says what, and when.** The caller has the lower voice, the person in the room the higher one. Each reads unrelated news "
        f"sentences, so the two do not answer each other. The test fixes who talks when: the caller from "
        f"{t(seg['far1'][0])} to {t(seg['double'][1])}, the person in the room from {t(seg['double'][0])} to "
        f"{t(seg['near'][1])}, and the caller again from {t(seg['far2'][0])} to {t(seg['far2'][1])}. A sentence "
        f"that runs past one of these times is simply cut"
        + (f" ({cuts} of them lose a noticeable part, marked in the list below)" if cuts else "")
        + ". Such cuts come from how the test was built, not from the echo canceller."
    )
    with st.expander("What each person says"):
        st.dataframe(pd.DataFrame([
            {"From (s)": r["start_s"], "To (s)": r["end_s"],
             "Who": "Caller (echo)" if r["who"] == "caller" else "Person in the room",
             "Sentence": r["text"], "Note": r["note"]} for r in e["sentences"]]),
            hide_index=True, width="stretch")

rows = []
for key, name in (("linear", "Adaptive filter"), ("postfilter", "Adaptive filter + post-filter")):
    for i, v in enumerate(e["erle_db"][key]):
        rows.append({"time_s": round((i + 0.5) * e["frame_s"], 2), "erle_db": v, "variant": name})
df = pd.DataFrame(rows)
top = float(df["erle_db"].max()) + 8
phases = pd.DataFrame([
    {"a": seg["far1"][0], "b": seg["far1"][1], "label": "caller talks"},
    {"a": seg["double"][0], "b": seg["double"][1], "label": "both talk"},
    {"a": seg["near"][0], "b": seg["near"][1], "label": "person in room talks"},
    {"a": seg["far2"][0], "b": seg["far2"][1], "label": "caller talks"},
])
phases["mid"] = (phases["a"] + phases["b"]) / 2
phases["y"] = top
colors = alt.Scale(domain=["Adaptive filter", "Adaptive filter + post-filter"], range=["#2a78d6", "#eb6834"])
band = alt.Chart(phases[phases["label"] == "both talk"]).mark_rect(color="#ecebe7").encode(x="a:Q", x2="b:Q")
labels = alt.Chart(phases).mark_text(color="#52514e", fontSize=12).encode(x="mid:Q", y="y:Q", text="label:N")
lines = alt.Chart(df).mark_line(strokeWidth=2).encode(
    x=alt.X("time_s:Q", title="Time in the call (s)"),
    y=alt.Y("erle_db:Q", title="Echo reduction (ERLE, dB)", scale=alt.Scale(domain=[float(df["erle_db"].min()) - 3, top + 4])),
    color=alt.Color("variant:N", title=None, scale=colors, legend=alt.Legend(orient="top", labelLimit=400)),
    tooltip=[alt.Tooltip("variant:N", title="Processing"), alt.Tooltip("time_s:Q", title="Time (s)"),
             alt.Tooltip("erle_db:Q", title="Echo reduction (dB)", format=".1f")])
zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#52514e").encode(y="y:Q")
st.altair_chart((band + zero + lines + labels).properties(height=360).configure_view(strokeWidth=0), width="stretch")
st.caption("Gaps in the lines are moments when the caller is silent, so there is no echo to measure. Simulated "
           "room and an ideal loudspeaker without distortion. Of 20 simulated calls, this is the typical one: the "
           "middle one by how well the echo canceller recovers after both people talked. The **adaptive filter** "
           "learns the echo path; the **post-filter** then turns down echo that is left over.")

# Step by step, from measurements of this call (manifest).
learn, settled, double, near, early, late = (ph[k] for k in ("learn", "settled", "double", "near", "far2_early",
                                                             "far2_late"))
db = lambda x: f"{x:.0f} dB"  # noqa: E731


def removes(x: float) -> str:
    return f"removes {db(x)} of echo" if x >= 0.5 else (f"makes the echo {db(-x)} louder" if x <= -0.5 else
                                                       "removes almost no echo")


steps = [
    f"**{t(seg['far1'][0])} to {t(seg['far1'][1])}, only the caller talks.** The filter starts knowing nothing about "
    f"the room and learns while the caller speaks. In the first 2 s it removes {db(learn['linear']['erle_mean_db'])} "
    f"of echo on average ({db(learn['postfilter']['erle_mean_db'])} with the post-filter); from 2 s on, "
    f"{db(settled['linear']['erle_mean_db'])} ({db(settled['postfilter']['erle_mean_db'])})."
]
drop = None
decisive = max(story["episodes"], key=lambda x: x["erle_after_without_db"] - x["erle_after_db"], default=None)
if decisive and decisive["erle_after_without_db"] - decisive["erle_after_db"] >= 10:
    pause = decisive["far_level_db"] <= story["far_speech_level_db"] - 10
    curve = e["erle_db"]["linear"]
    drop = next((round((i + 0.5) * e["frame_s"], 1) for i, v in enumerate(curve)
                 if v is not None and v < 0 and (i + 0.5) * e["frame_s"] > decisive["end_s"]), None)
    after = decisive["erle_after_db"]
    steps.append(
        f"**{t(seg['double'][0])} to {t(seg['double'][1])}, both talk.** While the person in the room talks, the "
        f"filter must not learn, or it mistakes that voice for echo. The double-talk detector stops the learning at "
        f"{seg['double'][0] + story['detected_after_ms'] / 1000:.2f} s, and the echo stays low at first. It "
        f"still lets the filter learn for a few very short moments. The one that matters comes at about "
        f"{decisive['start_s']:.1f} s: {decisive['learning_ms']} ms of learning"
        + (", in a pause between two of the caller's sentences," if pause else "")
        + f" while the person in the room is speaking. "
        + ("With almost no caller voice to learn from, the filter " if pause else "The filter ")
        + f"takes the room voice for echo, and its prediction of the echo goes wrong. "
        + (f"From about {drop:g} s, " if drop else "After that, ")
        + f"subtracting the wrong prediction adds sound instead of removing it: the caller's voice in the output "
        f"is louder than in the microphone. The post-filter cannot repair this, because it relies on the same "
        f"prediction. A check made for this page confirms the cause: with the room voice removed from just "
        f"{decisive['removed_s'][0]:.2f} to {decisive['removed_s'][1]:.2f} s, the filter keeps working, removing "
        f"{db(decisive['erle_after_without_db'])} of echo from {decisive['measured_from_s']:g} to "
        f"{t(seg['double'][1])} instead of "
        + (f"making it {db(-after)} louder." if after < 0 else f"{db(after)}.")
    )
else:
    steps.append(
        f"**{t(seg['double'][0])} to {t(seg['double'][1])}, both talk.** While the person in the room talks, the "
        f"filter must not learn, or it mistakes that voice for echo. The double-talk detector stops the learning at "
        f"{seg['double'][0] + story['detected_after_ms'] / 1000:.2f} s. Here the echo reduction averages "
        f"{db(double['linear']['erle_mean_db'])}, and {100 * double['linear']['share_louder']:.0f}% of the moments "
        f"are below 0 dB."
    )
nv = near["output_vs_mic_db"]["linear"]
steps.append(
    f"**{t(seg['near'][0])} to {t(seg['near'][1])}, only the person in the room talks.** There is no echo to "
    f"remove, and the filter does not learn without the caller's voice. The room voice passes through: the output "
    f"is within {abs(nv) + 0.05:.1f} dB of the microphone level." if abs(nv) < 1 else
    f"**{t(seg['near'][0])} to {t(seg['near'][1])}, only the person in the room talks.** There is no echo to "
    f"remove, and the filter does not learn without the caller's voice. The output differs from the microphone "
    f"level by {nv:+.1f} dB."
)
steps.append(
    f"**{t(seg['far2'][0])} to {t(seg['far2'][1])}, the caller talks again.** The filter learns again, starting "
    f"from where it was left. In the first 2 s the adaptive "
    f"filter alone {removes(early['linear']['erle_mean_db'])} on average, and "
    f"{100 * early['linear']['share_louder']:.0f}% of the moments are below 0 dB; the post-filter hides most of this "
    f"({db(early['postfilter']['erle_mean_db'])}). From {t(seg['far2'][0] + 2)} on, the filter reaches "
    f"{db(late['linear']['erle_mean_db'])} ({db(late['postfilter']['erle_mean_db'])} with the post-filter)."
)
st.subheader("What happens in this call, step by step")
st.markdown("\n".join(f"- {x}" for x in steps))

with st.container(border=True):
    st.markdown(
        f"**What to listen for.** Play the microphone track, then the two outputs, and compare at these times:\n"
        f"- **{t(seg['far1'][0])} to {t(seg['far1'][1])}:** the caller's voice, loud in the microphone track, is "
        f"much quieter in both outputs, and quietest with the post-filter.\n"
        f"- **{t(seg['double'][0])} to {t(seg['double'][1])}:** compare the outputs with the reference track (the "
        f"person in the room alone). "
        + (f"Until about {drop:g} s the echo is still low, so both outputs sound close to the reference. From about "
           f"{drop:g} s, the caller's voice comes back in both outputs, louder than in the microphone track.\n"
           if drop else "Listen for how much of the caller's voice is left.\n")
        + f"- **{t(seg['near'][0])} to {t(seg['near'][1])}:** the microphone track, both outputs and the reference "
        f"sound alike; only the person in the room talks.\n"
        f"- **{t(seg['far2'][0])} to {t(seg['far2'][1])}:** at first the caller's voice after the adaptive "
        f"filter alone is "
        + ("louder than in the microphone track" if early["output_vs_mic_db"]["linear"] > 1.5 else
           "about as loud as in the microphone track" if early["output_vs_mic_db"]["linear"] > -3 else
           "quieter than in the microphone track, but still audible")
        + ", and much quieter with the post-filter."
    )
c1, c2 = st.columns(2)
with c1:
    st.markdown("**What the loudspeaker plays** (the caller at the other end)")
    st.audio(audio_bytes(e["files"]["far"]), format="audio/ogg")
    st.markdown("**What the microphone hears** (the person in the room, plus the caller's echo)")
    st.audio(audio_bytes(e["files"]["mic"]), format="audio/ogg")
    st.markdown("**The person in the room alone** (reference: the ideal result)")
    st.audio(audio_bytes(e["files"]["near"]), format="audio/ogg")
with c2:
    st.markdown("**After the adaptive filter**")
    st.audio(audio_bytes(e["files"]["linear"]), format="audio/ogg")
    st.markdown("**After the adaptive filter and post-filter**")
    st.audio(audio_bytes(e["files"]["postfilter"]), format="audio/ogg")
st.caption("The microphone track, both outputs and the reference share one volume setting, so their loudness "
           "compares directly. The loudspeaker track is set to the loudness of the caller's echo in the microphone "
           "track.")

st.subheader("Across all 20 simulated calls")
pf, lin, nodtd = s["linear_postfilter"], s["linear"], s["linear_no_dtd"]
st.markdown(
    f"- **While only the caller talks**, the adaptive filter makes the caller's echo "
    f"**{lin['erle_far1_db']['mean']:.1f} dB** quieter, and the post-filter adds about "
    f"**{pf['erle_far1_db']['mean'] - lin['erle_far1_db']['mean']:.1f} dB**.\n"
    f"- **When both talk at once**, the filter must stop learning, or it learns the voice of the person in the room as if it were echo. A "
    f"double-talk detector decides when to stop. Without it, the echo reduction during double talk is "
    f"**{nodtd['erle_double_db']['mean']:.1f} dB** (worse than no processing); with it, "
    f"**{lin['erle_double_db']['mean']:.1f} dB** for the filter and **{pf['erle_double_db']['mean']:.1f} dB** with "
    f"the post-filter.\n"
    f"- The detector catches about **{100 * lin['double_talk_detected']['mean']:.0f}%** of the double-talk time. As "
    f"in the call above, the moments it misses can still disturb the filter, which is why some echo comes back "
    f"during and after double talk. This is the hard part of echo cancellation."
)
st.caption("These averages are energy ratios over each phase, so loud moments weigh more than in the per-moment "
           "averages of the step-by-step notes above. The figure for when only the caller talks leaves out the "
           "first 4 s, while the filter is still learning.")
