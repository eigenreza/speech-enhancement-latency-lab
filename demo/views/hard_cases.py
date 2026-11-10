"""Hard cases: recordings where methods break, described as properties of the methods."""

import streamlit as st

from common import DEMAND, ENVIRONMENT_NAMES, NAMES, NOISE_NAMES, PYROOM, SHORT_FAMILY, VALENTINI, audio_bytes, \
    manifest, page, summary

_cases = {c["name"]: c for c in manifest()["hard_cases"]}


def _place(case: str) -> str:
    key = _cases[case]["noise"]
    return NOISE_NAMES.get(key, key).split(" (")[0].lower()


page(
    "Hard cases",
    ("How these were chosen", "Three recordings where at least one method does poorly, each picked by a fixed rule from the results, "
    "not by hand. Each case says what goes wrong."),
    ("How to listen", "Play the clean speech, then the noisy input, then the outputs. The number after each name is the quality "
    "score (SI-SDR, in dB; higher is better) and, in brackets, its change from the noisy input. A negative change "
    "means the method made the recording worse."),
    [("Speech", f"{VALENTINI}, test set."),
     ("Noise", f"cases 1 and 2: real recordings of a {_place('babble')} and a {_place('high_snr')} from "
               f"{DEMAND}, mixed in by the dataset's authors. Case 3: the DEMAND "
               f"{ENVIRONMENT_NAMES.get(_cases['reverb']['noise'], _cases['reverb']['noise'])} recording, mixed in "
               f"by this project."),
     ("Room", f"case 3 only, simulated with {PYROOM}.")],
)

s = summary()
m = manifest()
cases = {c["name"]: c for c in m["hard_cases"]}
ORDER = ["noisy", "specsub", "wiener", "neural", "rnnoise", "dfn3"]


def change(case: dict, key: str) -> float:
    return case["scores"][key]["si_sdr"] - case["scores"]["noisy"]["si_sdr"]


def players(case: dict) -> None:
    st.markdown("**Clean speech (reference)**")
    st.audio(audio_bytes(case["files"]["clean"]), format="audio/ogg")
    for row in (ORDER[:3], ORDER[3:]):
        cols = st.columns(3)
        for col, key in zip(cols, row):
            with col:
                sc = case["scores"][key]["si_sdr"]
                if key == "noisy":
                    st.markdown(f"**{NAMES[key]}** · {sc:.1f} dB")
                else:
                    st.markdown(f"**{NAMES[key]}** <span style='color:#52514e'>({SHORT_FAMILY[key]})</span> · "
                                f"{sc:.1f} dB ({change(case, key):+.1f} dB)", unsafe_allow_html=True)
                st.audio(audio_bytes(case["files"][key]), format="audio/ogg")


def ranked(case: dict) -> list[str]:
    return sorted(ORDER[1:], key=lambda k: change(case, k), reverse=True)


c = cases["babble"]
top = ranked(c)
by_noise = s["test_by_noise"]
hardest = sum(1 for k in ORDER[1:] if min(by_noise, key=lambda n: by_noise[n][k]["si_sdr_gain"]["mean"]) == c["noise"])
st.subheader("1. Other people talking, nearly as loud as the speaker")
st.markdown(
    f"Cafe noise at {c['snr_db']:g} dB SNR. Babble is itself speech, which makes it hard to separate from the "
    f"talker: a method has to decide which voice to keep. Over all test recordings, cafe noise gives "
    f"{['none', 'one', 'two', 'three', 'four', 'all'][hardest]} of the five methods their smallest average gain "
    f"of the five noise types. On this recording the best result comes from "
    f"{NAMES[top[0]]} ({change(c, top[0]):+.1f} dB) and {NAMES[top[1]]} ({change(c, top[1]):+.1f} dB); the small "
    f"neural model gains only {change(c, 'neural'):+.1f} dB. The rule that picked it: of all cafe recordings at "
    f"this level, the one where the small model gained least."
)
st.caption("Listen for: chatter that remains behind the voice, and parts of the voice that are lost with it.")
players(c)

c = cases["high_snr"]
rn = s["noise_sweep"]["stationary"]["15"]["rnnoise"]["si_sdr_gain"]["mean"]
rn2 = s["noise_sweep"]["non_stationary"]["15"]["rnnoise"]["si_sdr_gain"]["mean"]
st.subheader("2. A nearly clean recording made worse")
st.markdown(
    f"{NOISE_NAMES.get(c['noise'], c['noise'])} noise at {c['snr_db']:g} dB SNR, so the speech is already clear. On "
    f"this recording RNNoise treats most of the speech itself as noise and turns it down: the words nearly "
    f"disappear, and its score drops by {-change(c, 'rnnoise'):.0f} dB. This is rare. Across the controlled test at "
    f"15 dB SNR its average change is small ({rn:+.1f} dB for steady noise, {rn2:+.1f} dB for changing noise). "
    f"The rule that picked it: the test recording where RNNoise lowered the score the most."
)
st.caption("Listen for: the RNNoise output against the noisy input. The other methods keep the voice.")
players(c)

c = cases["reverb"]
st.subheader("3. A large, echoing room")
st.markdown(
    f"Speech in a simulated room whose echo takes {c['rt60_s']:g} s to fade (reverberation time, RT60), plus noise "
    f"at {c['snr_db']:g} dB SNR. The reference here is the same speech without the room's echo. None of the five "
    f"methods is built to remove echo from the room, so every score stays low: no method gains more than "
    f"{max(change(c, k) for k in ORDER[1:]):.1f} dB over the noisy input here. The room is simulated with "
    f"pyroomacoustics, not recorded. The rule that picked it: at this "
    f"reverberation time, the recording where the best method's score is closest to the median."
)
st.caption("Listen for: the hollow, distant sound of the voice in the noisy input, and how much of it remains in "
           "each output.")
players(c)
