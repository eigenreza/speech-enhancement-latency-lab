"""Listen: one test recording per noise type and SNR, processed by every method."""

import streamlit as st

from common import DEMAND, NAMES, NOISE_NAMES, VALENTINI, SHORT_FAMILY, audio_bytes, clean_upload, manifest, page, spectrogram_png, \
    wav_bytes

page(
    "Listen",
    ("The recordings", "Real test recordings with background noise, before and after each method. There is one recording for each "
    "type of noise and each noise level."),
    ("How to use this page", "Pick a noise type and a noise level, play the clean speech at the top, then the noisy input, then each "
    "method. Under each player are two scores from the full evaluation (higher is better for both) and a "
    "spectrogram, a picture of the sound: time runs left to right, pitch goes up, darker means louder."),
    [("Speech", f"{VALENTINI}, test set. The line under the menus names the recording."),
     ("Noise", f"real recordings of five places from {DEMAND}, mixed in by the dataset's authors at the level "
               f"shown.")],
)

LEVELS = {2.5: "very loud noise", 7.5: "loud noise", 12.5: "moderate noise", 17.5: "quiet noise"}

m = manifest()
noises = sorted({c["noise"] for c in m["grid"]})
snrs = sorted({c["snr_db"] for c in m["grid"]})
c1, c2 = st.columns(2)
by_label = {NOISE_NAMES.get(k, k): k for k in noises}
noise = by_label[c1.selectbox("Noise type", list(by_label))]
level_labels = {f"{LEVELS.get(v, '')} ({v:g} dB SNR)": v for v in snrs}
snr = level_labels[c2.select_slider("Noise level (SNR: how much louder the speech is than the noise)",
                                    options=list(level_labels), value=list(level_labels)[0])]
clip = next(c for c in m["grid"] if c["noise"] == noise and c["snr_db"] == snr)
st.caption(f"Recording {clip['id']} from the Valentini test set (speaker {clip['speaker']}), "
           f"{NOISE_NAMES.get(noise, noise).lower()} noise at {snr:g} dB SNR, 16 kHz. The noise is a real recording, "
           f"mixed into the clean speech digitally at this level.")

with st.container(border=True):
    st.markdown(
        "**How to listen.** Headphones help. Play the clean speech first, so you know what the ideal result sounds "
        "like, then the noisy input, then the methods. All players of one recording share one volume setting: "
        "nothing was made louder for this page, so a quieter output really is quieter.\n\n"
        "**What to listen for.**\n"
        "- **Noise that is left**, especially in the short pauses between words.\n"
        "- **The voice itself:** does it sound natural, or muffled, thin, or turned down together with the noise?\n"
        "- **New sounds** a method adds while removing noise, such as short watery or chirping tones, or a "
        "robotic edge on the voice.\n\n"
        "A good method removes the noise and leaves the voice untouched. The scores under each player are computed "
        "measures, not judgments by listeners, so your ears may rank the methods differently on a single recording."
    )

st.markdown("**Clean speech (reference)**")
st.audio(audio_bytes(clip["files"]["clean"]), format="audio/ogg")

order = ["noisy", "specsub", "wiener", "neural", "rnnoise", "dfn3"]
best = max(order[1:], key=lambda k: clip["scores"][k]["si_sdr"])
for row in (order[:3], order[3:]):
    cols = st.columns(3)
    for col, key in zip(cols, row):
        with col:
            s = clip["scores"][key]
            tag = "" if key == "noisy" else f" <span style='color:#52514e;font-weight:normal'>({SHORT_FAMILY[key]})</span>"
            star = " · best on this clip" if key == best else ""
            st.markdown(f"**{NAMES[key]}**{tag}{star}", unsafe_allow_html=True)
            st.audio(audio_bytes(clip["files"][key]), format="audio/ogg")
            change = "" if key == "noisy" else f" ({s['si_sdr'] - clip['scores']['noisy']['si_sdr']:+.1f} dB vs noisy)"
            st.caption(f"Quality (SI-SDR): {s['si_sdr']:.1f} dB{change} · Intelligibility (ESTOI): {s['estoi']:.2f} of 1")
            st.image(spectrogram_png(clip["files"][key]), width="stretch")

st.caption("SI-SDR: how close the output is to the clean speech, in dB. ESTOI: predicted intelligibility from 0 to 1. "
           "\"Best on this clip\" is by SI-SDR; one clip can differ from the averages on the other pages. Audio is "
           "stored as Ogg Vorbis to keep the page light; scores were computed on the uncompressed output.")

st.divider()
st.subheader("Try your own recording")
st.markdown("Upload a short WAV file (up to 20 seconds) with some background noise. It is cleaned by the classic "
            "Wiener filter, using the pure-Python version of the same algorithm that runs in C++. Nothing is "
            "stored.")
upload = st.file_uploader("WAV file", type=["wav"])
if upload is not None:
    try:
        x, y, truncated = clean_upload(upload.getvalue())
    except ValueError as error:
        st.error(str(error))
        st.stop()
    if truncated:
        st.warning("Only the first 20 seconds are processed.")
    for label, sig in (("Your recording (16 kHz)", x), ("Wiener filter output", y)):
        st.markdown(f"**{label}**")
        st.audio(wav_bytes(sig), format="audio/wav")
