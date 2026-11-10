"""Build the audio and data files the demo serves, from the test data and results/.

    python -m selab.demo_assets

Listening grid: one test utterance for each of the 5 test noise types and 4 SNRs, each
processed by every method. Hard cases and the echo example come from the same test
material. Audio is stored as Ogg Vorbis at 16 kHz to keep the repository small. Scores
shown in the demo are read from results/, not recomputed here.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from selab.eval import conditions
from selab.eval.methods import build_methods

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "demo" / "assets"
RESULTS = ROOT / "results"
METHODS = ["noisy", "specsub", "wiener", "neural", "rnnoise", "dfn3"]
RATE = 16000


def write_group(tracks: dict[Path, np.ndarray]) -> float:
    """Write the tracks of one clip with one shared gain, so their loudness stays comparable.
    The gain only lowers the level when the loudest track would otherwise clip."""
    peak = max(float(np.max(np.abs(x))) for x in tracks.values() if len(x))
    gain = min(1.0, 0.95 / peak) if peak > 0 else 1.0
    for path, x in tracks.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.asarray(x * gain, dtype=np.float32), RATE, format="OGG", subtype="VORBIS")
    return gain


def transcripts() -> dict[str, str]:
    import zipfile

    with zipfile.ZipFile(conditions.DATA / "raw" / "valentini" / "testset_txt.zip") as z:
        return {Path(n).stem: z.read(n).decode("utf-8", "replace").strip() for n in z.namelist() if n.endswith(".txt")}


def read_rows(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def scores_by_key(rows: list[dict]) -> dict[str, dict[str, dict[str, float]]]:
    out: dict = {}
    for r in rows:
        out.setdefault(r["key"], {})[r["method"]] = {k: float(r[k]) for k in ("si_sdr", "stoi", "estoi")}
    return out


def pick_grid(test_rows: list[dict]) -> list[dict]:
    """For each noise type and SNR, the first utterance (by id) lasting 2.5 to 4 s,
    alternating between the two test speakers."""
    picked, turn = [], 0
    for noise in ("bus", "cafe", "living", "office", "psquare"):
        for snr in (2.5, 7.5, 12.5, 17.5):
            speakers = ["p232", "p257"] if turn % 2 == 0 else ["p257", "p232"]
            turn += 1
            choice = None
            for spk in speakers:
                cands = [r for r in test_rows if r["noise"] == noise and float(r["snr_db"]) == snr
                         and r["speaker"] == spk and 2.5 * RATE <= int(r["samples"]) <= 4.0 * RATE]
                if cands:
                    choice = sorted(cands, key=lambda r: r["id"])[0]
                    break
            if choice is None:
                raise RuntimeError(f"no clip for {noise} {snr}")
            picked.append(choice)
    return picked


def echo_phases(curves: dict, sig: dict, lin: np.ndarray, pf: np.ndarray, segments: dict) -> dict:
    """Per phase of the call: mean echo reduction, share of moments where processing made the echo louder,
    and how the output level compares with the microphone (all measured on the unscaled signals)."""
    level = lambda x: 10 * np.log10(np.mean(np.asarray(x, float) ** 2) + 1e-12)  # noqa: E731
    out = {}
    windows = dict(segments, learn=(0.0, 2.0), settled=(2.0, segments["far1"][1]),
                   far2_early=(segments["far2"][0], segments["far2"][0] + 2.0), far2_late=(segments["far2"][0] + 2.0, segments["far2"][1]))
    for name, (a, b) in windows.items():
        entry = {}
        for key in ("linear", "postfilter"):
            v = np.array([x for i, x in enumerate(curves[key]) if x is not None and a <= (i + 0.5) * 0.1 < b])
            if len(v):
                entry[key] = {"erle_mean_db": round(float(v.mean()), 1), "share_louder": round(float(np.mean(v < 0)), 2)}
        i, j = int(a * RATE), int(b * RATE)
        entry["output_vs_mic_db"] = {"linear": round(level(lin[i:j]) - level(sig["mic"][i:j]), 1),
                                     "postfilter": round(level(pf[i:j]) - level(sig["mic"][i:j]), 1)}
        out[name] = entry
    return out


def echo_story(sc: dict, sig: dict, lin: dict, segments: dict) -> dict:
    """What happens to the adaptive filter during double talk in the example call: when the detector first
    stops the learning, the short moments after that when the filter still learned while the person in the
    room talked, and for each such moment a check: the same call with the room voice removed around it."""
    from selab import _core
    from selab.eval.echo import erle_curve

    block = 128
    a, b = (int(t * RATE) for t in segments["double"])
    dt, adapted, far = lin["double_talk"], lin["adapted"], sc["far"]
    first = a + int(np.argmax(dt[a:b]))
    level = lambda x: 10 * np.log10(np.mean(np.asarray(x, float) ** 2) + 1e-12)  # noqa: E731
    speech = far[: int(segments["far1"][1] * RATE)]
    speech_level = float(np.median([level(speech[i:i + 1600]) for i in range(0, len(speech), 1600)]))

    starts = [i for i in range(first, b, block) if adapted[i]]
    episodes: list[list[int]] = []  # learning moments closer than 0.2 s belong to one episode
    for i in starts:
        if episodes and i - episodes[-1][-1] <= int(0.2 * RATE):
            episodes[-1].append(i)
        else:
            episodes.append([i])

    def mean_erle(out: np.ndarray, start_s: float) -> float:
        c = erle_curve(sig["echo"], out - sig["near"] - sig["noise"])
        k = (np.arange(len(c)) + 0.5) * 0.1
        v = c[(k >= start_s) & (k < segments["double"][1]) & np.isfinite(c)]
        return round(float(v.mean()), 1) if len(v) else float("nan")

    result = []
    for ep in episodes:
        lo, hi = ep[0] - 4 * block, ep[-1] + 5 * block
        mic = sig["mic"].copy()
        mic[lo:hi] = (sig["echo"] + sig["noise"])[lo:hi]
        check = _core.run_echo_canceller(mic, far, post_filter=False)
        from_s = round(hi / RATE + 0.2, 1)
        result.append({"start_s": round(ep[0] / RATE, 2), "end_s": round((ep[-1] + block) / RATE, 2),
                       "learning_ms": len(ep) * block * 1000 // RATE,
                       "far_level_db": round(level(far[ep[0]:ep[-1] + block]), 1),
                       "removed_s": [round(lo / RATE, 2), round(hi / RATE, 2)], "measured_from_s": from_s,
                       "erle_after_db": mean_erle(lin["output"], from_s),
                       "erle_after_without_db": mean_erle(check["output"], from_s)})
    return {"detected_after_ms": round(1000 * (first - a) / RATE), "far_speech_level_db": round(speech_level, 1),
            "episodes": result}


def speech_seconds(uid: str, from_s: float, to_s: float) -> float:
    """Seconds of speech in part of one test utterance: 20 ms frames within 25 dB of its loudest frame."""
    row = next(r for r in conditions.test_rows() if r["id"] == uid)
    x, _ = sf.read(conditions.DATA / row["clean"], dtype="float32")
    n = len(x) // 320
    level = 10 * np.log10((x[: n * 320].astype(float).reshape(n, 320) ** 2).mean(1) + 1e-12)
    k = (np.arange(n) + 0.5) * 0.02
    return float(np.sum((level > level.max() - 25) & (k >= from_s) & (k < to_s)) * 0.02)


def echo_sentences(utterances: dict, segments: dict, duration: float) -> list[dict]:
    """The sentences each talker reads, where they start and end in the call, and where the test's timeline
    cuts away a noticeable part of one (at least 0.1 s of speech)."""
    text = transcripts()
    gap = segments["near"]  # the caller is silent here
    out = []
    for who, items in (("caller", utterances["far"]), ("room", utterances["near"])):
        for uid, start, length in items:
            s, e = start / RATE, (start + length) / RATE
            end_of_talk = duration if who == "caller" else segments["near"][1]
            keep = [(s, e)]
            if who == "caller":
                keep = [(max(s, a), min(e, b)) for a, b in ((0.0, gap[0]), (gap[1], duration)) if max(s, a) < min(e, b)]
            keep = [(a, min(b, end_of_talk)) for a, b in keep if a < end_of_talk]
            for a, b in keep:
                notes = []
                if a > s and speech_seconds(uid, 0.0, a - s) >= 0.1:
                    notes.append(f"starts at {a:g} s, mid-sentence")
                if b < e and speech_seconds(uid, b - s, e - s) >= 0.1:
                    notes.append(f"cut off at {b:g} s")
                out.append({"who": who, "start_s": round(a, 2), "end_s": round(b, 2), "text": text.get(uid, ""),
                            "utterance": uid, "note": "; ".join(notes)})
    return sorted(out, key=lambda r: r["start_s"])


def main() -> int:
    methods = build_methods(METHODS)
    test_rows = conditions.test_rows()
    test_scores = scores_by_key(read_rows(RESULTS / "per_item" / "test.csv.gz"))
    manifest: dict = {"sample_rate": RATE, "methods": METHODS, "grid": [], "hard_cases": [], "echo": {}}

    for r in pick_grid(test_rows):
        clean, _ = sf.read(conditions.DATA / r["clean"], dtype="float32")
        noisy, _ = sf.read(conditions.DATA / r["noisy"], dtype="float32")
        noisy48, _ = sf.read(conditions.DATA / r["noisy_48k"], dtype="float32")
        files = {"clean": f"grid/{r['id']}_clean.ogg"}
        tracks = {ASSETS / files["clean"]: clean}
        for m in METHODS:
            files[m] = f"grid/{r['id']}_{m}.ogg"
            tracks[ASSETS / files[m]] = methods[m].run(noisy, noisy48)
        write_group(tracks)
        manifest["grid"].append({"id": r["id"], "speaker": r["speaker"], "noise": r["noise"],
                                 "snr_db": float(r["snr_db"]), "files": files, "scores": test_scores[r["id"]]})
        print("grid", r["id"], r["noise"], r["snr_db"], flush=True)

    # Hard cases, chosen by rule from the results.
    cache: dict = {}
    reverb_scores = scores_by_key(read_rows(RESULTS / "per_item" / "reverb_sweep.csv.gz"))
    reverb_items = [it for it in conditions.build_items(json.loads((RESULTS / "noise_selection.json").read_text()))
                    if it.set == "reverb_sweep" and it.rt60_s == 0.7]
    # Strong reverberation: the RT60 0.7 s item where the best method's SI-SDR is closest to the median.
    best = {it.key: max(reverb_scores[it.key][m]["si_sdr"] for m in METHODS[1:]) for it in reverb_items}
    median = float(np.median(list(best.values())))
    rev = min(reverb_items, key=lambda it: (abs(best[it.key] - median), it.key))
    # Babble at low SNR: the cafe clip at 2.5 dB where the small neural model gains least.
    cafe = [r for r in test_rows if r["noise"] == "cafe" and float(r["snr_db"]) == 2.5]
    babble = min(cafe, key=lambda r: (test_scores[r["id"]]["neural"]["si_sdr"] - test_scores[r["id"]]["noisy"]["si_sdr"], r["id"]))
    # High SNR: the 17.5 dB clip where RNNoise lowers SI-SDR the most.
    high = [r for r in test_rows if float(r["snr_db"]) == 17.5]
    quiet = min(high, key=lambda r: (test_scores[r["id"]]["rnnoise"]["si_sdr"] - test_scores[r["id"]]["noisy"]["si_sdr"], r["id"]))

    cases = [
        ("babble", "Babble at low SNR", babble, None),
        ("high_snr", "A clean recording made worse", quiet, None),
        ("reverb", "Strong reverberation", None, rev),
    ]
    for name, title, row, item in cases:
        if row is not None:
            clean, _ = sf.read(conditions.DATA / row["clean"], dtype="float32")
            noisy, _ = sf.read(conditions.DATA / row["noisy"], dtype="float32")
            noisy48, _ = sf.read(conditions.DATA / row["noisy_48k"], dtype="float32")
            key, scores = row["id"], test_scores[row["id"]]
            info = {"utterance": row["id"], "noise": row["noise"], "snr_db": float(row["snr_db"]), "set": "test"}
        else:
            noisy, clean, noisy48 = conditions.load_item(item, cache)
            key, scores = item.key, reverb_scores[item.key]
            info = {"utterance": item.utterance, "noise": item.noise, "snr_db": item.snr_db, "rt60_s": item.rt60_s,
                    "set": "reverb_sweep"}
        files = {"clean": f"hard/{name}_clean.ogg"}
        tracks = {ASSETS / files["clean"]: clean}
        for m in METHODS:
            files[m] = f"hard/{name}_{m}.ogg"
            tracks[ASSETS / files[m]] = methods[m].run(noisy, noisy48)
        write_group(tracks)
        manifest["hard_cases"].append({"name": name, "title": title, "key": key, **info, "files": files, "scores": scores})
        print("hard case", name, key, flush=True)

    # Echo example: the test scenario whose post-filter ERLE after double talk is the median.
    from selab import _core
    from selab.eval.echo import DURATION, SEGMENTS, build_scenario, erle_curve

    echo_rows = [r for r in read_rows(RESULTS / "echo" / "echo_scenarios.csv")
                 if r["condition"] == "linear" and r["variant"] == "linear_postfilter"]
    echo_rows.sort(key=lambda r: (float(r["erle_far2_db"]), int(r["scenario"])))
    chosen = echo_rows[len(echo_rows) // 2]
    rows = conditions.test_rows()
    sc = build_scenario(int(chosen["scenario"]), [r for r in rows if r["speaker"] == "p232"],
                        [r for r in rows if r["speaker"] == "p257"])
    sig = sc["linear"]
    lin = _core.run_echo_canceller(sig["mic"], sc["far"], post_filter=False)
    pf = _core.run_echo_canceller(sig["mic"], sc["far"])
    files = {"far": "echo/far_end.ogg", "mic": "echo/microphone.ogg", "linear": "echo/adaptive_filter.ogg",
             "postfilter": "echo/adaptive_filter_postfilter.ogg", "near": "echo/near_end_reference.ogg"}
    # The microphone, the outputs and the reference share one gain, so their loudness compares directly.
    # The loudspeaker track is another kind of signal; it is set to the loudness of the echo in the
    # microphone track while only the caller talks.
    gain = write_group({ASSETS / files[k]: x for k, x in (("mic", sig["mic"]), ("linear", lin["output"]),
                                                          ("postfilter", pf["output"]), ("near", sig["near"]))})
    a, b = (int(t * RATE) for t in SEGMENTS["far1"])
    far_gain = gain * float(np.sqrt(np.mean(sig["mic"][a:b] ** 2) / (np.mean(sc["far"][a:b] ** 2) + 1e-12)))
    write_group({ASSETS / files["far"]: sc["far"] * far_gain})
    curves = {}
    for k, out in (("linear", lin["output"]), ("postfilter", pf["output"])):
        c = erle_curve(sig["echo"], out - sig["near"] - sig["noise"])
        curves[k] = [None if not np.isfinite(v) else round(float(v), 2) for v in c]
    dt = pf["double_talk"]
    frames = len(curves["linear"])
    step = len(dt) // frames
    manifest["echo"] = {"scenario": int(chosen["scenario"]), "condition": "linear", "duration_s": DURATION,
                        "segments_s": SEGMENTS, "frame_s": 0.1, "files": files, "erle_db": curves,
                        "double_talk_flag": [round(float(dt[i * step:(i + 1) * step].mean()), 2) for i in range(frames)],
                        "scores": {k: chosen[k] for k in chosen if k.startswith(("erle", "near"))},
                        "phases": echo_phases(curves, sig, lin["output"], pf["output"], SEGMENTS),
                        "sentences": echo_sentences(sc["utterances"], SEGMENTS, DURATION),
                        "double_talk_story": echo_story(sc, sig, lin, SEGMENTS)}
    (ASSETS / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    total = sum(p.stat().st_size for p in ASSETS.rglob("*") if p.is_file())
    print(f"demo assets: {total / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
