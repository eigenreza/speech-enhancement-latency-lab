"""Prepare the downloaded data for training and evaluation.

Steps: extract the archives, resample Valentini speech from 48 kHz to 16 kHz, write
per-split manifests (utterance, speaker, noise type, SNR), and pack the training and
development audio into memory-mappable int16 arrays for fast training.

Outputs go under data/prepared/. A stage manifest records the config and input hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
RAW = DATA / "raw"
EXTRACTED = DATA / "extracted"
PREPARED = DATA / "prepared"
SPLITS = ROOT / "config" / "splits.json"
SOURCES = ROOT / "config" / "data_sources.json"

VALENTINI_SETS = {
    "train": ("clean_trainset_28spk_wav", "noisy_trainset_28spk_wav", "log_trainset_28spk.txt"),
    "test": ("clean_testset_wav", "noisy_testset_wav", "log_testset.txt"),
}


def extract_all() -> None:
    for group in ("valentini", "demand"):
        for archive in sorted((RAW / group).glob("*.zip")):
            marker = EXTRACTED / group / f".{archive.stem}.done"
            if marker.exists():
                continue
            print(f"extracting {archive.name}", flush=True)
            with zipfile.ZipFile(archive) as z:
                z.extractall(EXTRACTED / group)
            marker.touch()


def find_one(base: Path, name: str) -> Path:
    hits = [p for p in base.rglob(name) if "__MACOSX" not in p.parts]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one {name} under {base}, found {len(hits)}")
    return hits[0]


def read_log(path: Path) -> dict[str, tuple[str, float]]:
    """Valentini log lines: utterance id, noise type, SNR in dB."""
    table = {}
    for line in path.read_text(encoding="latin-1").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        table[parts[0]] = (" ".join(parts[1:-1]), float(parts[-1]))
    return table


def resample_pair(task: tuple[str, str, str, str]) -> tuple[str, int]:
    clean_in, noisy_in, clean_out, noisy_out = task
    n = 0
    for src, dst in ((clean_in, clean_out), (noisy_in, noisy_out)):
        dst_path = Path(dst)
        if not dst_path.exists():
            x, rate = sf.read(src, dtype="float64")
            if rate != 48000:
                raise ValueError(f"{src}: expected 48 kHz, got {rate}")
            y = resample_poly(x, 1, 3)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(dst_path, np.clip(y, -1.0, 32767 / 32768), 16000, subtype="PCM_16")
        n = sf.info(str(dst_path)).frames
    return Path(clean_out).stem, n


def prepare_valentini(workers: int) -> dict[str, list[dict]]:
    splits = json.loads(SPLITS.read_text())
    dev = set(splits["dev_speakers"])
    base = EXTRACTED / "valentini"
    logs = {}
    for split, (_, _, log_name) in VALENTINI_SETS.items():
        logs[split] = read_log(find_one(base, log_name))

    rows: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    for split, (clean_dir, noisy_dir, _) in VALENTINI_SETS.items():
        clean_root = find_one(base, clean_dir)
        noisy_root = find_one(base, noisy_dir)
        tasks = []
        for clean in sorted(clean_root.glob("*.wav")):
            noisy = noisy_root / clean.name
            if not noisy.exists():
                raise FileNotFoundError(noisy)
            speaker = clean.stem.split("_")[0]
            target = "dev" if split == "train" and speaker in dev else split
            out = PREPARED / "valentini16k" / target
            tasks.append((str(clean), str(noisy), str(out / "clean" / clean.name), str(out / "noisy" / clean.name)))
        print(f"resampling {len(tasks)} {split} pairs", flush=True)
        with ProcessPoolExecutor(workers) as pool:
            lengths = dict(pool.map(resample_pair, tasks, chunksize=32))
        for clean_in, noisy_in, clean_out, noisy_out in tasks:
            utt = Path(clean_in).stem
            noise, snr = logs[split][utt]
            target = Path(clean_out).parents[1].name
            rows[target].append({
                "id": utt,
                "speaker": utt.split("_")[0],
                "noise": noise,
                "snr_db": snr,
                "samples": lengths[utt],
                "clean": Path(clean_out).relative_to(DATA).as_posix(),
                "noisy": Path(noisy_out).relative_to(DATA).as_posix(),
                "clean_48k": Path(clean_in).relative_to(DATA).as_posix(),
                "noisy_48k": Path(noisy_in).relative_to(DATA).as_posix(),
            })
    return rows


def write_manifests(rows: dict[str, list[dict]]) -> None:
    out = PREPARED / "manifests"
    out.mkdir(parents=True, exist_ok=True)
    for split, items in rows.items():
        with (out / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0].keys()))
            writer.writeheader()
            writer.writerows(items)
        print(f"{split}: {len(items)} utterances, {len({r['speaker'] for r in items})} speakers", flush=True)


def pack(split: str) -> None:
    """Concatenate a split into int16 arrays plus an offsets table, for memory mapping."""
    rows = list(csv.DictReader((PREPARED / "manifests" / f"{split}.csv").open(encoding="utf-8")))
    total = sum(int(r["samples"]) for r in rows)
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum([int(r["samples"]) for r in rows], out=offsets[1:])
    for kind in ("clean", "noisy"):
        target = PREPARED / "packed" / f"{split}_{kind}.int16.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        array = np.lib.format.open_memmap(target, mode="w+", dtype=np.int16, shape=(total,))
        for i, r in enumerate(rows):
            x, rate = sf.read(DATA / r[kind], dtype="int16")
            assert rate == 16000 and len(x) == int(r["samples"])
            array[offsets[i] : offsets[i + 1]] = x
        array.flush()
        del array
    np.save(PREPARED / "packed" / f"{split}_offsets.npy", offsets)
    print(f"packed {split}: {total / 16000 / 3600:.2f} h", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def write_stage_manifest() -> None:
    manifest = {
        "stage": "prepare",
        "config": {p.name: sha256(p) for p in (SPLITS, SOURCES, Path(__file__))},
        "outputs": {p.name: sha256(p) for p in sorted((PREPARED / "manifests").glob("*.csv"))},
    }
    (PREPARED / "stage_prepare.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    extract_all()
    rows = prepare_valentini(args.workers)
    write_manifests(rows)
    for split in ("train", "dev"):
        pack(split)
    write_stage_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
