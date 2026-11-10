"""Run every method on the test set and the controlled sweeps; write per-item scores.

    python -m selab.eval.run_all                 # everything (about 20 minutes on 6 cores)
    python -m selab.eval.run_all --limit 20      # quick timing run on the first items of each set

Outputs in results/:
  per_item/test.csv.gz, per_item/noise_sweep.csv.gz, per_item/reverb_sweep.csv.gz
      one row per item and method: SI-SDR, STOI, ESTOI at 16 kHz
  per_item/test_48k.csv.gz
      the 48 kHz reference models scored at their native rate on the full test set
  noise_selection.json, echo/ (echo canceller scenarios), stage_evaluate.json
Items are processed in parallel; each worker builds the methods once.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf

from selab.eval import conditions
from selab.eval.conditions import Item
from selab.metrics import all_metrics

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
METHODS = ["noisy", "specsub", "wiener", "neural", "rnnoise", "dfn3"]

_methods = None
_cache: dict = {}


def _worker_init() -> None:
    global _methods
    from selab.eval.methods import build_methods

    _methods = build_methods(METHODS)
    missing = set(METHODS) - set(_methods)
    if missing:
        raise RuntimeError(f"methods not available: {sorted(missing)}")


def _score(item: Item) -> list[dict]:
    noisy, reference, noisy48 = conditions.load_item(item, _cache)
    rows = []
    for name, method in _methods.items():
        est = method.run(noisy, noisy48)
        scores = all_metrics(est, reference, conditions.RATE)
        rows.append({**asdict(item), "method": name, **{k: round(v, 4) for k, v in scores.items()}})
    if noisy48 is not None:
        r = _cache["test_rows"][item.utterance]
        clean48, _ = sf.read(conditions.DATA / r["clean_48k"], dtype="float32")
        for name in ("noisy", "rnnoise", "dfn3"):
            if name == "noisy":
                est48 = noisy48
            elif name == "rnnoise":
                from selab import _core

                est48 = _core.Processor("rnnoise").process(noisy48)
            else:
                est48 = _methods["dfn3"].extra.enhance(noisy48)
            scores = all_metrics(est48, clean48, 48000)
            rows.append({**asdict(item), "set": "test_48k", "method": name, **{k: round(v, 4) for k, v in scores.items()}})
    return rows


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["set", "key", "utterance", "speaker", "noise", "category", "snr_db", "rt60_s", "method", "si_sdr", "stoi", "estoi"]
    rows = sorted(rows, key=lambda r: (r["key"], METHODS.index(r["method"])))
    # gzip with mtime=0, so the file carries no timestamp and is byte-identical across runs.
    with gzip.GzipFile(path, "wb", mtime=0) as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(results: Path) -> None:
    manifest = {
        "stage": "evaluate",
        "inputs": {p.relative_to(ROOT).as_posix(): _sha256(p) for p in [
            ROOT / "config" / "classic.json", ROOT / "config" / "noise.json", ROOT / "config" / "splits.json",
            ROOT / "models" / "neural_mask_gru.onnx", ROOT / "data" / "prepared" / "stage_prepare.json"]},
        "outputs": {p.relative_to(results).as_posix(): _sha256(p) for p in sorted([*results.rglob("*.csv"), *results.rglob("*.csv.gz")])},
    }
    (results / "stage_evaluate.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="only the first N items of each set (timing run)")
    parser.add_argument("--echo-scenarios", type=int, default=20)
    parser.add_argument("--skip-echo", action="store_true")
    parser.add_argument("--results", type=Path, default=RESULTS, help="output folder (default: results/)")
    parser.add_argument("--write-limited", action="store_true", help="write results even with --limit (for testing)")
    parser.add_argument("--echo-only", action="store_true", help="rerun only the echo scenarios")
    args = parser.parse_args()
    results = args.results
    if args.echo_only:
        from selab.eval.echo import evaluate

        evaluate(args.echo_scenarios, results / "echo")
        _write_manifest(results)
        return 0

    selection = conditions.select_sweep_noises()
    items = conditions.build_items(selection)
    if args.limit:
        by_set = defaultdict(list)
        for it in items:
            by_set[it.set].append(it)
        items = [it for group in by_set.values() for it in group[: args.limit]]
    print(f"{len(items)} items x {len(METHODS)} methods, {args.workers} workers", flush=True)

    t0 = time.perf_counter()
    out: dict[str, list[dict]] = defaultdict(list)
    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as pool:
        for k, rows in enumerate(pool.map(_score, items, chunksize=4)):
            for r in rows:
                out[r["set"]].append(r)
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(items)} items, {time.perf_counter() - t0:.0f} s", flush=True)
    elapsed = time.perf_counter() - t0
    print(f"scored {len(items)} items in {elapsed:.0f} s ({elapsed / len(items):.2f} s per item)", flush=True)
    if args.limit and not args.write_limited:
        return 0

    for name, rows in out.items():
        _write(results / "per_item" / f"{name}.csv.gz", rows)
    (results / "noise_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")

    if not args.skip_echo:
        from selab.eval.echo import evaluate

        evaluate(args.echo_scenarios, results / "echo")

    _write_manifest(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
