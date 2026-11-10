"""Tune the classic suppressors on the development speakers (never on the test set).

A small grid per gain rule. The selection rule: highest mean SI-SDR among settings whose
mean ESTOI is not below that of the noisy input. Writes config/classic.json and the full
grid to results/dev/tuning_classic.json.

    python -m selab.eval.tune_classic --n 200
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from selab import _core
from selab.eval.quick import DATA, dev_subset
from selab.metrics import all_metrics

ROOT = Path(__file__).resolve().parents[3]

GRID = {
    "specsub": {"oversubtraction": [1.0, 1.5, 2.0, 3.0, 4.0, 6.0], "gain_floor": [0.05, 0.1, 0.2, 0.3]},
    "wiener": {"dd_alpha": [0.95, 0.98], "gain_floor": [0.05, 0.1, 0.15, 0.2, 0.3]},
}


def score(method: str, options: dict, clips: list) -> dict:
    values = {"si_sdr": [], "stoi": [], "estoi": []}
    for clean, noisy in clips:
        est = _core.Processor(method, **options).process(noisy) if method != "noisy" else noisy
        for k, v in all_metrics(est, clean, 16000).items():
            values[k].append(v)
    return {k: float(np.mean(v)) for k, v in values.items()}


_CLIPS: list = []


def _init(n: int) -> None:
    rows = dev_subset(n, seed=1)
    _CLIPS[:] = [(sf.read(DATA / r["clean"], dtype="float32")[0], sf.read(DATA / r["noisy"], dtype="float32")[0])
                 for r in rows]


def _score_task(task: tuple[str, dict]) -> tuple[str, dict, dict]:
    method, options = task
    return method, options, score(method, options, _CLIPS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = [("noisy", {})] + [
        (method, dict(zip(grid, values)))
        for method, grid in GRID.items()
        for values in itertools.product(*grid.values())
    ]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.n,)) as pool:
        results = list(pool.map(_score_task, tasks))
    noisy = results[0][2]
    table, chosen = [], {}
    for method in GRID:
        best = None
        for m, options, s in results[1:]:
            if m != method:
                continue
            table.append({"method": method, **options, **{k: round(v, 4) for k, v in s.items()}})
            print(method, options, {k: round(v, 3) for k, v in s.items()}, flush=True)
            if s["estoi"] >= noisy["estoi"] and (best is None or s["si_sdr"] > best[1]["si_sdr"]):
                best = (options, s)
        if best is None:
            raise RuntimeError(f"no {method} setting keeps ESTOI at the noisy level")
        chosen[method] = best[0]
    (ROOT / "config" / "classic.json").write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
    out = ROOT / "results" / "dev" / "tuning_classic.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"utterances": args.n, "split": "dev", "noisy": noisy, "grid": table, "chosen": chosen},
                              indent=2) + "\n", encoding="utf-8")
    print("chosen", chosen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
