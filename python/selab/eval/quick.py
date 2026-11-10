"""Quick scores on a fixed random subset of the development split.

For checking methods during development and for tuning. Never touches the test set.

    python -m selab.eval.quick --n 100 --out logs/quick_dev.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from selab.eval.methods import build_methods
from selab.metrics import all_metrics, bootstrap_ci

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"


def dev_subset(n: int, seed: int = 0) -> list[dict]:
    rows = list(csv.DictReader((DATA / "prepared" / "manifests" / "dev.csv").open(encoding="utf-8")))
    idx = np.random.default_rng(seed).choice(len(rows), size=min(n, len(rows)), replace=False)
    return [rows[i] for i in sorted(idx)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--methods", nargs="*")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    methods = build_methods(args.methods)
    rows = dev_subset(args.n)
    scores = {m: {"si_sdr": [], "stoi": [], "estoi": []} for m in methods}
    for r in rows:
        clean, _ = sf.read(DATA / r["clean"], dtype="float32")
        noisy16, _ = sf.read(DATA / r["noisy"], dtype="float32")
        noisy48, _ = sf.read(DATA / r["noisy_48k"], dtype="float32")
        for name, method in methods.items():
            est = method.run(noisy16, noisy48)
            for k, v in all_metrics(est, clean, 16000).items():
                scores[name][k].append(v)
    summary = {}
    base = scores["noisy"] if "noisy" in scores else None
    for name, s in scores.items():
        summary[name] = {"latency_ms": methods[name].latency_ms}
        for k, values in s.items():
            mean, lo, hi = bootstrap_ci(np.array(values))
            summary[name][k] = [round(mean, 3), round(lo, 3), round(hi, 3)]
            if base is not None and name != "noisy":
                d, dlo, dhi = bootstrap_ci(np.array(values) - np.array(base[k]))
                summary[name][f"{k}_gain"] = [round(d, 3), round(dlo, 3), round(dhi, 3)]
    print(f"{len(rows)} development utterances; mean [95% bootstrap interval]")
    for name, s in summary.items():
        print(f"  {name:8s} SI-SDR {s['si_sdr']}  ESTOI {s['estoi']}  " + (f"gain SI-SDR {s.get('si_sdr_gain')}" if 'si_sdr_gain' in s else ""))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"n": len(rows), "summary": summary}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
