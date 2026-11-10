"""Measure the cost of every method: latency, real-time factor, peak memory, model size.

Per-frame methods run in the C++ benchmark tool (selab_bench): one thread pinned to one
core, raised priority, 20,000 frames of noise after 500 warm-up frames. Each method is
measured 5 times and the median run is reported. DeepFilterNet3 is measured as
published, offline over whole files with ONNX Runtime on one thread; this is a lower
bound on its streaming cost.

    python -m selab.eval.cost
Writes results/cost.json. Run it on an otherwise idle machine.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "build"
NEURAL = ROOT / "models" / "neural_mask_gru.onnx"

BENCH_METHODS = {
    "specsub": [],
    "wiener": [],
    "neural": [f"model={NEURAL}"],
    "rnnoise": [],
    "aec_linear": [],
    "aec": [],
}


def cpu_model() -> str:
    if sys.platform == "win32":
        import winreg

        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def bench_executable() -> Path:
    exe = BUILD / ("selab_bench.exe" if sys.platform == "win32" else "selab_bench")
    if not exe.exists():
        raise FileNotFoundError(f"{exe} not found; build first")
    return exe


def run_bench(method: str, extra: list[str], repeats: int, frames: int, core: int) -> dict:
    runs = []
    for _ in range(repeats):
        out = subprocess.run([str(bench_executable()), method, f"frames={frames}", f"core={core}", *extra],
                             capture_output=True, text=True, check=True)
        runs.append(json.loads(out.stdout))
    runs.sort(key=lambda r: r["mean_us"])
    median = runs[len(runs) // 2]
    return {
        "sample_rate": median["sample_rate"], "hop": median["hop"], "latency_ms": median["latency_ms"],
        "mean_us_per_frame": median["mean_us"], "p99_us_per_frame": median["p99_us"],
        "rtf": median["rtf"], "rtf_runs": [round(r["rtf"], 6) for r in runs],
        "peak_memory_mb": median["peak_memory_mb"], "measurement": "per frame, C++, one pinned core",
    }


def onnx_parameters(paths: list[Path]) -> int:
    total = 0
    for p in paths:
        for init in onnx.load(str(p)).graph.initializer:
            total += int(np.prod(init.dims)) if init.dims else 1
    return total


def rnnoise_parameters() -> int:
    data = next((ROOT / "models" / "pretrained").glob("rnnoise_data-*/src/rnnoise_data.c"))
    text = data.read_text(encoding="utf-8", errors="replace")
    # Each weight matrix is stored twice (float and int8) plus sparse indices; count every
    # learned value once: float weights, biases and diagonal recurrent terms.
    arrays = re.findall(r"static const float (\w+)\[(\d+)\]", text)
    return int(sum(int(n) for name, n in arrays if name.endswith(("_weights_float", "_bias", "_diag"))
                   and not name.endswith("_subias")))


def dfn3_offline(files: int, repeats: int) -> dict:
    from selab.refmodels.dfn3 import DeepFilterNet3

    rows = list(csv.DictReader((ROOT / "data" / "prepared" / "manifests" / "test.csv").open(encoding="utf-8")))[:files]
    audio = [sf.read(ROOT / "data" / r["noisy_48k"], dtype="float32")[0] for r in rows]
    seconds = sum(len(a) for a in audio) / 48000
    model = DeepFilterNet3(threads=1)
    model.enhance(audio[0])
    rtfs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for a in audio:
            model.enhance(a)
        rtfs.append((time.perf_counter() - t0) / seconds)
    rtfs.sort()
    return {"sample_rate": 48000, "hop": 480, "latency_ms": model.latency_ms, "rtf": rtfs[len(rtfs) // 2],
            "rtf_runs": [round(r, 6) for r in rtfs], "audio_seconds": round(seconds, 1),
            "measurement": "offline over whole files, ONNX Runtime, one thread (lower bound on streaming cost)"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--frames", type=int, default=20000)
    parser.add_argument("--core", type=int, default=2)
    args = parser.parse_args()

    result = {"cpu": cpu_model(), "threads": 1, "build": "Release, AVX2 and FMA enabled for all C and C++ code",
              "repeats": args.repeats, "frames_per_run": args.frames, "methods": {}}
    for method, extra in BENCH_METHODS.items():
        print(f"benchmarking {method}", flush=True)
        result["methods"][method] = run_bench(method, extra, args.repeats, args.frames, args.core)
    print("benchmarking dfn3 (offline)", flush=True)
    result["methods"]["dfn3"] = dfn3_offline(files=60, repeats=3)

    dfn_dir = ROOT / "models" / "pretrained" / "DeepFilterNet3_onnx" / "export"
    sizes = {
        "specsub": (0, 0.0), "wiener": (0, 0.0), "aec_linear": (0, 0.0), "aec": (0, 0.0),
        "neural": (onnx_parameters([NEURAL]), NEURAL.stat().st_size / 1e6),
        "dfn3": (onnx_parameters(sorted(dfn_dir.glob("*.onnx"))),
                 sum(p.stat().st_size for p in dfn_dir.glob("*.onnx")) / 1e6),
    }
    rn = rnnoise_parameters()
    sizes["rnnoise"] = (rn, None)
    for m, (params, mb) in sizes.items():
        result["methods"][m]["parameters"] = params
        result["methods"][m]["model_file_mb"] = None if mb is None else round(mb, 2)
    out = ROOT / "results" / "cost.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for m, r in result["methods"].items():
        print(f"  {m:10s} latency {r['latency_ms']:5.1f} ms  RTF {r['rtf']:.5f}  params {r['parameters']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
