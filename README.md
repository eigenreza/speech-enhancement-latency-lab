# Speech Enhancement Latency Lab

Real-time speech cleanup for calls and online meetings, built twice: once with classic (traditional) audio signal processing and once with a small neural network, both running frame by frame in C++. The project measures, on open data, how much speech quality the neural model adds, what it costs in latency and CPU, and where each approach fails. An acoustic echo canceller with an adaptive filter covers the second classic problem of call audio, the far-end voice coming back from the loudspeaker into the microphone.

**Live demo: https://speech-enhancement-latency-lab.streamlit.app**

## The question and the short answer

How much speech quality does a small neural model add over classic DSP for call and meeting audio, what does it cost, and in which conditions does each approach fail?

<!-- table:headline:start -->
- On 824 test recordings, the small neural model (544k parameters) improves SI-SDR by +8.4 dB over the noisy input; the best classic method, a Wiener filter, by +3.9 dB. Paired difference: +4.5 [4.3, 4.8] dB.
- Both run at 20 ms algorithmic latency. The neural model costs 104 µs per 10 ms frame on one CPU core (real-time factor 0.0104), the Wiener filter 18 µs (0.0018).
- The gap is about the same for stationary and non-stationary noise (+5.6 and +5.3 dB in the controlled sweep).
- DeepFilterNet3 gains +10.5 dB at 40 ms latency. RNNoise gains +3.8 dB on average, with large gains at low SNR and small losses on nearly clean input (15 dB: -0.1 and -0.3 dB).
- Reverberation lowers every method's score; none of them removes it.
- The echo canceller reduces echo by 22 dB with only the far end talking (linear loudspeaker, with post-filter); double talk remains the hard case.
<!-- table:headline:end -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/quality_vs_cost_dark.png">
  <img alt="Quality gain against real-time factor and latency for five methods" src="docs/figures/quality_vs_cost_light.png">
</picture>

How to read it: each point is one method. Up means a larger quality gain over the noisy input, left means cheaper (real-time factor: processing time divided by audio duration, on one CPU core) or faster (algorithmic latency: how long the method waits before it can output a sample). Bars are 95% bootstrap intervals over the test utterances.

## How the real-time core works

All own methods are C++17 written with embedded-style discipline: a fixed sample rate and block size set at construction, no heap allocation and no locks in the audio path. Each exposes one call, `process(const float* in, float* out)`, that consumes and produces one block of samples, as a device driver would deliver them.

- **Frame and latency budget.** Noise suppression uses a 20 ms square-root Hann window with a 10 ms hop (320 and 160 samples at 16 kHz), zero-padded to a 512-point FFT. Output lags input by one hop, and one hop of input must be buffered first, so the algorithmic latency is 20 ms. The echo canceller works on 8 ms blocks (16 ms with its post-filter).
- **No allocation in the audio path.** Every buffer is allocated in the constructor. A unit test replaces the global `operator new` with a counting version and fails if any processing call allocates.
- **One code path everywhere.** The benchmark tool, the streaming tool, the unit tests and the Python experiments (through pybind11 bindings) all call the same C++ processors.
- **Neural inference.** The small model is exported to ONNX as a single 10 ms step (spectrum and recurrent state in, gain mask and new state out) and run frame by frame with ONNX Runtime on one thread. Its tensors are bound once to preallocated buffers; ONNX Runtime manages its own memory arena inside each call.

Details: [docs/realtime.md](docs/realtime.md).

## Methods

| Method | Type | What it does |
|---|---|---|
| Spectral subtraction | Classic, own C++ | Subtracts a scaled noise power estimate from each frequency bin, with a gain floor. |
| Wiener filter | Classic, own C++ | Wiener gain per bin from a decision-directed estimate of the a priori SNR. |
| Small neural model | Neural, trained here | Two-layer GRU that predicts one gain per frequency bin from the log power spectrum. |
| RNNoise | Neural, pretrained | Published RNNoise model and code (BSD-3-Clause), built into the same C++ interface. |
| DeepFilterNet3 | Neural, pretrained | Published ONNX export (MIT or Apache-2.0), run offline over whole files. |
| Acoustic echo canceller | Classic, own C++ | Partitioned-block frequency-domain NLMS adaptive filter, double-talk detector, residual-echo post-filter. |

Both classic suppressors share a minimum-statistics noise tracker. Their few parameters were tuned on development speakers only, never on the test set. Equations and design choices: [docs/methods.md](docs/methods.md) and [docs/decisions.md](docs/decisions.md).

## Data and licenses

- Speech and noisy speech: the Valentini noisy speech database (University of Edinburgh, CC BY 4.0), resampled from 48 kHz to 16 kHz. Official train and test speakers; two training speakers (p226, p287) form the development split.
- Extra noise: DEMAND recordings (CC BY-SA 3.0 per the record description) from environments never used in training, for the controlled SNR sweep.
- Rooms: simulated with pyroomacoustics (MIT) for the reverberation sweep and the echo scenarios.
- Pretrained models: RNNoise (BSD-3-Clause) and DeepFilterNet3 (MIT or Apache-2.0).

The main evaluation runs at 16 kHz for every method; the 48 kHz reference models are resampled to 16 kHz before scoring and are also scored at their native rate. Full attribution: [DATA_NOTICE.md](DATA_NOTICE.md).

## Results

Metrics: SI-SDR (scale-invariant signal-to-distortion ratio, in dB, higher is better), STOI and ESTOI (predicted intelligibility, 0 to 1). Every comparison is paired on the same utterances, with 95% bootstrap intervals over utterances. The tables below are generated from [results/](results/) by `python -m selab.eval.summarize`.

### Test set

<!-- table:main:start -->
Valentini test set, 824 utterances, 16 kHz. Gains are paired differences from the noisy input, mean [95% bootstrap interval]. Cost: one CPU core.

| Method | Latency (ms) | Real-time factor | Parameters | SI-SDR gain (dB) | ESTOI gain |
|---|---:|---:|---:|---:|---:|
| Spectral subtraction | 20 | 0.0014 | none | +3.62 [3.42, 3.82] | +0.004 [0.003, 0.005] |
| Wiener filter | 20 | 0.0018 | none | +3.89 [3.67, 4.10] | +0.002 [0.001, 0.004] |
| Small neural model (this project) | 20 | 0.0104 | 544,323 | +8.43 [8.17, 8.67] | +0.048 [0.045, 0.051] |
| RNNoise | 30 | 0.0852 | 2,888,225 | +3.83 [3.50, 4.16] | -0.003 [-0.009, 0.002] |
| DeepFilterNet3 | 40 | 0.0277 * | 950,385 | +10.51 [10.20, 10.81] | +0.078 [0.073, 0.083] |

Noisy input: SI-SDR 8.45 dB, ESTOI 0.787. \* DeepFilterNet3 cost is measured offline over whole files with ONNX Runtime on one thread, a lower bound on its streaming cost.
<!-- table:main:end -->

### Noise type and SNR

<!-- table:noise:start -->
SI-SDR gain over the noisy input (dB), controlled sweep with noise never used in training, 360 mixtures per cell (test utterances times 3 noise environments).

| Method | Stationary, 0 dB | Stationary, 15 dB | Non-stationary, 0 dB | Non-stationary, 15 dB |
|---|---:|---:|---:|---:|
| Spectral subtraction | +4.4 [4.1, 4.7] | +2.3 [2.1, 2.5] | +5.4 [5.1, 5.8] | +2.9 [2.7, 3.2] |
| Wiener filter | +4.8 [4.4, 5.2] | +2.6 [2.4, 2.8] | +5.5 [5.1, 5.9] | +3.1 [2.8, 3.4] |
| Small neural model (this project) | +13.0 [12.6, 13.4] | +5.7 [5.5, 5.9] | +14.0 [13.5, 14.4] | +5.8 [5.6, 6.0] |
| RNNoise | +11.0 [10.7, 11.2] | -0.1 [-0.2, -0.0] | +10.1 [9.8, 10.5] | -0.3 [-0.4, -0.2] |
| DeepFilterNet3 | +15.0 [14.7, 15.3] | +3.7 [3.4, 4.0] | +16.8 [16.4, 17.2] | +5.0 [4.7, 5.3] |
<!-- table:noise:end -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/gain_by_noise_and_snr_dark.png">
  <img alt="Heatmap of SI-SDR gain by method, noise type and input SNR" src="docs/figures/gain_by_noise_and_snr_light.png">
</picture>

### Reverberation

<!-- table:reverb:start -->
SI-SDR (dB) against the dry speech, simulated rooms, noise at 10 dB SNR.

| Method | anechoic | RT60 0.2 s | RT60 0.4 s | RT60 0.7 s |
|---|---:|---:|---:|---:|
| Noisy input | 10.00 | 0.04 | -5.78 | -8.54 |
| Spectral subtraction | 14.12 | 0.62 | -5.40 | -8.13 |
| Wiener filter | 14.29 | 0.59 | -5.44 | -8.19 |
| Small neural model (this project) | 18.43 | 0.96 | -5.23 | -8.25 |
| RNNoise | 13.95 | 0.32 | -7.13 | -10.66 |
| DeepFilterNet3 | 18.37 | 1.19 | -4.51 | -6.79 |
<!-- table:reverb:end -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/reverberation_dark.png">
  <img alt="SI-SDR against reverberation time for each method" src="docs/figures/reverberation_light.png">
</picture>

### Echo cancellation

<!-- table:echo:start -->
Echo canceller, simulated rooms, mean [95% bootstrap interval] over scenarios. ERLE: echo return loss enhancement. Near-end scores are measured during double talk.

| Loudspeaker | Variant | ERLE, far end only (dB) | ERLE, double talk (dB) | ERLE after double talk (dB) | Near-end SI-SDR (dB) |
|---|---|---:|---:|---:|---:|
| Linear | Microphone (no processing) | 0 | 0 | 0 | 0.1 [-1.1, 1.3] |
| Linear | Adaptive filter, no double-talk detector | 18.7 [16.5, 20.5] | -11.5 [-15.5, -7.5] | -5.9 [-9.4, -2.4] | -11.6 [-15.2, -7.9] |
| Linear | Adaptive filter | 18.0 [15.9, 19.6] | 1.3 [-4.6, 7.5] | -1.6 [-6.8, 3.7] | 1.4 [-4.2, 7.4] |
| Linear | Adaptive filter + post-filter | 22.1 [20.2, 23.7] | 2.8 [-3.2, 9.1] | 6.8 [1.5, 11.7] | 2.8 [-3.0, 8.8] |
| Mild saturation | Microphone (no processing) | 0 | 0 | 0 | 0.1 [-1.1, 1.3] |
| Mild saturation | Adaptive filter, no double-talk detector | 13.8 [12.3, 15.1] | -11.6 [-15.5, -7.7] | -6.1 [-9.6, -2.7] | -11.7 [-15.3, -8.0] |
| Mild saturation | Adaptive filter | 13.9 [12.5, 15.1] | 0.4 [-4.0, 4.7] | 0.9 [-4.4, 5.4] | 0.5 [-3.5, 4.5] |
| Mild saturation | Adaptive filter + post-filter | 18.5 [17.0, 19.6] | 3.9 [-0.3, 8.0] | 9.4 [3.7, 13.5] | 3.4 [-0.7, 7.5] |
<!-- table:echo:end -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/echo_erle_dark.png">
  <img alt="Echo return loss enhancement over time, with the double-talk period shaded" src="docs/figures/echo_erle_light.png">
</picture>

More tables (by noise type, paired comparisons, native 48 kHz scores, the noise selection): [docs/experiment.md](docs/experiment.md). Cost details: [docs/realtime.md](docs/realtime.md).

## Build and run

Requirements: a C++17 compiler, CMake 3.20 or newer, Python 3.11 or 3.12. The demo needs neither the C++ build nor the data.

### Windows

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-train.txt --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
./data.ps1          # downloads the datasets and models, verifies checksums, prepares data
./build.ps1         # builds the C++ core, tools, tests and Python module, then runs the C++ tests
./reproduce.ps1     # the whole study from a clean state: build, data, training, evaluation, figures
```

`build.ps1` finds Visual Studio or the Build Tools with `vswhere` and uses the CMake and Ninja that ship with them when they are not on `PATH`.

### Linux

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements-train.txt --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
export PYTHONPATH=$PWD/python
python -m selab.data.fetch valentini demand models deps && python -m selab.data.unpack && python -m selab.data.prepare
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$(which python) \
      -DONNXRUNTIME_ROOT=$PWD/deps/onnxruntime-linux-x64-1.31.1
cmake --build build
export LD_LIBRARY_PATH=$PWD/deps/onnxruntime-linux-x64-1.31.1/lib
ctest --test-dir build
```

Without `ONNXRUNTIME_ROOT` the neural processor is left out; without the RNNoise weights in `models/pretrained/` RNNoise is left out. Everything else builds.

### Tools

```bash
build/selab_stream wiener noisy.wav cleaned.wav --align           # process a WAV file frame by frame
build/selab_stream neural noisy.wav cleaned.wav model=models/neural_mask_gru.onnx
build/selab_bench wiener frames=20000 core=2                      # per-frame timing on one pinned core
python -m selab.eval.run_all && python -m selab.eval.cost && python -m selab.eval.summarize
streamlit run demo/app.py                                          # the demo, locally
```

## What is tested

- C++ (GoogleTest): FFT correctness; perfect reconstruction of the STFT chain without processing; closed-form checks of the Wiener and spectral-subtraction gains; the noise tracker on white noise of known level, a short loud burst and a sudden level drop; residual noise of spectral subtraction against its theoretical value; NLMS convergence on a synthetic echo path; the double-talk detector protecting the filter; recovery after an echo-path change; the post-filter on nonlinear echo; no allocation in any processing call; WAV round trip.
- Python (pytest): SI-SDR against known values, STOI behavior, bootstrap intervals; C++ against the pure-Python reference of the classic chain; the training STFT against the streaming STFT; C++ ONNX inference against PyTorch; leakage rules (speakers and noise sources never cross between training and testing); a short end-to-end run on two committed clips.
- CI (GitHub Actions): builds the core on Linux, runs both test suites and the end-to-end check, and fails if the generated tables in this README differ from `results/`.

## Limitations

- None of the methods removes reverberation; scores against dry speech drop sharply with room reverberation for all of them.
- The test set has two speakers and five noise types; the sweeps add six noise environments, all recorded in one database.
- The double-talk detector misses part of the near-end speech; the filter is then disturbed and recovers over seconds, not milliseconds.
- DeepFilterNet3's cost is measured offline over whole files, a lower bound on its streaming cost.
- Rooms and loudspeaker nonlinearity in the echo scenarios are simulated.
- Training on the GPU is close to, but not bit-for-bit, reproducible.

## Further work

- A two-filter echo canceller (one filter always adapting, copied to the output filter when it does better), which handles double talk without a hard detector decision.
- Training data with reverberation and more noise types, and a dereverberation stage.
- A cross-compiled build for 64-bit ARM and timing on device-class processors.
- Perceptual metrics alongside SI-SDR and ESTOI.

## License

Code: MIT, see [LICENSE](LICENSE). Data, models and audio clips keep their own licenses, listed in [DATA_NOTICE.md](DATA_NOTICE.md).
