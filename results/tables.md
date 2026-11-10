## main

Valentini test set, 824 utterances, 16 kHz. Gains are paired differences from the noisy input, mean [95% bootstrap interval]. Cost: one CPU core.

| Method | Latency (ms) | Real-time factor | Parameters | SI-SDR gain (dB) | ESTOI gain |
|---|---:|---:|---:|---:|---:|
| Spectral subtraction | 20 | 0.0014 | none | +3.62 [3.42, 3.82] | +0.004 [0.003, 0.005] |
| Wiener filter | 20 | 0.0018 | none | +3.89 [3.67, 4.10] | +0.002 [0.001, 0.004] |
| Small neural model (this project) | 20 | 0.0104 | 544,323 | +8.43 [8.17, 8.67] | +0.048 [0.045, 0.051] |
| RNNoise | 30 | 0.0852 | 2,888,225 | +3.83 [3.50, 4.16] | -0.003 [-0.009, 0.002] |
| DeepFilterNet3 | 40 | 0.0277 * | 950,385 | +10.51 [10.20, 10.81] | +0.078 [0.073, 0.083] |

Noisy input: SI-SDR 8.45 dB, ESTOI 0.787. \* DeepFilterNet3 cost is measured offline over whole files with ONNX Runtime on one thread, a lower bound on its streaming cost.

## noise

SI-SDR gain over the noisy input (dB), controlled sweep with noise never used in training, 360 mixtures per cell (test utterances times 3 noise environments).

| Method | Stationary, 0 dB | Stationary, 15 dB | Non-stationary, 0 dB | Non-stationary, 15 dB |
|---|---:|---:|---:|---:|
| Spectral subtraction | +4.4 [4.1, 4.7] | +2.3 [2.1, 2.5] | +5.4 [5.1, 5.8] | +2.9 [2.7, 3.2] |
| Wiener filter | +4.8 [4.4, 5.2] | +2.6 [2.4, 2.8] | +5.5 [5.1, 5.9] | +3.1 [2.8, 3.4] |
| Small neural model (this project) | +13.0 [12.6, 13.4] | +5.7 [5.5, 5.9] | +14.0 [13.5, 14.4] | +5.8 [5.6, 6.0] |
| RNNoise | +11.0 [10.7, 11.2] | -0.1 [-0.2, -0.0] | +10.1 [9.8, 10.5] | -0.3 [-0.4, -0.2] |
| DeepFilterNet3 | +15.0 [14.7, 15.3] | +3.7 [3.4, 4.0] | +16.8 [16.4, 17.2] | +5.0 [4.7, 5.3] |

## reverb

SI-SDR (dB) against the dry speech, simulated rooms, noise at 10 dB SNR.

| Method | anechoic | RT60 0.2 s | RT60 0.4 s | RT60 0.7 s |
|---|---:|---:|---:|---:|
| Noisy input | 10.00 | 0.04 | -5.78 | -8.54 |
| Spectral subtraction | 14.12 | 0.62 | -5.40 | -8.13 |
| Wiener filter | 14.29 | 0.59 | -5.44 | -8.19 |
| Small neural model (this project) | 18.43 | 0.96 | -5.23 | -8.25 |
| RNNoise | 13.95 | 0.32 | -7.13 | -10.66 |
| DeepFilterNet3 | 18.37 | 1.19 | -4.51 | -6.79 |

## echo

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

## headline

- On 824 test recordings, the small neural model (544k parameters) improves SI-SDR by +8.4 dB over the noisy input; the best classic method, a Wiener filter, by +3.9 dB. Paired difference: +4.5 [4.3, 4.8] dB.
- Both run at 20 ms algorithmic latency. The neural model costs 104 µs per 10 ms frame on one CPU core (real-time factor 0.0104), the Wiener filter 18 µs (0.0018).
- The gap is about the same for stationary and non-stationary noise (+5.6 and +5.3 dB in the controlled sweep).
- DeepFilterNet3 gains +10.5 dB at 40 ms latency. RNNoise gains +3.8 dB on average, with large gains at low SNR and small losses on nearly clean input (15 dB: -0.1 and -0.3 dB).
- Reverberation lowers every method's score; none of them removes it.
- The echo canceller reduces echo by 22 dB with only the far end talking (linear loudspeaker, with post-filter); double talk remains the hard case.

## cost

CPU: 11th Gen Intel(R) Core(TM) i7-1165G7 @ 2.80GHz. One thread pinned to one core, Release, AVX2 and FMA enabled for all C and C++ code. Median of 5 runs of 20,000 frames each.

| Method | Sample rate | Hop | Latency (ms) | Mean per frame (µs) | 99th percentile (µs) | Real-time factor | Peak memory (MB) | Parameters | Model file (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Spectral subtraction | 16 kHz | 160 | 20 | 14.2 | 25.2 | 0.00142 | 8.7 | none | none |
| Wiener filter | 16 kHz | 160 | 20 | 18.2 | 33.6 | 0.00182 | 8.7 | none | none |
| Small neural model (this project) | 16 kHz | 160 | 20 | 103.7 | 205.0 | 0.01037 | 34.0 | 544,323 | 2.18 |
| RNNoise | 48 kHz | 480 | 30 | 851.7 | 2668.3 | 0.08517 | 21.4 | 2,888,225 | n/a |
| DeepFilterNet3 | 48 kHz | 480 | 40 | n/a | n/a | 0.02770 | n/a | 950,385 | 8.59 |
| Echo canceller, adaptive filter | 16 kHz | 128 | 8 | 211.4 | 412.5 | 0.02642 | 8.7 | none | none |
| Echo canceller with post-filter | 16 kHz | 128 | 16 | 218.7 | 421.8 | 0.02733 | 8.7 | none | none |

DeepFilterNet3: real-time factor measured offline over whole files with ONNX Runtime on one thread (a lower bound on streaming cost); no per-frame numbers. RNNoise model size: the weights are compiled into the library.

## by_noise

SI-SDR gain over the noisy input (dB) on the Valentini test set, by noise type.

| Method | bus | cafe | living | office | psquare |
|---|---:|---:|---:|---:|---:|
| Spectral subtraction | +4.3 [3.8, 4.9] | +2.0 [1.7, 2.3] | +3.7 [3.3, 4.1] | +4.4 [3.9, 4.9] | +3.6 [3.2, 4.0] |
| Wiener filter | +4.6 [4.0, 5.1] | +2.2 [1.9, 2.5] | +4.0 [3.6, 4.4] | +4.6 [4.1, 5.2] | +4.1 [3.6, 4.5] |
| Small neural model (this project) | +10.3 [9.7, 10.9] | +6.5 [6.2, 6.9] | +6.3 [5.9, 6.7] | +10.1 [9.5, 10.6] | +9.0 [8.5, 9.5] |
| RNNoise | +4.2 [3.4, 4.9] | +2.7 [2.1, 3.3] | +3.0 [2.3, 3.7] | +5.9 [5.2, 6.7] | +3.4 [2.5, 4.2] |
| DeepFilterNet3 | +11.9 [11.1, 12.7] | +8.2 [7.7, 8.7] | +9.1 [8.6, 9.7] | +12.9 [12.1, 13.7] | +10.4 [9.8, 11.0] |

## comparisons

Paired differences per utterance, mean [95% bootstrap interval].

| Comparison | SI-SDR (dB) | ESTOI |
|---|---:|---:|
| Small neural model minus Wiener filter | +4.54 [4.29, 4.79] | +0.045 [0.043, 0.048] |
| Small neural model minus spectral subtraction | +4.80 [4.56, 5.05] | +0.044 [0.041, 0.046] |
| DeepFilterNet3 minus small neural model | +2.08 [1.96, 2.22] | +0.030 [0.027, 0.033] |
| RNNoise minus Wiener filter | -0.05 [-0.37, 0.26] | -0.006 [-0.011, -0.001] |
| Wiener filter minus spectral subtraction | +0.27 [0.23, 0.31] | -0.002 [-0.002, -0.001] |
| Small neural model minus Wiener filter, sweep, stationary noise | +5.59 [5.38, 5.79] | +0.050 [0.048, 0.052] |
| Small neural model minus Wiener filter, sweep, non-stationary noise | +5.33 [5.09, 5.57] | +0.037 [0.036, 0.039] |

## native

The two 48 kHz reference models scored at their native rate against the 48 kHz clean speech, full test set.

| Method | SI-SDR (dB) | SI-SDR gain (dB) | ESTOI gain |
|---|---:|---:|---:|
| Noisy input | 8.39 | | |
| RNNoise | 12.26 | +3.86 [3.53, 4.19] | -0.003 [-0.009, 0.002] |
| DeepFilterNet3 | 18.91 | +10.51 [10.20, 10.81] | +0.078 [0.073, 0.083] |

## noise_selection

| Environment | Stationarity index | Used as |
|---|---:|---|
| NFIELD | 2.83 | stationary |
| OHALLWAY | 2.85 | stationary |
| NRIVER | 2.95 | stationary |
| OOFFICE | 3.16 | not used |
| SPSQUARE | 3.37 | not used |
| NPARK | 4.92 | not used |
| DLIVING | 4.94 | non-stationary |
| TBUS | 5.07 | non-stationary |
| DWASHING | 5.14 | non-stationary |

## echo_detail

| Loudspeaker | Variant | Double talk detected | False alarms, far end only | Near-end ESTOI in double talk |
|---|---|---:|---:|---:|
| Linear | Microphone (no processing) |  |  | 0.519 |
| Linear | Adaptive filter | 79% | 19% | 0.605 |
| Linear | Adaptive filter + post-filter | 79% | 19% | 0.616 |
| Mild saturation | Microphone (no processing) |  |  | 0.505 |
| Mild saturation | Adaptive filter | 61% | 13% | 0.557 |
| Mild saturation | Adaptive filter + post-filter | 61% | 13% | 0.585 |
