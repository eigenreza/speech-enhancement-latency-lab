# Experiment

## Question and expectations

How much speech quality does a small neural model add over classic DSP for call and meeting audio, what does it cost in latency and CPU, and in which conditions does each approach fail?

Four expectations were written down before the evaluation and are checked against the data below:

1. Neural models clearly beat classic noise suppression on non-stationary noise, and the gap is small for stationary noise.
2. Classic DSP stays far cheaper per frame, and a well-tuned classic chain is competitive at high SNR.
3. Reverberation hurts all methods; none of them is a dereverberation method.
4. A classic adaptive filter removes most linear echo, but residual echo during double talk and with loudspeaker nonlinearity remains, which is where a post-filter matters.

What the data shows:

1. Partly. The small model beats the Wiener filter by a wide margin on non-stationary noise, and by about the same margin on stationary noise. On these recordings the classic filters gain only a few dB in either category, so the gap does not shrink for stationary noise.
2. Cheaper, yes. Competitive at high SNR only against RNNoise: at 15 dB SNR the Wiener filter beats RNNoise but stays below the small model.
3. Yes. All methods lose most of their score as the reverberation time grows; the small differences between methods at RT60 0.7 s are small next to that loss.
4. Yes. The adaptive filter removes most linear echo with only the far end talking; loudspeaker saturation lowers that, the post-filter wins part of it back, and double talk remains the hard case.

The numbers behind each point are in the tables below and in the README.

## Data and splits

| Split | Source | Speakers | Use |
|---|---|---|---|
| Train | Valentini 28-speaker training set | 26 | training the small model |
| Development | Valentini training set, speakers p226 and p287 | 2 | tuning the classic methods, choosing the training epoch, choosing the double-talk detector settings |
| Test | Valentini test set | 2 (p232, p257) | every reported number |

Leakage rules, checked by tests: speakers are disjoint across the three splits; the noise types of the training and test sets are disjoint; the DEMAND environments used in the sweeps were never used in training; no simulated room is used in training (the small model is trained without reverberation).

All audio is resampled from 48 kHz to 16 kHz with a polyphase filter. The main evaluation runs at 16 kHz for every method; the 48 kHz reference models get the native 48 kHz recording and their output is resampled to 16 kHz before scoring.

## Conditions

**Valentini test set.** 824 utterances, five noise types (bus, cafe, living room, office, public square) at 2.5, 7.5, 12.5 and 17.5 dB SNR, as published.

**Controlled noise sweep.** 120 test utterances (fixed random subset), each mixed with noise from six DEMAND environments at 0, 5, 10 and 15 dB SNR (SNR from the RMS level of the whole utterance), 2,880 mixtures. The six environments are the three most and the three least stationary of the nine DEMAND environments never used in training, ranked by a stationarity index: the standard deviation over time of the band level in dB, in 16 log-spaced bands from 100 Hz to 7.9 kHz, with levels averaged over 128 ms, averaged over the bands. White Gaussian noise scores about 1.2.

<!-- table:noise_selection:start -->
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
<!-- table:noise_selection:end -->

**Reverberation sweep.** The same 120 utterances, convolved with room impulse responses simulated with pyroomacoustics (image-source method, shoebox rooms 4 to 8 m by 3 to 6 m by 2.5 to 3.5 m, source 1 to 2.5 m from the microphone) at RT60 0.2, 0.4 and 0.7 s, plus an anechoic point, with held-out noise at 10 dB SNR. The reference is the dry speech aligned to the direct path, so remaining reverberation counts as distortion.

**Echo scenarios.** 20 simulated calls of 24 s each: far end alone (0 to 8 s), double talk (8 to 14 s), near end alone (14 to 18 s), far end alone again (18 to 24 s). Far-end talker p232, near-end talker p257. The loudspeaker sits 0.2 to 0.5 m from the microphone and the near-end talker 0.6 to 1.5 m away, in rooms with RT60 0.2 to 0.5 s. Near-end level 5 dB below to 5 dB above the echo; white background noise 45 dB below the echo. Every call is run with a linear loudspeaker and with mild saturation ($\tanh(3x)/3$ on far-end audio at -20 dBFS RMS).

All mixtures, rooms and calls come from fixed seeds and are identical on every run.

## Results

### By noise type (test set)

<!-- table:by_noise:start -->
SI-SDR gain over the noisy input (dB) on the Valentini test set, by noise type.

| Method | bus | cafe | living | office | psquare |
|---|---:|---:|---:|---:|---:|
| Spectral subtraction | +4.3 [3.8, 4.9] | +2.0 [1.7, 2.3] | +3.7 [3.3, 4.1] | +4.4 [3.9, 4.9] | +3.6 [3.2, 4.0] |
| Wiener filter | +4.6 [4.0, 5.1] | +2.2 [1.9, 2.5] | +4.0 [3.6, 4.4] | +4.6 [4.1, 5.2] | +4.1 [3.6, 4.5] |
| Small neural model (this project) | +10.3 [9.7, 10.9] | +6.5 [6.2, 6.9] | +6.3 [5.9, 6.7] | +10.1 [9.5, 10.6] | +9.0 [8.5, 9.5] |
| RNNoise | +4.2 [3.4, 4.9] | +2.7 [2.1, 3.3] | +3.0 [2.3, 3.7] | +5.9 [5.2, 6.7] | +3.4 [2.5, 4.2] |
| DeepFilterNet3 | +11.9 [11.1, 12.7] | +8.2 [7.7, 8.7] | +9.1 [8.6, 9.7] | +12.9 [12.1, 13.7] | +10.4 [9.8, 11.0] |
<!-- table:by_noise:end -->

### Paired comparisons

<!-- table:comparisons:start -->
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
<!-- table:comparisons:end -->

### Reference models at 48 kHz

<!-- table:native:start -->
The two 48 kHz reference models scored at their native rate against the 48 kHz clean speech, full test set.

| Method | SI-SDR (dB) | SI-SDR gain (dB) | ESTOI gain |
|---|---:|---:|---:|
| Noisy input | 8.39 | | |
| RNNoise | 12.26 | +3.86 [3.53, 4.19] | -0.003 [-0.009, 0.002] |
| DeepFilterNet3 | 18.91 | +10.51 [10.20, 10.81] | +0.078 [0.073, 0.083] |
<!-- table:native:end -->

### Echo canceller: detector and near-end quality

<!-- table:echo_detail:start -->
| Loudspeaker | Variant | Double talk detected | False alarms, far end only | Near-end ESTOI in double talk |
|---|---|---:|---:|---:|
| Linear | Microphone (no processing) |  |  | 0.519 |
| Linear | Adaptive filter | 79% | 19% | 0.605 |
| Linear | Adaptive filter + post-filter | 79% | 19% | 0.616 |
| Mild saturation | Microphone (no processing) |  |  | 0.505 |
| Mild saturation | Adaptive filter | 61% | 13% | 0.557 |
| Mild saturation | Adaptive filter + post-filter | 61% | 13% | 0.585 |
<!-- table:echo_detail:end -->

ERLE during double talk is computed from the output minus the known near-end speech and noise, so speech distortion by the post-filter counts as residual echo there.

## Reproducing

`reproduce.ps1` reruns everything from a clean state: build, data preparation, training, export, classic tuning, evaluation, benchmarks, figures and tables. Each stage writes a manifest with the hashes of its inputs and outputs ([results/stage_evaluate.json](../results/stage_evaluate.json)). Per-utterance scores are in [results/per_item/](../results/per_item/), and every summary number in [results/summary.json](../results/summary.json).
