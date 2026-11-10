# Design decisions

Short records of choices that shape the results, with the reason for each.

**16 kHz for the main evaluation.** The own methods work at 16 kHz, the usual rate for call audio. The 48 kHz reference models get the native 48 kHz recordings and are resampled to 16 kHz before scoring, and are also scored at 48 kHz.

**20 ms window, 10 ms hop, FFT 512.** The window sets the latency of every STFT method. 20 ms matches the frame length common in call audio and keeps the algorithmic latency at 20 ms; zero-padding to 512 points gives 31.25 Hz bin spacing.

**Simplified minimum statistics.** A fixed smoothing factor and a constant bias factor keep the noise tracker small and easy to test. The bias factor was calibrated once on synthetic white noise, not on speech data.

**One tuning rule for both classic methods.** Highest mean SI-SDR on the development speakers among settings that keep mean ESTOI at or above the noisy input. SI-SDR alone rewards aggressive suppression that harms intelligibility; the ESTOI condition rules that out.

**A small model trained on the official noisy training set only.** No extra noise or reverberation augmentation, so the controlled sweeps measure how it generalizes to noise environments and rooms it has never seen. The training STFT is the deployment STFT, so the model sees identical features in training and in C++.

**Reference models used as published.** RNNoise from upstream source and weights; DeepFilterNet3 from its published ONNX export with its own feature library. Neither was retrained.

**Compiler settings.** All C and C++ code is built with AVX2 and FMA, which every current x86 laptop and many x86 device processors support. RNNoise's vectorized kernels are enabled by the same flags. A portable build without them is one CMake option away.

**DeepFilterNet3 cost measured offline.** Its published ONNX networks keep their recurrent state internally and cannot be stepped one frame at a time, so its real-time factor is measured over whole files on one thread and labeled as a lower bound on streaming cost. Its latency (40 ms) follows from its window and look-ahead.

**Stationary and non-stationary noise chosen by measurement.** Category labels come from a stationarity index computed on the recordings, not from the environment names. The index uses band levels averaged over 128 ms; with 32 ms levels the random fluctuation that every noise has dominates the index.

**Echo canceller length.** 32 partitions of 8 ms cover 256 ms of echo path. Longer reverberation tails are left to the post-filter. A longer filter would cost proportionally more and converge more slowly.

**Double-talk detector.** The detector compares the error with the filter's own echo estimate, because that ratio already accounts for room delay and reverberation; comparing the microphone with the raw far-end signal gave false alarms nearly all the time on speech. Its 10 dB margin was chosen on scenarios built from the development speakers, preferring detection over fewer false alarms, because a missed detection disturbs the filter while a false alarm only pauses adaptation.

**Detector recovery.** The first evaluation of the test scenarios showed that a filter disturbed by missed double talk could be locked out of adapting: its error stays high, which the detector keeps reading as double talk. A slow rise of the detector's reference level during flagged double talk (2 dB per second, chosen on development scenarios) releases the filter after some seconds. The test scenarios were then evaluated once more with this setting.

**Bootstrap over utterances, paired.** Every method processes the same utterances, so differences are computed per utterance before resampling. This removes the variation between utterances that all methods share.

**Compressed result files.** Per-utterance scores are stored as gzip-compressed CSV without timestamps, so reruns produce byte-identical files.
