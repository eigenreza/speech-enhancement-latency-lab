# Methods

All own methods run at 16 kHz on the same streaming STFT. Notation: frame index $t$, frequency bin $k$, noisy spectrum $Y(t,k)$, its power $P_Y = |Y|^2$, estimated noise power $\hat N$, and gain $G$ applied to $Y$ before synthesis.

## Streaming STFT

- Analysis window: square-root periodic Hann, $w[n] = \sqrt{0.5 - 0.5\cos(2\pi n / L)}$, $L = 320$ samples (20 ms).
- Hop: $R = L/2 = 160$ samples (10 ms). FFT size 512; each windowed frame is zero-padded.
- Synthesis: inverse FFT, the first $L$ samples multiplied by the same window, overlap-add.

With 50% overlap, $\sum_m w^2[n - mR] = 1$, so the chain reconstructs its input exactly when $G = 1$, delayed by $L - R$ samples. Counting the hop of input buffering, the algorithmic latency is $L$ samples, 20 ms. A unit test checks reconstruction to $10^{-5}$.

## Noise tracker (minimum statistics)

A simplified form of minimum statistics (Martin, 2001). Speech pauses and the gaps between syllables let the noisy power drop to the noise floor, so the minimum of a smoothed power spectrum over a window longer than a syllable tracks the noise.

1. Smoothed power: $\bar P(t,k) = \alpha \bar P(t-1,k) + (1-\alpha) P_Y(t,k)$, with $\alpha = 0.85$.
2. Minimum over a 1.5 s window, kept as 6 sub-window minima of 0.25 s each, so the search window slides without storing every frame.
3. Noise estimate: $\hat N(t,k) = B \cdot \min_{\text{window}} \bar P$. The minimum of a fluctuating estimate sits below its mean; the constant $B = 2.1$ compensates this and was calibrated on synthetic white noise (the estimate is unbiased within 0.1 dB there).

Unlike the full method, the smoothing factor is fixed and the bias factor constant. A unit test checks the estimate on white noise of known level, that a 0.4 s loud burst does not lift it, and that it follows a 20 dB drop within one window plus one sub-window.

## Spectral subtraction

Power subtraction with over-subtraction $a$ and a gain floor $\beta$ (Boll, 1979, in its power form):

$$G(t,k) = \sqrt{\max\left(1 - a\,\frac{\hat N(t,k)}{P_Y(t,k)},\ \beta^2\right)}$$

Tuned values: $a = 6$, $\beta = 0.2$. Bins where noise briefly exceeds $a\hat N$ pass through and are heard as "musical noise". For Gaussian noise with an exact noise estimate the kept fraction of noise energy is $e^{-\tau}(\tau + 1 - a) + \beta^2\left(1 - e^{-\tau}(\tau+1)\right)$ with $\tau = a/(1-\beta^2)$; a unit test compares the C++ output with this value.

## Wiener filter with decision-directed SNR

The Wiener gain $G = \xi / (1 + \xi)$ needs the a priori SNR $\xi$, the ratio of clean-speech power to noise power. The decision-directed estimate (Ephraim and Malah, 1984) mixes the previous frame's result with the current excess power:

$$\gamma(t,k) = \frac{P_Y(t,k)}{\hat N(t,k)}, \qquad
\hat\xi(t,k) = \alpha_{dd}\,G^2(t-1,k)\,\gamma(t-1,k) + (1-\alpha_{dd})\max(\gamma(t,k) - 1, 0)$$

$$G(t,k) = \max\left(\frac{\hat\xi}{1 + \hat\xi},\ G_{\min}\right)$$

Tuned values: $\alpha_{dd} = 0.95$, $G_{\min} = 0.1$ (a floor of -20 dB). The recursive term smooths the gain over time and avoids most musical noise.

## Tuning of the classic methods

Both rules were tuned on 200 utterances of the development speakers. Rule: the highest mean SI-SDR among settings whose mean ESTOI is not below that of the noisy input. Grids: over-subtraction 1 to 6 and floor 0.05 to 0.3 for spectral subtraction; $\alpha_{dd} \in \{0.95, 0.98\}$ and floor 0.05 to 0.3 for the Wiener filter. The full grid is in [results/dev/tuning_classic.json](../results/dev/tuning_classic.json).

## Small neural model

A causal mask estimator that sees exactly the features it sees in deployment.

- **Input:** $\log(P_Y + 10^{-10})$ for the 257 bins of the same STFT, normalized per bin with a mean and standard deviation measured on training audio and stored in the model.
- **Network:** linear layer 257 → 192 with ReLU, two GRU layers of 192 units, linear layer 192 → 257, sigmoid. 543,809 trainable parameters; the exported model also stores the 514 normalization constants, which is why the cost table counts 514 more values.
- **Output:** one gain per bin in $[0, 1]$, applied to $Y$; synthesis as above. Algorithmic latency 20 ms, the same as the classic methods.
- **Loss:** compressed spectral loss on the enhanced spectrum $\hat S$ against the clean spectrum $S$, with $c = 0.3$:
  $$\mathcal{L} = \overline{\left(|\hat S|^c - |S|^c\right)^2} + 0.5\cdot\overline{\left|\hat S |\hat S|^{c-1} - S |S|^{c-1}\right|^2}$$
- **Training:** the official Valentini training set minus the two development speakers, random 2 s segments, batch 32, Adam with the learning rate decaying from $10^{-3}$ to $5\cdot10^{-5}$, 30 epochs, fixed seeds. The epoch with the best development SI-SDR is kept. Configuration: [config/neural.json](../config/neural.json).
- **Deployment:** one 10 ms step is exported to ONNX (log power and GRU state in, mask and new state out). The C++ processor runs it with ONNX Runtime and matches PyTorch to $10^{-5}$ on whole signals (tested).

## Reference models

- **RNNoise** (Valin, 2018), version 0.2: upstream C code at a pinned commit and the published weights, compiled into the same C++ interface. It works at 48 kHz on 10 ms frames; its output lags the input by 20 ms (measured), so its algorithmic latency is 30 ms.
- **DeepFilterNet3** (Schröter et al., 2023): the published ONNX export of its three networks, with the reference feature extraction (`libdf`) and the reference post-processing: an ERB-band gain on the whole spectrum and a 5-tap complex deep filter with 2 frames of look-ahead on the lowest 96 bins. Algorithmic latency 40 ms (20 ms window plus 20 ms look-ahead).

## Echo canceller

**Adaptive filter.** A partitioned-block frequency-domain NLMS filter (multidelay filter, Soo and Pang, 1990) models the path from the loudspeaker signal $x$ to the microphone. Block $B = 128$ samples (8 ms), FFT size $2B$, $P = 32$ partitions, so the filter covers 256 ms. With $X_p$ the spectrum of the far-end block $p$ steps back and $W_p$ the matching filter partition:

$$\hat Y = \sum_{p=0}^{P-1} W_p X_p, \qquad e = d - \text{last } B \text{ samples of } \mathcal{F}^{-1}\{\hat Y\}$$

$$W_p \leftarrow W_p + \mathcal{C}\left\{\frac{\mu}{P\,\bar S_X + \delta}\, X_p^{*} E\right\}$$

where $E$ is the FFT of $B$ zeros followed by $e$, $\bar S_X$ the smoothed far-end power per bin, $\mu = 0.5$, and $\mathcal{C}$ the gradient constraint (inverse FFT, zero the second half, FFT), which keeps each partition a linear convolution. The filter adapts only while the far end is active and no double talk is flagged.

**Double-talk detector.** When the near-end talker speaks, the error contains their voice and the filter must stop adapting, or it learns that voice as echo. The detector compares the error level with the level of the echo estimate, $r = 10\log_{10}(\bar P_e / \bar P_{\hat y})$. With only echo at the microphone, $r$ stays near a typical value set by the filter's accuracy; near-end speech lifts it. The typical value is a slow average of $r$ over blocks without double talk, and double talk is declared for 12 blocks when $r$ exceeds it by 10 dB. While double talk is flagged, the typical value rises by 2 dB per second, so a filter disturbed by missed double talk, or a changed echo path, is released after some seconds instead of being frozen for good.

**Residual-echo post-filter.** The remaining echo in each bin is modeled as a leakage factor $\eta$ times the power of the echo estimate. $\eta$ is learned while the filter adapts, as the ratio of the time-averaged cross-power of error and echo estimate to the power of the echo estimate (after Valin, 2007). The gain is $G = \sqrt{\max(1 - 2\eta |\hat Y|^2 / |E|^2,\ G_{\min}^2)}$ with $G_{\min} = 0.05$, applied in a 16 ms square-root Hann STFT. It also removes much of the echo that a linear filter cannot model, such as loudspeaker saturation.

## Metrics

- **SI-SDR** (Le Roux et al., 2019): $10\log_{10}\left(\|\alpha s\|^2 / \|\hat s - \alpha s\|^2\right)$ with $\alpha = \langle \hat s, s\rangle / \|s\|^2$, after removing the mean of both signals. Own implementation, unit-tested against known values.
- **STOI** (Taal et al., 2011) and **ESTOI** (Jensen and Taal, 2016) from `pystoi`.
- **ERLE** (echo return loss enhancement): $10\log_{10}$ of the echo power at the microphone over the power of the residual echo in the output, where the residual is the output minus the near-end speech and the background noise, both known in simulation.
- **Uncertainty:** 95% percentile bootstrap intervals over utterances (10,000 resamples), on paired per-utterance differences.

## References

- Allen, J. B., and Berkley, D. A. (1979). Image method for efficiently simulating small-room acoustics. *JASA* 65(4), 943-950. doi:10.1121/1.382599
- Boll, S. (1979). Suppression of acoustic noise in speech using spectral subtraction. *IEEE Trans. ASSP* 27(2), 113-120. doi:10.1109/TASSP.1979.1163209
- Ephraim, Y., and Malah, D. (1984). Speech enhancement using a minimum-mean square error short-time spectral amplitude estimator. *IEEE Trans. ASSP* 32(6), 1109-1121. doi:10.1109/TASSP.1984.1164453
- Jensen, J., and Taal, C. H. (2016). An algorithm for predicting the intelligibility of speech masked by modulated noise maskers. *IEEE/ACM Trans. ASLP* 24(11), 2009-2022. doi:10.1109/TASLP.2016.2585878
- Le Roux, J., Wisdom, S., Erdogan, H., and Hershey, J. R. (2019). SDR, half-baked or well done? *ICASSP 2019*, 626-630. doi:10.1109/ICASSP.2019.8683855
- Martin, R. (2001). Noise power spectral density estimation based on optimal smoothing and minimum statistics. *IEEE Trans. Speech and Audio Processing* 9(5), 504-512. doi:10.1109/89.928915
- Scheibler, R., Bezzam, E., and Dokmanic, I. (2018). Pyroomacoustics: A Python package for audio room simulation and array processing algorithms. *ICASSP 2018*, 351-355. doi:10.1109/ICASSP.2018.8461310
- Schröter, H., Rosenkranz, T., Escalante-B., A. N., and Maier, A. (2023). DeepFilterNet: Perceptually motivated real-time speech enhancement. arXiv:2305.08227. doi:10.48550/arXiv.2305.08227
- Soo, J.-S., and Pang, K. K. (1990). Multidelay block frequency domain adaptive filter. *IEEE Trans. ASSP* 38(2), 373-376. doi:10.1109/29.103078
- Taal, C. H., Hendriks, R. C., Heusdens, R., and Jensen, J. (2011). An algorithm for intelligibility prediction of time-frequency weighted noisy speech. *IEEE Trans. ASLP* 19(7), 2125-2136. doi:10.1109/TASL.2011.2114881
- Thiemann, J., Ito, N., and Vincent, E. (2013). The Diverse Environments Multi-channel Acoustic Noise Database (DEMAND): A database of multichannel environmental noise recordings. *Proceedings of Meetings on Acoustics*, 035081. doi:10.1121/1.4799597
- Valentini-Botinhao, C., Wang, X., Takaki, S., and Yamagishi, J. (2016). Investigating RNN-based speech enhancement methods for noise-robust text-to-speech. *9th ISCA Speech Synthesis Workshop (SSW 9)*, 146-152. doi:10.21437/SSW.2016-24
- Valin, J.-M. (2007). On adjusting the learning rate in frequency domain echo cancellation with double-talk. *IEEE Trans. ASLP* 15(3), 1030-1034. doi:10.1109/TASL.2006.885935
- Valin, J.-M. (2018). A hybrid DSP/deep learning approach to real-time full-band speech enhancement. *IEEE MMSP 2018*, 1-5. doi:10.1109/MMSP.2018.8547084
