# Data and model notice

The code in this repository is MIT-licensed (see LICENSE). The datasets, pretrained models and audio derived from them keep their own licenses, listed here. Raw data and pretrained models are not part of the repository; `data.ps1` downloads them from the sources below and verifies their checksums.

## Datasets

**Noisy speech database for training speech enhancement algorithms and TTS models** (Valentini-Botinhao, 2017), University of Edinburgh, Centre for Speech Technology Research. doi:10.7488/ds/2117. License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/. Used: the 28-speaker training set, the test set, transcripts and log files. Audio was resampled from 48 kHz to 16 kHz.

**DEMAND: Diverse Environments Multichannel Acoustic Noise Database** (Thiemann, Ito, Vincent, 2013). doi:10.5281/zenodo.1227121. The Zenodo record lists CC BY 4.0 in its rights field and CC BY-SA 3.0 in its description; this project follows the stricter terms, Creative Commons Attribution-ShareAlike 3.0 Unported, https://creativecommons.org/licenses/by-sa/3.0/. Used: the 16 kHz recordings, first channel.

## Pretrained models and libraries

**RNNoise** (Jean-Marc Valin and contributors), https://github.com/xiph/rnnoise. BSD-3-Clause license. Source pinned at commit 70f1d256acd4b34a572f999a05c87bf00b67730d; model weights `rnnoise_data-0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37` from media.xiph.org.

**DeepFilterNet3** (Hendrik Schröter and contributors), https://github.com/Rikorose/DeepFilterNet. Code and weights dual-licensed MIT or Apache-2.0. Used: `models/DeepFilterNet3_onnx.tar.gz` and the `DeepFilterLib` Python package.

**ONNX Runtime** (Microsoft), https://onnxruntime.ai. MIT license. Used: the official NuGet package Microsoft.ML.OnnxRuntime (C++ headers and libraries).

**GoogleTest** (Google), https://github.com/google/googletest. BSD-3-Clause license. Fetched at build time.

**pyroomacoustics** (Scheibler, Bezzam, Dokmanic), https://github.com/LCAV/pyroomacoustics. MIT license. Used to simulate rooms.

## Files in this repository derived from the data

| Files | Derived from | License |
|---|---|---|
| `demo/assets/grid/`, `demo/assets/hard/babble_*`, `demo/assets/hard/high_snr_*` | Valentini test set utterances and their processed versions | CC BY 4.0, attribution as above |
| `demo/assets/hard/reverb_*` | Valentini test utterance, simulated room, DEMAND noise | CC BY-SA 3.0 (contains DEMAND audio), attribution as above |
| `demo/assets/echo/` | Valentini test utterances, simulated room, synthetic noise | CC BY 4.0, attribution as above |
| `tests/data/` | Two Valentini test utterances (noisy and clean) | CC BY 4.0, attribution as above |
| `models/neural_mask_gru.onnx` | Trained in this project on the Valentini training set | MIT, like the code |
| `results/` | Scores computed on the data above | MIT, like the code |

Changes made to the audio: resampling to 16 kHz, mixing with noise, room simulation, processing by the methods in this repository, and compression to Ogg Vorbis for the demo.
