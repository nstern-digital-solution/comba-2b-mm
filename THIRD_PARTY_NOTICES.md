# Third-party notices

This repository's own code is Apache-2.0 (see `LICENSE`). It contains, patches or depends on the following upstream work.
Licences below were checked against the licence files, file headers and Hugging Face model-card metadata of each component.

## Code that is copied into this repository

| component | where | upstream | licence | evidence |
|---|---|---|---|---|
| WavTokenizer encoder/decoder (vendored, unchanged) | `src/third_party/WavTokenizer/` | github.com/jishengpeng/WavTokenizer, (c) 2024 jishengpeng | MIT | `src/third_party/WavTokenizer/LICENSE` (kept) |
| Encodec-derived modules inside WavTokenizer | `src/third_party/WavTokenizer/encoder/*.py` | Meta Platforms, Inc. (facebookresearch/encodec), reached via WavTokenizer | MIT (notice below) | upstream Encodec LICENSE; the file headers refer to a LICENSE file in the root of the Encodec source tree, which is not reproduced in the WavTokenizer tree |
| Vector-quantisation code inside WavTokenizer | `src/third_party/WavTokenizer/encoder/quantization/core_vq.py` | (c) 2020 Phil Wang (vector-quantize-pytorch) | MIT | permission notice in the file header (kept) |
| flame patch | `train/flame_mm.patch` | fla-org/flame at commit `24dea9133e2166da89a563afbdcefb7c55615646`, (c) 2023-2025 Songlin Yang, Yu Zhang | MIT | `LICENSE` of the checked-out flame tree. The patch contains only our modifications (`flame/data.py`, `flame/train.py`); flame itself is cloned at install time, not copied. |
| `src/mmcodec/` (token spec, codecs, S3 helper) | `src/mmcodec/` | this project | Apache-2.0 | own code |
| `src/custom_models/` model + optimizer + loader code | `src/custom_models/` | this project; builds on fla layers by import | Apache-2.0 | own code (imports `fla`, does not copy it; `gdn2.py` / `comba_nsa.py` share boilerplate with each other only) |

## Encodec notice (MIT)

The files in `src/third_party/WavTokenizer/encoder/` derive from Encodec (facebookresearch/encodec), obtained through WavTokenizer:

```
MIT License

Copyright (c) Meta Platforms, Inc. and affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Dependencies that are installed, not copied

| package | use | licence | evidence |
|---|---|---|---|
| flash-linear-attention (`fla`) 0.5.1 | Comba / attention layers, fused losses, cache classes | MIT, (c) 2023-2025 Songlin Yang | `LICENSE` of the fla source tree |
| flame | training entry point (patched) | MIT | see above |
| torchtitan at `0b44d4c` | distributed training framework underneath flame | BSD-3-Clause, (c) Meta Platforms, Inc. and affiliates | `LICENSE` of the torchtitan source tree |
| PyTorch (incl. `torch.optim.Muon`) | everything | BSD-3-Clause | upstream licence |
| transformers, tokenizers, safetensors, huggingface_hub, accelerate, diffusers, einops, datasets | model/tokenizer plumbing | Apache-2.0 (transformers, tokenizers, diffusers, accelerate, huggingface_hub, safetensors, datasets); MIT (einops) | upstream licences |
| flash-attn 2.8.3 (optional) | attention kernel used in training | BSD-3-Clause | upstream licence |
| flux2-1d-tokenizer | image tokenizer package | Apache-2.0 | `LICENSE` of the package source tree used for this release |

## Model and data assets used at inference / data preparation time (downloaded, not shipped here)

| asset | source | licence |
|---|---|---|
| image tokenizer weights `base.safetensors` | `fmorgens/flux2-1d-tokenizer-preview` (Hugging Face) | Apache-2.0 (model-card metadata) |
| FLUX.2 VAE and decoder | `black-forest-labs/FLUX.2-VAE` (default of the tokenizer package) and `black-forest-labs/FLUX.2-small-decoder` (Hugging Face) | Apache-2.0, not gated (model-card metadata) |
| WavTokenizer checkpoint `wavtokenizer_large_speech_320_v2.ckpt` | `novateur/WavTokenizer-large-speech-75token` (Hugging Face), revision `f0eafde4078a49b3875d79d33632a252dcd02f60` | MIT (model-card metadata) |
| `assets/tokenizer.json` (the 131,072-entry text tokenizer) | this project | Apache-2.0 |
| training data | web crawl + OBELICS, Multilingual LibriSpeech, VoxPopuli, FLEURS | each dataset under its own licence; **not redistributed** |

## Acknowledgement

We acknowledge the EuroHPC Joint Undertaking for awarding this project access to the EuroHPC supercomputer LEONARDO, hosted by CINECA (Italy) and the LEONARDO consortium through an EuroHPC AI Factory Playground Access call (project EHPC-AIF-2026PG01-340).
