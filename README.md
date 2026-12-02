# comba-2b-mm

Training and inference code for **comba-2b-mm**, a 1.965-billion-parameter early-fusion model that reads and writes **text,
images and audio** as tokens of one shared vocabulary. It is a research model trained for one epoch on 50.35 B tokens on the
EuroHPC supercomputer Leonardo. This repository contains what is needed to run it, to retrain it and to rebuild the data pipeline.
It does not contain weights, data or checkpoints.

| | |
|---|---|
| parameters | 1,965,007,104 (tied input/output embeddings) |
| backbone | 24 layers, width 2048: Comba linear attention ([flash-linear-attention](https://github.com/fla-org/flash-linear-attention)) with **4 global softmax-attention layers** at layers 5, 11, 17, 23 (16 heads, 8 KV heads, QK-norm, RoPE theta 1e6) |
| vocabulary | 200,704: text `[0, 131072)` (BPE), image codes `[131072, 196608)` = 65,536-code FLUX.2-VAE 1D tokenizer, audio codes `[196608, 200704)` = WavTokenizer, 4,096 codes |
| training | 50,351,875,377 tokens, one epoch, 96,038 steps x 524,288 tokens, context 8,192; then a short extension to 65,536 tokens |
| weights (placeholders) | base model `fmorgens/comba-2b-mm-step-96038`, instruction-tuned `fmorgens/comba-2b-mm-sft-v1` |

## What it is, honestly

* **The base model (`...-step-96038`) is not an assistant.** It continues text, images and audio the way its data looked.
  A prompt is a prefix to continue, not an instruction. Use `--format base` with it.
* **`...-sft-v1` is a small chat fine-tune** (about 54 M tokens, 69,984 conversations from 11 sources, 1,250 steps, started from the
  64k-context checkpoint). It follows the chat layout below and can answer in text, produce an image (`BOI ... EOI`) or speech
  (`BOA ... EOA`). The SFT training code and data are **not released** (see "Not released").
* The model is small and under-trained for what it is asked to do. Numbers below are from the project's own evaluation record.

### Results (base checkpoint, step 96,038, zero-shot unless stated)

These come from an evaluation harness that is **not part of this repository** (see "Not released"). Each number was checked
against the harness's raw result files for this checkpoint. Treat them as indicative, not as reproducible with this code.

| area | result |
|---|---|
| WikiText test, bits per byte (vocabulary-independent; 2,048-token windows, GPT-2-XL at its maximum of 1,024) | **0.877** vs GPT-2-XL 0.859 (same harness; EuroLLM-1.7B 0.722, Qwen2.5-1.5B 0.703, SmolLM2-1.7B 0.673) |
| BELEBELE, 13 languages, 250 questions each, likelihood scoring | **0.324** vs EuroLLM-1.7B 0.333 (same harness) |
| English knowledge / reasoning | HellaSwag 0.408, ARC-c 0.246, PIQA 0.653, WinoGrande 0.537, BoolQ 0.524. **MMLU 0.235 (0-shot), 0.242 (5-shot): chance level.** GSM8K 0.010 (n=100), HumanEval pass@1 0.000 |
| image captioning, COCO val2017 | **CIDEr 0.003**: captions are fluent but describe the wrong image; image-to-text grounding is not learned at this scale. POPE yes/no: chance level (answers "yes" 99.5 % of the time) |
| image generation from COCO captions | the image grammar is always completed (100 % of blocks closed), but CLIP score is only 0.13-0.14 and FID 135-156, flat from 32 to 1,024 image codes. Images are not reliably on-prompt |
| speech recognition (zero-shot, AnyGPT-style prompt) | **fails** (WER 0.999: empty or boilerplate output) |
| speech synthesis | decodes to speech-like audio of up to about 7 s; intelligibility was not evaluated systematically |
| long context (64k-extended checkpoint, needle in a haystack, 25 trials per cell) | recency-position accuracy 0.72 at 8k, 0.64 at 16k, 0.24 at 32k, 0.28 at 64k; early/middle positions fail beyond 8k |

In the SFT checkpoint, chat answers are fluent but frequently wrong (hallucinated facts), German is weak, text-to-image output often
does not match the prompt (long, scene-like captions work better than short ones), and uploaded-image descriptions get the main
object right but invent details.

## Repository layout

```
src/custom_models/    model code (ple_comba = the 2B with PLE off), Muon+AdamW optimizer split, PermutedDocShards loader
src/mmcodec/          token spec, codecs, document grammar (shared by data prep and inference)
src/third_party/      vendored WavTokenizer (MIT)
assets/               tokenizer.json (the REAL 131,072-entry tokenizer), quality_levels.json, wavtokenizer.yaml
train/                flame patch + apply script, the model config, Slurm templates, long-context (64k) recipe
inference/            command line (text / image / speech) and the library behind it
data/                 shard format + the pretokenizer scripts that produced the training shards
tools/                DCP -> Hugging Face conversion, checkpoint eval, legacy sample generation (see below)
tests/                CPU-only tests (no weights, no GPU)
```

## Install (inference)

Python 3.11 or 3.12, a CUDA GPU with about 6 GB of free memory (the model runs in bf16 and needs about 5 GB).

```bash
pip install torch==2.11.0 torchaudio==2.11.0          # pick the wheel for your CUDA
pip install -r requirements-inference.txt             # fla 0.5.1, transformers 5.22.2, ... (pins the model was validated with)
```

`flash-attn` is optional: without it, the four attention layers run on `torch.nn.functional.scaled_dot_product_attention`
through a small shim (`inference/comba2b_infer/model.py`), which gave the same greedy text as flash-attn on the checks that were run.

### Assets the inference needs (downloaded automatically on first use)

| asset | source | licence | note |
|---|---|---|---|
| model weights | `fmorgens/comba-2b-mm-sft-v1` or `fmorgens/comba-2b-mm-step-96038` | set on the model card | placeholders; the loader accepts any local directory with `config.json` + `pytorch_model.bin` / `model.safetensors` |
| image tokenizer | `fmorgens/flux2-1d-tokenizer-preview`, file `base.safetensors`, via `pip install flux2-1d-tokenizer` | Apache-2.0 | tensor-for-tensor identical to the checkpoint used in training |
| FLUX.2 VAE | `black-forest-labs/FLUX.2-VAE` (default of the package; override with `--vae-id`) | Apache-2.0 (not gated) | |
| audio codec | `novateur/WavTokenizer-large-speech-75token`, `wavtokenizer_large_speech_320_v2.ckpt`, pinned revision, sha256 checked | MIT | code vendored in `src/third_party` |
| text tokenizer | `assets/tokenizer.json` in this repository | Apache-2.0 | **Do not use the `tokenizer.json` in the Hugging Face model repos: it is a 256-entry stub.** The loader refuses a tokenizer that is not 131,072 entries |

The checkpoints store the output matrix either not at all or as a copy of the input embeddings and `config.json` has no
`tie_word_embeddings` key; the loader ties them explicitly (and refuses to load if a checkpoint's output matrix differs).

## Inference quickstart

```bash
# chat (SFT checkpoint)
python inference/generate.py text --prompt "What is the capital of France?"

# base checkpoint: continue a prefix
python inference/generate.py text --model fmorgens/comba-2b-mm-step-96038 --format base \
       --prompt "The capital of France is" --max-new-tokens 64

# image generation -> PNG (size: 256/512/768 per side, level: 8, 16, 32, 128 or 1024 image codes; omitted = the model chooses)
python inference/generate.py image --prompt "A red bicycle leaning against a brick wall, evening light" \
       --size 512x512 --level 1024 --out bike.png

# speech generation -> 24 kHz WAV
python inference/generate.py speech --prompt "Good morning, how are you today?" --out hello.wav

# media in the prompt: image understanding, speech recognition
python inference/generate.py text --prompt "Describe this picture." --image-in photo.jpg
python inference/generate.py text --prompt "Transcribe this recording." --audio-in clip.wav     # 16-bit PCM WAV
```

`--model` is a Hugging Face id or a local directory. Sampling: `--temperature 0.9 --top-p 0.95 --seed N`
(`--temperature 0` is greedy). From Python: `comba2b_infer.engine.Engine(model, codec, fmt="chat")` with
`comba2b_infer.model.Comba2B` and `comba2b_infer.codec.Codec2B`.

### Document layouts

Image block `BOI <res> <quality> c_1 ... c_k EOI` (`<res>` one of 9 size tokens, `<quality>` selects k in {8, 16, 32, 128, 1024};
codes are coarse-to-fine, so any prefix decodes to a coarser image), audio block `BOA a_1 ... a_n EOA`
(75 codes per second). Structural tokens are the tokenizer's `<|reserved_N|>` slots (id = 3 + N): BOI 3, EOI 4, BOA 5, EOA 6, BOS 9.

* **chat** (SFT checkpoint; no BOS): per turn `16 [19271 265] <user parts> 17`, then `16 [822 54828 265] <assistant parts> 17`
  (16/17 = `<|reserved_13|>`/`<|reserved_14|>`; `19271 265` = "user" + newline; `822 54828 265` = "assistant" + newline). The model ends
  its own turn with 17, which is the stop token. Uploaded images and speech sit inside the user turn (image block / audio block,
  then the instruction text). An image request is answered with `BOI ... EOI 17`, a speech request with `BOA ... EOA 17`.
* **base** (pretraining-style): `BOS <user turn> <assistant turn> \n\n <user turn> ...`, stop on `EOT` (id 0).

At a text position the model may emit any text-space token, including BOI/BOA, so it can open an image or audio block by itself.
After BOI the size and quality tokens are sampled from their 9 / 5 candidates (or fixed by `--size` / `--level`), then exactly k
image codes are sampled from the image range and EOI is appended by the grammar. Nothing is re-ranked or filtered beyond the
candidate set.

## Training recipe

What trained the released model (single node, 4 x A100-64GB on Leonardo, about 20 days of 4-day chained jobs, about 8.2k tokens/s/GPU):

* **Framework:** [flame](https://github.com/fla-org/flame) at commit `24dea9133e2166da89a563afbdcefb7c55615646` (version 0.1.0) on
  [torchtitan](https://github.com/pytorch/torchtitan) `0b44d4c`, plus `train/flame_mm.patch` (pretokenized loader, loader switch,
  per-modality loss probes, Muon gate, fused-linear cross-entropy with l2warp 1e-4). Apply with
  `FLAME_DIR=$WORK/flame bash train/apply_flame_patch.sh`. Stack: torch 2.11.0+cu126, triton 3.6.0, flash-attn 2.8.3, fla 0.5.1,
  transformers 4.57.6 (`requirements-train.txt`; one-time installer: `train/slurm/install_deps.sh`; Triton kernel patch for mixed
  dtypes under autocast: `train/slurm/patch_fla_comba.sh`).
* **Model:** `train/configs/comba_swa_2B_mm.json` (`model_type ple_comba`, PLE switched off). The "swa" in the file name is a stale
  misnomer: the four attention layers use full global attention (`window_size: null`).
* **Batch:** variable-length (varlen) packing of whole documents into windows of 8,192 tokens, micro-batch 1 x gradient
  accumulation 16 x 4 GPUs = 524,288 tokens per step, DDP (replicate 4), full activation checkpointing, bf16 autocast, seed 42.
* **Optimizer:** Muon (`torch.optim.Muon`, `adjust_lr_fn=match_rms_adamw`) on the 2-D hidden matrices (188 matrices, 1.55 B params),
  peak LR **6e-4**; AdamW (betas default, eps 1e-15, weight decay 0.1) on embeddings, norms, 1-D and thin parameters (250 tensors,
  0.41 B params), peak LR **3e-4**; 2,000 warm-up steps, cosine decay to 10 % over the fixed 96,037-step horizon, gradient clip 1.0.
  `custom_models/muon.py` keeps one LR scheduler state per optimizer: stock torchtitan saved only scheduler 0 and, on resume, set
  AdamW's base LR to Muon's (AdamW about 2x too hot in every chunk after the first); this was found and fixed before launch.
* **Loader:** the first 19,500 steps used flame's shard-level `PretokenizedShards`, which put long runs of one modality (for
  example 54 k consecutive audio windows) on a rank and made image loss oscillate between 5 and 10. From step 19,500 the run
  switched (`USE_PERMUTED_LOADER=1`) to `PermutedDocShards` (`src/custom_models/permuted_doc_shards.py`): documents are permuted
  globally per epoch from the per-document index sidecars, so every 8,192 window mixes datasets; resume is exact and deterministic
  (state = epoch, document position, leftover tokens, plus a fingerprint of the document table, world size, worker count and numpy
  version that makes a mismatching resume fail loudly instead of silently duplicating data); transient read errors are retried and a
  bounded number of unreadable shards is skipped. **Because the swap started a fresh permutation inside a fixed one-epoch horizon,
  about 15 % of documents were seen twice and about 15 % not at all.** This was accepted deliberately.
* **Launch:** `train/slurm/submit_run_mm.sh` submits chained wall-clock chunks (`--dependency=afterany`); every chunk resumes from the
  latest checkpoint (`--checkpoint.load_step -1`, checkpoint every 1,000 steps, 3 kept). Environment variables instead of paths:

```bash
export REPO_DIR=/path/to/comba-2b-mm  WORK=/path/to/work  ACCOUNT=<your-slurm-account>
export DATA_DIR=/path/to/corpus        # contains dev/ and dev2/<source>/ pretokenized shards (see data/README.md)
export OUT_DIR=/path/to/results        # optional; default $REPO_DIR/results
python train/make_dummy_tokenizer.py $WORK/tokenizers/mm_dummy       # flame only needs eos=0 / bos=9 from it
USE_PERMUTED_LOADER=1 TOTAL_TOKENS=50351875377 bash train/slurm/submit_run_mm.sh --chunks 6
```

  The job script, as it was saved, does not export `USE_PERMUTED_LOADER`; the run was switched to the permuted loader by exporting
  it at submission, as above. Smoke tests: `train/slurm/smoke_test_mm.sh`, `resume_smoke_mm.sh`, `smoke_64k_mm.sh`.
* **Long context (8k -> 64k):** `train/longctx/` (2 x 80 GB GPUs on a rented machine, about 1.1 B tokens of long documents,
  AdamW 1e-4 / Muon 2e-4). The SFT checkpoint starts from its result.
* **From a checkpoint to Hugging Face format:** `tools/upload_to_hf.py` (torchtitan DCP -> `pytorch_model.bin` + `config.json`). `tools/sample_gen.py` generates interleaved samples from a DCP checkpoint or a Hub model (legacy, needs the original codec asset layout; use `inference/generate.py` instead; it re-feeds the
  whole sequence without a cache and decodes through `mmcodec`). The tools add `src/` to `sys.path` themselves, so `PYTHONPATH=src` is not needed.

## Data

The shard format, the token grammar and the scripts that produced the shards are in [`data/README.md`](data/README.md). The corpus
itself is not released.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

CPU only, no weights, no GPU. They cover the real tokenizer and the chat/base layouts, the image/audio grammar and the generation
loop (with a scripted stand-in model), `PermutedDocShards` on synthetic shards (both sidecar spellings, packing, rank partition,
deterministic exact resume, resume guards), the config, and a scan of the tree for private paths, hosts and credentials. One test
(parameter count of the real model class) runs only where `fla` and `transformers` are installed.

## Hardware notes

* Training: one node with 4 x A100-64GB; about 50 GiB per GPU at 8k context. Multi-node was tried and abandoned (about 40 % lower
  throughput, cause not established). 65k-token training needs 80 GB cards.
* Inference: about 5 GB in bf16 plus the codecs (the FLUX.2 VAE and WavTokenizer are loaded only for the tasks that need them).
  Decoding is one token per forward with the model's own recurrent/KV cache; a 1,024-code image is 1,024 sequential steps.

## Limitations

* Small, one-epoch model: weak factual knowledge (MMLU at chance), no reliable image-text grounding, zero-shot speech
  recognition fails, long-range retrieval degrades past 16k tokens.
* English is under-represented in the text mix (a large share of the text tokens is multilingual); the image share (about half the
  tokens) and audio (about 15 %) came at the expense of text (about 35 %).
* Generated images are low-fidelity (1,024 codes of 16 bits per image); decoding needs the FLUX.2 VAE.
* A web crawl is part of the training data; outputs may reflect its biases and may reproduce data. No safety training was done.
* The model emits control tokens on its own; tags without a role are printed by name.

## Not released

* The 2B SFT training script and data.
* The evaluation harness and its raw results (the results table above is indicative only).
* Sample galleries.
* The web crawler and the raw training corpus.
* The 360M architecture-study configs and evaluations (the `comba_nsa` / `gdn2` model files remain only because
  `custom_models/__init__.py` imports them).

## Changes relative to the training-time files

* `src/custom_models/ple_models.py` adds six `kwargs.pop("base_model_type", None)` lines to the PLE config classes (a `from_pretrained` loading fix) compared with the training-time file; the computation is unchanged.
* The Slurm and long-context scripts use environment variables for paths and for the Slurm account (`sbatch --account="$ACCOUNT"`).
* Data-preparation defaults for storage endpoints, buckets and checkpoints were replaced by arguments or environment variables.
* Inference sampling uses numpy's random generator instead of `torch.Generator`, so a seed does not reproduce torch-based samples token for token.

## Acknowledgement

We acknowledge the EuroHPC Joint Undertaking for awarding this project access to the EuroHPC supercomputer LEONARDO, hosted by CINECA (Italy) and the LEONARDO consortium through an EuroHPC AI Factory Playground Access call (project EHPC-AIF-2026PG01-340).

## License

Code: Apache-2.0 (`LICENSE`); upstream components are listed in `THIRD_PARTY_NOTICES.md`. The model weights carry the licence stated on
their Hugging Face model cards.
