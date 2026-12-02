# Long-context extension (8k -> 64k)

A short continued-pretraining phase that continues the finished 2B model (`fmorgens/comba-2b-mm-step-96038`, trained at
`seq_len` 8192) at `seq_len` 65,536. It ran on a rented machine with **2 x 80 GB GPUs** (not on Leonardo): same forward pass,
optimizer and loss as the main run (same `custom_models`, flame commit + `flame_mm.patch`, Muon + AdamW split, document-shuffled
loader), only world size, sequence length, learning-rate schedule and the weight seed are new. The SFT checkpoint
(`fmorgens/comba-2b-mm-sft-v1`) was started from the result of this phase, not from step 96038.

The model config already has `max_position_embeddings = 65536` and `rope_theta = 1e6` on the four global-attention layers, so no
config change is needed; the Comba layers are length-agnostic.

## Data

`build_longctx_subset.py` scans the corpus index sidecars, keeps whole documents with `32768 <= length <= 262144` tokens
(about 1.1 B tokens, about 12.7 k documents; mostly long web text plus long speech-to-speech documents) and re-materialises them
as new shards + sidecars. Documents are kept whole (never truncated), so every document still ends in `EOT` and the loader's
per-document `cu_seqlens` stay correct; only documents that are themselves long train high RoPE positions.
Run `python build_longctx_subset.py scan` first, then `build` (S3 credentials from `S3_*` environment variables or an `.env`).

## Files

| file | role |
|---|---|
| `build_longctx_subset.py` | scan the corpus index, select long documents, materialise the subset |
| `push_seed_dcp.py` | copy the step-96038 training checkpoint (DCP) to S3 so a remote box can seed from it |
| `install_stack.sh` | install the exact training stack (torch 2.11 / flash-attn 2.8.3 / fla 0.5.1 / torchtitan `0b44d4c` / flame `24dea91` + `flame_mm.patch`) |
| `Dockerfile` | the same stack baked into an image (build from the repository root: `docker build -f train/longctx/Dockerfile -t <you>/comba-longctx:h100 .`; `--build-arg TORCH_CUDA_ARCH_LIST=8.0` for A100) |
| `setup_instance.sh` | on the box: pull subset + seed, rebuild the seed with the tied `lm_head` materialised (`fix_seed_dcp.py`), build the dummy tokenizer |
| `fix_seed_dcp.py` | the training DCP omits `lm_head.weight` (tied); torchtitan's strict seed load needs it, so this writes a copy that contains it |
| `train_longctx.sh` | the launch: 2 GPUs, `seq_len` 65536, grad-accum 4 (524,288 tokens/step, as in pretraining), about 2,100 steps, seed = model weights only |

## Hyper-parameters

AdamW 1e-4 / Muon 2e-4 (the 2:1 ratio of pretraining, lower peak), warmup 50 steps, cosine to 10 %, grad-clip 1.0, checkpoint
every 200 steps, DDP replicate 2, full activation checkpointing, `USE_PERMUTED_LOADER=1`, `PERMOD_EVERY=200` (set 0 if the
per-modality probe runs out of memory at 64k).

## Run

```bash
docker build -f train/longctx/Dockerfile -t <you>/comba-longctx:h100 --build-arg TORCH_CUDA_ARCH_LIST=9.0 .
# on a 2 x 80 GB machine, with S3_ENDPOINT / S3_BUCKET / S3_ACCESS_KEY / S3_SECRET_KEY set:
bash setup_instance.sh               # pulls data + seed, verifies the stack
STEPS=5 bash train_longctx.sh        # smoke: does 64k fit, what is the real tokens/s
bash train_longctx.sh                # the full run
```

Convert the final DCP to a Hugging Face checkpoint with `tools/upload_to_hf.py` (see the top-level README).
Needle-in-a-haystack results on the extended checkpoint are in the top-level README; they show that retrieval beyond 16k is weak.
