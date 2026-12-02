#!/bin/bash
# Account is passed on the sbatch command line: sbatch --account="$ACCOUNT" (see submit_run_mm.sh)
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --mem=480G
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err

# ============================================================================
# 2B multimodal early-fusion PRODUCTION training job (the real 50B run).
#
# Single node, 4x A100-64GB, DDP (replicate 4 / shard 1) + full activation
# checkpointing, varlen, pretokenized .bin datamix, 200k unified vocab, tied,
# Muon (native torch.optim.Muon) + AdamW. This is the smoke path promoted to a
# resumable production job: each chunk auto-resumes from the latest checkpoint
# via --checkpoint.load_step=-1, so submit_run_mm.sh can chain N wall-clock
# chunks into one long run.
#
# Submit via:   bash submit_run_mm.sh                 (chained chunks; see that script)
# or directly:  sbatch --job-name=comba_swa_2B_mm train_job_mm.sh
#
# Override anything via env before sbatch (submit_run_mm.sh forwards --export=ALL):
#   TOTAL_TOKENS   (default 50e9)   token budget -> steps
#   MUON_LR        (default 6e-4)   Muon matrix-group LR
#   DATA_ROOTS     (default below)  comma-sep pretokenized roots (the datamix)
#   DATA_PROBS     (default unset)  comma-sep sampling weights; unset = volume-weighted
#   CHECKPOINT_INTERVAL (default 1000 steps ~= every 4.5h at ~16s/step)
# ============================================================================

set -euo pipefail

CONFIG_NAME="${CONFIG_NAME:-comba_swa_2B_mm}"

# === Paths ===
PLAYGROUND=${REPO_DIR:?set REPO_DIR to the checkout of this repository}
CONFIG_PATH=$PLAYGROUND/train/configs/${CONFIG_NAME}.json
RESULTS_DIR=${OUT_DIR:-$PLAYGROUND/results}/${CONFIG_NAME}
TOKENIZER=${TOKENIZER:-$WORK/tokenizers/mm_dummy}          # dummy: only carries eos=0/bos=9

# === Data (the pretokenized multimodal corpus on scratch) ===
MMDATA=${DATA_DIR:?set DATA_DIR to the corpus root (contains dev/ and dev2/)}
# Datamix roots. dev/tokens is the big mixed pool (img+text+audio+video); dev2/*
# are the single-source pools. DATA_PROBS is intentionally left UNSET by default
# (=> weight by shard volume). The image:audio balance is a data-mix decision
# that needs the per-root modality token counts — see submit_run_mm.sh notes.
DATA_ROOTS=${DATA_ROOTS:-"$MMDATA/dev,$MMDATA/dev2/obelics,$MMDATA/dev2/mls,$MMDATA/dev2/voxpopuli_asr,$MMDATA/dev2/voxpopuli_s2s,$MMDATA/dev2/fleurs"}
DATA_PROBS=${DATA_PROBS:-}

# === Hyperparameters (override via env) ===
# ONE EPOCH over the full corpus. EXACT on-disk total from the datamix census
# (census_datamix.py, 2026-07-07): 50,351,875,377 tokens across 6 roots (dev + 5 dev2
# sources) -> 96,037 steps @ 524,288 tok/step ~= 1,732 GPU-h ~= 18.0 wall-days. Grant has
# ~20k GPU-h left (soft), so budget is comfortable; the Jul-27 deadline is the real limit.
# Natural modality mix text46/image25/audio29, image:audio 0.87:1 (~1:1 target). DATA_PROBS
# stays UNSET: the shard-count default already gives token-proportional interleaving with
# even exhaustion. Do NOT raise mid-run: --training.steps is the fixed cosine horizon.
TOTAL_TOKENS=${TOTAL_TOKENS:-50351875377}
SEQ_LEN=${SEQ_LEN:-8192}
CONTEXT_LEN=${CONTEXT_LEN:-8192}
BATCH_SIZE=${BATCH_SIZE:-1}                                # varlen forces micro-batch 1; scale via grad-accum
GRAD_ACCUM=${GRAD_ACCUM:-16}                              # 1*8192*16*4 = 524,288 tokens/opt-step
LR=${LR:-3e-4}                                            # AdamW group (embeddings/norms) LR
WARMUP_STEPS=${WARMUP_STEPS:-2000}
SEED=${SEED:-42}

# === Muon (native torch.optim.Muon + AdamW split; see custom_models/muon.py) ===
export USE_MUON=${USE_MUON:-1}
# 6e-4: size-matched to Moonlight's 1.5B RMS-matched LR (8.3e-4), nudged down for our
# smaller 524k-tok batch. NOT the trillion-token K2 value (2e-4). Range 4e-4..8e-4; set
# 8e-4 to track the raw size-matched value. (2e-3 would be ~2.4x too hot.)
export MUON_LR=${MUON_LR:-6e-4}
export MUON_ADJUST_LR_FN=${MUON_ADJUST_LR_FN:-match_rms_adamw}
# Per-modality CE convergence probe every N steps (costs one no-grad fwd/modality).
export PERMOD_EVERY=${PERMOD_EVERY:-200}

# === Multi-GPU ===
NPROC_PER_NODE=4
WORLD_SIZE=$NPROC_PER_NODE

# === Steps + checkpoint cadence ===
GLOBAL_TOKENS_PER_STEP=$(( BATCH_SIZE * SEQ_LEN * GRAD_ACCUM * WORLD_SIZE ))
TRAINING_STEPS=$(( TOTAL_TOKENS / GLOBAL_TOKENS_PER_STEP ))
CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL:-1000}          # ~every 4.5h; keep_latest_k below bounds $WORK usage
KEEP_LATEST_K=${KEEP_LATEST_K:-3}

# === Verify inputs ===
[ -f "$CONFIG_PATH" ] || { echo "ERROR: config not found: $CONFIG_PATH"; exit 1; }
mkdir -p "$RESULTS_DIR"

echo "============================================================"
echo "  2B MULTIMODAL PRODUCTION RUN"
echo "  Config:      $CONFIG_NAME"
echo "  Data roots:  $DATA_ROOTS"
echo "  Data probs:  ${DATA_PROBS:-<volume-weighted>}"
echo "  Tokens:      $TOTAL_TOKENS  ->  $TRAINING_STEPS steps @ $GLOBAL_TOKENS_PER_STEP tok/step"
echo "  Seq/ctx:     $SEQ_LEN / $CONTEXT_LEN   varlen"
echo "  Batch:       micro $BATCH_SIZE x accum $GRAD_ACCUM x $WORLD_SIZE gpu"
echo "  Optimizer:   Muon(matrices, lr=$MUON_LR, $MUON_ADJUST_LR_FN) + AdamW(rest, lr=$LR)"
echo "  Warmup:      $WARMUP_STEPS   Seed: $SEED"
echo "  Checkpoint:  every $CHECKPOINT_INTERVAL steps, keep $KEEP_LATEST_K, resume=latest"
echo "  PERMOD_EVERY: $PERMOD_EVERY"
echo "============================================================"

# === Environment ===
source $PLAYGROUND/train/slurm/env_setup.sh
export WANDB_PROJECT="eurohpc-2b-mm"
# Stable run id + resume so all chained chunks form ONE continuous curve (not a new
# fragmented run per jobid). Override WANDB_RUN_ID to start a fresh run from scratch.
export WANDB_RUN_ID="${WANDB_RUN_ID:-${CONFIG_NAME}_1ep}"
export WANDB_RESUME=allow
export WANDB_NAME="${CONFIG_NAME}_1ep"
export WANDB_TAGS="2b_mm,muon,early_fusion,1epoch"

# === Bad-node guard (torch.cuda, NOT nvidia-smi) ===
if ! timeout 300 python -c "import torch, fla, custom_models; assert torch.cuda.is_available(); torch.zeros(1, device='cuda'); print('CUDA OK, GPUs:', torch.cuda.device_count())"; then
    echo "BAD NODE ($(hostname)): CUDA unavailable or init hung (>300s). Exiting so the run can be resubmitted."
    exit 1
fi

# === Launch ===
# DATA_PROBS is comma-separated floats (no spaces), so the ${VAR:+...} form injects
# the flag only when set and is safe under `set -u` (unlike an empty-array expansion).
cd $PLAYGROUND
torchrun --nproc_per_node=$NPROC_PER_NODE --master_port=$((20000 + RANDOM % 20000)) \
    -m flame.train \
    --job.config_file $WORK/flame/flame/models/fla.toml \
    --job.dump_folder $RESULTS_DIR \
    --model.name fla \
    --model.config $CONFIG_PATH \
    --model.tokenizer_path $TOKENIZER \
    --optimizer.name AdamW \
    --optimizer.lr $LR \
    --optimizer.eps 1e-15 \
    --optimizer.weight_decay 0.1 \
    --lr_scheduler.warmup_steps $WARMUP_STEPS \
    --lr_scheduler.lr_min 0.1 \
    --lr_scheduler.decay_type cosine \
    --training.batch_size $BATCH_SIZE \
    --training.seq_len $SEQ_LEN \
    --training.context_len $CONTEXT_LEN \
    --training.varlen \
    --training.gradient_accumulation_steps $GRAD_ACCUM \
    --training.steps $TRAINING_STEPS \
    --training.max_norm 1.0 \
    --training.skip_nan_inf \
    --training.dataset pretokenized \
    --training.data_dir "$DATA_ROOTS" \
    ${DATA_PROBS:+--training.data_probs $DATA_PROBS} \
    --training.num_workers 4 \
    --training.seed $SEED \
    --training.tensor_parallel_degree 1 \
    --training.data_parallel_shard_degree 1 \
    --training.data_parallel_replicate_degree 4 \
    --training.disable_loss_parallel \
    --activation_checkpoint.mode full \
    --checkpoint.enable_checkpoint \
    --checkpoint.interval $CHECKPOINT_INTERVAL \
    --checkpoint.keep_latest_k $KEEP_LATEST_K \
    --checkpoint.load_step -1 \
    --metrics.log_freq 50 \
    --metrics.enable_wandb

echo ""
echo "============================================================"
echo "  Chunk complete: $SLURM_JOB_NAME (job $SLURM_JOB_ID)"
echo "  Next chained chunk resumes from the latest checkpoint."
echo "============================================================"
