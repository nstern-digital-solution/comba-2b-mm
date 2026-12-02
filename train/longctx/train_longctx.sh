#!/usr/bin/env bash
# Long-context continued pretraining of the 2B multimodal model at seq_len 65536.
# 2x 80GB GPU, DDP-replicate-2, varlen, full activation checkpointing, Muon+AdamW,
# seeded (model weights only) from the step-96038 DCP, fresh low cosine LR.
#
# This is train_job_mm.sh productionized for a single cloud box (no SLURM). The
# forward path / optimizer / loss are IDENTICAL to the Leonardo run — only the
# world size, seq_len, LR schedule, and the seed are new.
#
# Run inside the container AFTER setup_instance.sh. Smoke first:  STEPS=5 bash train_longctx.sh
set -euo pipefail

# --- paths (match setup_instance.sh) ---------------------------------------- #
REPO_DIR=${REPO_DIR:-/opt/comba}
CONFIG_PATH=${CONFIG_PATH:-$REPO_DIR/train/configs/comba_swa_2B_mm.json}
FLAME_CONFIG=${FLAME_CONFIG:-/opt/flame/flame/models/fla.toml}
DATA_DIR=${DATA_DIR:-/workspace/data/dev_longctx/tokens}
SEED_DIR=${SEED_DIR:-/workspace/seed_fixed/step-96038}   # lm_head-materialized copy (see setup_instance.sh)
TOKENIZER=${TOKENIZER:-/workspace/mm_dummy}
RESULTS_DIR=${RESULTS_DIR:-/workspace/results/comba_longctx_64k}

# --- long-context geometry -------------------------------------------------- #
NPROC_PER_NODE=${NPROC_PER_NODE:-2}
SEQ_LEN=${SEQ_LEN:-65536}
CONTEXT_LEN=${CONTEXT_LEN:-65536}
BATCH_SIZE=${BATCH_SIZE:-1}                 # varlen forces micro-batch 1
GRAD_ACCUM=${GRAD_ACCUM:-4}                 # 1*65536*4*2 = 524,288 tok/step (= the pretrain batch)
TOTAL_TOKENS=${TOTAL_TOKENS:-1100000000}    # ~1.1B
GLOBAL_TOK=$(( BATCH_SIZE * SEQ_LEN * GRAD_ACCUM * NPROC_PER_NODE ))
STEPS=${STEPS:-$(( TOTAL_TOKENS / GLOBAL_TOK ))}

# --- fresh, gentle schedule for a continued-pretraining adapt ---------------- #
LR=${LR:-1e-4}                              # AdamW group (was 3e-4 in pretraining)
MUON_LR=${MUON_LR:-2e-4}                    # Muon group, keep the 2:1 ratio (was 6e-4)
WARMUP_STEPS=${WARMUP_STEPS:-50}
SEED=${SEED:-42}
CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL:-200}   # spot-preemption insurance
KEEP_LATEST_K=${KEEP_LATEST_K:-2}
PERMOD_EVERY=${PERMOD_EVERY:-200}           # set 0 if the per-modality probe OOMs at 64k

# --- optimizer / loader gates (same env contract as flame_mm.patch) --------- #
export USE_MUON=1
export MUON_ADJUST_LR_FN=match_rms_adamw
export MUON_LR PERMOD_EVERY
export USE_PERMUTED_LOADER=1                # doc-level shuffle; requires DATA_PROBS unset

# --- wandb (cloud box HAS internet, unlike Leonardo compute nodes) ----------- #
export WANDB_MODE=${WANDB_MODE:-online}
export WANDB_PROJECT=${WANDB_PROJECT:-eurohpc-2b-mm}
export WANDB_RUN_ID=${WANDB_RUN_ID:-comba_swa_2B_mm_longctx64k}
export WANDB_NAME=${WANDB_NAME:-comba_swa_2B_mm_longctx64k}
export WANDB_RESUME=allow
export WANDB_TAGS="2b_mm,longctx,64k,continued"

# --- seed flags: model weights ONLY from the DCP (fresh optimizer + LR) ------ #
# NOTE: torchtitan's flag names for this drift across versions. setup_instance.sh
# step 5 greps the installed torchtitan for the exact names — if these differ,
# override SEED_FLAGS. For @0b44d4c these are expected to be correct.
# Seed model weights only from the DCP at $SEED_DIR. NOTE: because the model is tied
# (tie_word_embeddings=true), the raw training DCP omits lm_head.weight and torchtitan's
# strict seed-load fails on it. setup_instance.sh rebuilds the seed with lm_head
# materialized (fix_seed_dcp.py) and points $SEED_DIR at that fixed copy.
SEED_FLAGS=${SEED_FLAGS:-"--checkpoint.initial_load_path $SEED_DIR --checkpoint.initial_load_model_weights_only"}

mkdir -p "$RESULTS_DIR"
[ -f "$CONFIG_PATH" ] || { echo "no model config at $CONFIG_PATH"; exit 1; }
[ -d "$DATA_DIR" ]    || { echo "no subset at $DATA_DIR (run setup_instance.sh)"; exit 1; }
[ -d "$SEED_DIR" ]    || { echo "no seed at $SEED_DIR (push the step-96038 DCP + run setup)"; exit 1; }

cat <<EOF
============================================================
  2B LONG-CONTEXT CONTINUED PRETRAINING
  seq_len:    $SEQ_LEN  (varlen, full activation checkpointing)
  world:      $NPROC_PER_NODE GPU  x  micro $BATCH_SIZE  x  accum $GRAD_ACCUM  = $GLOBAL_TOK tok/step
  tokens:     $TOTAL_TOKENS  ->  $STEPS steps
  optimizer:  Muon(lr=$MUON_LR) + AdamW(lr=$LR), warmup $WARMUP_STEPS, cosine
  seed:       $SEED_DIR  (model weights only)
  data:       $DATA_DIR  (PermutedDocShards)
  results:    $RESULTS_DIR
============================================================
EOF

torchrun --nproc_per_node=$NPROC_PER_NODE --master_port=$((20000 + RANDOM % 20000)) \
    -m flame.train \
    --job.config_file $FLAME_CONFIG \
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
    --training.steps $STEPS \
    --training.max_norm 1.0 \
    --training.skip_nan_inf \
    --training.dataset pretokenized \
    --training.data_dir "$DATA_DIR" \
    --training.num_workers 2 \
    --training.seed $SEED \
    --training.tensor_parallel_degree 1 \
    --training.data_parallel_shard_degree 1 \
    --training.data_parallel_replicate_degree $NPROC_PER_NODE \
    --training.disable_loss_parallel \
    --activation_checkpoint.mode full \
    --checkpoint.enable_checkpoint \
    --checkpoint.interval $CHECKPOINT_INTERVAL \
    --checkpoint.keep_latest_k $KEEP_LATEST_K \
    --checkpoint.load_step -1 \
    $SEED_FLAGS \
    --metrics.log_freq 10 \
    --metrics.enable_wandb

echo "done -> checkpoints in $RESULTS_DIR/checkpoint/  (convert + push to HF with upload_to_hf.py)"
