#!/bin/bash
# Source this file at the start of any job or interactive session.
# Loads modules, activates venv, sets PYTHONPATH so flame finds custom_models.

# === Load modules ===
module purge
module load python/3.11.7
module load cuda/12.6
module load gcc/12.2.0   # Required: PyTorch needs GCC 9+; system gcc is 8.5

# === Activate venv (created during one-time setup) ===
source ${VENV:-$WORK/venv}/bin/activate

# === Make custom_models importable by flame ===
# flame/train.py runs `import custom_models` unconditionally, so the parent of
# the custom_models/ package must be on PYTHONPATH.
# Our package lives at src/custom_models/, so we add src/ to PYTHONPATH.
export PYTHONPATH="${REPO_DIR:?set REPO_DIR}/src:${PYTHONPATH:-}"

# === HuggingFace cache locations ===
# $HOME is only 50GB — point caches at $WORK to avoid filling it.
# Note: TRANSFORMERS_CACHE is deprecated; HF_HOME covers transformers too.
export HF_HOME=$WORK/hf_cache
export HF_DATASETS_CACHE=$WORK/hf_cache/datasets
mkdir -p $HF_HOME

# === W&B settings ===
# Compute nodes have no internet — use offline mode and sync from login node later.
export WANDB_MODE=offline
export WANDB_DIR=$WORK/wandb
# Group all runs under one project (set per stage if you prefer)
export WANDB_PROJECT="eurohpc-stage1"
# WANDB_NAME and WANDB_TAGS are set per-run by train_job.sh (uses CONFIG_NAME)

# === Quiet some warnings ===
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

# === NCCL: tolerate transient stalls ===
# NSA chunks have been crashing with NCCL all-reduce timeouts after 5 min.
# Default torch NCCL watchdog timeout is 5 min — too short for HPC w/ Lustre I/O hiccups.
# Bump to 30 min and use async error handling so a single stall doesn't kill the whole run.
export NCCL_TIMEOUT_S=1800
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

echo "Environment loaded:"
echo "  PYTHON: $(which python)"
echo "  CUDA:   $(nvcc --version | grep release || echo 'no nvcc on login node')"
echo "  WORK:   $WORK"
echo "  PYTHONPATH: $PYTHONPATH"
