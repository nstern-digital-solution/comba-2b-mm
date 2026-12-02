#!/bin/bash
# Account is passed on the sbatch command line: sbatch --account="$ACCOUNT" (see submit_run_mm.sh)
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --job-name=smoke_64k_mm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=00:30:00
#SBATCH --mem=480G
#SBATCH --output=smoke_64k_mm_%j.log
#SBATCH --error=smoke_64k_mm_%j.err

# ============================================================================
# 64k FEASIBILITY smoke — does the 2B model train at seq_len 65536 on 4x A100-64GB
# under DDP-replicate + full activation checkpointing? This is the fact that decides
# whether the phase-2 long-context tail is "just SEQ_LEN env" or needs tuning/CP.
#
# Worst-case stress on purpose:
#   - DATA = voxpopuli_s2s (docs up to ~35k tokens) so 64k windows actually contain
#     LONG documents -> the biggest per-doc (varlen) attention workspace.
#   - PERMOD_EVERY=5 so the per-modality CE (3 EXTRA full forwards) FIRES at step 5/10
#     -> if 64k OOMs, we learn whether it's the base step or the per-modality spike.
#
# READ FROM THE LOG:
#   - "memory/max_reserved" on the plain steps  -> does the base 64k step fit < 64GB?
#   - memory on the per-modality steps (5,10)    -> does the CE probe spike over?
#   - tps at 64k                                 -> prices the phase-2 tail duration
#   - a CUDA "out of memory" => it does NOT fit as-is (then: drop per-modality at 64k,
#     lower grad_accum, selective AC, or context parallelism).
# 30-min debug queue, ~2 GPU-h. No checkpoint saved (seq-independent, already validated).
# ============================================================================

set -euo pipefail

PLAYGROUND=${REPO_DIR:?set REPO_DIR to the checkout of this repository}
CONFIG_NAME=comba_swa_2B_mm
CONFIG_PATH=$PLAYGROUND/train/configs/${CONFIG_NAME}.json
MMDATA=${MMDATA:?set MMDATA to the corpus root (contains dev/ and dev2/)}
DATA_DIR=${DATA_DIR:-$MMDATA/dev2/voxpopuli_s2s}   # long-doc worst case (S2S ~35k)
TOKENIZER=$WORK/tokenizers/mm_dummy
RESULTS_DIR=${OUT_DIR:-$PLAYGROUND/results}/_smoke64k_${CONFIG_NAME}_$$
NPROC_PER_NODE=4

mkdir -p "$RESULTS_DIR"
source $PLAYGROUND/train/slurm/env_setup.sh

echo "============================================================"
echo "  64k FEASIBILITY SMOKE"
echo "  Data (long-doc stress): $DATA_DIR"
echo "  seq_len 65536, varlen, DDP replicate 4, full AC, Muon"
echo "============================================================"

if ! timeout 300 python -c "import torch, fla, custom_models; assert torch.cuda.is_available(); torch.zeros(1, device='cuda')"; then
    echo "BAD NODE ($(hostname)): CUDA unavailable/hung. Exiting."; exit 1
fi

# Dummy tokenizer (eos=0/bos=9) — reused from the 8k smokes; build if absent.
if [ ! -f "$TOKENIZER/tokenizer_config.json" ]; then
    echo "[prep] building dummy tokenizer at $TOKENIZER (eos=0, bos=9)"
    python - "$TOKENIZER" <<'PY'
import sys
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
out = sys.argv[1]
vocab = {f"<{i}>": i for i in range(256)}
tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<0>"))
w = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<0>", pad_token="<1>", unk_token="<0>", bos_token="<9>")
w.save_pretrained(out); assert w.eos_token_id == 0 and w.bos_token_id == 9
PY
fi

export USE_MUON=1 MUON_LR=6e-4 MUON_ADJUST_LR_FN=match_rms_adamw
export PERMOD_EVERY=5           # fire the per-modality CE spike so we can see it
cd $PLAYGROUND
torchrun --nproc_per_node=$NPROC_PER_NODE --master_port=$((20000 + RANDOM % 20000)) \
    -m flame.train \
    --job.config_file $WORK/flame/flame/models/fla.toml \
    --job.dump_folder $RESULTS_DIR \
    --model.name fla --model.config $CONFIG_PATH --model.tokenizer_path $TOKENIZER \
    --optimizer.name AdamW --optimizer.lr 3e-4 --optimizer.eps 1e-15 \
    --lr_scheduler.warmup_steps 5 --lr_scheduler.lr_min 0.1 --lr_scheduler.decay_type cosine \
    --training.batch_size 1 --training.seq_len 65536 --training.context_len 65536 --training.varlen \
    --training.gradient_accumulation_steps 1 --training.steps 10 \
    --training.max_norm 1.0 --training.skip_nan_inf \
    --training.dataset pretokenized --training.data_dir $DATA_DIR --training.num_workers 2 --training.seed 42 \
    --training.tensor_parallel_degree 1 --training.data_parallel_shard_degree 1 \
    --training.data_parallel_replicate_degree 4 --training.disable_loss_parallel \
    --activation_checkpoint.mode full \
    --checkpoint.interval 100000 --checkpoint.load_step -1 \
    --metrics.log_freq 2

echo ""
echo "============================================================"
echo "  64k SMOKE DONE — verdict:"
echo "   * completed all 10 steps + no 'out of memory' => 64k FITS on 64GB"
echo "   * compare memory/max_reserved on plain steps vs the step-5/10 per-modality"
echo "     steps: if only the per-modality steps spike near 64GB, disable per-modality"
echo "     CE at 64k (PERMOD_EVERY=0) for the tail and it fits comfortably"
echo "   * note the tps at 64k -> phase-2 tail duration = tail_tokens / (tps*4)"
echo "============================================================"
rm -rf "$RESULTS_DIR"
