#!/bin/bash
# Account is passed on the sbatch command line: sbatch --account="$ACCOUNT" (see submit_run_mm.sh)
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --job-name=smoke_mm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=00:30:00
#SBATCH --mem=480G
#SBATCH --output=smoke_mm_%j.log
#SBATCH --error=smoke_mm_%j.err

# ============================================================================
# 2B multimodal MUON smoke test — 20 steps on the REAL path (pretokenized .bin +
# varlen + DDP + the 200k-vocab tied 2B config) with the Muon optimizer. Validates:
#   - Muon+AdamW optimizer builds (watch "Muon: N matrices ... | AdamW: N tensors")
#   - Newton-Schulz step runs, loss decreases, no NaN/divergence at MUON_LR
#   - PretokenizedShards reads $MMDATA/dev2 .bin and packs varlen windows
#   - model builds at 2B *tied* (watch "Number of parameters" ~2.0B, not ~2.4B)
#   - qk_norm / l2warp z-loss / per-modality CE don't crash
#   - it FITS on 4x A100-64GB under DDP (Muon stores only momentum -> less state
#     than AdamW; watch memory/max_reserved) at seq 8k
#   - a CHECKPOINT actually saves at step 10/20 -> Muon optimizer state_dict
#     serializes through torch DCP (never exercised before: prior smoke had
#     interval=100000). A 17-day run that can't checkpoint is catastrophic.
#   - real tok/s at 200k vocab (prices the token budget / timeline)
#
# 30-min debug queue, ~2 GPU-h. Uses DDP (replicate 4, shard 1) + full AC,
# exactly like the real run.
# ============================================================================

set -euo pipefail

PLAYGROUND=${REPO_DIR:?set REPO_DIR to the checkout of this repository}
CONFIG_NAME=comba_swa_2B_mm
CONFIG_PATH=$PLAYGROUND/train/configs/${CONFIG_NAME}.json
MMDATA=${MMDATA:?set MMDATA to the corpus root (contains dev/ and dev2/)}
DATA_DIR=${DATA_DIR:-$MMDATA/dev2}            # smoke on dev2 (has all audio + OBELICS)
TOKENIZER=$WORK/tokenizers/mm_dummy           # eos=0, bos=9 dummy (built below)
RESULTS_DIR=${OUT_DIR:-$PLAYGROUND/results}/_smoke_${CONFIG_NAME}_$$
NPROC_PER_NODE=4

mkdir -p $RESULTS_DIR
source $PLAYGROUND/train/slurm/env_setup.sh

echo "============================================================"
echo "  SMOKE TEST (2B multimodal, DDP, varlen, pretokenized)"
echo "  Config:   $CONFIG_NAME"
echo "  Data:     $DATA_DIR"
echo "  Output:   $RESULTS_DIR"
echo "============================================================"

# --- Bad-node guard (torch.cuda, not nvidia-smi) ---
if ! timeout 300 python -c "import torch, fla, custom_models; assert torch.cuda.is_available(); torch.zeros(1, device='cuda')"; then
    echo "BAD NODE ($(hostname)): CUDA unavailable/hung. Exiting."
    exit 1
fi

# --- Build the dummy tokenizer once (eos_token_id=0, bos_token_id=9) ---
# Data is pretokenized, so the tokenizer is used ONLY to carry the special ids
# (EOT=0 boundary detection + BOS=9); it never tokenizes text.
if [ ! -f "$TOKENIZER/tokenizer_config.json" ]; then
    echo "[prep] building dummy tokenizer at $TOKENIZER (eos=0, bos=9)"
    python - "$TOKENIZER" <<'PY'
import sys
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
out = sys.argv[1]
# tiny 256-id vocab; only the special ids matter (0=eot/eos, 1=pad, 9=bos)
vocab = {f"<{i}>": i for i in range(256)}
tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<0>"))
wrapped = PreTrainedTokenizerFast(
    tokenizer_object=tok,
    eos_token="<0>", pad_token="<1>", unk_token="<0>", bos_token="<9>",
)
wrapped.save_pretrained(out)
assert wrapped.eos_token_id == 0 and wrapped.bos_token_id == 9, (wrapped.eos_token_id, wrapped.bos_token_id)
print("  dummy tokenizer OK: eos=0 bos=9")
PY
fi

# --- 20-step run on the real multimodal path ---
# grad_accum=16 -> effective batch 16*4*8192 = 524,288 tokens/step. Only 20 optimizer
# steps here (each = 16 micro-steps) to stay inside the 30-min debug queue; enough to
# read steady-state tps + peak memory. Fire per-modality at step 10.
#
# MUON: USE_MUON=1 routes the optimizer through custom_models.build_muon_optimizers,
# which uses the NATIVE torch.optim.Muon (2.11) for 2D matrices + torch.optim.AdamW for
# embeddings/norms/1D. adjust_lr_fn=match_rms_adamw is the Moonlight/Kimi RMS-matching
# scale, so MUON_LR lives on ~the same scale as an AdamW LR. MUON_LR=2e-3 is a first-run
# first-run default; the smoke only proves the
# plumbing is stable (loss decreases, no NaN, fits, checkpoints). --optimizer.name/lr
# below feed the AdamW group + flame config validation.
export USE_MUON=1
export MUON_LR=2e-3
export MUON_ADJUST_LR_FN=match_rms_adamw
export PERMOD_EVERY=10
cd $PLAYGROUND
torchrun --nproc_per_node=$NPROC_PER_NODE --master_port=$((20000 + RANDOM % 20000)) \
    -m flame.train \
    --job.config_file $WORK/flame/flame/models/fla.toml \
    --job.dump_folder $RESULTS_DIR \
    --model.name fla \
    --model.config $CONFIG_PATH \
    --model.tokenizer_path $TOKENIZER \
    --optimizer.name AdamW \
    --optimizer.lr 3e-4 \
    --optimizer.eps 1e-15 \
    --lr_scheduler.warmup_steps 10 \
    --lr_scheduler.lr_min 0.1 \
    --lr_scheduler.decay_type cosine \
    --training.batch_size 1 \
    --training.seq_len 8192 \
    --training.context_len 8192 \
    --training.varlen \
    --training.gradient_accumulation_steps 16 \
    --training.steps 20 \
    --training.max_norm 1.0 \
    --training.skip_nan_inf \
    --training.dataset pretokenized \
    --training.data_dir $DATA_DIR \
    --training.num_workers 2 \
    --training.seed 42 \
    --training.tensor_parallel_degree 1 \
    --training.data_parallel_shard_degree 1 \
    --training.data_parallel_replicate_degree 4 \
    --training.disable_loss_parallel \
    --activation_checkpoint.mode full \
    --checkpoint.enable_checkpoint \
    --checkpoint.interval 10 \
    --checkpoint.keep_latest_k 2 \
    --checkpoint.load_step -1 \
    --metrics.log_freq 10

echo ""
echo "============================================================"
echo "  MUON SMOKE TEST (mm) PASSED — review the log:"
echo "    * 'Muon: N matrices ... | AdamW: N tensors'  -> param split fired"
echo "    * 'Number of parameters' should be ~2.0B  (tied; ~2.4B would mean tying didn't take)"
echo "    * loss should DECREASE and never go NaN/inf  -> MUON_LR=$MUON_LR is stable"
echo "    * memory/max_reserved  -> Muon (momentum-only) should fit under 64GB w/ headroom"
echo "    * a 'checkpoint' dir with step-10/step-20 saved -> Muon state_dict serializes"
echo "    * tps                  -> real 200k-vocab throughput (prices the token budget)"
echo "    * loss_metrics/ce_*    -> per-modality CE present (fires at PERMOD_EVERY=10)"
echo "============================================================"
