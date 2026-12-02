#!/bin/bash
# Account is passed on the sbatch command line: sbatch --account="$ACCOUNT" (see submit_run_mm.sh)
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --job-name=resume_smoke_mm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --time=00:30:00
#SBATCH --mem=480G
#SBATCH --output=resume_smoke_mm_%j.log
#SBATCH --error=resume_smoke_mm_%j.err

# ============================================================================
# RESUME GATE for the 2B Muon run — the test the 20-step smoke structurally could
# not be (it saved but never LOADED). Runs TWO chunks against ONE persistent
# checkpoint dir and checks two resume requirements:
#
#   Check 1 (LR-scheduler resume clobber): after resume, the per-group LRs must
#     keep their ratio Muon:AdamW ~= 6e-4:3e-4 ~= 2.0. If the AdamW base_lr were
#     clobbered by Muon's, the ratio would collapse to ~1.0. This is the decisive check.
#   Check 2 (epoch/data resume) + Muon momentum resume: chunk B must LOAD step-10,
#     continue to 20, no NaN, loss continuous, no crash.
#
# 30-min debug queue, ~2 GPU-h. Run AFTER deploying the updated flame_mm.patch
# (per-optimizer LR scheduler + group-LR logging) and remote/ (muon.py 6e-4).
# ============================================================================

set -euo pipefail

PLAYGROUND=${REPO_DIR:?set REPO_DIR to the checkout of this repository}
CONFIG_NAME=comba_swa_2B_mm
CONFIG_PATH=$PLAYGROUND/train/configs/${CONFIG_NAME}.json
MMDATA=${MMDATA:?set MMDATA to the corpus root (contains dev/ and dev2/)}
DATA_DIR=${DATA_DIR:-$MMDATA/dev2}
TOKENIZER=$WORK/tokenizers/mm_dummy
RESULTS_DIR=${OUT_DIR:-$PLAYGROUND/results}/_resume_smoke_${CONFIG_NAME}   # PERSISTENT across the 2 chunks
NPROC_PER_NODE=4

# Fresh start each invocation so chunk A truly starts from step 0.
rm -rf "$RESULTS_DIR"
mkdir -p "$RESULTS_DIR"
source $PLAYGROUND/train/slurm/env_setup.sh

if ! timeout 300 python -c "import torch, fla, custom_models; assert torch.cuda.is_available(); torch.zeros(1, device='cuda')"; then
    echo "BAD NODE ($(hostname)): CUDA unavailable/hung. Exiting."; exit 1
fi

# Real Muon settings (6e-4 Muon vs 3e-4 AdamW -> expected group-LR ratio ~2.0).
export USE_MUON=1 MUON_LR=6e-4 MUON_ADJUST_LR_FN=match_rms_adamw PERMOD_EVERY=5

run_chunk () {   # $1 = target steps, $2 = log file
    torchrun --nproc_per_node=$NPROC_PER_NODE --master_port=$((20000 + RANDOM % 20000)) \
        -m flame.train \
        --job.config_file $WORK/flame/flame/models/fla.toml \
        --job.dump_folder $RESULTS_DIR \
        --model.name fla --model.config $CONFIG_PATH --model.tokenizer_path $TOKENIZER \
        --optimizer.name AdamW --optimizer.lr 3e-4 --optimizer.eps 1e-15 \
        --lr_scheduler.warmup_steps 5 --lr_scheduler.lr_min 0.1 --lr_scheduler.decay_type cosine \
        --training.batch_size 1 --training.seq_len 8192 --training.context_len 8192 --training.varlen \
        --training.gradient_accumulation_steps 4 --training.steps "$1" \
        --training.max_norm 1.0 --training.skip_nan_inf \
        --training.dataset pretokenized --training.data_dir $DATA_DIR --training.num_workers 2 --training.seed 42 \
        --training.tensor_parallel_degree 1 --training.data_parallel_shard_degree 1 \
        --training.data_parallel_replicate_degree 4 --training.disable_loss_parallel \
        --activation_checkpoint.mode full \
        --checkpoint.enable_checkpoint --checkpoint.interval 5 --checkpoint.keep_latest_k 3 --checkpoint.load_step -1 \
        --metrics.log_freq 5 2>&1 | tee "$2"
}

echo "======== CHUNK A: fresh -> step 10 (saves at 5, 10) ========"
run_chunk 10 "$RESULTS_DIR/chunkA.log"
echo "======== CHUNK B: resume -> step 20 (must LOAD step-10) ========"
run_chunk 20 "$RESULTS_DIR/chunkB.log"

echo ""
echo "============================================================"
echo "  RESUME GATE CHECKS (chunk B):"
grep -E "Loading the checkpoint|Finished loading" "$RESULTS_DIR/chunkB.log" | head -2 || echo "  !! no checkpoint-load line — resume did NOT happen"
echo "  --- per-group LRs after resume (g0=Muon, g1=AdamW; ratio must be ~2.0) ---"
grep -E "group LRs @ step" "$RESULTS_DIR/chunkB.log" || echo "  !! no group-LR lines"
python - "$RESULTS_DIR/chunkB.log" <<'PY'
import re, sys
txt = open(sys.argv[1], encoding="utf-8", errors="ignore").read()
loaded = ("Loading the checkpoint" in txt) or ("Finished loading" in txt)
m = re.findall(r"group LRs @ step\s+(\d+):\s+g0=([\d.eE+-]+)\s+g1=([\d.eE+-]+)", txt)
print("\n  RESUME LOADED:", "PASS" if loaded else "FAIL (no load line)")
if m:
    step, g0, g1 = m[-1]
    r = float(g0) / float(g1) if float(g1) else 0.0
    print(f"  LAST group LRs @ step {step}: Muon={g0} AdamW={g1}  ratio={r:.2f}")
    print("  LR-CLOBBER CHECK:", "PASS (~2.0, AdamW base intact)" if 1.7 <= r <= 2.3
          else f"FAIL (ratio {r:.2f}; expected ~2.0 — AdamW base_lr clobbered?)")
else:
    print("  LR-CLOBBER CHECK: INCONCLUSIVE (no group-LR lines captured)")
steps = [int(s) for s in re.findall(r"step:\s+(\d+)\s+loss:", txt)]
print("  REACHED STEP:", max(steps) if steps else "none", "(want 20)")
PY
echo "============================================================"
