#!/bin/bash
# Submit the 2B multimodal 50B-token run as N chained wall-clock chunks.
#
# Runs on the login node. Each chunk auto-resumes from the latest checkpoint via
# --checkpoint.load_step=-1, chained with --dependency=afterany so a transient
# node failure doesn't kill the pipeline. Extra chunks (if training finishes
# early) see "training complete" and exit in seconds — harmless.
#
# Usage:
#   bash submit_run_mm.sh                    # defaults: lprod, 4-day chunks, 6 chunks
#   bash submit_run_mm.sh --chunks 19        # e.g. switch to 24h chunks near maintenance
#   bash submit_run_mm.sh --dry-run
#
# Required env: REPO_DIR (this checkout), WORK (venv/flame/tokenizer root), ACCOUNT (Slurm account),
#   DATA_DIR (root holding dev/ and dev2/<source>/ pretokenized shards), optional OUT_DIR.
# Overridable via env (forwarded to the job through sbatch --export=ALL):
#   SBATCH_QOS   (default boost_qos_lprod)   SBATCH_TIME (default 4-00:00:00)
#   TOTAL_TOKENS MUON_LR DATA_ROOTS DATA_PROBS CHECKPOINT_INTERVAL  (see train_job_mm.sh)
#
# ---------------------------------------------------------------------------
# BUDGET / TIMELINE (one epoch over all data, ~51B tokens):
#   51e9 tok / (8075*4 tok/s) ~= 439 wall-hours ~= 18.3 days ~= 1,755 GPU-h on 4 GPUs.
#   With 4-day chunks ceil(18.3/4)=5 are needed; the default is 6 (1 spare).
#   NOTE: a maintenance reservation can park long (4-day) jobs. If one overlaps, switch to
#   24h chunks (--chunks 20, SBATCH_QOS=normal SBATCH_TIME=24:00:00, CHECKPOINT_INTERVAL=300).
#   QOS names and limits are cluster specific; adjust them to your site.
#
# DATAMIX + EXACT EPOCH: DATA_PROBS defaults to weighting by
#   .bin FILE COUNT (not tokens) and cannot control the modality mix inside the
#   pre-mixed dev/tokens pool. Run the per-root modality-token census
#   (a data census script, not included) before launching to set explicit DATA_PROBS AND
#   the exact one-epoch TOTAL_TOKENS. See train_job_mm.sh.
# ---------------------------------------------------------------------------

set -euo pipefail

export CONFIG_NAME="${CONFIG_NAME:-comba_swa_2B_mm}"
PLAYGROUND=${REPO_DIR:?set REPO_DIR to the checkout of this repository}
ACCOUNT=${ACCOUNT:?set ACCOUNT to your Slurm account (passed to sbatch as --account)}
SLURM_DIR=$PLAYGROUND/train/slurm
TRAIN_JOB=$SLURM_DIR/train_job_mm.sh
RESULTS_DIR=${OUT_DIR:-$PLAYGROUND/results}/$CONFIG_NAME

QOS="${SBATCH_QOS:-boost_qos_lprod}"
TIME="${SBATCH_TIME:-4-00:00:00}"
CHUNKS=6
DRY_RUN=0
while [ $# -gt 0 ]; do
    case "$1" in
        --chunks) CHUNKS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

[ -f "$PLAYGROUND/train/configs/${CONFIG_NAME}.json" ] || {
    echo "ERROR: config not found: ${CONFIG_NAME}.json"; exit 1; }
[ -f "$TRAIN_JOB" ] || { echo "ERROR: train job not found: $TRAIN_JOB"; exit 1; }
mkdir -p "$RESULTS_DIR"

echo "Submitting $CHUNKS chained chunks for $CONFIG_NAME"
echo "  QOS:      $QOS"
echo "  Walltime: $TIME per chunk"
echo "  Results:  $RESULTS_DIR"
echo "  Each chunk auto-resumes from the latest checkpoint (load_step=-1)."
echo ""

PREV_JOB=""
for i in $(seq 1 $CHUNKS); do
    DEP_ARG=""
    [ -n "$PREV_JOB" ] && DEP_ARG="--dependency=afterany:$PREV_JOB"

    CMD="sbatch \
        --job-name=${CONFIG_NAME} \
        --account="$ACCOUNT" \
        --qos=$QOS \
        --time=$TIME \
        --output=$RESULTS_DIR/job_%j.log \
        --error=$RESULTS_DIR/job_%j.err \
        $DEP_ARG \
        $TRAIN_JOB"

    if [ $DRY_RUN -eq 1 ]; then
        echo "[DRY] chunk $i: $CMD"
        PREV_JOB="DRY_$i"
    else
        OUTPUT=$(eval "$CMD")
        JOBID=$(echo "$OUTPUT" | awk '{print $NF}')
        if [ -n "$DEP_ARG" ]; then
            echo "  chunk $i: jobid=$JOBID (waits for $PREV_JOB)"
        else
            echo "  chunk $i: jobid=$JOBID"
        fi
        PREV_JOB=$JOBID
    fi
done

echo ""
echo "Monitor:  squeue -u \$USER   |   tail -f $RESULTS_DIR/job_*.err"
echo "Cancel:   scancel <JOBID...>  (or: scancel --name=$CONFIG_NAME)"
