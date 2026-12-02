#!/bin/bash
# One-time installation of all dependencies on Leonardo.
# Run this ONCE on the login node after first arriving on Leonardo.
#
# This is NOT sourced — run it as a script:
#   bash install_deps.sh
#
# Takes ~30-45 minutes (flash-attn compile is the slow part).

set -euo pipefail

echo "============================================================"
echo "  One-time dependency installation for Leonardo"
echo "============================================================"

# === Load modules ===
module purge
module load python/3.11.7
module load cuda/12.6
module load gcc/12.2.0   # PyTorch requires GCC 9+; system default is 8.5

cd $WORK

# === Create venv (skip if exists) ===
if [ ! -d "$WORK/venv" ]; then
    echo ""
    echo "[1/6] Creating Python venv at $WORK/venv..."
    python -m venv venv
else
    echo "[1/6] venv already exists at $WORK/venv (skipping)"
fi

source $WORK/venv/bin/activate
pip install --upgrade pip

# === PyTorch with CUDA 12.6 ===
echo ""
echo "[2/6] Installing PyTorch (CUDA 12.6)..."
pip install torch --index-url https://download.pytorch.org/whl/cu126

# === Core libraries ===
echo ""
echo "[3/6] Installing core libraries..."
# datasets pinned to 4.1.1 — flame's data.py imports ShufflingConfig which
# was removed/renamed in 4.2+
# transformers pinned <5 — FLA uses list-format _tied_weights_keys which 5.x
# rejects (expects dict). Will fail with: "'list' object has no attribute 'keys'"
pip install "transformers<5" einops tqdm accelerate wandb "datasets==4.1.1" pyarrow

# === FLA ===
echo ""
echo "[4/6] Installing flash-linear-attention..."
pip install flash-linear-attention

# === Flash Attention (slow compile) ===
echo ""
echo "[5/6] Installing flash-attn (compiles from source, ~30-45 min with MAX_JOBS=2)..."
# MAX_JOBS=4 OOMs on Leonardo login nodes; 2 is safer.
# wheel/packaging/ninja are needed for the build but not auto-installed.
pip install wheel packaging ninja
MAX_JOBS=2 pip install flash-attn --no-build-isolation

# === flame + torchtitan + lm-evaluation-harness ===
echo ""
echo "[6/6] Installing flame + torchtitan + lm-evaluation-harness..."

# torchtitan must be installed from a pinned commit — flame's train.py uses
# specific APIs that have since drifted in torchtitan main. The 3rdparty/
# submodule in flame is misleading; use this pinned commit per flame README.
pip install git+https://github.com/pytorch/torchtitan.git@0b44d4c
# torchtitan transitive deps not auto-installed by its setup
pip install tyro

if [ ! -d "$WORK/flame" ]; then
    git clone https://github.com/fla-org/flame.git
    cd flame
    pip install -e .
    cd ..
fi

if [ ! -d "$WORK/lm-evaluation-harness" ]; then
    git clone https://github.com/EleutherAI/lm-evaluation-harness.git
    cd lm-evaluation-harness
    pip install -e .
    cd ..
fi

# === Pre-download tokenizer (compute nodes have no internet) ===
echo ""
echo "[7/7] Pre-downloading GPT-2 tokenizer to $WORK/tokenizers/gpt2..."
mkdir -p $WORK/tokenizers
python -c "
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('gpt2')
tok.save_pretrained('$WORK/tokenizers/gpt2')
print('Saved gpt2 tokenizer to $WORK/tokenizers/gpt2')
"

# === Verify ===
echo ""
echo "============================================================"
echo "  Verifying imports..."
echo "============================================================"
export PYTHONPATH="${REPO_DIR:?set REPO_DIR}/src:$PYTHONPATH"
python -c "
import torch
import transformers
import fla
import flash_attn
import datasets
import pyarrow
import wandb
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('FLA: OK')
print('Flash Attention: OK')
print('Datasets: OK')
print('All imports OK')
"

echo ""
echo "============================================================"
echo "  Installation complete!"
echo ""
echo "Next: source the env_setup.sh in any future session:"
echo "  source $REPO_DIR/train/slurm/env_setup.sh"
echo "============================================================"
