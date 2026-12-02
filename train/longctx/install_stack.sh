#!/usr/bin/env bash
# Install the EXACT Leonardo training stack (the one the 2B run + local mirror used)
# into the current Python environment. Used by the Dockerfile (RUN) and runnable
# standalone on a CUDA-12.6 devel base image.
#
# Env knobs:
#   TORCH_CUDA_ARCH_LIST  GPU arch for the flash-attn compile. H100=9.0, A100=8.0.
#                         Default 9.0 (the recommended pick). Add both "8.0 9.0" to
#                         make one image portable across A100+H100 (~2x compile time).
#   MAX_JOBS              parallel compile jobs for flash-attn (default 4).
#   FLAME_DIR             where to clone flame (default /opt/flame).
#   FLAME_MM_PATCH        path to flame_mm.patch (REQUIRED).
set -euo pipefail

: "${TORCH_CUDA_ARCH_LIST:=9.0}"
: "${MAX_JOBS:=4}"
: "${FLAME_DIR:=/opt/flame}"
: "${FLAME_MM_PATCH:?set FLAME_MM_PATCH to the flame_mm.patch path}"

PIP="python -m pip"
$PIP install -U pip wheel setuptools packaging ninja

echo "== torch 2.11.0 + cu126 =="
$PIP install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126

echo "== exact library pins (match Leonardo) =="
$PIP install \
    transformers==4.57.6 tokenizers==0.22.2 accelerate==1.13.0 einops==0.8.2 \
    huggingface_hub==0.36.2 safetensors==0.8.0 numpy==2.4.4 \
    flash-linear-attention==0.5.1 \
    datasets==4.1.1 pyarrow wandb tqdm tyro boto3

# flash-attn respects its OWN env var FLASH_ATTN_CUDA_ARCHS (NOT TORCH_CUDA_ARCH_LIST) to
# limit archs. Without it, 2.8.3 compiles ALL of sm80/90/100/120 at once -> ~4x the memory
# and time -> the OOM killer kills nvcc ("Killed"). Derive it from TORCH_CUDA_ARCH_LIST
# (e.g. "9.0" -> "90", "8.0 9.0" -> "80;90").
: "${FLASH_ATTN_CUDA_ARCHS:=$(printf '%s' "$TORCH_CUDA_ARCH_LIST" | tr -d '.' | tr ' ' ';')}"
export TORCH_CUDA_ARCH_LIST MAX_JOBS FLASH_ATTN_CUDA_ARCHS
echo "== flash-attn 2.8.3 (compile; no wheel for torch 2.11), archs=$FLASH_ATTN_CUDA_ARCHS MAX_JOBS=$MAX_JOBS =="
$PIP install -v --no-build-isolation flash-attn==2.8.3

echo "== torchtitan @0b44d4c (flame uses APIs that drifted on main) =="
$PIP install "git+https://github.com/pytorch/torchtitan.git@0b44d4c"

echo "== flame @24dea91 + flame_mm.patch =="
if [ ! -d "$FLAME_DIR" ]; then
    git clone https://github.com/fla-org/flame.git "$FLAME_DIR"
fi
cd "$FLAME_DIR"
git checkout 24dea91
$PIP install -e .
# pretokenized loader + per-modality CE + Muon gate + l2warp fused CE.
# --dry-run first so a mismatch fails loudly instead of half-applying.
patch -p1 --dry-run < "$FLAME_MM_PATCH"
patch -p1 < "$FLAME_MM_PATCH"

# The base pod image often ships a torchvision built for a DIFFERENT torch; once we pin
# torch 2.11 its compiled ops break ("operator torchvision::nms does not exist") and
# transformers imports it eagerly via the loss registry. Leonardo had no torchvision at
# all — remove it (training never uses it) so the import chain matches.
$PIP uninstall -y torchvision >/dev/null 2>&1 || true

echo "== verify imports =="
python - <<'PY'
import torch, transformers, tokenizers, fla, flash_attn, datasets, torchtitan
print("torch       ", torch.__version__)
print("transformers", transformers.__version__)
print("tokenizers  ", tokenizers.__version__)
print("fla         ", getattr(fla, "__version__", "?"))
print("flash_attn  ", flash_attn.__version__)
print("datasets    ", datasets.__version__)
print("cuda built  ", torch.version.cuda)
print("ALL IMPORTS OK")
PY
echo "######## STACK READY ########"
