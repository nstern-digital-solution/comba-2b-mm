# Exact pretraining stack (as used on Leonardo) for the 2B long-context continued-pretraining phase.
# Reproduces the environment the 2B run + local mirror used, flag-for-flag.
#
# BUILD (from the PROJECT ROOT so the COPY paths resolve):
#   docker build -f train/longctx/Dockerfile -t <you>/comba-longctx:h100 \
#         --build-arg TORCH_CUDA_ARCH_LIST=9.0 .            # H100 (A100 -> 8.0)
#   docker push <you>/comba-longctx:h100
#
# flash-attn compiles from source (~30-45 min); no wheel exists for torch 2.11.
# A CPU-only build box is fine — the arch is set via TORCH_CUDA_ARCH_LIST, no GPU needed.
FROM nvidia/cuda:12.6.2-devel-ubuntu22.04

ARG TORCH_CUDA_ARCH_LIST="9.0"        # H100=9.0, A100=8.0; "8.0 9.0" for a portable image
ARG MAX_JOBS="4"
ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64

# --- Python 3.11 (deadsnakes) + build tools --------------------------------- #
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common wget ca-certificates build-essential ninja-build git \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev \
    && wget -q https://bootstrap.pypa.io/get-pip.py && python3.11 get-pip.py && rm get-pip.py \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && rm -rf /var/lib/apt/lists/*

# --- Exact stack (torch 2.11 / flash-attn 2.8.3 / fla 0.5.1 / torchtitan / flame+patch) --- #
COPY train/flame_mm.patch /opt/flame_mm.patch
COPY train/longctx/install_stack.sh /opt/install_stack.sh
RUN TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" MAX_JOBS="${MAX_JOBS}" \
    FLAME_DIR=/opt/flame FLAME_MM_PATCH=/opt/flame_mm.patch \
    bash /opt/install_stack.sh

# --- custom_models + flame_configs on PYTHONPATH ---------------------------- #
# (baked so the image is self-contained; override with a volume mount to iterate)
COPY src /opt/comba/src
COPY tools /opt/comba/tools
COPY train/configs /opt/comba/train/configs
ENV REPO_DIR=/opt/comba \
    PYTHONPATH=/opt/comba/src \
    FLAME_DIR=/opt/flame \
    FLAME_CONFIG=/opt/flame/flame/models/fla.toml \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /workspace
COPY train/longctx/setup_instance.sh train/longctx/train_longctx.sh train/longctx/fix_seed_dcp.py /workspace/
RUN chmod +x /workspace/*.sh
CMD ["/bin/bash"]
