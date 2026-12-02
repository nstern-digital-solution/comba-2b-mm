#!/usr/bin/env python3
"""Rebuild the seed DCP with the tied lm_head materialized.

The training model is tied (tie_word_embeddings=true), so the raw torchtitan DCP omits
lm_head.weight — and torchtitan's strict model-weights-only seed-load then fails with
"Missing key inner_model.lm_head.weight". This loads the seed into the (tied) model — the
tie fills lm_head from the embedding — then re-saves a DCP that explicitly contains it.

Reuses the exact DCP->model loader that already produced the HF checkpoint (upload_to_hf).

Env: REPO_DIR (checkout of this repository), CONFIG, SEED_IN, SEED_OUT.
"""
import os
import sys

REPO_DIR = os.environ.get("REPO_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(REPO_DIR, "src"))
sys.path.insert(0, os.path.join(REPO_DIR, "tools"))

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import custom_models  # noqa: F401 — registers ple_comba
from transformers import AutoConfig, AutoModelForCausalLM
from eval_checkpoint import dcp_to_state_dict, extract_model_state, strip_ac_prefix

CONFIG = os.environ.get("CONFIG", os.path.join(REPO_DIR, "train", "configs", "comba_swa_2B_mm.json"))
SEED_IN = os.environ.get("SEED_IN", "/workspace/seed/step-96038")
SEED_OUT = os.environ.get("SEED_OUT", "/workspace/seed_fixed/step-96038")

if not dist.is_initialized():
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29591")
    dist.init_process_group("gloo", rank=0, world_size=1)

print(f"building model from {CONFIG}")
model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(CONFIG))
print(f"loading seed weights from {SEED_IN}")
ms = strip_ac_prefix(extract_model_state(dcp_to_state_dict(SEED_IN)))
miss, unexp = model.load_state_dict(ms, strict=False)
print(f"  missing={len(miss)} unexpected={len(unexp)} (lm_head is tied -> filled from embeddings)")
model = model.to(torch.bfloat16)
os.makedirs(SEED_OUT, exist_ok=True)
dcp.save(model.state_dict(), checkpoint_id=SEED_OUT)
print(f"wrote fixed seed (lm_head materialized) -> {SEED_OUT}")
