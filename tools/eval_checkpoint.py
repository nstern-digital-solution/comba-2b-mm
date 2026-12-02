"""
Load a torchtitan DCP checkpoint, run lm-evaluation-harness benchmarks, save JSON.

The DCP format is sharded across ranks and includes optimizer state. We:
1. Convert DCP -> single .pt via torchtitan's helper
2. Strip the activation-checkpointing prefix from parameter names
3. Load into a fresh PLECausalLMWrapper (no AC, no DDP — just inference)
4. Wrap in lm_eval's HFLM and run requested tasks

Usage:
    python eval_checkpoint.py \
        --config /path/to/ple_gdn_360M.json \
        --checkpoint /path/to/results/ple_gdn_360M/checkpoint/step-22885 \
        --tokenizer $WORK/tokenizers/gpt2 \
        --output  /path/to/results/ple_gdn_360M/eval/step-22885.json \
        [--tasks hellaswag arc_easy arc_challenge piqa winogrande openbookqa lambada_openai] \
        [--batch-size 8]
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))  # so `custom_models` / `mmcodec` import without PYTHONPATH=src

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Register PLE / custom models with HF AutoModel
import custom_models  # noqa: F401

# Default eval tasks suitable for ~360M models (short context, common-sense + LM ppl)
DEFAULT_TASKS = [
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "piqa",
    "winogrande",
    "openbookqa",
    "lambada_openai",
]


def dcp_to_state_dict(ckpt_dir: str) -> dict:
    """Convert a torchtitan DCP checkpoint dir to a flat state_dict in CPU memory."""
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

    # Use $WORK for the temp file — DCP output is ~10+ GB which overflows /tmp
    # on Leonardo compute nodes.
    work_tmp = os.environ.get("WORK", "/tmp") + "/eval_tmp"
    os.makedirs(work_tmp, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=work_tmp) as tmp:
        out_path = os.path.join(tmp, "model.pt")
        print(f"Converting DCP -> torch.save at {out_path}...")
        # Use positional args — kwarg names vary across torch versions
        # (older: dcp_checkpoint_dir, newer: checkpoint_id)
        dcp_to_torch_save(ckpt_dir, out_path)
        state = torch.load(out_path, weights_only=False, map_location="cpu")
    return state


def strip_ac_prefix(state_dict: dict) -> dict:
    """Strip `_checkpoint_wrapped_module.` from parameter keys.

    flame's AC wraps each PLELayerWrapper with `ptd_checkpoint_wrapper`, which
    inserts `_checkpoint_wrapped_module.` into the state_dict keys. We don't
    use AC for inference, so we remove that prefix.
    """
    PREFIX = "_checkpoint_wrapped_module."
    out = {}
    n_stripped = 0
    for k, v in state_dict.items():
        if PREFIX in k:
            out[k.replace(PREFIX, "")] = v
            n_stripped += 1
        else:
            out[k] = v
    if n_stripped:
        print(f"  stripped AC prefix from {n_stripped} keys")
    return out


def extract_model_state(full_state: dict) -> dict:
    """Pull just the model weights out of a full DCP state.

    DCP saves include: model, optimizer, lr_scheduler, train_state, dataloader.
    We want only model parameters. Different torchtitan versions key these
    differently; try the common ones.
    """
    # torchtitan typically saves with key "model" or just merges into top-level
    if "model" in full_state and isinstance(full_state["model"], dict):
        return full_state["model"]
    # Fall back to filtering: keep only tensor values whose names look like params
    model_keys = {k: v for k, v in full_state.items() if torch.is_tensor(v)}
    if model_keys:
        return model_keys
    raise RuntimeError(
        f"Could not find model state in DCP. Top-level keys: {list(full_state.keys())}"
    )


def load_model(config_path: str, checkpoint_dir: str, dtype=torch.bfloat16):
    """Build PLECausalLMWrapper from config, load DCP weights, return ready-for-eval."""
    print(f"Loading config from {config_path}")
    config = AutoConfig.from_pretrained(config_path)

    print("Building model on CPU...")
    model = AutoModelForCausalLM.from_config(config)

    full_state = dcp_to_state_dict(checkpoint_dir)
    model_state = extract_model_state(full_state)
    model_state = strip_ac_prefix(model_state)

    missing, unexpected = model.load_state_dict(model_state, strict=False)
    if missing:
        print(f"  WARN: missing keys ({len(missing)}): {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"  WARN: unexpected keys ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    print(f"Casting to {dtype} and moving to GPU...")
    model = model.to(dtype=dtype, device="cuda")
    model.eval()
    return model


def run_evaluation(model, tokenizer, tasks: list[str], batch_size: int) -> dict:
    """Run lm-evaluation-harness with the given model+tokenizer."""
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    print(f"Building HFLM wrapper (batch_size={batch_size})...")
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        device="cuda",
    )

    print(f"Running tasks: {tasks}")
    results = simple_evaluate(model=lm, tasks=tasks)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to model config JSON")
    parser.add_argument("--checkpoint", required=True, help="DCP checkpoint dir (e.g. step-22885)")
    parser.add_argument("--tokenizer", required=True, help="Tokenizer path")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    print("=" * 60)
    print(f"  Config:     {args.config}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Tokenizer:  {args.tokenizer}")
    print(f"  Output:     {args.output}")
    print(f"  Tasks:      {args.tasks}")
    print(f"  Dtype:      {dtype}")
    print("=" * 60)

    model = load_model(args.config, args.checkpoint, dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    results = run_evaluation(model, tokenizer, args.tasks, args.batch_size)

    # Add provenance
    results["_meta"] = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "tokenizer": args.tokenizer,
        "tasks": args.tasks,
        "batch_size": args.batch_size,
        "dtype": str(dtype),
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        # results['results'] is the per-task scores dict; full struct also has version info
        json.dump(results, f, indent=2, default=str)

    # Pretty-print the headline scores to stdout
    print("\n" + "=" * 60)
    print("  Results")
    print("=" * 60)
    if "results" in results:
        for task, scores in results["results"].items():
            primary = next(iter(scores.values())) if scores else "N/A"
            print(f"  {task:30s} -> {primary}")
    print(f"\nFull results saved to: {args.output}")


if __name__ == "__main__":
    main()
