"""
Convert a torchtitan DCP checkpoint to HF format and upload to HuggingFace Hub.

Usage:
    python upload_to_hf.py \
        --config train/configs/comba_swa_2B_mm.json \
        --checkpoint $OUT_DIR/comba_swa_2B_mm/checkpoint/step-96038 \
        --tokenizer $WORK/tokenizers/mm_dummy \
        --repo-id <org>/comba-2b-mm-step-96038

Requires:
    pip install huggingface_hub
    huggingface-cli login   # one-time
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "src"))  # so `custom_models` / `mmcodec` import without PYTHONPATH=src

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# Register PLE/custom models
import custom_models  # noqa: F401

# Reuse the DCP loading + AC-strip helpers
import sys
sys.path.insert(0, str(Path(__file__).parent))
from eval_checkpoint import dcp_to_state_dict, extract_model_state, strip_ac_prefix


def convert_to_hf(config_path: str, checkpoint_dir: str, tokenizer_path: str,
                  output_dir: str, dtype=torch.bfloat16):
    """Convert DCP checkpoint -> standard HF format in output_dir."""
    print(f"Loading config {config_path}")
    config = AutoConfig.from_pretrained(config_path)

    print("Building model on CPU...")
    model = AutoModelForCausalLM.from_config(config)

    print(f"Loading checkpoint from {checkpoint_dir}")
    full_state = dcp_to_state_dict(checkpoint_dir)
    model_state = extract_model_state(full_state)
    model_state = strip_ac_prefix(model_state)

    missing, unexpected = model.load_state_dict(model_state, strict=False)
    if missing:
        print(f"  WARN missing: {len(missing)} keys")
    if unexpected:
        print(f"  WARN unexpected: {len(unexpected)} keys")

    print(f"Casting to {dtype} and saving to {output_dir}")
    model = model.to(dtype=dtype)
    # safe_serialization=False -> pytorch_model.bin instead of safetensors.
    # PLECausalLMWrapper exposes the same tensors via multiple attribute paths
    # (self.model is an object.__setattr__ alias to self.inner_model.model, and
    # each PLELayerWrapper's self.ple_module is the same module as the top-level
    # self.ple). safetensors refuses to save when the same tensor is reachable
    # via multiple paths; the legacy torch.save format handles it fine.
    model.save_pretrained(output_dir, safe_serialization=False)

    print("Copying tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    tokenizer.save_pretrained(output_dir)

    print(f"Done. HF model at: {output_dir}")
    return output_dir


def upload(output_dir: str, repo_id: str, private: bool = False):
    """Upload the converted model to HuggingFace Hub."""
    from huggingface_hub import HfApi, create_repo

    api = HfApi()
    print(f"Creating repo {repo_id} (private={private})")
    create_repo(repo_id, private=private, exist_ok=True)

    print(f"Uploading {output_dir} -> {repo_id}")
    api.upload_folder(folder_path=output_dir, repo_id=repo_id)
    print(f"Done. View at: https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--repo-id", required=True,
                        help="HuggingFace repo, e.g. <org>/comba-2b-mm-step-96038")
    parser.add_argument("--output-dir", default=None,
                        help="Local dir for converted model (defaults to tempdir)")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--no-upload", action="store_true",
                        help="Convert only, skip upload")
    args = parser.parse_args()

    output_dir = args.output_dir or tempfile.mkdtemp(prefix="hf_convert_")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    convert_to_hf(args.config, args.checkpoint, args.tokenizer, output_dir)

    if not args.no_upload:
        upload(output_dir, args.repo_id, args.private)
    else:
        print(f"Skipping upload (--no-upload). Model at: {output_dir}")


if __name__ == "__main__":
    main()
