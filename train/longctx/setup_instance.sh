#!/usr/bin/env bash
# On-pod bootstrap for the long-context phase. Run ONCE inside the container after
# the pod starts. Pulls the subset + seed checkpoint from S3, builds the dummy
# tokenizer, verifies the stack, and prints torchtitan's real seed-checkpoint flag
# names (so train_longctx.sh uses the right ones for THIS torchtitan pin).
#
# S3 creds: set S3_ENDPOINT / S3_BUCKET / S3_ACCESS_KEY / S3_SECRET_KEY in the
# environment, or drop a .env with those S3_* keys next to this script.
set -euo pipefail

DATA_DIR=${DATA_DIR:-/workspace/data}
SEED_DIR=${SEED_DIR:-/workspace/seed}
TOKENIZER=${TOKENIZER:-/workspace/mm_dummy}
SUBSET_S3=${SUBSET_S3:-dev_longctx/tokens}          # where build_longctx_subset.py uploaded
SEED_S3=${SEED_S3:-dev_longctx/seed/step-96038}     # where you pushed the step-96038 DCP
DL_WORKERS=${DL_WORKERS:-16}

# --- load .env if present (S3_* only) --------------------------------------- #
if [ -f "$(dirname "$0")/.env" ]; then
    while IFS='=' read -r k v; do
        case "$k" in S3_*) export "$k=$(echo "$v" | tr -d '"'"'"'')";; esac
    done < "$(dirname "$0")/.env"
fi
: "${S3_ENDPOINT:?set S3_ENDPOINT}"; : "${S3_BUCKET:?}"; : "${S3_ACCESS_KEY:?}"; : "${S3_SECRET_KEY:?}"

echo "== [1/5] verify the stack =="
python - <<'PY'
import torch, fla, flash_attn, transformers, custom_models
assert torch.cuda.is_available(), "CUDA not available"
print("torch", torch.__version__, "| flash_attn", flash_attn.__version__,
      "| fla", getattr(fla, "__version__", "?"), "| GPUs", torch.cuda.device_count())
print("custom_models OK (build_muon_optimizers present:", hasattr(custom_models, "build_muon_optimizers"), ")")
PY

echo "== [2/5] pull long-context subset  s3://$S3_BUCKET/$SUBSET_S3/  ->  $DATA_DIR =="
echo "== [3/5] pull seed checkpoint      s3://$S3_BUCKET/$SEED_S3/    ->  $SEED_DIR =="
DATA_DIR="$DATA_DIR" SEED_DIR="$SEED_DIR" SUBSET_S3="$SUBSET_S3" SEED_S3="$SEED_S3" DL_WORKERS="$DL_WORKERS" \
python - <<'PY'
import os, boto3
from concurrent.futures import ThreadPoolExecutor
s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT"],
                  aws_access_key_id=os.environ["S3_ACCESS_KEY"],
                  aws_secret_access_key=os.environ["S3_SECRET_KEY"])
bucket = os.environ["S3_BUCKET"]

def sync(prefix, dest):
    prefix = prefix.strip("/") + "/"
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for o in page.get("Contents", []):
            if not o["Key"].endswith("/"):
                keys.append((o["Key"], o["Size"]))
    if not keys:
        raise SystemExit(f"nothing under s3://{bucket}/{prefix} — did the upload/push run?")
    tot = sum(s for _, s in keys)
    print(f"   {len(keys)} objects, {tot/1e9:.2f} GB -> {dest}")
    def dl(item):
        key, _ = item
        rel = key[len(prefix):]
        out = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        s3.download_file(bucket, key, out)
        return rel
    with ThreadPoolExecutor(max_workers=int(os.environ["DL_WORKERS"])) as ex:
        for i, _ in enumerate(ex.map(dl, keys), 1):
            if i % 20 == 0 or i == len(keys):
                print(f"      {i}/{len(keys)}")

sync(os.environ["SUBSET_S3"], os.path.join(os.environ["DATA_DIR"], "dev_longctx", "tokens"))
sync(os.environ["SEED_S3"],  os.path.join(os.environ["SEED_DIR"], "step-96038"))
print("   downloads complete")
PY

echo "== [3b/5] rebuild seed DCP with the tied lm_head materialized =="
# The model is tied, so the raw DCP omits lm_head.weight and torchtitan's strict seed-load
# fails on it. Produce a fixed copy at /workspace/seed_fixed/step-96038 (train_longctx.sh
# seeds from there). REPO_DIR/PYTHONPATH must be set (exported by the pod bootstrap).
REPO_DIR="${REPO_DIR:-/opt/comba}" \
    SEED_IN="$SEED_DIR/step-96038" SEED_OUT="/workspace/seed_fixed/step-96038" \
    python "$(dirname "$0")/fix_seed_dcp.py"

echo "== [4/5] build dummy tokenizer (eos=0, bos=9) at $TOKENIZER =="
python - "$TOKENIZER" <<'PY'
import sys
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
out = sys.argv[1]
tok = Tokenizer(WordLevel(vocab={f"<{i}>": i for i in range(256)}, unk_token="<0>"))
w = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<0>", pad_token="<1>",
                            unk_token="<0>", bos_token="<9>")
w.save_pretrained(out)
assert w.eos_token_id == 0 and w.bos_token_id == 9, "dummy tokenizer ids wrong"
print("   tokenizer OK: eos=0 bos=9")
PY

echo "== [5/5] torchtitan seed-checkpoint flag names (use these in train_longctx.sh) =="
# torchtitan's flag names for seeding from an external checkpoint have drifted across
# versions. Grep the installed source so we launch with the exact ones for @0b44d4c.
python - <<'PY'
import os, torchtitan, subprocess
root = os.path.dirname(torchtitan.__file__)
print("   torchtitan at", root)
subprocess.run(["grep", "-rn", "-E", "initial_load|load_step|last_save_model_weights|exclude_from_loading",
                root], check=False)
PY

echo ""
echo "############ setup complete ############"
echo "subset: $DATA_DIR/dev_longctx/tokens   seed: $SEED_DIR/step-96038   tokenizer: $TOKENIZER"
echo "next:  bash train_longctx.sh            (add STEPS=5 first for a smoke)"
