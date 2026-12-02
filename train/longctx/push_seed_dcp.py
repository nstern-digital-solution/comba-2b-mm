#!/usr/bin/env python3
"""Upload a torchtitan DCP checkpoint directory to S3 (parallel, multipart).

Run on the training cluster to push the step-96038 seed to s3://<bucket>/dev_longctx/seed/step-96038/
so the cloud long-context run can load model weights from it.

Creds from env: S3_ENDPOINT S3_BUCKET S3_ACCESS_KEY S3_SECRET_KEY
(use the same S3_* values from your local .env — they work from anywhere and have write).

Usage:
    pip install boto3    # if the venv lacks it
    export S3_ENDPOINT=<s3-endpoint-url> S3_BUCKET=<your-bucket>
    export S3_ACCESS_KEY=...  S3_SECRET_KEY=...
    python push_seed_dcp.py \
        $OUT_DIR/comba_swa_2B_mm/checkpoint/step-96038 \
        dev_longctx/seed/step-96038
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import boto3
from boto3.s3.transfer import TransferConfig

local_dir = sys.argv[1].rstrip("/")
dest_prefix = sys.argv[2].strip("/")
bucket = os.environ["S3_BUCKET"]

s3 = boto3.client(
    "s3",
    endpoint_url=os.environ["S3_ENDPOINT"],
    aws_access_key_id=os.environ["S3_ACCESS_KEY"],
    aws_secret_access_key=os.environ["S3_SECRET_KEY"],
)
xfer = TransferConfig(multipart_threshold=64 * 1024 * 1024, multipart_chunksize=64 * 1024 * 1024,
                      max_concurrency=8, use_threads=True)

files = []
for root, _dirs, names in os.walk(local_dir):
    for n in names:
        p = os.path.join(root, n)
        rel = os.path.relpath(p, local_dir).replace(os.sep, "/")
        files.append((p, f"{dest_prefix}/{rel}", os.path.getsize(p)))

total = sum(sz for _, _, sz in files)
print(f"uploading {len(files)} files, {total/1e9:.2f} GB -> s3://{bucket}/{dest_prefix}/")


def up(item):
    path, key, sz = item
    s3.upload_file(path, bucket, key, Config=xfer)
    print(f"  ok {sz/1e9:6.2f} GB  {key}", flush=True)


with ThreadPoolExecutor(max_workers=4) as ex:
    list(ex.map(up, files))
print("done.")
