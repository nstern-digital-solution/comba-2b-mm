"""[Release note: the default endpoint and bucket of the original corpus were removed; set S3_ENDPOINT / S3_BUCKET.]

Tiny S3 helper for the corpus: load creds from env or a .env file and build a
boto3 client. Maps the corpus's S3_ACCESS_KEY/S3_SECRET_KEY/ENDPOINT names onto
boto3. Real env vars (AWS_*) take precedence over the .env file. The secret is
never printed.
"""
from __future__ import annotations

import os

DEFAULT_ENDPOINT = None      # public release: set S3_ENDPOINT / S3_BUCKET (the original corpus bucket is not public)
BUCKET = os.environ.get("S3_BUCKET", "")
PREFIX = os.environ.get("S3_PREFIX", "dev")


def load_env(path: str = ".env") -> dict:
    file = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                file[k.strip()] = v.strip().strip('"').strip("'")
    return {
        "endpoint": os.environ.get("S3_ENDPOINT") or file.get("S3_ENDPOINT") or file.get("ENDPOINT") or DEFAULT_ENDPOINT,
        "access": os.environ.get("AWS_ACCESS_KEY_ID") or file.get("S3_ACCESS_KEY"),
        "secret": os.environ.get("AWS_SECRET_ACCESS_KEY") or file.get("S3_SECRET_KEY"),
    }


def client(env: dict | None = None):
    import boto3
    from botocore.config import Config
    env = env or load_env()
    if not env["access"] or not env["secret"]:
        raise SystemExit("missing S3 creds: set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY "
                         "or S3_ACCESS_KEY/S3_SECRET_KEY in .env")
    # adaptive retries: dozens of workers + the manager hammer ONE bucket, so throttling (SlowDown/503)
    # is expected. Adaptive mode client-side-rate-limits and backs off instead of erroring out; the wide
    # connection pool keeps the manager's 32-way parallel telemetry reads from starving.
    cfg = Config(retries={"max_attempts": 10, "mode": "adaptive"}, max_pool_connections=64)
    return boto3.client("s3", endpoint_url=env["endpoint"], region_name="us-east-1",
                        aws_access_key_id=env["access"], aws_secret_access_key=env["secret"], config=cfg)
