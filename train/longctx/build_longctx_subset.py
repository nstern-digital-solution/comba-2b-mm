#!/usr/bin/env python3
"""Build a LONG-CONTEXT subset of the pretokenized multimodal corpus.

The 2B model was trained at seq_len 8192 (only voxpopuli_s2s docs to ~35k ever
stretched it). To teach it to actually *use* 64k context, we do a short continued-
pretraining phase on the corpus's long documents. This script selects those long
docs and materializes a compact, self-contained subset the flame loader reads
exactly like the full corpus.

Two modes
---------
  scan   Stream every index sidecar, print a doc-length histogram and the number
         of tokens available at/above each length threshold, per root. NO writes.
         Run this first to choose --min-len.

  build  Select long docs (min-len <= length <= max-len) up to --target-tokens,
         range-GET each doc's bytes from its source .bin on S3, write compact
         `subset_NNNNN.bin` + `subset_NNNNN.index.jsonl` shards locally, and
         (unless --no-upload) push them to s3://<bucket>/<out-prefix>/.

Why length-filter and not truncate: every stored doc already ends in EOT (id 0),
so concatenating whole docs reproduces the on-disk token stream byte-for-byte and
the loader's EOT-scan cu_seqlens stay correct. We SKIP docs longer than --max-len
(default 1M) rather than truncate them, so a handful of mega-whale docs can't both
dominate the mix and break the EOT invariant.

Docs >= seq_len (65536) are the most valuable: a full 64k window sits entirely
inside one document -> real 64k-spanning attention. Docs in [min-len, 64k) teach
long-range up to their own length. `build` reports the split.

Creds: reads ONLY the S3_* keys from the project .env (nothing else).

Examples
--------
  py -3.11 build_longctx_subset.py scan
  py -3.11 build_longctx_subset.py scan --min-len 16384
  py -3.11 build_longctx_subset.py build --min-len 16384 --target-tokens 1_100_000_000 \
        --out-prefix dev_longctx/tokens --local-dir ./_subset
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterator, List, Optional, Tuple

import boto3
import numpy as np
from botocore.config import Config as BotoConfig

# ---------------------------------------------------------------------------- #
# creds / client
# ---------------------------------------------------------------------------- #
DEFAULT_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, ".env")


def load_s3_env(env_path: str) -> Dict[str, str]:
    env: Dict[str, str] = {}
    with open(env_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k.startswith("S3_"):                       # ONLY S3_* - ignore everything else
                env[k] = v.strip().strip('"').strip("'")
    missing = [k for k in ("S3_ENDPOINT", "S3_BUCKET", "S3_ACCESS_KEY", "S3_SECRET_KEY") if k not in env]
    if missing:
        raise SystemExit(f"{env_path} is missing {missing}")
    return env


def make_client(env: Dict[str, str]):
    return boto3.client(
        "s3",
        endpoint_url=env["S3_ENDPOINT"],
        aws_access_key_id=env["S3_ACCESS_KEY"],
        aws_secret_access_key=env["S3_SECRET_KEY"],
        config=BotoConfig(retries={"max_attempts": 8, "mode": "adaptive"}, max_pool_connections=32),
    )


# ---------------------------------------------------------------------------- #
# index reading
# ---------------------------------------------------------------------------- #
def list_index_keys(s3, bucket: str, root: str) -> List[str]:
    """All *index.jsonl keys under a root prefix (dev/tokens/ or dev2/tokens/<src>/)."""
    keys: List[str] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=root):
        for o in page.get("Contents", []):
            if o["Key"].endswith("index.jsonl"):
                keys.append(o["Key"])
    return keys


def bin_key_for(index_key: str, entry: dict) -> str:
    """Resolve the .bin S3 key an index entry points at (mirrors permuted_doc_shards)."""
    d = index_key.rsplit("/", 1)[0] + "/"
    if entry.get("bin"):
        return d + entry["bin"]
    if isinstance(entry.get("shard"), int):
        return d + f"shard_{entry['shard']:05d}.bin"
    base = index_key.rsplit("/", 1)[1]
    if base.endswith(".index.jsonl"):
        return d + base[: -len(".index.jsonl")] + ".bin"
    raise ValueError(f"cannot resolve .bin for entry in {index_key}: {entry}")


def stream_index(s3, bucket: str, index_key: str) -> Iterator[Tuple[str, int, int]]:
    """Yield (bin_key, offset, length) for every doc in one index sidecar."""
    body = s3.get_object(Bucket=bucket, Key=index_key)["Body"]
    for raw in body.iter_lines():
        if not raw:
            continue
        e = json.loads(raw)
        yield bin_key_for(index_key, e), int(e["offset"]), int(e["length"])


def root_tag(index_key: str) -> str:
    """Coarse source label for reporting: 'dev' or 'dev2/<source>'."""
    parts = index_key.split("/")
    if parts[0] == "dev2" and len(parts) >= 3:
        return f"dev2/{parts[2]}"
    return parts[0]


# ---------------------------------------------------------------------------- #
# scan (histogram)
# ---------------------------------------------------------------------------- #
HIST_EDGES = [0, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
              131072, 262144, 524288, 1048576, 4194304, 1 << 62]
SEQ_LEN = 65536


def all_roots(s3, bucket: str, roots: List[str]) -> List[str]:
    keys: List[str] = []
    for r in roots:
        rk = list_index_keys(s3, bucket, r)
        print(f"  {r}: {len(rk)} index sidecars", flush=True)
        keys.extend(rk)
    return keys


def scan(s3, bucket: str, roots: List[str], min_len: int) -> None:
    index_keys = all_roots(s3, bucket, roots)
    print(f"\nscanning {len(index_keys)} index sidecars ...", flush=True)

    nb = len(HIST_EDGES) - 1
    cnt = np.zeros(nb, dtype=np.int64)
    tok = np.zeros(nb, dtype=np.int64)
    per_root: Dict[str, List[int]] = {}     # tag -> [tokens_total, tokens_ge_minlen, docs_ge_minlen]
    t0 = time.time()
    n_docs = 0
    for i, ik in enumerate(index_keys):
        tag = root_tag(ik)
        pr = per_root.setdefault(tag, [0, 0, 0])
        for _bink, _off, ln in stream_index(s3, bucket, ik):
            n_docs += 1
            b = int(np.searchsorted(HIST_EDGES, ln, side="right") - 1)
            b = min(max(b, 0), nb - 1)
            cnt[b] += 1
            tok[b] += ln
            pr[0] += ln
            if ln >= min_len:
                pr[1] += ln
                pr[2] += 1
        if (i + 1) % 25 == 0 or i + 1 == len(index_keys):
            print(f"    {i+1}/{len(index_keys)} sidecars, {n_docs:,} docs, "
                  f"{time.time()-t0:.0f}s", flush=True)

    print(f"\n=== doc-length histogram ({n_docs:,} docs) ===")
    print(f"{'range':>22}  {'#docs':>14}  {'tokens':>16}")
    for b in range(nb):
        lo, hi = HIST_EDGES[b], HIST_EDGES[b + 1]
        his = "inf" if hi >= (1 << 61) else f"{hi:,}"
        print(f"{lo:>10,}..{his:>10}  {cnt[b]:>14,}  {tok[b]:>16,}")

    print(f"\n=== tokens available AT/ABOVE each threshold ===")
    print(f"{'>= length':>12}  {'#docs':>14}  {'tokens':>16}")
    for e in HIST_EDGES[1:-1]:
        m = np.array(HIST_EDGES[:-1]) >= e
        print(f"{e:>12,}  {cnt[m].sum():>14,}  {tok[m].sum():>16,}")
    ge_seq = np.array(HIST_EDGES[:-1]) >= SEQ_LEN
    print(f"\n  docs >= seq_len ({SEQ_LEN:,}) -> full-64k-window signal: "
          f"{cnt[ge_seq].sum():,} docs / {tok[ge_seq].sum():,} tokens")

    print(f"\n=== per-root (tokens) ===")
    print(f"{'root':>20}  {'total':>16}  {'>=min_len':>16}  {'docs>=min':>12}")
    for tag in sorted(per_root):
        tot, ge, nd = per_root[tag]
        print(f"{tag:>20}  {tot:>16,}  {ge:>16,}  {nd:>12,}")
    print(f"\n(min_len for the >= columns = {min_len:,})")


# ---------------------------------------------------------------------------- #
# build (materialize)
# ---------------------------------------------------------------------------- #
def collect_long_docs(s3, bucket: str, roots: List[str], min_len: int, max_len: int
                      ) -> List[Tuple[str, int, int, str]]:
    """(bin_key, offset, length, tag) for every doc with min_len <= length <= max_len."""
    index_keys = all_roots(s3, bucket, roots)
    print(f"\ncollecting long docs from {len(index_keys)} sidecars "
          f"({min_len:,} <= len <= {max_len:,}) ...", flush=True)
    out: List[Tuple[str, int, int, str]] = []
    t0 = time.time()
    for i, ik in enumerate(index_keys):
        tag = root_tag(ik)
        for bink, off, ln in stream_index(s3, bucket, ik):
            if min_len <= ln <= max_len:
                out.append((bink, off, ln, tag))
        if (i + 1) % 25 == 0 or i + 1 == len(index_keys):
            print(f"    {i+1}/{len(index_keys)} sidecars, {len(out):,} long docs, "
                  f"{time.time()-t0:.0f}s", flush=True)
    return out


def select(long_docs: List[Tuple[str, int, int, str]], target_tokens: int, seed: int
           ) -> List[Tuple[str, int, int, str]]:
    """Deterministic shuffle, then greedily take whole docs until target_tokens.
    Shuffling mixes roots/lengths so the subset is not one giant source in a row."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(long_docs))
    picked, total = [], 0
    for idx in order:
        d = long_docs[idx]
        picked.append(d)
        total += d[2]
        if total >= target_tokens:
            break
    return picked


def materialize(s3, bucket: str, picked: List[Tuple[str, int, int, str]],
                local_dir: str, out_prefix: str, shard_tokens: int,
                upload: bool, workers: int = 16) -> None:
    os.makedirs(local_dir, exist_ok=True)
    out_prefix = out_prefix.strip("/")

    shard_i = 0
    shard_path = os.path.join(local_dir, f"subset_{shard_i:05d}.bin")
    idx_path = os.path.join(local_dir, f"subset_{shard_i:05d}.index.jsonl")
    fbin = open(shard_path, "wb")
    fidx = open(idx_path, "w", encoding="utf-8")
    shard_off = 0            # token offset within the current shard
    written_tok = 0
    per_root_tok: Dict[str, int] = {}
    full_window_tok = 0
    t0 = time.time()

    def roll_shard():
        nonlocal shard_i, shard_path, idx_path, fbin, fidx, shard_off
        fbin.close(); fidx.close()
        if upload:
            _put(shard_path, idx_path)
        shard_i += 1
        shard_path = os.path.join(local_dir, f"subset_{shard_i:05d}.bin")
        idx_path = os.path.join(local_dir, f"subset_{shard_i:05d}.index.jsonl")
        fbin = open(shard_path, "wb")
        fidx = open(idx_path, "w", encoding="utf-8")
        shard_off = 0

    def _put(bpath, ipath):
        for p in (bpath, ipath):
            key = f"{out_prefix}/{os.path.basename(p)}"
            s3.upload_file(p, bucket, key)
            print(f"    uploaded s3://{bucket}/{key}", flush=True)

    def fetch(doc):
        """range-GET one doc's raw uint32 bytes [off*4, (off+ln)*4). Thread-safe:
        boto3 clients are safe for concurrent calls."""
        bink, off, ln, _tag = doc
        b0, b1 = off * 4, (off + ln) * 4 - 1
        raw = s3.get_object(Bucket=bucket, Key=bink, Range=f"bytes={b0}-{b1}")["Body"].read()
        return doc, raw

    # Fetch concurrently in chunks (latency-bound), but WRITE sequentially in the
    # picked order so shard/index layout stays deterministic. Chunk bounds memory.
    CHUNK = max(workers * 8, 64)
    n = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i in range(0, len(picked), CHUNK):
            batch = picked[i:i + CHUNK]
            for (bink, off, ln, tag), raw in ex.map(fetch, batch):
                n += 1
                if len(raw) != ln * 4:
                    print(f"    WARN short read {len(raw)} != {ln*4} for {bink}@{off} — skipping", flush=True)
                    continue
                fbin.write(raw)
                fidx.write(json.dumps({"doc": f"{tag}:{os.path.basename(bink)}:{off}",
                                       "offset": shard_off, "length": ln}) + "\n")
                shard_off += ln
                written_tok += ln
                per_root_tok[tag] = per_root_tok.get(tag, 0) + ln
                if ln >= SEQ_LEN:
                    full_window_tok += ln
                if shard_off >= shard_tokens:
                    roll_shard()
            print(f"    {n}/{len(picked)} docs, {written_tok:,} tok, {time.time()-t0:.0f}s", flush=True)

    fbin.close(); fidx.close()
    if upload and shard_off > 0:
        _put(shard_path, idx_path)
    elif shard_off == 0:
        os.remove(shard_path); os.remove(idx_path)

    print(f"\n=== subset written ===")
    print(f"  docs: {len(picked):,}   tokens: {written_tok:,}   shards: {shard_i + (1 if shard_off else 0)}")
    print(f"  full-window (>= {SEQ_LEN:,}) tokens: {full_window_tok:,} "
          f"({100*full_window_tok/max(1,written_tok):.1f}%)")
    print(f"  per-root tokens:")
    for tag in sorted(per_root_tok):
        print(f"    {tag:>20}: {per_root_tok[tag]:,}")
    print(f"  local dir: {local_dir}")
    if upload:
        print(f"  uploaded to: s3://{bucket}/{out_prefix}/")
    else:
        print(f"  (--no-upload: left local only)")


# ---------------------------------------------------------------------------- #
# cli
# ---------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["scan", "build"])
    ap.add_argument("--env", default=DEFAULT_ENV)
    ap.add_argument("--roots", default="dev/tokens/,dev2/tokens/",
                    help="comma-sep S3 root prefixes to scan (default: whole corpus)")
    ap.add_argument("--min-len", type=int, default=16384,
                    help="minimum doc length in tokens to include (default 16384)")
    ap.add_argument("--max-len", type=int, default=1048576,
                    help="skip docs longer than this (avoid mega-whale dominance; default 1M)")
    ap.add_argument("--target-tokens", type=int, default=1_100_000_000,
                    help="stop selecting once the subset reaches this many tokens (build)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-prefix", default="dev_longctx/tokens",
                    help="S3 prefix to upload the subset under (build)")
    ap.add_argument("--local-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "_subset"))
    ap.add_argument("--shard-tokens", type=int, default=64_000_000,
                    help="tokens per output .bin shard (default 64M ~= 256MB)")
    ap.add_argument("--workers", type=int, default=16, help="concurrent S3 range-GETs (build)")
    ap.add_argument("--no-upload", action="store_true", help="build locally, skip S3 upload")
    args = ap.parse_args()

    env = load_s3_env(args.env)
    s3 = make_client(env)
    bucket = env["S3_BUCKET"]
    roots = [r.strip() for r in args.roots.split(",") if r.strip()]
    print(f"bucket={bucket} roots={roots}", flush=True)

    if args.mode == "scan":
        scan(s3, bucket, roots, args.min_len)
        return

    long_docs = collect_long_docs(s3, bucket, roots, args.min_len, args.max_len)
    avail = sum(d[2] for d in long_docs)
    print(f"\n{len(long_docs):,} eligible docs, {avail:,} tokens available "
          f"(target {args.target_tokens:,})", flush=True)
    if avail < args.target_tokens:
        print("  NOTE: fewer tokens available than target -> using all eligible docs.", flush=True)
    picked = select(long_docs, args.target_tokens, args.seed)
    materialize(s3, bucket, picked, args.local_dir, args.out_prefix,
                args.shard_tokens, upload=not args.no_upload, workers=args.workers)


if __name__ == "__main__":
    main()
