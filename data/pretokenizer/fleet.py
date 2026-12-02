"""Spot-fleet coordination over S3.

Many cheap interruptible nodes self-coordinate to tokenize the corpus with no
central server: each claims a shard, streams results to S3, and any node can
resume a shard another one was preempted on.

Shards = the 256 two-hex doc prefixes (dev/docs/<hex>/). Layout under
`<tokens_prefix>` (default dev/tokens):

    <tp>/_coord/claim/<hex>   heartbeat marker  "<worker>:<unix_ts>"  (TTL'd)
    <tp>/_coord/done/<hex>    completion marker
    <tp>/<hex>/shard_<tag>_<seq>.bin   uint32 token streams
    <tp>/<hex>/index.jsonl    {doc, bin, offset, length} per doc (accumulated)

A claim older than CLAIM_TTL is assumed dead and reclaimable. The claim holder
refreshes it every HEARTBEAT seconds. Output uploads on each .bin rollover, so a
preemption loses at most the in-flight .bin; the next worker reads the prefix's
S3 index and skips the docs already done.
"""
from __future__ import annotations

import json
import os
import random
import socket
import threading
import time

import numpy as np

CLAIM_TTL = 600.0        # seconds; a claim older than this is reclaimable
HEARTBEAT = 120.0        # refresh our claim this often while working
NODE_REPORT = 60.0       # write our per-node telemetry this often


def worker_id():
    return f"{socket.gethostname()}-{os.getpid()}-{random.randint(1000, 9999)}"


class Coordinator:
    def __init__(self, s3, bucket, tokens_prefix):
        self.s3, self.bucket, self.tp = s3, bucket, tokens_prefix
        self.coord = f"{tokens_prefix}/_coord"
        self.wid = worker_id()

    def _get(self, key):
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read().decode()
        except Exception:
            return None

    def _put(self, key, body=""):
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=body.encode())

    def _exists(self, key):
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key); return True
        except Exception:
            return False

    def claim_next(self, prefixes):
        """Claim and return a free 2-hex prefix string, or None if none are left.
        Optimistic: write-then-read-back to confirm we hold it (S3 is read-after-
        write consistent); a rare race just means two nodes redo one shard."""
        order = list(prefixes); random.shuffle(order)
        for hi in order:
            hx = f"{hi:02x}"
            if self._exists(f"{self.coord}/done/{hx}"):
                continue
            c = self._get(f"{self.coord}/claim/{hx}")
            if c:
                w, ts = c.rsplit(":", 1)
                if w != self.wid and (time.time() - float(ts)) < CLAIM_TTL:
                    continue                                  # actively held by a live worker
            self._put(f"{self.coord}/claim/{hx}", f"{self.wid}:{time.time()}")
            time.sleep(1.0)
            back = self._get(f"{self.coord}/claim/{hx}")
            if back and back.startswith(self.wid + ":"):
                return hx
        return None

    def heartbeat(self, hx):
        self._put(f"{self.coord}/claim/{hx}", f"{self.wid}:{time.time()}")

    def mark_done(self, hx):
        self._put(f"{self.coord}/done/{hx}", f"{self.wid}:{time.time()}")
        try:
            self.s3.delete_object(Bucket=self.bucket, Key=f"{self.coord}/claim/{hx}")
        except Exception:
            pass

    def resume_state(self, hx):
        """(set of done doc names, prior index text) for a prefix from its S3 index."""
        body = self._get(f"{self.tp}/{hx}/index.jsonl")
        if not body:
            return set(), ""
        done = {json.loads(l)["doc"] for l in body.splitlines() if l.strip()}
        return done, body.rstrip("\n")


class S3ShardWriter:
    """Same write() interface as the local ShardWriter, but uploads each completed
    .bin + the cumulative index to S3 as it rolls. `tag` makes this run's bin names
    unique so a resume never overwrites a prior worker's uploaded shards."""

    FLUSH_S = 240.0        # re-upload the in-flight .bin + index at least this often (spot safety). 4min
                           # halves the redundant whole-.bin re-uploads vs 2min; a preemption costs <=4min
                           # of RE-WORK (the next worker redoes un-uploaded docs), not lost data.

    def __init__(self, s3, bucket, tokens_prefix, hx, tag, shard_tokens, prior_index=""):
        self.s3, self.bucket, self.hx = s3, bucket, hx
        self.dst = f"{tokens_prefix}/{hx}"
        self.tag, self.shard_tokens = tag, shard_tokens
        self.localdir = os.path.join("/tmp/tok", hx)
        os.makedirs(self.localdir, exist_ok=True)
        self.prior = prior_index                      # already-uploaded index lines (resume)
        self.new_lines = []
        self.last_flush = time.time()
        self.seq, self.fh, self.offset, self.binname = -1, None, 0, None
        self._roll()

    def _roll(self):
        if self.fh:
            self.fh.close()
            self._upload_bin(self.binname)
            self._upload_index()
        self.seq += 1; self.offset = 0
        self.binname = f"shard_{self.tag}_{self.seq:05d}.bin"
        self.fh = open(os.path.join(self.localdir, self.binname), "wb")
        self.last_flush = time.time()

    def _flush(self):
        """Upload the CURRENT (partial) .bin + index so a preemption loses <= FLUSH_S of work,
        not a whole shard. S3 has no append, so we re-put the growing .bin (small by design)."""
        self.fh.flush(); os.fsync(self.fh.fileno())
        self._upload_bin(self.binname)
        self._upload_index()
        self.last_flush = time.time()

    def write(self, name, ids):
        if self.offset and self.offset + len(ids) > self.shard_tokens:
            self._roll()
        self.fh.write(ids.astype(np.uint32, copy=False).tobytes())
        self.new_lines.append(json.dumps({"doc": name, "bin": self.binname,
                                           "offset": self.offset, "length": int(len(ids))}))
        self.offset += len(ids)
        if time.time() - self.last_flush > self.FLUSH_S:
            try:
                self._flush()                             # spot-safety upload; data is still local if it fails
            except Exception as e:
                self.last_flush = time.time()             # back off — retry next window, DON'T crash the worker
                print(f"flush failed (will retry next window): {e}", flush=True)

    def _upload_bin(self, binname):
        p = os.path.join(self.localdir, binname)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            self.s3.upload_file(p, self.bucket, f"{self.dst}/{binname}")

    def _upload_index(self):
        parts = ([self.prior] if self.prior else []) + self.new_lines
        body = "\n".join(parts) + "\n"
        self.s3.put_object(Bucket=self.bucket, Key=f"{self.dst}/index.jsonl", Body=body.encode())

    def close(self):
        self.fh.close()
        self._upload_bin(self.binname)
        self._upload_index()


class NodeReporter:
    """Each worker writes live telemetry to `<tp>/_coord/nodes/<node_id>.json` so the
    fleet manager can: learn real throughput per GPU model, measure setup time (start
    -> first doc) and lifetime (preemption), and spot a node that's running but making
    no progress (broken GPU / failed bootstrap) vs one that's just slow."""

    def __init__(self, coord, gpu_name, start_ts):
        self.coord, self.gpu = coord, gpu_name
        self.start_ts = start_ts
        self.ip = os.environ.get("PUBLIC_IPADDR", "")        # vast sets this; lets manager map node->machine
        self.host = socket.gethostname()
        self.base_docs = self.base_tokens = self.prefixes_done = 0
        self.first_doc_ts = None
        self.last_write = 0.0
        self.key = f"{coord.coord}/nodes/{coord.wid}.json"

    def _totals(self, cur):
        return self.base_docs + cur.get("docs", 0), self.base_tokens + cur.get("tokens", 0)

    def tick(self, cur, force=False):
        now = time.time()
        docs, toks = self._totals(cur)
        if docs > 0 and self.first_doc_ts is None:
            self.first_doc_ts = now
        if not force and now - self.last_write < NODE_REPORT:
            return
        self.last_write = now
        up = now - self.start_ts
        rec = {"node_id": self.coord.wid, "gpu": self.gpu, "ip": self.ip, "host": self.host,
               "container": os.environ.get("CONTAINER_ID", ""),   # vast sets this = the instance id
               "start_ts": self.start_ts, "first_doc_ts": self.first_doc_ts, "last_ts": now,
               "uptime_s": round(up, 1), "docs": docs, "tokens": toks,
               "prefixes_done": self.prefixes_done,
               "doc_s": round(docs / (now - self.first_doc_ts), 3) if self.first_doc_ts and now > self.first_doc_ts else 0.0}
        try:
            self.coord._put(self.key, json.dumps(rec))
        except Exception:
            pass

    def finish_prefix(self, cur):
        self.base_docs += cur.get("docs", 0)
        self.base_tokens += cur.get("tokens", 0)
        self.prefixes_done += 1


def fleet_loop(s3, bucket, tokens_prefix, args, run_one, list_prefix_keys):
    """Claim prefixes and process them until none remain. Models stay loaded
    across prefixes (run_one is called repeatedly with a fresh S3 writer)."""
    coord = Coordinator(s3, bucket, tokens_prefix)
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        gpu = "?"
    reporter = NodeReporter(coord, gpu, time.time())
    print(f"fleet worker {coord.wid} on {gpu} | tokens -> s3://{bucket}/{tokens_prefix}", flush=True)
    reporter.tick({"docs": 0, "tokens": 0}, force=True)       # announce presence immediately

    # Heartbeat on a wall-clock thread, independent of flush cadence: a single slow
    # video-heavy batch can take >CLAIM_TTL between flushes, and a flush-driven beat
    # would let the claim expire and the prefix get reclaimed (duplicate work).
    held = {"hx": None}
    stop = threading.Event()

    def _heartbeat():
        while not stop.wait(HEARTBEAT):
            hx = held["hx"]
            if hx:
                try:
                    coord.heartbeat(hx)
                except Exception:
                    pass
    threading.Thread(target=_heartbeat, daemon=True).start()

    processed = 0
    try:
        while True:
            hx = coord.claim_next(range(256))
            if hx is None:
                reporter.tick({"docs": 0, "tokens": 0}, force=True)
                print(f"no claimable prefixes left; worker done ({processed} prefixes)", flush=True)
                return
            done, prior = coord.resume_state(hx)
            tag = f"{coord.wid.rsplit('-', 1)[-1]}{int(time.time()) % 100000}"
            print(f"claimed {hx} ({len(done)} already done, resuming)" if done
                  else f"claimed {hx}", flush=True)
            writer = S3ShardWriter(s3, bucket, tokens_prefix, hx, tag, args.shard_tokens, prior)
            held["hx"] = hx
            stats = run_one(list_prefix_keys([int(hx, 16)]), writer, done, f"prefix {hx}",
                            reporter.tick)
            held["hx"] = None
            if stats.get("truncated"):
                # producer stopped early (--limit) -> the prefix is NOT fully processed.
                # Marking it done would permanently skip the rest. Stop instead.
                print(f"prefix {hx} TRUNCATED by --limit ({stats['docs']} docs); "
                      f"NOT marking done. Use --fleet without --limit for real runs.", flush=True)
                return
            coord.mark_done(hx)
            reporter.finish_prefix(stats)
            reporter.tick({"docs": 0, "tokens": 0}, force=True)
            processed += 1
            print(f"prefix {hx} DONE: {stats}", flush=True)
    finally:
        stop.set()
