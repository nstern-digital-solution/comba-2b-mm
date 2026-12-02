# -*- coding: utf-8 -*-
"""PermutedDocShards — balanced, sample-interleaved, exactly-resumable pretokenized loader.

Drop-in replacement for `flame.data.PretokenizedShards` that fixes the modality-burst
problem (a single 447M-token voxpopuli_s2s shard = ~54k consecutive audio windows) by
shuffling at the DOCUMENT level instead of the shard level.

How it differs from PretokenizedShards
--------------------------------------
PretokenizedShards draws whole SHARDS in a weighted order and emits their windows
contiguously, so one giant shard dominates thousands of steps. This loader instead:

  1. Reads the per-doc index sidecars the pretokenizer already wrote next to every
     `.bin` (`{doc, offset, length}` for dev2/*, `{doc, bin, offset, length}` for the
     dev `<hex>/index.jsonl` fleet pipeline). No EOT scan / no corpus rewrite needed.
  2. Builds ONE global doc table `(bin_id, offset, length)` and permutes the DOC ORDER
     with a per-epoch seed. Consecutive docs are therefore from random roots, so every
     `seq_len` window is packed with docs from different datasets (early-fusion mix).
  3. Reads each doc verbatim by `(bin, offset, length)` and concatenates — because each
     stored doc ALREADY ends in EOT (id 0), packing reproduces the on-disk stream at the
     seams byte-for-byte. `cu_seqlens` is still derived by EOT-scan on the packed window,
     identical to PretokenizedShards, so the collator/model path is unchanged.

Behavioural parity with PretokenizedShards (deliberate, to make the mid-run swap safe):
  - uint32 -> int64 cast (lossless; all ids < 2^31).
  - NO BOS prepended (the corpus stores none; the live run trains without it).
  - Documents longer than `seq_len` span consecutive windows exactly as before.
  - The trailing sub-`seq_len` remainder at an epoch boundary is dropped (negligible).
  - Files are partitioned disjointly across DP ranks AND dataloader workers, so every
     token is emitted by exactly ONE (rank, worker).
  NOTE (coverage): unlike PretokenizedShards, this reads only INDEXED docs, not whole
  `.bin`s. For dev2 the index tiles the bin exactly; for the dev fleet root a small
  unindexed gap may exist (reported by build_doc_table). And mid-run swaps do NOT
  preserve the single-epoch coverage invariant — see TRANSITION_PLAN F1.

Exact resume + anti-corruption guards
-------------------------------------
The shuffle is a PURE function of the seed: `order = rng(seed+epoch).permutation(N)`.
Position state is `{epoch, doc_pos, leftover}`. To make resume *safe* (not just exact),
state_dict also carries a fingerprint of the environment the permutation depends on:
`{schema, N, table_hash, world_size, num_workers, numpy_version}`. On load:
  - foreign/old schema (e.g. PretokenizedShards `{epoch,shards_done}`) -> start FRESH
    (this is the intended mid-run swap; positional progress is not transferable);
  - our schema but ANY fingerprint mismatch (doc set changed, geometry changed, numpy
    bumped) -> RAISE rather than silently reshuffle into duplication/skip.

Yields `{'input_ids': LongTensor[seq_len], 'cu_seqlens': IntTensor[n_docs+1]}`.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import IterableDataset as TorchIterableDataset

try:
    from torchtitan.tools.logging import logger
except Exception:  # allow standalone use in the smoke without torchtitan on the path
    import logging
    logger = logging.getLogger("permuted_doc_shards")

STATE_SCHEMA = "permuted-doc-shards-v1"


# --------------------------------------------------------------------------------------
# Index reading + verification (also used standalone by the verify/balance smoke)
# --------------------------------------------------------------------------------------
def _iter_index_files(root: str):
    """Every index sidecar under `root`. dev uses `<hex>/index.jsonl`; dev2 uses
    `<name>.index.jsonl`. Glob both and de-dup."""
    got = set()
    for pat in ("**/index.jsonl", "**/*.index.jsonl"):
        for p in glob.glob(os.path.join(root, pat), recursive=True):
            got.add(os.path.abspath(p))
    return sorted(got)


def _bin_for_entry(index_path: str, entry: dict) -> str:
    """Resolve the .bin an index entry refers to, across the writer variants:
      - fleet `<hex>/index.jsonl`     -> entry has 'bin' (a filename in the same dir)
      - pretokenize.py                -> entry has 'shard' (int) -> shard_{:05d}.bin
      - dev2 `<name>.index.jsonl`     -> no 'bin'/'shard' -> sibling '<name>.bin'
    """
    d = os.path.dirname(index_path)
    if entry.get("bin"):
        return os.path.join(d, entry["bin"])
    if "shard" in entry and isinstance(entry["shard"], int):
        return os.path.join(d, f"shard_{entry['shard']:05d}.bin")
    base = os.path.basename(index_path)
    if base.endswith(".index.jsonl"):
        return os.path.join(d, base[: -len(".index.jsonl")] + ".bin")
    raise ValueError(f"cannot resolve .bin for entry in {index_path}: {entry}")


def build_doc_table(roots: List[str], strict: bool = True, count_dupe_names: bool = False):
    """Scan the index sidecars under all `roots` and return a compact global doc table.

    Returns (bin_paths, docs) where docs is a dict of aligned numpy arrays
    (bin_id:int32, offset:int64, length:int32, root_id:int8). Out-of-bounds and
    overlapping entries are the corruption modes; gaps/orphan-bins are the completeness
    modes. Under `strict`, OOB or overlap RAISES (they change the token stream); gaps and
    orphan bins are reported but tolerated (those tokens are simply not trained).

    `count_dupe_names` builds a set of all doc names to count cross-bin duplicates — it is
    the single largest transient allocation (~GBs), so it is OFF by default for login-node
    safety (per-bin overlap already catches intra-bin duplication regardless).
    """
    bin_index: Dict[str, int] = {}
    bin_paths: List[str] = []
    bin_ntokens: List[int] = []

    b_id, b_off, b_len, b_root = [], [], [], []
    per_bin_intervals: Dict[int, list] = {}
    n_dupe_names = 0
    seen_names = set() if count_dupe_names else None

    for ri, root in enumerate(roots):
        idx_files = _iter_index_files(root)
        if not idx_files:
            raise ValueError(f"PermutedDocShards: no index sidecars (*index.jsonl) under {root}")
        root_docs = 0
        for ipath in idx_files:
            with open(ipath, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    e = json.loads(line)
                    binp = os.path.abspath(_bin_for_entry(ipath, e))
                    if binp not in bin_index:
                        bin_index[binp] = len(bin_paths)
                        bin_paths.append(binp)
                        bin_ntokens.append(os.path.getsize(binp) // 4 if os.path.exists(binp) else -1)
                    bid = bin_index[binp]
                    off = int(e["offset"]); ln = int(e["length"])
                    b_id.append(bid); b_off.append(off); b_len.append(ln); b_root.append(ri)
                    per_bin_intervals.setdefault(bid, []).append((off, ln))
                    if seen_names is not None:
                        nm = e.get("doc")
                        if nm is not None:
                            if nm in seen_names:
                                n_dupe_names += 1
                            else:
                                seen_names.add(nm)
                    root_docs += 1
        logger.info(f"PermutedDocShards: {root_docs:,} docs indexed under {root}")

    # ---- verification: OOB + overlap (corruption) / gap + orphan bins (completeness) ----
    oob = 0
    total_indexed_bin_tok = 0     # size of bins that ARE referenced by the index
    covered_union = 0             # union of clamped intervals (true trained tokens)
    overlap_tok = 0               # tokens double-counted by overlapping intervals
    overlap_bins = 0
    missing_bin_ids = set(b for b in range(len(bin_paths)) if bin_ntokens[b] < 0)
    for bid, ivs in per_bin_intervals.items():
        nt = bin_ntokens[bid]
        if nt < 0:
            continue                                   # absent .bin -> docs dropped below
        total_indexed_bin_tok += nt
        ivs.sort()
        merged_end = 0
        has_overlap = False
        for off, ln in ivs:
            if off + ln > nt:
                oob += 1
            lo = max(off, 0)
            hi = min(off + ln, nt)
            if off < merged_end:
                has_overlap = True
                overlap_tok += min(off + ln, merged_end) - off
            if hi > merged_end:
                covered_union += hi - max(lo, merged_end)
                merged_end = hi
        if has_overlap:
            overlap_bins += 1

    # orphan bins: .bin files present under the roots that NO index entry references
    orphan_tok, n_orphan = 0, 0
    indexed_set = set(bin_paths)
    for root in roots:
        for p in glob.glob(os.path.join(root, "**", "*.bin"), recursive=True):
            ap = os.path.abspath(p)
            if ap not in indexed_set:
                n_orphan += 1
                orphan_tok += os.path.getsize(ap) // 4

    docs = dict(
        bin_id=np.asarray(b_id, dtype=np.int32),
        offset=np.asarray(b_off, dtype=np.int64),
        length=np.asarray(b_len, dtype=np.int32),
        root_id=np.asarray(b_root, dtype=np.int8),
    )
    nt_doc = np.asarray(bin_ntokens, dtype=np.int64)[docs["bin_id"]]

    # docs whose .bin is ABSENT on disk -> always dropped (parity with the old loader,
    # which globbed only present *.bin). Reported loudly; their tokens count as untrained.
    miss_mask = nt_doc < 0
    miss_tok = int(docs["length"][miss_mask].sum()) if miss_mask.any() else 0
    if miss_mask.any():
        egs = [os.path.basename(bin_paths[b]) for b in sorted(missing_bin_ids)[:8]]
        logger.warning(
            f"PermutedDocShards: {len(missing_bin_ids)} referenced .bin(s) ABSENT on disk -> "
            f"dropping {int(miss_mask.sum()):,} docs / ~{miss_tok:,} tok (untrained). e.g. {egs}"
        )
    # OOB rows (present bin, read would truncate) -> raise under strict, else drop
    oob_mask = (~miss_mask) & (
        (docs["offset"] < 0) | (docs["offset"] + docs["length"].astype(np.int64) > nt_doc)
    )
    drop = miss_mask | (oob_mask if not strict else np.zeros_like(miss_mask))
    if drop.any():
        for k in docs:
            docs[k] = docs[k][~drop]

    gap_tok = (total_indexed_bin_tok - covered_union) + orphan_tok + miss_tok
    N = len(docs["bin_id"])
    stats = dict(
        n_docs=int(N), n_present_bins=len(bin_paths) - len(missing_bin_ids),
        n_missing_bins=len(missing_bin_ids), missing_tok=int(miss_tok),
        trained_tok=int(covered_union), gap_tok=int(gap_tok),
        untrained_pct=100.0 * gap_tok / max(1, covered_union + gap_tok),
        overlap_tok=int(overlap_tok), overlap_bins=int(overlap_bins),
        orphan_bins=int(n_orphan), orphan_tok=int(orphan_tok), oob_docs=int(oob),
    )
    logger.info(
        f"PermutedDocShards: {N:,} docs / {stats['n_present_bins']} present bins "
        f"({stats['n_missing_bins']} missing); trained(union)={covered_union:,} tok, "
        f"gap={gap_tok:,} tok ({stats['untrained_pct']:.3f}% untrained), "
        f"overlap={overlap_tok:,} tok in {overlap_bins} bins, orphan_bins={n_orphan}, "
        f"dupe_doc_names={n_dupe_names if seen_names is not None else 'off'}, oob_docs={oob}"
    )
    if strict and (oob or overlap_bins):
        raise ValueError(
            f"PermutedDocShards: index has {oob} out-of-bounds and {overlap_bins} overlapping bins — "
            f"these change the token stream (truncated/duplicated docs). Refusing to train "
            f"(pass strict=False to drop OOB rows; overlaps must be resolved upstream)."
        )
    return bin_paths, docs, stats


def _table_fingerprint(bin_paths: List[str], docs: dict) -> str:
    """Stable hash of the exact doc set the permutation indexes into. Any change (a
    re-pulled sidecar, a late shard, a rewritten index) flips this -> resume refuses."""
    h = hashlib.blake2b(digest_size=16)
    h.update(str(len(docs["bin_id"])).encode())
    for k in ("bin_id", "offset", "length"):
        h.update(np.ascontiguousarray(docs[k]).tobytes())
    return h.hexdigest()


class _MmapLRU:
    """Small MRU-on-hit cache of open uint32 memmaps keyed by bin_id."""

    def __init__(self, bin_paths: List[str], cap: int = 256):
        self.bin_paths = bin_paths
        self.cap = cap
        self._m: "dict[int, np.memmap]" = {}
        self._order: List[int] = []
        self.bad: set = set()             # bins that repeatedly failed to read -> skip fast

    def evict(self, bid: int):
        """Drop a (possibly stale) handle so a transient-fault bin is re-opened next try."""
        self._m.pop(bid, None)
        try:
            self._order.remove(bid)
        except ValueError:
            pass

    def get(self, bid: int) -> np.memmap:
        m = self._m.get(bid)
        if m is not None:
            try:                              # move-to-MRU so hot bins survive eviction
                self._order.remove(bid)
            except ValueError:
                pass
            self._order.append(bid)
            return m
        m = np.memmap(self.bin_paths[bid], dtype=np.uint32, mode="r")
        self._m[bid] = m
        self._order.append(bid)
        if len(self._order) > self.cap:
            ev = self._order.pop(0)
            self._m.pop(ev, None)
        return m


class PermutedDocShards(TorchIterableDataset):
    def __init__(
        self,
        roots: List[str],
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        probs: Optional[List[float]] = None,   # accepted for parity; IGNORED (see below)
        eot_id: int = 0,
        bos_id: Optional[int] = None,          # accepted for parity; NOT prepended
        seed: int = 42,
        strict_index: bool = True,
        mmap_cache: int = 256,
        max_bad_bins: int = 16,                # > this many UNREADABLE bins => systematic FS failure -> raise
        _prebuilt: Optional[tuple] = None,     # (bin_paths, docs, stats) to skip the index scan
    ):
        self.roots = list(roots)
        self.seq_len = int(seq_len)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.eot_id = int(eot_id)
        self.seed = int(seed)
        self.strict_index = strict_index
        self.mmap_cache = mmap_cache
        self.max_bad_bins = int(max_bad_bins)
        if probs is not None and len(set([round(p, 6) for p in probs])) > 1:
            # A single-epoch doc permutation covers every doc once at its NATURAL volume
            # share, so per-root weights cannot be honoured without over/under-sampling.
            logger.warning(
                "PermutedDocShards: non-uniform `probs` ignored — one-epoch permutation "
                "uses each doc exactly once (natural datamix). Unset DATA_PROBS to silence."
            )

        if _prebuilt is not None:
            self.bin_paths, self.docs, self.stats = _prebuilt
        else:
            self.bin_paths, self.docs, self.stats = build_doc_table(self.roots, strict=strict_index)
        self.N = len(self.docs["bin_id"])
        if self.N == 0:
            raise ValueError("PermutedDocShards: doc table is empty")
        self.fingerprint = _table_fingerprint(self.bin_paths, self.docs)

        self._epoch = 0
        self._resume_doc_pos = 0
        self._resume_leftover = np.empty(0, dtype=np.int64)
        self._resume_nworkers = None           # checked in __iter__ once worker_info is known
        # live counters mirrored into state_dict()
        self._cur_epoch = 0
        self._cur_doc_pos = 0
        self._cur_leftover = np.empty(0, dtype=np.int64)
        self._cur_nworkers = 1

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def _read_doc(self, mm_lru: _MmapLRU, i: int):
        """Read one doc, surviving TRANSIENT Lustre faults (EPERM/EIO on scratch are a known
        Leonardo issue that otherwise kills a rank -> NCCL timeout -> whole-run crash + a costly
        re-queue). Retries with backoff; after repeated failure marks the bin bad and returns
        None (the caller skips it). Returns np.int64[length], or None to skip."""
        bid = int(self.docs["bin_id"][i])
        off = int(self.docs["offset"][i])
        ln = int(self.docs["length"][i])
        if bid in mm_lru.bad:                       # already-failed bin -> skip without stalling
            return None
        for attempt in range(6):                    # ~ 1+2+4+8+16s of backoff before giving up
            try:
                mm = mm_lru.get(bid)
                out = np.asarray(mm[off : off + ln], dtype=np.int64)
                if out.shape[0] != ln:              # short read (OOB or truncated mid-fault)
                    raise OSError(f"short read: got {out.shape[0]} of {ln} tok at {off}")
                return out
            except OSError as e:                    # PermissionError/IOError are subclasses
                mm_lru.evict(bid)                   # drop the stale handle so we re-open
                if attempt == 5:
                    mm_lru.bad.add(bid)
                    logger.warning(
                        f"PermutedDocShards: {self.bin_paths[bid]} unreadable after 6 tries "
                        f"({type(e).__name__}: {e}); SKIPPING its docs to keep the run alive "
                        f"({len(mm_lru.bad)} bad bin(s) so far)."
                    )
                    if len(mm_lru.bad) > self.max_bad_bins:
                        # A few isolated bad shards -> skip and carry on. MANY -> the scratch
                        # filesystem is failing systematically; skipping would silently drop a
                        # large slice of the corpus (and if ALL bins fail, __iter__ would spin
                        # forever yielding nothing -> a silent hang, worse than a crash). Fail loud.
                        raise RuntimeError(
                            f"PermutedDocShards: {len(mm_lru.bad)} distinct bins unreadable "
                            f"(> max_bad_bins={self.max_bad_bins}) — systematic filesystem failure, "
                            f"not isolated blips. Failing loudly instead of skipping a large "
                            f"fraction of the corpus."
                        )
                    return None
                time.sleep(min(2 ** attempt, 20))

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        nworkers = info.num_workers if info is not None else 1
        if self._resume_nworkers is not None and self._resume_nworkers != nworkers:
            raise ValueError(
                f"PermutedDocShards: resume requires num_workers={self._resume_nworkers}, "
                f"got {nworkers} — doc partition would differ, causing silent dup/skip."
            )
        self._cur_nworkers = nworkers
        mm_lru = _MmapLRU(self.bin_paths, cap=self.mmap_cache)

        epoch = self._epoch
        doc_pos = self._resume_doc_pos
        leftover = np.asarray(self._resume_leftover, dtype=np.int64)
        self._resume_doc_pos = 0
        self._resume_leftover = np.empty(0, dtype=np.int64)

        while True:                                        # infinite: loop epochs
            self._cur_epoch = epoch
            perm = np.random.default_rng(self.seed + epoch).permutation(self.N)
            my = perm[self.rank :: self.world_size]         # disjoint per DP rank
            my = my[wid::nworkers]                          # disjoint per worker

            buf = leftover if leftover.size else np.empty(0, dtype=np.int64)
            leftover = np.empty(0, dtype=np.int64)          # only applies to the resumed epoch
            j = doc_pos
            doc_pos = 0                                     # only the resumed epoch starts mid-way
            while j < len(my):
                d = self._read_doc(mm_lru, int(my[j]))
                j += 1
                if d is None:                        # transient-fault / bad bin -> skip this doc
                    continue
                buf = np.concatenate([buf, d]) if buf.size else d
                while buf.size >= self.seq_len:
                    chunk = buf[: self.seq_len]
                    buf = buf[self.seq_len :]
                    # publish resume point BEFORE yielding: docs [0..j) consumed, buf = tail
                    self._cur_doc_pos = j
                    self._cur_leftover = buf
                    ends = (np.flatnonzero(chunk == self.eot_id) + 1).tolist()
                    if not ends or ends[-1] != self.seq_len:
                        ends.append(self.seq_len)
                    yield {
                        "input_ids": torch.from_numpy(chunk.copy()),
                        "cu_seqlens": torch.tensor([0] + ends, dtype=torch.int32),
                    }
            epoch += 1                                       # drop <seq_len remainder (parity)
            buf = np.empty(0, dtype=np.int64)

    def state_dict(self):
        return {
            "schema": STATE_SCHEMA,
            "epoch": int(self._cur_epoch),
            "doc_pos": int(self._cur_doc_pos),
            "leftover": np.asarray(self._cur_leftover, dtype=np.int64).copy(),
            "N": int(self.N),
            "table_hash": self.fingerprint,
            "world_size": int(self.world_size),
            "num_workers": int(self._cur_nworkers),
            "numpy_version": np.__version__,
        }

    def load_state_dict(self, state_dict):
        # A foreign/old-schema state (e.g. PretokenizedShards {epoch,shards_done}) means
        # this is a mid-run SWAP: positional progress isn't transferable -> start fresh.
        if not isinstance(state_dict, dict) or state_dict.get("schema") != STATE_SCHEMA:
            logger.warning(
                "PermutedDocShards: no matching loader state (mid-run swap or fresh run) "
                "-> starting a fresh seeded permutation from doc_pos=0."
            )
            self._epoch, self._resume_doc_pos = 0, 0
            self._resume_leftover = np.empty(0, dtype=np.int64)
            self._resume_nworkers = None
            return
        # Our schema: refuse to resume into a DIFFERENT world -> silent dup/skip guard.
        mism = []
        if int(state_dict.get("N", -1)) != self.N:
            mism.append(f"N {state_dict.get('N')}!={self.N}")
        if state_dict.get("table_hash") != self.fingerprint:
            mism.append("doc-table fingerprint changed")
        if int(state_dict.get("world_size", -1)) != self.world_size:
            mism.append(f"world_size {state_dict.get('world_size')}!={self.world_size}")
        if state_dict.get("numpy_version") != np.__version__:
            mism.append(f"numpy {state_dict.get('numpy_version')}!={np.__version__} (RNG stream)")
        if mism:
            raise ValueError(
                "PermutedDocShards: refusing to resume — the permutation depends on state "
                f"that changed since the checkpoint: {'; '.join(mism)}. Resuming anyway would "
                "silently duplicate/skip data. Restore the exact corpus/geometry/numpy, or "
                "start a fresh run."
            )
        self._epoch = int(state_dict.get("epoch", 0))
        self._resume_doc_pos = int(state_dict.get("doc_pos", 0))
        lo = state_dict.get("leftover", None)
        self._resume_leftover = np.asarray(lo, dtype=np.int64) if lo is not None else np.empty(0, dtype=np.int64)
        self._resume_nworkers = int(state_dict.get("num_workers")) if state_dict.get("num_workers") else None
