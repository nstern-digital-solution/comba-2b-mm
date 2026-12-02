"""Fast, concurrent, shardable pretokenizer.

Decouples network I/O (concurrent) from GPU compute (batched):

  [I/O thread pool]                         [GPU loop, main thread]
   per doc, in parallel:                     pull ready docs in micro-batches:
    - GET text, BPE-tokenize (cheap)          - batch ALL images (standalone +
    - resolve+GET each media (speculative       video frames) by shape -> one
      GETs by modality, ~1 round-trip)          VAE encode per sub-batch
    - DECODE on CPU: image->preprocess,        - encode audio windows
      audio->ffmpeg pcm, video->frames+pcm     - assemble each doc IN ORDER,
   push ready jobs to a bounded queue           write its uint32 shard

Multi-GPU = data-parallel: run one process per GPU, each owning a slice of the
doc keyspace by the 2-hex prefix:
    CUDA_VISIBLE_DEVICES=0 python pretokenize_fast.py --shard 0 --num-shards 8 ...
    CUDA_VISIBLE_DEVICES=1 python pretokenize_fast.py --shard 1 --num-shards 8 ...
No inter-process coordination; linear scaling. Resumable: skips doc keys already
in this shard's index.

Creds from .env via mmcodec.s3util (run in eu-central for real throughput).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]

from mmcodec import (MMSpec, UnifiedCodec, TextCodec, ImageCodec, AudioCodec,
                     VideoInterleaver, VideoConfig, preprocess)
from mmcodec import document as docm
from mmcodec.s3util import client as s3_client, BUCKET, PREFIX

EOT = 0
# candidate extensions per modality, most-common first (speculative GET order).
# webm is in both audio and video -- the marker's modality disambiguates.
# NOTE: .avif decode needs `pip install pillow-avif-plugin`, else it counts as bad_media.
EXTS = {"image": [".jpg", ".png", ".webp", ".jpeg", ".avif", ".gif", ".bmp", ".tiff"],
        "audio": [".mp3", ".ogg", ".m4a", ".wav", ".aac", ".flac", ".webm"],
        "video": [".mp4", ".webm", ".mov", ".mkv", ".avi", ".ogv", ".m4v", ".3gp"]}


class Slot:
    __slots__ = ("codes",)

    def __init__(self):
        self.codes = None


def rng_for(key, pos):
    """Deterministic per-(doc, position) rng -> reproducible level/fps sampling
    regardless of fetch order."""
    return np.random.default_rng(zlib.crc32(f"{key}:{pos}".encode()))


def pcm_from_bytes(body, sr):
    """Any audio/video bytes -> (1, samples) mono float @ sr, via ffmpeg stdin."""
    import torch
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1",
                          "-ar", str(sr), "-f", "f32le", "-"],
                         input=body, capture_output=True).stdout
    return torch.from_numpy(np.frombuffer(raw, np.float32).copy()).view(1, -1)


class ShardWriter:
    def __init__(self, out, shard, shard_tokens):
        self.out, self.shard, self.shard_tokens = out, shard, shard_tokens
        os.makedirs(out, exist_ok=True)
        self.idx = open(os.path.join(out, f"index_{shard:02d}.jsonl"), "a", encoding="utf-8")
        self.seq, self.fh, self.offset = -1, None, 0
        self._roll()

    def _roll(self):
        if self.fh:
            self.fh.close()
        self.seq += 1
        self.offset = 0
        self.fh = open(os.path.join(self.out, f"shard_{self.shard:02d}_{self.seq:05d}.bin"), "wb")

    def write(self, name, ids):
        if self.offset and self.offset + len(ids) > self.shard_tokens:
            self._roll()
        self.fh.write(ids.astype(np.uint32, copy=False).tobytes())
        self.idx.write(json.dumps({"doc": name, "shard": self.shard, "seq": self.seq,
                                   "offset": self.offset, "length": int(len(ids))}) + "\n")
        self.idx.flush()
        self.offset += len(ids)

    def close(self):
        self.fh.close(); self.idx.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/tok", help="local scratch (also output dir in non-fleet mode)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--fleet", action="store_true",
                    help="spot-fleet mode: claim 2-hex prefixes via S3, store results to --tokens-prefix, resumable")
    ap.add_argument("--tokens-prefix", default="dev/tokens", help="S3 prefix for fleet output + coordination")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--quality-levels", default="quality_levels.json")
    ap.add_argument("--image-ckpt", default=None)
    ap.add_argument("--vae-dir", default=None, help="local FLUX.2 VAE dir (skip HF)")
    ap.add_argument("--wavtokenizer-repo", default=None)
    ap.add_argument("--audio-config", default=None)
    ap.add_argument("--audio-ckpt", default=None)
    ap.add_argument("--io-workers", type=int, default=32, help="concurrent download/decode threads (0=auto from CPUs)")
    ap.add_argument("--queue", type=int, default=256, help="max ready docs in flight (backpressure)")
    ap.add_argument("--batch-docs", type=int, default=24, help="docs per GPU flush")
    ap.add_argument("--gpu-batch", type=int, default=64, help="max images per VAE encode call (0=auto from VRAM)")
    ap.add_argument("--shard-tokens", type=int, default=100_000_000)
    ap.add_argument("--video-frame-size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    # auto-size to THIS machine when 0 is passed: bigger VRAM -> bigger GPU batch; more CPUs -> more IO
    # threads (divided by the GPU-processes sharing this node so N workers don't oversubscribe CPU/NIC).
    import multiprocessing
    if args.gpu_batch <= 0:
        try:
            import torch
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 8
        except Exception:
            vram_gb = 8
        args.gpu_batch = int(max(8, min(40, vram_gb * 1.3)))        # gentle: job is I/O-bound, so a big
                                                                    # batch barely helps but risks VRAM (a
                                                                    # 12GB card OOM'd at 38) -> stay safe
    if args.io_workers <= 0:
        ng = max(int(os.environ.get("FLEET_NGPU", "1") or 1), 1)
        args.io_workers = int(max(8, min(64, (multiprocessing.cpu_count() or 8) * 4 // ng)))
    print(f"auto-config: gpu_batch={args.gpu_batch} io_workers={args.io_workers} "
          f"(FLEET_NGPU={os.environ.get('FLEET_NGPU','1')})", flush=True)

    spec = (MMSpec.from_calibration(args.quality_levels)
            if os.path.exists(args.quality_levels) else MMSpec())
    text_codec = TextCodec(args.tokenizer)
    image_codec = ImageCodec.from_pretrained(args.image_ckpt, vae_id=args.vae_dir)
    audio_codec = video_il = None
    if args.audio_ckpt:
        if args.wavtokenizer_repo:
            sys.path.insert(0, args.wavtokenizer_repo)
        audio_codec = AudioCodec.from_pretrained(args.audio_config, args.audio_ckpt)
        video_il = VideoInterleaver(image_codec, audio_codec, VideoConfig(frame_size=args.video_frame_size))
    codec = UnifiedCodec(spec, text=text_codec, image=image_codec, audio=audio_codec, video=video_il)
    image_codec.free_decoder()                           # encode-only: drop decoder weights
    if audio_codec is not None:
        audio_codec.free_decoder()
    n_lev, n_fps = len(spec.image_levels), len(spec.fps_options)
    sr = audio_codec.config.sample_rate if audio_codec else 24000
    dev = image_codec.tok.device

    s3 = s3_client()

    # ----- fetch + CPU-decode (runs in I/O threads) -----
    def fetch_media(sha, modality):
        for ext in EXTS[modality]:
            try:
                key = f"{PREFIX}/media/{sha[:2]}/{sha}{ext}"
                return s3.get_object(Bucket=BUCKET, Key=key)["Body"].read(), ext
            except Exception:
                continue
        return None, None

    def fetch_job(key):
        text = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode("utf-8", "replace")
        parts = []
        for pos, (kind, payload) in enumerate(docm.segments(text)):
            if kind == "text":
                parts.append(("text", text_codec.encode(payload)))
                continue
            if (kind == "audio" and audio_codec is None) or (kind == "video" and video_il is None):
                parts.append(("skip", "nocodec")); continue
            body, ext = fetch_media(payload, kind)
            if body is None:
                parts.append(("skip", "missing")); continue
            try:
                r = rng_for(key, pos)
                if kind == "image":
                    x, res = preprocess.load(body)
                    parts.append(("image", x, res, int(r.integers(n_lev))))
                elif kind == "audio":
                    parts.append(("audio", pcm_from_bytes(body, sr)))
                elif kind == "video":
                    fl, fi = int(r.integers(n_lev)), int(r.integers(n_fps))
                    # keep the raw bytes (~MBs) + audio; frames are STREAMED in the GPU
                    # stage so a long video never sits in RAM as decoded tensors.
                    parts.append(("video", body, pcm_from_bytes(body, sr), fl, fi))
            except Exception:
                parts.append(("skip", "bad"))
        return {"key": key, "parts": parts}

    # ----- GPU: batch-encode all images by shape, then audio -----
    def encode_images(tasks):
        import torch
        groups = defaultdict(list)
        for x, slot in tasks:
            groups[tuple(x.shape[-2:])].append((x, slot))
        base = 512 * 512                                 # --gpu-batch is the 512^2 size
        for (h, w), items in groups.items():
            bs = max(1, int(args.gpu_batch * base / (h * w)))   # scale by res -> constant peak
            for i in range(0, len(items), bs):
                chunk = items[i:i + bs]
                out = image_codec.encode_batch(torch.cat([x for x, _ in chunk]).to(dev)).cpu().tolist()
                for (_, slot), c in zip(chunk, out):
                    slot.codes = c

    def encode_video_stream(vbytes, fl, fi, audio_codes):
        """Stream frames from the raw bytes and encode in bounded chunks so RAM
        stays flat for ANY video length; slice the full-track audio codes per
        frame -> the finished video block."""
        import torch
        fps, fk = spec.fps_value(fi), spec.k_for_level(fl)
        frame_codes, buf = [], []

        def drain():
            if buf:
                frame_codes.extend(image_codec.encode_batch(torch.cat(buf).to(dev)).cpu().tolist())
                buf.clear()

        for x in video_il.iter_frames(vbytes, fps):
            buf.append(x)
            if len(buf) >= args.gpu_batch:
                drain()
        drain()
        n, T = len(frame_codes), len(audio_codes)
        chunks = [(frame_codes[i][:fk], audio_codes[round(i * T / n):round((i + 1) * T / n)])
                  for i in range(n)]
        return codec.video_block(chunks, fl, fi)

    def flush(jobs, stats, writer):
        img_tasks, aud_tasks, plans, video_parts = [], [], [], []
        for job in jobs:
            plan = []
            for part in job["parts"]:
                k = part[0]
                if k == "text":
                    plan.append(("text", part[1]))
                elif k == "image":
                    _, x, res, lvl = part
                    s = Slot(); img_tasks.append((x, s)); plan.append(("image", s, res, lvl))
                    stats["images"] += 1
                elif k == "audio":
                    s = Slot(); aud_tasks.append((part[1], s)); plan.append(("audio", s))
                    stats["audio"] += 1
                elif k == "video":
                    _, vbytes, full_audio, fl, fi = part
                    a_s = Slot(); aud_tasks.append((full_audio, a_s))   # full-track audio (B=1)
                    ph = ["video", None]                               # block filled after streaming
                    plan.append(ph); video_parts.append((ph, vbytes, a_s, fl, fi))
                    stats["video"] += 1
                elif k == "skip":
                    stats["missing" if part[1] in ("missing", "nocodec") else "bad_media"] += 1
            plans.append((job["key"], plan))

        encode_images(img_tasks)
        for wav, slot in aud_tasks:                          # each is batch=1 (LSTM-safe)
            try:
                slot.codes = audio_codec.encode(wav)
            except Exception:
                slot.codes = []                              # silent / too-short / no audio track
        for ph, vbytes, a_s, fl, fi in video_parts:          # stream frames (bounded RAM)
            try:
                ph[1] = encode_video_stream(vbytes, fl, fi, a_s.codes)
            except Exception:
                ph[1] = codec.video_block([], fl, fi)        # undecodable video -> empty block

        for key, plan in plans:
            blocks = []
            for e in plan:
                if e[0] == "text":
                    blocks.append(codec.text_block(e[1]))
                elif e[0] == "image":
                    blocks.append(codec.image_block(e[1].codes, e[3], e[2]))
                elif e[0] == "audio":
                    blocks.append(codec.audio_block(e[1].codes))
                elif e[0] == "video":
                    blocks.append(e[1])                      # prebuilt streamed block
            blocks.append([EOT])
            ids = codec.assemble(blocks)
            writer.write(key.rsplit("/", 1)[-1][:64], ids)
            stats["docs"] += 1
            stats["tokens"] += len(ids)
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                      # keep reserved pool from ballooning

    def list_prefix_keys(prefixes):
        """Yield doc keys under the given 2-hex prefixes (00..ff as ints)."""
        pg = s3.get_paginator("list_objects_v2")
        for hi in prefixes:
            for page in pg.paginate(Bucket=BUCKET, Prefix=f"{PREFIX}/docs/{hi:02x}/"):
                for o in page.get("Contents", []):
                    yield o["Key"]

    def run_one(key_iter, writer, done, label, on_doc=None):
        """Process a stream of doc keys through the pipeline into `writer`, skipping
        `done`. `on_doc(stats)` is called after each flush (fleet uses it to refresh
        its S3 claim heartbeat). Returns stats."""
        ready_q = queue.Queue()
        sem = threading.Semaphore(args.queue)
        total, done_sub = [0], threading.Event()

        def _task(key):
            try:
                ready_q.put(fetch_job(key))
            except Exception:
                ready_q.put({"key": key, "parts": []})

        trunc = [False]

        def producer(ex):
            n = 0
            for key in key_iter:
                if args.limit and n >= args.limit:
                    trunc[0] = True                       # stopped early -> prefix NOT exhausted
                    break
                if key.rsplit("/", 1)[-1][:64] in done:
                    continue
                sem.acquire()
                ex.submit(_task, key)
                n += 1
            total[0] = n; done_sub.set()

        ex = ThreadPoolExecutor(max_workers=args.io_workers)
        threading.Thread(target=producer, args=(ex,), daemon=True).start()
        stats = {"docs": 0, "tokens": 0, "images": 0, "audio": 0, "video": 0,
                 "missing": 0, "bad_media": 0}
        t0 = time.time()
        buf, consumed = [], 0
        while not (done_sub.is_set() and consumed >= total[0]):
            try:
                job = ready_q.get(timeout=1.0)
            except queue.Empty:
                if buf:
                    flush(buf, stats, writer); buf = []
                if on_doc:
                    on_doc(stats)
                continue
            consumed += 1; sem.release(); buf.append(job)
            if len(buf) >= args.batch_docs:
                flush(buf, stats, writer); buf = []
                if on_doc:
                    on_doc(stats)
                if stats["docs"] % 100 < args.batch_docs:
                    el = time.time() - t0
                    print(f"[{label}] {stats['docs']} docs | {stats['tokens']/1e6:.2f}M tok "
                          f"| img {stats['images']} aud {stats['audio']} vid {stats['video']} "
                          f"bad {stats['bad_media']} | {stats['docs']/el:.1f} doc/s", flush=True)
        if buf:
            flush(buf, stats, writer)
        ex.shutdown(wait=False)
        writer.close()
        stats["seconds"] = round(time.time() - t0, 1)
        stats["truncated"] = trunc[0]                      # fleet uses this to NOT mark done
        return stats

    if args.fleet:
        import importlib.util as _ilu                       # _here was stripped from sys.path
        _spec = _ilu.spec_from_file_location("fleet", os.path.join(_here, "fleet.py"))
        _fleet = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_fleet)
        _fleet.fleet_loop(s3, BUCKET, args.tokens_prefix, args, run_one, list_prefix_keys)
    else:
        writer = ShardWriter(args.out, args.shard, args.shard_tokens)
        done = set()
        idxp = os.path.join(args.out, f"index_{args.shard:02d}.jsonl")
        if os.path.exists(idxp):
            for line in open(idxp, encoding="utf-8"):
                if line.strip():
                    done.add(json.loads(line)["doc"])
            print(f"resume: {len(done)} docs already done in shard {args.shard}", flush=True)
        keys = list_prefix_keys([hi for hi in range(256) if hi % args.num_shards == args.shard])
        stats = run_one(keys, writer, done, f"shard {args.shard}")
        print(f"[shard {args.shard}] DONE: {stats}", flush=True)


if __name__ == "__main__":
    main()
