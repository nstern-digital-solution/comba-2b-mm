"""Pretokenize the S3 web corpus into flat uint32 token shards for training.

Pipeline (see the data spec):
  1. paginate s3://$S3_BUCKET/dev/docs/  (optional --since snapshot cutoff)
  2. fetch each .txt, parse inline [IMG/AUDIO/VIDEO:sha] markers -> segments
  3. resolve media sha -> key via a {sha: ext} map built once over dev/media/
  4. encode media; cache the FULL 1024-code image encode by sha (heavy reuse),
     then tail-drop to a UNIFORM-random quality level per occurrence
  5. assemble text + media into one uint32 stream per doc, append <|endoftext|>
  6. write rolling .bin shards + index.jsonl + meta.json

Credentials: export from your S3 credentials BEFORE running --
    export AWS_ACCESS_KEY_ID=$S3_ACCESS_KEY AWS_SECRET_ACCESS_KEY=$S3_SECRET_KEY
boto3 reads them from the environment; nothing is hard-coded here.
Run in the same region as your bucket for cheap reads.

    python pretokenize.py --out tokens/ --quality-levels quality_levels.json \
        --map media_map.json --shard-tokens 100000000 --seed 0

Audio/video need their codecs wired (audio.py TODOs, video reader); until then
run with --skip-unsupported to tokenize the text+image subset.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

# Drop repo root from sys.path so ./flux2_tokenizer/ can't shadow the installed pkg.
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]

from mmcodec import (MMSpec, UnifiedCodec, TextCodec, ImageCodec, AudioCodec,
                     VideoInterleaver, VideoConfig)
from mmcodec import document as doc
from mmcodec import preprocess
from mmcodec.s3util import client as s3_client, BUCKET, PREFIX

EOT = 0                                  # <|endoftext|> doc separator


# --------------------------------------------------------------- media map
def build_media_map(s3, out_path: str) -> dict:
    """{sha: ext} over dev/media/. Built once; cached to disk for re-runs."""
    if os.path.exists(out_path):
        return json.load(open(out_path))
    m, n = {}, 0
    for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=BUCKET, Prefix=f"{PREFIX}/media/"):
        for o in page.get("Contents", []):
            base = o["Key"].rsplit("/", 1)[-1]
            sha, _, ext = base.partition(".")
            if len(sha) == 64 and ext:
                m[sha] = ext
            n += 1
            if n % 500_000 == 0:
                print(f"  media map: {n} objects, {len(m)} sha", flush=True)
    json.dump(m, open(out_path, "w"))
    print(f"media map: {len(m)} sha -> {out_path}")
    return m


def media_key(sha, ext):
    return f"{PREFIX}/media/{sha[:2]}/{sha}.{ext}"


# --------------------------------------------------------------- shard io
class ShardWriter:
    def __init__(self, out: Path, shard_tokens: int, dtype):
        self.out, self.shard_tokens, self.dtype = out, shard_tokens, dtype
        out.mkdir(parents=True, exist_ok=True)
        self.idx = io.open(out / "index.jsonl", "w", encoding="utf-8")
        self.shard_id, self.fh, self.offset = -1, None, 0
        self._roll()

    def _roll(self):
        if self.fh:
            self.fh.close()
        self.shard_id += 1
        self.offset = 0
        self.fh = open(self.out / f"shard_{self.shard_id:05d}.bin", "wb")

    def write(self, name, ids):
        if self.offset and self.offset + len(ids) > self.shard_tokens:
            self._roll()
        self.fh.write(ids.astype(self.dtype, copy=False).tobytes())
        self.idx.write(json.dumps({"doc": name, "shard": self.shard_id,
                                   "offset": self.offset, "length": int(len(ids))}) + "\n")
        self.offset += len(ids)

    def close(self):
        self.fh.close()
        self.idx.close()


class LRU(OrderedDict):
    """sha -> full image codes (uint16). Bounds memory under heavy reuse."""
    def __init__(self, cap):
        super().__init__()
        self.cap = cap

    def put(self, k, v):
        self[k] = v
        self.move_to_end(k)
        if len(self) > self.cap:
            self.popitem(last=False)


# --------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--quality-levels", default="quality_levels.json")
    ap.add_argument("--image-ckpt", default=None)
    ap.add_argument("--wavtokenizer-repo", default=None, help="path to cloned WavTokenizer repo (for audio)")
    ap.add_argument("--audio-config", default=None, help="WavTokenizer config yaml")
    ap.add_argument("--audio-ckpt", default=None, help="WavTokenizer checkpoint")
    ap.add_argument("--video-frame-size", type=int, default=256)
    ap.add_argument("--map", default="media_map.json", help="{sha:ext} cache path")
    ap.add_argument("--map-mode", choices=["full", "per-sha"], default="full",
                    help="full = one pass over dev/media/; per-sha = lazy list per sha (smoke tests)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--shard-tokens", type=int, default=100_000_000)
    ap.add_argument("--cache-size", type=int, default=200_000, help="LRU image-code entries")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--since", default=None, help="ISO date; only docs with LastModified <= it")
    ap.add_argument("--skip-unsupported", action="store_true",
                    help="skip audio/video markers instead of erroring")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    spec = (MMSpec.from_calibration(args.quality_levels)
            if os.path.exists(args.quality_levels) else MMSpec())
    text_codec = TextCodec(args.tokenizer)
    image_codec = ImageCodec.from_pretrained(args.image_ckpt, device=args.device)
    audio_codec = None
    if args.audio_ckpt:
        if args.wavtokenizer_repo:
            sys.path.insert(0, args.wavtokenizer_repo)       # make decoder/encoder importable
        audio_codec = AudioCodec.from_pretrained(args.audio_config, args.audio_ckpt, device=args.device)
        print(f"audio: WavTokenizer loaded ({audio_codec.config.token_rate:g} tok/s)", flush=True)
    video_il = (VideoInterleaver(image_codec, audio_codec, VideoConfig(frame_size=args.video_frame_size))
                if audio_codec is not None else None)        # video needs both image + audio
    codec = UnifiedCodec(spec, text=text_codec, image=image_codec, audio=audio_codec, video=video_il)
    rng = np.random.default_rng(args.seed)
    n_levels = len(spec.image_levels)
    n_fps = len(spec.fps_options)

    s3 = s3_client()
    media = build_media_map(s3, args.map) if args.map_mode == "full" else {}
    cache = LRU(args.cache_size)

    def resolve_ext(sha):
        """sha -> extension. Full mode reads the prebuilt map; per-sha mode lists
        S3 once per new sha (cached). Returns None if the media object is missing."""
        if sha in media:
            return media[sha]
        if args.map_mode == "per-sha":
            r = s3.list_objects_v2(Bucket=BUCKET, Prefix=f"{PREFIX}/media/{sha[:2]}/{sha}.", MaxKeys=1)
            c = r.get("Contents")
            media[sha] = c[0]["Key"].rsplit(".", 1)[-1] if c else None
            return media[sha]
        return None

    out = Path(args.out)
    writer = ShardWriter(out, args.shard_tokens, spec.dtype)

    since = None
    if args.since:
        from datetime import datetime, timezone
        since = datetime.fromisoformat(args.since).replace(tzinfo=timezone.utc)

    stats = {"docs": 0, "tokens": 0, "images": 0, "audio": 0, "video": 0,
             "missing": 0, "bad_media": 0, "skipped": 0}
    t0 = time.time()

    def get_video_chunks(sha, frame_level, fps_index):
        """Decode+tokenize a video to [(frame_codes, audio_codes)]. Not cached
        (videos are rare and the sampled level/fps vary per occurrence)."""
        ext = resolve_ext(sha)
        if ext is None:
            return None
        import tempfile
        try:
            body = s3.get_object(Bucket=BUCKET, Key=media_key(sha, ext))["Body"].read()
            with tempfile.NamedTemporaryFile(suffix="." + ext, delete=False) as tf:
                tf.write(body); tmp = tf.name
            try:                                          # full video, no length cap
                return video_il.encode_chunks(
                    video_il.iter_chunks(tmp, fps=spec.fps_value(fps_index)),
                    frame_k=spec.k_for_level(frame_level))
            finally:
                os.unlink(tmp)
        except Exception:                                 # corrupt / unsupported video
            stats["bad_media"] += 1
            return None

    def get_audio_codes(sha):
        """local WavTokenizer code ids for an audio sha, cached. Writes the bytes
        to a temp file (torchaudio decodes by path most reliably)."""
        if sha in cache:
            cache.move_to_end(sha)
            return cache[sha]
        ext = resolve_ext(sha)
        if ext is None:
            return None
        import tempfile
        try:
            body = s3.get_object(Bucket=BUCKET, Key=media_key(sha, ext))["Body"].read()
            with tempfile.NamedTemporaryFile(suffix="." + ext, delete=False) as tf:
                tf.write(body); tmp = tf.name
            try:
                ids = np.asarray(audio_codec.encode(tmp), dtype=np.uint16)
            finally:
                os.unlink(tmp)
        except Exception:                                # corrupt / unsupported audio
            stats["bad_media"] += 1
            cache.put(sha, None)
            return None
        cache.put(sha, ids)
        return ids

    def get_image_codes(sha):
        """(full 1024 local codes, resolution index) for an image sha, cached.
        Resolution is a function of the image's native size, so it's stable per sha."""
        if sha in cache:
            cache.move_to_end(sha)
            return cache[sha]
        ext = resolve_ext(sha)
        if ext is None:
            return None                                  # unresolved (rare)
        try:
            body = s3.get_object(Bucket=BUCKET, Key=media_key(sha, ext))["Body"].read()
            x, res = preprocess.load(body)               # closest-of-9 + crop
            full = np.asarray(image_codec.encode(x), dtype=np.uint16)
        except Exception:                                # corrupt / unsupported image
            stats["bad_media"] += 1
            cache.put(sha, None)                         # remember it's bad; don't re-fetch
            return None
        cache.put(sha, (full, res))
        return full, res

    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=f"{PREFIX}/docs/"):
        for o in page.get("Contents", []):
            if since and o["LastModified"] > since:
                continue
            if args.limit and stats["docs"] >= args.limit:
                writer.close(); stats["seconds"] = round(time.time() - t0, 1)
                _write_meta(out, spec, args, stats); return
            key = o["Key"]
            text = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode("utf-8", "replace")
            blocks = []
            for kind, payload in doc.segments(text):
                if kind == "text":
                    blocks.append(codec.text_block(text_codec.encode(payload)))
                elif kind == "image":
                    got = get_image_codes(payload)
                    if got is None:
                        stats["missing"] += 1
                        continue
                    full, res = got
                    level = int(rng.integers(n_levels))
                    blocks.append(codec.image_block(full, level, res))
                    stats["images"] += 1
                elif kind == "audio" and audio_codec is not None:
                    codes = get_audio_codes(payload)
                    if codes is None:
                        stats["missing"] += 1
                        continue
                    blocks.append(codec.audio_block(codes))
                    stats["audio"] += 1
                elif kind == "video" and video_il is not None:
                    fl, fi = int(rng.integers(n_levels)), int(rng.integers(n_fps))
                    chunks = get_video_chunks(payload, fl, fi)
                    if not chunks:
                        stats["missing"] += 1
                        continue
                    blocks.append(codec.video_block(chunks, fl, fi))
                    stats["video"] += 1
                else:                                    # modality without a wired codec
                    if args.skip_unsupported:
                        stats["skipped"] += 1
                        continue
                    raise NotImplementedError(
                        f"{kind} codec not wired; rerun with --skip-unsupported")
            blocks.append([EOT])
            ids = codec.assemble(blocks)
            writer.write(key.rsplit("/", 1)[-1][:64], ids)
            stats["docs"] += 1
            stats["tokens"] += len(ids)
            if stats["docs"] % 100 == 0:
                el = time.time() - t0
                print(f"{stats['docs']} docs | {stats['tokens']/1e6:.2f}M tok | "
                      f"img {stats['images']} aud {stats['audio']} vid {stats['video']} | "
                      f"{stats['docs']/el:.1f} doc/s, {stats['tokens']/el/1e3:.0f}k tok/s | "
                      f"{el:.0f}s elapsed, cache {len(cache)}", flush=True)

    writer.close()
    stats["seconds"] = round(time.time() - t0, 1)
    _write_meta(out, spec, args, stats)


def _write_meta(out, spec, args, stats):
    (out / "meta.json").write_text(json.dumps({
        "dtype": "uint32", "total_vocab": spec.total_vocab,
        "text_vocab": spec.text_vocab, "image_base": spec.image_base,
        "audio_base": spec.audio_base, "image_codebook": spec.image_codebook,
        "audio_codebook": spec.audio_codebook,
        "image_levels": list(spec.image_levels),
        "fps_options": list(spec.fps_options),
        "resolutions": [list(r) for r in spec.resolutions],
        "level_sampling": "uniform", "seed": args.seed, "since": args.since,
        "endoftext": EOT, **stats,
    }, indent=2))
    print(f"done: {stats}")


if __name__ == "__main__":
    main()
