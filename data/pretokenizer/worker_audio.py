"""worker_audio.py — streaming audio tokenizer for the dev2 corpus (MLS, VoxPopuli-ASR, FLEURS).

These are multilingual audio<->text datasets whose audio BYTES are embedded in anonymous HF parquet
(no URL fetch, no link-rot, no gated token). Same hardened producer->queue->GPU-consumer pipeline as
worker_stream.py, adapted for audio:
  - a reader thread STREAMS the parquet (pq.iter_batches) so a multi-GB audio shard never loads whole;
  - producer threads decode each clip's bytes to PCM (ffmpeg) — the CPU-bound step, parallelised;
  - the GPU consumer encodes each clip with WavTokenizer (per-clip, LSTM-safe) and assembles.
audio<->text docs are ordered 50/50 STT ([AUDIO] then text) / TTS (text then [AUDIO]) by a stable hash,
matching indexers.py so direction is taught both ways. Tokens are byte-identical in grammar to the
original corpus (BOA <codes> EOA / text / EOT). Output: dev2/tokens/<dataset>/<name>.bin + .index.jsonl.

  python worker_audio.py --dataset mls --shard 0 --limit 200 --local ./slice
  python worker_audio.py --dataset voxpopuli          # loop: claim shards -> S3 until done
"""
import argparse, hashlib, io, json, os, queue, random, shutil, subprocess, sys, tempfile, threading, time
import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__)); os.chdir(REPO)
from mmcodec import MMSpec, UnifiedCodec, TextCodec, AudioCodec
from mmcodec.s3util import client as s3_client, BUCKET
from indexers import _bucket                                   # stable STT/TTS bucketing (single source of truth)
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != REPO]
sys.path.insert(0, os.path.join(REPO, "vendor", "WavTokenizer"))   # WavTokenizer repo (decoder/, encoder/)

EOT = 0
COORD = "dev2/_coord"


def _txt(*vals):
    for v in vals:
        if v and v.strip():
            return v.strip()
    return ""


def voxpopuli_row(r):
    return str(r["audio_id"]), r["audio"]["bytes"], _txt(r.get("raw_text"), r.get("normalized_text"))


def mls_row(r):
    return str(r["id"]), r["audio"]["bytes"], _txt(r.get("transcript"))


def fleurs_row(r):
    return f'{r.get("language")}:{r["id"]}', r["audio"]["bytes"], _txt(r.get("raw_transcription"), r.get("transcription"))


DATASETS = {
    "voxpopuli": dict(repo="facebook/voxpopuli", rev="refs/convert/parquet",
                      keep=lambda f: f.endswith(".parquet"),
                      cols=["audio_id", "audio", "raw_text", "normalized_text"],
                      row=voxpopuli_row, prefix="dev2/tokens/voxpopuli_asr"),
    "mls": dict(repo="facebook/multilingual_librispeech", rev="refs/convert/parquet",
                keep=lambda f: f.endswith(".parquet") and any(s in f for s in ("/train/", "/dev/", "/test/")),
                cols=["id", "audio", "transcript"],  # exclude 1_hours/9_hours (subsets of train -> dup)
                row=mls_row, prefix="dev2/tokens/mls"),
    "fleurs": dict(repo="google/fleurs", rev="refs/convert/parquet",
                   keep=lambda f: f.endswith(".parquet"),
                   cols=["id", "language", "audio", "transcription", "raw_transcription"],
                   row=fleurs_row, prefix="dev2/tokens/fleurs"),
}


def pcm_from_bytes(body, sr):
    import torch
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         input=body, capture_output=True).stdout
    return torch.from_numpy(np.frombuffer(raw, np.float32).copy()).view(1, -1)


class Slot:
    __slots__ = ("codes",)

    def __init__(self):
        self.codes = None


def claim_shard(s3, ds, n_shards, wid, ttl=1800):
    order = list(range(n_shards)); random.shuffle(order)
    for i in order:
        name = f"{ds}_{i:05d}"
        try:
            s3.head_object(Bucket=BUCKET, Key=f"{COORD}/done/{name}"); continue
        except Exception:
            pass
        try:
            ts = float(s3.get_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}")["Body"].read().decode().split(":")[-1])
            if time.time() - ts < ttl:
                continue
        except Exception:
            pass
        s3.put_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}", Body=f"{wid}:{time.time()}".encode())
        time.sleep(0.15 + random.random() * 0.4)                                     # let a racing writer land
        try:
            owner = s3.get_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}")["Body"].read().decode()
        except Exception:
            continue
        if owner.startswith(wid + ":"):
            return i, name
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--shard", type=int, default=None, help="process ONE shard (test); omit to loop-claim")
    ap.add_argument("--limit", type=int, default=0, help="max docs per shard (test)")
    ap.add_argument("--io-workers", type=int, default=24, help="producer (ffmpeg-decode) threads")
    ap.add_argument("--raw-queue", type=int, default=256, help="bounded raw-row queue (undecoded audio bytes)")
    ap.add_argument("--queue", type=int, default=96, help="bounded ready queue (decoded waveforms)")
    ap.add_argument("--local", default=None, help="write tokens to this dir instead of S3 (skips coordination)")
    a = ap.parse_args()
    import torch, pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files, HfApi

    cfg = DATASETS[a.dataset]
    spec = MMSpec.from_calibration("quality_levels.json")
    text_codec = TextCodec("tokenizer.json")
    audio_codec = AudioCodec.from_pretrained("assets/wavtokenizer.yaml", "assets/wavtokenizer.ckpt"); audio_codec.free_decoder()
    codec = UnifiedCodec(spec, text=text_codec, audio=audio_codec)
    sr = audio_codec.config.sample_rate; dev = audio_codec.device
    wid = f"{os.environ.get('COMPUTERNAME') or os.environ.get('HOSTNAME', 'w')}-{os.getpid()}"

    refs = HfApi().list_repo_refs(cfg["repo"], repo_type="dataset", token=False)   # pin the auto-parquet branch commit
    revision = next((c.target_commit for c in getattr(refs, "converts", []) if c.ref == cfg["rev"]), cfg["rev"])
    files = sorted(f for f in list_repo_files(cfg["repo"], repo_type="dataset", revision=revision, token=False) if cfg["keep"](f))
    s3 = None if a.local else s3_client()
    print(f"worker {wid} [{a.dataset}] audio codec loaded ({audio_codec.config.token_rate:g} tok/s, dev {dev}) · "
          f"{cfg['repo']} @ {revision[:8]} · {len(files)} shards", flush=True)

    def process_shard(idx, name):
        t0 = time.time()
        path = hf_hub_download(cfg["repo"], files[idx], repo_type="dataset", revision=revision, token=False)
        pf = pq.ParquetFile(path)

        raw_q = queue.Queue(maxsize=a.raw_queue)                # undecoded rows (audio bytes)
        ready_q = queue.Queue(maxsize=a.queue)                 # decoded waveforms awaiting GPU
        st = {"docs": 0, "toks": 0, "auds": 0, "bad": 0}
        slock = threading.Lock(); done_flag = threading.Event()

        def reader():                                          # stream parquet -> raw_q (bounded, no whole-file load)
            try:
                for batch in pf.iter_batches(batch_size=64, columns=cfg["cols"]):
                    if done_flag.is_set():
                        return
                    for r in batch.to_pylist():
                        while not done_flag.is_set():
                            try:
                                raw_q.put(r, timeout=0.5); break
                            except queue.Full:
                                continue
            except Exception as e:
                print(f"  reader {idx} stopped: {e}", flush=True)

        def producer():                                       # decode audio bytes -> waveform -> ready_q
            while not done_flag.is_set():
                try:
                    r = raw_q.get(timeout=1.0)
                except queue.Empty:
                    if not reader_t.is_alive():
                        return
                    continue
                try:
                    dkey, body, txt = cfg["row"](r)
                except Exception:
                    with slock: st["bad"] += 1
                    continue
                if not body or not txt:                        # need BOTH audio and text (no unimodal docs)
                    with slock: st["bad"] += 1
                    continue
                try:
                    wav = pcm_from_bytes(body, sr)
                    if wav.numel() < sr // 10:                 # <0.1s -> junk
                        raise ValueError("empty")
                except Exception:
                    with slock: st["bad"] += 1
                    continue
                tids = text_codec.encode(txt)
                elems = ([("audio", wav), ("text", tids)] if _bucket(dkey, 2) == 0     # STT
                         else [("text", tids), ("audio", wav)])                        # TTS
                while not done_flag.is_set():
                    try:
                        ready_q.put((dkey, elems), timeout=0.5); break
                    except queue.Full:
                        continue

        reader_t = threading.Thread(target=reader, daemon=True); reader_t.start()
        producers = [threading.Thread(target=producer, daemon=True) for _ in range(a.io_workers)]
        for t in producers:
            t.start()

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".bin"); index = []; tok_total = 0

        def emit(dkey, elems):
            nonlocal tok_total
            blocks = []
            for kind, payload in elems:
                if kind == "text":
                    blocks.append(codec.text_block(payload))
                else:
                    codes = audio_codec.encode(payload.to(dev))        # per-clip, LSTM-safe
                    if not codes:
                        return                                          # undecodable audio -> drop doc
                    blocks.append(codec.audio_block(codes))
            blocks.append([EOT])
            ids = np.asarray(codec.assemble(blocks), dtype=np.uint32)
            index.append({"doc": dkey, "offset": tok_total, "length": int(len(ids))})
            tmp.write(ids.tobytes()); tok_total += len(ids)
            with slock:
                st["docs"] += 1; st["toks"] += len(ids); st["auds"] += sum(1 for k, _ in elems if k == "audio")

        last, hb_last = time.time(), time.time()
        try:
            while True:                                        # GPU consumer
                try:
                    job = ready_q.get(timeout=1.0)
                except queue.Empty:
                    if not any(t.is_alive() for t in producers) and not reader_t.is_alive():
                        break                                  # everything upstream done AND queue drained
                    continue
                emit(*job)
                now = time.time()
                if s3 is not None and now - hb_last > 600:
                    s3.put_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}", Body=f"{wid}:{now}".encode()); hb_last = now
                if now - last > 8:
                    with slock:
                        d, tk, bd = st["docs"], st["toks"], st["bad"]
                    print(f"  {name}: {d} docs · {tk} tok · {bd} bad · rawq {raw_q.qsize()} readyq {ready_q.qsize()} · {d/(now-t0):.1f} doc/s", flush=True)
                    last = now
                if a.limit and st["docs"] >= a.limit:
                    break
        finally:
            done_flag.set()
            for q in (raw_q, ready_q):                          # drain to unblock parked producers/reader
                try:
                    while True:
                        q.get_nowait()
                except queue.Empty:
                    pass
            for t in producers:
                t.join(timeout=5)
            reader_t.join(timeout=5)
            tmp.flush()

        with slock:
            d, tk, bd, au = st["docs"], st["toks"], st["bad"], st["auds"]
        idxb = "\n".join(json.dumps(x) for x in index).encode(); tmp.close()
        try:
            if a.local:
                os.makedirs(a.local, exist_ok=True)
                shutil.copyfile(tmp.name, os.path.join(a.local, f"{name}.bin"))
                open(os.path.join(a.local, f"{name}.index.jsonl"), "wb").write(idxb)
            else:
                with open(tmp.name, "rb") as f:
                    s3.upload_fileobj(f, BUCKET, f"{cfg['prefix']}/{name}.bin")
                s3.put_object(Bucket=BUCKET, Key=f"{cfg['prefix']}/{name}.index.jsonl", Body=idxb)
        finally:
            os.remove(tmp.name)
        # drop the HF-cached parquet: a worker processes dozens of shards (VoxPopuli up to 3.2GB each)
        # and the container disk fills within hours otherwise — this killed the first audio wing.
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)
        print(f"{name} DONE: {d} docs · {au} clips · {tk} tok ({tok_total*4//1024//1024}MB) · "
              f"{bd} bad · {d/(time.time()-t0):.1f} doc/s · {time.time()-t0:.0f}s", flush=True)

    if a.shard is not None:
        process_shard(a.shard, f"{a.dataset}_{a.shard:05d}")
    else:
        while True:
            idx, name = claim_shard(s3, a.dataset, len(files), wid)
            if idx is None:
                print("no claimable shards; worker done", flush=True); break
            print(f"claimed {name}", flush=True)
            try:
                process_shard(idx, name)
                s3.put_object(Bucket=BUCKET, Key=f"{COORD}/done/{name}", Body=f"{wid}:{time.time()}".encode())
            except Exception as e:
                print(f"{name} failed: {e}", flush=True)
            finally:
                try: s3.delete_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}")
                except Exception: pass


if __name__ == "__main__":
    main()
