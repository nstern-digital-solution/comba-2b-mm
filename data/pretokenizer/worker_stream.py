"""worker_stream.py — standalone streaming tokenizer for the dev2 corpus expansion.

Claims one OBELICS parquet SHARD (S3 coordination), downloads it from the PUBLIC HF repo
(anonymously — token=False, so a stray HF token in the worker env is never used or sent), and
tokenizes it with a PRODUCER->CONSUMER pipeline: N producer threads continuously fetch +
preprocess docs into a bounded queue while the GPU consumer pulls and batch-encodes non-stop,
so network and GPU overlap and the GPU stays pinned. Tokens stream to a local temp file (RAM
stays bounded) and the finished uint32 shard is uploaded to dev2/tokens. The ONLY thing shared
with the original pipeline is the mmcodec codec (identical output format).

Durability model (rented GPU machines are on-demand/reserved, so crashes are rare):
  - whole-parquet claim; a claim is released on BOTH success and failure (finally), so a crashed
    shard is reclaimable immediately instead of locked for a full TTL.
  - the claim is heartbeated during processing so a healthy long shard is never stolen.
  - a crash reprocesses at most one parquet from scratch (no intra-shard resume by design).

  python worker_stream.py --shard 0 --limit 400 --local ./slice   # single-shard local test
  python worker_stream.py                                          # loop: claim shards -> S3 until done
"""
import argparse, hashlib, io, json, os, queue, random, shutil, sys, tempfile, threading, time, zlib
from collections import defaultdict
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = 40_000_000                                # reject decompression-bomb images (caught as dead)

REPO = os.path.dirname(os.path.abspath(__file__)); os.chdir(REPO)
from mmcodec import MMSpec, UnifiedCodec, TextCodec, ImageCodec, preprocess
from mmcodec import document as docm
from mmcodec.s3util import client as s3_client, BUCKET
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != REPO]

REPO_ID = "HuggingFaceM4/OBELICS"
EOT = 0
TOK_PREFIX = "dev2/tokens/obelics"
COORD = "dev2/_coord"
MAX_IMG_BYTES = 24 * 1024 * 1024                                   # cap a single image download (SSRF/oversize guard)


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def to_doc(texts, images, gm):
    parts, media = [], {}
    for i in range(max(len(texts or []), len(images or []))):
        img = images[i] if images and i < len(images) else None
        txt = texts[i] if texts and i < len(texts) else None
        if img:
            h = sha(img); parts.append(f"[IMG:{h}]"); media[h] = img
        elif txt and txt.strip():
            parts.append(txt.strip())
    if not media or not any(p and not p.startswith("[IMG:") for p in parts):
        return None
    try:
        url = json.loads(gm or "{}").get("url") or ""
    except Exception:
        url = ""
    text = "\n".join(parts)
    return sha(url or text[:200]), text, media                    # doc id: url, else newline-joined text (matches index_obelics)


def fetch_url(url, tries=2):
    import requests
    for i in range(tries):
        try:
            with requests.get(url, headers={"User-Agent": "Mozilla/5.0 (mmcodec)"},
                              timeout=(4, 8), stream=True) as r:
                if r.status_code != 200:
                    return None
                buf = bytearray()
                for chunk in r.iter_content(64 * 1024):
                    buf += chunk
                    if len(buf) > MAX_IMG_BYTES:                   # abort pathological bodies before they hit the decoder
                        return None
                return bytes(buf)
        except Exception:
            if i == tries - 1:
                return None
            time.sleep(0.3)


class Slot:
    __slots__ = ("codes",)

    def __init__(self):
        self.codes = None


def claim_shard(s3, n_shards, wid, ttl=1800):
    """Claim an unclaimed/expired shard. Uses read-back-verify (put, jitter, get, confirm our wid
    won) so two workers racing on the same fresh/stale shard cannot both proceed."""
    order = list(range(n_shards)); random.shuffle(order)
    for i in order:
        name = f"obelics_{i:05d}"
        try:
            s3.head_object(Bucket=BUCKET, Key=f"{COORD}/done/{name}"); continue      # already done
        except Exception:
            pass
        try:
            ts = float(s3.get_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}")["Body"].read().decode().split(":")[-1])
            if time.time() - ts < ttl:
                continue                                                             # freshly claimed by someone else
        except Exception:
            pass
        s3.put_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}", Body=f"{wid}:{time.time()}".encode())
        time.sleep(0.15 + random.random() * 0.4)                                     # let a racing writer's put land
        try:
            owner = s3.get_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}")["Body"].read().decode()
        except Exception:
            continue
        if owner.startswith(wid + ":"):
            return i, name                                                           # we won the claim
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=None, help="process ONE shard (test); omit to loop-claim")
    ap.add_argument("--limit", type=int, default=0, help="max docs per shard (test)")
    ap.add_argument("--batch", type=int, default=64, help="docs per GPU encode flush")
    ap.add_argument("--io-workers", type=int, default=48, help="producer (fetch+preprocess) threads")
    ap.add_argument("--queue", type=int, default=128, help="bounded ready-job queue (fetch-ahead depth)")
    ap.add_argument("--gpu-batch", type=int, default=16, help="512^2-equivalent images per encode call")
    ap.add_argument("--local", default=None, help="write tokens to this dir instead of S3 (skips coordination)")
    a = ap.parse_args()
    import torch, pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files, HfApi

    spec = MMSpec.from_calibration("quality_levels.json")
    text_codec = TextCodec("tokenizer.json")
    # NOTE: the path / vae_id arguments below are legacy and ignored by mmcodec.image (it loads the published tokenizer from the Hub).
    image_codec = ImageCodec.from_pretrained("assets/run.pt", vae_id="assets/vae"); image_codec.free_decoder()
    codec = UnifiedCodec(spec, text=text_codec, image=image_codec)
    n_lev = len(spec.image_levels); dev = image_codec.tok.device
    wid = f"{os.environ.get('COMPUTERNAME') or os.environ.get('HOSTNAME', 'w')}-{os.getpid()}"

    revision = HfApi().dataset_info(REPO_ID, token=False).sha                        # pin one snapshot for all workers
    files = sorted(f for f in list_repo_files(REPO_ID, repo_type="dataset", revision=revision, token=False)
                   if f.endswith(".parquet"))
    s3 = None if a.local else s3_client()
    print(f"worker {wid} codecs loaded (device {dev}) · OBELICS @ {revision[:8]} · {len(files)} shards", flush=True)

    def encode_images(tasks):
        groups = defaultdict(list)
        for x, slot in tasks:
            groups[tuple(x.shape[-2:])].append((x, slot))
        base = 512 * 512
        for (h, w), items in groups.items():
            bs = max(1, int(a.gpu_batch * base / (h * w)))
            for i in range(0, len(items), bs):
                chunk = items[i:i + bs]
                out = image_codec.encode_batch(torch.cat([x for x, _ in chunk]).to(dev)).cpu().tolist()
                for (_, slot), c in zip(chunk, out):
                    slot.codes = c

    def process_shard(idx, name):
        t0 = time.time()
        path = hf_hub_download(REPO_ID, files[idx], repo_type="dataset", revision=revision, token=False)
        tbl = pq.read_table(path, columns=["texts", "images", "general_metadata"])
        tc, ic, gc = tbl.column("texts"), tbl.column("images"), tbl.column("general_metadata")
        nrows = tbl.num_rows

        ready_q = queue.Queue(maxsize=a.queue)
        st = {"dead": 0, "dropped": 0, "docs": 0, "toks": 0, "imgs": 0}
        slock = threading.Lock()
        cur = {"i": 0}; clock = threading.Lock(); done_flag = threading.Event()

        def next_rows(k=8):
            with clock:
                i = cur["i"]; cur["i"] = min(i + k, nrows)
                return range(i, cur["i"])

        def producer():                                            # fetch + preprocess -> ready_q
            while not done_flag.is_set():
                rows = next_rows()
                if not len(rows):
                    return
                for ri in rows:
                    if done_flag.is_set():
                        return
                    r = to_doc(tc[ri].as_py(), ic[ri].as_py(), gc[ri].as_py())
                    if not r:
                        continue
                    dkey, txt, media = r
                    plan = []
                    for pos, (kind, payload) in enumerate(docm.segments(txt)):
                        if kind == "text":
                            plan.append(("text", text_codec.encode(payload)))
                        elif kind == "image":
                            body = fetch_url(media.get(payload, ""))
                            if body is None:
                                with slock: st["dead"] += 1
                                continue
                            try:
                                x, res = preprocess.load(body)
                                lvl = int(np.random.default_rng(zlib.crc32(f"{dkey}:{pos}".encode())).integers(n_lev))
                                plan.append(["image", x, res, lvl])
                            except Exception:
                                with slock: st["dead"] += 1
                    # Drop a doc only if NO image survived: an all-images-dead doc is unimodal text, which the
                    # dev2 corpus deliberately excludes (bridge >=2 modalities). This is intentional, not a bug.
                    if not any(isinstance(e, list) and e[0] == "image" for e in plan):
                        with slock: st["dropped"] += 1
                        continue
                    while not done_flag.is_set():                  # interruptible put -> never wedges on a full queue
                        try:
                            ready_q.put((dkey, plan), timeout=0.5); break
                        except queue.Full:
                            continue

        producers = [threading.Thread(target=producer, daemon=True) for _ in range(a.io_workers)]
        for t in producers:
            t.start()

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".bin"); index = []; tok_total = 0

        def flush(batch):
            nonlocal tok_total
            img_tasks = []
            for dkey, plan in batch:
                for e in plan:
                    if isinstance(e, list) and e[0] == "image":
                        s = Slot(); img_tasks.append((e[1], s)); e[1] = s
            encode_images(img_tasks)
            for dkey, plan in batch:
                blocks = []
                for e in plan:
                    if e[0] == "text":
                        blocks.append(codec.text_block(e[1]))
                    else:
                        blocks.append(codec.image_block(e[1].codes, e[3], e[2]))
                blocks.append([EOT])
                ids = np.asarray(codec.assemble(blocks), dtype=np.uint32)
                index.append({"doc": dkey, "offset": tok_total, "length": int(len(ids))})
                tmp.write(ids.tobytes()); tok_total += len(ids)
                with slock:
                    st["docs"] += 1; st["toks"] += len(ids); st["imgs"] += sum(1 for e in plan if e[0] == "image")

        batch, last, hb_last = [], time.time(), time.time()
        try:
            while True:                                            # GPU consumer
                try:
                    job = ready_q.get(timeout=1.0)
                except queue.Empty:
                    if all(not t.is_alive() for t in producers):   # producers done AND queue drained -> shard complete
                        break
                    continue
                batch.append(job)
                if len(batch) >= a.batch:
                    flush(batch); batch = []
                    now = time.time()
                    if s3 is not None and now - hb_last > 600:      # heartbeat the claim so it isn't stolen (#5/#6)
                        s3.put_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}", Body=f"{wid}:{now}".encode())
                        hb_last = now
                    if now - last > 8:
                        with slock:
                            d, tk, de, dr, q = st["docs"], st["toks"], st["dead"], st["dropped"], ready_q.qsize()
                        print(f"  shard {idx}: {d} docs · {tk} tok · {de} dead · {dr} drop · qsize {q} · {d/(now-t0):.1f} doc/s", flush=True)
                        last = now
                if a.limit and st["docs"] >= a.limit:
                    break
            flush(batch)                                           # final partial batch
        finally:
            done_flag.set()                                        # stop producers
            try:                                                   # drain so any producer parked on put unblocks
                while True:
                    ready_q.get_nowait()
            except queue.Empty:
                pass
            for t in producers:
                t.join(timeout=5)
            tmp.flush()

        with slock:
            d, tk, de, im = st["docs"], st["toks"], st["dead"], st["imgs"]
        idxb = "\n".join(json.dumps(x) for x in index).encode()
        tmp.close()
        try:
            if a.local:
                os.makedirs(a.local, exist_ok=True)
                shutil.copyfile(tmp.name, os.path.join(a.local, f"{name}.bin"))
                open(os.path.join(a.local, f"{name}.index.jsonl"), "wb").write(idxb)
            else:
                with open(tmp.name, "rb") as f:
                    s3.upload_fileobj(f, BUCKET, f"{TOK_PREFIX}/{name}.bin")          # multipart, memory-safe
                s3.put_object(Bucket=BUCKET, Key=f"{TOK_PREFIX}/{name}.index.jsonl", Body=idxb)
        finally:
            os.remove(tmp.name)
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)   # cap disk: don't hoard processed shards
        print(f"shard {idx} DONE: {d} docs · {tk} tok ({tok_total*4//1024//1024}MB) · "
              f"{100*de/max(de+im,1):.0f}% dead · {d/(time.time()-t0):.1f} doc/s · {time.time()-t0:.0f}s", flush=True)

    if a.shard is not None:
        process_shard(a.shard, f"obelics_{a.shard:05d}")
    else:
        while True:
            idx, name = claim_shard(s3, len(files), wid)
            if idx is None:
                print("no claimable shards; worker done", flush=True); break
            print(f"claimed shard {idx}", flush=True)
            try:
                process_shard(idx, name)
                s3.put_object(Bucket=BUCKET, Key=f"{COORD}/done/{name}", Body=f"{wid}:{time.time()}".encode())
            except Exception as e:
                print(f"shard {idx} failed: {e}", flush=True)
            finally:
                try: s3.delete_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}")     # release on success AND failure
                except Exception: pass


if __name__ == "__main__":
    main()
