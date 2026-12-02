"""worker_s2s.py — DIRECT VoxPopuli speech-to-speech tokenizer. No staging box, no repack.

Each GPU worker claims one YEAR (12 units: 2009..2020), pulls the manifests + that year's audio tars straight
from the public FB CDN, ffmpeg-slices every aligned segment out of the session oggs in producer threads,
and tokenizes n-way hubs (source audio+transcript + ALL its target-language interpretation audios) on the
GPU — same producer->queue->consumer pipeline as worker_audio.py. Output grammar is identical to the
original corpus (BOA <codes> EOA / text / EOT).

Alignment (verified against the real manifests):
  asr_{src}.tsv.gz  ('|'-sep): id_, session_id, original_text/normed_text, start_time, end_time  (SOURCE slice)
  s2s_{tgt}.tsv.gz  (tab-sep): id (== f"{session_id}-{id_}"), start_time, end_time, tgt_lang, score (TARGET slice)
  source ogg: original/{year}/{session_id}.ogg     target ogg: {tgt}/{year}/{session_id}_{tgt}.ogg
Only sessions that actually have aligned pairs are extracted from the tars (stream-extract, tar deleted).

  python worker_s2s.py --year 2020 --sources en --targets de --limit 20 --local ./slice   # local test
  python worker_s2s.py                                    # loop: claim years -> S3 until done
"""
import argparse, gzip, io, json, os, queue, random, shutil, subprocess, sys, tarfile, tempfile, threading, time, urllib.request
from collections import defaultdict
import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__)); os.chdir(REPO)
from mmcodec import MMSpec, UnifiedCodec, TextCodec, AudioCodec
from mmcodec.s3util import client as s3_client, BUCKET
from indexers import _bucket
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != REPO]
sys.path.insert(0, os.path.join(REPO, "vendor", "WavTokenizer"))

BASE = "https://dl.fbaipublicfiles.com/voxpopuli"
SRC_LANGS = ["en", "de", "fr", "es", "pl", "it", "ro", "hu", "cs", "nl", "fi", "hr", "sk", "sl", "et", "lt"]
TGT_LANGS = ["en", "de", "fr", "es", "pl", "it", "ro", "hu", "cs", "nl", "fi", "sk", "sl", "lt", "da"]  # realized 15
REF_TGT = {"en", "fr", "es"}                       # targets with human interpretation transcripts (_ref manifests)
YEARS = list(range(2009, 2021))
EOT = 0
TOK_PREFIX = "dev2/tokens/voxpopuli_s2s"
COORD = "dev2/_coord"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def fetch(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url), timeout=timeout).read()


def read_manifest(url, delim):
    rows, head = [], None
    for line in gzip.decompress(fetch(url)).decode("utf-8", "replace").split("\n"):
        if not line.strip():
            continue
        parts = line.split(delim)
        if head is None:
            head = parts; continue
        if len(parts) == len(head):
            rows.append(dict(zip(head, parts)))
    return rows


def ffmpeg_slice(path, start, end, sr):
    """Slice [start,end] seconds out of an ogg -> (1,samples) float tensor @ sr. Streams; tiny RAM."""
    import torch
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-to", f"{end:.2f}", "-i", path,
                          "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True).stdout
    return torch.from_numpy(np.frombuffer(raw, np.float32).copy()).view(1, -1)


def stream_extract(url, needed, dest):
    """Stream a tar from the CDN, extracting ONLY members whose basename is in `needed`. No tar on disk."""
    got = 0
    with urllib.request.urlopen(urllib.request.Request(url), timeout=300) as resp:
        with tarfile.open(fileobj=resp, mode="r|") as tf:
            for m in tf:
                bn = os.path.basename(m.name)
                if bn in needed:
                    m.name = bn                                  # flatten
                    tf.extract(m, dest); got += 1
                    if got == len(needed):
                        break
    return got


def claim_year(s3, wid, ttl=1800):
    order = YEARS[:]; random.shuffle(order)
    for y in order:
        name = f"voxpopuli_s2s_{y}"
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
        time.sleep(0.15 + random.random() * 0.4)
        try:
            owner = s3.get_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}")["Body"].read().decode()
        except Exception:
            continue
        if owner.startswith(wid + ":"):
            return y, name
    return None, None


def build_hubs(year, sources, targets, min_score):
    """Manifests -> {src_key: hub}. hub = {session, s0, s1, text, src_lang, targets:[(tgt, t0, t1, tgt_text)]}"""
    hubs, src_rows = {}, {}
    for src in sources:
        for r in read_manifest(f"{BASE}/annotations/asr/asr_{src}.tsv.gz", "|"):
            sess = r.get("session_id", "")
            if not sess.startswith(str(year)):
                continue
            key = f"{sess}-{r['id_']}"
            src_rows[key] = (sess, float(r["start_time"]), float(r["end_time"]),
                             (r.get("original_text") or r.get("normed_text") or "").strip(), src)
    log(f"  {len(src_rows)} source utterances in {year} across {len(sources)} langs")
    ref_text = {}
    for tgt in targets:
        if tgt in REF_TGT:
            try:
                for r in read_manifest(f"{BASE}/annotations/s2s/s2s_{tgt}_ref.tsv.gz", "\t"):
                    ref_text[(r["id"], tgt)] = (r.get("tgt_text") or "").strip()
            except Exception:
                pass
    n_pairs = 0
    for tgt in targets:
        for r in read_manifest(f"{BASE}/annotations/s2s/s2s_{tgt}.tsv.gz", "\t"):
            key = r["id"]
            if key not in src_rows or float(r.get("score", 1)) < min_score:
                continue
            if key not in hubs:
                sess, s0, s1, text, src_lang = src_rows[key]
                hubs[key] = {"session": sess, "s0": s0, "s1": s1, "text": text, "src_lang": src_lang, "targets": []}
            hubs[key]["targets"].append((tgt, float(r["start_time"]), float(r["end_time"]), ref_text.get((key, tgt), "")))
            n_pairs += 1
    log(f"  {len(hubs)} hubs with {n_pairs} aligned interpretations")
    return hubs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=None, help="process ONE year (test); omit to loop-claim")
    ap.add_argument("--sources", nargs="+", default=SRC_LANGS)
    ap.add_argument("--targets", nargs="+", default=TGT_LANGS)
    ap.add_argument("--limit", type=int, default=0, help="max hubs (test)")
    ap.add_argument("--min-score", type=float, default=0.0, help="LASER alignment score filter")
    ap.add_argument("--max-targets", type=int, default=0, help="cap interpretations per hub (0 = all)")
    ap.add_argument("--io-workers", type=int, default=16, help="ffmpeg slicer threads")
    ap.add_argument("--queue", type=int, default=48)
    ap.add_argument("--work", default=None, help="scratch dir for extracted sessions (default: temp)")
    ap.add_argument("--local", default=None, help="write tokens to this dir instead of S3")
    a = ap.parse_args()

    spec = MMSpec.from_calibration("quality_levels.json")
    text_codec = TextCodec("tokenizer.json")
    audio_codec = AudioCodec.from_pretrained("assets/wavtokenizer.yaml", "assets/wavtokenizer.ckpt"); audio_codec.free_decoder()
    codec = UnifiedCodec(spec, text=text_codec, audio=audio_codec)
    sr = audio_codec.config.sample_rate; dev = audio_codec.device
    wid = f"{os.environ.get('COMPUTERNAME') or os.environ.get('HOSTNAME', 'w')}-{os.getpid()}"
    s3 = None if a.local else s3_client()
    log(f"worker {wid} [s2s] audio codec loaded ({audio_codec.config.token_rate:g} tok/s, dev {dev})")

    def process_year(year, name):
        t0 = time.time()
        work = a.work or tempfile.mkdtemp(prefix=f"s2s_{year}_")
        os.makedirs(work, exist_ok=True)
        hubs = build_hubs(year, a.sources, a.targets, a.min_score)
        if a.limit:
            hubs = dict(list(hubs.items())[:a.limit * 3])       # headroom: some sessions may fail slicing
        if not hubs:
            log(f"  {name}: no hubs; done"); return

        # which session files do we need from which tars?
        need = defaultdict(set)                                  # lang(-tar) -> set of basenames
        for h in hubs.values():
            need["original"].add(f"{h['session']}_original.ogg")
            for (tgt, _, _, _) in h["targets"]:
                need[tgt].add(f"{h['session']}_{tgt}.ogg")
        log(f"  extracting {sum(len(v) for v in need.values())} session files from {len(need)} tars")
        def pull(lang):
            got = stream_extract(f"{BASE}/audios/{lang}_{year}.tar", need[lang], work)
            log(f"    {lang}_{year}.tar -> {got}/{len(need[lang])} sessions")
        pool_threads = [threading.Thread(target=pull, args=(l,), daemon=True) for l in need]
        for t in pool_threads: t.start()
        for t in pool_threads: t.join()

        ready_q = queue.Queue(maxsize=a.queue)
        st = {"docs": 0, "toks": 0, "clips": 0, "bad": 0}
        slock = threading.Lock(); done_flag = threading.Event()
        items = list(hubs.items()); cur = {"i": 0}; clock = threading.Lock()

        def next_items(k=4):
            with clock:
                i = cur["i"]; cur["i"] = min(i + k, len(items))
                return items[i:cur["i"]]

        def producer():                                          # ffmpeg-slice source + targets -> ready_q
            while not done_flag.is_set():
                batch = next_items()
                if not batch:
                    return
                for key, h in batch:
                    sp = os.path.join(work, f"{h['session']}_original.ogg")
                    if not os.path.exists(sp):
                        with slock: st["bad"] += 1
                        continue
                    try:
                        src_wav = ffmpeg_slice(sp, h["s0"], h["s1"], sr)
                        if src_wav.numel() < sr // 10:
                            raise ValueError("empty src")
                    except Exception:
                        with slock: st["bad"] += 1
                        continue
                    tgts = h["targets"][:a.max_targets] if a.max_targets else h["targets"]
                    elems = [("audio", src_wav)]
                    if h["text"]:
                        elems.append(("text", text_codec.encode(h["text"])))
                    ok_tgt = 0
                    for (tgt, t0s, t1s, ttxt) in tgts:
                        tp = os.path.join(work, f"{h['session']}_{tgt}.ogg")
                        if not os.path.exists(tp):
                            continue
                        try:
                            w = ffmpeg_slice(tp, t0s, t1s, sr)
                            if w.numel() < sr // 10:
                                continue
                        except Exception:
                            continue
                        elems.append(("audio", w)); ok_tgt += 1
                        if ttxt:
                            elems.append(("text", text_codec.encode(ttxt)))
                    if not ok_tgt:                               # no interpretation survived -> not audio<->audio
                        with slock: st["bad"] += 1
                        continue
                    if _bucket(key, 2) == 1 and h["text"]:       # text-first variant (both directions taught)
                        elems[0], elems[1] = elems[1], elems[0]
                    while not done_flag.is_set():
                        try:
                            ready_q.put((key, elems), timeout=0.5); break
                        except queue.Full:
                            continue

        producers = [threading.Thread(target=producer, daemon=True) for _ in range(a.io_workers)]
        for t in producers: t.start()

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".bin"); index = []; tok_total = 0

        def emit(dkey, elems):
            nonlocal tok_total
            blocks = []
            for kind, payload in elems:
                if kind == "text":
                    blocks.append(codec.text_block(payload))
                else:
                    codes = audio_codec.encode(payload.to(dev))
                    if not codes:
                        return
                    blocks.append(codec.audio_block(codes))
            blocks.append([EOT])
            ids = np.asarray(codec.assemble(blocks), dtype=np.uint32)
            index.append({"doc": dkey, "offset": tok_total, "length": int(len(ids))})
            tmp.write(ids.tobytes()); tok_total += len(ids)
            with slock:
                st["docs"] += 1; st["toks"] += len(ids); st["clips"] += sum(1 for k, _ in elems if k == "audio")

        last, hb_last = time.time(), time.time()
        try:
            while True:
                try:
                    job = ready_q.get(timeout=1.0)
                except queue.Empty:
                    if not any(t.is_alive() for t in producers):
                        break
                    continue
                emit(*job)
                now = time.time()
                if s3 is not None and now - hb_last > 600:
                    s3.put_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}", Body=f"{wid}:{now}".encode()); hb_last = now
                if now - last > 15:
                    with slock:
                        d, tk, c, b = st["docs"], st["toks"], st["clips"], st["bad"]
                    log(f"  {name}: {d} hubs · {c} clips · {tk} tok · {b} bad · q {ready_q.qsize()} · {d/(now-t0):.2f} hub/s")
                    last = now
                if a.limit and st["docs"] >= a.limit:
                    break
        finally:
            done_flag.set()
            try:
                while True:
                    ready_q.get_nowait()
            except queue.Empty:
                pass
            for t in producers:
                t.join(timeout=5)
            tmp.flush()

        with slock:
            d, tk, c, b = st["docs"], st["toks"], st["clips"], st["bad"]
        idxb = "\n".join(json.dumps(x) for x in index).encode(); tmp.close()
        try:
            if a.local:
                os.makedirs(a.local, exist_ok=True)
                shutil.copyfile(tmp.name, os.path.join(a.local, f"{name}.bin"))
                open(os.path.join(a.local, f"{name}.index.jsonl"), "wb").write(idxb)
            else:
                with open(tmp.name, "rb") as f:
                    s3.upload_fileobj(f, BUCKET, f"{TOK_PREFIX}/{name}.bin")
                s3.put_object(Bucket=BUCKET, Key=f"{TOK_PREFIX}/{name}.index.jsonl", Body=idxb)
        finally:
            os.remove(tmp.name)
            if not a.work:
                shutil.rmtree(work, ignore_errors=True)
        log(f"{name} DONE: {d} hubs · {c} clips · {tk} tok ({tok_total*4//1024//1024}MB) · {b} bad · {time.time()-t0:.0f}s")

    if a.year is not None:
        process_year(a.year, f"voxpopuli_s2s_{a.year}")
    else:
        while True:
            y, name = claim_year(s3, wid)
            if y is None:
                log("no claimable years; worker done"); break
            log(f"claimed {name}")
            try:
                process_year(y, name)
                s3.put_object(Bucket=BUCKET, Key=f"{COORD}/done/{name}", Body=f"{wid}:{time.time()}".encode())
            except Exception as e:
                log(f"{name} failed: {e}")
            finally:
                try: s3.delete_object(Bucket=BUCKET, Key=f"{COORD}/claim/{name}")
                except Exception: pass


if __name__ == "__main__":
    main()
