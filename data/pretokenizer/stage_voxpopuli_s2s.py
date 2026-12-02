"""stage_voxpopuli_s2s.py — ONE-TIME CPU-server job: stage VoxPopuli speech-to-speech (audio<->audio
interpretation) data into embedded-audio parquet on S3, for later GPU tokenization by worker_audio.py.

VoxPopuli S2S is NOT on HuggingFace. This job drives the archived facebookresearch/voxpopuli tooling to
download + segment the interpretation audio, then re-packs per-SOURCE n-way HUBS (one source utterance +
ALL its target-language interpretations, joined on src_id) into parquet with the raw Ogg bytes embedded,
and uploads to s3://<bucket>/dev2/staging/voxpopuli_s2s/. Everything is idempotent (per-language / per-
direction / per-source done-markers) so it resumes after any crash, and it stream-and-deletes so local disk
stays bounded.

WHY A SEPARATE STAGING BOX: the download+segment is bandwidth/CPU-bound (~1.1 TB transient download, ~17.3K h
of ogg segmentation), zero GPU. Run it on a cheap CPU server; GPU workers only tokenize the finished parquet.

=========================== VPS SETUP (do once) ===========================
  sudo apt-get update && sudo apt-get install -y ffmpeg aria2 git python3-venv
  git clone https://github.com/facebookresearch/voxpopuli.git
  python3 -m venv vpvenv && . vpvenv/bin/activate
  # torchaudio>=2.0 removed the download util the repo needs -> PIN <2.0 (the #1 gotcha):
  pip install torch==1.13.1 torchaudio==0.13.1 --index-url https://download.pytorch.org/whl/cpu
  pip install -r voxpopuli/requirements.txt pyarrow boto3
  export S3_ENDPOINT=<s3-endpoint-url> S3_BUCKET=<your-bucket>
  export S3_ACCESS_KEY=... S3_SECRET_KEY=...        # admin or a staging-scoped key (trusted box)
  python stage_voxpopuli_s2s.py --probe                                   # CDN 200-check + plan + volume
  python stage_voxpopuli_s2s.py --one-direction de en --yes               # validate ONE direction end-to-end
  python stage_voxpopuli_s2s.py --sources all --yes                       # full run
===========================================================================
"""
import argparse, gzip, io, json, os, subprocess, sys, time, urllib.request
from collections import defaultdict

BASE = "https://dl.fbaipublicfiles.com/voxpopuli"
S2S_SRC = ["en", "de", "fr", "es", "pl", "it", "ro", "hu", "cs", "nl", "fi", "hr", "sk", "sl", "et", "lt"]  # 16 ASR source langs
S2S_TGT_CANDIDATES = S2S_SRC + ["pt", "bg", "el", "lv", "mt", "sv", "da"]                                   # 23 argparse targets; realized set discovered by --probe
HUMAN_TGT = {"en", "fr", "es"}                                                                              # only these have target transcripts (--use-annotated-target)
YEARS = list(range(2009, 2021))
S3_PREFIX = "dev2/staging/voxpopuli_s2s"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def head(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            return r.status, int(r.headers.get("Content-Length") or 0)
    except Exception as e:
        return getattr(e, "code", 0), 0


# ------------------------------------------------------------------ S3 (standalone boto3; VPS need not have mmcodec)
def s3_client():
    import boto3
    from botocore.config import Config
    ak = os.environ.get("S3_ACCESS_KEY") or os.environ.get("AWS_ACCESS_KEY_ID")
    sk = os.environ.get("S3_SECRET_KEY") or os.environ.get("AWS_SECRET_ACCESS_KEY")
    ep = os.environ.get("S3_ENDPOINT")
    if not ak or not sk:
        sys.exit("missing S3 creds: set S3_ACCESS_KEY / S3_SECRET_KEY (or AWS_*) in the VPS env")
    return boto3.client("s3", endpoint_url=ep, region_name="us-east-1", aws_access_key_id=ak,
                        aws_secret_access_key=sk, config=Config(retries={"max_attempts": 10, "mode": "adaptive"}))


BUCKET = os.environ.get("S3_BUCKET", "")


def s3_exists(s3, key):
    try:
        s3.head_object(Bucket=BUCKET, Key=key); return True
    except Exception:
        return False


# ------------------------------------------------------------------ voxpopuli repo driver
def run_repo(repo, module, args, retries=3):
    """Run `python -m voxpopuli.<module> ...` from the repo root; retry (the archived scripts have no resume)."""
    cmd = [sys.executable, "-m", f"voxpopuli.{module}", *args]
    for i in range(retries):
        log(f"  $ {' '.join(cmd)}  (try {i+1}/{retries})")
        p = subprocess.run(cmd, cwd=repo)
        if p.returncode == 0:
            return True
        log(f"  !! exit {p.returncode}; {'retrying' if i < retries-1 else 'giving up'}")
        time.sleep(5)
    return False


def marker(root, name):
    return os.path.join(root, "_markers", name)


def done(root, name):
    return os.path.exists(marker(root, name))


def mark(root, name):
    os.makedirs(os.path.join(root, "_markers"), exist_ok=True)
    open(marker(root, name), "w").close()


def ensure_audio(repo, root, subset, tag):
    """download_audios --subset <subset> into raw_audios/, once (per-language marker)."""
    if done(root, f"dl_{tag}"):
        log(f"  audio '{tag}' already downloaded (marker)"); return True
    ok = run_repo(repo, "download_audios", ["--root", root, "--subset", subset])
    if ok:
        mark(root, f"dl_{tag}")
    return ok


# ------------------------------------------------------------------ repack: per-source n-way hub parquet
def _read_tsv_gz_local(path, delim):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split(delim)
        for line in f:
            parts = line.rstrip("\n").split(delim)
            if len(parts) == len(header):
                rows.append(dict(zip(header, parts)))
    return rows


def _read_tsv(path, delim="\t"):
    if not os.path.exists(path):
        return []
    return _read_tsv_gz_local(path, delim)


def _ogg_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def repack_source(s3, root, src, targets, rows_per_shard=128, dry=False):
    """Build hub rows for one SOURCE lang and upload parquet shards. Returns (n_hubs, n_targets_total)."""
    import pyarrow as pa, pyarrow.parquet as pq

    td = os.path.join(root, "transcribed_data", src)
    # 1) source transcripts + audio paths, indexed by asr id
    src_txt, src_ogg = {}, {}
    for split in ("train", "dev", "test"):
        for r in _read_tsv(os.path.join(td, f"asr_{split}.tsv")):
            src_txt[r["id"]] = r.get("raw_text") or r.get("normalized_text") or ""
    for dirpath, _, files in os.walk(td):
        for fn in files:
            if fn.endswith(".ogg") and os.sep + src + os.sep in dirpath + os.sep:
                pass  # source oggs live directly under td/<year>/; targets under td/<tgt>/<year>/
    for yr in os.listdir(td) if os.path.isdir(td) else []:
        yd = os.path.join(td, yr)
        if yr.isdigit() and os.path.isdir(yd):
            for fn in os.listdir(yd):
                if fn.endswith(".ogg"):
                    src_ogg[fn[:-4]] = os.path.join(yd, fn)

    # 2) gather interpretations per src_id across all targets
    hubs = defaultdict(lambda: {"targets": []})
    matched = unmatched = 0
    for tgt in targets:
        manifest = os.path.join(td, tgt, "s2s_ref.tsv" if tgt in HUMAN_TGT else "s2s.tsv")
        for r in _read_tsv(manifest):
            src_id, tgt_id = r.get("src_id", ""), r.get("tgt_id", "")
            # locate target ogg: transcribed_data/<src>/<tgt>/<year>/<tgt_id>.ogg
            yr = tgt_id.split("-")[0][:4] if "-" in tgt_id else ""
            tpath = os.path.join(td, tgt, yr, f"{tgt_id}.ogg")
            if not os.path.exists(tpath):
                unmatched += 1; continue
            h = hubs[src_id]
            h["src_id"] = src_id; h["src_text"] = r.get("src_text", ""); h["src_speaker_id"] = r.get("src_speaker_id", "")
            h["targets"].append({"lang": tgt, "tgt_id": tgt_id, "transcript": r.get("tgt_text", "") or "", "_path": tpath})
            matched += 1

    # 3) attach source audio; keep only hubs whose source ogg is present
    schema = pa.schema([
        ("src_id", pa.string()), ("source_lang", pa.string()),
        ("source_audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        ("source_transcript", pa.string()), ("source_speaker_id", pa.string()), ("year", pa.string()),
        ("targets", pa.list_(pa.struct([
            ("lang", pa.string()), ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
            ("transcript", pa.string()), ("tgt_id", pa.string())]))),
    ])
    buf, shard, n_hubs, n_tgt = [], 0, 0, 0

    def flush():
        nonlocal buf, shard
        if not buf:
            return
        key = f"{S3_PREFIX}/{src}/{src}_{shard:04d}.parquet"
        if not dry:
            tbl = pa.Table.from_pylist(buf, schema=schema)
            sink = io.BytesIO(); pq.write_table(tbl, sink, row_group_size=len(buf)); sink.seek(0)
            s3.upload_fileobj(sink, BUCKET, key)
        log(f"  wrote {key}  ({len(buf)} hubs)")
        buf, shard = [], shard + 1

    def find_src_ogg(src_id):
        if src_id in src_ogg:
            return src_ogg[src_id]
        # tolerate id-format drift: try the trailing utterance id and a suffix match
        for k, v in src_ogg.items():
            if k.endswith(src_id) or src_id.endswith(k):
                return v
        return None

    for src_id, h in hubs.items():
        sp = find_src_ogg(src_id)
        if sp is None or not h["targets"]:
            continue
        yr = src_id.split("-")[0][:4] if "-" in src_id else (os.path.basename(os.path.dirname(sp)))
        row = {
            "src_id": src_id, "source_lang": src,
            "source_audio": {"bytes": _ogg_bytes(sp), "path": os.path.basename(sp)},
            "source_transcript": src_txt.get(src_id, h.get("src_text", "")), "source_speaker_id": h.get("src_speaker_id", ""),
            "year": yr,
            "targets": [{"lang": t["lang"], "audio": {"bytes": _ogg_bytes(t["_path"]), "path": os.path.basename(t["_path"])},
                         "transcript": t["transcript"], "tgt_id": t["tgt_id"]} for t in h["targets"]],
        }
        buf.append(row); n_hubs += 1; n_tgt += len(h["targets"])
        if len(buf) >= rows_per_shard:
            flush()
    flush()
    log(f"  repack {src}: {n_hubs} hubs, {n_tgt} interpretations · segment match {matched} ok / {unmatched} missing"
        f" · src-ogg match {'OK' if n_hubs else 'ZERO (id-format mismatch? inspect td)'}")
    return n_hubs, n_tgt


def cleanup_source(root, src):
    import shutil
    td = os.path.join(root, "transcribed_data", src)
    if os.path.isdir(td):
        shutil.rmtree(td, ignore_errors=True)
        log(f"  cleaned local segments for source {src}")


# ------------------------------------------------------------------ orchestration
def discover_targets():
    """Realized S2S targets = those whose s2s_<tgt>.tsv.gz manifest is served (200)."""
    out = []
    for t in S2S_TGT_CANDIDATES:
        sfx = "_ref" if t in HUMAN_TGT else ""
        st, sz = head(f"{BASE}/annotations/s2s/s2s_{t}{sfx}.tsv.gz")
        if st == 200 and sz > 0:
            out.append(t)
    return out


def probe(sources, targets):
    log(f"sources: {sources}")
    log(f"realized targets (manifest 200): {targets}")
    total = 0
    # source (original) audio once + each target audio once
    units = [("original", "asr")] + [(t, t) for t in targets]
    for lang, _ in units:
        sz = sum(head(f"{BASE}/audios/{lang}_{y}.tar")[1] for y in YEARS)
        total += sz
        log(f"  audio {lang:9s}: {sz/1e9:6.1f} GB across {len(YEARS)} years")
    log(f"TOTAL transient download ~= {total/1e9:.0f} GB (stream-and-delete). Recommend a 500 GB volume.")
    log("note: staged parquet on S3 ~= 300-400 GB (segments only); deleted after tokenization.")


def delete_raw(root, lang):
    import shutil
    p = os.path.join(root, "raw_audios", "original" if lang == "original" else lang)
    if os.path.isdir(p):
        shutil.rmtree(p, ignore_errors=True); log(f"  deleted raw audio '{lang}' (freed disk)")


# The job runs in 3 phases so raw audio is downloaded ONCE and deleted as soon as it's segmented,
# keeping peak disk ~= (all segments) + (one raw language) instead of the full ~1.2 TB of raw tars.
def phase_sources(repo, root, sources):
    """Phase 1: segment SOURCE audio (get_asr_data) from the shared 'original' tars, then drop them."""
    if done(root, "phase1_sources"):
        log("phase 1 (source segments) already done"); return
    if not ensure_audio(repo, root, "asr", "original"):
        sys.exit("!! source 'original' audio download failed")
    for src in sources:
        if not done(root, f"asr_{src}"):
            log(f"  segmenting source {src}")
            if run_repo(repo, "get_asr_data", ["--root", root, "--lang", src]):
                mark(root, f"asr_{src}")
    delete_raw(root, "original")
    mark(root, "phase1_sources")


def phase_targets(repo, root, sources, targets):
    """Phase 2: for each TARGET, download its raw audio once, segment every src->tgt direction, then drop it."""
    for tgt in targets:
        if done(root, f"tgt_{tgt}"):
            log(f"target {tgt} already segmented"); continue
        log(f"=== target {tgt}: downloading raw + segmenting all sources ===")
        if not ensure_audio(repo, root, tgt, tgt):
            log(f"  !! target {tgt} audio failed; skipping"); continue
        for src in sources:
            if src == tgt or done(root, f"s2s_{src}_{tgt}"):
                continue
            args = ["--root", root, "--source-lang", src, "--target-lang", tgt]
            if tgt in HUMAN_TGT:
                args.append("--use-annotated-target")
            if run_repo(repo, "get_s2s_data", args):
                mark(root, f"s2s_{src}_{tgt}")
        delete_raw(root, tgt)                                  # stream-delete: raw no longer needed once segmented
        mark(root, f"tgt_{tgt}")


def phase_repack(s3, root, sources, targets, dry, keep_local):
    """Phase 3: build per-source n-way hub parquet from the segments, upload to S3, delete segments."""
    for src in sources:
        if not dry and s3_exists(s3, f"{S3_PREFIX}/{src}/_DONE"):
            log(f"repack {src}: already on S3 (skip)"); continue
        log(f"=== repack source {src} ===")
        n_hubs, _ = repack_source(s3, root, src, [t for t in targets if t != src], dry=dry)
        if n_hubs and not dry:
            s3.put_object(Bucket=BUCKET, Key=f"{S3_PREFIX}/{src}/_DONE", Body=str(n_hubs).encode())
        if not keep_local:
            cleanup_source(root, src)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voxpopuli-repo", default="./voxpopuli", help="path to the cloned facebookresearch/voxpopuli repo")
    ap.add_argument("--root", default=os.environ.get("VP_WORKDIR"), required=not os.environ.get("VP_WORKDIR"), help="work dir (raw_audios/ + transcribed_data/ live here); or set env VP_WORKDIR")
    ap.add_argument("--sources", nargs="+", default=["all"], help="source langs (or 'all')")
    ap.add_argument("--targets", nargs="+", default=["all"], help="target langs (or 'all' = discovered realized set)")
    ap.add_argument("--one-direction", nargs=2, metavar=("SRC", "TGT"), help="stage a SINGLE direction end-to-end (validation)")
    ap.add_argument("--probe", action="store_true", help="CDN 200-check + plan + volume estimate, then exit")
    ap.add_argument("--keep-local", action="store_true", help="do not delete local segments after upload (debug)")
    ap.add_argument("--dry", action="store_true", help="segment but do NOT upload to S3 (local repack test)")
    ap.add_argument("--yes", action="store_true", help="required to actually run (guards the long job)")
    a = ap.parse_args()

    targets = discover_targets() if a.targets == ["all"] else a.targets
    sources = S2S_SRC if a.sources == ["all"] else a.sources

    if a.probe:
        probe(sources, targets); return

    if not os.path.isdir(a.voxpopuli_repo):
        sys.exit(f"voxpopuli repo not found at {a.voxpopuli_repo} — clone it (see the setup block in this file's docstring)")
    os.makedirs(a.root, exist_ok=True)
    s3 = None if a.dry else s3_client()

    if a.one_direction:
        src, tgt = a.one_direction
        if not a.yes:
            sys.exit("pass --yes to run")
        log(f"ONE-DIRECTION test: {src} -> {tgt}")
        ensure_audio(a.voxpopuli_repo, a.root, "asr", "original")
        if not done(a.root, f"asr_{src}"):
            run_repo(a.voxpopuli_repo, "get_asr_data", ["--root", a.root, "--lang", src]) and mark(a.root, f"asr_{src}")
        if ensure_audio(a.voxpopuli_repo, a.root, tgt, tgt):
            gargs = ["--root", a.root, "--source-lang", src, "--target-lang", tgt]
            if tgt in HUMAN_TGT:
                gargs.append("--use-annotated-target")
            run_repo(a.voxpopuli_repo, "get_s2s_data", gargs) and mark(a.root, f"s2s_{src}_{tgt}")
        repack_source(s3, a.root, src, [tgt], dry=a.dry)
        log("one-direction test complete — inspect the segment/src-ogg match counts above before the full run "
            "(--one-direction keeps raw audio for inspection; the full run stream-deletes it).")
        return

    if not a.yes:
        probe(sources, targets)
        sys.exit("\n[plan only] pass --yes to start the full staging run.")
    phase_sources(a.voxpopuli_repo, a.root, sources)                       # segment sources, drop 'original'
    phase_targets(a.voxpopuli_repo, a.root, sources, targets)              # per target: download, segment, drop
    phase_repack(s3, a.root, sources, targets, a.dry, a.keep_local)        # per source: hub parquet -> S3
    log("ALL SOURCES STAGED.")


if __name__ == "__main__":
    main()
