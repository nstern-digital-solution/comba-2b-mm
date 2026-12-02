"""index_obelics.py — stream OBELICS and emit self-contained multimodal docs to S3 (dev2/), METADATA-ONLY.

Each output doc: dev2/docs/<sha[:2]>/<sha>.json =
    {"text": "<interleaved text with [IMG:<mediasha>] markers>", "media": {"<mediasha>": "<image_url>"}}

No images are downloaded here — only URLs are recorded. The fleet worker fetches each URL at TOKENIZE time
(fetch-at-tokenize), so nothing is bulk-staged. Natural interleave order (OBELICS is already image-text docs).

  python index_obelics.py --dry --limit 5           # validate conversion, no writes
  python index_obelics.py --config opt_out_docs_removed_2023_07_12 --limit 10000000   # real run -> S3
"""
import argparse, hashlib, json
from datasets import load_dataset

REPO_ID = "HuggingFaceM4/OBELICS"


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def to_doc(row):
    """OBELICS row -> (doc_sha, {text, media}) or None if not usable (no image / no text)."""
    texts, images = row.get("texts") or [], row.get("images") or []
    parts, media = [], {}
    for i in range(max(len(texts), len(images))):
        img = images[i] if i < len(images) else None
        txt = texts[i] if i < len(texts) else None
        if img:
            h = sha(img); parts.append(f"[IMG:{h}]"); media[h] = img
        elif txt and txt.strip():
            parts.append(txt.strip())
    text = "\n".join(parts)
    if not media or not any(p and not p.startswith("[IMG:") for p in parts):
        return None                                  # need >=1 image AND some real text
    try:
        url = json.loads(row.get("general_metadata") or "{}").get("url") or text[:200]
    except Exception:
        url = text[:200]
    return sha(url), {"text": text, "media": media}   # doc id from source url -> stable across reruns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="max docs (0 = all)")
    ap.add_argument("--config", default=None, help="OBELICS config, e.g. opt_out_docs_removed_2023_07_12")
    ap.add_argument("--out", default="dev2/docs", help="S3 docs prefix")
    ap.add_argument("--dry", action="store_true", help="print first docs + counts, no S3 writes")
    a = ap.parse_args()

    args = [REPO_ID] + ([a.config] if a.config else [])
    ds = load_dataset(*args, split="train", streaming=True)
    s3 = BUCKET = None
    if not a.dry:
        from mmcodec.s3util import client, BUCKET as B
        s3, BUCKET = client(), B

    n = imgs = skipped = shown = 0
    for row in ds:
        r = to_doc(row)
        if not r:
            skipped += 1; continue
        dsha, doc = r
        body = json.dumps(doc, ensure_ascii=False)
        if a.dry:
            if shown < 3:
                print(f"\n--- doc {dsha[:12]}  ({len(doc['media'])} images, {len(doc['text'])} chars) ---")
                print(doc["text"][:420] + ("…" if len(doc["text"]) > 420 else ""))
                print("media:", list(doc["media"].items())[:2]); shown += 1
        else:
            s3.put_object(Bucket=BUCKET, Key=f"{a.out}/{dsha[:2]}/{dsha}.json", Body=body.encode("utf-8"))
        n += 1; imgs += len(doc["media"])
        if n % 2000 == 0:
            print(f"  {n} docs, {imgs} image refs, {skipped} skipped", flush=True)
        if a.limit and n >= a.limit:
            break
    print(f"\nDONE: {n} docs, {imgs} image refs, {skipped} skipped "
          + ("(dry — nothing written)" if a.dry else f"-> s3://.../{a.out}"))


if __name__ == "__main__":
    main()
