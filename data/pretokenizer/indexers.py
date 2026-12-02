"""indexers.py — doc-construction for the audio datasets (Common Voice, VoxPopuli, CoVoST).

Each function turns one aligned record into the self-contained dev2 doc format:
    {"text": "<text with [AUDIO:<sha>] markers in the chosen order>", "media": {"<sha>": "<audio_ref>"}}
`audio_ref` is a source locator the worker resolves at tokenize time (fetch-at-tokenize; never staged).

Ordering is deterministic by a stable id (`hash(id) % k`) so the corpus is balanced across directions with
no RNG and reproducible reruns. Run `python indexers.py` for the self-test.
"""
import hashlib


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _bucket(idstr, k):
    return int(hashlib.sha256(idstr.encode()).hexdigest(), 16) % k


def _emit(elems, media):
    """elems: list of ('aud', sha) | ('txt', str). -> doc dict."""
    parts = [f"[AUDIO:{v}]" if kind == "aud" else v for kind, v in elems if (v and v.strip() if kind == "txt" else v)]
    return {"text": "\n".join(parts), "media": media}


# ---------------------------------------------------------------- Common Voice
def commonvoice_doc(rec):
    """audio<->text ASR pair -> 50/50 STT ([AUDIO] then text) / TTS (text then [AUDIO])."""
    a = sha(rec["audio_ref"]); media = {a: rec["audio_ref"]}; txt = rec["sentence"].strip()
    if _bucket(rec["id"], 2) == 0:
        return _emit([("aud", a), ("txt", txt)], media)          # STT
    return _emit([("txt", txt), ("aud", a)], media)              # TTS


# ---------------------------------------------------------------- CoVoST 2
# 3 values {audio_A, src_text, tgt_text} -> the 3! = 6 permutations, one per row.
_COVOST_PERMS = [
    ("A", "Ta", "Tb"),   # 0: audio -> src -> tgt   (ASR, then translate)
    ("A", "Tb", "Ta"),   # 1: audio -> tgt -> src   (speech translation)
    ("Ta", "A", "Tb"),   # 2: src -> audio -> tgt   (TTS)
    ("Ta", "Tb", "A"),   # 3: src -> tgt -> audio   (text MT A->B)
    ("Tb", "A", "Ta"),   # 4: tgt -> audio -> src   (cross-lingual text->speech)
    ("Tb", "Ta", "A"),   # 5: tgt -> src -> audio   (reverse MT B->A)
]

def covost_doc(rec):
    A = sha(rec["audio_ref"]); media = {A: rec["audio_ref"]}
    vals = {"A": ("aud", A), "Ta": ("txt", rec["sentence"].strip()), "Tb": ("txt", rec["translation"].strip())}
    perm = _COVOST_PERMS[_bucket(rec["id"], 6)]
    return _emit([vals[k] for k in perm], media)


# ---------------------------------------------------------------- VoxPopuli source-hub (n-way)
def voxpopuli_hub_doc(src, interps, max_targets=4):
    """src = {id, audio_ref, transcript, lang}; interps = [{audio_ref, transcript, lang}, ...] (may be empty).
    Builds ONE doc: source audio+transcript + up to `max_targets` interpretations (audio+transcript), joined
    on the shared source id. Rotates audio-first vs text-first by source id so both prediction directions
    are taught. Missing pieces are simply omitted (graceful degradation)."""
    media = {}
    def ref(rec):
        h = sha(rec["audio_ref"]); media[h] = rec["audio_ref"]; return h
    # deterministic target subset (rotate which langs when there are many)
    tgts = interps[:] if len(interps) <= max_targets else interps[_bucket(src["id"], max(1, len(interps))):][:max_targets] + interps[:max_targets]
    tgts = tgts[:max_targets]
    blocks = [[("aud", ref(src)), ("txt", src.get("transcript", ""))]]
    for t in tgts:
        blocks.append([("aud", ref(t)), ("txt", t.get("transcript", ""))])
    if _bucket(src["id"], 2) == 1:                              # text-first variant: flip each block
        blocks = [[b[1], b[0]] for b in blocks]
    elems = [e for blk in blocks for e in blk]
    return _emit(elems, media)


# ---------------------------------------------------------------- self-test
if __name__ == "__main__":
    from collections import Counter
    print("== Common Voice (50/50 STT/TTS) ==")
    cv = [{"id": f"cv_{i}", "sentence": f"Der schnelle Fuchs Nummer {i} springt.", "audio_ref": f"hf:cv/de/train/{i}"} for i in range(1000)]
    docs = [commonvoice_doc(r) for r in cv]
    stt = sum(1 for d in docs if d["text"].startswith("[AUDIO:"))
    print(f"  STT-first: {stt}/1000  TTS-first: {1000-stt}/1000  (want ~500/500)")
    for r in cv[:2]:
        d = commonvoice_doc(r); print("   ", repr(d["text"]), "| media", list(d["media"].values()))

    print("\n== CoVoST 2 (6 permutations) ==")
    cov = [{"id": f"cov_{i}", "sentence": f"The quick fox {i}.", "translation": f"Der schnelle Fuchs {i}.", "audio_ref": f"hf:covost/en_de/{i}"} for i in range(6000)]
    dist = Counter(_bucket(r["id"], 6) for r in cov)
    print(f"  permutation spread over 6000: {dict(sorted(dist.items()))}  (want ~1000 each)")
    for r in cov[:3]:
        print(f"   perm{_bucket(r['id'],6)}: {covost_doc(r)['text']!r}")

    print("\n== VoxPopuli source-hub (n-way) ==")
    src = {"id": "vp_src_42", "audio_ref": "hf:vp/es/2019/seg42.ogg", "transcript": "El zorro rápido salta.", "lang": "es"}
    interps = [{"audio_ref": f"hf:vp/es/{lg}/2019/seg42.ogg", "transcript": tx, "lang": lg}
               for lg, tx in [("de", "Der schnelle Fuchs springt."), ("fr", "Le renard rapide saute."), ("it", "La volpe veloce salta."), ("nl", "De snelle vos springt."), ("pl", "Szybki lis skacze.")]]
    d = voxpopuli_hub_doc(src, interps, max_targets=3)
    print(f"  hub: {len(d['media'])} audio clips (source + interpretations)")
    print("   text:\n     " + d["text"].replace("\n", "\n     "))
    print("   (empty-interps case still works:", bool(voxpopuli_hub_doc(src, [])["text"]), ")")
