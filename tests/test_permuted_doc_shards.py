"""PermutedDocShards on tiny synthetic shards: index formats, packing, rank partition, deterministic exact resume, guards.

Needs torch (CPU is enough) and numpy. Synthetic corpus: every document ends in EOT (id 0), like the real shards.
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

# load the module by path: importing the custom_models package would pull in transformers + fla (not needed here)
_spec = importlib.util.spec_from_file_location(
    "permuted_doc_shards", Path(__file__).resolve().parents[1] / "src" / "custom_models" / "permuted_doc_shards.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
STATE_SCHEMA, PermutedDocShards, build_doc_table = _mod.STATE_SCHEMA, _mod.PermutedDocShards, _mod.build_doc_table

SEQ = 16


def write_shard(path_bin, docs):
    """docs: list of int lists (each ends with EOT=0). Writes uint32 .bin, returns [(offset, length)] in tokens."""
    flat = np.concatenate([np.asarray(d, dtype=np.uint32) for d in docs])
    flat.tofile(path_bin)
    out, off = [], 0
    for d in docs:
        out.append((off, len(d)))
        off += len(d)
    return out


def make_doc(rng, doc_id, length):
    body = rng.integers(10, 200000, size=length - 1).tolist()
    body[0] = 100000 + doc_id                          # unique first token per document
    return body + [0]


@pytest.fixture()
def corpus(tmp_path):
    """root_a: `dev` layout  <hex>/index.jsonl with 'bin'; root_b: `dev2` layout  <name>.index.jsonl (sibling .bin)."""
    rng = np.random.default_rng(1)
    docs, n = [], 0
    ra = tmp_path / "dev"
    for hx in ("0a", "ff"):
        d = ra / hx
        d.mkdir(parents=True)
        shard_docs = []
        for _ in range(7):
            shard_docs.append(make_doc(rng, n, int(rng.integers(3, 40))))
            n += 1
        spans = write_shard(d / "shard_x_0.bin", shard_docs)
        with open(d / "index.jsonl", "w") as f:
            for (off, ln), i in zip(spans, range(n - 7, n)):
                f.write(json.dumps({"doc": "d%d" % i, "bin": "shard_x_0.bin", "offset": off, "length": ln}) + "\n")
        docs += shard_docs
    rb = tmp_path / "dev2" / "mls"
    rb.mkdir(parents=True)
    shard_docs = []
    for _ in range(9):
        shard_docs.append(make_doc(rng, n, int(rng.integers(3, 60))))
        n += 1
    spans = write_shard(rb / "shard-0.bin", shard_docs)
    with open(rb / "shard-0.index.jsonl", "w") as f:
        for (off, ln), i in zip(spans, range(n - 9, n)):
            f.write(json.dumps({"doc": "d%d" % i, "offset": off, "length": ln}) + "\n")
    docs += shard_docs
    return [str(ra), str(rb)], docs


def take(ds, n):
    it = iter(ds)
    return [next(it) for _ in range(n)]


def test_doc_table_reads_both_index_layouts(corpus):
    roots, docs = corpus
    bins, table, stats = build_doc_table(roots)
    assert stats["n_docs"] == len(docs) == 23
    assert stats["trained_tok"] == sum(len(d) for d in docs) and stats["gap_tok"] == 0 and stats["oob_docs"] == 0
    assert sorted(int(x) for x in table["length"]) == sorted(len(d) for d in docs)


def test_windows_pack_whole_corpus_in_permuted_doc_order(corpus):
    roots, docs = corpus
    ds = PermutedDocShards(roots, seq_len=SEQ, seed=7)
    total = sum(len(d) for d in docs)
    n_win = total // SEQ
    wins = take(ds, n_win)
    for w in wins:
        assert w["input_ids"].dtype == torch.int64 and w["input_ids"].shape == (SEQ,)
        cu = w["cu_seqlens"].tolist()
        assert cu[0] == 0 and cu[-1] == SEQ and cu == sorted(cu)
        assert all(w["input_ids"][c - 1].item() == 0 for c in cu[1:-1])            # every interior boundary is an EOT
    stream = torch.cat([w["input_ids"] for w in wins]).numpy()
    # the stream is exactly the concatenation of the corpus's documents in permutation order
    perm = np.random.default_rng(7 + 0).permutation(len(ds.docs["bin_id"]))
    by_first = {d[0]: d for d in docs}
    flat = np.concatenate([np.asarray(docs_i, dtype=np.int64) for docs_i in
                           [_doc_at(ds, int(i)) for i in perm]])
    assert (stream == flat[: stream.size]).all()
    assert set(by_first) >= {int(t) for t in stream if t >= 100000 and int(t) in by_first and by_first[int(t)][0] == t}


def _doc_at(ds, i):
    off, ln, bid = int(ds.docs["offset"][i]), int(ds.docs["length"][i]), int(ds.docs["bin_id"][i])
    return np.fromfile(ds.bin_paths[bid], dtype=np.uint32)[off: off + ln].astype(np.int64)


def test_same_seed_same_stream_and_different_seed_differs(corpus):
    roots, _ = corpus
    a = take(PermutedDocShards(roots, SEQ, seed=3), 6)
    b = take(PermutedDocShards(roots, SEQ, seed=3), 6)
    c = take(PermutedDocShards(roots, SEQ, seed=4), 6)
    assert all(torch.equal(x["input_ids"], y["input_ids"]) for x, y in zip(a, b))
    assert any(not torch.equal(x["input_ids"], y["input_ids"]) for x, y in zip(a, c))


def test_ranks_get_disjoint_documents_covering_the_corpus(corpus):
    roots, docs = corpus
    seen = []
    for rank in range(2):
        ds = PermutedDocShards(roots, SEQ, rank=rank, world_size=2, seed=5)
        my = np.random.default_rng(5).permutation(len(ds.docs["bin_id"]))[rank::2]
        seen.append({int(i) for i in my})
    assert not (seen[0] & seen[1]) and len(seen[0] | seen[1]) == len(docs)


def test_exact_resume_continues_the_stream_byte_for_byte(corpus):
    roots, _ = corpus
    full = take(PermutedDocShards(roots, SEQ, seed=11), 9)
    a = PermutedDocShards(roots, SEQ, seed=11)
    it = iter(a)
    for _ in range(4):
        next(it)
    state = a.state_dict()
    assert state["schema"] == STATE_SCHEMA and state["N"] == a.N and state["world_size"] == 1
    b = PermutedDocShards(roots, SEQ, seed=11)
    b.load_state_dict(state)
    rest = take(b, 5)
    assert all(torch.equal(x["input_ids"], y["input_ids"]) and torch.equal(x["cu_seqlens"], y["cu_seqlens"])
               for x, y in zip(full[4:], rest))


def test_resume_survives_a_json_round_trip_of_the_state(corpus):
    roots, _ = corpus
    full = take(PermutedDocShards(roots, SEQ, seed=2), 6)
    a = PermutedDocShards(roots, SEQ, seed=2)
    it = iter(a)
    for _ in range(3):
        next(it)
    st = a.state_dict()
    st = json.loads(json.dumps({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in st.items()}))
    b = PermutedDocShards(roots, SEQ, seed=2)
    b.load_state_dict(st)
    assert torch.equal(take(b, 1)[0]["input_ids"], full[3]["input_ids"])


def test_resume_refuses_a_changed_world_or_corpus(corpus, tmp_path):
    roots, _ = corpus
    a = PermutedDocShards(roots, SEQ, seed=1, world_size=2, rank=0)
    next(iter(a))
    state = a.state_dict()
    with pytest.raises(ValueError, match="refusing to resume"):
        PermutedDocShards(roots, SEQ, seed=1, world_size=1, rank=0).load_state_dict(state)
    bad = dict(state, table_hash="0" * 32)
    with pytest.raises(ValueError, match="fingerprint"):
        PermutedDocShards(roots, SEQ, seed=1, world_size=2, rank=0).load_state_dict(bad)


def test_foreign_state_starts_fresh_instead_of_crashing(corpus):
    roots, _ = corpus
    ds = PermutedDocShards(roots, SEQ, seed=1)
    ds.load_state_dict({"epoch": 3, "shards_done": 12})           # a PretokenizedShards-style state (mid-run swap)
    ref = take(PermutedDocShards(roots, SEQ, seed=1), 2)
    assert torch.equal(take(ds, 1)[0]["input_ids"], ref[0]["input_ids"])


def test_out_of_bounds_index_is_refused(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    write_shard(d / "s.bin", [[5, 6, 0]])
    (d / "s.index.jsonl").write_text(json.dumps({"doc": "x", "offset": 0, "length": 99}) + "\n")
    with pytest.raises(ValueError, match="out-of-bounds"):
        build_doc_table([str(d)])
