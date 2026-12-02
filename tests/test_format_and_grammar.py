"""Tokenizer, token spec, chat/base document layout and image/audio grammar. Needs numpy + tokenizers only (no torch)."""
import numpy as np
import pytest

from comba2b_infer import ASSETS
from comba2b_infer import format as F
from comba2b_infer.engine import Engine, Settings

TOK = F.load_tokenizer()
SPEC = F.load_spec()


# ----------------------------------------------------------------------------------------------- spec / tokenizer
def test_vocab_layout():
    assert F.TEXT_VOCAB == 131072 and F.IMAGE_CODES == 65536 and F.AUDIO_CODES == 4096
    assert F.TOTAL_VOCAB == 200704 == SPEC.total_vocab
    assert (SPEC.image_base, SPEC.audio_base) == (131072, 196608)
    assert (F.IMAGE_BASE, F.AUDIO_BASE) == (131072, 196608)
    assert (SPEC.BOS, SPEC.EOT if hasattr(SPEC, "EOT") else 0) == (9, 0)
    assert SPEC.image_levels == (8, 16, 32, 128, 1024)
    assert len(SPEC.resolutions) == 9 and SPEC.resolutions[0] == (256, 256) and SPEC.resolutions[-1] == (768, 768)
    # structural tokens are distinct ids inside the text space (reserved slots)
    ids = [SPEC.BOI, SPEC.EOI, SPEC.BOA, SPEC.EOA, SPEC.BOV, SPEC.EOV, SPEC.BOS]
    assert len(set(ids)) == len(ids) and all(0 <= i < F.TEXT_VOCAB for i in ids)
    assert (SPEC.BOI, SPEC.EOI, SPEC.BOA, SPEC.EOA) == (3, 4, 5, 6)


def test_real_tokenizer_not_stub():
    assert TOK.get_vocab_size() == 131072
    from tokenizers import Tokenizer
    stub = Tokenizer.from_file(str(ASSETS / "tokenizer.json"))
    assert stub.get_vocab_size() > 256


def test_role_ids_match_tokenizer():
    assert TOK.encode("user\n", add_special_tokens=False).ids == F.ROLE_IDS["user"] == [19271, 265]
    assert TOK.encode("assistant\n", add_special_tokens=False).ids == F.ROLE_IDS["assistant"] == [822, 54828, 265]
    assert TOK.token_to_id("<|reserved_13|>") == F.TURN_START == 16
    assert TOK.token_to_id("<|reserved_14|>") == F.TURN_END == 17
    assert TOK.token_to_id("<|endoftext|>") == F.EOT == 0


def test_text_round_trip():
    for s in ["The capital of France is Paris.", "Grüße aus Frankfurt! 你好 \n\n tabs\tand  spaces"]:
        ids = TOK.encode(s, add_special_tokens=False).ids
        assert all(0 <= i < F.TEXT_VOCAB for i in ids)
        assert TOK.decode(ids) == s or TOK.decode(ids).strip() == s.strip()


def test_stream_decoder_matches_full_decode():
    ids = TOK.encode("Grüße aus Frankfurt, 你好世界", add_special_tokens=False).ids
    dec, out = F.StreamDecoder(TOK), ""
    for i in ids:
        out += dec.push(i)
    out += dec.flush()
    assert out == TOK.decode(ids)


def test_default_format():
    assert F.default_format("fmorgens/comba-2b-mm-sft-v1") == "chat"
    assert F.default_format("fmorgens/comba-2b-mm-step-96038") == "base"


# ----------------------------------------------------------------------------------------------- documents
def text_turn(role, s):
    return {"role": role, "parts": [{"type": "text", "text": s}]}


def test_chat_layout_single_turn():
    q = TOK.encode("What is the capital of France?", add_special_tokens=False).ids
    ids = F.build_document(TOK, SPEC, [text_turn("user", "What is the capital of France?")], "chat")
    assert ids == [16, 19271, 265, *q, 17, 16, 822, 54828, 265]       # no BOS; open assistant header
    assert SPEC.BOS not in ids


def test_chat_layout_multi_turn():
    turns = [text_turn("user", "Hi"), text_turn("assistant", "Hello!"), text_turn("user", "Bye")]
    ids = F.build_document(TOK, SPEC, turns, "chat")
    hi, hello, bye = (TOK.encode(s, add_special_tokens=False).ids for s in ("Hi", "Hello!", "Bye"))
    assert ids == [16, 19271, 265, *hi, 17, 16, 822, 54828, 265, *hello, 17, 16, 19271, 265, *bye, 17, 16, 822, 54828, 265]


def test_base_layout():
    p = TOK.encode("The capital of France is", add_special_tokens=False).ids
    assert F.build_document(TOK, SPEC, [text_turn("user", "The capital of France is")], "base") == [9, *p]
    sep = TOK.encode("\n\n", add_special_tokens=False).ids
    two = F.build_document(TOK, SPEC, [text_turn("user", "a"), text_turn("assistant", "b"), text_turn("user", "c")], "base")
    a, b, c = (TOK.encode(s, add_special_tokens=False).ids for s in "abc")
    assert two == [9, *a, *b, *sep, *c]


def test_document_errors():
    with pytest.raises(F.ChatFormatError):
        F.build_document(TOK, SPEC, [], "chat")
    with pytest.raises(F.ChatFormatError):
        F.build_document(TOK, SPEC, [text_turn("assistant", "x")], "chat")
    with pytest.raises(F.ChatFormatError):
        F.build_document(TOK, SPEC, [{"role": "user", "parts": []}], "chat")
    with pytest.raises(F.ChatFormatError):
        F.build_document(TOK, SPEC, [{"role": "user", "parts": [{"type": "video"}]}], "chat")


# ----------------------------------------------------------------------------------------------- media grammar
def fake_codes(k, start=0):
    return [(start + i * 7) % F.IMAGE_CODES for i in range(k)]


def test_image_block_grammar_and_parse():
    for level, k in enumerate(SPEC.image_levels):
        codes = fake_codes(k)
        blk = F.image_block_ids(SPEC, 4, level, codes)
        assert blk[0] == SPEC.BOI and blk[-1] == SPEC.EOI and len(blk) == k + 4
        assert blk[1] == SPEC.res_token(4) and blk[2] == SPEC.img_level_token(level)
        assert all(F.IMAGE_BASE <= t < F.IMAGE_BASE + F.IMAGE_CODES for t in blk[3:-1])
        (kind, d), = F.parse_blocks(SPEC, blk)
        assert kind == "image" and d["res"] == 4 and d["level"] == level and d["codes"] == codes and d["closed"]


def test_image_block_rejects_wrong_length_or_range():
    with pytest.raises(F.ChatFormatError):
        F.image_block_ids(SPEC, 0, 0, fake_codes(7))
    with pytest.raises(F.ChatFormatError):
        F.image_block_ids(SPEC, 0, 0, [F.IMAGE_CODES] + [0] * 7)
    with pytest.raises(F.ChatFormatError):
        F.image_block_ids(SPEC, 9, 0, fake_codes(8))


def test_audio_block_grammar_and_parse():
    local = [0, 5, 4095]
    blk = F.audio_block_ids(SPEC, local)
    assert blk == [SPEC.BOA, 196608, 196613, 200703, SPEC.EOA]
    assert F.audio_block_ids(SPEC, [196608 + c for c in local]) == blk          # global ids accepted too
    (kind, d), = F.parse_blocks(SPEC, blk)
    assert kind == "audio" and d["codes"] == local and d["closed"]
    with pytest.raises(F.ChatFormatError):
        F.audio_block_ids(SPEC, [4096])
    with pytest.raises(F.ChatFormatError):
        F.audio_block_ids(SPEC, [])


def test_mixed_stream_parse():
    t = TOK.encode("see:", add_special_tokens=False).ids
    ids = t + F.image_block_ids(SPEC, 1, 0, fake_codes(8)) + t + F.audio_block_ids(SPEC, [1, 2])
    kinds = [k for k, _ in F.parse_blocks(SPEC, ids)]
    assert kinds == ["text", "image", "text", "audio"]


def test_user_upload_image_and_audio_in_chat_document():
    codes = fake_codes(1024)
    turns = [{"role": "user", "parts": [{"type": "image", "bytes": b"x"}, {"type": "text", "text": "Describe."}]}]
    ids = F.build_document(TOK, SPEC, turns, "chat", image_encoder=lambda raw: (codes, 4))
    blk = F.image_block_ids(SPEC, 4, 4, codes)
    d = TOK.encode("Describe.", add_special_tokens=False).ids
    assert ids == [16, 19271, 265, *blk, *d, 17, 16, 822, 54828, 265]
    turns = [{"role": "user", "parts": [{"type": "audio", "samples": np.zeros(2400, np.float32)}, {"type": "text", "text": "Transcribe."}]}]
    ids = F.build_document(TOK, SPEC, turns, "chat", audio_encoder=lambda x: [3, 4])
    assert ids[3:7] == [SPEC.BOA, 196611, 196612, SPEC.EOA]


# ----------------------------------------------------------------------------------------------- engine (scripted model)
V = F.TOTAL_VOCAB


class FakeCodec:
    image = audio = object()
    spec, tok = SPEC, TOK

    def __init__(self):
        self.decoded = []

    def encode_image(self, raw):
        return list(range(1024)), 4

    def encode_audio(self, x):
        return [7] * 30

    def decode_image(self, codes, w, h):
        self.decoded.append((len(codes), w, h))
        return np.zeros((h, w, 4), np.uint8)

    def decode_audio(self, codes):
        return np.zeros(320 * len(codes), np.float32)


class Script:
    """A stand-in model: each feed() returns logits whose argmax is the next scripted token (use temperature 0)."""

    def __init__(self, plan):
        self.plan, self.i, self.fed, self.ids, self.forwards = list(plan), 0, [], [], 0

    def session(self):
        return self

    def feed(self, tokens):
        self.fed.append(list(tokens))
        self.ids += list(tokens)
        self.forwards += 1
        lg = np.zeros(V, np.float32)
        lg[self.plan[self.i] if self.i < len(self.plan) else F.EOT] = 50.0
        self.i += 1
        return lg


def run(plan, turns, mode="auto", fmt="chat", **kw):
    model, codec = Script(plan), FakeCodec()
    eng = Engine(model, codec, fmt=fmt)
    st = Settings(temperature=0.0, **kw)
    return model, codec, list(eng.generate(turns, mode=mode, settings=st))


def test_engine_text_stops_on_turn_end_in_chat_and_eot_in_base():
    a = TOK.encode("Paris", add_special_tokens=False).ids
    turns = [text_turn("user", "Capital of France?")]
    m, _, segs = run([*a, 17, 99], turns, fmt="chat")
    assert "".join(s.text for s in segs if s.kind == "text") == "Paris"
    assert segs[-1].kind == "done" and segs[-1].data["stop_reason"] == "eot"
    assert m.fed[0] == F.build_document(TOK, SPEC, turns, "chat")                # the whole prompt is fed once
    _, _, segs = run([*a, 17, *a, F.EOT], turns, fmt="base")                     # 17 is no stop in the base layout
    assert segs[-1].data["stop_reason"] == "eot"
    assert "".join(s.text for s in segs if s.kind == "text").startswith("Paris")


def test_engine_image_mode_follows_grammar():
    level = 0
    k = SPEC.image_levels[level]
    plan = [SPEC.res_token(4), SPEC.img_level_token(level), *[F.IMAGE_BASE + 10 + i for i in range(k)], 17]
    m, codec, segs = run(plan, [text_turn("user", "a cat")], mode="image")
    img = [s for s in segs if s.kind == "image"][0]
    assert img.data["codes"] == [10 + i for i in range(k)] and (img.data["width"], img.data["height"]) == (512, 512)
    assert codec.decoded == [(k, 512, 512)]
    assert m.fed[0][-1] == SPEC.BOI                                              # the interface opened the block
    assert m.fed[1] == [SPEC.res_token(4)] and m.fed[2] == [SPEC.img_level_token(level)]
    assert m.fed[-1] == [F.IMAGE_BASE + 10 + k - 1, SPEC.EOI]                    # EOI appended by the grammar
    assert segs[-1].data["images"] == 1 and segs[-1].data["stop_reason"] == "eot"


def test_engine_image_mode_fixed_size_and_level_skip_header_sampling():
    plan = [*[F.IMAGE_BASE + i for i in range(16)], 17]
    m, codec, segs = run(plan, [text_turn("user", "x")], mode="image", res=0, level=1)
    assert codec.decoded == [(16, 256, 256)]
    assert m.fed[1] == [SPEC.res_token(0)] and m.fed[2] == [SPEC.img_level_token(1)]


def test_engine_speech_mode_stops_at_eoa():
    plan = [F.AUDIO_BASE + 1, F.AUDIO_BASE + 2, F.AUDIO_BASE + 3, SPEC.EOA, 17]
    m, _, segs = run(plan, [text_turn("user", "hello")], mode="speech")
    aud = [s for s in segs if s.kind == "audio"][0]
    assert aud.data["codes"] == [1, 2, 3] and aud.data["closed_by"] == "model" and aud.data["samples"].shape == (960,)
    assert m.fed[0][-1] == SPEC.BOA
    assert segs[-1].data["audio_codes"] == 3


def test_engine_model_opens_image_itself_in_auto_mode():
    k = SPEC.image_levels[0]
    plan = [SPEC.BOI, SPEC.res_token(0), SPEC.img_level_token(0), *[F.IMAGE_BASE + i for i in range(k)], 17]
    _, codec, segs = run(plan, [text_turn("user", "draw")], mode="auto")
    assert [s.kind for s in segs] == ["image", "done"] and codec.decoded == [(k, 256, 256)]


def test_sampling_top_p_and_argmax():
    from comba2b_infer import sampling as S
    rng = np.random.default_rng(0)
    lg = np.zeros(10, np.float32)
    lg[3] = 10.0
    cand = np.arange(10)
    assert S.pick(lg, cand, 0.0, 1.0, rng) == 3
    assert all(S.pick(lg, cand, 1.0, 0.5, rng) == 3 for _ in range(20))          # nucleus keeps only the dominant token
    tok, probs = S.choice(lg, [1, 3, 5], 1.0, 1.0, rng)
    assert probs[0][0] == 1 and probs[0][1] > 0.99
