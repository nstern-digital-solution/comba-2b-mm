"""High-level tier: MMTokenizer -- batteries-included, LOCAL files only.

For demos, smoke tests, and round-trip inspection. Wires the text + image
(+ optional audio/video) codecs with defaults and resolves media from a local
directory laid out like the corpus (`<media_dir>/<sha[:2]>/<sha>.<ext>`).

For the corpus-scale, S3-backed, batched path use the low tier (UnifiedCodec +
the per-modality codecs) directly -- that's what pretokenize.py drives.

    mm = MMTokenizer.default()                       # text + image
    ids = mm.encode_text("hello")
    ids = mm.encode_image("cat.jpg", level=2)
    ids = mm.encode_doc(open("doc.txt").read(), media_dir="media/")   # uniform random levels
    segs = mm.decode_doc(ids)                         # structured segments
    media = mm.render(segs, size=512)                 # actually decode image bytes
"""
from __future__ import annotations

import numpy as np

from .spec import MMSpec
from .text import TextCodec
from .image import ImageCodec
from .unified import UnifiedCodec
from . import document as doc


class MMTokenizer:
    def __init__(self, codec: UnifiedCodec, *, image_size: int = 512, seed: int = 0):
        self.codec = codec
        self.spec = codec.spec
        self.image_size = image_size
        self.rng = np.random.default_rng(seed)

    @classmethod
    def default(cls, tokenizer_json="tokenizer.json",   # release: image_ckpt default is None (published flux2-1d-tokenizer)
                image_ckpt=None,
                quality_levels="quality_levels.json", device=None,
                with_image=True, **kw):
        import os
        spec = MMSpec.from_calibration(quality_levels) if os.path.exists(quality_levels) else MMSpec()
        img = ImageCodec.from_pretrained(image_ckpt, device=device) if with_image else None
        codec = UnifiedCodec(spec, text=TextCodec(tokenizer_json), image=img)
        return cls(codec, **kw)

    # ------------------------------------------------------------- encode
    def encode_text(self, s: str) -> np.ndarray:
        return self.codec.assemble([self.codec.text_block(self.codec.text.encode(s))])

    def encode_image(self, path: str, level: int = 0) -> np.ndarray:
        from . import preprocess
        x, res = preprocess.load(path)            # closest-of-9 resolution + crop
        full = self.codec.image.encode(x)
        return self.codec.assemble([self.codec.image_block(full, level, res)])

    def _random_level(self) -> int:
        return int(self.rng.integers(len(self.spec.image_levels)))

    def encode_doc(self, text: str, media_dir: str | None = None,
                   level="random") -> np.ndarray:
        """Parse markers; encode text + local media into one stream. `level` is
        'random' (uniform per image, the pretraining policy) or a fixed int.
        Media whose modality has no wired codec is skipped."""
        blocks = []
        for kind, payload in doc.segments(text):
            if kind == "text":
                blocks.append(self.codec.text_block(self.codec.text.encode(payload)))
            elif kind == "image" and self.codec.image is not None:
                from . import preprocess
                path = doc.resolve_local(media_dir, payload) if media_dir else payload
                if path is None:
                    continue
                x, res = preprocess.load(path)
                full = self.codec.image.encode(x)
                L = self._random_level() if level == "random" else int(level)
                blocks.append(self.codec.image_block(full, L, res))
            # audio/video: wire codecs + a reader to enable (see low tier)
        return self.codec.assemble(blocks)

    # ------------------------------------------------------------- decode
    def decode_doc(self, ids):
        return self.codec.decode_document(ids)

    def render(self, segs):
        """Materialize segments: text -> str, image -> (1,3,H,W) tensor decoded at
        the resolution recorded in the stream."""
        out = []
        for seg in segs:
            if seg[0] == "text":
                out.append(("text", self.codec.text.decode(seg[1])))
            elif seg[0] == "image":
                _, level, res, local = seg
                w, h = self.spec.resolution(res)
                out.append(("image", self.codec.image.decode(local, w, h)))
            else:
                out.append(seg)              # audio/video: needs those codecs wired
        return out
