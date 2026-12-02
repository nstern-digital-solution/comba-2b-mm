"""Single source of truth for the unified token space.

Flat int layout (the downstream model embeds exactly `total_vocab`):

    [ 0 .............. text_vocab )         text  (BPE + specials + reserved)
    [ text_vocab ..... +image_codebook )    image (Flux2Tokenizer codes)
    [ +image ......... +audio_codebook )     audio (WavTokenizer codes)

Structural tokens reuse the text tokenizer's `<|reserved_N|>` slots (id = 3+N),
so they cost no extra vocab:

    boundaries   BOI/EOI  BOA/EOA  BOV/EOV
    image levels <|img_q0|> … <|img_qL|>   each implies a token count k_L
    video profs  <|vid_p0|> … <|vid_pP|>   each implies (frame_k, fps)

Image/video QUALITY LEVELS are not hand-picked: `calibrate_image.py` sweeps the
tail-drop k, measures reconstruction distortion, and writes the knee points to
`quality_levels.json`, which `MMSpec.from_calibration(...)` loads. The defaults
here are placeholders so the codec is usable before calibration runs.

`total_vocab` (~200k) > uint16, so the unified stream is uint32.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

_RESERVED_BASE = 3                      # id of <|reserved_0|> in tokenizer.json


def _r(n: int) -> int:
    return _RESERVED_BASE + n


# Reserved-slot allocation (64 slots total, ids 3..66):
_BOI, _EOI, _BOA, _EOA, _BOV, _EOV = (_r(0), _r(1), _r(2), _r(3), _r(4), _r(5))
_BOS = _r(6)                            # start-of-sequence (loader prepends per packed window)
_IMG_Q0 = _r(8)                         # image quality tokens: reserved 8..23 (also video frame_k)
_FPS0 = _r(24)                          # video fps tokens:     reserved 24..26 (<=16)
_RES0 = _r(40)                          # resolution tokens:    reserved 40..48 (9 resolutions)

# The 9 supported encode resolutions (w,h), sides in {256,512,768}. Canonical
# index order; the resolution token <|res_R|> records which one an image used so
# decode knows (w,h) -- the tokenizer emits a fixed 1024 codes at every size, so
# (w,h) is NOT recoverable from the codes.
RESOLUTIONS = tuple((w, h) for w in (256, 512, 768) for h in (256, 512, 768))


@dataclass(frozen=True)
class MMSpec:
    text_vocab: int = 131072
    image_codebook: int = 65536
    audio_codebook: int = 4096          # WavTokenizer single-quantizer default

    # placeholder ladders until calibrate_image.py overwrites them ----------
    image_levels: tuple = (8, 16, 32, 128, 1024)               # k per level (also video frame_k)
    fps_options: tuple = (1.0, 2.0, 4.0)                        # video temporal sampling
    resolutions: tuple = RESOLUTIONS                           # 9 (w,h), fixed

    dtype = np.uint32

    # --- boundaries -----------------------------------------------------
    BOS: int = _BOS                     # start-of-sequence; EOT = <|endoftext|> = 0 is the doc separator
    BOI: int = _BOI; EOI: int = _EOI
    BOA: int = _BOA; EOA: int = _EOA
    BOV: int = _BOV; EOV: int = _EOV

    # --- offsets --------------------------------------------------------
    @property
    def image_base(self) -> int:
        return self.text_vocab

    @property
    def audio_base(self) -> int:
        return self.text_vocab + self.image_codebook

    @property
    def total_vocab(self) -> int:
        return self.text_vocab + self.image_codebook + self.audio_codebook

    def base_of(self, modality: str) -> int:
        return {"image": self.image_base, "audio": self.audio_base}[modality]

    # --- quality / profile tokens --------------------------------------
    def img_level_token(self, level: int) -> int:
        if not 0 <= level < len(self.image_levels):
            raise ValueError(f"image level {level} out of range")
        return _IMG_Q0 + level

    def fps_token(self, idx: int) -> int:
        if not 0 <= idx < len(self.fps_options):
            raise ValueError(f"fps index {idx} out of range")
        return _FPS0 + idx

    def res_token(self, res: int) -> int:
        if not 0 <= res < len(self.resolutions):
            raise ValueError(f"resolution index {res} out of range")
        return _RES0 + res

    def k_for_level(self, level: int) -> int:
        return self.image_levels[level]

    def fps_value(self, idx: int) -> float:
        return self.fps_options[idx]

    def resolution(self, res: int) -> tuple[int, int]:
        return self.resolutions[res]             # (w, h)

    def res_index(self, w: int, h: int) -> int:
        return self.resolutions.index((w, h))

    @property
    def level_of_token(self) -> dict[int, int]:
        return {_IMG_Q0 + L: L for L in range(len(self.image_levels))}

    @property
    def fps_of_token(self) -> dict[int, int]:
        return {_FPS0 + F: F for F in range(len(self.fps_options))}

    @property
    def res_of_token(self) -> dict[int, int]:
        return {_RES0 + R: R for R in range(len(self.resolutions))}

    @property
    def structural(self) -> set[int]:
        return ({self.BOS, self.BOI, self.EOI, self.BOA, self.EOA, self.BOV, self.EOV}
                | set(self.level_of_token) | set(self.fps_of_token)
                | set(self.res_of_token))

    # --- calibration loading -------------------------------------------
    @classmethod
    def from_calibration(cls, path: str = "quality_levels.json", **kw):
        d = json.load(open(path))
        if "fps_options" in d:
            kw.setdefault("fps_options", tuple(d["fps_options"]))
        return cls(image_levels=tuple(d["image_levels"]), **kw)
