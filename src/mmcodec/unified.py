"""UnifiedCodec: map modalities into one flat uint32 stream and back.

Two layers, matching the two ways the library is used:

  ASSEMBLY (pure int ops, no models) -- for the high-throughput path. You encode
  media yourself (in GPU batches) and hand local code ids here:
      image_block(full_codes, level)      <|boi|><|img_qL|> codes <|eoi|>
      audio_block(codes)                  <|boa|> codes <|eoa|>
      video_block(chunks, profile)        <|bov|><|vid_pP|> [frame][audio]... <|eov|>
      text_block(ids)                     ids (base space, no delimiters)
      assemble(parts) -> uint32 array

  CONVENIENCE -- encode_document(parts) runs the codecs then assembles; used by
  the high-level tier and simple scripts.

Decode is the inverse: decode_document(stream) -> ordered segments with offsets
stripped and levels/profiles recovered.

Image scheme (decision #4): generic <|boi|> + a separate <|img_qL|> token. Video
frames inside <|bov|> carry NO per-frame quality token -- the profile fixes
frame_k -- so a bare <|boi|>..<|eoi|> there is a frame.
"""
from __future__ import annotations

import numpy as np

from .spec import MMSpec


def text(s):            return ("text", s, {})
def image(x, level=0):  return ("image", x, {"level": level})
def audio(w):           return ("audio", w, {})
def video(path, frame_level=0, fps_index=0):
    return ("video", path, {"frame_level": frame_level, "fps_index": fps_index})


class UnifiedCodec:
    def __init__(self, spec: MMSpec | None = None, *, text=None, image=None,
                 audio=None, video=None):
        self.spec = spec or MMSpec()
        self.text, self.image, self.audio, self.video = text, image, audio, video

    # ============================================================ assembly
    def text_block(self, ids) -> list[int]:
        return list(ids)

    def image_block(self, full_codes, level: int, resolution: int) -> list[int]:
        """full_codes: the (up to) 1024 local ids; sliced to k_level here.
        Layout: BOI <|res_R|> <|img_qL|> codes EOI."""
        s = self.spec
        k = s.k_for_level(level)
        codes = list(full_codes)[:k]
        return [s.BOI, s.res_token(resolution), s.img_level_token(level),
                *(s.image_base + int(i) for i in codes), s.EOI]

    def audio_block(self, codes) -> list[int]:
        s = self.spec
        return [s.BOA, *(s.audio_base + int(i) for i in codes), s.EOA]

    def video_block(self, chunks, frame_level: int, fps_index: int) -> list[int]:
        """chunks: iterable of (frame_local_codes, audio_local_codes). Two factored
        tokens after BOV: the per-frame quality level (reuses the image-level token)
        and the fps. Frames themselves are bare BOI/EOI (the frame level governs)."""
        s = self.spec
        out = [s.BOV, s.img_level_token(frame_level), s.fps_token(fps_index)]
        for frame_codes, audio_codes in chunks:
            out += [s.BOI, *(s.image_base + int(i) for i in frame_codes), s.EOI]
            out += [s.BOA, *(s.audio_base + int(i) for i in audio_codes), s.EOA]
        out.append(s.EOV)
        return out

    def assemble(self, parts) -> np.ndarray:
        """parts: list of pre-built int lists (from *_block) -> uint32 array."""
        flat: list[int] = []
        for p in parts:
            flat.extend(p)
        return np.asarray(flat, dtype=self.spec.dtype)

    # ========================================================= convenience
    def encode_document(self, parts) -> np.ndarray:
        blocks = []
        for modality, payload, meta in parts:
            if modality == "text":
                blocks.append(self.text_block(self.text.encode(payload)))
            elif modality == "image":
                x, res = self._prep_image(payload)
                full = self.image.encode(x)                  # full 1024 local ids
                blocks.append(self.image_block(full, meta.get("level", 0), res))
            elif modality == "audio":
                blocks.append(self.audio_block(self.audio.encode(payload)))
            elif modality == "video":
                fl, fi = meta.get("frame_level", 0), meta.get("fps_index", 0)
                frame_k, fps = self.spec.k_for_level(fl), self.spec.fps_value(fi)
                chunks = self.video.encode_chunks(
                    self.video.iter_chunks(payload, fps=fps), frame_k=frame_k)
                blocks.append(self.video_block(chunks, fl, fi))
            else:
                raise ValueError(f"unknown modality {modality!r}")
        return self.assemble(blocks)

    def _prep_image(self, payload):
        """path|bytes|PIL -> (tensor, res via closest-of-9); an exact-size tensor
        -> (tensor, its matching res index)."""
        from . import preprocess
        if isinstance(payload, (str, bytes, bytearray)) or hasattr(payload, "convert"):
            return preprocess.load(payload)
        x = payload
        if x.ndim == 3:
            x = x[None]
        return x, self.spec.res_index(int(x.shape[-1]), int(x.shape[-2]))

    # ============================================================== decode
    def decode_document(self, ids):
        """uint32 stream -> ordered segments:
            ("text",  [ids])
            ("image", level, res, [local])      res = index into spec.resolutions
            ("audio", [local])
            ("video", frame_level, fps_index, [("image",[local]), ("audio",[local]), ...])
        Video frames stay bare ("image",[local]) -- frame level governs them.
        """
        s = self.spec
        ids = [int(i) for i in ids]
        segs, i, n = [], 0, len(ids)
        run: list[int] = []

        def flush():
            if run:
                segs.append(("text", run.copy()))
                run.clear()

        while i < n:
            t = ids[i]
            if t == s.BOI:
                flush()
                j = i + 1
                res = s.res_of_token.get(ids[j]) if j < n else None
                if res is not None:
                    j += 1
                level = s.level_of_token.get(ids[j]) if j < n else None
                if level is not None:
                    j += 1
                local, i = self._read_codes(ids, j, s.EOI, s.image_base)
                segs.append(("image", level, res, local))
            elif t == s.BOA:
                flush()
                local, i = self._read_codes(ids, i + 1, s.EOA, s.audio_base)
                segs.append(("audio", local))
            elif t == s.BOV:
                flush()
                j = i + 1
                frame_level = s.level_of_token.get(ids[j]) if j < n else None
                if frame_level is not None:
                    j += 1
                fps_index = s.fps_of_token.get(ids[j]) if j < n else None
                if fps_index is not None:
                    j += 1
                i = j
                chunks = []
                while i < n and ids[i] != s.EOV:
                    if ids[i] == s.BOI:
                        local, i = self._read_codes(ids, i + 1, s.EOI, s.image_base)
                        chunks.append(("image", local))
                    elif ids[i] == s.BOA:
                        local, i = self._read_codes(ids, i + 1, s.EOA, s.audio_base)
                        chunks.append(("audio", local))
                    else:
                        i += 1
                i += 1                                       # consume EOV
                segs.append(("video", frame_level, fps_index, chunks))
            elif t in s.structural:
                i += 1                                       # stray; skip
            else:
                run.append(t)
                i += 1
        flush()
        return segs

    def _read_codes(self, ids, i, closer, base):
        local = []
        while i < len(ids) and ids[i] != closer:
            local.append(ids[i] - base)
            i += 1
        return local, i + 1
