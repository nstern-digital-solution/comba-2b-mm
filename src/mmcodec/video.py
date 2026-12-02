"""Video interleaver: emit a video as time-ordered (frame, audio-window) chunks.

Stream layout (see UnifiedCodec.video_block):
    BOV <|vid_pP|>  [BOI frame0 EOI][BOA audio0 EOA] [BOI frame1 EOI]... EOV

Interleaving convention (decision #3):
  * per-frame granularity -- one chunk per sampled frame (tight A/V sync to learn)
  * IMAGE FIRST within a chunk: frame i, then the audio window covering
    [i/fps, (i+1)/fps)
  * profile P fixes frame_k (tail-drop per frame) + fps; frames carry no
    per-frame quality token.

This is the simple, token-heavy approach (per-frame image codes). A temporal
video tokenizer would be cheaper but breaks "same image codes everywhere".
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VideoConfig:
    frame_size: int = 256              # square side fed to the image tokenizer


class VideoInterleaver:
    name = "video"

    def __init__(self, image_codec, audio_codec, config: VideoConfig | None = None):
        self.image = image_codec
        self.audio = audio_codec
        self.config = config or VideoConfig()

    # ----------------------------------------------------------- I/O (PyAV)
    def iter_chunks(self, path, fps: float):
        """Yield (frame_tensor, audio_window) per 1/fps step, in time order.

        frame_tensor: (1,3,S,S) in [-1,1] at config.frame_size.
        audio_window: (1, samples) mono at the audio codec's sample_rate,
                      covering exactly 1/fps seconds (zero-padded if short).
        Frames stream from PyAV (only the current frame is held, so long clips
        don't blow up RAM); audio is decoded once to 24k mono via ffmpeg.
        """
        import subprocess
        import av
        import numpy as np
        import torch

        sr = self.audio.config.sample_rate
        S = self.config.frame_size
        win = max(1, round(sr / fps))                      # samples per frame window

        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr),
                              "-f", "f32le", "-"], capture_output=True).stdout
        wav = torch.from_numpy(np.frombuffer(raw, np.float32).copy()) if raw else torch.zeros(0)

        with av.open(path) as container:
            vs = container.streams.video[0]
            dur = (float(vs.duration * vs.time_base) if vs.duration
                   else (float(container.duration / 1e6) if container.duration else None))
            n = int(dur * fps) if dur else 10 ** 9
            ti = 0
            for fr in container.decode(vs):
                ft = float(fr.time) if fr.time is not None else ti / fps
                while ti < n and ft + 1e-6 >= ti / fps:
                    img = self._center_resize(fr.to_ndarray(format="rgb24"), S)
                    x = torch.from_numpy(img.copy()).float().permute(2, 0, 1) / 127.5 - 1.0
                    a0 = int(round((ti / fps) * sr))
                    seg = wav[a0:a0 + win]
                    if seg.numel() < win:
                        seg = torch.nn.functional.pad(seg, (0, win - seg.numel()))
                    yield x.unsqueeze(0), seg.view(1, -1)
                    ti += 1
                if ti >= n:
                    break

    def iter_frames(self, source, fps: float):
        """Yield just the (1,3,S,S) frames at `fps` (no audio), lazily -- the fast
        path streams these so a long video never lands in RAM all at once. `source`
        is a path or raw bytes."""
        import io
        import av
        import torch
        S = self.config.frame_size
        src = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
        with av.open(src) as c:
            vs = c.streams.video[0]
            dur = (float(vs.duration * vs.time_base) if vs.duration
                   else (float(c.duration / 1e6) if c.duration else None))
            n = int(dur * fps) if dur else 10 ** 9
            ti = 0
            for fr in c.decode(vs):
                ft = float(fr.time) if fr.time is not None else ti / fps
                while ti < n and ft + 1e-6 >= ti / fps:
                    img = self._center_resize(fr.to_ndarray(format="rgb24"), S)
                    yield (torch.from_numpy(img.copy()).float().permute(2, 0, 1) / 127.5 - 1).unsqueeze(0)
                    ti += 1
                if ti >= n:
                    break

    @staticmethod
    def _center_resize(img, S):
        from PIL import Image
        import numpy as np
        im = Image.fromarray(img)
        W, H = im.size
        s = min(W, H)
        im = im.crop(((W - s) // 2, (H - s) // 2, (W - s) // 2 + s, (H - s) // 2 + s))
        return np.asarray(im.resize((S, S), Image.BICUBIC))

    # ----------------------------------------------------------- tokenize
    def encode_chunks(self, chunks, frame_k: int):
        """(frame, audio_window) iterable -> [(frame_local_ids, audio_local_ids)],
        frames tail-dropped to frame_k. I/O-free so it is unit-testable."""
        out = []
        for frame, awin in chunks:
            out.append((self.image.encode(frame, k=frame_k), self.audio.encode(awin)))
        return out
