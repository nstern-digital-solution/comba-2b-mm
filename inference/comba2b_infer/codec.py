"""Image and audio codecs for comba-2b-mm.

  image  the FLUX.2 1D image tokenizer, installed as a dependency (`pip install flux2-1d-tokenizer`, import name
         `flux2_tokenizer`). Weights: Hugging Face `fmorgens/flux2-1d-tokenizer-preview`, file `base.safetensors`
         (Apache-2.0). The checkpoint the 2B model was trained with is tensor-for-tensor identical to this file; the
         `sharp` decoder variant emits the same tokens but renders them differently (not what the model's samples were
         looked at with). The FLUX.2 VAE (Apache-2.0, Black Forest Labs) is downloaded by that package.
  audio  WavTokenizer large-speech 75 tokens/s (MIT): `novateur/WavTokenizer-large-speech-75token`,
         file `wavtokenizer_large_speech_320_v2.ckpt`, pinned revision, sha256-checked. Code vendored in
         src/third_party/WavTokenizer, config assets/wavtokenizer.yaml.

The image tokenizer is loaded from the published package and Hub repository above.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from . import ASSETS

IMAGE_TOKENIZER_REPO = "fmorgens/flux2-1d-tokenizer-preview"
IMAGE_TOKENIZER_VARIANT = "base"
WAVTOKENIZER_REPO = "novateur/WavTokenizer-large-speech-75token"
WAVTOKENIZER_REVISION = "f0eafde4078a49b3875d79d33632a252dcd02f60"
WAVTOKENIZER_FILE = "wavtokenizer_large_speech_320_v2.ckpt"
WAVTOKENIZER_SHA256 = "5dd430d5f0d96e2313babb1b896d0f990b65bfd143b2894fc3851cfc3cca9846"


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


class Codec2B:
    """Everything between pixels / waveforms and token ids. Load only what you need (image=False / audio=False)."""

    def __init__(self, device: str = "cuda", log=print, image: bool = True, audio: bool = True,
                 wavtokenizer_ckpt: str | None = None, vae_id: str | None = None,
                 image_model: str = IMAGE_TOKENIZER_REPO, image_variant: str = IMAGE_TOKENIZER_VARIANT):
        from .format import load_spec, load_tokenizer
        self.spec, self.tok, self.device = load_spec(), load_tokenizer(), device
        self.image = self.audio = None
        t0 = time.time()
        if image:
            from flux2_tokenizer import Flux2Tokenizer

            from mmcodec import ImageCodec
            kw = {"vae_id": vae_id} if vae_id else {}
            self.image = ImageCodec(Flux2Tokenizer.from_pretrained(model=image_model, variant=image_variant,
                                                                   device=device, **kw))
        if audio:
            from mmcodec import AudioCodec
            ckpt = wavtokenizer_ckpt
            if ckpt is None:
                from huggingface_hub import hf_hub_download
                ckpt = hf_hub_download(WAVTOKENIZER_REPO, WAVTOKENIZER_FILE, revision=WAVTOKENIZER_REVISION)
            got = _sha256(ckpt)
            if got != WAVTOKENIZER_SHA256:
                raise RuntimeError("WavTokenizer checkpoint sha256 %s, expected %s" % (got[:12], WAVTOKENIZER_SHA256[:12]))
            self.audio = AudioCodec.from_pretrained(str(ASSETS / "wavtokenizer.yaml"), str(ckpt), device=device)
        log("COMBA2B codec loaded (image=%s audio=%s) in %.1fs" % (image, audio, time.time() - t0))

    # -- images: bytes -> (1024 local codes, res index); local codes -> RGBA uint8
    def encode_image(self, raw: bytes):
        from mmcodec import preprocess
        x, res = preprocess.load(raw)
        return self.image.encode(x.to(self.device)), res

    def decode_image(self, codes, width: int, height: int) -> np.ndarray:
        px = self.image.decode(codes, width=width, height=height)          # (1,3,H,W) in [-1,1]
        a = px[0].clamp(-1, 1).float().cpu().numpy().transpose(1, 2, 0)
        rgb = (a * 127.5 + 127.5).round().clip(0, 255).astype(np.uint8)
        return np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.uint8)], axis=-1)

    # -- audio: float32 mono 24 kHz <-> local codes
    def encode_audio(self, x: np.ndarray) -> list[int]:
        import torch
        wav = torch.from_numpy(np.asarray(x, dtype=np.float32)).view(1, -1).to(self.device)
        return [int(c) for c in self.audio.encode(wav)]

    def decode_audio(self, codes) -> np.ndarray:
        wav = self.audio.decode(list(codes))
        return wav[0].float().cpu().numpy()
