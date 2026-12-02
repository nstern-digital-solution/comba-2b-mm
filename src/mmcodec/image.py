"""Image codec: adapts the existing Flux2Tokenizer to the common interface.

Local code space is [0, 65536). The unified layer adds the image offset and the
BOI/EOI delimiters. `encode` supports tail-drop (`k`) -- your dynamic-token
feature -- by keeping the first k of the 1024 emitted tokens.
"""
from __future__ import annotations


class ImageCodec:
    name = "image"

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.codebook_size = tokenizer.codebook_size      # 65536

    @classmethod
    def from_pretrained(cls, checkpoint=None, device=None, dtype=None, vae_id=None,
                        model="fmorgens/flux2-1d-tokenizer-preview", variant="sharp"):
        """Loads the published flux2-1d-tokenizer (`pip install flux2-1d-tokenizer`); the
        tokenizer + VAE weights are fetched from `model` on HF, so no local checkpoint is
        needed. Legacy `checkpoint` / `vae_id` args are accepted for backward compatibility
        but IGNORED. `variant`: 'sharp' (hi-fidelity decoder) or 'base' — the encoder and
        codebook are frozen across both, so token ids are identical (the stored corpus
        decodes correctly with either)."""
        from flux2_tokenizer import Flux2Tokenizer
        kw = {"model": model, "variant": variant, "device": device}
        if dtype is not None:
            kw["dtype"] = dtype
        return cls(Flux2Tokenizer.from_pretrained(**kw))

    def encode(self, image, k: int | None = None) -> list[int]:
        """(1,3,H,W) or (3,H,W) in [-1,1] -> list of local ids (len = k or 1024)."""
        ids = self.tok.encode(image)[0]                   # (1024,)
        if k is not None:
            ids = ids[:k]
        return ids.tolist()

    def encode_batch(self, images):
        """(B,3,H,W) in [-1,1], same H,W -> (B,1024) int64 tensor of local ids.
        Batched VAE encode is far more efficient than one image at a time."""
        return self.tok.encode(images)

    def free_decoder(self):
        """Encode-only (pretokenization never decodes): drop the VAE + tokenizer
        decoder weights to free VRAM. `decode` will not work after this. Defensive
        about the tokenizer's internal attribute names across library versions."""
        import gc
        import torch
        for holder, a in [("core", "decoder"), ("vae", "decoder"), ("vae", "post_quant_conv")]:
            try:
                obj = getattr(self.tok, holder, None)
                if obj is not None and getattr(obj, a, None) is not None:
                    setattr(obj, a, None)
            except Exception:
                pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def decode(self, local_ids, width: int, height: int):
        """local ids (<=1024) -> (1,3,H,W) in [-1,1]."""
        import torch
        t = torch.as_tensor(list(local_ids), dtype=torch.long)
        if t.ndim == 1:
            t = t[None]                                    # (1, k): published decoder expects a batch dim
        return self.tok.decode(t, width=width, height=height)

    @staticmethod
    def load_image(path, size):
        from flux2_tokenizer import Flux2Tokenizer
        return Flux2Tokenizer.load_image(path, size)
