"""comba-2b-mm: load the published checkpoint and step it with the model's own cache.

The loader was checked against a CPU fp32 reference and the original flash-attn GPU path. The model code is `src/custom_models` (PLECombaForCausalLM = fla Comba, 24 layers, 2048 wide, full softmax
attention in layers 5, 11, 17, 23). Loading follows tools/sample_gen.py (--from-hf): build from config.json, load
pytorch_model.bin / model.safetensors with strict=False (the wrapper's aliased tensors trip transformers' strict key
mapping), then tie the output matrix to the input embeddings.

flash-attn: fla's Attention layer needs `flash_attn.flash_attn_func`. Where the real package is missing,
`install_flash_attn_shim()` provides the same function on top of torch's scaled_dot_product_attention. It covers exactly
what this model calls (no window, no varlen, no padding mask) and raises on anything else.
"""
from __future__ import annotations

import os
import sys
import time
import types
from pathlib import Path

from . import SRC  # noqa: F401  (puts src/ on sys.path)

MODEL_FILES = ["config.json", "pytorch_model.bin", "model.safetensors"]     # NOT raw-checkpoint/ (optimizer state)


def install_flash_attn_shim(force: bool = False, log=print) -> str:
    """-> "flash_attn <version>" when the real package imports, else installs the SDPA stand-in and returns "sdpa-shim"."""
    if not force:
        try:
            import flash_attn  # noqa: F401
            return "flash_attn %s" % getattr(flash_attn, "__version__", "?")
        except Exception:  # noqa: BLE001
            pass
    import torch
    import torch.nn.functional as F

    def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), **kw):
        """flash-attn layout: q (b, l, h, d), k/v (b, s, hk, d); causal = bottom-right aligned, as flash-attn >= 2.1."""
        if tuple(window_size) != (-1, -1):
            raise NotImplementedError("SDPA shim: sliding windows are not implemented (this model has none)")
        if dropout_p:
            raise NotImplementedError("SDPA shim: dropout")
        for name in ("alibi_slopes", "softcap"):
            if kw.get(name):
                raise NotImplementedError("SDPA shim: %s" % name)
        l, s, h, hk = q.shape[1], k.shape[1], q.shape[2], k.shape[2]
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if hk != h:                                      # grouped-query attention: share each kv head over h // hk q heads
            kt = kt.repeat_interleave(h // hk, dim=1)
            vt = vt.repeat_interleave(h // hk, dim=1)
        if not causal or l == 1:
            o = F.scaled_dot_product_attention(qt, kt, vt, scale=softmax_scale)
        elif l == s:
            o = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, scale=softmax_scale)
        else:                                            # l new queries after s - l cached keys
            i = torch.arange(l, device=q.device)[:, None]
            j = torch.arange(s, device=q.device)[None, :]
            o = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=j <= i + (s - l), scale=softmax_scale)
        return o.transpose(1, 2)

    def flash_attn_varlen_func(*a, **k):
        raise NotImplementedError("SDPA shim: varlen / padded batches are not used for inference")

    import importlib.machinery
    mod = types.ModuleType("flash_attn")
    mod.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
    mod.flash_attn_func = flash_attn_func
    mod.flash_attn_varlen_func = flash_attn_varlen_func
    mod.__version__ = "sdpa-shim"
    sys.modules["flash_attn"] = mod
    log("COMBA2B flash_attn not installed: using the SDPA stand-in")
    return "sdpa-shim"


def patch_fla_cache_layer(log=print) -> list[str]:
    """flash-linear-attention 0.5.1's cache layer (fla.models.utils.FLALayer) predates transformers 5, which made
    CacheLayerMixin.get_max_length abstract: the layer cannot be instantiated ("Can't instantiate abstract class").
    The layer is unbounded (its own get_max_cache_shape returns -1), so get_max_length = -1. Only methods that are
    still abstract are filled in; with transformers 4.57 (nothing abstract) this does nothing."""
    from fla.models.utils import FLALayer
    missing = sorted(getattr(FLALayer, "__abstractmethods__", ()))
    for name in missing:
        if name == "get_max_length":
            FLALayer.get_max_length = lambda self: -1
        else:
            raise RuntimeError("COMBA2B fla's cache layer misses %r under this transformers version" % name)
    if missing:
        FLALayer.__abstractmethods__ = frozenset()
        log("COMBA2B patched fla FLALayer: %s = -1 (unbounded, as its get_max_cache_shape)" % ", ".join(missing))
    return missing


def strip_ac_prefix(state: dict) -> dict:
    """Drop flame's activation-checkpoint wrapper prefix from the keys (same as tools/eval_checkpoint.strip_ac_prefix)."""
    p = "_checkpoint_wrapped_module."
    return {k.replace(p, ""): v for k, v in state.items()}


def resolve_model_dir(model: str, log=print) -> str:
    """A local directory, or a Hugging Face repo id (downloaded: config.json + weights only)."""
    if Path(model).is_dir():
        return str(model)
    from huggingface_hub import snapshot_download
    t0 = time.time()
    d = snapshot_download(model, allow_patterns=MODEL_FILES)
    log("COMBA2B downloaded %s in %.0fs" % (model, time.time() - t0))
    return d


class Comba2B:
    """The model plus a cached forward. One `Session` per request (the cache lives there)."""

    def __init__(self, model_dir: str, device: str = "cuda", log=print, force_shim: bool | None = None):
        if force_shim is None:
            force_shim = os.environ.get("COMBA2B_FORCE_SHIM", "") == "1"
        import transformers.modeling_utils  # noqa: F401  (before the stand-in: transformers probes flash_attn itself)
        self.attn_backend = install_flash_attn_shim(force=force_shim, log=log)
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        import custom_models  # noqa: F401  (registers ple_comba)
        self.cache_patch = patch_fla_cache_layer(log)
        self.torch = torch
        t0 = time.time()
        cfg = AutoConfig.from_pretrained(model_dir)
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = AutoModelForCausalLM.from_config(cfg)
        finally:
            torch.set_default_dtype(torch.float32)
        mdir = Path(model_dir)
        if (mdir / "model.safetensors").is_file():
            from safetensors.torch import load_file
            state = load_file(str(mdir / "model.safetensors"))
        else:
            state = torch.load(str(mdir / "pytorch_model.bin"), map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(strip_ac_prefix(state), strict=False)
        del state
        real_missing = [k for k in missing if "lm_head" not in k]
        if real_missing:
            raise RuntimeError("COMBA2B %d weights missing from the checkpoint, e.g. %s" % (len(real_missing), real_missing[:4]))
        # The output layer of comba-2b-mm IS its input embedding matrix. The published checkpoints store it either not at
        # all or as an identical copy, and config.json has no tie_word_embeddings key (transformers 4.57 defaults it to
        # True, transformers 5 to False). So, on the CPU before the move: every vocab x hidden matrix that the checkpoint
        # lacks, or that equals the embedding matrix, becomes the embedding matrix (one shared tensor). A different one
        # is an error (it would mean this is not the model we think it is).
        mods = dict(model.named_modules(remove_duplicate=False))
        named = dict(model.named_parameters(remove_duplicate=False))
        emb_name = next(n for n in named if n.endswith("embeddings.weight"))
        emb = named[emb_name]
        self.tied = []
        for n, p in named.items():
            if n == emb_name or tuple(p.shape) != tuple(emb.shape):
                continue
            if not (n in missing or any(n.endswith(k) or k.endswith(n) for k in missing) or torch.equal(p, emb)):
                raise RuntimeError("COMBA2B %s differs from the embedding matrix; refusing to tie" % n)
            mod, attr = n.rsplit(".", 1)
            setattr(mods[mod], attr, emb)
            self.tied.append(n)
        self.model = model.to(device=device, dtype=torch.bfloat16).eval()
        self.device = device
        self.vocab = int(cfg.vocab_size)
        self.emb_name = emb_name
        self.params = sum(p.numel() for p in self.model.parameters())       # shared tensors counted once
        self.info = {"model": "comba-2b-mm", "params": self.params, "attn_backend": self.attn_backend,
                     "unexpected_keys": len(unexpected), "load_s": round(time.time() - t0, 1)}
        log("COMBA2B loaded %s params=%.3fB attn=%s tied=%s in %.1fs"
            % (model_dir, self.params / 1e9, self.attn_backend, self.tied, time.time() - t0))

    @classmethod
    def from_pretrained(cls, model: str, device: str = "cuda", log=print):
        return cls(resolve_model_dir(model, log), device=device, log=log)

    def session(self):
        return Session(self)


class Session:
    """Token ids so far + the model's cache. feed(tokens) runs only the new tokens and returns the next-token logits."""

    def __init__(self, m: Comba2B):
        self.m, self.ids, self.past, self.forwards = m, [], None, 0

    def feed(self, tokens):
        torch = self.m.torch
        tokens = [int(t) for t in tokens]
        if not tokens:
            raise ValueError("feed() needs at least one token")
        with torch.inference_mode():
            x = torch.tensor([tokens], dtype=torch.long, device=self.m.device)
            res = self.m.model(input_ids=x, use_cache=True, past_key_values=self.past, logits_to_keep=1)
        self.past = res.past_key_values
        self.ids.extend(tokens)
        self.forwards += 1
        return res.logits[0, -1].float()

    def full_logits(self):
        """Uncached forward over all ids (the path training ran): for parity checks only."""
        torch = self.m.torch
        with torch.inference_mode():
            x = torch.tensor([self.ids], dtype=torch.long, device=self.m.device)
            return self.m.model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
