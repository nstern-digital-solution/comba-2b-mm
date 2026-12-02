"""
PLE (Per-Layer Embeddings) wrapped models — registered as model_type="ple_<base_type>"

Implements Per-Layer Embeddings (Gemma 3n/4 style) as a model wrapper that
injects per-layer residuals into any FLA or transformer model.

Compatible with flame/torchtitan via AutoModelForCausalLM.from_config().

RELEASE NOTE: identical to the file that trained comba-2b-mm, plus six `kwargs.pop("base_model_type", None)` lines in the
PLE*Config classes (a from_pretrained loading fix added after training; no effect on the model computation).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils.deprecation import deprecate_kwarg

import fla  # noqa: F401 — registers base FLA models

# Import base model classes
from fla.models.comba import CombaConfig, CombaForCausalLM
from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetForCausalLM
from fla.models.nsa import NSAConfig, NSAForCausalLM
from fla.models.transformer import TransformerConfig, TransformerForCausalLM

from custom_models.comba_nsa import CombaNSAConfig, CombaNSAForCausalLM
from custom_models.gdn2 import GatedDeltaNet2Config, GatedDeltaNet2ForCausalLM


# ---------------------------------------------------------------------------
# PLE Module
# ---------------------------------------------------------------------------

class PerLayerEmbeddings(nn.Module):
    """Per-Layer Embeddings module (Gemma 3n/4 style)."""

    def __init__(self, vocab_size: int, num_layers: int, hidden_size: int, ple_dim: int = 128):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.ple_dim = ple_dim

        self.embed_tokens_per_layer = nn.Embedding(vocab_size, num_layers * ple_dim)
        self.per_layer_projection = nn.Linear(hidden_size, num_layers * ple_dim, bias=False)
        self.per_layer_norm = nn.RMSNorm(ple_dim)

        self.ple_gate_projs = nn.ModuleList([
            nn.Linear(hidden_size, ple_dim, bias=False) for _ in range(num_layers)
        ])
        self.ple_output_projs = nn.ModuleList([
            nn.Linear(ple_dim, hidden_size, bias=False) for _ in range(num_layers)
        ])

        self._inv_sqrt2 = 1.0 / math.sqrt(2)
        self._scale_token = math.sqrt(ple_dim)
        self._scale_context = 1.0 / math.sqrt(hidden_size)

    def compute_ple(self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        token_ple = self.embed_tokens_per_layer(input_ids) * self._scale_token
        token_ple = token_ple.view(B, S, self.num_layers, self.ple_dim)
        context_ple = self.per_layer_projection(inputs_embeds) * self._scale_context
        context_ple = context_ple.view(B, S, self.num_layers, self.ple_dim)
        context_ple = self.per_layer_norm(context_ple)
        return (context_ple + token_ple) * self._inv_sqrt2

    def apply_to_layer(self, layer_idx: int, hidden_states: torch.Tensor,
                       ple_combined: torch.Tensor) -> torch.Tensor:
        ple_slice = ple_combined[:, :, layer_idx, :]
        gate = torch.nn.functional.gelu(self.ple_gate_projs[layer_idx](hidden_states))
        gated_ple = gate * ple_slice
        return hidden_states + self.ple_output_projs[layer_idx](gated_ple)


# ---------------------------------------------------------------------------
# PLE Config — standalone, does NOT inherit from base configs
# ---------------------------------------------------------------------------

class PLEConfig(PretrainedConfig):
    """
    Generic PLE config. Stores all base model kwargs plus PLE-specific fields.
    The base_model_type field determines which base model to build.
    """
    model_type = "ple_generic"  # overridden by subclasses

    def __init__(self, ple_dim: int = 128, use_ple: bool = True,
                 base_model_type: str = "comba", **kwargs):
        self.ple_dim = ple_dim
        self.use_ple = use_ple
        self.base_model_type = base_model_type
        # Store all kwargs as attributes for the base config
        for k, v in kwargs.items():
            setattr(self, k, v)
        # Ensure required fields have defaults
        if not hasattr(self, 'hidden_size'):
            self.hidden_size = 1024
        if not hasattr(self, 'num_hidden_layers'):
            self.num_hidden_layers = 18
        if not hasattr(self, 'vocab_size'):
            self.vocab_size = 50257
        super().__init__(**{k: v for k, v in kwargs.items()
                           if k in ('pad_token_id', 'bos_token_id', 'eos_token_id',
                                    'tie_word_embeddings', 'use_cache', 'is_encoder_decoder')})


class PLECombaConfig(PLEConfig):
    model_type = "ple_comba"
    def __init__(self, **kwargs):
        kwargs.pop("base_model_type", None)  # save_pretrained round-trips it; avoid double-pass
        super().__init__(base_model_type="comba", **kwargs)


class PLEGatedDeltaNetConfig(PLEConfig):
    model_type = "ple_gated_deltanet"
    def __init__(self, **kwargs):
        kwargs.pop("base_model_type", None)
        super().__init__(base_model_type="gated_deltanet", **kwargs)


class PLENSAConfig(PLEConfig):
    model_type = "ple_nsa"
    def __init__(self, **kwargs):
        kwargs.pop("base_model_type", None)
        super().__init__(base_model_type="nsa", **kwargs)


class PLEGatedDeltaNet2Config(PLEConfig):
    model_type = "ple_gdn2"
    def __init__(self, **kwargs):
        kwargs.pop("base_model_type", None)
        super().__init__(base_model_type="gdn2", **kwargs)


class PLECombaNSAConfig(PLEConfig):
    model_type = "ple_comba_nsa_hybrid"
    def __init__(self, **kwargs):
        kwargs.pop("base_model_type", None)
        super().__init__(base_model_type="comba_nsa_hybrid", **kwargs)


class PLETransformerConfig(PLEConfig):
    model_type = "ple_transformer"
    def __init__(self, **kwargs):
        kwargs.pop("base_model_type", None)
        super().__init__(base_model_type="transformer", **kwargs)


# ---------------------------------------------------------------------------
# Base model builder — constructs the inner model from config
# ---------------------------------------------------------------------------

# Map base_model_type -> (ConfigClass, ModelClass)
_BASE_MODEL_REGISTRY = {
    "comba": (CombaConfig, CombaForCausalLM),
    "gated_deltanet": (GatedDeltaNetConfig, GatedDeltaNetForCausalLM),
    "gdn2": (GatedDeltaNet2Config, GatedDeltaNet2ForCausalLM),
    "nsa": (NSAConfig, NSAForCausalLM),
    "comba_nsa_hybrid": (CombaNSAConfig, CombaNSAForCausalLM),
    "transformer": (TransformerConfig, TransformerForCausalLM),
}

def _build_base_model(ple_config: PLEConfig):
    """Build the base CausalLM model from a PLE config."""
    base_type = ple_config.base_model_type
    if base_type not in _BASE_MODEL_REGISTRY:
        raise ValueError(f"Unknown base_model_type: {base_type}")

    base_config_cls, base_model_cls = _BASE_MODEL_REGISTRY[base_type]

    # Extract kwargs for the base config (exclude PLE-specific and meta fields)
    skip_keys = {'ple_dim', 'use_ple', 'base_model_type', 'model_type',
                 'transformers_version', 'torch_dtype', '_name_or_path',
                 'architectures', '_attn_implementation', '_attn_implementation_autoset',
                 '_commit_hash', 'auto_map'}
    base_kwargs = {}
    for k, v in ple_config.to_dict().items():
        if k not in skip_keys and not k.startswith('_'):
            base_kwargs[k] = v

    base_config = base_config_cls(**base_kwargs)
    base_model = base_model_cls(base_config)
    return base_model


# ---------------------------------------------------------------------------
# Layer wrapper that adds PLE residual after the base block runs
# ---------------------------------------------------------------------------

class PLELayerWrapper(nn.Module):
    """
    Wraps a single transformer block (GatedDeltaNetBlock, CombaBlock, etc).
    Runs the base block's forward, then adds the PLE residual for this layer.

    The ple_combined tensor is passed via kwargs (popped before being forwarded
    to the base block). This routing — rather than a side-channel attribute —
    is critical because flame's apply_ac does:

        block = ptd_checkpoint_wrapper(block, ...)
        blocks.register_module(layer_id, block)

    After AC, model.layers[i] is a CheckpointWrapper(PLELayerWrapper(...)). A
    side-channel set on the PLELayerWrapper instance would be invisible from
    the outer iteration (which sees CheckpointWrapper, not PLELayerWrapper).
    kwargs, by contrast, are propagated by GatedDeltaNetModel.forward through
    the checkpoint and into our forward intact — including across backward
    recompute, since torch.utils.checkpoint preserves kwargs.
    """

    def __init__(self, base_block: nn.Module, layer_idx: int, ple_module: 'PerLayerEmbeddings'):
        super().__init__()
        self.base_block = base_block
        self.layer_idx = layer_idx
        self.ple_module = ple_module

    def forward(self, *args, **kwargs):
        # Pop the PLE kwarg before calling the base block — it doesn't know about it.
        ple_combined = kwargs.pop('ple_combined', None)
        out = self.base_block(*args, **kwargs)
        if ple_combined is None:
            return out
        if isinstance(out, tuple):
            h = self.ple_module.apply_to_layer(self.layer_idx, out[0], ple_combined)
            return (h,) + out[1:]
        return self.ple_module.apply_to_layer(self.layer_idx, out, ple_combined)


# ---------------------------------------------------------------------------
# PLE Model Wrapper
# ---------------------------------------------------------------------------

class PLECausalLMWrapper(PreTrainedModel):
    """
    PLE-enabled wrapper around any FLA CausalLM model.

    Structure (matching flame's expectations):
        self.model       -> the inner base model (e.g. GatedDeltaNetModel),
                            exposing .embeddings, .layers, .norm
        self.lm_head     -> taken from the inner CausalLM
        self.inner_model -> the original CausalLM (kept for forward delegation,
                            handles loss/criterion)
        self.ple         -> PerLayerEmbeddings module

    flame's parallelize_fla.py walks `getattr(model, base_model_prefix).layers`
    (default prefix "model") to find blocks for AC / FSDP / torch.compile.
    Without the `self.model` alias, flame's get_blocks() returns None and
    apply_ac silently no-ops — which is why earlier 64k runs OOM'd.

    The `self.model` alias is installed via object.__setattr__ so it bypasses
    nn.Module's submodule registration. This is intentional: self.inner_model
    is the registered submodule (parent of self.inner_model.model), so the
    same parameter tensors would otherwise be registered twice and inflate
    state_dict / parameter counts. With object.__setattr__:
        - Python attribute lookup `self.model` finds the alias in __dict__
        - flame's getattr/hasattr finds it
        - state_dict() / parameters() walk only _modules (so no duplicates)
        - flame's `blocks.register_module(layer_id, wrapped)` mutates the
          ModuleList in place; since self.model and self.inner_model.model are
          the same Python object, the change is visible from both paths.

    PLE is passed through layer kwargs (not a side-channel attribute) so that
    it survives AC's CheckpointWrapper, which preserves kwargs but obscures
    the underlying PLELayerWrapper instance from outside iteration.
    """

    _tied_weights_keys = ["inner_model.lm_head.weight"]
    supports_gradient_checkpointing = True
    base_model_prefix = "model"
    # Subclasses set config_class

    def __init__(self, config: PLEConfig):
        super().__init__(config)

        # Build base model directly (no AutoModel, avoids recursion).
        # For FLA models this is the CausalLM (e.g. GatedDeltaNetForCausalLM).
        self.inner_model = _build_base_model(config)

        # Alias self.model -> self.inner_model.model so flame's get_model finds
        # the inner base model with .layers. Also alias self.lm_head so flame's
        # apply_compile / TP plans can find the output projection. We use
        # object.__setattr__ to skip nn.Module's submodule registration —
        # otherwise the same parameter tensors would be registered under two
        # paths (inner_model.model.X and model.X) and inflate state_dict /
        # parameter counts.
        inner_base = self.inner_model.model if hasattr(self.inner_model, 'model') else self.inner_model
        object.__setattr__(self, 'model', inner_base)
        if hasattr(self.inner_model, 'lm_head'):
            object.__setattr__(self, 'lm_head', self.inner_model.lm_head)

        # PLE module — built ONLY when enabled. With use_ple=False we create no
        # PerLayerEmbeddings and leave the base blocks unwrapped, so the PLE table
        # + per-layer projection params are genuinely absent. The Stage 2 ablation
        # depends on this; otherwise no-PLE is identical to +PLE in both parameter
        # count and forward behavior (the flag was previously never read).
        self.use_ple = bool(config.use_ple)
        if self.use_ple:
            self.ple = PerLayerEmbeddings(
                vocab_size=config.vocab_size,
                num_layers=config.num_hidden_layers,
                hidden_size=config.hidden_size,
                ple_dim=config.ple_dim,
            )

            # Replace each block in inner_base.layers with a PLELayerWrapper.
            # Because self.model IS inner_base (same object via the alias above),
            # this also makes self.model.layers a ModuleList of PLELayerWrappers.
            # flame's apply_ac will then walk self.model.layers and wrap each
            # PLELayerWrapper with a CheckpointWrapper — bringing memory at 64k
            # well under 64 GiB.
            wrapped_layers = nn.ModuleList([
                PLELayerWrapper(layer, i, self.ple)
                for i, layer in enumerate(inner_base.layers)
            ])
            inner_base.layers = wrapped_layers
        else:
            # No PLE: leave inner_base.layers as raw FLA blocks (still AC/FSDP-able).
            self.ple = None

        self.post_init()

    def get_input_embeddings(self):
        return self.inner_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.inner_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.inner_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.inner_model.set_output_embeddings(new_embeddings)

    @deprecate_kwarg("num_logits_to_keep", version="4.50", new_name="logits_to_keep")
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        past_key_values=None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | None = 0,
        **kwargs,
    ):
        # Compute PLE residuals once for this forward pass (only when enabled).
        # With use_ple=False the base blocks are unwrapped, so we must NOT pass a
        # ple_combined kwarg at all — a raw FLA block would reject the unexpected arg.
        ple_kwargs = {}
        if self.use_ple:
            # We need inputs_embeds to compute the context-aware part of PLE; if
            # not provided we look up via the inner model's embedding table.
            if inputs_embeds is None and input_ids is not None:
                inputs_embeds_for_ple = self.model.embeddings(input_ids)
            else:
                inputs_embeds_for_ple = inputs_embeds
            if input_ids is not None and inputs_embeds_for_ple is not None:
                ple_kwargs["ple_combined"] = self.ple.compute_ple(input_ids, inputs_embeds_for_ple)

        # ple_combined (when present) propagates through inner_model.forward ->
        # model.forward -> the per-layer call into PLELayerWrapper.forward, where
        # it gets popped and applied. AC's CheckpointWrapper preserves kwargs.
        return self.inner_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            logits_to_keep=logits_to_keep,
            **ple_kwargs,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Concrete PLE Model Classes
# ---------------------------------------------------------------------------

class PLECombaForCausalLM(PLECausalLMWrapper):
    config_class = PLECombaConfig

class PLEGatedDeltaNetForCausalLM(PLECausalLMWrapper):
    config_class = PLEGatedDeltaNetConfig

class PLENSAForCausalLM(PLECausalLMWrapper):
    config_class = PLENSAConfig

class PLEGatedDeltaNet2ForCausalLM(PLECausalLMWrapper):
    config_class = PLEGatedDeltaNet2Config

class PLECombaNSAForCausalLM(PLECausalLMWrapper):
    config_class = PLECombaNSAConfig

class PLETransformerForCausalLM(PLECausalLMWrapper):
    config_class = PLETransformerConfig


# ---------------------------------------------------------------------------
# Register with HuggingFace AutoModel
# ---------------------------------------------------------------------------

for _cfg, _model in [
    (PLECombaConfig, PLECombaForCausalLM),
    (PLEGatedDeltaNetConfig, PLEGatedDeltaNetForCausalLM),
    (PLEGatedDeltaNet2Config, PLEGatedDeltaNet2ForCausalLM),
    (PLENSAConfig, PLENSAForCausalLM),
    (PLECombaNSAConfig, PLECombaNSAForCausalLM),
    (PLETransformerConfig, PLETransformerForCausalLM),
]:
    AutoConfig.register(_cfg.model_type, _cfg, exist_ok=True)
    AutoModelForCausalLM.register(_cfg, _model, exist_ok=True)
