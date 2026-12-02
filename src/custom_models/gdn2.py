"""
Gated DeltaNet 2 (GDN-2) model — registered as model_type="gdn2"

GDN-2 (`fla.layers.GatedDeltaNet2`, new in flash-linear-attention **0.5.1**)
generalizes KDA / Gated DeltaNet with two independent channel-wise gates — an
erase gate `b` on the key axis and a write gate `w` on the value axis — on top
of KDA's channel-wise log-decay. Setting `b = w = beta` recovers KDA; further
collapsing the decay to a scalar recovers Gated DeltaNet v1.

fla 0.5.1 ships GDN-2 as an **op + layer only** (`fla.ops.gdn2` /
`fla.layers.GatedDeltaNet2`) — there is no `fla.models.gdn2` scaffold. This
module wraps that layer in a minimal flame/torchtitan-compatible CausalLM,
mirroring the proven `custom_models/comba_nsa.py` structure (a single layer type
in every block instead of the Comba/NSA interleave). The block forward, model
forward, and CausalLM loss path are copied verbatim from comba_nsa.py (which
trained + eval'd cleanly in Stage 1), so the only thing that varies is the
mixer in `self.attn`.

`GatedDeltaNet2` self-initializes its `A_log` / `dt_bias` in its own `__init__`
(unlike Comba/GDN, whose model `_init_weights` does it), so our `_init_weights`
stays generic — Linear / Conv1d / Embedding only. The raw `A_log` / `dt_bias`
Parameters are not `nn.Linear`/`nn.Embedding` and `GatedDeltaNet2` defines no
`reset_parameters`, so `apply(_init_weights)` leaves the layer's own init intact.

REQUIRES fla >= 0.5.1. On Leonardo the proven venv has 0.5.0 (used for every
other Stage 1 arch + Stage 3), so 0.5.1 is provided WITHOUT touching it via a
PYTHONPATH shadow: a separate fla 0.5.1 checkout placed first on PYTHONPATH (see slurm/env_setup.sh). That
keeps the 0.5.0 stack byte-identical for the rest of the project; GDN-2 is the
only model that runs on 0.5.1.

Compatible with flame/torchtitan via AutoModelForCausalLM.from_config().
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils.deprecation import deprecate_kwarg

from fla.layers import GatedDeltaNet2
from fla.models.utils import Cache, FLAGenerationMixin
from fla.modules import FusedCrossEntropyLoss, FusedLinearCrossEntropyLoss, RMSNorm
from fla.modules import GatedMLP

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

try:
    from transformers.modeling_layers import GradientCheckpointingLayer
except ImportError:
    from fla.models.modeling_layers import GradientCheckpointingLayer


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class GatedDeltaNet2Config(PretrainedConfig):
    model_type = 'gdn2'
    keys_to_ignore_at_inference = ['past_key_values']

    def __init__(
        self,
        hidden_size: int = 1024,
        num_hidden_layers: int = 16,
        vocab_size: int = 50257,
        max_position_embeddings: int = 65536,
        tie_word_embeddings: bool = True,
        # GDN-2 layer params (see fla.layers.gdn2.GatedDeltaNet2)
        attn_mode: str = "chunk",
        expand_v: float = 2.0,
        head_dim: int = 128,
        num_heads: int = 8,
        num_v_heads: int | None = None,   # None -> == num_heads (no GVA)
        use_short_conv: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        allow_neg_eigval: bool = False,   # matches our GDN v1 baseline (False)
        # MLP params
        hidden_ratio: int = 4,
        intermediate_size: int | None = None,
        hidden_act: str = "swish",
        # Norm / training
        norm_eps: float = 1e-6,
        initializer_range: float = 0.02,
        fuse_norm: bool = True,
        fuse_swiglu: bool = True,
        fuse_cross_entropy: bool = True,
        fuse_linear_cross_entropy: bool = False,
        use_l2warp: bool = False,
        use_cache: bool = False,
        pad_token_id: int | None = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings

        self.attn_mode = attn_mode
        self.expand_v = expand_v
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias
        self.allow_neg_eigval = allow_neg_eigval

        self.hidden_ratio = hidden_ratio
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act

        self.norm_eps = norm_eps
        self.initializer_range = initializer_range
        self.fuse_norm = fuse_norm
        self.fuse_swiglu = fuse_swiglu
        self.fuse_cross_entropy = fuse_cross_entropy
        self.fuse_linear_cross_entropy = fuse_linear_cross_entropy
        self.use_l2warp = use_l2warp
        self.use_cache = use_cache

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Block — single GatedDeltaNet2 mixer + GatedMLP (mirrors CombaNSABlock)
# ---------------------------------------------------------------------------

class GatedDeltaNet2Block(GradientCheckpointingLayer):

    def __init__(self, config: GatedDeltaNet2Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.attn_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(
            config.hidden_size, eps=config.norm_eps
        )
        self.attn = GatedDeltaNet2(
            mode=config.attn_mode,
            hidden_size=config.hidden_size,
            expand_v=config.expand_v,
            head_dim=config.head_dim,
            num_heads=config.num_heads,
            num_v_heads=config.num_v_heads,
            use_short_conv=config.use_short_conv,
            conv_size=config.conv_size,
            conv_bias=config.conv_bias,
            allow_neg_eigval=config.allow_neg_eigval,
            norm_eps=config.norm_eps,
            layer_idx=layer_idx,
        )

        self.mlp_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(
            config.hidden_size, eps=config.norm_eps
        )
        self.mlp = GatedMLP(
            hidden_size=config.hidden_size,
            hidden_ratio=config.hidden_ratio,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            fuse_swiglu=config.fuse_swiglu,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | list[torch.FloatTensor] | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ):
        residual = hidden_states
        hidden_states = self.attn_norm(hidden_states)
        hidden_states, attentions, past_key_values = self.attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            **kwargs,
        )
        if self.config.fuse_norm:
            hidden_states, residual = self.mlp_norm(hidden_states, residual, True)
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.mlp_norm(hidden_states)
        hidden_states = self.mlp(hidden_states, **kwargs)
        hidden_states = residual + hidden_states
        return (hidden_states, attentions, past_key_values)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class GatedDeltaNet2PreTrainedModel(PreTrainedModel):
    config_class = GatedDeltaNet2Config
    base_model_prefix = 'model'
    supports_gradient_checkpointing = True
    _no_split_modules = ['GatedDeltaNet2Block']

    def _init_weights(self, module, **kwargs):
        # GatedDeltaNet2 self-initializes A_log / dt_bias in its own __init__, so
        # (unlike Comba) we do NOT special-case them here. The module-level call
        # for a GatedDeltaNet2 instance matches none of the branches below and it
        # defines no reset_parameters, so its layer init is preserved; its
        # Linear / Conv1d submodules are initialized individually below.
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif hasattr(module, 'reset_parameters'):
            module.reset_parameters()


class GatedDeltaNet2Model(GatedDeltaNet2PreTrainedModel):

    def __init__(self, config: GatedDeltaNet2Config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            GatedDeltaNet2Block(config, i) for i in range(config.num_hidden_layers)
        ])
        self.norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(
            config.hidden_size, eps=config.norm_eps
        )
        self.gradient_checkpointing = False
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: torch.FloatTensor | None = None,
        past_key_values: Cache | list[torch.FloatTensor] | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs: Unpack[dict],
    ):
        use_cache = use_cache if use_cache is not None else (self.config.use_cache if not self.training else False)
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)
        hidden_states = inputs_embeds

        if use_cache and not isinstance(past_key_values, Cache):
            past_key_values = Cache.from_legacy_cache(past_key_values)

        for layer in self.layers:
            hidden_states, attentions, past_key_values = layer(
                hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=False,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)

        if not return_dict:
            return (hidden_states, past_key_values)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)


class GatedDeltaNet2ForCausalLM(GatedDeltaNet2PreTrainedModel, FLAGenerationMixin):

    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: GatedDeltaNet2Config):
        super().__init__(config)
        self.model = GatedDeltaNet2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.criterion = None
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embeddings

    def set_input_embeddings(self, value):
        self.model.embeddings = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    @deprecate_kwarg("num_logits_to_keep", version="4.50", new_name="logits_to_keep")
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        past_key_values: Cache | list[torch.FloatTensor] | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | None = 0,
        **kwargs: Unpack[dict],
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs,
        )

        hidden_states = outputs[0]

        loss, logits = None, None
        if not self.config.fuse_linear_cross_entropy or labels is None:
            logits = self.lm_head(hidden_states if logits_to_keep is None else hidden_states[:, -logits_to_keep:])
        if labels is not None:
            if getattr(self, 'criterion', None) is None:
                if self.config.fuse_linear_cross_entropy:
                    criterion = FusedLinearCrossEntropyLoss(use_l2warp=self.config.use_l2warp)
                elif self.config.fuse_cross_entropy:
                    criterion = FusedCrossEntropyLoss(inplace_backward=True)
                else:
                    criterion = nn.CrossEntropyLoss()
            else:
                criterion = self.criterion
            labels = labels.to(hidden_states.device)
            labels = torch.cat((labels[..., 1:], torch.full_like(labels[:, :1], criterion.ignore_index)), 1)
            if self.config.fuse_linear_cross_entropy:
                loss = criterion(hidden_states, labels, self.lm_head.weight, self.lm_head.bias)
            else:
                loss = criterion(logits.view(labels.numel(), -1), labels.view(-1))

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values if hasattr(outputs, 'past_key_values') else None,
        )


# ---------------------------------------------------------------------------
# Register with HuggingFace AutoModel
# ---------------------------------------------------------------------------

AutoConfig.register(GatedDeltaNet2Config.model_type, GatedDeltaNet2Config, exist_ok=True)
AutoModel.register(GatedDeltaNet2Config, GatedDeltaNet2Model, exist_ok=True)
AutoModelForCausalLM.register(GatedDeltaNet2Config, GatedDeltaNet2ForCausalLM, exist_ok=True)
