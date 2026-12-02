"""
Comba + NSA Hybrid Model — registered as model_type="comba_nsa_hybrid"

Combines Comba (linear attention) layers with NSA (sparse attention) layers.
NSA layers are placed at configurable positions for targeted retrieval.

Compatible with flame/torchtitan via AutoModelForCausalLM.from_config().
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils.deprecation import deprecate_kwarg

from fla.layers.comba import Comba
from fla.layers.nsa import NativeSparseAttention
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

class CombaNSAConfig(PretrainedConfig):
    model_type = 'comba_nsa_hybrid'
    keys_to_ignore_at_inference = ['past_key_values']

    def __init__(
        self,
        hidden_size: int = 2048,
        num_hidden_layers: int = 29,
        vocab_size: int = 50257,
        max_position_embeddings: int = 65536,
        tie_word_embeddings: bool = True,
        # Comba params
        comba_num_heads: int = 16,
        comba_head_dim: int = 128,
        comba_expand_v: float = 2.0,
        comba_use_output_gate: bool = True,
        comba_use_short_conv: bool = True,
        comba_conv_size: int = 4,
        comba_use_output_correction: bool = True,
        comba_use_inner_decay: bool = True,
        comba_correction_factor: float = 1.0,
        attn_mode: str = "chunk",
        # NSA params
        nsa_layers: list | None = None,
        nsa_num_heads: int = 64,
        nsa_num_kv_heads: int = 4,
        nsa_head_dim: int = 32,
        nsa_block_size: int = 64,
        nsa_block_counts: int = 16,
        nsa_window_size: int = 512,
        nsa_rope_theta: float = 10000.0,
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

        self.comba_num_heads = comba_num_heads
        self.comba_head_dim = comba_head_dim
        self.comba_expand_v = comba_expand_v
        self.comba_use_output_gate = comba_use_output_gate
        self.comba_use_short_conv = comba_use_short_conv
        self.comba_conv_size = comba_conv_size
        self.comba_use_output_correction = comba_use_output_correction
        self.comba_use_inner_decay = comba_use_inner_decay
        self.comba_correction_factor = comba_correction_factor
        self.attn_mode = attn_mode

        self.nsa_layers = nsa_layers if nsa_layers is not None else [7, 14, 21, 28]
        self.nsa_num_heads = nsa_num_heads
        self.nsa_num_kv_heads = nsa_num_kv_heads
        self.nsa_head_dim = nsa_head_dim
        self.nsa_block_size = nsa_block_size
        self.nsa_block_counts = nsa_block_counts
        self.nsa_window_size = nsa_window_size
        self.nsa_rope_theta = nsa_rope_theta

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
# Block
# ---------------------------------------------------------------------------

class CombaNSABlock(GradientCheckpointingLayer):

    def __init__(self, config: CombaNSAConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.attn_norm = (RMSNorm if config.fuse_norm else nn.RMSNorm)(
            config.hidden_size, eps=config.norm_eps
        )

        if layer_idx in config.nsa_layers:
            self.attn = NativeSparseAttention(
                hidden_size=config.hidden_size,
                num_heads=config.nsa_num_heads,
                num_kv_heads=config.nsa_num_kv_heads,
                head_dim=config.nsa_head_dim,
                block_size=config.nsa_block_size,
                block_counts=config.nsa_block_counts,
                window_size=config.nsa_window_size,
                rope_theta=config.nsa_rope_theta,
                max_position_embeddings=config.max_position_embeddings,
                layer_idx=layer_idx,
            )
        else:
            self.attn = Comba(
                mode=config.attn_mode,
                hidden_size=config.hidden_size,
                expand_v=config.comba_expand_v,
                head_dim=config.comba_head_dim,
                num_heads=config.comba_num_heads,
                use_output_gate=config.comba_use_output_gate,
                use_short_conv=config.comba_use_short_conv,
                conv_size=config.comba_conv_size,
                use_output_correction=config.comba_use_output_correction,
                use_inner_decay=config.comba_use_inner_decay,
                correction_factor=config.comba_correction_factor,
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

class CombaNSAPreTrainedModel(PreTrainedModel):
    config_class = CombaNSAConfig
    base_model_prefix = 'model'
    supports_gradient_checkpointing = True
    _no_split_modules = ['CombaNSABlock']

    def _init_weights(self, module, **kwargs):
        if isinstance(module, Comba) and next(module.parameters()).device.type != 'meta':
            with torch.no_grad():
                if not getattr(module.A_log, '_is_hf_initialized', False):
                    module.A_log.copy_(nn.init.uniform_(module.A_log, a=0, b=16).log())
                module.A_log._no_weight_decay = True
                if not getattr(module.dt_bias, '_is_hf_initialized', False):
                    dt = torch.exp(
                        nn.init.uniform_(module.dt_bias) * (math.log(0.1) - math.log(0.001)) + math.log(0.001),
                    ).clamp(min=1e-4)
                    inv_dt = dt + torch.log(-torch.expm1(-dt))
                    module.dt_bias.copy_(inv_dt)
                module.dt_bias._no_weight_decay = True
        elif isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif hasattr(module, 'reset_parameters'):
            module.reset_parameters()


class CombaNSAModel(CombaNSAPreTrainedModel):

    def __init__(self, config: CombaNSAConfig):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            CombaNSABlock(config, i) for i in range(config.num_hidden_layers)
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


class CombaNSAForCausalLM(CombaNSAPreTrainedModel, FLAGenerationMixin):

    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: CombaNSAConfig):
        super().__init__(config)
        self.model = CombaNSAModel(config)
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

AutoConfig.register(CombaNSAConfig.model_type, CombaNSAConfig, exist_ok=True)
AutoModel.register(CombaNSAConfig, CombaNSAModel, exist_ok=True)
AutoModelForCausalLM.register(CombaNSAConfig, CombaNSAForCausalLM, exist_ok=True)
