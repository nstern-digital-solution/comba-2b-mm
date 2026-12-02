"""
Muon (2D hidden-weight matrices) + AdamW (embeddings / LM head / norms / 1D / thin)
for flame's torchtitan trainer, using PyTorch's NATIVE torch.optim.Muon (added in
torch 2.9; Leonardo runs 2.11). No hand-rolled optimizer math — the Newton-Schulz
orthogonalization, momentum, and LR scaling are all stock PyTorch.

Muon is the token-efficiency win Kimi used for its linear/hybrid (gated-delta) models.
torch.optim.Muon is 2D-only and has NO built-in aux-Adam (it asserts on non-2D params:
"bias and embedding should be optimized by a standard method such as AdamW"), so we
split params and run two stock optimizers under one container.

DDP note: torch.optim.Muon is a purely local optimizer (no collectives). Under
data_parallel_replicate, gradients are all-reduced before the step, so every rank runs
identical Newton-Schulz on identical grads -> identical updates -> params stay in sync.

Enable via env USE_MUON=1. Tunables (first-run defaults; the exact Muon LR + scaling are
the main value to check against the Kimi Linear /
Moonlight recipe — the smoke only proves plumbing/stability, not the tuned value):
  MUON_LR            peak LR for the Muon matrix group           (default 2e-3)
  MUON_ADJUST_LR_FN  'match_rms_adamw' (Moonlight) | 'original'  (default match_rms_adamw)
  MUON_MOMENTUM                                                  (default 0.95)
  MUON_NS_STEPS      Newton-Schulz iterations                    (default 5)
The AdamW group reuses --optimizer.lr / betas / eps / weight_decay.
"""

import copy
import functools
import os

import torch
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)

try:
    from torchtitan.components.optimizer import OptimizersContainer
except Exception:  # pragma: no cover - only importable inside flame
    OptimizersContainer = object

try:
    from torchtitan.components.lr_scheduler import (
        LRSchedulersContainer,
        build_lr_schedulers,
    )
except Exception:  # pragma: no cover - only importable inside flame
    LRSchedulersContainer, build_lr_schedulers = object, None


def split_params_for_muon(model):
    """Muon for 2D hidden weight matrices; AdamW for everything else.

    AdamW keeps: embeddings + lm_head (the 200k vocab table), all norms (1D), biases
    (1D), and THIN 2D matrices (min dim < 32, e.g. Comba's a_proj/b_proj 2048x16 —
    Newton-Schulz on a rank-16 matrix is not meaningful). This split is mandatory, not
    just an optimization: torch.optim.Muon raises on any non-2D parameter.
    """
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n = name.lower()
        is_vocab = ("embed" in n) or ("lm_head" in n)
        if p.ndim == 2 and not is_vocab and min(p.shape) >= 32:
            muon.append(p)
        else:
            adamw.append(p)
    return muon, adamw


class MuonAuxAdamContainer(OptimizersContainer):
    """Holds one torch.optim.Muon + one torch.optim.AdamW per model part.

    torchtitan's base OptimizersContainer assumes ONE optimizer per model part (its
    state_dict zips model_parts with optimizers 1:1). We keep two per part, so we
    override state_dict/load_state_dict to pass BOTH optimizers for a part to torch DCP
    at once — get_optimizer_state_dict accepts an iterable of optimizers, and Muon's
    and AdamW's params are disjoint, so the merged FQN-keyed state has no collisions.
    step()/zero_grad()/register_step_post_hook come from the base class and just iterate
    self.optimizers (the flat [muon0, adamw0, muon1, adamw1, ...] list).
    """

    def __init__(self, model_parts, muon_kwargs, adamw_kwargs):
        self.model_parts = model_parts
        self.optimizers = []       # flat: for step/zero_grad + one LR scheduler each
        self._opts_per_part = []   # [[muon, adamw], ...]: for checkpoint mapping
        all_params = []
        for model in model_parts:
            muon_p, adamw_p = split_params_for_muon(model)
            muon = torch.optim.Muon(muon_p, **muon_kwargs)
            adamw = torch.optim.AdamW(adamw_p, **adamw_kwargs)
            n_m = sum(p.numel() for p in muon_p)
            n_a = sum(p.numel() for p in adamw_p)
            try:
                from torchtitan.tools.logging import logger
                logger.info(
                    f"Muon: {len(muon_p)} matrices ({n_m/1e6:.0f}M params, "
                    f"lr={muon_kwargs['lr']}, adjust_lr_fn={muon_kwargs.get('adjust_lr_fn')}) | "
                    f"AdamW: {len(adamw_p)} tensors ({n_a/1e6:.0f}M params, lr={adamw_kwargs['lr']})"
                )
            except Exception:
                pass
            self.optimizers += [muon, adamw]
            self._opts_per_part.append([muon, adamw])
            all_params += muon_p + adamw_p
        assert len(self.optimizers) == 2 * len(self.model_parts)
        self._post_init(all_params, {})

    def state_dict(self):
        func = functools.partial(
            get_optimizer_state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )
        return {
            k: v
            for sd in map(func, self.model_parts, self._opts_per_part)
            for k, v in sd.items()
        }

    def load_state_dict(self, state_dict):
        func = functools.partial(
            set_optimizer_state_dict,
            optim_state_dict=state_dict,
            options=StateDictOptions(flatten_optimizer_state_dict=True),
        )
        list(map(func, self.model_parts, self._opts_per_part))


def build_muon_optimizers(model_parts, job_config, ft_manager):
    """Drop-in replacement for torchtitan.build_optimizers, selected via USE_MUON=1."""
    if ft_manager is not None and getattr(ft_manager, "enabled", False):
        raise NotImplementedError("Muon path does not support TorchFT.")
    muon_kwargs = dict(
        # 6e-4 is a hair below Moonlight's RMS-matched 1.5B LR (8.3e-4 from its
        # scaling-law fit); 2e-3 was ~2.4x too hot for a ~2B model at our small
        # 524k-token batch. Override via MUON_LR.
        lr=float(os.environ.get("MUON_LR", "6e-4")),
        weight_decay=job_config.optimizer.weight_decay,
        momentum=float(os.environ.get("MUON_MOMENTUM", "0.95")),
        nesterov=True,
        ns_steps=int(os.environ.get("MUON_NS_STEPS", "5")),
        adjust_lr_fn=os.environ.get("MUON_ADJUST_LR_FN", "match_rms_adamw"),
    )
    adamw_kwargs = dict(
        lr=job_config.optimizer.lr,
        betas=(job_config.optimizer.beta1, job_config.optimizer.beta2),
        eps=job_config.optimizer.eps,
        weight_decay=job_config.optimizer.weight_decay,
    )
    return MuonAuxAdamContainer(model_parts, muon_kwargs, adamw_kwargs)


class PerOptimizerLRSchedulersContainer(LRSchedulersContainer):
    """Save/restore EACH scheduler's state, not just schedulers[0].

    torchtitan's stock LRSchedulersContainer saves only schedulers[0].state_dict()
    and, on load, applies it to ALL schedulers — valid ONLY when every optimizer
    shares one base_lr. Our Muon(6e-4) + AdamW(3e-4) split has two different base
    LRs, so the stock container would overwrite the AdamW scheduler's base_lrs with
    Muon's on the first resume -> AdamW silently runs at the Muon LR (~2x too hot)
    for every chunk after the first. A LambdaLR's state_dict includes base_lrs, so we
    must keep each scheduler's state separate. (Scheduler state must stay separate per group.)
    """

    def state_dict(self):
        return {str(i): s.state_dict() for i, s in enumerate(self.schedulers)}

    def load_state_dict(self, state_dict):
        for i, s in enumerate(self.schedulers):
            s.load_state_dict(copy.deepcopy(state_dict[str(i)]))


def build_muon_lr_schedulers(optimizers, job_config):
    """Drop-in for torchtitan.build_lr_schedulers, selected via USE_MUON=1. Reuses the
    stock warmup/stable/decay lambda, but returns the per-scheduler-stateful container
    so the two different base LRs (Muon vs AdamW) survive a checkpoint resume."""
    container = build_lr_schedulers(optimizers, job_config)
    # Same instance layout, only state_dict/load_state_dict differ — safe re-class.
    container.__class__ = PerOptimizerLRSchedulersContainer
    return container
