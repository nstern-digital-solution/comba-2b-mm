"""
Custom models for EuroHPC experiments.
Import this module to register all custom model types with HuggingFace AutoModel.

Usage:
    import custom_models  # registers comba_nsa_hybrid and PLE-wrapped models
    model = AutoModelForCausalLM.from_config(config)
"""

from custom_models.comba_nsa import CombaNSAConfig, CombaNSAForCausalLM, CombaNSAModel
from custom_models.gdn2 import GatedDeltaNet2Config, GatedDeltaNet2ForCausalLM, GatedDeltaNet2Model
from custom_models.ple_models import (
    PLECombaConfig, PLECombaForCausalLM,
    PLEGatedDeltaNetConfig, PLEGatedDeltaNetForCausalLM,
    PLEGatedDeltaNet2Config, PLEGatedDeltaNet2ForCausalLM,
    PLENSAConfig, PLENSAForCausalLM,
    PLECombaNSAConfig, PLECombaNSAForCausalLM,
    PLETransformerConfig, PLETransformerForCausalLM,
)
from custom_models.muon import (
    build_muon_optimizers, build_muon_lr_schedulers,
    MuonAuxAdamContainer, PerOptimizerLRSchedulersContainer, split_params_for_muon,
)

__all__ = [
    'CombaNSAConfig', 'CombaNSAForCausalLM', 'CombaNSAModel',
    'GatedDeltaNet2Config', 'GatedDeltaNet2ForCausalLM', 'GatedDeltaNet2Model',
    'PLECombaConfig', 'PLECombaForCausalLM',
    'PLEGatedDeltaNetConfig', 'PLEGatedDeltaNetForCausalLM',
    'PLEGatedDeltaNet2Config', 'PLEGatedDeltaNet2ForCausalLM',
    'PLENSAConfig', 'PLENSAForCausalLM',
    'PLECombaNSAConfig', 'PLECombaNSAForCausalLM',
    'PLETransformerConfig', 'PLETransformerForCausalLM',
    'build_muon_optimizers', 'build_muon_lr_schedulers',
    'MuonAuxAdamContainer', 'PerOptimizerLRSchedulersContainer', 'split_params_for_muon',
]
