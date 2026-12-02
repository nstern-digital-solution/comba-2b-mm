"""The 2B config parses and agrees with the token spec; if fla + transformers are installed the model class builds on the
meta device and has the documented parameter count (no weights, no GPU)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "train" / "configs" / "comba_swa_2B_mm.json").read_text())


def test_config_fields():
    assert CFG["model_type"] == "ple_comba" and CFG["use_ple"] is False
    assert CFG["vocab_size"] == 200704 and CFG["tie_word_embeddings"] is True
    assert CFG["hidden_size"] == 2048 and CFG["num_hidden_layers"] == 24 and CFG["head_dim"] == 128
    assert CFG["attn"]["layers"] == [5, 11, 17, 23]
    assert CFG["attn"]["window_size"] is None                       # "swa" in the file name is a stale misnomer: global attention
    assert (CFG["attn"]["num_heads"], CFG["attn"]["num_kv_heads"]) == (16, 8)
    assert CFG["attn"]["rope_theta"] == 1e6 and CFG["max_position_embeddings"] == 65536
    assert CFG["bos_token_id"] == 9 and CFG["eos_token_id"] == 0
    assert all(0 <= i < CFG["num_hidden_layers"] for i in CFG["attn"]["layers"])


def test_vocab_matches_token_spec():
    from comba2b_infer import format as F
    assert CFG["vocab_size"] == F.TOTAL_VOCAB == F.load_spec().total_vocab


def test_model_builds_with_documented_parameter_count():
    torch = pytest.importorskip("torch")
    pytest.importorskip("fla")
    from transformers import AutoConfig, AutoModelForCausalLM

    import custom_models  # noqa: F401  (registers ple_comba)
    cfg = AutoConfig.from_pretrained(str(ROOT / "train" / "configs" / "comba_swa_2B_mm.json"))
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    n = sum(p.numel() for p in model.parameters())                 # shared (tied) tensors counted once
    assert n == 1_965_007_104
