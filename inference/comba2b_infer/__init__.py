"""comba-2b-mm inference: chat/base document layout, grammar-constrained image/audio generation, codecs.

Importing this package puts the repository's ``src/`` (custom_models, mmcodec, third_party) on ``sys.path``.
The modules ``format`` and ``sampling`` need only numpy + tokenizers; ``model`` / ``codec`` need torch.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
ASSETS = REPO / "assets"
for _p in (SRC, SRC / "third_party" / "WavTokenizer"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
