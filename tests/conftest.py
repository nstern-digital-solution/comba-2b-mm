"""Make src/ (custom_models, mmcodec) and inference/ (comba2b_infer) importable; no installation needed."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "inference"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
