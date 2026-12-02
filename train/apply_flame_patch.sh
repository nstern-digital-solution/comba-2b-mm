#!/usr/bin/env bash
# Clone flame at the commit the model was trained with and apply flame_mm.patch.
#   FLAME_DIR=$WORK/flame bash train/apply_flame_patch.sh
# flame_mm.patch (a git diff against flame/data.py and flame/train.py) adds: the pretokenized .bin loader (PretokenizedShards,
# and the switch to PermutedDocShards with USE_PERMUTED_LOADER=1), per-modality loss probes (PERMOD_EVERY), the Muon + AdamW
# split (USE_MUON=1, custom_models/muon.py) and the fused-linear cross-entropy l2warp term.
set -euo pipefail
FLAME_DIR="${FLAME_DIR:?set FLAME_DIR}"
FLAME_COMMIT=24dea9133e2166da89a563afbdcefb7c55615646
PATCH="$(cd "$(dirname "$0")" && pwd)/flame_mm.patch"
[ -d "$FLAME_DIR" ] || git clone https://github.com/fla-org/flame.git "$FLAME_DIR"
cd "$FLAME_DIR"
git checkout "$FLAME_COMMIT"
patch -p1 --dry-run < "$PATCH"      # fail loudly instead of half-applying
patch -p1 < "$PATCH"
python -m pip install -e .
echo "flame $FLAME_COMMIT + flame_mm.patch ready in $FLAME_DIR"
