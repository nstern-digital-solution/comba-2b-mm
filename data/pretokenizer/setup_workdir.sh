#!/usr/bin/env bash
# The pretokenizer scripts were written to run from a flat working directory that holds the codec library, the text
# tokenizer, the quality ladder and the codec checkpoints. This script assembles that directory from the repository
# (symlinks) so the scripts run unmodified:
#
#   bash data/pretokenizer/setup_workdir.sh /path/to/workdir
#   cd /path/to/workdir && python pretokenize_fast.py --help
#
# You still have to place the codec checkpoints yourself:
#   assets/wavtokenizer.ckpt   WavTokenizer large-speech-75token  (see README, "Assets")
#   assets/wavtokenizer.yaml   (linked from the repository)
# Image tokens come from the published `flux2-1d-tokenizer` package; worker_stream.py / pretokenize*.py in this folder call
# ImageCodec.from_pretrained(...), which loads fmorgens/flux2-1d-tokenizer-preview (base.safetensors) from the Hub.
# Note: worker_stream.py still passes the legacy arguments "assets/run.pt" / "assets/vae"; src/mmcodec/image.py ignores them.
set -euo pipefail
W="${1:?usage: setup_workdir.sh WORKDIR}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
mkdir -p "$W/assets" "$W/vendor"
for f in "$HERE"/*.py; do ln -sf "$f" "$W/$(basename "$f")"; done
ln -sfn "$REPO/src/mmcodec" "$W/mmcodec"
ln -sfn "$REPO/src/third_party/WavTokenizer" "$W/vendor/WavTokenizer"
ln -sf "$REPO/assets/tokenizer.json" "$W/tokenizer.json"
ln -sf "$REPO/assets/quality_levels.json" "$W/quality_levels.json"
ln -sf "$REPO/assets/wavtokenizer.yaml" "$W/assets/wavtokenizer.yaml"
echo "workdir ready: $W  (add assets/wavtokenizer.ckpt; export S3_ENDPOINT S3_BUCKET AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY for S3 modes)"
