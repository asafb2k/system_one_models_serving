#!/usr/bin/env bash
# Download a Base Labs decision model into the elephant1-models Docker volume (/models/<name>), pinned to a revision.
# Usage: bash scripts/download-weights.sh [MODEL=bison-1] [REVISION]
#   bison-1 is ~61 GiB (BF16). The volume is the one the elephant-1 repo created; compose.yaml mounts it at /models.
set -euo pipefail
MODEL=${1:-bison-1}
case "$MODEL" in
  bison-1) DEFAULT_REV=bf8350b2c59eb6c36e95d02a2af870aec18724a7 ;;
  *)       DEFAULT_REV=main ;;
esac
REV=${2:-$DEFAULT_REV}

MSYS_NO_PATHCONV=1 docker run --rm \
  -v elephant1-models:/models \
  -e HF_HUB_ENABLE_HF_TRANSFER=0 \
  python:3.12-slim \
  sh -c "pip install -q --root-user-action=ignore 'huggingface_hub[hf_xet]' && \
         hf download baselabs/$MODEL --revision $REV --local-dir /models/$MODEL && \
         echo $REV > /models/$MODEL/REVISION && ls -la /models/$MODEL"
