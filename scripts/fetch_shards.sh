#!/usr/bin/env bash
# Pull the training shards from the Hub into data/. Run from the repo root with the venv active.
#
#   bash scripts/fetch_shards.sh
#
# Resumable: the Hub cache skips anything already complete, so re-run it after an interruption.
set -euo pipefail

export HF_XET_HIGH_PERFORMANCE=1   # Xet fast path; HF_HUB_ENABLE_HF_TRANSFER is deprecated and ignored

fetch() {
    local repo="$1" dest="$2"
    echo "== $repo -> $dest"
    hf download "$repo" --repo-type dataset --local-dir "$dest" --quiet
    echo "   $(find "$dest" -name '*.tar' | wc -l) shards, $(du -sh "$dest" | cut -f1)"
}

fetch micaebe/minecraft-doom data/mcdoom

cat <<'EOF'

--data for the tokenizer and the world model:
  data/mcdoom
EOF
