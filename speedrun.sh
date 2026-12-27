#!/usr/bin/env bash
# The whole pipeline, end to end: tokenizer -> world model. Run from the repo root on the GPU box.
#
#   bash speedrun.sh                 # one GPU
#   NPROC=8 bash speedrun.sh         # one node, 8 GPUs (batch sizes are per GPU)
#
# Expects the shards from scripts/fetch_shards.sh in data/. Extra flags for every stage go in ARGS,
# e.g. ARGS="--steps 200 --wandb=" for a quick check that everything runs.
set -euo pipefail

NPROC=${NPROC:-1}
ARGS=${ARGS:-}
run() { if [ "$NPROC" -gt 1 ]; then torchrun --standalone --nproc_per_node="$NPROC" -m "$@"; else python -m "$@"; fi; }

# 1. the MAE tokenizer
run scripts.tok_train --run runs/mae --data data/mcdoom $ARGS

# 2. the world model on the frozen tokenizer
run scripts.wm_train --run runs/wm --data data/mcdoom --tokenizer mae --tokenizer-ckpt runs/mae $ARGS
