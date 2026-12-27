#!/usr/bin/env bash
# Pull runs/ from a GPU box, sync their offline wandb logs, and optionally push checkpoints to a private HF repo.
# Run from the repo root with the venv active; wandb (and hf, for the upload) logged in here, nothing on the box.
#
#   bash scripts/pull_runs.sh user@host 22 [you/limbo-runs]
#
# Train on the box with --wandb-mode offline. Safe to re-run while runs are going: rsync only moves what changed,
# and wandb sync resumes each run under its own id.
set -euo pipefail

host="$1" port="$2" hf_repo="${3:-}"
key="${SSH_KEY:-$HOME/.ssh/ai_ed25519}"

ssh="ssh -i $key -p $port"

echo "== rsync $host:/root/limbo/runs -> runs/ (no checkpoints)"
rsync -az --exclude "*.pt" --exclude cache/ -e "$ssh" "$host:/root/limbo/runs/" runs/

# only a finished run's last checkpoint: the others are ~0.5 GB each with the optimizer state, and a run is
# finished once no trainer on the box has it as --run
echo "== final checkpoints"
for ckpt in $($ssh "$host" 'cd /root/limbo/runs && for d in */; do d=${d%/}
        last=$(ls "$d" | grep "^ckpt_.*\.pt$" | tail -1)
        [ -n "$last" ] && ! pgrep -f "[-]-run runs/$d( |$)" >/dev/null && echo "$d/$last"
    done' 2>/dev/null); do
    [ -f "runs/$ckpt" ] || rsync -az -e "$ssh" "$host:/root/limbo/runs/$ckpt" "runs/$ckpt"
done

echo "== wandb sync"
for run in runs/*/wandb/offline-run-*; do
    [ -d "$run" ] || continue
    log=$(ls "$run"/*.wandb 2>/dev/null | head -1)
    [ -n "$log" ] && [ "$log.synced" -nt "$log" ] && continue   # unchanged since its last sync
    wandb sync --include-synced --yes "$run" | tail -1   # again for runs still going
done

if [ -n "$hf_repo" ]; then
    echo "== hf upload -> $hf_repo"
    hf repos create "$hf_repo" --private --exist-ok >/dev/null
    for dir in runs/*/; do
        name=$(basename "$dir")
        hf upload "$hf_repo" "$dir" "$name" --include "*.pt" --include "recon_*.png" --quiet
    done
fi
