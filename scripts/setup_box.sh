#!/usr/bin/env bash
# Bring a fresh GPU VM to the point where training can start. Run it on the box, from the repo root.
#
#   bash scripts/setup_box.sh
#
# Leaves wandb and huggingface unauthenticated on purpose -- log in yourself afterwards:
#   source .venv/bin/activate && wandb login && hf auth login
set -euo pipefail

echo "== gpu"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || {
    echo "no nvidia-smi: this box has no GPU driver, stopping" >&2
    exit 1
}

echo "== apt"
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
# ffmpeg is not optional: torchcodec links its shared libraries and limbo.dataloader imports the
# decoder at module scope, so without it every trainer dies on import.
# python3-dev is needed too: inductor shells out to gcc against Python.h, so without it every
# compiled run dies on the first step with a CalledProcessError from triton.
sudo apt-get install -y -qq git rsync tmux ffmpeg python3-venv python3-dev build-essential

# Ubuntu 24.04 marks the system interpreter externally managed (PEP 668), so pip needs a venv.
echo "== venv"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install --quiet --upgrade pip

# Blackwell is sm_120. A wheel built against an older CUDA installs happily and then fails at the
# first kernel launch, so pick the index by compute capability rather than trusting the default.
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
echo "== torch (compute capability $CC)"
INDEX=""
[ "$CC" -ge 120 ] && INDEX="--index-url https://download.pytorch.org/whl/cu128"
# torchvision and torchcodec link against torch's C++ ABI and CUDA, so they must come from the same
# index. Left to PyPI they resolve to builds for a different CUDA and fail at import:
# "operator torchvision::nms does not exist" / "libnvrtc.so.13: cannot open shared object file".
pip install --quiet torch torchvision torchcodec $INDEX

echo "== package"
pip install --quiet -e .
pip install --quiet "huggingface_hub[hf_transfer]"   # only needed to fetch the shards
# -e . may have pulled PyPI builds back in as dependencies; pin them to the matching index again
pip install --quiet --force-reinstall --no-deps torchvision torchcodec $INDEX

echo "== check"
python - <<'PY'
import torch
import torchvision.ops  # noqa: F401  -- fails loudly on a torch/torchvision ABI mismatch
from torchcodec.decoders import VideoDecoder  # noqa: F401  -- the ffmpeg-linked import
from limbo.world_model import build_world_model

assert torch.cuda.is_available(), "torch cannot see the GPU"
cap = torch.cuda.get_device_capability()
arches = torch.cuda.get_arch_list()
print(f"torch {torch.__version__}  {torch.cuda.get_device_name(0)}  sm_{cap[0]}{cap[1]}")
assert f"sm_{cap[0]}{cap[1]}" in arches, f"this torch has no kernels for sm_{cap[0]}{cap[1]}: {arches}"

# a real kernel launch, because is_available() alone does not prove the arch is supported
x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
assert torch.isfinite(x @ x).all(), "matmul produced non-finite values"
print("cuda matmul ok, torchcodec + ffmpeg ok")

wm = build_world_model(dict(tokenizer="pixel", depth=2)).cuda()
print(f"model ok: {sum(p.numel() for p in wm.parameters()) / 1e6:.1f}M params on the pixel tokenizer")
PY

cat <<'EOF'

next:
  source .venv/bin/activate
  wandb login && hf auth login
  # then fetch the shards and start training
EOF
