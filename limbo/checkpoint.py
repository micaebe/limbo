"""Self-describing checkpoints: `{model_args, config, step, model, ema, optim}` (`weights_only=True`)."""

import os
from pathlib import Path

import torch
import torch.nn as nn

# frozen weights that come from their own download or checkpoint rather than from training
EXTERNAL = ("tokenizer.", "perceptual.", "feat_target.")


def latest(path: str | Path) -> Path:
    """A checkpoint file as given, or the newest one in a run directory."""
    path = Path(path)
    if path.is_file():
        return path
    found = sorted(path.glob("ckpt_*.pt"))
    if not found:
        raise FileNotFoundError(f"no checkpoints in {path}")
    return found[-1]


def save(run_dir: str, step: int, model: nn.Module, *, model_args: dict, config: dict, ema=None, optim: dict | None = None) -> Path:
    state = {k: v for k, v in model.state_dict().items() if not k.startswith(EXTERNAL)}
    path = Path(run_dir) / f"ckpt_{step:06d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model_args": model_args,
            "config": config,
            "step": step,
            "model": state,
            "ema": ema.state_dict() if ema is not None else None,
            "optim": {name: opt.state_dict() for name, opt in (optim or {}).items()},
        },
        tmp,
    )
    os.replace(tmp, path)  # a crash mid-write never leaves a truncated checkpoint behind
    return path


def load(path: str | Path, device: str = "cpu") -> dict:
    return torch.load(latest(path), map_location=device, weights_only=True)


def load_weights(model: nn.Module, ckpt: dict, use_ema: bool = False) -> None:
    """Strict weight load, ignoring frozen external modules, missing agent heads, and unused REPA heads."""
    state = dict(ckpt["model"])
    if use_ema and ckpt["ema"] is not None:
        state |= ckpt["ema"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith(EXTERNAL + ("agent.",))]
    unexpected = [k for k in unexpected if not k.startswith("repa_head.")]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
