"""Shared training plumbing: distributed setup, logging, the LR schedule, EMA, gradient sync."""

import itertools
import math
import os
import random
from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn as nn


def compute_init(device: str = "") -> tuple[int, int, str]:
    """Init single-process or torchrun NCCL distributed training. Returns (rank, world_size, device)."""
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
        world_size = dist.get_world_size()
    else:
        rank, world_size = 0, 1
        device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    return rank, world_size, device


def compute_cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def print0(*args, **kwargs) -> None:
    if int(os.environ.get("RANK", 0)) == 0:
        print(*args, **kwargs, flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_lr(step: int, *, lr: float, total: int, warmup: int, min_fraction: float = 0.1) -> float:
    """Linear warmup, then cosine decay to `min_fraction` of the peak."""
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return lr * (min_fraction + 0.5 * (1.0 - min_fraction) * (1.0 + math.cos(progress * math.pi)))


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def make_optimizer(params: list[nn.Parameter], *, lr: float, weight_decay: float, betas=(0.9, 0.95)) -> torch.optim.AdamW:
    fused = all(p.is_cuda for p in params)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas, fused=fused)


def sync_params(model: nn.Module) -> None:
    """Broadcast rank 0's parameters and buffers to all ranks."""
    if not dist.is_initialized():
        return
    for t in itertools.chain(model.parameters(), model.buffers()):
        dist.broadcast(t.data, src=0)


def sync_buffers(module: nn.Module) -> None:
    """Broadcast rank 0's buffers to all ranks."""
    if not dist.is_initialized():
        return
    for b in module.buffers():
        dist.broadcast(b.data, src=0)


def sync_grads(params: list[nn.Parameter]) -> None:
    """Average gradients across ranks in one flat all-reduce (safe if a rank has None grads)."""
    if not dist.is_initialized() or not params:
        return
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([g.flatten() for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    for p, synced in zip(params, flat.split([p.numel() for p in params])):
        if p.grad is not None:
            p.grad.copy_(synced.view_as(p))
        elif synced.any():
            p.grad = synced.view_as(p).clone()


class EMA:
    """Exponential moving average of a module's trainable parameters."""

    def __init__(self, module: nn.Module, decay: float):
        self.decay = decay
        self.names = [n for n, p in module.named_parameters() if p.requires_grad]
        self.shadow = [p.detach().clone() for n, p in module.named_parameters() if p.requires_grad]

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        params = [p for p in module.parameters() if p.requires_grad]
        torch._foreach_lerp_(self.shadow, params, 1.0 - self.decay)

    @contextmanager
    @torch.no_grad()
    def applied(self, module: nn.Module):
        """Run the module on the EMA weights for the duration of the block."""
        params = [p for p in module.parameters() if p.requires_grad]
        live = [p.detach().clone() for p in params]
        torch._foreach_copy_(params, self.shadow)
        try:
            yield
        finally:
            torch._foreach_copy_(params, live)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return dict(zip(self.names, self.shadow))

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Parameters the state lacks keep the values they had."""
        for name, shadow in zip(self.names, self.shadow):
            if name in state:
                shadow.copy_(state[name])
