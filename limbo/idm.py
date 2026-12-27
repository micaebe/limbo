"""Inverse dynamics model (IDM): predicts per-transition actions and state deltas from pixel windows."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from limbo.nn import Block, Patchify, rope_1d, rope_2d
from limbo.tokenizer import Tokenizer
from limbo.world_model import ACTION_COLUMNS, ActionSpace

# Sliding 8-frame windows with stride 4 score each transition once, from the window where it has at least
# two frames before it and one after.
SCORED = slice(2, 6)

STATE_HEADS = {"move": 3, "turn": 2, "on_ground": 1, "in_water": 1, "blocked": 1, "target_hit": 1, "selected": 9}

# a blocked walk shows no motion, so these keys can't be read from its frames
WALK_KEYS = ("key_w", "key_a", "key_s", "key_d", "key_ctrl")


@torch.no_grad()
def decoder_augment(tokenizer: Tokenizer, frames: Float[Tensor, "b t c h w"], recon: float, noisy: float,
                    noise_max: float) -> Float[Tensor, "b t c h w"]:
    """Round-trip `recon` share cleanly and `noisy` share with latent noise <= `noise_max` through `tokenizer`."""
    b = frames.shape[0]
    n_recon, n = round(b * recon), round(b * (recon + noisy))
    if n == 0:
        return frames
    z = tokenizer.encode(frames[:n].float())
    t = 1 - noise_max * torch.rand(n, *[1] * (z.ndim - 1), device=z.device)
    t[:n_recon] = 1
    decoded = tokenizer.decode(t * z + (1 - t) * torch.randn_like(z)).clamp(0, 1)
    return torch.cat([decoded.to(frames.dtype), frames[n:]])


def state_targets(batch: dict) -> dict[str, Tensor]:
    """Per transition (frames t-1 -> t): the move in the view frame (forward, right, up; blocks), the turn
    (yaw + right, pitch + up; units of 15 degrees), and the flags and selected slot at frame t."""
    pos, look = batch["state_pos"].float(), batch["state_look"].float()
    d = pos[:, 1:] - pos[:, :-1]
    yaw = torch.deg2rad(look[:, :-1, 0])
    forward = -torch.sin(yaw) * d[..., 0] + torch.cos(yaw) * d[..., 2]
    right = -torch.cos(yaw) * d[..., 0] - torch.sin(yaw) * d[..., 2]
    turn = look[:, 1:] - look[:, :-1]
    turn[..., 0] = (turn[..., 0] + 180) % 360 - 180
    return {
        "move": torch.stack([forward, right, d[..., 1]], dim=-1),
        "turn": turn / 15,
        "on_ground": batch["state_on_ground"][:, 1:].float(),
        "in_water": batch["state_in_water"][:, 1:].float(),
        "blocked": batch["state_blocked"][:, 1:].float(),
        "target_hit": (batch["state_target_block"][:, 1:, 0] >= 0).float(),
        "selected": batch["state_selected"][:, 1:].long(),
    }


class IDM(nn.Module):
    def __init__(
        self,
        *,
        dim: int = 384,
        depth: int = 6,
        heads: int = 6,
        patch_size: int = 8,
        height: int = 128,
        width: int = 128,
        max_length: int = 32,
        time_every: int = 2,
        mouse_max: int = 15,
    ):
        super().__init__()
        self.action_space = ActionSpace(mouse_max)
        self.patch_embed = Patchify(dim, 6, patch_size)
        self.blocks = nn.ModuleList(
            [
                Block(dim, heads, space=(i + 1) % time_every != 0, time=(i + 1) % time_every == 0, causal_time=False,
                      num_layers=depth)
                for i in range(depth)
            ]
        )
        self.norm = nn.RMSNorm(dim)
        self.action_heads = nn.ModuleDict({c: nn.Linear(dim, n) for c, n in self.action_space.sizes.items()})
        self.state_heads = nn.ModuleDict({k: nn.Linear(dim, n) for k, n in STATE_HEADS.items()})

        head_dim = dim // heads
        sin_t, cos_t = rope_1d(head_dim, max_length, base=1000.0)
        sin_s, cos_s = rope_2d(head_dim, height // patch_size, width // patch_size, base=1000.0)
        for name, value in dict(sin_t=sin_t, cos_t=cos_t, sin_s=sin_s, cos_s=cos_s).items():
            self.register_buffer(name, value, persistent=False)

    def forward(self, frames: Float[Tensor, "b t c h w"]) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Pixels in [0, 1]. Returns action and state logits per transition, each (b, t-1, n)."""
        pairs = torch.cat([frames[:, :-1], frames[:, 1:]], dim=2) * 2 - 1
        x = self.patch_embed(pairs)
        length = x.shape[1]
        freqs_t, freqs_s = (self.sin_t[:length], self.cos_t[:length]), (self.sin_s, self.cos_s)
        for block in self.blocks:
            x, _ = block(x, freqs_t=freqs_t, freqs_s=freqs_s)
        h = self.norm(x.mean(2))
        return {c: head(h) for c, head in self.action_heads.items()}, {k: head(h) for k, head in self.state_heads.items()}

    def log_prob(self, frames: Float[Tensor, "b t c h w"], actions: Float[Tensor, "b t a"]) -> Float[Tensor, "b t-1 a"]:
        """Log-probability of each column of the actions taken, per transition (actions[:, 0] leads into the window)."""
        logits, _ = self(frames)
        targets = self.action_space.classes(actions[:, 1:])
        return torch.stack([logits[c].float().log_softmax(-1).gather(-1, targets[c][..., None])[..., 0]
                            for c in ACTION_COLUMNS], dim=-1)

    @torch.no_grad()
    def score(self, frames: Float[Tensor, "b t c h w"], actions: Float[Tensor, "b t a"], window: int = 8) -> Float[Tensor, "b t-1 a"]:
        """log_prob over a clip of any length (at least `window` frames) from windows with stride 4: each transition
        comes from a window where it lies in SCORED, the clip's first and last ones from the windows at its ends."""
        n = frames.shape[1]
        starts = list(range(0, n - window + 1, 4))
        if starts[-1] != n - window:
            starts.append(n - window)
        out = torch.empty(frames.shape[0], n - 1, actions.shape[-1], device=frames.device)
        for i, s in enumerate(starts):
            lo = 0 if i == 0 else SCORED.start
            out[:, s + lo : s + window - 1] = self.log_prob(frames[:, s : s + window], actions[:, s : s + window])[:, lo:]
        return out

    def loss(self, frames: Float[Tensor, "b t c h w"], actions: Float[Tensor, "b t a"], state: dict | None = None,
             state_weight: float = 1.0, blocked_weight: float = 1.0) -> tuple[Tensor, dict[str, Tensor]]:
        """Action cross-entropy (downweighting blocked walk keys) plus auxiliary state losses."""
        logits, state_logits = self(frames)
        targets = self.action_space.classes(actions[:, 1:])
        ce = lambda c: F.cross_entropy(logits[c].flatten(0, 1).float(), targets[c].flatten(), reduction="none").view(targets[c].shape)
        walk = 1 - (1 - blocked_weight) * state["blocked"] if state is not None else 1.0
        action_loss = sum((ce(c) * (walk if c in WALK_KEYS else 1.0)).mean() for c in ACTION_COLUMNS)
        action_loss = action_loss / len(ACTION_COLUMNS)
        if state is None:
            return action_loss, {"action_loss": action_loss.detach()}
        out = {k: v.float() for k, v in state_logits.items()}
        state_loss = (
            F.mse_loss(out["move"], state["move"])
            + F.mse_loss(out["turn"], state["turn"])
            + sum(F.binary_cross_entropy_with_logits(out[k][..., 0], state[k])
                  for k in ("on_ground", "in_water", "blocked", "target_hit"))
            + F.cross_entropy(out["selected"].flatten(0, 1), state["selected"].flatten())
        ) / 7
        return action_loss + state_weight * state_loss, {"action_loss": action_loss.detach(), "state_loss": state_loss.detach()}
