"""MAR-style world model: causal backbone over near-clean context frames + small per-frame denoising head."""

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from limbo.nn import Block, Patchify, TimestepEncoder
from limbo.world_model import WorldModel, signal_levels


class HeadWorldModel(WorldModel):
    """Causal backbone over `(frame_k, action_{k+1})` conditioning a space-only denoising head for `frame_{k+1}`."""

    def __init__(self, tokenizer, *, head_depth: int = 4, **kwargs):
        super().__init__(tokenizer, **kwargs)
        assert self.feat_target is None and not self.repa_layer and not self.num_agent_tokens and not self.state_names, \
            "the head model has no REG, REPA, agent or state tokens"
        dim, channels = self.dim, self.tokenizer.latent_channels * self.slot_group
        self.head_in = Patchify(dim, channels, self.patch_size, kwargs.get("bottleneck"), kwargs.get("input_norm", False))
        self.head_cond = nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, dim))
        self.head_time = TimestepEncoder(dim)
        self.head_blocks = nn.ModuleList([Block(dim, self.heads, num_layers=head_depth, **self.block_args) for _ in range(head_depth)])

    def context(
        self,
        x: Float[Tensor, "b t c h w"],
        action_tokens: Float[Tensor, "b t 1 d"],  # the action after each frame
        level: Float[Tensor, "b t"],
        kv_cache: list | None = None,
    ) -> tuple[Float[Tensor, "b t p d"], list]:
        """The backbone's output latent tokens, one set per frame to condition the next, and the KV cache."""
        b, length, _, h, w = x.shape
        hp, wp = h // self.patch_size, w // self.patch_size
        latent = self.patch_embed(x)
        if self.slot_embed is not None:
            latent = latent + self.slot_embed
        x = torch.cat([latent, action_tokens, self.time_embed(level), self.registers.expand(b, length, -1, -1)], dim=2)
        x, cache, _ = self.backbone(x, hp, wp, kv_cache)
        return x[:, :, : hp * wp], cache

    def denoise(
        self, xt: Float[Tensor, "b t c h w"], cond: Float[Tensor, "b t p d"], t: Float[Tensor, "b t"]
    ) -> Float[Tensor, "b t c h w"]:
        hp, wp = xt.shape[3] // self.patch_size, xt.shape[4] // self.patch_size
        latent = self.head_in(xt) + self.head_cond(cond)
        if self.slot_embed is not None:
            latent = latent + self.slot_embed
        x = torch.cat([latent, self.head_time(t)], dim=2)
        freqs_s = self.spatial_freqs(hp, wp, 1)
        for block in self.head_blocks:
            x, _ = block(x, freqs_s=freqs_s)
        return self.head(x[:, :, : hp * wp], hp=hp, wp=wp)

    def one_pass(self, x1, actions, t):
        cond, _ = self.context(x1[:, :-1], self.action_embed.embed(actions[:, 1:]), torch.ones_like(t[:, 1:]))
        texp = t[:, 1:, None, None, None]
        xt = (1 - texp) * torch.randn_like(x1[:, 1:]) + texp * x1[:, 1:]
        return self.denoise(xt, cond, t[:, 1:]), x1[:, 1:]

    def loss(
        self,
        frames: Float[Tensor, "b t c h w"],  # pixels in [0, 1]
        actions: Float[Tensor, "b t a"],
        *,
        t_dist: str = "uniform",
        ln_m: float = 0.0,
        ln_s: float = 1.0,
        t_shift: float = 1.0,
        context_min: float = 0.8,  # backbone inputs get signal levels in [context_min, 1]
        head_samples: int = 2,  # noise draws per frame for the head, sharing one backbone pass
    ) -> tuple[Tensor, None, dict[str, Tensor]]:
        """x-prediction flow matching on the head with Dreamer 4's weight 0.9t + 0.1; stats as WorldModel.loss."""
        x1 = self.encode(frames)
        b, length = x1.shape[:2]
        level = context_min + (1 - context_min) * torch.rand(b, length - 1, device=x1.device)
        lexp = level[:, :, None, None, None]
        context = (1 - lexp) * torch.randn_like(x1[:, :-1]) + lexp * x1[:, :-1]
        cond, _ = self.context(context, self.action_embed.embed(actions[:, 1:]), level)

        target = x1[:, 1:].repeat(head_samples, 1, 1, 1, 1)
        t = signal_levels(b * head_samples, length - 1, x1.device, t_dist, ln_m, ln_s, t_shift)
        texp = t[:, :, None, None, None]
        xt = (1 - texp) * torch.randn_like(target) + texp * target
        pred = self.denoise(xt, cond.repeat(head_samples, 1, 1, 1), t)
        loss = (pred.float() - target.float()).pow(2).mean(dim=(2, 3, 4))
        return (loss * (0.9 * t + 0.1)).mean(), None, {"t": t.detach(), "frame_loss": loss.detach()}


class HeadEngine:
    """KV-cached rollout engine for HeadWorldModel; holds the newest frame in `pending` until the next action arrives."""

    def __init__(self, wm: HeadWorldModel, shift: float = 1.0, context_level: float = 1.0):
        self.wm, self.shift, self.context_level = wm, shift, context_level
        self.kv_cache: list | None = None
        self.length = 0  # frames in the cache, not counting the pending one

    def _context(self, latents: Tensor, action_tokens: Tensor) -> Tensor:
        level = torch.full(latents.shape[:2], self.context_level, device=latents.device)
        noise = torch.randn_like(latents) if self.context_level < 1 else 0.0
        cond, self.kv_cache = self.wm.context((1 - self.context_level) * noise + self.context_level * latents,
                                              action_tokens, level, self.kv_cache)
        self.length += latents.shape[1]
        return cond

    @torch.no_grad()
    def prime(self, latents: Float[Tensor, "b t c h w"], action_tokens: Float[Tensor, "b t 1 d"]) -> None:
        """`action_tokens[:, k]` is the action that led into frame k, as for Engine."""
        if latents.shape[1] > 1:
            self._context(latents[:, :-1], action_tokens[:, 1:])
        self.pending = latents[:, -1:]

    @torch.no_grad()
    def step(self, action_token: Float[Tensor, "b 1 1 d"], nfe: int = 16) -> Float[Tensor, "b 1 c h w"]:
        cond = self._context(self.pending, action_token)
        b, device = cond.shape[0], cond.device
        x = torch.randn_like(self.pending)
        levels = [u / (self.shift - (self.shift - 1) * u) for u in torch.linspace(0, 1, nfe + 1).tolist()]
        for t, t_next in zip(levels[:-1], levels[1:]):
            pred = self.wm.denoise(x, cond, torch.full((b, 1), t, device=device))
            x = x + (pred - x) / (1.0 - t) * (t_next - t)
        self.pending = x
        return x
