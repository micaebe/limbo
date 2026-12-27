"""Autoregressive generation with a KV cache: imagine one frame at a time from actions."""

import torch
from jaxtyping import Float
from torch import Tensor

from limbo.world_model import WorldModel


class Engine:
    """KV-cached frame-by-frame Euler sampler for WorldModel."""

    def __init__(self, wm: WorldModel, shift: float = 1.0, context_level: float = 1.0):
        self.wm = wm
        self.shift, self.context_level = shift, context_level
        self.kv_cache: list | None = None
        self.length = 0

    def _agent(self, b: int, length: int, device) -> Tensor | None:
        # isolated tokens cannot change the prediction, but a model trained with them expects them
        if self.wm.agent is None:
            return None
        return self.wm.agent.tokens(torch.zeros(b, dtype=torch.long, device=device), length)

    def _cached(self, latents: Tensor) -> tuple[Tensor, Tensor]:
        t = torch.full(latents.shape[:2], self.context_level, device=latents.device)
        noise = torch.randn_like(latents) if self.context_level < 1 else 0.0
        return (1 - self.context_level) * noise + self.context_level * latents, t

    @torch.no_grad()
    def prime(self, latents: Float[Tensor, "b t c h w"], action_tokens: Float[Tensor, "b t 1 d"],
              state: Float[Tensor, "b t s"] | None = None) -> None:
        """`state` is the context's raw state; without it a world model with a state starts from an unknown one."""
        b, length = latents.shape[:2]
        self.latent_shape, self.length = latents.shape[2:], length
        if length == 0:  # no context: the first step generates a frame from nothing, as frame 0 is trained
            self.kv_cache = []
            self.valid = torch.ones(b, 1, len(self.wm.state_names), dtype=torch.bool, device=latents.device)
            return
        cached, t = self._cached(latents)
        state_tokens = None
        if self.wm.state_names:
            state_tokens, _, valid = self.wm.state_input(state, t if state is not None else torch.zeros_like(t))
            self.valid = valid[:, -1:]
        _, _, _, self.kv_cache = self.wm(cached, action_tokens=action_tokens, t=t, state_tokens=state_tokens,
                                         agent_tokens=self._agent(b, length, latents.device))

    @torch.no_grad()
    def step(self, action_token: Float[Tensor, "b 1 1 d"], nfe: int = 16) -> Float[Tensor, "b 1 c h w"]:
        """The next frame's latent; with a state, it is denoised with the frame and left raw in `self.state`."""
        assert self.kv_cache is not None, "prime the engine first"
        assert self.length < self.wm.sin_t.shape[0], f"reached the {self.wm.sin_t.shape[0]}-frame limit of the time RoPE"
        b, device = action_token.shape[0], action_token.device
        agent = self._agent(b, 1, device)
        x = torch.randn((b, 1, *self.latent_shape), device=device)
        s = torch.randn(b, 1, len(self.wm.state_names), device=device) if self.wm.state_names else None
        tokens = lambda s, level: self.wm.state_token(s, self.valid, level) if s is not None else None
        levels = torch.linspace(0, 1, nfe + 1).tolist()
        levels = [u / (self.shift - (self.shift - 1) * u) for u in levels]
        for t, t_next in zip(levels[:-1], levels[1:]):
            level = torch.full((b, 1), t, device=device)
            pred, state_pred, _, _ = self.wm(x, action_tokens=action_token, t=level, state_tokens=tokens(s, level),
                                             agent_tokens=agent, kv_cache=self.kv_cache)
            x = x + (pred - x) / (1.0 - t) * (t_next - t)  # x-prediction -> velocity -> Euler step
            if s is not None:
                s = s + (state_pred - s) / (1.0 - t) * (t_next - t)
        cached, t = self._cached(x)
        state_tokens = None
        if s is not None:
            self.state = self.wm.denormalize_state(s).masked_fill(~self.valid, float("nan"))
            state_tokens = tokens(self._cached(s)[0], t)
        _, _, _, self.kv_cache = self.wm(cached, action_tokens=action_token, t=t, state_tokens=state_tokens,
                                         agent_tokens=agent, kv_cache=self.kv_cache)
        self.length += 1
        return x


def make_engine(wm: WorldModel, **kwargs) -> Engine:
    from limbo.head_world_model import HeadEngine, HeadWorldModel

    return (HeadEngine if isinstance(wm, HeadWorldModel) else Engine)(wm, **kwargs)


@torch.no_grad()
def rollout(
    wm: WorldModel,
    context: Float[Tensor, "b l c h w"],  # pixels in [0, 1]
    actions: Float[Tensor, "b t a"] | None,  # the whole horizon, context included
    nfe: int = 32,
    state: Float[Tensor, "b l s"] | None = None,  # the context's raw state, for a world model with one
    **engine_kwargs,
) -> Float[Tensor, "b t c h w"]:
    """Encode the context, imagine the remaining frames under `actions`, and decode everything."""
    latents = wm.encode(context)
    tokens = wm.action_embed(actions)
    engine = make_engine(wm, **engine_kwargs)
    engine.prime(latents, tokens[:, : latents.shape[1]], *([state] if state is not None else []))
    imagined = [engine.step(tokens[:, i : i + 1], nfe) for i in range(latents.shape[1], tokens.shape[1])]
    return wm.decode(torch.cat([latents, *imagined], dim=1))
