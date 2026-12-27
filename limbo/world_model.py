"""Dreamer 4 style action-conditioned world model: x-prediction flow matching with diffusion forcing."""


from itertools import accumulate

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float, Int
from torch import Tensor

from limbo.losses import FeatureHead, FeatureTarget, GridFeatureHead, cosine_loss
from limbo.nn import Block, Patchify, TimestepEncoder, Unpatchify, rope_1d, rope_2d, rope_neutral, rope_slots
from limbo.tokenizer import Tokenizer, build_tokenizer

# traj.npy action_version 3, see docs/action-space.md
ACTION_COLUMNS = ("mouse_dx", "mouse_dy", "key_w", "key_a", "key_s", "key_d", "key_space", "key_ctrl", "key_shift",
                  "btn_left", "btn_right", "hotbar", "key_e", "key_q")


def noise_blocks(t: Tensor, prob: float, level: float = 0.2, max_blocks: int = 3, max_len: int = 5) -> Tensor:
    """In `prob` of clips, drop 1..max_blocks contiguous runs to signal levels < `level`."""
    b, length = t.shape
    pos = torch.arange(length, device=t.device)
    start = torch.randint(0, length, (b, max_blocks, 1), device=t.device)
    run = torch.randint(1, max_len + 1, (b, max_blocks, 1), device=t.device)
    active = torch.arange(max_blocks, device=t.device)[:, None] < torch.randint(1, max_blocks + 1, (b, 1, 1), device=t.device)
    hit = ((pos >= start) & (pos < start + run) & active).any(1) & (torch.rand(b, 1, device=t.device) < prob)
    return torch.where(hit, torch.rand_like(t) * level, t)


def signal_levels(b: int, length: int, device, t_dist: str = "uniform", ln_m: float = 0.0, ln_s: float = 1.0,
                  shift: float = 1.0, blocks: float = 0.0, block_level: float = 0.2, block_max: int = 3, block_len: int = 5,
                  uniform: float = 0.0) -> Tensor:
    """Per-frame signal levels in [0, 1] (0=noise, 1=clean), with optional SD3 shift, noise blocks, and uniform clips."""
    def draw(n):
        if t_dist == "logit_normal":
            return torch.sigmoid(torch.randn(b, n, device=device) * ln_s + ln_m)
        return torch.rand(b, n, device=device)

    t = draw(length)
    if blocks:
        t = noise_blocks(t, blocks, block_level, block_max, block_len)
    if uniform:
        t = torch.where(torch.rand(b, 1, device=device) < uniform, draw(1).expand(b, length), t)
    return t / (shift - (shift - 1) * t)


STATE_MODES = ("tied", "given", "estimate", "independent")
VIEW_MODES = ("tied", "cross", "independent")


def pick(schedule: dict[str, float], modes: tuple[str, ...], b: int, device) -> Tensor:
    """A mode index per clip, drawn with the shares in `schedule`; the last mode takes the rest."""
    u = torch.rand(b, 1, device=device)
    edges = accumulate(schedule.get(m, 0.0) for m in modes[:-1])
    return sum((u >= edge for edge in edges), torch.zeros(b, 1, dtype=torch.long, device=device))


def stream_levels(pattern: Tensor, state: Tensor, state_schedule: dict[str, float], clean_min: float = 0.9,
                  clean_prefix: float = 0.0, wrist: Tensor | None = None,
                  view_schedule: dict[str, float] | None = None) -> tuple[Tensor, Tensor]:
    """Assign per-view (`b t v`) and state (`b t`) signal levels from `state_schedule` / `view_schedule`."""
    b, length = pattern.shape
    device = pattern.device

    def clean(like):
        return clean_min + (1 - clean_min) * torch.rand_like(like)

    mode = pick(state_schedule, STATE_MODES, b, device)
    views = [torch.where(mode == 2, clean(pattern), pattern)]
    ts = torch.where(mode == 0, pattern, torch.where(mode == 1, clean(pattern), state))
    if wrist is not None:
        mode = pick(view_schedule or {}, VIEW_MODES, b, device)
        cross, ext_clean = mode == 1, torch.rand(b, 1, device=device) < 0.5
        views = [torch.where(cross & ext_clean, clean(pattern), views[0]),
                 torch.where(cross & ~ext_clean, clean(pattern), torch.where(mode == 2, wrist, pattern))]
    t = torch.stack(views, -1)
    if clean_prefix:
        k = torch.randint(1, length // 2 + 1, (b, 1), device=device)
        prefix = (torch.arange(length, device=device) < k) & (torch.rand(b, 1, device=device) < clean_prefix)
        t, ts = torch.where(prefix[..., None], clean(t), t), torch.where(prefix, clean(ts), ts)
    return t, ts


def column_levels(t: Tensor, width: int) -> Tensor:
    """Levels per frame (`b t`) or per frame and view (`b t v`) over a latent's columns, its views side by side."""
    t = t if t.ndim == 3 else t[..., None]
    return t.repeat_interleave(width // t.shape[-1], -1)[:, :, None, None]


class ActionSpace:
    """Discrete ([lo, hi]) and continuous ({mean, std}) action columns; NaN maps to -100."""

    def __init__(self, mouse_max: int = 15, ranges: dict[str, list[int] | dict] | None = None):
        self.ranges = ranges or {c: [0, 1] for c in ACTION_COLUMNS} | {
            "mouse_dx": [-mouse_max, mouse_max], "mouse_dy": [-mouse_max, mouse_max], "hotbar": [0, 9]}
        self.columns = list(self.ranges)
        self.continuous = {c: r for c, r in self.ranges.items() if isinstance(r, dict)}
        self.sizes = {c: hi - lo + 1 for c, (lo, hi) in self.ranges.items() if c not in self.continuous}

    def classes(self, actions: Float[Tensor, "b t a"]) -> dict[str, Tensor]:
        out = {}
        for i, c in enumerate(self.columns):
            if c in self.sizes:
                lo, hi = self.ranges[c]
                x = actions[..., i]
                out[c] = torch.where(x.isnan(), -100, x.nan_to_num().round().clamp(lo, hi) - lo).long()
        return out


class ActionEmbed(nn.Module):
    """Sums per-column action embeddings into one token per frame; frame 0 and all-NaN frames use `mask`."""

    def __init__(self, dim: int, space: ActionSpace):
        super().__init__()
        self.space = space
        self.embeds = nn.ModuleDict({c: nn.Embedding(n, dim) for c, n in space.sizes.items()})
        for emb in self.embeds.values():
            nn.init.normal_(emb.weight, std=0.02)
        self.cont_index = [space.columns.index(c) for c in space.continuous]
        self.cont_in = nn.Parameter(torch.randn(2, len(self.cont_index), dim) * 0.02) if self.cont_index else None
        self.register_buffer("cont_stats", torch.tensor([[r["mean"], r["std"]] for r in space.continuous.values()]
                                                        ).view(-1, 2), persistent=False)
        self.fuse = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = nn.RMSNorm(dim)
        self.mask = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def embed(self, actions: Float[Tensor, "b t a"]) -> Float[Tensor, "b t 1 d"]:
        # summed, not concatenated, so any set of columns makes one token, and a missing one (-100) adds nothing
        e = sum(self.embeds[c](k.clamp(min=0)) * (k >= 0)[..., None] for c, k in self.space.classes(actions).items())
        if self.cont_in is not None:
            x = actions[..., self.cont_index].float()
            valid = ~x.isnan()
            x = ((x - self.cont_stats[:, 0]) / self.cont_stats[:, 1]).nan_to_num()
            e = e + x @ self.cont_in[0] + valid.float() @ self.cont_in[1]
        return self.norm(self.fuse(e))[:, :, None]

    def forward(self, actions: Float[Tensor, "b t a"]) -> Float[Tensor, "b t 1 d"]:
        unknown = actions.isnan().all(-1)
        unknown[:, 0] = True
        return torch.where(unknown[..., None, None], self.mask, self.embed(actions))


class Agent(nn.Module):
    """Isolated task-conditioned agent tokens with policy and reward heads (Dreamer 4 phase 2)."""

    def __init__(self, dim: int, space: ActionSpace, num_tokens: int = 1, num_tasks: int = 1):
        super().__init__()
        assert not space.continuous, "the policy heads predict categorical actions only"
        self.space = space
        self.task_embed = nn.Embedding(num_tasks, dim)
        self.token_embed = nn.Parameter(torch.randn(num_tokens, dim) * 0.02)
        nn.init.normal_(self.task_embed.weight, std=0.02)
        head = lambda out: nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, out))
        self.policy_heads = nn.ModuleDict({c: head(n) for c, n in space.sizes.items()})
        self.reward_head = head(1)

    def tokens(self, task: Int[Tensor, "b"], length: int) -> Float[Tensor, "b t k d"]:
        return self.task_embed(task)[:, None, None] + self.token_embed.expand(task.shape[0], length, -1, -1)

    def policy_loss(self, agent: Float[Tensor, "b t k d"], actions: Float[Tensor, "b t a"]) -> Tensor:
        """Predict the action taken at each frame from the first agent token. Frame 0 has none to predict."""
        h = agent[:, 1:, 0]
        targets = self.space.classes(actions[:, 1 : agent.shape[1]])
        loss = sum(F.cross_entropy(self.policy_heads[c](h).flatten(0, 1).float(), k.flatten(), reduction="sum")
                   for c, k in targets.items())
        return loss / sum((k >= 0).sum() for k in targets.values()).clamp(min=1)

    def reward_loss(self, agent: Float[Tensor, "b t k d"], rewards: Float[Tensor, "b t"]) -> Tensor:
        return F.mse_loss(self.reward_head(agent[:, :, -1]).squeeze(-1).float(), rewards.float())


class WorldModel(nn.Module):
    """Space/time transformer over `[latent | reg | action | time | state | registers | agent]` per frame."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        *,
        dim: int = 768,
        depth: int = 12,
        heads: int = 12,
        kv_heads: int | None = None,
        patch_size: int = 1,
        ffn_mult: int = 3,
        num_registers: int = 4,
        height: int = 128,
        width: int = 128,
        max_length: int = 128,
        time_every: int = 3,
        qk_norm: bool = False,
        bottleneck: int | None = None,
        mouse_max: int = 15,
        slot_group: int = 1,
        encode_window: int = 1,
        repa_layer: int = 0,
        repa_grid: tuple[int, int] = (16, 16),
        repa_dim: int = 384,
        reg_model: str = "",
        num_agent_tokens: int = 0,
        num_tasks: int = 1,
        latent_mean: list[float] | None = None,  # per latent channel, from scripts/latent_stats.py
        latent_std: list[float] | None = None,
        input_norm: bool = False,
        action_ranges: dict[str, list[int] | dict] | None = None,  # columns other than Minecraft's, see ActionSpace
        state_columns: dict[str, list[float]] | None = None,  # name -> [mean, std, symlog scale or 0]
        views: int = 1,
    ):
        super().__init__()
        self.tokenizer = tokenizer.freeze()
        self.dim, self.patch_size, self.num_agent_tokens = dim, patch_size, num_agent_tokens
        self.slot_latent = tokenizer.latent_layout in ("set", "seq")
        self.views = views
        assert views == 1 or not self.slot_latent, "several views need a grid latent"
        self.slot_group = slot_group
        self.encode_window = encode_window
        assert encode_window == 1 or hasattr(tokenizer, "encode_windowed"), "encode_window needs the causal mae tokenizer"
        channels = tokenizer.latent_channels * slot_group
        if self.slot_latent:
            assert patch_size == 1, f"a slot latent cannot be patched, got patch_size={patch_size}"
            assert tokenizer.latent_tokens % slot_group == 0, f"{tokenizer.latent_tokens} slots in groups of {slot_group}"
        else:
            assert slot_group == 1, "slot_group needs a slot latent"
        num_tokens = tokenizer.latent_tokens // slot_group if self.slot_latent else None
        # a grid latent is z-scored per channel, so every channel has the same signal-to-noise ratio at a given level
        assert latent_mean is None or not self.slot_latent, "latent stats are for a grid latent"
        c = tokenizer.latent_channels
        self.register_buffer("latent_mean", torch.tensor(latent_mean or [0.0] * c).view(c, 1, 1), persistent=False)
        self.register_buffer("latent_std", torch.tensor(latent_std or [1.0] * c).view(c, 1, 1), persistent=False)

        self.patch_embed = Patchify(dim, channels, patch_size, bottleneck, input_norm)
        self.slot_embed = nn.Parameter(torch.randn(num_tokens, dim) * 0.02) if self.slot_latent else None
        self.view_embed = nn.Parameter(torch.randn(views, dim) * 0.02) if views > 1 else None
        self.action_space = ActionSpace(mouse_max, action_ranges)
        self.action_embed = ActionEmbed(dim, self.action_space)
        self.time_embed = TimestepEncoder(dim)
        self.state_names = list(state_columns or {})
        if self.state_names:
            self.register_buffer("state_stats", torch.tensor(list(state_columns.values())), persistent=False)
            self.state_in = nn.Parameter(torch.randn(2, len(self.state_names), dim) * 0.02)  # value, presence
            self.state_fuse = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim), nn.RMSNorm(dim))
            self.state_time = TimestepEncoder(dim)
            self.state_out = nn.Linear(dim, len(self.state_names))
        self.registers = nn.Parameter(torch.randn(num_registers, dim))
        self.agent = Agent(dim, self.action_space, num_agent_tokens, num_tasks) if num_agent_tokens else None
        self.heads, self.block_args = heads, dict(ffn_mult=ffn_mult, qk_norm=qk_norm, kv_heads=kv_heads)
        self.blocks = nn.ModuleList(
            [
                Block(dim, heads, space=(i + 1) % time_every != 0, time=(i + 1) % time_every == 0,
                      num_isolated=num_agent_tokens, num_layers=depth, **self.block_args)
                for i in range(depth)
            ]
        )
        self.head = Unpatchify(dim, channels, patch_size)
        self.feat_target = None
        if reg_model:
            assert self.slot_latent, "REG packs its token into slots"
            self.feat_target = FeatureTarget(reg_model)
            assert self.feat_target.embed_dim % channels == 0, f"a {self.feat_target.embed_dim}-d class token in {channels}-channel slots"
            self.reg_slots = self.feat_target.embed_dim // channels
            self.reg_in = nn.Linear(self.feat_target.embed_dim, dim)
            self.reg_out = Unpatchify(dim, self.feat_target.embed_dim, 1)
        self.repa_layer = repa_layer
        assert repa_layer <= depth, f"REPA aligns block {repa_layer} of {depth}"
        self.repa_head = None
        if repa_layer and self.slot_latent:
            self.repa_head = FeatureHead(latent_dim=dim, dim=dim, heads=heads, num_slots=num_tokens,
                                         ordered=tokenizer.latent_layout == "seq", grid=tuple(repa_grid),
                                         out_dim=repa_dim, ffn=False)
        elif repa_layer:
            self.repa_head = GridFeatureHead(dim=dim, out_dim=repa_dim, grid=repa_grid, views=views)

        head_dim = dim // heads
        sin_t, cos_t = rope_1d(head_dim, max_length, base=1000.0)
        if self.slot_latent:
            gh, gw = num_tokens, 1
            sin_g, cos_g = rope_slots(gh, head_dim, tokenizer.latent_layout == "seq", base=1000.0)
        else:
            gh = height // (tokenizer.resolution_reduction * patch_size)
            gw = width // (tokenizer.resolution_reduction * patch_size)
            sin_g, cos_g = rope_2d(head_dim, gh, gw, base=1000.0)
        sin_x, cos_x = rope_neutral(1 + views + bool(reg_model) + bool(self.state_names) + num_registers + num_agent_tokens, head_dim)
        for name, value in dict(sin_t=sin_t, cos_t=cos_t, sin_x=sin_x, cos_x=cos_x,
                                sin_g=sin_g.view(gh, gw, -1).repeat(1, views, 1), cos_g=cos_g.view(gh, gw, -1).repeat(1, views, 1)).items():
            self.register_buffer(name, value, persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.tokenizer.eval()  # always frozen
        return self

    @torch.no_grad()
    def encode(self, frames: Float[Tensor, "b t c h w"]) -> Float[Tensor, "b t d h w"]:
        views = rearrange(frames, "b t c h (v w) -> (v b) t c h w", v=self.views)
        if self.encode_window > 1:
            z = self.tokenizer.encode_windowed(views, self.encode_window)
        else:
            # a tokenizer with temporal layers encodes frame by frame, so a latent depends on its frame alone
            z = getattr(self.tokenizer, "encode_per_frame", self.tokenizer.encode)(views)
        if not self.slot_latent:
            return rearrange((z - self.latent_mean) / self.latent_std, "(v b) t d h w -> b t d h (v w)", v=self.views)
        z = rearrange(z, "b t (n g) d -> b t (g d) n 1", g=self.slot_group)
        if self.feat_target is not None:
            cls = F.rms_norm(self.feat_target(frames, cls=True).float(), (self.feat_target.embed_dim,)).to(z.dtype)
            z = torch.cat([z, rearrange(cls, "b t 1 (s d) -> b t d s 1", s=self.reg_slots)], dim=3)
        return z

    @torch.no_grad()
    def decode(self, latents: Float[Tensor, "b t d h w"]) -> Float[Tensor, "b t c h w"]:
        if self.feat_target is not None:
            latents = latents[:, :, :, : -self.reg_slots]
        if self.slot_latent:
            latents = rearrange(latents, "b t (g d) n 1 -> b t (n g) d", g=self.slot_group)
        else:
            latents = rearrange(latents * self.latent_std + self.latent_mean, "b t d h (v w) -> (v b) t d h w", v=self.views)
        frames = getattr(self.tokenizer, "decode_per_frame", self.tokenizer.decode)(latents)
        return rearrange(frames, "(v b) t c h w -> b t c h (v w)", v=self.views)

    def forward(
        self,
        x: Float[Tensor, "b t c h w"],  # noisy latents
        *,
        action_tokens: Float[Tensor, "b t 1 d"],
        t: Float[Tensor, "b t"] | Float[Tensor, "b t v"],  # signal level per frame (or view), 0 = noise, 1 = clean
        state_tokens: Float[Tensor, "b t 1 d"] | None = None,  # see state_input
        agent_tokens: Float[Tensor, "b t k d"] | None = None,
        kv_cache: list | None = None,  # one (k, v) per time block, from earlier frames
        repa: bool = False,
    ) -> tuple:
        """Returns (pred_latent, pred_state, agent_out, kv_cache[, repa_features])."""
        assert (agent_tokens is not None) == bool(self.num_agent_tokens), "agent tokens must match num_agent_tokens"
        assert (state_tokens is not None) == bool(self.state_names), "state tokens must match state_columns"
        reg = self.feat_target is not None
        if reg:
            x, cls = x[:, :, :, : -self.reg_slots], x[:, :, :, -self.reg_slots :]
        b, length, _, h, w = x.shape
        hp, wp = h // self.patch_size, w // self.patch_size

        latent = self.patch_embed(x)
        if self.slot_embed is not None:
            latent = latent + self.slot_embed
        if self.view_embed is not None:
            latent = latent + self.view_embed.repeat_interleave(wp // self.views, 0).repeat(hp, 1)
        t = t if t.ndim == 3 else t[..., None].expand(-1, -1, self.views)
        time = self.time_embed(t.flatten(1)).view(b, length, self.views, -1)
        reg_token = [self.reg_in(rearrange(cls, "b t d s 1 -> b t 1 (s d)"))] if reg else []
        state = [state_tokens] if state_tokens is not None else []
        tokens = [latent, *reg_token, action_tokens, time, *state, self.registers.expand(b, length, -1, -1)]
        x = torch.cat(tokens + ([agent_tokens] if agent_tokens is not None else []), dim=2)
        x, new_cache, features = self.backbone(x, hp, wp, kv_cache, repa)

        agent = x[:, :, -self.num_agent_tokens :] if self.num_agent_tokens else None
        pred = self.head(x[:, :, : hp * wp], hp=hp, wp=wp)
        if reg:
            cls = rearrange(self.reg_out(x[:, :, hp * wp : hp * wp + 1], hp=1, wp=1), "b t (s d) 1 1 -> b t d s 1", s=self.reg_slots)
            pred = torch.cat([pred, cls], dim=3)
        state_pred = self.state_out(x[:, :, hp * wp + reg + 1 + self.views]) if state else None
        out = pred, state_pred, agent, new_cache
        return (*out, features) if repa else out

    def normalize_state(self, s: Float[Tensor, "b t s"]) -> Float[Tensor, "b t s"]:
        mean, std, log = self.state_stats.unbind(-1)
        s = torch.where(log > 0, s.sign() * torch.log1p(s.abs() / log.clamp(min=1e-6)), s)
        return (s - mean) / std

    def denormalize_state(self, s: Float[Tensor, "b t s"]) -> Float[Tensor, "b t s"]:
        mean, std, log = self.state_stats.unbind(-1)
        s = s * std + mean
        return torch.where(log > 0, s.sign() * torch.expm1(s.abs()) * log, s)

    def state_token(self, s: Float[Tensor, "b t s"], valid: Tensor, t: Float[Tensor, "b t"]) -> Float[Tensor, "b t 1 d"]:
        """A noisy normalised state at signal level `t` as one token per frame; columns not `valid` add nothing."""
        value, presence = self.state_in
        valid = valid.to(s.dtype)
        return self.state_fuse((s * valid) @ value + valid @ presence)[:, :, None] + self.state_time(t)

    def state_input(self, state: Float[Tensor, "b t s"] | None, t: Float[Tensor, "b t"]) -> tuple[Tensor, Tensor, Tensor]:
        """Noise raw state (NaN for missing cols; None for unknown) to `t`: (token, norm_clean, valid)."""
        s = self.normalize_state(state.float()) if state is not None else torch.zeros(*t.shape, len(self.state_names), device=t.device)
        valid, s = ~s.isnan(), s.nan_to_num()
        ts = t[..., None]
        return self.state_token((1 - ts) * torch.randn_like(s) + ts * s, valid, t), s, valid

    def spatial_freqs(self, hp: int, wp: int, extra: int) -> tuple[Tensor, Tensor]:
        # the patch grid in use may be smaller than the one the cache was built for
        return (torch.cat([self.sin_g[:hp, :wp].flatten(0, 1), self.sin_x[:extra]]),
                torch.cat([self.cos_g[:hp, :wp].flatten(0, 1), self.cos_x[:extra]]))

    def backbone(self, x: Float[Tensor, "b t p d"], hp: int, wp: int, kv_cache: list | None = None,
                 repa: bool = False) -> tuple[Tensor, list, Tensor | None]:
        start = 0 if not kv_cache else kv_cache[0][0].shape[2]
        freqs_t = (self.sin_t[start : start + x.shape[1]], self.cos_t[start : start + x.shape[1]])
        freqs_s = self.spatial_freqs(hp, wp, x.shape[2] - hp * wp)
        new_cache, layer, features = [], 0, None
        for i, block in enumerate(self.blocks):
            cache = kv_cache[layer] if (kv_cache and block.time) else None
            x, kv = block(x, freqs_t=freqs_t, freqs_s=freqs_s, kv_cache=cache)
            if block.time:
                new_cache.append(kv)
                layer += 1
            if repa and i + 1 == self.repa_layer:
                z = x[:, :, : hp * wp]
                features = self.repa_head(z if self.slot_latent else rearrange(z, "b t (h w) d -> b t h w d", h=hp))
        return x, new_cache, features

    def one_pass(self, x1: Float[Tensor, "b t c h w"], actions: Float[Tensor, "b t a"],
                 t: Float[Tensor, "b t"]) -> tuple[Tensor, Tensor]:
        """Noise each frame to `t` and predict it back in one pass: (prediction, its clean target)."""
        texp = column_levels(t, x1.shape[-1])
        xt = (1 - texp) * torch.randn_like(x1) + texp * x1
        state = self.state_input(None, torch.zeros_like(t))[0] if self.state_names else None
        pred, _, _, _ = self(xt, action_tokens=self.action_embed(actions), t=t, state_tokens=state)
        return pred, x1

    def loss(
        self,
        frames: Float[Tensor, "b t c h w"],  # pixels in [0, 1]
        actions: Float[Tensor, "b t a"],
        state: Float[Tensor, "b t s"] | None = None,  # raw, with NaN where the robot has no such column
        *,
        state_weight: float = 0.25,
        state_schedule: dict[str, float] | None = None,  # see stream_levels
        view_schedule: dict[str, float] | None = None,
        t_dist: str = "uniform",  # see signal_levels
        ln_m: float = 0.0,
        ln_s: float = 1.0,
        t_shift: float = 1.0,
        noise_blocks: float = 0.0,
        noise_block_level: float = 0.2,
        noise_block_max: int = 3,
        noise_block_len: int = 5,
        uniform_clips: float = 0.0,
        clean_prefix: float = 0.0,
        clean_min: float = 0.9,
        agent_tokens: Float[Tensor, "b t k d"] | None = None,
        repa_target: Float[Tensor, "b t p d"] | None = None,  # the clean frames' encoder features, normalised
        repa_weight: float = 0.5,
        reg_weight: float = 0.03,  # the class token's share of the loss, as REG and SR-DiT
    ) -> tuple[Tensor, Tensor | None, dict[str, Tensor]]:
        """Diffusion-forcing x-prediction flow matching with weight 0.9t + 0.1 and optional REPA/REG/state terms."""
        x1 = self.encode(frames)
        b, length = x1.shape[:2]
        frame_levels = lambda: signal_levels(b, length, x1.device, t_dist, ln_m, ln_s, t_shift, noise_blocks,
                                             noise_block_level, noise_block_max, noise_block_len, uniform_clips)
        # the state's own draw has no shift, which is about latents. Its modes apply without a state too, so a run
        # without one samples its frames exactly as a run with one
        t, ts = stream_levels(frame_levels(), signal_levels(b, length, x1.device, t_dist, ln_m, ln_s),
                              state_schedule or {}, clean_min, clean_prefix,
                              frame_levels() if self.views > 1 else None, view_schedule)
        state_tokens = None
        if self.state_names:
            state_tokens, s, valid = self.state_input(state, ts if state is not None else torch.zeros_like(ts))
        texp = column_levels(t, x1.shape[-1])
        xt = (1.0 - texp) * torch.randn_like(x1) + texp * x1
        repa = repa_target is not None
        pred, state_pred, agent, _, *features = self(xt, action_tokens=self.action_embed(actions), t=t,
                                                     state_tokens=state_tokens, agent_tokens=agent_tokens, repa=repa)
        err = (pred.float() - x1.float()).pow(2)
        stats = {}
        if self.feat_target is not None:
            err, cls_err = err[:, :, :, : -self.reg_slots], err[:, :, :, -self.reg_slots :].mean(dim=(2, 3, 4))
            stats["reg"] = cls_err.mean().detach()
        loss = rearrange(err, "b t d h (v w) -> b t v (d h w)", v=self.views).mean(-1)
        total = ((loss + reg_weight * cls_err[..., None] if self.feat_target is not None else loss) * (0.9 * t + 0.1)).mean()
        stats |= {"t": t.detach(), "frame_loss": loss.detach()}
        if repa:
            stats["repa"] = cosine_loss(features[0], repa_target)   # REPA's: each patch's direction, not its size
            total = total + repa_weight * stats["repa"]
        if self.state_names and state is not None:
            state_err = ((state_pred.float() - s).pow(2) * valid).sum(-1) / valid.sum(-1).clamp(min=1)
            stats["state"] = state_err.mean().detach()
            total = total + state_weight * (state_err * (0.9 * ts + 0.1)).mean()
        return total, agent, stats


def build_world_model(model_args: dict) -> WorldModel:
    """The world model a checkpoint describes; its tokenizer comes from `tokenizer` / `tokenizer_ckpt`."""
    from limbo.head_world_model import HeadWorldModel

    args = dict(model_args)
    tokenizer = build_tokenizer(args.pop("tokenizer"), args.pop("tokenizer_ckpt", ""))
    return (HeadWorldModel if args.get("head_depth") else WorldModel)(tokenizer, **args)
