"""Transformer building blocks shared by the tokenizer and the world model, following Dreamer 4."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

Freqs = tuple[Tensor, Tensor]  # (sin, cos), each (positions, head_dim / 2)


def rope_1d(d: int, seq: int, base: float = 10000.0) -> Freqs:
    theta = 1.0 / (base ** (torch.arange(d // 2) / (d // 2)))
    angles = torch.arange(seq)[:, None] * theta[None, :]
    return angles.sin(), angles.cos()


def rope_2d(d: int, h: int, w: int, base: float = 10000.0) -> Freqs:
    """Half the channels rotate with the row, half with the column. Returns (h*w, d/2)."""
    assert d % 4 == 0, f"head dim must be divisible by 4, got {d}"
    sin_h, cos_h = rope_1d(d // 2, h, base)
    sin_w, cos_w = rope_1d(d // 2, w, base)
    grid = lambda a, b: torch.cat([a[:, None].expand(h, w, -1), b[None].expand(h, w, -1)], -1).flatten(0, 1)
    return grid(sin_h, sin_w), grid(cos_h, cos_w)


def rope_neutral(n: int, d: int) -> Freqs:
    """The identity rotation, for tokens that carry no position (registers, slots, actions)."""
    return torch.zeros(n, d // 2), torch.ones(n, d // 2)


def rope_slots(n: int, d: int, ordered: bool, base: float = 10000.0) -> Freqs:
    """Latent slots: positions 0..n-1 if they are a sequence, the identity rotation if they are a set."""
    return rope_1d(d, n, base) if ordered else rope_neutral(n, d)


def apply_rope(x: Float[Tensor, "b h p d"], freqs: Freqs) -> Float[Tensor, "b h p d"]:
    sin, cos = freqs
    x1, x2 = x.float()[..., ::2], x.float()[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2).to(x.dtype)


class MHA(nn.Module):
    """Multi-head attention with RoPE, GQA (`kv_heads`), KV cache, and optional trailing `num_isolated` tokens."""

    def __init__(self, dim, heads, *, causal, qk_norm=False, num_isolated=0, out_scale=None, kv_heads=None):
        super().__init__()
        assert not (num_isolated and causal), "isolated tokens are only supported in non-causal attention"
        self.heads, self.causal, self.num_isolated = heads, causal, num_isolated
        self.kv_heads = kv_heads or heads
        assert heads % self.kv_heads == 0, f"{heads} query heads cannot share {self.kv_heads} key/value heads"
        self.split = [dim, 2 * self.kv_heads * (dim // heads)]
        self.qkv = nn.Linear(dim, sum(self.split), bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        if out_scale is None:
            nn.init.zeros_(self.out.weight)
        else:
            self.out.weight.data.mul_(out_scale)
        self.q_norm = nn.RMSNorm(dim // heads) if qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(dim // heads) if qk_norm else nn.Identity()

    def forward(self, x: Float[Tensor, "b p d"], freqs: Freqs, kv_cache=None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        q, kv = self.qkv(x).split(self.split, dim=-1)
        q = rearrange(q, "b p (h d) -> b h p d", h=self.heads)
        k, v = rearrange(kv, "b p (two h d) -> two b h p d", two=2, h=self.kv_heads)
        q = apply_rope(self.q_norm(q), freqs)
        k = apply_rope(self.k_norm(k), freqs)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        q_len, k_len = q.shape[2], k.shape[2]
        gqa = self.kv_heads != self.heads
        if self.num_isolated:
            n = self.num_isolated
            out = torch.cat(
                [
                    F.scaled_dot_product_attention(q[:, :, :-n], k[:, :, :-n], v[:, :, :-n], enable_gqa=gqa),
                    F.scaled_dot_product_attention(q[:, :, -n:], k, v, enable_gqa=gqa),
                ],
                dim=2,
            )
        elif self.causal and q_len > 1 and q_len != k_len:
            # several new steps on top of a cache: each query sees the cache and the new steps up to itself
            mask = torch.arange(k_len, device=q.device) <= (k_len - q_len + torch.arange(q_len, device=q.device))[:, None]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal and q_len == k_len, enable_gqa=gqa)
        return self.out(rearrange(out, "b h p d -> b p (h d)")), (k, v)


class Block(nn.Module):
    """Pre-norm space/time transformer block with SwiGLU FFN."""

    def __init__(self, dim, heads, *, space=True, time=False, causal_time=True, ffn_mult=3, qk_norm=False, num_isolated=0,
                 num_layers=12, kv_heads=None):
        super().__init__()
        self.space = space
        self.time = time
        if time:
            self.time_norm = nn.RMSNorm(dim)
            self.time_attn = MHA(dim, heads, causal=causal_time, qk_norm=qk_norm, out_scale=(2 * num_layers) ** -0.5,
                                 kv_heads=kv_heads)
        if space:
            self.space_norm = nn.RMSNorm(dim)
            self.space_attn = MHA(dim, heads, causal=False, qk_norm=qk_norm, num_isolated=num_isolated, kv_heads=kv_heads)
        self.ffn = ffn_mult > 0
        if self.ffn:
            hidden = int(dim * ffn_mult)
            self.ffn_norm = nn.RMSNorm(dim)
            self.gate = nn.Linear(dim, hidden, bias=False)
            self.up = nn.Linear(dim, hidden, bias=False)
            self.down = nn.Linear(hidden, dim, bias=False)
            nn.init.zeros_(self.down.weight)

    def forward(
        self, x: Float[Tensor, "b t p d"], *, freqs_t: Freqs | None = None, freqs_s: Freqs | None = None, kv_cache=None
    ) -> tuple[Float[Tensor, "b t p d"], tuple[Tensor, Tensor] | None]:
        b = x.shape[0]
        if self.time:
            h = rearrange(self.time_norm(x), "b t p d -> (b p) t d")
            h, kv_cache = self.time_attn(h, freqs_t, kv_cache)
            x = x + rearrange(h, "(b p) t d -> b t p d", b=b)
        if self.space:
            h = rearrange(self.space_norm(x), "b t p d -> (b t) p d")
            h, _ = self.space_attn(h, freqs_s)
            x = x + rearrange(h, "(b t) p d -> b t p d", b=b)
        if not self.ffn:
            return x, kv_cache
        h = self.ffn_norm(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h)), kv_cache


class Patchify(nn.Module):
    def __init__(self, dim, in_channels=3, patch_size=16, bottleneck=None, norm=False):
        super().__init__()
        # a noised input's norm dips mid-way between noise and signal; the RMS norm holds every token at one scale
        self.norm = nn.RMSNorm(dim) if norm else nn.Identity()
        if bottleneck:
            # optional patch bottleneck (arXiv 2511.13720), useful for x-prediction flow matching
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, bottleneck, patch_size, stride=patch_size),
                nn.Conv2d(bottleneck, dim, 1, bias=False),
            )
        else:
            self.proj = nn.Conv2d(in_channels, dim, patch_size, stride=patch_size)

    def forward(self, x: Float[Tensor, "b t c h w"]) -> Float[Tensor, "b t p d"]:
        h = self.proj(rearrange(x, "b t c h w -> (b t) c h w"))
        return self.norm(rearrange(h, "(b t) d hp wp -> b t (hp wp) d", b=x.shape[0]))


class Unpatchify(nn.Module):
    """Patch tokens back to an image. The output layer is zero-initialised."""

    def __init__(self, dim, out_channels, patch_size, mlp=False):
        super().__init__()
        self.patch_size = patch_size
        out = out_channels * patch_size * patch_size
        self.norm = nn.RMSNorm(dim, elementwise_affine=False)
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, out)) if mlp else nn.Linear(dim, out)
        last = self.proj[-1] if mlp else self.proj
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, x: Float[Tensor, "b t p d"], *, hp: int, wp: int) -> Float[Tensor, "b t c h w"]:
        p = self.patch_size
        return rearrange(self.proj(self.norm(x)), "b t (hp wp) (c p1 p2) -> b t c (hp p1) (wp p2)", hp=hp, wp=wp, p1=p, p2=p)


class TimestepEncoder(nn.Module):
    """Sinusoidal embedding of the flow-matching signal level, as in DiT."""

    def __init__(self, dim, freq_dim=256, scale=1000.0):
        super().__init__()
        self.freq_dim, self.scale = freq_dim, scale
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        nn.init.normal_(self.mlp[0].weight, std=0.02)
        nn.init.normal_(self.mlp[2].weight, std=0.02)

    def forward(self, t: Float[Tensor, "b t"]) -> Float[Tensor, "b t 1 d"]:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = (t.float() * self.scale)[..., None] * freqs
        return self.mlp(torch.cat([args.cos(), args.sin()], dim=-1))[:, :, None]
