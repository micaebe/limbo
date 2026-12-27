"""Tokenizer training losses: LPIPS, a patch discriminator with R1, loss normalisation, pretrained features."""

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor
from torch.nn.utils.parametrizations import spectral_norm

from limbo.nn import Block, rope_2d, rope_slots


class PerceptualLoss(nn.Module):
    """LPIPS on images in [-1, 1]. A frozen VGG, never in train mode and never checkpointed."""

    def __init__(self, net: str = "vgg"):
        super().__init__()
        import lpips

        self.lpips = lpips.LPIPS(net=net, verbose=False).eval().requires_grad_(False)

    def train(self, mode: bool = True):
        return super().train(False)

    def forward(self, pred: Float[Tensor, "b t c h w"], target: Float[Tensor, "b t c h w"],
                weight: Float[Tensor, "b t"] | None = None) -> Tensor:
        """The mean over frames, or with `weight` the weighted mean."""
        flat = lambda x: rearrange(x, "b t c h w -> (b t) c h w")
        d = self.lpips(flat(pred), flat(target)).flatten()
        if weight is None:
            return d.mean()
        weight = weight.flatten().to(d.dtype)
        return (d * weight).sum() / weight.sum().clamp_min(1e-6)


class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, num_layers=3):
        super().__init__()
        sn = lambda conv: spectral_norm(conv, n_power_iterations=2)
        layers = [sn(nn.Conv2d(in_channels, base_channels, 4, stride=2, padding=1)), nn.LeakyReLU(0.2, inplace=True)]
        ch = base_channels
        for i in range(1, num_layers):
            ch_next = min(base_channels * 2**i, 512)
            stride = 2 if i < num_layers - 1 else 1
            layers += [sn(nn.Conv2d(ch, ch_next, 4, stride=stride, padding=1, bias=False)), nn.LeakyReLU(0.2, inplace=True)]
            ch = ch_next
        layers.append(sn(nn.Conv2d(ch, 1, 4, stride=1, padding=1, bias=False)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Float[Tensor, "b t c h w"]) -> Tensor:
        return self.net(rearrange(x, "b t c h w -> (b t) c h w"))


@contextmanager
def frozen(module: nn.Module):
    """Hold a module fixed while the generator is differentiated through it."""
    flags = [p.requires_grad for p in module.parameters()]
    mode = module.training
    module.eval().requires_grad_(False)
    try:
        yield
    finally:
        module.train(mode)
        for p, flag in zip(module.parameters(), flags):
            p.requires_grad_(flag)


def hinge_d_loss(real: Tensor, fake: Tensor) -> Tensor:
    return 0.5 * (F.relu(1.0 - real).mean() + F.relu(1.0 + fake).mean())


def hinge_g_loss(fake: Tensor) -> Tensor:
    return -fake.mean()


def r1_penalty(disc: nn.Module, real: Tensor) -> Tensor:
    """Squared gradient norm of the discriminator at the real samples, per sample."""
    real = real.detach().float().requires_grad_(True)
    with torch.enable_grad(), torch.autocast(real.device.type, enabled=False):
        (grad,) = torch.autograd.grad(disc(real).sum(), real, create_graph=True)
    return grad.flatten(1).pow(2).sum(1).mean()


class RunningRMS(nn.Module):
    """Divides each loss term by a running estimate of its RMS, as Dreamer 4 does, so weights are relative."""

    def __init__(self, names: list[str], decay: float = 0.99, min_scale: float = 0.02):
        super().__init__()
        self.names, self.decay, self.min_scale = list(names), decay, min_scale
        self.register_buffer("mean_sq", torch.zeros(len(self.names)))
        self.register_buffer("steps", torch.zeros(len(self.names), dtype=torch.long))

    def scale(self, name: str) -> Tensor:
        i = self.names.index(name)
        debias = 1.0 - self.decay ** self.steps[i].clamp(min=1).float()
        return (self.mean_sq[i] / debias).sqrt().clamp(min=self.min_scale)

    def forward(self, name: str, value: Tensor) -> Tensor:
        i = self.names.index(name)
        if self.training:
            self.mean_sq[i] = self.decay * self.mean_sq[i] + (1.0 - self.decay) * value.detach().float().pow(2)
            self.steps[i] += 1
        return value / (self.scale(name) + 1e-8)


class FeatureTarget(nn.Module):
    """Frozen timm ViT patch/class features at the model's native resolution."""

    def __init__(self, model_name: str, pretrained: bool = True):
        super().__init__()
        import timm

        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0).eval().requires_grad_(False)
        self.embed_dim = self.model.embed_dim
        self.num_prefix = self.model.num_prefix_tokens  # cls + registers
        cfg = timm.data.resolve_data_config({}, model=self.model)
        self.resolution = cfg["input_size"][1:]
        self.grid = tuple(r // self.model.patch_embed.patch_size[0] for r in self.resolution)
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        return super().train(False)  # a frozen teacher stays in eval, so targets are deterministic

    def forward(self, frames: Float[Tensor, "b t c h w"], cls: bool = False) -> Float[Tensor, "b t p d"]:
        """Frames in [0, 1]. The patch tokens, or with `cls` the class token alone (p = 1)."""
        tokens = self.tokens(frames)
        return tokens[:, :, :1] if cls else tokens[:, :, self.num_prefix :]

    @torch.no_grad()
    def tokens(self, frames: Float[Tensor, "b t c h w"]) -> Float[Tensor, "b t p d"]:
        """All output tokens: the class token, the registers (num_prefix in all), then the patches."""
        x = rearrange(frames, "b t c h w -> (b t) c h w")
        x = F.interpolate(x, size=self.resolution, mode="bicubic", align_corners=False).clamp(0, 1)
        tokens = self.model.forward_features((x - self.mean) / self.std)
        return rearrange(tokens, "(b t) p d -> b t p d", b=frames.shape[0])


class FeatureHead(nn.Module):
    """Space-only projector from latent slots to target ViT patch features."""

    def __init__(self, *, latent_dim, dim, heads, num_slots, ordered, grid, out_dim, num_layers=1, ffn=True):
        super().__init__()
        self.dim, self.num_queries = dim, grid[0] * grid[1]
        self.z_in = nn.Linear(latent_dim, dim)
        self.queries = nn.Parameter(torch.randn(self.num_queries, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads, qk_norm=True, ffn_mult=3 if ffn else 0) for _ in range(num_layers)])
        self.proj = nn.Linear(dim, out_dim)
        # queries sit on the target grid; the slots carry the tokenizer's own positions
        (sin, cos), (sin_z, cos_z) = rope_2d(dim // heads, *grid), rope_slots(num_slots, dim // heads, ordered)
        self.register_buffer("sin", torch.cat([sin, sin_z]), persistent=False)
        self.register_buffer("cos", torch.cat([cos, cos_z]), persistent=False)

    def forward(self, z: Float[Tensor, "b t n z"]) -> Float[Tensor, "b t p d"]:
        b, t = z.shape[:2]
        x = torch.cat([self.queries.expand(b, t, -1, -1), self.z_in(z)], dim=2)
        for block in self.blocks:
            x, _ = block(x, freqs_s=(self.sin, self.cos))
        return self.proj(x[:, :, : self.num_queries])


class GridFeatureHead(nn.Module):
    """iREPA 3x3 conv projector from grid latents to target patch features (arXiv 2512.10794)."""

    def __init__(self, *, dim, out_dim, grid, views=1):
        super().__init__()
        self.conv = nn.Conv2d(dim, out_dim, 3, padding=1)
        self.grid, self.views = tuple(grid), views

    def forward(self, x: Float[Tensor, "b t h w d"]) -> Float[Tensor, "b t p d"]:
        b, t = x.shape[:2]
        x = rearrange(x, "b t h (v w) d -> (b t v) d h w", v=self.views)
        x = F.interpolate(self.conv(x), size=self.grid, mode="bilinear", align_corners=False)
        return rearrange(x, "(b t v) d h w -> b t (v h w) d", b=b, t=t)


def spatial_norm(x: Float[Tensor, "b t p d"], gamma: float = 0.7) -> Float[Tensor, "b t p d"]:
    """iREPA target normalisation: subtract `gamma` of the spatial mean and unit-standardise."""
    x = x.float() - gamma * x.float().mean(dim=-2, keepdim=True)
    return x / (x.std(dim=-2, keepdim=True) + 1e-6)


def cosine_loss(pred: Float[Tensor, "b t p d"], target: Float[Tensor, "b t p d"]) -> Tensor:
    return 1.0 - F.cosine_similarity(pred.float(), target.float(), dim=-1).mean()
