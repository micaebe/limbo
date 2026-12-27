"""Distribution metrics on generated frames: KID on DINOv2 features."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor


class FrameEmbedder(nn.Module):
    """Frozen DINOv2 global frame features at 224 px."""

    def __init__(self, model_name: str = "vit_base_patch14_dinov2.lvd142m", size: int = 224):
        super().__init__()
        import timm

        self.model = timm.create_model(model_name, pretrained=True, num_classes=0, img_size=size).eval().requires_grad_(False)
        cfg = timm.data.resolve_data_config({}, model=self.model)
        self.size = size
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, frames: Float[Tensor, "b t c h w"]) -> Float[Tensor, "b t d"]:
        x = rearrange(frames.float().clamp(0, 1), "b t c h w -> (b t) c h w")
        x = F.interpolate(x, size=(self.size, self.size), mode="bicubic", align_corners=False)
        return rearrange(self.model((x - self.mean) / self.std).float(), "(b t) d -> b t d", b=frames.shape[0])


def kid(x: Float[Tensor, "m d"], y: Float[Tensor, "n d"]) -> float:
    """Unbiased Kernel Inception Distance (cubic polynomial MMD^2)."""
    x, y = x.double(), y.double()
    k = lambda a, b: (a @ b.T / x.shape[1] + 1) ** 3
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    m, n = len(x), len(y)
    return float((kxx.sum() - kxx.trace()) / (m * (m - 1)) + (kyy.sum() - kyy.trace()) / (n * (n - 1)) - 2 * kxy.mean())
