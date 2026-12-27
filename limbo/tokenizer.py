"""Video tokenizers: `pixel`, frozen pretrained `taesd`/`taef1`/`taef2`/`taesana`, and Dreamer 4 `mae`."""

import inspect
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from limbo.losses import (
    FeatureHead,
    FeatureTarget,
    PatchDiscriminator,
    PerceptualLoss,
    RunningRMS,
    cosine_loss,
    frozen,
    hinge_d_loss,
    hinge_g_loss,
    r1_penalty,
)
from limbo.nn import Block, Patchify, Unpatchify, rope_1d, rope_2d, rope_neutral, rope_slots


class Tokenizer(nn.Module):
    """Base interface (`latent_layout`: 'grid' `b t d h w`, or 'set'/'seq' `b t n d`)."""

    latent_channels: int
    resolution_reduction: int = 1
    latent_layout: str = "grid"
    latent_tokens: int = 0

    def freeze(self) -> "Tokenizer":
        return self.eval().requires_grad_(False)


class PixelTokenizer(Tokenizer):
    latent_channels = 3

    def encode(self, frames):
        return frames * 2.0 - 1.0

    def decode(self, latents):
        return ((latents + 1.0) / 2.0).clamp(0, 1)


class TAESDTokenizer(Tokenizer):
    """taesd (SD, 4ch), taef1 (16ch), taef2 (flux2, 32ch), taesana (32ch at 32x downscaling)."""

    URL = "https://raw.githubusercontent.com/madebyollin/taesd/main"

    def __init__(self, model_name: str = "taef2"):
        super().__init__()
        from limbo.taesd import TAESD

        paths = {}
        for part in ("encoder", "decoder"):
            dest = Path(".cache/taesd") / model_name / f"{model_name}_{part}.pth"
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(f"{self.URL}/{dest.name}", str(dest))
            paths[part] = str(dest)
        self.model = TAESD(encoder_path=paths["encoder"], decoder_path=paths["decoder"])
        _, arch = self.model.guess_latent_channels_and_arch(model_name)
        self.latent_channels = self.model.encoder[-1].out_channels
        self.resolution_reduction = 32 if arch == "f32" else 8
        self.model.encoder.to(memory_format=torch.channels_last)
        self.freeze()

    # on a GPU fp16 in channels_last: 2.6x faster than fp32 with latents 0.16% off (bf16: 1.4%); the decoder stays fp32
    def encode(self, frames):
        x = rearrange(frames.float(), "b t c h w -> (b t) c h w").contiguous(memory_format=torch.channels_last)
        with torch.autocast(frames.device.type, torch.float16, enabled=frames.is_cuda):
            z = self.model.encoder(x).float()
        return rearrange(z, "(b t) d h w -> b t d h w", b=frames.shape[0])

    def decode(self, latents):
        with torch.autocast(latents.device.type, enabled=False):
            x = self.model.decoder(rearrange(latents.float(), "b t d h w -> (b t) d h w")).clamp(0, 1)
        return rearrange(x, "(b t) c h w -> b t c h w", b=latents.shape[0])


class MAEStream(nn.Module):
    """Causal space/time transformer shared by MAEEncoder ([patches|slots|regs]) and MAEDecoder ([slots|regs|patches])."""

    def __init__(self, *, dim, heads, depth, height, width, patch_size, num_slots, ordered, num_registers, max_length,
                 attn_mask, patches_first, time_every=3):
        super().__init__()
        self.dim, self.patch_size = dim, patch_size
        self.grid = (height // patch_size, width // patch_size)
        self.num_patches = self.grid[0] * self.grid[1]
        self.num_slots = num_slots
        self.registers = nn.Parameter(torch.randn(num_registers, dim) * 0.02)
        isolated = (num_slots + num_registers if patches_first else self.num_patches) if attn_mask else 0
        self.blocks = nn.ModuleList(
            [Block(dim, heads, time=(i + 1) % time_every == 0, qk_norm=True, num_isolated=isolated, num_layers=depth)
             for i in range(depth)]
        )
        head_dim = dim // heads
        self.register_buffer("sin_t", rope_1d(head_dim, max_length)[0], persistent=False)
        self.register_buffer("cos_t", rope_1d(head_dim, max_length)[1], persistent=False)
        patches = rope_2d(head_dim, *self.grid)
        latent = rope_slots(num_slots, head_dim, ordered), rope_neutral(num_registers, head_dim)
        freqs = (patches, *latent) if patches_first else (*latent, patches)
        self.register_buffer("sin_s", torch.cat([f[0] for f in freqs]), persistent=False)
        self.register_buffer("cos_s", torch.cat([f[1] for f in freqs]), persistent=False)

    def expand(self, param: Tensor, b: int, t: int) -> Tensor:
        return param.expand(b, t, -1, -1)

    def run(self, x: Float[Tensor, "b t p d"]) -> Float[Tensor, "b t p d"]:
        t = x.shape[1]
        for block in self.blocks:
            x, _ = block(x, freqs_t=(self.sin_t[:t], self.cos_t[:t]), freqs_s=(self.sin_s, self.cos_s))
        return x


class MAEEncoder(MAEStream):
    def __init__(self, *, latent_dim, latent_norm="tanh", mask_prob_max=0.9, **kwargs):
        super().__init__(patches_first=True, **kwargs)
        self.latent_norm, self.mask_prob_max = latent_norm, mask_prob_max
        self.patchify = Patchify(self.dim, patch_size=self.patch_size)
        self.mask_token = nn.Parameter(torch.randn(self.dim) * 0.02)
        self.slots = nn.Parameter(torch.randn(self.num_slots, self.dim) * 0.02)
        self.bottleneck = nn.Linear(self.dim, latent_dim)

    def forward(self, x: Float[Tensor, "b t c h w"]) -> Float[Tensor, "b t n z"]:
        b, t = x.shape[:2]
        h = self.patchify(x)
        if self.training:
            # one masking rate per frame, p ~ U(0, 0.9) as in Dreamer 4, so p = 0 is in distribution
            prob = torch.rand(b, t, 1, device=x.device) * self.mask_prob_max
            keep = torch.rand(h.shape[:3], device=x.device) >= prob
            h = torch.where(keep[..., None], h, self.mask_token)
        out = self.run(torch.cat([h, self.expand(self.slots, b, t), self.expand(self.registers, b, t)], dim=2))
        z = self.bottleneck(out[:, :, self.num_patches : self.num_patches + self.num_slots])
        # tanh bounds each value to (-1, 1), as in Dreamer 4. rms fixes each slot's RMS at 1 with no learned
        # scale, so the encoder cannot raise its signal-to-noise ratio, only spend a fixed budget; a soft
        # clamp then caps outliers at ±3 and leaves typical values nearly unchanged
        if self.latent_norm == "tanh":
            return torch.tanh(z)
        return 3.0 * torch.tanh(F.rms_norm(z, (z.shape[-1],)) / 3.0)


class MAEDecoder(MAEStream):
    def __init__(self, *, latent_dim, **kwargs):
        super().__init__(patches_first=False, **kwargs)
        self.z_in = nn.Linear(latent_dim, self.dim)
        self.queries = nn.Parameter(torch.randn(self.num_patches, self.dim) * 0.02)
        self.unpatchify = Unpatchify(self.dim, 3, self.patch_size, mlp=True)

    def forward(self, z: Float[Tensor, "b t n z"]) -> Float[Tensor, "b t c h w"]:
        b, t = z.shape[:2]
        out = self.run(torch.cat([self.z_in(z), self.expand(self.registers, b, t), self.expand(self.queries, b, t)], dim=2))
        return self.unpatchify(out[:, :, -self.num_patches :], hp=self.grid[0], wp=self.grid[1])


class MAETokenizer(Tokenizer):
    """Causal MAE tokenizer trained with MSE + LPIPS and optional patch GAN (R1) or feature target."""

    def __init__(
        self,
        *,
        dim: int = 512,
        heads: int = 8,
        depth: int = 12,
        height: int = 128,
        width: int = 128,
        patch_size: int = 8,
        enc_patch_size: int = 0,  # the encoder's own, coarser input patches; 0 keeps patch_size for both
        num_slots: int = 32,
        latent_dim: int = 32,
        latent_layout: str = "seq",  # or "set", slots positionally neutral
        num_registers: int = 4,
        max_length: int = 128,
        attn_mask: bool = False,  # Dreamer 4's one-way attention between patches and latent, see MAEStream
        mask_prob_max: float = 0.9,
        latent_noise: float = 0.0,  # max noise level mixed into the latent the decoder sees, 0 disables
        latent_noise_clean: float = 0.25,  # ...the fraction of clips kept clean
        lpips_noise: float = 0.1,  # ...the noise level at which LPIPS fades out (linearly from 0)
        latent_noise_weight_power: float = 0.0,  # ...MSE weight (1 - tau) ** power, the signal share left; 0 keeps the linear ramp
        latent_norm: str = "tanh",  # or "rms", see MAEEncoder
        lpips_weight: float = 0.2,
        adv_weight: float = 0.0,
        adv_start: int = 0,  # the discriminator starts training here...
        adv_warmup: int = 300,  # ...and pulls on the generator this many steps later
        r1_gamma: float = 10.0,
        r1_every: int = 16,  # lazy regularisation, the penalty is scaled up to match
        feat_weight: float = 0.0,
        feat_model: str = "vit_small_patch16_dinov3.lvd1689m",
        feat_layers: int = 1,
        feat_ffn: bool = True,
        normalize_losses: bool = True,
        loss_norm_min: float = 0.02,  # floor on a term's running RMS, so it cannot divide by ~0
    ):
        super().__init__()
        assert latent_layout in ("set", "seq"), f"unknown latent_layout '{latent_layout}'"
        assert latent_norm in ("tanh", "rms"), f"unknown latent_norm '{latent_norm}'"
        self.latent_channels, self.latent_tokens, self.latent_layout = latent_dim, num_slots, latent_layout
        self.height, self.width = height, width
        assert not (latent_noise and adv_weight), "the GAN would teach the decoder to invent detail on noisy latents, pass --adv 0"
        self.latent_noise, self.latent_noise_clean, self.lpips_noise = latent_noise, latent_noise_clean, lpips_noise
        self.latent_noise_weight_power = latent_noise_weight_power
        stream = dict(dim=dim, heads=heads, depth=depth, height=height, width=width, patch_size=patch_size,
                      num_slots=num_slots, ordered=latent_layout == "seq", num_registers=num_registers,
                      max_length=max_length, attn_mask=attn_mask)
        self.encoder = MAEEncoder(latent_dim=latent_dim, latent_norm=latent_norm, mask_prob_max=mask_prob_max,
                                  **stream | dict(patch_size=enc_patch_size or patch_size))
        self.decoder = MAEDecoder(latent_dim=latent_dim, **stream)

        self.weights = {"mse": 1.0, "lpips": lpips_weight, "feat": feat_weight, "adv_g": adv_weight}
        self.weights = {k: w for k, w in self.weights.items() if w}
        normed = [k for k in self.weights if k != "adv_g"]
        self.loss_norm = RunningRMS(normed, min_scale=loss_norm_min) if normalize_losses else None
        self.perceptual = PerceptualLoss() if lpips_weight else None
        self.disc = PatchDiscriminator() if adv_weight else None
        self.adv_start, self.adv_g_start = adv_start, adv_start + adv_warmup
        self.r1_gamma, self.r1_every = r1_gamma, r1_every
        self.feat_target = self.feat_head = None
        if feat_weight:
            self.feat_target = FeatureTarget(feat_model)
            self.feat_head = FeatureHead(latent_dim=latent_dim, dim=dim, heads=heads, num_slots=num_slots,
                                         ordered=latent_layout == "seq", grid=self.feat_target.grid,
                                         out_dim=self.feat_target.embed_dim, num_layers=feat_layers,
                                         ffn=feat_ffn)

    def encode(self, frames: Float[Tensor, "b t c h w"]) -> Float[Tensor, "b t n z"]:
        return self.encoder(frames * 2.0 - 1.0)

    def decode(self, latents: Float[Tensor, "b t n z"]) -> Float[Tensor, "b t c h w"]:
        return ((self.decoder(latents) + 1.0) / 2.0).clamp(0, 1)

    def encode_per_frame(self, frames: Float[Tensor, "b t c h w"]) -> Float[Tensor, "b t n z"]:
        """Encode each frame independently (chunked to stay within CUDA's 65535 grid dim limit)."""
        flat = rearrange(frames, "b t c h w -> (b t) 1 c h w")
        z = torch.cat([self.encode(chunk) for chunk in flat.split(self._chunk())])
        return rearrange(z, "(b t) 1 n z -> b t n z", b=frames.shape[0])

    def encode_windowed(self, frames: Float[Tensor, "b t c h w"], window: int) -> Float[Tensor, "b t n z"]:
        """Encode each frame causally over its last `window` frames."""
        if window == 1:
            return self.encode_per_frame(frames)
        if window >= frames.shape[1]:
            return self.encode(frames)
        head = self.encode(frames[:, : window - 1])
        windows = rearrange(frames.unfold(1, window, 1), "b n c h w k -> (b n) k c h w")
        tail = torch.cat([self.encode(chunk)[:, -1] for chunk in windows.split(self._chunk())])
        return torch.cat([head, rearrange(tail, "(b n) s z -> b n s z", b=frames.shape[0])], 1)

    def decode_per_frame(self, latents: Float[Tensor, "b t n z"]) -> Float[Tensor, "b t c h w"]:
        flat = rearrange(latents, "b t n z -> (b t) 1 n z")
        x = torch.cat([self.decode(chunk) for chunk in flat.split(self._chunk())])
        return rearrange(x, "(b t) 1 c h w -> b t c h w", b=latents.shape[0])

    def _chunk(self) -> int:
        return max(1, 32768 // (self.encoder.num_patches + self.encoder.num_slots + len(self.encoder.registers)))

    def loss_gen(self, frames: Float[Tensor, "b t c h w"], step: int) -> tuple[Tensor, dict, tuple[Tensor, Tensor]]:
        """Generator loss. Returns it, its raw terms, and (real, fake) in [-1, 1] for the discriminator."""
        x = frames * 2.0 - 1.0
        z = self.encoder(x)
        lpips_weight, mse_weight = None, None
        if self.training and self.latent_noise:
            # latent denoising (l-DeTok): noise mixed as in the world model's flow matching, with the clean
            # frame as the target, so the latent must survive the noise. The encoder can beat it by saturating
            # tanh (eval logs z_saturated), which latent_norm="rms" rules out. One level per clip: the decoder
            # attends over time, so a noisy frame next to clean ones could copy from them, which the world
            # model's per-frame decode can't
            b, t = z.shape[:2]
            tau = torch.rand(b, 1, device=z.device) * self.latent_noise
            tau = torch.where(torch.rand(b, 1, device=z.device) < self.latent_noise_clean, 0.0, tau).expand(b, t)
            z = (1.0 - tau[..., None, None]) * z + tau[..., None, None] * torch.randn_like(z)
            # MSE's answer to a noisy latent is the honest blur; LPIPS would prefer sharp-but-wrong texture
            lpips_weight = (1.0 - tau / self.lpips_noise).clamp(min=0.0)
            # the world model's ramp: noisy frames' MSE is mostly irreducible, so it must not crowd out clean ones.
            # The power variant weights a noisy clip by the share of the latent's signal left in it
            if self.latent_noise_weight_power:
                mse_weight = (1.0 - tau) ** self.latent_noise_weight_power
            else:
                mse_weight = 0.9 * (1.0 - tau) + 0.1
        rec = self.decoder(z)
        fake = rec.clamp(-1.0, 1.0)

        err = (rec.float() - x.float()).pow(2).mean(dim=(2, 3, 4))
        terms = {"mse": err.mean() if mse_weight is None else (err * mse_weight).mean()}
        if self.perceptual is not None:
            terms["lpips"] = self.perceptual(rec, x, lpips_weight)
        if self.feat_head is not None:
            terms["feat"] = cosine_loss(self.feat_head(z), self.feat_target(frames))
        if self.disc is not None and step >= self.adv_g_start:
            with frozen(self.disc):
                terms["adv_g"] = hinge_g_loss(self.disc(fake))

        norm = self.loss_norm
        loss = sum(self.weights[k] * (norm(k, v) if norm is not None and k in norm.names else v) for k, v in terms.items())
        metrics = {k: v.detach() for k, v in terms.items()}  # raw values, comparable across a run
        if norm is not None:
            metrics |= {f"scale_{k}": norm.scale(k) for k in norm.names}
        return loss, metrics, (x.detach(), fake.detach())

    def loss_disc(self, real: Tensor, fake: Tensor, step: int) -> tuple[Tensor, dict]:
        d_real, d_fake = self.disc(real), self.disc(fake)
        loss = hinge_d_loss(d_real, d_fake)
        # a dead discriminator sits at exactly 1.0 (D == 0), so also log the margin it achieves
        metrics = {"adv_d": loss.detach(), "d_margin": (d_real.mean() - d_fake.mean()).detach()}
        if self.r1_gamma and step % self.r1_every == 0:
            r1 = r1_penalty(self.disc, real)
            loss = loss + 0.5 * self.r1_gamma * self.r1_every * r1
            metrics["r1"] = r1.detach()
        return loss, metrics


TRAINING_ONLY = ("perceptual.", "disc.", "feat_target.", "feat_head.", "loss_norm.")


def build_tokenizer(name: str, ckpt: str = "") -> Tokenizer:
    """A frozen tokenizer by name. `mae` is rebuilt from its own checkpoint, encoder and decoder only."""
    if name == "pixel":
        return PixelTokenizer()
    if name in ("taesd", "taef1", "taef2", "taesana"):
        return TAESDTokenizer(name)
    if name == "mae":
        assert ckpt, "the mae tokenizer needs --tokenizer-ckpt"
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        # loss knobs since removed are dropped; the strict weight load below still catches any change in shape
        known = inspect.signature(MAETokenizer).parameters
        args = {k: v for k, v in state["model_args"].items() if k in known}
        args |= dict(lpips_weight=0.0, adv_weight=0.0, feat_weight=0.0, normalize_losses=False)
        tokenizer = MAETokenizer(**args)
        weights = {k: v for k, v in state["model"].items() if not k.startswith(TRAINING_ONLY)}
        tokenizer.load_state_dict(weights)
        return tokenizer.freeze()
    raise ValueError(f"unknown tokenizer '{name}'")
