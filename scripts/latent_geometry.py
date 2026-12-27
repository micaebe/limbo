"""
How a tokenizer lays out its latent, beyond reconstruction: is coarse content in the dominant directions, and does it
decode smoothly between frames? Both hint at how easy the latent is to generate in.

- pca: fit PCA on the per-frame latents of half the recordings, keep only the top k components of the other half's
  (the rest set to the mean) and decode. Noise drowns low-variance directions first, as a flow model generates, so a
  latent ordered coarse-to-fine still decodes to a coarse but right frame at small k.
- interpolation: decode (1 - a) z_a + a z_b between first frames of different clips. `path` is the LPIPS summed over
  the steps over the LPIPS between the ends (1 = a direct path, more = a detour), `jump` the largest step over the
  mean step (1 = an even blend, more = a sudden switch).

    python -m scripts.latent_geometry runs/a/ckpt_020000.pt runs/b/ckpt_020000.pt --data data/fastmc/eval/fresh
"""

import argparse
import itertools
from pathlib import Path

import torch
from torchvision.utils import save_image

from limbo import checkpoint
from limbo.dataloader import make_loader
from limbo.losses import PerceptualLoss
from limbo.tokenizer import MAETokenizer

parser = argparse.ArgumentParser()
parser.add_argument("ckpts", nargs="+")
parser.add_argument("--data", required=True)
parser.add_argument("--clips", type=int, default=1024, help="half the recordings fit the PCA, the other half score")
parser.add_argument("--seq-len", type=int, default=8)
parser.add_argument("--frames", type=int, default=1024, help="scored frames per k")
parser.add_argument("--ks", default="1,4,16,64,256,1536")
parser.add_argument("--pairs", type=int, default=128)
parser.add_argument("--steps", type=int, default=8, help="interpolation steps between the two ends")
parser.add_argument("--out", default="runs/geometry", help="image grids go here")
parser.add_argument("--device", default="cuda")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

device = args.device
autocast = torch.autocast(device, torch.bfloat16, enabled=device == "cuda")
perceptual = PerceptualLoss().to(device)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

loader = make_loader(args.data, seq_len=args.seq_len, batch_size=16, num_workers=2, shuffle_buffer=2000, seed=args.seed, state=True)
clips = list(itertools.islice(loader, args.clips // 16))
frames = torch.cat([b["frames"] for b in clips])                         # (clips, t, c, h, w) uint8
fit = torch.cat([b["rec"] for b in clips]) % 2 == 1
target = frames[~fit].flatten(0, 1)[: args.frames].to(device).float() / 255.0
ends = frames[~fit][:, 0].to(device).float() / 255.0                      # one frame per scored clip
ks = [int(k) for k in args.ks.split(",")]


@torch.no_grad()
def decode(model, z, shape, chunk=128):
    """Flat latents (n, d) -> frames (n, c, h, w) in [0, 1]."""
    with autocast:
        return torch.cat([model.decode_per_frame(c.view(-1, 1, *shape))[:, 0].float().clamp(0, 1) for c in z.split(chunk)])


@torch.no_grad()
def lpips(a, b, chunk=32):
    return torch.cat([perceptual.lpips(x * 2 - 1, y * 2 - 1).flatten() for x, y in zip(a.split(chunk), b.split(chunk))])


def psnr(a, b):
    return float((10 * torch.log10(1 / (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10))).mean())


for path in args.ckpts:
    ckpt = checkpoint.load(path, device)
    model = MAETokenizer(**ckpt["model_args"]).to(device).eval()
    checkpoint.load_weights(model, ckpt)
    name = f"{Path(path).parent.name}_{Path(path).stem.split('_')[-1]}"
    with torch.no_grad(), autocast:
        z = torch.cat([model.encode_per_frame(f.to(device).float() / 255.0).float() for f in frames.split(16)])
    shape = z.shape[2:]

    z_fit = z[fit].flatten(0, 1).flatten(1)
    z_test = z[~fit].flatten(0, 1).flatten(1)[: args.frames]
    mean = z_fit.mean(0)
    _, s, vh = torch.linalg.svd(z_fit - mean, full_matrices=False)
    explained = (s * s).cumsum(0) / (s * s).sum()
    print(f"\n{name}  (latent {tuple(shape)}, {len(z_fit)} fit / {len(z_test)} scored frames)")
    print("     k  var explained    psnr   lpips")
    grid = [target[:6]]
    for k in ks:
        basis = vh[: min(k, len(vh))]
        rec = decode(model, mean + (z_test - mean) @ basis.T @ basis, shape)
        print(f"{k:6d}  {float(explained[len(basis) - 1]):13.3f}  {psnr(rec, target):6.2f}  {float(lpips(rec, target).mean()):6.3f}")
        grid.append(rec[:6])
    save_image(torch.stack(grid, 1).flatten(0, 1), out / f"{name}_pca.png", nrow=len(grid))

    n = min(args.pairs, len(ends) // 2)
    z_ends = z[~fit][:, 0].flatten(1)
    za, zb = z_ends[:n], z_ends[n : 2 * n]
    alpha = torch.linspace(0, 1, args.steps + 1, device=device)
    path_z = (1 - alpha[None, :, None]) * za[:, None] + alpha[None, :, None] * zb[:, None]   # (pairs, steps + 1, d)
    imgs = decode(model, path_z.flatten(0, 1), shape).view(n, args.steps + 1, *target.shape[1:])
    step = lpips(imgs[:, :-1].flatten(0, 1), imgs[:, 1:].flatten(0, 1)).view(n, args.steps)
    direct = lpips(imgs[:, 0], imgs[:, -1])
    print(f"interpolation over {n} pairs: path {float((step.sum(1) / direct).mean()):.3f}  "
          f"jump {float((step.amax(1) / step.mean(1)).mean()):.3f}  (ends LPIPS {float(direct.mean()):.3f})")
    save_image(imgs[:6].flatten(0, 1), out / f"{name}_interp.png", nrow=args.steps + 1)
