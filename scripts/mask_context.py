"""
Does the encoder fill masked patches from earlier frames, and does it follow the camera to do so? The last frame of each
clip is masked (the earlier ones are not) and encoded with the clip as context, and alone; both latents are decoded per
frame. The context gain (PSNR with context minus alone) is reported per bin of camera speed into that frame. Copying
from the same position helps only while the camera is still; an encoder that knows the motion keeps its gain while
the camera turns.

    python -m scripts.mask_context runs/a/ckpt_010000.pt runs/b/ckpt_010000.pt --data "data/fastmc/eval/fresh/p0/*.tar"
"""

import argparse
import glob
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchcodec.decoders import VideoDecoder

from limbo import checkpoint
from limbo.tokenizer import MAETokenizer

parser = argparse.ArgumentParser()
parser.add_argument("ckpts", nargs="+")
parser.add_argument("--data", required=True, help="comma-separated tar shards or globs of whole recordings")
parser.add_argument("--recordings", type=int, default=256)
parser.add_argument("--window", type=int, default=8)
parser.add_argument("--rates", default="0.5,0.9", help="fractions of the last frame's patches masked")
parser.add_argument("--out", default="runs/mask_context.json")
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
dev = args.device


def load(spec, limit):
    """Clips (n, window, c, h, w) uint8, non-overlapping, and the camera's speed into each clip's last frame (n,), degrees."""
    clips, speed = [], []
    for path in sorted(p for s in spec.split(",") for p in (glob.glob(s) or [s])):
        samples = {}
        with tarfile.open(path) as tar:
            for m in tar:
                if m.isfile():
                    key, _, ext = m.name.partition(".")
                    samples.setdefault(key, {})[ext] = tar.extractfile(m).read()
        for s in samples.values():
            if len(speed) >= limit * 16:
                break
            f = VideoDecoder(s["video.mp4"], dimension_order="NCHW").get_frames_in_range(0, 10**6).data
            look = np.load(io.BytesIO(s["state.npz"]))["look"].astype(np.float64)
            look[:, 0] = np.rad2deg(np.unwrap(np.deg2rad(look[:, 0])))
            for start in range(0, min(len(f), len(look)) - args.window + 1, args.window):
                last = start + args.window - 1
                clips.append(f[start : last + 1])
                speed.append(float(np.hypot(*(look[last] - look[last - 1]))))
    return torch.stack(clips), torch.tensor(speed)


@torch.no_grad()
def encode_masked(model, x, keep):
    """MAEEncoder.forward with a given patch mask: x (b, t, c, h, w) in [0, 1], keep (b, t, patches) bool."""
    enc = model.encoder
    x = x * 2.0 - 1.0
    b, t = x.shape[:2]
    h = enc.patchify(x)
    h = torch.where(keep[..., None], h, enc.mask_token)
    out = enc.run(torch.cat([h, enc.expand(enc.slots, b, t), enc.expand(enc.registers, b, t)], dim=2))
    z = enc.bottleneck(out[:, :, enc.num_patches : enc.num_patches + enc.num_slots])
    return torch.tanh(z) if enc.latent_norm == "tanh" else 3.0 * torch.tanh(F.rms_norm(z, (z.shape[-1],)) / 3.0)


def psnr(a, b):
    return 10 * torch.log10(1 / (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10))


clips, speed = load(args.data, args.recordings)
edges = [0.0, 0.05, 1.0, 3.0, 8.0, 1e9]                              # degrees of camera turn into the last frame
bins = torch.bucketize(speed, torch.tensor(edges[1:-1]))
print(f"{len(clips)} clips; per speed bin {torch.bincount(bins, minlength=len(edges) - 1).tolist()}", flush=True)
g = torch.Generator().manual_seed(0)
results = {"edges_deg": edges, "counts": torch.bincount(bins, minlength=len(edges) - 1).tolist(), "models": {}}
for path in args.ckpts:
    ckpt = checkpoint.load(path)
    model_args = {k: v for k, v in ckpt["model_args"].items() if k != "latent_noise_weight_min"}
    model = MAETokenizer(**model_args).to(dev).eval()
    checkpoint.load_weights(model, ckpt)
    name = f"{Path(path).parent.name}@{ckpt['step'] // 1000}k"
    P = model.encoder.num_patches
    res = {}
    for rate in map(float, args.rates.split(",")):
        gains, alone_all, ctx_all, clean_all = [], [], [], []
        for c in clips.split(16):
            x = c.to(dev).float() / 255
            keep = torch.ones(len(x), args.window, P, dtype=torch.bool, device=dev)
            keep[:, -1] = torch.rand(len(x), P, generator=g).to(dev) >= rate   # only the last frame is masked
            z_ctx = encode_masked(model, x, keep)[:, -1]
            z_alone = encode_masked(model, x[:, -1:], keep[:, -1:])[:, 0]
            z_clean = encode_masked(model, x[:, -1:], torch.ones_like(keep[:, -1:]))[:, 0]
            target = x[:, -1]
            for z, acc in ((z_ctx, ctx_all), (z_alone, alone_all), (z_clean, clean_all)):
                with torch.no_grad():
                    acc.append(psnr(model.decode_per_frame(z[:, None])[:, 0].float(), target).cpu())
        ctx_p, alone_p, clean_p = torch.cat(ctx_all), torch.cat(alone_all), torch.cat(clean_all)
        gain = ctx_p - alone_p
        res[str(rate)] = {
            "gain_by_speed": [float(gain[bins == i].mean()) if (bins == i).any() else None for i in range(len(edges) - 1)],
            "psnr_ctx": float(ctx_p.mean()), "psnr_alone": float(alone_p.mean()), "psnr_unmasked": float(clean_p.mean()),
        }
    results["models"][name] = res
    print(name, json.dumps(res), flush=True)
    del model
    torch.cuda.empty_cache()
Path(args.out).write_text(json.dumps(results, indent=1))
print("done", flush=True)
