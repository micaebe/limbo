"""
Do tokenizers whose context latents carry motion describe frames differently? Compares checkpoints on whole recordings
(fast-mc shards with video, traj and state), per frame and with context (non-overlapping windows of --window frames,
as the tokenizer trains). Recordings are split in two: even ones fit, odd ones score. Motion is the camera's yaw/pitch
change t-1 -> t from state.npz.

- motion: ridge readouts from (z_{t-1}, z_t) and from z_t alone. A readout from z_t alone means the latent itself
  holds the motion, which only context can give it. And an MLP on (z_{t-1}, z_t), each cut to its top PCA components,
  per frame: if motion is cheap to compute from two frames, it finds it whether or not the context latent holds it.
- decoder: the pixel change from a one-std step along the motion direction, against random and top PCA directions;
  and noisy clips decoded together, as in training, with the motion directions projected out (against two random
  directions): if the decoder uses the motion to denoise from neighbouring frames, PSNR drops.
- where: the share of the motion direction in the top PCA components, and the readout from those alone.
- similarity: linear CKA between models' latents of the same frames, and between a model's per-frame and context
  latents. 1 is the same representation up to a rotation and scale.

    python -m scripts.latent_compare runs/a/ckpt_010000.pt runs/b/ckpt_010000.pt --data "data/fastmc/eval/fresh/p0/*.tar"
"""

import argparse
import glob
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchcodec.decoders import VideoDecoder

from limbo import checkpoint
from limbo.tokenizer import MAETokenizer

parser = argparse.ArgumentParser()
parser.add_argument("ckpts", nargs="+")
parser.add_argument("--data", required=True, help="comma-separated tar shards or globs of whole recordings")
parser.add_argument("--recordings", type=int, default=0, help="the first n recordings; 0 for all")
parser.add_argument("--window", type=int, default=8, help="context length of the context encoding")
parser.add_argument("--frames", type=int, default=256, help="scored frames for the decoder checks")
parser.add_argument("--clips", type=int, default=64, help="scored windows for the noisy clip decodes")
parser.add_argument("--pca", type=int, default=512, help="components per latent fed to the MLP")
parser.add_argument("--mlp-steps", type=int, default=4000)
parser.add_argument("--out", default="runs/compare.json")
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
dev = args.device
LAMBDAS = 10.0 ** np.arange(-2, 6)
TAUS = (0.0, 0.3, 0.5)


def load(spec, limit):
    """frames (r, t, c, h, w) uint8 and the camera's yaw/pitch change into each frame (r, t, 2), radians (0 at t = 0)."""
    paths = sorted(p for s in spec.split(",") for p in (glob.glob(s) or [s]))
    frames, look = [], []
    for path in paths:
        samples = {}
        with tarfile.open(path) as tar:
            for m in tar:
                if m.isfile():
                    key, _, ext = m.name.partition(".")
                    samples.setdefault(key, {})[ext] = tar.extractfile(m).read()
        for s in samples.values():
            if limit and len(frames) >= limit:
                break
            f = VideoDecoder(s["video.mp4"], dimension_order="NCHW").get_frames_in_range(0, 10**6).data
            lk = np.load(io.BytesIO(s["state.npz"]))["look"]
            n = min(len(f), len(lk))
            frames.append(f[:n]), look.append(lk[:n])
    n = min(len(f) for f in frames) // args.window * args.window
    look = np.deg2rad(np.stack([x[:n] for x in look]).astype(np.float64))
    look[..., 0] = np.unwrap(look[..., 0], axis=1)
    dlook = np.concatenate([np.zeros_like(look[:, :1]), np.diff(look, axis=1)], 1)
    return torch.stack([x[:n] for x in frames]), torch.from_numpy(dlook).float()


frames, dlook = load(args.data, args.recordings)
R, T = frames.shape[:2]
rec = torch.arange(R)[:, None].expand(R, T)
inner = (torch.arange(T) % args.window >= 1)[None].expand(R, T)   # frames with at least one frame of context
FIT, VAL, TEST = (rec % 2 == 0) & (rec % 8 != 0), rec % 8 == 0, rec % 2 == 1
print(f"{R} recordings x {T} frames", flush=True)


def ridge(x_tr, y_tr, x_val, y_val):
    """Weights on standardised x (with a bias column), the strength picked on the validation rows."""
    mu, sd = x_tr.mean(0), x_tr.std(0).clamp_min(1e-4)
    z = lambda x: torch.cat([(x - mu) / sd, torch.ones_like(x[:, :1])], 1)  # noqa: E731
    a, v = z(x_tr), z(x_val)
    gram, rhs = a.T @ a, a.T @ y_tr
    best = None
    for lam in LAMBDAS:
        w = torch.linalg.solve(gram + lam * torch.eye(len(gram), device=gram.device), rhs)
        err = float((v @ w - y_val).pow(2).mean())
        if best is None or err < best[0]:
            best = (err, w)
    w = best[1]
    return (lambda x: z(x) @ w), w[:-1] / sd[:, None]   # predictor, and the readout direction in raw latent space


def r2(pred, y):
    return float(1 - (pred - y).pow(2).sum() / (y - y.mean(0)).pow(2).sum())


def rows(x, mask):
    """(r, t, ...) -> fit, val and test rows of the transitions in mask, on the device."""
    return [x[m & mask].to(dev) for m in (FIT, VAL, TEST)]


def linear(x, y, mask=inner):
    (xf, xv, xt), (yf, yv, yt) = rows(x, mask), rows(y, mask)
    predict, w = ridge(xf, yf, xv, yv)
    return r2(predict(xt), yt), w


def mlp(x, y, mask=inner):
    """A 2-hidden-layer MLP, kept at its best validation loss; R2 on the scored recordings."""
    (xf, xv, xt), (yf, yv, yt) = rows(x, mask), rows(y, mask)
    mu, sd = xf.mean(0), xf.std(0).clamp_min(1e-4)
    ym, ys = yf.mean(0), yf.std(0)
    xf, xv, xt = (xf - mu) / sd, (xv - mu) / sd, (xt - mu) / sd
    yf, yv, yt = (yf - ym) / ys, (yv - ym) / ys, (yt - ym) / ys
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(xf.shape[1], 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 512), nn.GELU(),
                        nn.Linear(512, yf.shape[1])).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    best, state = float("inf"), None
    for step in range(args.mlp_steps):
        net.train()
        i = torch.randint(len(xf), (1024,), device=dev)
        loss = F.mse_loss(net(xf[i]), yf[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 99:
            net.eval()
            with torch.no_grad():
                if (v := float(F.mse_loss(net(xv), yv))) < best:
                    best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return r2(net(xt), yt)


def pair(z):
    return torch.cat([torch.roll(z, 1, dims=1), z], -1)


def pca_cut(z, k):
    """z (r, t, d) on the cpu -> its top k components, fit on the fit recordings."""
    zf = z[FIT].to(dev)
    mean = zf.mean(0)
    evals, evecs = torch.linalg.eigh(torch.cov((zf - mean).T))
    top = evecs.flip(1)[:, :k]
    return torch.cat([((c.to(dev) - mean) @ top).cpu() for c in z.split(64)])


def cka(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    return float((y.T @ x).pow(2).sum() / ((x.T @ x).pow(2).sum().sqrt() * (y.T @ y).pow(2).sum().sqrt()))


def psnr(a, b):
    return float((10 * torch.log10(1 / (a - b).pow(2).flatten(-3).mean(-1).clamp_min(1e-10))).mean())


@torch.no_grad()
def encode(model):
    one = torch.cat([model.encode_per_frame(frames[r : r + 1].to(dev).float() / 255).cpu() for r in range(R)])
    win = frames.view(R * T // args.window, args.window, *frames.shape[2:])
    ctx = torch.cat([model.encode(w.to(dev).float() / 255).cpu() for w in win.split(16)]).view(R, T, *one.shape[2:])
    return one.flatten(2).float(), ctx.flatten(2).float()   # (r, t, d) on the cpu


@torch.no_grad()
def decode(model, z, shape):
    return torch.cat([model.decode_per_frame(c.view(-1, 1, *shape))[:, 0].float() for c in z.split(64)])


def pixel_change(model, z, shape, direction, step, base):
    """Mean pixel RMS change from +-step along a unit direction, decoded per frame."""
    out = [(decode(model, z + s * step * direction, shape) - base).pow(2).flatten(1).mean(1).sqrt().mean() for s in (1, -1)]
    return float(sum(out) / 2)


target = dlook
gray = F.avg_pool2d(frames.flatten(0, 1).float().mean(1, keepdim=True) / 255, 4).flatten(1).view(R, T, -1)
results = {"data": args.data, "recordings": R, "window": args.window, "models": {},
           "pixels_mlp": mlp(pair(gray), target, inner & (torch.arange(T) >= 1)[None])}
print("pixels mlp", round(results["pixels_mlp"], 4), flush=True)
latents = {}
g = torch.Generator().manual_seed(0)
for path in args.ckpts:
    ckpt = checkpoint.load(path)                                       # on the cpu: the optimizer state stays off the gpu
    # runs from before the exponential noise weighting was removed carry its (unused, 0) argument
    model_args = {k: v for k, v in ckpt["model_args"].items() if k != "latent_noise_weight_min"}
    model = MAETokenizer(**model_args).to(dev).eval()
    checkpoint.load_weights(model, ckpt)
    name = f"{Path(path).parent.name}@{ckpt['step'] // 1000}k"
    one, ctx = encode(model)
    shape = (model_args["num_slots"], model_args["latent_dim"])
    res = {}

    # motion, linear: from both latents of the transition, and from z_t alone
    for kind, z in (("per_frame", one), ("context", ctx)):
        res[f"motion_pair_{kind}"], _ = linear(pair(z), target)
        res[f"motion_single_{kind}"], w = linear(z, target)
        if kind == "context":
            w_ctx = w
    # motion, MLP on two latents cut to their top components (per frame, and with context for reference)
    res["motion_mlp_pair_per_frame"] = mlp(pair(pca_cut(one, args.pca)), target)
    res["motion_mlp_pair_context"] = mlp(pair(pca_cut(ctx, args.pca)), target)
    res["ctx_vs_frame_cka"] = cka(one[inner][:20000].to(dev), ctx[inner][:20000].to(dev))

    # where the motion direction lives: PCA of the fit recordings' context latents
    zc = ctx[FIT & inner].to(dev)
    mean = zc.mean(0)
    evals, evecs = torch.linalg.eigh(torch.cov((zc - mean).T))
    evecs = evecs.flip(1)
    u = F.normalize(w_ctx, dim=0)                                       # (d, 2): yaw and pitch readout directions
    energy = (evecs.T @ u).pow(2).sum(1) / 2
    res["motion_dir_energy_top"] = {k: float(energy[:k].sum()) for k in (16, 64, 256)}
    for k in (16, 64, 256):
        proj = torch.cat([((c.to(dev) - mean) @ evecs[:, :k]).cpu() for c in ctx.split(64)])
        res[f"motion_single_context_top{k}"], _ = linear(proj, target)

    # decoder, clean and per frame: one std along the motion direction vs random and top PCA directions
    test = ctx[TEST & inner]
    test = test[torch.randperm(len(test), generator=g)[: args.frames]].to(dev)
    base = decode(model, test, shape)
    std_along = lambda d: float((test @ d).std())                      # noqa: E731
    res["dec_motion_yaw"] = pixel_change(model, test, shape, u[:, 0], std_along(u[:, 0]), base)
    rand = [F.normalize(torch.randn(len(u), generator=g).to(dev), dim=0) for _ in range(8)]
    res["dec_random"] = float(np.mean([pixel_change(model, test, shape, d, std_along(d), base) for d in rand]))
    res["dec_pc"] = {k: pixel_change(model, test, shape, evecs[:, k - 1], std_along(evecs[:, k - 1]), base) for k in (1, 16, 64, 256)}

    # decoder, noisy clips decoded together as in training, with the motion (or two random) directions projected out
    motion_basis = torch.linalg.qr(w_ctx)[0]
    random_basis = torch.linalg.qr(torch.randn(len(u), 2, generator=g).to(dev))[0]
    test_rec = torch.nonzero(TEST[:, 0]).flatten()
    starts = torch.randint(T // args.window, (args.clips,), generator=g) * args.window
    pick = test_rec[torch.randint(len(test_rec), (args.clips,), generator=g)]
    clips = torch.stack([ctx[r, s : s + args.window] for r, s in zip(pick, starts)]).to(dev)           # (n, w, d)
    target_px = torch.stack([frames[r, s : s + args.window] for r, s in zip(pick, starts)]).to(dev).float() / 255
    eps = torch.randn(clips.shape, generator=g).to(dev)
    res["noisy_clip_psnr"] = {}
    for tau in TAUS:
        for variant, basis in (("normal", None), ("motion_out", motion_basis), ("random_out", random_basis)):
            z = clips if basis is None else clips - ((clips - mean) @ basis) @ basis.T
            z = (1 - tau) * z + tau * eps
            with torch.no_grad():
                rec_px = torch.cat([model.decode(c.view(len(c), args.window, *shape)).float() for c in z.split(16)])
            res["noisy_clip_psnr"][f"{tau}_{variant}"] = psnr(rec_px[:, 1:], target_px[:, 1:])

    results["models"][name] = res
    latents[name] = (one, ctx)
    print(name, json.dumps(res), flush=True)
    del model
    torch.cuda.empty_cache()

# similarity between models, on the same scored frames
names = list(latents)
sel = TEST & inner
idx = torch.randperm(int(sel.sum()), generator=g)[:20000]
results["cka"] = {}
for i, a in enumerate(names):
    for b in names[i + 1 :]:
        for k, kind in enumerate(("per_frame", "context")):
            results["cka"][f"{a} | {b} | {kind}"] = cka(latents[a][k][sel][idx].to(dev), latents[b][k][sel][idx].to(dev))
Path(args.out).write_text(json.dumps(results, indent=1))
print("done", flush=True)
