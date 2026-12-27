"""
How learnable are a tokenizer's latents for a world model, without training one? Compares checkpoints on whole
recordings (fast-mc shards with video and traj), with latents encoded per frame and with context (non-overlapping
windows of --window frames, as the tokenizer trains). Recordings are split: even ones fit, every 8th validates, odd
ones score. Transitions keep z_{t-1}, z_t and z_{t+1} inside one window, so both encodings score the same frames.

- dynamics: a small transformer over slots predicts z_{t+1} from z_{t-1}, z_t and the action into t+1, and again
  with the action hidden. change_r2 is the share of the frame-to-frame change it explains (0 is copying z_t), the
  action gain what the action adds; both also on frames where the camera turns. Decoded, the prediction is scored
  against the true next frame next to copying z_t and the tokenizer's own reconstruction.
- robustness: decodes of latents a world model is likely to produce: interpolations between frames of the same
  recording and of different ones (path length: LPIPS summed along the path over LPIPS between its ends, 1 is
  straight), latents shrunk toward the mean (what a predictor does under uncertainty), and, per frame, how far
  encode(decode(z)) moves off z at an interpolation midpoint against at a real latent.
- statistics: effective dimension (participation ratio, components for 90 / 99% of the variance), per-dimension
  scale spread and tails, and over time the step size relative to the spread, how well the latent step follows
  the pixel change, and the cosine between consecutive steps (> 0 smooth, < 0 jitter).

    python -m scripts.latent_learnability runs/a/ckpt_025000.pt runs/b/ckpt_020000.pt --data "data/fastmc/eval/fresh/p0/*.tar"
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
from limbo.losses import PerceptualLoss
from limbo.tokenizer import MAETokenizer

parser = argparse.ArgumentParser()
parser.add_argument("ckpts", nargs="+")
parser.add_argument("--data", required=True, help="comma-separated tar shards or globs of whole recordings")
parser.add_argument("--recordings", type=int, default=0, help="the first n recordings; 0 for all")
parser.add_argument("--window", type=int, default=8, help="context length of the context encoding")
parser.add_argument("--steps", type=int, default=4000, help="training steps of each dynamics predictor")
parser.add_argument("--frames", type=int, default=512, help="scored transitions / frames for the decode checks")
parser.add_argument("--out", default="runs/learnability.json")
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
dev = args.device
perceptual = PerceptualLoss().to(dev)
SHRINK = (1.0, 0.9, 0.75, 0.5)
ALPHAS = torch.linspace(0, 1, 9)


def load(spec, limit):
    """frames (r, t, c, h, w) uint8 and actions (r, t, a); action t leads into frame t."""
    paths = sorted(p for s in spec.split(",") for p in (glob.glob(s) or [s]))
    frames, actions = [], []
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
            a = np.load(io.BytesIO(s["traj.npy"]))
            n = min(len(f), len(a))
            frames.append(f[:n]), actions.append(torch.from_numpy(a[:n]).float())
    n = min(len(f) for f in frames) // args.window * args.window
    return torch.stack([x[:n] for x in frames]), torch.stack([x[:n] for x in actions])


def action_features(a):
    """mouse in [-1, 1], the buttons as they are, the hotbar key one-hot (0 is none)."""
    return torch.cat([a[..., :2] / 15, a[..., 2:11], a[..., 12:], F.one_hot(a[..., 11].long(), 10).float()], -1)


frames, actions = load(args.data, args.recordings)
R, T = frames.shape[:2]
rec = torch.arange(R)[:, None].expand(R, T)
FIT, VAL, TEST = (rec % 2 == 0) & (rec % 8 != 0), rec % 8 == 0, rec % 2 == 1
pos = torch.arange(T) % args.window
inner = ((pos >= 1) & (pos <= args.window - 2))[None].expand(R, T)    # t-1, t, t+1 in one window
feats = action_features(torch.roll(actions, -1, dims=1))               # at t: the action into t+1
turning = (torch.roll(actions, -1, dims=1)[..., :2].abs().sum(-1) >= 2)
pix_step = torch.stack([(torch.roll(f, -1, 0) - f).pow(2).flatten(1).mean(1).sqrt()            # (r, t): RMS pixel
                         for f in (x.float() / 255 for x in frames)])                          # change t -> t+1
print(f"{R} recordings x {T} frames, {int((TEST & inner).sum())} scored transitions", flush=True)


def psnr(a, b):
    return 10 * torch.log10(1 / (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10))


@torch.no_grad()
def lpips(a, b):
    return torch.cat([perceptual.lpips(x * 2 - 1, y * 2 - 1).flatten() for x, y in zip(a.split(64), b.split(64))])


class Predictor(nn.Module):
    """Slots of z_{t-1} and z_t side by side as tokens, plus one action token; predicts z_{t+1} - z_t per slot."""

    def __init__(self, slots, dim, actions, width=256, depth=4):
        super().__init__()
        self.inp, self.act = nn.Linear(2 * dim, width), nn.Linear(actions, width)
        self.pos = nn.Parameter(torch.randn(slots + 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 4, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))

    def forward(self, prev, cur, a):
        x = torch.cat([self.inp(torch.cat([prev, cur], -1)), self.act(a)[:, None]], 1) + self.pos
        return cur + self.out(self.blocks(x)[:, :-1])


def dynamics(z, use_action):
    """Train on the fit recordings, keep the best validation step; predictions for the scored transitions."""
    prev, nxt = torch.roll(z, 1, 1), torch.roll(z, -1, 1)
    fit, val, test = ((prev[m & inner], z[m & inner], feats[m & inner], nxt[m & inner]) for m in (FIT, VAL, TEST))
    del prev, nxt
    torch.manual_seed(0)
    net = Predictor(z.shape[2], z.shape[3], feats.shape[-1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=args.steps, pct_start=0.05)
    mask = 1.0 if use_action else 0.0

    def run(prev, cur, a):
        with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
            return net(prev.to(dev), cur.to(dev), a.to(dev) * mask).float()

    def evaluate(split):
        with torch.no_grad():
            return torch.cat([run(p, c, a).cpu() for p, c, a in zip(*(x.split(1024) for x in split[:3]))])

    best, state = float("inf"), None
    for step in range(args.steps):
        net.train()
        i = torch.randint(len(fit[0]), (256,))
        loss = F.mse_loss(run(fit[0][i], fit[1][i], fit[2][i]), fit[3][i].to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 249 or step == args.steps - 1:
            net.eval()
            if (v := float(F.mse_loss(evaluate(val), val[3]))) < best:
                best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    return evaluate(test)


def change_r2(pred, cur, nxt, m=None):
    m = torch.ones(len(pred), dtype=torch.bool) if m is None else m
    return float(1 - (pred - nxt)[m].pow(2).sum() / (cur - nxt)[m].pow(2).sum())


@torch.no_grad()
def decode(model, z):
    return torch.cat([model.decode_per_frame(c[:, None].to(dev))[:, 0].float().clamp(0, 1) for c in z.split(128)])


@torch.no_grad()
def encode(model):
    one = torch.cat([model.encode_per_frame(frames[r : r + 1].to(dev).float() / 255).float().cpu() for r in range(R)])
    win = frames.view(R * T // args.window, args.window, *frames.shape[2:])
    ctx = torch.cat([model.encode(w.to(dev).float() / 255).float().cpu() for w in win.split(16)]).view(R, T, *one.shape[2:])
    return {"per_frame": one, "context": ctx}                         # (r, t, slots, dim) on the cpu


def statistics(z):
    """Spectrum and marginals on the fit recordings, temporal measures on the scored transitions."""
    flat = z[FIT].flatten(1).to(dev).double()
    mean, std = flat.mean(0), flat.std(0)
    evals = torch.linalg.eigvalsh(torch.cov(flat.T)).flip(0).clamp_min(0)
    share = evals.cumsum(0) / evals.sum()
    kurt = (((flat - mean) / std) ** 4).mean(0) - 3
    zs = z.flatten(2)
    step = torch.roll(zs, -1, 1) - zs
    m = TEST & inner
    nxt_step = torch.roll(step, -1, 1)
    spread = float((zs[m] - mean.float().cpu()).pow(2).sum(-1).mean())
    steps = step[m].norm(dim=-1)
    m2 = m & torch.roll(inner, -1, 1)                                  # two consecutive steps inside a window
    return {
        "participation_ratio": float(evals.sum() ** 2 / evals.pow(2).sum()),
        "pcs_90": int((share < 0.9).sum()) + 1, "pcs_99": int((share < 0.99).sum()) + 1,
        "std_max_over_median": float(std.max() / std.median()), "std_min_over_median": float(std.min() / std.median()),
        "kurtosis_mean": float(kurt.mean()), "kurtosis_max": float(kurt.max()),
        "beyond_4std": float((((flat - mean) / std).abs() > 4).double().mean()),
        "step_over_spread": float(steps.pow(2).mean() / spread),
        "step_vs_pixel_corr": float(np.corrcoef(steps.numpy(), pix_step[m].numpy())[0, 1]),
        "step_cosine": float(F.cosine_similarity(step[m2], nxt_step[m2], dim=-1).mean()),
    }


def path_length(model, a, b):
    """LPIPS summed along the decoded straight path a -> b, over LPIPS between its decoded ends."""
    imgs = [decode(model, (1 - s) * a + s * b).to(dev) for s in ALPHAS]
    along = sum(lpips(x, y) for x, y in zip(imgs[:-1], imgs[1:]))
    return float((along / lpips(imgs[0], imgs[-1]).clamp_min(1e-3)).median())


@torch.no_grad()
def robustness(model, z, mode):
    g = torch.Generator().manual_seed(0)
    idx = torch.nonzero(TEST & inner)
    idx = idx[torch.randperm(len(idx), generator=g)[: args.frames]]
    r, t = idx[:, 0], idx[:, 1]
    x = frames[r, t].to(dev).float() / 255
    zt = z[r, t]
    mean = z[FIT].mean(0)
    res = {"shrink": {}}
    for s in SHRINK:
        rec = decode(model, mean + s * (zt - mean))
        res["shrink"][str(s)] = {"psnr": float(psnr(rec, x).mean()), "lpips": float(lpips(rec, x).mean())}
    near = z[r, (t + 4) % T]
    other = z[(r + 1) % R, t]
    res["path_near"], res["path_far"] = path_length(model, zt, near), path_length(model, zt, other)
    if mode == "per_frame":                                            # re-encoding needs the context for the other
        def cycle(q):
            back = torch.cat([model.encode_per_frame(decode(model, c)[:, None]).float()[:, 0].cpu() for c in q.split(128)])
            return float((back - q).pow(2).sum((1, 2)).mean() / (q - mean).pow(2).sum((1, 2)).mean())
        res["cycle_real"], res["cycle_mid_near"], res["cycle_mid_far"] = cycle(zt), cycle((zt + near) / 2), cycle((zt + other) / 2)
    return res


results = {"data": args.data, "recordings": R, "frames_per_recording": T, "window": args.window, "models": {}}
for path in args.ckpts:
    ckpt = checkpoint.load(path)
    model_args = {k: v for k, v in ckpt["model_args"].items() if k != "latent_noise_weight_min"}
    model = MAETokenizer(**model_args).to(dev).eval()
    checkpoint.load_weights(model, ckpt)
    name = f"{Path(path).parent.name}@{ckpt['step'] // 1000}k"
    res = {}
    for mode, z in encode(model).items():
        m = TEST & inner
        idx = torch.nonzero(m)                                         # the order of z[m]
        cur, nxt, turn = z[m], z[idx[:, 0], idx[:, 1] + 1], turning[m]
        with_a, without_a = dynamics(z, True), dynamics(z, False)
        sub = torch.randperm(len(cur), generator=torch.Generator().manual_seed(0))[: args.frames]
        target = frames[idx[sub, 0], idx[sub, 1] + 1].to(dev).float() / 255
        dec = {k: decode(model, v[sub]) for k, v in (("pred", with_a), ("pred_no_action", without_a), ("copy", cur), ("next", nxt))}
        res[mode] = {
            "dynamics": {
                "change_r2": change_r2(with_a, cur, nxt), "change_r2_no_action": change_r2(without_a, cur, nxt),
                "change_r2_turning": change_r2(with_a, cur, nxt, turn),
                "change_r2_turning_no_action": change_r2(without_a, cur, nxt, turn),
                "turning_share": float(turn.float().mean()),
                **{f"psnr_{k}": float(psnr(v, target).mean()) for k, v in dec.items()},
                **{f"lpips_{k}": float(lpips(v, target).mean()) for k, v in dec.items()},
            },
            "robustness": robustness(model, z, mode),
            "statistics": statistics(z),
        }
        print(name, mode, json.dumps(res[mode]), flush=True)
    results["models"][name] = res
    del model
    torch.cuda.empty_cache()
Path(args.out).write_text(json.dumps(results, indent=1))
print("done", flush=True)
