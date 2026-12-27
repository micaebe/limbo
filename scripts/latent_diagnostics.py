"""
Offline diagnostics that compare tokenizer checkpoints' latents on whole recordings (fast-mc tar shards with
video, traj and state), CPU friendly. Recordings are split in two: even ones fit (PCA, probes), odd ones score.

- actions: are the action and the true camera rotation readable from a latent step? Ridge and a small MLP on
  per-frame latents, ridge on context latents (encoded in windows of 8), and pixel controls (raw pixels, and the
  camera pan measured from the frames by phase correlation) as references for what a step holds.
- robustness: per-frame decodes of (1 - tau) z + tau eps, the world model's noising, as PSNR and LPIPS per tau.
- spectrum: PCA of the flattened latent, slot variances and the marginal distribution of latent values.
- slots: each slot set to its mean and decoded, the per-pixel change mapped (where does a slot write?).
- sensitivity: decodes after a step along PCA directions, one std of that direction and a fixed latent norm.
- temporal: per PCA direction the variance of the frame-to-frame step over the variance of the latent, and the
  latent distance against time lag next to pixels and LPIPS; LPIPS against latent distance over random pairs.
- grids: reconstructions, noisy reconstructions and top-k PCA decodes of the same frames.

    python -m scripts.latent_diagnostics runs/a/ckpt_020000.pt runs/b/ckpt_020000.pt --data ../human-000002.tar
"""

import argparse
import io
import json
import math
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchcodec.decoders import VideoDecoder
from torchvision.utils import save_image

from limbo import checkpoint, latent_eval
from limbo.losses import PerceptualLoss
from limbo.tokenizer import MAETokenizer

parser = argparse.ArgumentParser()
parser.add_argument("ckpts", nargs="+")
parser.add_argument("--data", required=True, help="a tar shard of whole recordings")
parser.add_argument("--recordings", type=int, default=32, help="the shard's first n recordings; 0 for all")
parser.add_argument("--out", default="runs/diag")
parser.add_argument("--frames", type=int, default=256, help="scored frames for the decode-heavy checks")
parser.add_argument("--threads", type=int, default=8)
parser.add_argument("--device", default="cpu", help="the models run here; data and results stay on the cpu")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

torch.set_num_threads(args.threads)
out = Path(args.out)
(out / "cache").mkdir(parents=True, exist_ok=True)
dev = args.device
perceptual = PerceptualLoss().to(dev)
TAUS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75]
LAGS = [1, 2, 4, 8, 16, 32]


STATE = ("look", "gui_open", "selected", "health", "in_water", "biome")


def load_recordings(path, limit):
    """
    The shard's recordings whole: frames (r, t, c, h, w) uint8, actions (r, t, a), yaw/pitch (r, t, 2) radians
    and the STATE fields (r, t, ...).
    """
    samples = {}
    with tarfile.open(path) as tar:
        for m in tar:
            if m.isfile():
                key, _, ext = m.name.partition(".")
                samples.setdefault(key, {})[ext] = tar.extractfile(m).read()
    frames, actions, state = [], [], []
    for s in list(samples.values())[: limit or None]:
        f = VideoDecoder(s["video.mp4"], dimension_order="NCHW").get_frames_in_range(0, 10**6).data
        a, st = np.load(io.BytesIO(s["traj.npy"])), np.load(io.BytesIO(s["state.npz"]))
        n = min(len(f), len(a))
        frames.append(f[:n]), actions.append(torch.from_numpy(a[:n])), state.append({k: torch.from_numpy(st[k][:n]) for k in STATE})
    n = min(len(f) for f in frames)                                       # equal lengths, so they stack
    state = {k: torch.stack([s[k][:n] for s in state]) for k in STATE}
    look = torch.deg2rad(state.pop("look").double())
    look[..., 0] = torch.from_numpy(np.unwrap(look[..., 0].numpy(), axis=1))
    return torch.stack([x[:n] for x in frames]), torch.stack([x[:n] for x in actions]).float(), look.float(), state


frames, actions, look, state = load_recordings(args.data, args.recordings)
R, T = frames.shape[:2]
fit = torch.arange(R) % 2 == 0
print(f"{R} recordings x {T} frames", flush=True)

g = torch.Generator().manual_seed(args.seed)
test_idx = torch.nonzero(~fit).flatten()
pick = torch.stack([test_idx[torch.randint(len(test_idx), (args.frames,), generator=g)], torch.randint(T, (args.frames,), generator=g)], 1)
scored = frames[pick[:, 0], pick[:, 1]].float() / 255.0                # (n, c, h, w)
show = scored[:6]


def psnr(a, b):
    return 10 * torch.log10(1 / (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10))


def lpips(a, b, chunk=64):
    with torch.no_grad():
        return torch.cat([perceptual.lpips(x.to(dev) * 2 - 1, y.to(dev) * 2 - 1).flatten().cpu() for x, y in zip(a.split(chunk), b.split(chunk))])


def stats(x):
    return {"mean": float(x.mean()), "q25": float(x.quantile(0.25)), "q75": float(x.quantile(0.75))}


# ---------------------------------------------------------------------------------------------------------- actions

def pixel_pan(a, b):
    """Horizontal shift from frame a to b in pixels, phase correlation on the windowed grey upper half."""
    a, b = a[..., 8:72, :].mean(-3), b[..., 8:72, :].mean(-3)
    w = torch.hann_window(a.shape[-2])[:, None] * torch.hann_window(a.shape[-1])[None]
    a, b = (a - a.mean((-2, -1), keepdim=True)) * w, (b - b.mean((-2, -1), keepdim=True)) * w
    cross = torch.fft.fft2(a) * torch.fft.fft2(b).conj()
    r = torch.fft.ifft2(cross / (cross.abs() + 1e-6)).real.sum(-2)        # summed over rows: the column shift
    i = r.argmax(-1)
    return torch.where(i < a.shape[-1] // 2, i, i - a.shape[-1]).float()


def targets():
    """Per transition t-1 -> t (actions at t are the step into frame t, checked against `look`)."""
    pair = lambda x: x[:, 1:]                                             # noqa: E731
    dlook = look.diff(dim=1)
    cols = latent_eval.ACTION_COLUMNS
    out = {"mouse": pair(actions)[..., :2], "camera": dlook}
    for k in latent_eval.KEYS:
        out[k] = pair(actions)[..., cols.index(k)].clamp(0, 1)
    return out


def mlp_r2(x, y, fit_rows, val_rows, test_rows, steps=1500):
    """A 2-layer MLP regression with early stopping on held-out recordings; R2 per target column on test."""
    torch.manual_seed(0)
    mu, sd = y[fit_rows].mean(0), y[fit_rows].std(0).clamp_min(1e-6)
    y = (y - mu) / sd
    net = nn.Sequential(nn.Linear(x.shape[1], 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05)
    best, state = float("inf"), None
    rows = torch.nonzero(fit_rows).flatten()
    for step in range(steps):
        net.train()
        i = rows[torch.randint(len(rows), (256,))]
        loss = F.mse_loss(net(x[i]), y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 49:
            net.eval()
            with torch.no_grad():
                if (v := float(F.mse_loss(net(x[val_rows]), y[val_rows]))) < best:
                    best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        p = net(x[test_rows])
    return [latent_eval._r2(p[:, j], y[test_rows, j]) for j in range(y.shape[1])]


def action_probes(feats, mlp=True):
    """feats (r, t-1, d): one feature row per transition. Ridge (and MLP) readouts, scored on the odd recordings."""
    tg = targets()
    rec = torch.arange(R)[:, None].expand(-1, T - 1)
    test, val = (rec % 2 == 1).flatten(), (rec % 8 == 2).flatten()
    x = feats.flatten(0, 1)
    x = (x - x[~test].mean(0)) / x[~test].std(0).clamp_min(1e-3)
    x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
    out = {}
    for k, y in tg.items():
        y = y.flatten(0, 1).float()
        y = y if y.ndim == 2 else y[:, None]
        if k in ("mouse", "camera"):
            p = latent_eval._ridge(x[~test], y[~test], x[test], val[~test])
            out[f"{k}_x_r2"], out[f"{k}_y_r2"] = latent_eval._r2(p[:, 0], y[test, 0]), latent_eval._r2(p[:, 1], y[test, 1])
        else:
            onehot = F.one_hot(y[:, 0].long(), 2).float()
            p = latent_eval._ridge(x[~test], onehot[~test], x[test], val[~test]).argmax(1)
            t = y[test, 0].long()
            recall = [float((p[t == c] == c).float().mean()) for c in (0, 1) if (t == c).any()]
            out[f"{k}_bacc"] = sum(recall) / len(recall)                  # 0.5 is chance whatever the class balance
            out[f"{k}_rate"] = float(y[test].mean())
    if mlp:
        y = torch.cat([tg["mouse"], tg["camera"]], -1).flatten(0, 1)
        r2 = mlp_r2(x, y, ~test & ~val, val, test)
        out |= {"mlp_mouse_x_r2": r2[0], "mlp_mouse_y_r2": r2[1], "mlp_camera_x_r2": r2[2], "mlp_camera_y_r2": r2[3]}
    return out


def _skill(x, y, classes, test, val):
    """
    Ridge readout of y from x, scored on `test` rows: R2 (mean over columns) for a regression (classes=0), else
    balanced accuracy rescaled so 0 is chance and 1 perfect.
    """
    x = (x - x[~test].mean(0)) / x[~test].std(0).clamp_min(1e-3)
    x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
    target = F.one_hot(y.long(), classes).float() if classes else y
    p = latent_eval._ridge(x[~test], target[~test], x[test], val[~test])
    if not classes:
        return sum(latent_eval._r2(p[:, j], y[test, j]) for j in range(y.shape[1])) / y.shape[1]
    p, t = p.argmax(1), y[test].long()
    present = t.unique()
    bacc = sum(float((p[t == c] == c).float().mean()) for c in present) / len(present)
    return (bacc - 1 / len(present)) / (1 - 1 / len(present))


def slot_probes(z):
    """
    What each slot carries: every target read from one slot's channels alone, and from all slots for reference.
    Frame targets from the frame's latent, step targets (keys) from the slot's previous latent and its step.
    """
    rec = torch.arange(R)[:, None].expand(-1, T)
    test, val = (rec % 2 == 1).flatten(), (rec % 8 == 2).flatten()
    biome = torch.unique(state["biome"], return_inverse=True)[1]
    frame_targets = {
        "pitch": (look[..., 1:], 0), "heading": (torch.stack([look[..., 0].sin(), look[..., 0].cos()], -1), 0),
        "gui open": ((state["gui_open"] > 0).long(), 2), "hotbar slot": (state["selected"].long(), 9),
        "health": (state["health"].float()[..., None], 0), "in water": (state["in_water"].long(), 2),
        "biome": (biome, int(biome.max()) + 1),
    }
    cols = latent_eval.ACTION_COLUMNS
    step_targets = {"W pressed": (actions[:, 1:, cols.index("key_w")].clamp(0, 1), 2),
                    "left click": (actions[:, 1:, cols.index("btn_left")].clamp(0, 1), 2)}
    step_test, step_val = test.view(R, T)[:, 1:].flatten(), val.view(R, T)[:, 1:].flatten()
    sources = {f"{s}": z[:, :, s] for s in range(z.shape[2])} | {"all": z.flatten(2)}
    out = {}
    for name, x in sources.items():
        row = {k: _skill(x.flatten(0, 1), y.flatten(0, 1), c, test, val) for k, (y, c) in frame_targets.items()}
        steps = step_features(x).flatten(0, 1)
        row |= {k: _skill(steps, y.flatten(), c, step_test, step_val) for k, (y, c) in step_targets.items()}
        out[name] = row
    return out


def step_features(z):
    """(r, t, d) -> (r, t-1, 2d): the previous latent and the step."""
    return torch.cat([z[:, :-1], z.diff(dim=1)], -1)


# --------------------------------------------------------------------------------------------------------- per model

@torch.no_grad()
def encode_all(model):
    z_one = torch.cat([model.encode_per_frame(frames[r : r + 1].to(dev).float() / 255.0).cpu() for r in range(R)])
    windows = frames[:, : T // 8 * 8].reshape(R * (T // 8), 8, *frames.shape[2:])
    z_ctx = torch.cat([model.encode(w.to(dev).float() / 255.0).cpu() for w in windows.split(16)]).view(R, T // 8 * 8, *z_one.shape[2:])
    return z_one, z_ctx


@torch.no_grad()
def dec(model, z, chunk=64):
    """Flat latents (n, slots, dim) -> frames (n, c, h, w) in [0, 1], each decoded on its own."""
    return torch.cat([model.decode_per_frame(c[:, None].to(dev))[:, 0].cpu() for c in z.split(chunk)])


def diagnose(path):
    ckpt = checkpoint.load(path)
    model = MAETokenizer(**ckpt["model_args"]).to(dev).eval()
    checkpoint.load_weights(model, ckpt)
    name = f"{Path(path).parent.name}@{ckpt['step'] // 1000}k"
    cache = out / "cache" / f"{name}_r{R}.pt"
    if cache.exists():
        z_one, z_ctx = torch.load(cache)
    else:
        z_one, z_ctx = encode_all(model)
        torch.save((z_one, z_ctx), cache)
    print(f"{name}: encoded", flush=True)
    shape = z_one.shape[2:]
    flat = z_one.flatten(2)                                                # (r, t, d)
    res = {"name": name, "args": {k: ckpt["model_args"][k] for k in ("latent_norm", "latent_noise", "latent_noise_clean")}}

    # actions: per frame, with context (pairs inside the 8-frame windows only), and a dead-latent sanity check
    res["actions"] = action_probes(step_features(flat))
    zc = step_features(z_ctx.flatten(2))
    zc[:, 7::8] = step_features(flat[:, : T // 8 * 8])[:, 7::8]           # window seams: no context there, use per frame
    res["actions_ctx"] = action_probes(torch.cat([zc, step_features(flat)[:, zc.shape[1] :]], 1), mlp=False)
    res["slot_probes"] = slot_probes(z_one)
    print(f"{name}: actions, slot probes", flush=True)

    # clean and noisy per-frame reconstruction
    z = z_one[pick[:, 0], pick[:, 1]]
    g = torch.Generator().manual_seed(1)
    eps = torch.randn(z.shape, generator=g)
    res["robust"] = []
    noisy_show = {}
    for tau in TAUS:
        rec = dec(model, (1 - tau) * z + tau * eps)
        res["robust"].append({"tau": tau, "psnr": stats(psnr(rec, scored)), "lpips": stats(lpips(rec, scored))})
        noisy_show[tau] = rec[: len(show)]
    print(f"{name}: robustness", flush=True)

    # spectrum: PCA on the fit recordings' latents, scored on the others
    x_fit, x_test = flat[fit].flatten(0, 1), flat[~fit].flatten(0, 1)
    mean = x_fit.mean(0)
    evals, evecs = torch.linalg.eigh(torch.cov((x_fit - mean).T))
    evals, evecs = evals.flip(0).clamp_min(0), evecs.flip(1)
    proj = (x_test - mean) @ evecs
    var_test = proj.var(0)
    ratio = evals / evals.sum()
    res["spectrum"] = {
        "eig_frac": ratio.tolist(), "cum": ratio.cumsum(0).tolist(),
        "dims_90": int((ratio.cumsum(0) < 0.9).sum() + 1), "dims_99": int((ratio.cumsum(0) < 0.99).sum() + 1),
        "erank": latent_eval._effective_rank(x_test), "rms": float(x_test.pow(2).mean().sqrt()),
        "std_mean": float(x_test.std(0).mean()), "slot_var": z_one[~fit].flatten(0, 1).var(0).sum(-1).tolist(),
        "hist": np.histogram(x_test[::7].flatten().numpy(), bins=80, range=(-3.2, 3.2))[0].tolist(),
        "abs_max": float(x_test.abs().max()), "frac_abs_gt_0_95": float((x_test.abs() > 0.95).float().mean()),
    }

    # temporal: step variance over latent variance per PCA direction, distance against lag
    steps = (flat[~fit].diff(dim=1) @ evecs).flatten(0, 1)
    res["temporal"] = {"dyn_ratio": (steps.var(0) / var_test.clamp_min(1e-8)).tolist(),
                       "curvature": latent_eval._curvature(flat[~fit]), "lags": {}}
    zt = flat[~fit]
    for lag in LAGS:
        res["temporal"]["lags"][lag] = float((zt[:, lag:] - zt[:, :-lag]).norm(dim=-1).mean())
    cross = float((zt[torch.randperm(len(zt))][:, :, None] - zt[:, :, None]).squeeze(2).norm(dim=-1).mean())
    res["temporal"]["cross"] = cross                                       # random frames of other recordings (and itself)

    # metric: LPIPS of random pairs (within recordings at random lags, and across) against latent distance
    g = torch.Generator().manual_seed(2)
    n = 768
    ra = test_idx[torch.randint(len(test_idx), (n,), generator=g)]
    rb = torch.where(torch.rand(n, generator=g) < 0.5, ra, test_idx[torch.randint(len(test_idx), (n,), generator=g)])
    ta, tb = torch.randint(T, (n,), generator=g), torch.randint(T, (n,), generator=g)
    lp = lpips(frames[ra, ta].float() / 255, frames[rb, tb].float() / 255)
    dz = (flat[ra, ta] - flat[rb, tb]).norm(dim=-1) / math.sqrt(flat.shape[-1])
    res["metric"] = {"lpips": lp.tolist(), "dz": dz.tolist(), "same": (ra == rb).tolist(),
                     "spearman": float(np.corrcoef(lp.argsort().argsort(), dz.argsort().argsort())[0, 1])}
    print(f"{name}: spectrum, temporal, metric", flush=True)

    # slots: each set to its mean over the fit recordings; mean |change| per pixel, and how much of a slot's
    # change sits in its top 10% of pixels (0.1 = spread evenly, 1 = all in one tenth of the frame)
    zs, base = z[:64], dec(model, z[:64])
    slot_mean = z_one[fit].flatten(0, 1).mean(0)
    maps, conc, drop = [], [], []
    for s in range(shape[0]):
        zz = zs.clone()
        zz[:, s] = slot_mean[s]
        d = (dec(model, zz) - base).abs().mean(1)                          # (n, h, w)
        m = d.mean(0)
        maps.append(m)
        top = d.flatten(1).sort(1, descending=True).values
        conc.append(float((top[:, : top.shape[1] // 10].sum(1) / top.sum(1).clamp_min(1e-8)).mean()))
        drop.append(float(d.pow(2).flatten(1).mean(1).mean()))
    maps = torch.stack(maps)
    save_image(maps[:, None] / maps.amax(dim=(1, 2), keepdim=True)[:, None], out / f"{name}_slots.png", nrow=8, padding=2, pad_value=1)
    res["slots"] = {"concentration": conc, "mse": drop}
    print(f"{name}: slots", flush=True)

    # sensitivity: +-1 std of a PCA direction, and +-a fixed latent norm (sqrt(d) * 0.1, like tau ~ 0.1 of white noise)
    ks = [0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 1535]
    zf = zs.flatten(1)
    fixed = 0.1 * math.sqrt(zf.shape[1])
    res["sensitivity"] = {"k": [k + 1 for k in ks], "std": [], "fixed": [], "eig_std": [float(evals[k].sqrt()) for k in ks]}
    for k in ks:
        for key, size in (("std", float(evals[k].sqrt())), ("fixed", fixed)):
            d = [(dec(model, (zf + sign * size * evecs[:, k]).view(-1, *shape)) - base).pow(2).flatten(1).mean(1).sqrt().mean() for sign in (1, -1)]
            res["sensitivity"][key].append(float(sum(d) / 2))
    print(f"{name}: sensitivity", flush=True)

    # grids: recon, noisy recon and top-k PCA decodes of the same frames
    topk = {}
    p = (show_z := z[: len(show)].flatten(1) - mean) @ evecs
    for k in (4, 16, 64, 256):
        kept = p.clone()
        kept[:, k:] = 0
        topk[k] = dec(model, (kept @ evecs.T + mean).view(-1, *shape))
    rows = [noisy_show[0.0], noisy_show[0.3], noisy_show[0.5]] + [topk[k] for k in (4, 16, 64, 256)]
    save_image(torch.cat(rows), out / f"{name}_grid.png", nrow=len(show), padding=2, pad_value=1)
    res["topk_psnr"] = {k: float(psnr(v, show).mean()) for k, v in topk.items()}
    del show_z
    return res


results = {"data": args.data, "recordings": R, "frames_per_recording": T, "taus": TAUS, "models": []}

# pixel references, model-free
gray = F.avg_pool2d(frames.flatten(0, 1).float().mean(1, keepdim=True) / 255, 4).flatten(1).view(R, T, -1)   # 32x32
pan = torch.stack([pixel_pan(frames[r, :-1].float(), frames[r, 1:].float()) for r in range(R)])           # (r, t-1)
results["pixels"] = {"actions": action_probes(step_features(gray)), "pan": action_probes(pan[..., None], mlp=False),
                     "curvature": latent_eval._curvature(frames[~fit].flatten(2).float()),
                     "lags": {lag: float((gray[~fit][:, lag:] - gray[~fit][:, :-lag]).norm(dim=-1).mean()) for lag in LAGS},
                     "cross": float((gray[~fit][torch.randperm(int((~fit).sum()))] - gray[~fit]).norm(dim=-1).mean())}
lp_lags = {}
for lag in LAGS:
    a, b = frames[~fit][:, :-lag].flatten(0, 1), frames[~fit][:, lag:].flatten(0, 1)
    i = torch.randperm(len(a), generator=torch.Generator().manual_seed(lag))[:256]
    lp_lags[lag] = float(lpips(a[i].float() / 255, b[i].float() / 255).mean())
results["pixels"]["lpips_lags"] = lp_lags
look_rate = {"yaw_deg_per_frame": float(torch.rad2deg(look[..., 0].diff(dim=1)).abs().mean())}
results["pixels"] |= look_rate
print("pixels done", results["pixels"]["actions"], flush=True)
save_image(show, out / "targets.png", nrow=len(show), padding=2, pad_value=1)

for path in args.ckpts:
    results["models"].append(diagnose(path))
    (out / "results.json").write_text(json.dumps(results))
print("done", flush=True)
