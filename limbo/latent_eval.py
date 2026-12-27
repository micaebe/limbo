"""Tokenizer latent diagnostics: temporal context gap, ridge action/state probes, effective rank, curvature, next-step MLP."""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from limbo.world_model import ACTION_COLUMNS

KEYS = ("key_w", "key_a", "key_s", "key_d", "key_space", "btn_left", "btn_right", "key_e")


def _psnr(rec, frames):
    return (10 * torch.log10(1 / (rec - frames).pow(2).flatten(2).mean(-1).clamp_min(1e-10))).mean()


def _rel(a, b):
    """|a - b| / |b| per frame, over a latent's slots and channels."""
    return (a - b).flatten(2).norm(dim=-1) / b.flatten(2).norm(dim=-1).clamp_min(1e-8)


@torch.no_grad()
def context(model, frames) -> dict:
    """frames (b, t, c, h, w) in [0, 1]. Position 0 is the same either way (causal), so only later ones count."""
    z_seq, z_one = model.encode(frames), model.encode_per_frame(frames)
    gap = _rel(z_seq, z_one)
    return {"ctx/z_gap": gap[:, 1:].mean(), "ctx/z_gap_last": gap[:, -1].mean(),
            "ctx/psnr_seq": _psnr(model.decode(z_seq), frames), "ctx/psnr_per_frame": _psnr(model.decode_per_frame(z_one), frames)}


LAMBDAS = 10.0 ** torch.arange(-1.0, 6.0)


def _ridge(x_tr, y_tr, x_te, val):
    """
    Ridge readouts of every column of y_tr, each at its own strength: picked on the train rows `val` from a fit
    on the others, then refit on all train rows. One SVD gives every strength.
    """
    def fits(x, y):                                                      # (strengths, features, targets)
        u, s, vh = torch.linalg.svd(x, full_matrices=False)
        return vh.T @ ((s / (s * s + LAMBDAS.to(x.device)[:, None]))[:, :, None] * (u.T @ y))

    err = (x_tr[val] @ fits(x_tr[~val], y_tr[~val]) - y_tr[val]).pow(2).sum(1)
    w = fits(x_tr, y_tr).gather(0, err.argmin(0)[None, None].expand(1, x_tr.shape[1], -1))[0]
    return x_te @ w


def _readouts(x, targets, test, val):
    """Ridge readouts of each named target from x: {name: (test prediction, test target, train target)}."""
    y = torch.cat(list(targets.values()), 1)
    pred = _ridge(x[~test], y[~test], x[test], val[~test])
    cols = [t.shape[1] for t in targets.values()]
    return {k: (p, t[test], t[~test]) for k, p, t in zip(targets, pred.split(cols, 1), targets.values())}


def _r2(pred, y):
    """NaN when the target barely varies (an untrained encoder's near-constant latent)."""
    var = (y - y.mean(0)).pow(2).sum()
    return float(1 - (pred - y).pow(2).sum() / var) if var > 1e-8 * y.numel() else float("nan")


def _accuracy(scores, y_te, y_tr):
    """Accuracy of the top class score, and that of always guessing the most common train class."""
    return float((scores.argmax(1) == y_te).float().mean()), float((y_te == y_tr.bincount(minlength=scores.shape[1]).argmax()).float().mean())


def _effective_rank(z):
    s = torch.linalg.svdvals(z - z.mean(0))
    if s.pow(2).sum() < 1e-12:
        return 0.0
    p = s.pow(2) / s.pow(2).sum()
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))


def _curvature(x):
    """Mean angle in degrees between consecutive steps of trajectories x (n, t, d)."""
    v = x.diff(dim=1)
    return float(torch.rad2deg(torch.acos(F.cosine_similarity(v[:, :-1], v[:, 1:], dim=-1).clamp(-1, 1))).mean())


def _gaussian_nll(log_var, err):
    return 0.5 * (err.pow(2) / log_var.exp() + log_var + 1.8379).mean()   # 1.8379 = log 2pi


def _predictor(z0, act, dz, fit, val, test, steps):
    """Diagonal-Gaussian MLP predicting next latent delta from (z, action); returns test (NLL, R2)."""
    d = z0.shape[1]
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(d + act.shape[1], 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 2 * d)).to(z0.device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    inp = torch.cat([z0, act], 1)

    def run(i):
        mean, log_var = net(inp[i]).chunk(2, -1)
        return mean, _gaussian_nll(log_var.clamp(-8, 8), dz[i] - mean.detach())

    best, state = float("inf"), None
    for step in range(steps):
        with torch.enable_grad():
            i = fit[torch.randint(len(fit), (256,), device=z0.device)]
            mean, nll = run(i)
            loss = nll + (dz[i] - mean).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if step % 25 == 24 or step == steps - 1:
            if (v := float(run(val)[1])) < best:
                best, state = v, copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    mean, nll = run(test)
    return float(nll), _r2(mean, dz[test])


def _scores(z, act, st, test, val, predictor_steps):
    """Readouts and predictor on latents z (clips, t, d); `test` and `val` mark transitions t-1 -> t."""
    z = (z - z.flatten(0, 1).mean(0)) / z.flatten(0, 1).std(0).clamp_min(1e-3)   # floor: dead dims stay ~0
    pair = lambda x: x[:, 1:].flatten(0, 1)                              # noqa: E731
    prev, cur = z[:, :-1].flatten(0, 1), pair(z)
    ones = torch.ones_like(prev[:, :1])
    out = {"probe/erank": _effective_rank(z.flatten(0, 1))}
    out["probe/erank_frac"] = out["probe/erank"] / z.shape[-1]
    out["probe/curvature"] = _curvature(z)

    a = pair(act)
    steps = {"mouse": a[:, :2]} | {k: F.one_hot(a[:, ACTION_COLUMNS.index(k)].long().clamp(0, 1), 2).float() for k in KEYS}
    states = {}
    if "state_pos" in st:
        pos = st["state_pos"].float()
        steps["dpos"] = pair(pos) - pos[:, :-1].flatten(0, 1)
        states = {"pitch": pair(st["state_look"]).float()[:, 1:2], "gui": F.one_hot((pair(st["state_gui_open"]) > 0).long(), 2).float(),
                  "selected": F.one_hot(pair(st["state_selected"]).long(), 9).float()}
    reads = _readouts(torch.cat([prev, cur - prev, ones], 1), steps, test, val)
    if states:
        reads |= _readouts(torch.cat([cur, ones], 1), states, test, val)
    gains = []
    for k, (p, y_te, y_tr) in reads.items():
        if k in ("mouse", "dpos", "pitch"):
            out[f"probe/{k}_r2"] = _r2(p, y_te)
            continue
        acc, base = _accuracy(p, y_te.argmax(1), y_tr.argmax(1))
        out[f"probe/{k}_acc"] = acc
        if k in KEYS:
            gains.append(acc - base)
        else:
            out[f"probe/{k}_base"] = base
    out["probe/keys_gain"] = sum(gains) / len(gains)                    # over always guessing the common class

    if predictor_steps:
        scaled = a / a.abs().amax(0).clamp_min(1)                        # mouse units and hotbar slots to [-1, 1]
        idx = torch.arange(len(prev), device=z.device)
        dz, fit = cur - prev, idx[~test & ~val]
        for name, on in (("", 1.0), ("_no_action", 0.0)):
            out[f"pred/nll{name}"], out[f"pred/r2{name}"] = _predictor(prev, scaled * on, dz, fit, idx[val], idx[test], predictor_steps)
        base = dz[fit].var(0).clamp_min(math.exp(-8)).log()
        out["pred/nll_base"] = float(_gaussian_nll(base, dz[test] - dz[fit].mean(0)))   # unconditional Gaussian
        out["pred/action_nll_gain"] = out["pred/nll_no_action"] - out["pred/nll"]
        out["pred/action_r2_gain"] = out["pred/r2"] - out["pred/r2_no_action"]
    return out


@torch.no_grad()
def probes(model, clips, device, predictor_steps=500) -> dict:
    """clips: batches from the loader with `state=True` (frames uint8, actions, state_*, rec), held for every eval."""
    z_one, z_ctx = [], []
    for b in clips:
        frames = b["frames"].to(device).float() / 255.0
        z_one.append(model.encode_per_frame(frames).flatten(2).float())
        z_ctx.append(model.encode(frames).flatten(2).float())
    act = torch.cat([b["actions"] for b in clips]).to(device).float()
    st = {k: torch.cat([b[k] for b in clips]).to(device) for k in clips[0] if k.startswith("state_")}
    rec = torch.cat([b["rec"] for b in clips]).to(device)[:, None].expand(-1, act.shape[1] - 1).flatten()   # per transition
    test, val = rec % 2 == 0, rec % 8 == 1                               # half the recordings to score, 1/8 to pick on
    out = {"probe/curvature_pixels": _curvature(torch.cat([b["frames"].float().flatten(2) for b in clips]))}
    for suffix, z in (("", z_one), ("_ctx", z_ctx)):
        for k, v in _scores(torch.cat(z), act, st, test, val, predictor_steps).items():
            group, name = k.split("/")
            out[f"{group}{suffix}/{name}"] = v
    return out
