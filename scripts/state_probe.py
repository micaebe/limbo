"""
How well a world model's state follows the true one over a long horizon, from a few real context frames and the
true actions. Three ways to get the frames after the context:

    actions    none: the frames stay pure noise (t = 0), only the state is denoised
    frames     the real frames, clean: the state is read off them
    generated  the model's own frames, denoised together with the state (a plain rollout)

`hold` is the baseline that keeps the last context state. Errors per horizon step, in physical units:
joints (mean |error|, deg), gripper opening (mm), tool position (mm), tool yaw (deg), wrist force (N).

    python -m scripts.state_probe runs/ema/W2_ema_020000.pt runs/ema/P2_plain_ema_020000.pt --data "data/val_j/*.tar"
"""

import argparse
import itertools
import json
from pathlib import Path

import torch

from limbo import checkpoint
from limbo.dataloader import make_loader
from limbo.engine import Engine
from limbo.world_model import build_world_model

parser = argparse.ArgumentParser()
parser.add_argument("ckpts", nargs="+")
parser.add_argument("--data", default="data/val_j/*.tar")
parser.add_argument("--context", type=int, default=4)
parser.add_argument("--seq-len", type=int, default=64)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--batches", type=int, default=4)
parser.add_argument("--nfe", type=int, default=16)
parser.add_argument("--modes", default="actions,frames,generated")
# not MPS: its driver memory grows with every new KV-cache length, about 1 GB a step, until the Mac freezes
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--out", default="runs/state_probe.json")


@torch.no_grad()
def imagine(wm, latents, tokens, state, context: int, mode: str, nfe: int) -> torch.Tensor:
    """The raw states the model predicts for every frame after the context."""
    engine = Engine(wm)
    engine.prime(latents[:, :context], tokens[:, :context], state[:, :context])
    if mode == "generated":
        out = []
        for i in range(context, tokens.shape[1]):
            engine.step(tokens[:, i : i + 1], nfe)
            out.append(engine.state)
        return torch.cat(out, 1)
    b, device, out = latents.shape[0], latents.device, []
    levels = torch.linspace(0, 1, nfe + 1).tolist()
    for i in range(context, tokens.shape[1]):
        token = tokens[:, i : i + 1]
        x, view_t = (latents[:, i : i + 1], 1.0) if mode == "frames" else (torch.randn_like(latents[:, :1]), 0.0)
        view_level = torch.full((b, 1), view_t, device=device)
        s = torch.randn(b, 1, len(wm.state_names), device=device)
        for t, t_next in zip(levels[:-1], levels[1:]):
            level = torch.full((b, 1), t, device=device)
            _, pred, _, _ = wm(x, action_tokens=token, t=view_level, state_tokens=wm.state_token(s, engine.valid, level),
                               kv_cache=engine.kv_cache)
            s = s + (pred - s) / (1.0 - t) * (t_next - t)
        out.append(wm.denormalize_state(s))
        clean = torch.ones(b, 1, device=device)
        _, _, _, engine.kv_cache = wm(x, action_tokens=token, t=view_level, state_tokens=wm.state_token(s, engine.valid, clean),
                                      kv_cache=engine.kv_cache)
    return torch.cat(out, 1)


def errors(pred: torch.Tensor, true: torch.Tensor, names: list[str]) -> dict[str, torch.Tensor]:
    """Per clip and horizon step (b t), in physical units."""
    col = lambda prefix: [i for i, n in enumerate(names) if n.startswith(prefix)]
    q, g, p, y, f = (col(f"franka/{k}.") for k in ("qpos", "gripper", "tcp", "tcp_yaw", "ft"))
    yaw = lambda s: torch.atan2(s[..., y[1]], s[..., y[0]])
    return {
        "joints_deg": (pred[..., q] - true[..., q]).abs().mean(-1).rad2deg(),
        "gripper_mm": (pred[..., g] - true[..., g]).abs().mean(-1) * 1000,
        "tcp_mm": (pred[..., p] - true[..., p]).norm(dim=-1) * 1000,
        "yaw_deg": torch.remainder(yaw(pred) - yaw(true) + torch.pi, 2 * torch.pi).sub(torch.pi).abs().rad2deg(),
        "force_n": (pred[..., f] - true[..., f]).norm(dim=-1),
    }


def main():
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    modes = args.modes.split(",")
    stats = json.loads(Path("runs/ema/stats_j.json").read_text())
    loader = make_loader(args.data, shuffle=False, num_workers=0, seq_len=args.seq_len, batch_size=args.batch_size,
                         action_cols=list(stats["actions"]), state_cols=list(stats["state"]), views=tuple(stats["views"]))
    clips = list(itertools.islice(loader, args.batches))
    names = list(stats["state"])

    results = {}
    hold = [errors(c["state"][:, args.context - 1 : args.context].expand(-1, args.seq_len - args.context, -1).float(),
                   c["state"][:, args.context :].float(), names) for c in clips]
    results["hold"] = {k: torch.cat([h[k] for h in hold]).mean(0).tolist() for k in hold[0]}
    for path in args.ckpts:
        ckpt = checkpoint.load(path, "cpu")
        wm = build_world_model(ckpt["model_args"])
        checkpoint.load_weights(wm, ckpt)
        wm = wm.to(args.device).eval()
        name = Path(path).stem.split("_ema")[0]
        for mode in modes:
            torch.manual_seed(0)
            per = []
            for c in clips:
                frames = c["frames"].to(args.device).float() / 255.0
                latents = torch.cat([wm.encode(f) for f in frames.split(8, 1)], 1)  # all at once overflows MPS
                tokens = wm.action_embed(c["actions"].to(args.device))
                state = c["state"].to(args.device).float()
                pred = imagine(wm, latents, tokens, state, args.context, mode, args.nfe)
                per.append(errors(pred.cpu(), state[:, args.context :].cpu(), names))
            results[f"{name}/{mode}"] = {k: torch.cat([p[k] for p in per]).nanmean(0).tolist() for k in per[0]}
            print(name, mode, {k: round(sum(v) / len(v), 2) for k, v in results[f"{name}/{mode}"].items()}, flush=True)
            Path(args.out).write_text(json.dumps(results))
    print("hold", {k: round(sum(v) / len(v), 2) for k, v in results["hold"].items()})
    Path(args.out).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
