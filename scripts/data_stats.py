"""
Dataset statistics for wm_train's --stats: the views it sees, per-channel mean and std of a tokenizer's grid latents
over all of them, and for
mujoco_wm_envs shards each action column's integer range and each picked state column's mean and std
(limbo.dataloader.robot_columns).

    python -m scripts.data_stats --data "data/franka/*.tar" --tokenizer taef2 \
        --state qpos,gripper,tcp,tcp_yaw,ft --symlog ft=5 --out runs/stats_franka.json
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

from limbo.dataloader import _read, _tar_refs, make_loader, robot_columns, shard_paths
from limbo.tokenizer import build_tokenizer

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--data", required=True, help="comma-separated shard sources")
parser.add_argument("--tokenizer", default="taef2", help="pixel, taesd, taef1, taef2 or taesana; empty skips the latents")
parser.add_argument("--frames", type=int, default=10000, help="frames to average the latents over")
parser.add_argument("--seq-len", type=int, default=4, help="frames per clip, for the latents")
parser.add_argument("--batch-size", type=int, default=16, help="clips per batch, for the latents")
parser.add_argument("--num-workers", type=int, default=8)
parser.add_argument("--state", default="", help="comma-separated state groups (see robot_columns); empty: actions only")
parser.add_argument("--symlog", default="", help="comma-separated group=scale: a symlog of that scale before the z-score")
parser.add_argument("--views", default="video.mp4", help="comma-separated videos the world model sees, side by side")
parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--out", required=True)


@torch.no_grad()
def latent_stats(args) -> dict:
    tokenizer = build_tokenizer(args.tokenizer).to(args.device)
    views = args.views.split(",")
    loader = make_loader(args.data, num_workers=args.num_workers, seq_len=args.seq_len, batch_size=args.batch_size, views=views)
    total = total_sq = n = frames = 0
    for batch in loader:
        x = rearrange(batch["frames"].to(args.device).float() / 255.0, "b t c h (v w) -> (v b) t c h w", v=len(views))
        z = tokenizer.encode(x).double()
        total = total + z.sum(dim=(0, 1, 3, 4))
        total_sq = total_sq + z.pow(2).sum(dim=(0, 1, 3, 4))
        n += z.numel() // z.shape[2]
        frames += z.shape[0] * z.shape[1]
        if frames >= args.frames:
            break
    mean = total / n
    std = (total_sq / n - mean.pow(2)).sqrt()
    print(f"latents: {frames} frames, std {std.min():.3f} to {std.max():.3f}, |mean| up to {mean.abs().max():.3f}")
    return {"tokenizer": args.tokenizer, "latent_mean": mean.float().tolist(), "latent_std": std.float().tolist()}


def column_stats(args) -> dict:
    """
    Over every frame of every sample: each action column's observed range if it holds whole values (classes, one per
    value), else its moments (continuous, e.g. joint deltas); each state column's moments.
    """
    groups = args.state.split(",") if args.state else []
    scales = {g: float(s) for g, s in (p.split("=") for p in args.symlog.split(",") if p)}
    group = lambda c: c.split("/")[1].split(".")[0]
    actions, state = {}, {}
    for path in shard_paths(args.data):
        for ref in _tar_refs(path):
            sample = _read(ref)
            meta = json.loads(sample.get("meta.json", b"{}"))
            if "robot" not in meta:  # not a mujoco_wm_envs sample (fast-mc): its actions are Minecraft's
                continue
            with np.load(io.BytesIO(sample["state.npz"])) as s:
                a, st = robot_columns(meta, np.load(io.BytesIO(sample["traj.npy"])), s)
            for c, v in a.items():
                actions.setdefault(c, []).append(v)
            for c, v in st.items():
                if group(c) in groups:
                    state.setdefault(c, []).append(v)
    out = {}
    if actions:
        out["actions"] = {}
        for c, v in actions.items():
            v = np.concatenate(v).astype(np.float64)
            out["actions"][c] = ([int(v.min()), int(v.max())] if np.all(v == np.round(v)) else
                                 {"mean": float(v.mean()), "std": float(max(v.std(), 1e-6))})
    if state:
        out["state"] = {}
        for c, v in state.items():
            v, scale = np.concatenate(v).astype(np.float64), scales.get(group(c), 0.0)
            if scale:
                v = np.sign(v) * np.log1p(np.abs(v) / scale)
            out["state"][c] = [float(v.mean()), float(max(v.std(), 1e-6)), scale]
    print(f"columns: {len(out.get('actions', {}))} action, {len(out.get('state', {}))} state")
    return out


def main():
    args = parser.parse_args()
    stats = {"data": args.data, "views": args.views.split(",")} | (latent_stats(args) if args.tokenizer else {}) | column_stats(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stats, indent=1))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
