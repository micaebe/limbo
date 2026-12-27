"""
Train the inverse dynamics model on recorded fast-mc clips (frames, actions and state.npz), part of them as the
world model's tokenizer decodes them (see decoder_augment).

    python -m scripts.idm_train --data "data/fastmc/idm/*/*.tar" --val-data "data/fastmc/eval/*/*.tar"
    torchrun --standalone --nproc_per_node=8 -m scripts.idm_train --data data/fastmc
"""

import argparse
import itertools
from collections import defaultdict
import os
import time

import torch
import wandb

from limbo import checkpoint
from limbo.common import compute_cleanup, compute_init, get_lr, make_optimizer, print0, seed_everything, set_lr, sync_grads, sync_params
from limbo.dataloader import ENV_PRESETS, batches, make_loader
from limbo.idm import IDM, SCORED, decoder_augment, state_targets
from limbo.tokenizer import build_tokenizer
from limbo.world_model import ACTION_COLUMNS

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
# run
parser.add_argument("--run", default="runs/idm", help="run directory for checkpoints")
parser.add_argument("--resume", default="", help="checkpoint or run dir to continue from")
parser.add_argument("--wandb", default="limbo", help="wandb project, empty to disable")
parser.add_argument("--wandb-mode", default="online", choices=["online", "offline"], help="offline: log into the run dir, `wandb sync` later")
parser.add_argument("--device", default="")
parser.add_argument("--seed", type=int, default=42)
# data
parser.add_argument("--data", required=True, help="comma-separated fast-mc shard sources, a :n suffix weights one")
parser.add_argument("--val-data", default="", help="defaults to --data, which makes eval a train-set probe")
parser.add_argument("--seq-len", type=int, default=8, help="frames per window")
parser.add_argument("--num-workers", type=int, default=10)
parser.add_argument("--shuffle-buffer", type=int, default=20000)
parser.add_argument("--loader-restart-every", type=int, default=2000, help="rebuild dataloader every n steps, 0 disables")
# model
parser.add_argument("--depth", type=int, default=6, help="depth layers, 64 * depth wide, depth heads")
parser.add_argument("--patch-size", type=int, default=8)
parser.add_argument("--height", type=int, default=128)
parser.add_argument("--width", type=int, default=128)
parser.add_argument("--time-every", type=int, default=2)
parser.add_argument("--mouse-max", type=int, default=15, help="must match the world models it scores")
# optimisation
parser.add_argument("--batch-size", type=int, default=32, help="per rank")
parser.add_argument("--steps", type=int, default=20000)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--weight-decay", type=float, default=1e-4)
parser.add_argument("--warmup", type=int, default=500)
parser.add_argument("--grad-clip", type=float, default=1.0)
parser.add_argument("--state-weight", type=float, default=1.0, help="weight of the auxiliary state heads, 0 disables")
parser.add_argument("--blocked-weight", type=float, default=0.25, help="weight of the walking keys on blocked transitions")
parser.add_argument("--tokenizer", default="taef2", help="the world models' tokenizer, whose decodings training also sees")
parser.add_argument("--aug-recon", type=float, default=0.5, help="share of clips round-tripped through the tokenizer")
parser.add_argument("--aug-noisy", type=float, default=0.25, help="share round-tripped with noised latents")
parser.add_argument("--noise-max", type=float, default=0.3, help="their signal levels are in [1 - this, 1]")
parser.add_argument("--compile", type=int, default=1)
parser.add_argument("--bf16", type=int, default=1)
# logging
parser.add_argument("--log-every", type=int, default=10)
parser.add_argument("--eval-every", type=int, default=1000)
parser.add_argument("--eval-batches", type=int, default=16)
parser.add_argument("--save-every", type=int, default=5000)

# frame conditions of the eval: (recon, noisy) shares for decoder_augment
CONDITIONS = {"raw": (0.0, 0.0), "recon": (1.0, 0.0), "noisy": (0.0, 1.0)}


def main():
    args = parser.parse_args()
    config = vars(args)

    rank, world_size, device = compute_init(args.device)
    master = rank == 0
    seed_everything(args.seed + rank)

    model_args = dict(
        dim=64 * args.depth, depth=args.depth, heads=args.depth, patch_size=args.patch_size, height=args.height,
        width=args.width, time_every=args.time_every, mouse_max=args.mouse_max,
    )
    model = IDM(**model_args).to(device)
    tokenizer = build_tokenizer(args.tokenizer).freeze().to(device)
    sync_params(model)
    params = list(model.parameters())
    optimizer = make_optimizer(params, lr=args.lr, weight_decay=args.weight_decay)
    print0(f"idm: {sum(p.numel() for p in params) / 1e6:.1f}M params")

    start_step = 0
    if args.resume:
        ckpt = checkpoint.load(args.resume, device)
        checkpoint.load_weights(model, ckpt)
        optimizer.load_state_dict(ckpt["optim"]["idm"])
        start_step = ckpt["step"]
        print0(f"resumed from step {start_step}")

    loss_fn = torch.compile(model.loss) if args.compile else model.loss

    loader_args = dict(seq_len=args.seq_len, batch_size=args.batch_size, num_workers=args.num_workers,
                       shuffle_buffer=args.shuffle_buffer, state=True)
    train_batches = batches(args.data, start_step=start_step, restart_every=args.loader_restart_every, seed=args.seed, **loader_args)
    val_batches = None
    if master:
        # shuffled with a fixed seed, so the clips come from every environment
        val_loader = make_loader(args.val_data or args.data, seed=args.seed,
                                 **(loader_args | dict(num_workers=0, epochs=1, fill_buffer=True, distributed=False)))
        # held once and reused: a fixed set of clips makes the eval curve comparable across steps
        val_batches = list(itertools.islice(val_loader, args.eval_batches))
        wandb.init(project=args.wandb, name=os.path.basename(args.run), dir=args.run, config=config,
                   mode=args.wandb_mode if args.wandb else "disabled")


    @torch.no_grad()
    def evaluate() -> dict[str, float]:
        """Per-condition and per-env action log-prob, accuracy, camera error, and turn error."""
        model.eval()
        sums, counts = defaultdict(float), defaultdict(float)

        def add(name, value, count):
            sums[name] += float(value)
            counts[name] += float(count)

        with torch.random.fork_rng(devices=[device] if device.startswith("cuda") else []):
            torch.manual_seed(0)
            for batch in val_batches:
                frames = batch["frames"].to(device).float() / 255.0
                actions, env = batch["actions"].to(device), batch["env"].to(device)
                targets = {c: k[:, SCORED] for c, k in model.action_space.classes(actions[:, 1:]).items()}
                turn = state_targets({k: v.to(device) for k, v in batch.items() if k.startswith("state_")})["turn"][:, SCORED]
                for cond, (recon, noisy) in CONDITIONS.items():
                    seen = decoder_augment(tokenizer, frames, recon, noisy, args.noise_max)
                    logits, state_logits = model(seen)
                    logp = model.log_prob(seen, actions)[:, SCORED]
                    for e in env.unique().tolist():
                        m, cell = env == e, f"{cond}/{ENV_PRESETS[e] if e >= 0 else '?'}"
                        for i, c in enumerate(ACTION_COLUMNS):
                            k = targets[c][m]
                            hit = logits[c][m][:, SCORED].argmax(-1) == k
                            add(f"logp/{c}/{cell}", logp[m][..., i].sum(), k.numel())
                            add(f"acc/{c}/{cell}", hit.sum(), k.numel())
                            if c.startswith("key_"):
                                add(f"pressed/{c}/{cell}", (hit & (k == 1)).sum(), (k == 1).sum())
                            if c.startswith("mouse_"):  # one class per degree
                                err = (logits[c][m][:, SCORED].argmax(-1) - k).abs().float()
                                add(f"deg_err/{c}/{cell}", err.sum(), k.numel())
                                add(f"within1/{c}/{cell}", (err <= 1).sum(), k.numel())
                        turn_err = (state_logits["turn"][m][:, SCORED].float() - turn[m]).abs() * 15
                        for i, axis in enumerate(("yaw", "pitch")):
                            add(f"turn_err/{axis}/{cell}", turn_err[..., i].sum(), turn_err[..., i].numel())
        model.train()
        scores = {k: sums[k] / counts[k] for k in sums if counts[k]}
        for cell in {k.split("/", 2)[2] for k in scores}:
            scores[f"logp/{cell}"] = sum(scores[f"logp/{c}/{cell}"] for c in ACTION_COLUMNS)
        return scores


    autocast = torch.autocast(device.split(":")[0], torch.bfloat16, enabled=bool(args.bf16))
    t0 = time.time()
    for step, batch in zip(range(start_step, args.steps), train_batches):
        frames = batch["frames"].to(device, non_blocking=True).float() / 255.0
        actions = batch["actions"].to(device, non_blocking=True)
        state = state_targets({k: v.to(device, non_blocking=True) for k, v in batch.items() if k.startswith("state_")})
        frames = decoder_augment(tokenizer, frames, args.aug_recon, args.aug_noisy, args.noise_max)

        lr = get_lr(step, lr=args.lr, total=args.steps, warmup=args.warmup)
        set_lr(optimizer, lr)
        with autocast:
            loss, metrics = loss_fn(frames, actions, state, args.state_weight, args.blocked_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        sync_grads(params)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        optimizer.step()

        if master and step % args.log_every == 0:
            dt, t0 = time.time() - t0, time.time()
            frames_per_s = args.log_every * args.batch_size * args.seq_len * world_size / dt if step > start_step else 0.0
            scalars = {k: float(v) for k, v in metrics.items()} | {"loss": loss.item(), "grad_norm": grad_norm.item(), "lr": lr}
            print0(f"step {step:6d} | " + " ".join(f"{k} {v:.4f}" for k, v in scalars.items()) + f" | {frames_per_s:.0f} frames/s")
            wandb.log(scalars | {"frames_per_s": frames_per_s}, step=step)

        if master and args.eval_every and step % args.eval_every == 0:
            scores = evaluate()
            for cell in sorted(k.removeprefix("logp/") for k in scores if k.count("/") == 2):
                print0(f"eval {step:6d} {cell} | logp {scores['logp/' + cell]:.3f} | pressed "
                       + " ".join(f"{c[4:]} {scores.get(f'pressed/{c}/{cell}', float('nan')):.2f}" for c in ("key_w", "key_a", "key_s", "key_d", "key_space"))
                       + f" | yaw within 1 {scores[f'within1/mouse_dx/{cell}']:.2f} err {scores[f'deg_err/mouse_dx/{cell}']:.2f} deg")
            wandb.log({f"eval/{k}": v for k, v in scores.items()}, step=step)

        if master and step > start_step and step % args.save_every == 0:
            checkpoint.save(args.run, step, model, model_args=model_args, config=config, optim={"idm": optimizer})

    if master:
        path = checkpoint.save(args.run, args.steps, model, model_args=model_args, config=config, optim={"idm": optimizer})
        print0(f"saved {path}")
        wandb.finish()
    compute_cleanup()


if __name__ == "__main__":
    main()
