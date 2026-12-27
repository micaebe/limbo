"""
Adapt a pretrained world model to an agent (Dreamer 4 phase 2): add agent tokens and train the policy
and reward heads on them, jointly with the world model by default.

Agent tokens attend to everything but nothing attends to them, so they cannot change the dynamics:
with the world model frozen, its predictions are bitwise identical to the pretrained model's.

    python -m scripts.agent_train --data data/mcdoom --pretrained runs/wm
"""

import argparse
import os
import time

import torch
import wandb

from limbo import checkpoint
from limbo.common import EMA, compute_cleanup, compute_init, get_lr, make_optimizer, print0, seed_everything, set_lr, sync_grads, sync_params
from limbo.dataloader import batches
from limbo.world_model import build_world_model

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
# run
parser.add_argument("--run", default="runs/agent", help="run directory for checkpoints")
parser.add_argument("--pretrained", default="", help="world model checkpoint or run dir to adapt")
parser.add_argument("--resume", default="", help="agent checkpoint or run dir to continue from")
parser.add_argument("--wandb", default="limbo", help="wandb project, empty to disable")
parser.add_argument("--device", default="")
parser.add_argument("--seed", type=int, default=42)
# data
parser.add_argument("--data", required=True)
parser.add_argument("--seq-len", type=int, default=16)
parser.add_argument("--num-workers", type=int, default=10)
parser.add_argument("--shuffle-buffer", type=int, default=20000)
parser.add_argument("--loader-restart-every", type=int, default=2000)
# agent
parser.add_argument("--num-agent-tokens", type=int, default=1)
parser.add_argument("--num-tasks", type=int, default=1)
parser.add_argument("--policy-weight", type=float, default=1.0)
parser.add_argument("--reward-weight", type=float, default=1.0)
parser.add_argument("--freeze-wm", type=int, default=0, help="train only the agent heads and tokens")
# optimisation
parser.add_argument("--batch-size", type=int, default=32, help="per rank")
parser.add_argument("--steps", type=int, default=10000)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--weight-decay", type=float, default=1e-4)
parser.add_argument("--warmup", type=int, default=500)
parser.add_argument("--grad-clip", type=float, default=1.0)
parser.add_argument("--ema", type=float, default=0.999)
parser.add_argument("--t-dist", default="uniform", choices=["uniform", "logit_normal"])
parser.add_argument("--ln-m", type=float, default=0.0)
parser.add_argument("--ln-s", type=float, default=1.0)
parser.add_argument("--compile", type=int, default=1)
parser.add_argument("--bf16", type=int, default=1)
parser.add_argument("--log-every", type=int, default=10)
parser.add_argument("--save-every", type=int, default=5000)

def main():
    args = parser.parse_args()
    config = vars(args)
    assert args.pretrained or args.resume, "give --pretrained (a world model) or --resume (an agent run)"

    rank, world_size, device = compute_init(args.device)
    master = rank == 0
    seed_everything(args.seed + rank)

    source = checkpoint.load(args.resume or args.pretrained, device)
    model_args = source["model_args"] | dict(num_agent_tokens=args.num_agent_tokens, num_tasks=args.num_tasks)
    model = build_world_model(model_args).to(device)
    sync_params(model)
    checkpoint.load_weights(model, source)  # a world model checkpoint has no agent weights yet
    if args.freeze_wm:
        model.requires_grad_(False)
        model.agent.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(params, lr=args.lr, weight_decay=args.weight_decay)
    ema = EMA(model, args.ema)
    start_step = 0
    if args.resume:
        ema.load_state_dict(source["ema"])
        optimizer.load_state_dict(source["optim"]["agent"])
        start_step = source["step"]
    print0(f"agent: {sum(p.numel() for p in model.agent.parameters()) / 1e6:.2f}M agent params, world model {'frozen' if args.freeze_wm else 'trained jointly'}")

    loss_fn = torch.compile(model.loss) if args.compile else model.loss
    train_batches = batches(args.data, start_step=start_step, restart_every=args.loader_restart_every, seed=args.seed,
                            seq_len=args.seq_len, batch_size=args.batch_size, num_workers=args.num_workers, shuffle_buffer=args.shuffle_buffer)
    if master:
        wandb.init(project=args.wandb, name=os.path.basename(args.run), dir=args.run, config=config,
                   mode="online" if args.wandb else "disabled")

    autocast = torch.autocast(device.split(":")[0], torch.bfloat16, enabled=bool(args.bf16))
    task = torch.zeros(args.batch_size, dtype=torch.long, device=device)
    t0 = time.time()
    for step, batch in zip(range(start_step, args.steps), train_batches):
        frames = batch["frames"].to(device, non_blocking=True).float() / 255.0
        actions = batch["actions"].to(device, non_blocking=True)

        lr = get_lr(step, lr=args.lr, total=args.steps, warmup=args.warmup)
        set_lr(optimizer, lr)
        with autocast:
            agent_tokens = model.agent.tokens(task, args.seq_len)
            wm_loss, agent_out, _ = loss_fn(frames, actions, t_dist=args.t_dist, ln_m=args.ln_m, ln_s=args.ln_s, agent_tokens=agent_tokens)
            policy_loss = model.agent.policy_loss(agent_out, actions)
            reward_loss = model.agent.reward_loss(agent_out, batch["rewards"].to(device)) if "rewards" in batch else torch.zeros((), device=device)
        loss = args.policy_weight * policy_loss + args.reward_weight * reward_loss + (0 if args.freeze_wm else wm_loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        sync_grads(params)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        optimizer.step()
        ema.update(model)

        if master and step % args.log_every == 0:
            dt, t0 = time.time() - t0, time.time()
            scalars = {"loss": loss.item(), "policy_loss": policy_loss.item(), "reward_loss": reward_loss.item(),
                       "wm_loss": wm_loss.item(), "grad_norm": grad_norm.item(), "lr": lr}
            print0(f"step {step:6d} | " + " ".join(f"{k} {v:.4f}" for k, v in scalars.items()) + f" | {dt:.1f}s")
            wandb.log(scalars, step=step)

        if master and step > start_step and step % args.save_every == 0:
            checkpoint.save(args.run, step, model, model_args=model_args, config=config, ema=ema, optim={"agent": optimizer})

    if master:
        path = checkpoint.save(args.run, args.steps, model, model_args=model_args, config=config, ema=ema, optim={"agent": optimizer})
        print0(f"saved {path}")
        wandb.finish()
    compute_cleanup()


if __name__ == "__main__":
    main()
