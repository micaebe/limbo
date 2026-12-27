"""
Pretrain the world model on a frozen tokenizer: x-prediction flow matching with per-frame noise.

    python -m scripts.wm_train --data data/mcdoom --tokenizer mae --tokenizer-ckpt runs/mae/ckpt_030000.pt
    torchrun --standalone --nproc_per_node=8 -m scripts.wm_train --data data/mcdoom --tokenizer taef2
"""

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import torch
import wandb
from einops import rearrange

from limbo import checkpoint
from limbo.common import EMA, compute_cleanup, compute_init, get_lr, make_optimizer, print0, seed_everything, set_lr, sync_grads, sync_params
from limbo.dataloader import batches, make_loader
from limbo.engine import rollout
from limbo.idm import IDM
from limbo.losses import FeatureTarget, PerceptualLoss, spatial_norm
from limbo.metrics import FrameEmbedder, kid
from limbo.world_model import STATE_MODES, VIEW_MODES, build_world_model, signal_levels

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
# run
parser.add_argument("--run", default="runs/wm", help="run directory for checkpoints")
parser.add_argument("--resume", default="", help="checkpoint or run dir to continue from")
parser.add_argument("--init", default="", help="checkpoint or run dir whose weights and EMA start a new run: fresh steps, schedule and optimizer")
parser.add_argument("--wandb", default="limbo", help="wandb project, empty to disable")
parser.add_argument("--wandb-mode", default="online", choices=["online", "offline"], help="offline: log into the run dir, `wandb sync` later")
parser.add_argument("--device", default="")
parser.add_argument("--seed", type=int, default=42)
# data
parser.add_argument("--data", required=True, help="comma-separated shard sources, a :n suffix weights one")
parser.add_argument("--val-data", default="", help="defaults to --data, which makes eval a train-set probe")
parser.add_argument("--seq-len", type=int, default=16, help="shard clips are 20 frames, so at most 20")
parser.add_argument("--long-seq-len", type=int, default=0, help="occasional long batches of this length, as in Dreamer 4; 0 disables")
parser.add_argument("--long-batch-size", type=int, default=8, help="per rank, for the long batches")
parser.add_argument("--long-every", type=int, default=4, help="every n-th step is a long batch")
parser.add_argument("--clips-per-read", type=int, default=1, help="clips cut from each episode read, so short clips need fewer reads")
parser.add_argument("--long-clips-per-read", type=int, default=1, help="the same for the long batches")
parser.add_argument("--num-workers", type=int, default=10)
parser.add_argument("--shuffle-buffer", type=int, default=20000)
parser.add_argument("--loader-restart-every", type=int, default=2000, help="rebuild dataloader every n steps, 0 disables")
# model
parser.add_argument("--tokenizer", default="mae", choices=["pixel", "taesd", "taef1", "taef2", "taesana", "mae"])
parser.add_argument("--tokenizer-ckpt", default="", help="the mae tokenizer's checkpoint, or its run dir for the newest one")
parser.add_argument("--stats", default="", help="scripts/data_stats.py output: latent z-scoring, robot action columns and state")
parser.add_argument("--state-weight", type=float, default=0.25, help="the state's share of the loss, with a state in --stats")
parser.add_argument("--state-schedule", default="", help="per-clip shares of the state's noise modes, the rest independent, "
                    "e.g. tied:0.3,given:0.1,estimate:0.1; see stream_levels")
parser.add_argument("--view-schedule", default="", help="per-clip shares of the wrist view's noise modes, the rest "
                    "independent, e.g. tied:0.3,cross:0.2; with several views in --stats, see stream_levels")
parser.add_argument("--depth", type=int, default=12, help="the size dial: depth layers, 64 * depth wide, depth heads")
parser.add_argument("--dim", type=int, default=0, help="overrides the width --depth implies, with heads of 64 channels; 0 keeps 64 * depth")
parser.add_argument("--kv-heads", type=int, default=0, help="key/value heads shared by the query heads (GQA), 0: one per query head")
parser.add_argument("--patch-size", type=int, default=0, help="0 picks 1 for a slot latent and 2 for a grid")
parser.add_argument("--encode-window", type=int, default=1, help="frames per causal tokenizer pass, so latents carry motion; 1 encodes per frame")
parser.add_argument("--slot-group", type=int, default=1, help="consecutive slots merged into one token, e.g. 2: 64x32 -> 32x64")
parser.add_argument("--height", type=int, default=128)
parser.add_argument("--width", type=int, default=128)
parser.add_argument("--time-every", type=int, default=3)
parser.add_argument("--qk-norm", type=int, default=0)
parser.add_argument("--bottleneck", type=int, default=0, help="patch bottleneck width, 0 disables")
parser.add_argument("--input-norm", type=int, default=0, help="RMS-normalise the embedded noisy latents, so their scale does not vary with the signal level")
parser.add_argument("--mouse-max", type=int, default=15, help="whole units per frame; larger moves share the outer class")
parser.add_argument("--action-free", type=int, default=0, help="pretrain without actions: every frame gets the mask token")
parser.add_argument("--head-depth", type=int, default=0, help="blocks of a flow-matching head on a clean-context backbone (MAR-style), 0 = diffusion forcing")
# optimisation
parser.add_argument("--batch-size", type=int, default=32, help="per rank")
parser.add_argument("--steps", type=int, default=30000)
parser.add_argument("--lr", type=float, default=4e-4)
parser.add_argument("--weight-decay", type=float, default=1e-4)
parser.add_argument("--warmup", type=int, default=1000)
parser.add_argument("--lr-min", type=float, default=0.1, help="where the cosine ends, as a fraction of --lr")
parser.add_argument("--grad-clip", type=float, default=1.0)
parser.add_argument("--ema", type=float, default=0.9992)
parser.add_argument("--t-dist", default="uniform", choices=["uniform", "logit_normal"], help="signal level sampling")
parser.add_argument("--ln-m", type=float, default=0.0)
parser.add_argument("--ln-s", type=float, default=1.0)
parser.add_argument("--t-shift", type=float, default=1.0, help="SD3's resolution shift toward noise, 1 disables; see signal_levels")
parser.add_argument("--noise-blocks", type=float, default=0.0, help="share of clips with runs of near-blank frames, 0 disables; see noise_blocks")
parser.add_argument("--noise-block-level", type=float, default=0.2, help="their signal-level ceiling, before --t-shift")
parser.add_argument("--long-noise-block-max", type=int, default=8, help="blocks per long-batch clip, against 3 in the short ones")
parser.add_argument("--long-noise-block-len", type=int, default=10, help="frames per block in long batches, against 5 in the short ones")
parser.add_argument("--uniform-clips", type=float, default=0.0, help="share of clips with one signal level for all frames")
parser.add_argument("--clean-prefix", type=float, default=0.0, help="share of clips whose first 1 to seq_len // 2 frames are clean")
parser.add_argument("--clean-min", type=float, default=0.9, help="clean frames and states get signal levels in [this, 1]")
parser.add_argument("--repa", type=float, default=0.0, help="REPA loss weight (MiniDog/REPA use 0.5), 0 disables")
parser.add_argument("--repa-layer", type=int, default=4, help="the block whose output is aligned")
parser.add_argument("--repa-model", default="vit_small_patch16_dinov3.lvd1689m", help="the frozen timm ViT whose patch features are the target")
parser.add_argument("--repa-gamma", type=float, default=0.7, help="iREPA's share of the patch mean removed from the target")
parser.add_argument("--reg", type=float, default=0.0, help="REG: weight of a generated class token (REG/SR-DiT use 0.03), 0 disables")
parser.add_argument("--reg-model", default="vit_small_patch16_dinov3.lvd1689m", help="the frozen timm ViT whose class token REG generates")
parser.add_argument("--head-samples", type=int, default=2, help="head model: noise draws per frame sharing one backbone pass")
parser.add_argument("--context-min", type=float, default=0.8, help="head model: backbone inputs get signal levels in [this, 1]")
parser.add_argument("--compile", type=int, default=1)
parser.add_argument("--bf16", type=int, default=1)
# logging
parser.add_argument("--log-every", type=int, default=10)
parser.add_argument("--eval-every", type=int, default=1000)
parser.add_argument("--eval-batches", type=int, default=10)
parser.add_argument("--rollout-context", type=int, default=4, help="real frames before an eval rollout, 0 disables rollouts")
parser.add_argument("--rollout-nfe", type=int, default=16)
parser.add_argument("--show-rollouts", type=int, default=4, help="clips drawn to wandb at each eval (EMA weights)")
parser.add_argument("--idm-ckpt", default="", help="an IDM checkpoint or run dir: scores the rollouts' controllability")
parser.add_argument("--save-every", type=int, default=5000)

def main():
    args = parser.parse_args()
    config = vars(args)

    assert not (args.action_free and (args.idm_ckpt or args.head_depth)), "--action-free with an IDM or the head model"
    rank, world_size, device = compute_init(args.device)
    master = rank == 0
    seed_everything(args.seed + rank)

    dim = args.dim or 64 * args.depth
    # REPA's target lives outside the model: frozen, training only, never checkpointed
    repa_target = FeatureTarget(args.repa_model).to(device) if args.repa else None
    assert dim % 64 == 0, f"--dim {dim} is not a whole number of 64-channel heads"
    assert not args.head_depth or not (args.noise_blocks or args.uniform_clips or args.clean_prefix or args.repa or args.reg), \
        "diffusion-forcing options with --head-depth"
    schedule = lambda spec, modes: {m: float(s) for m, s in (p.split(":") for p in spec.split(",") if p)}
    state_schedule, view_schedule = schedule(args.state_schedule, STATE_MODES), schedule(args.view_schedule, VIEW_MODES)
    for name, s, modes in (("state", state_schedule, STATE_MODES), ("view", view_schedule, VIEW_MODES)):
        assert set(s) <= set(modes) and sum(s.values()) <= 1, f"--{name}-schedule {s}"
    data_stats = json.loads(Path(args.stats).read_text()) if args.stats else {}
    assert data_stats.get("tokenizer", args.tokenizer) == args.tokenizer, f"{args.stats} is for the {data_stats['tokenizer']} tokenizer"
    views = data_stats.get("views", ["video.mp4"])
    model_args = dict(
        # a run dir is pinned to its newest checkpoint now, so a reload later cannot drift to a newer one
        tokenizer=args.tokenizer, tokenizer_ckpt=str(checkpoint.latest(args.tokenizer_ckpt)) if args.tokenizer_ckpt else "",
        dim=dim, depth=args.depth, heads=dim // 64, kv_heads=args.kv_heads or None,
        patch_size=args.patch_size or (1 if args.tokenizer == "mae" else 2),
        height=args.height, width=args.width, time_every=args.time_every, qk_norm=bool(args.qk_norm),
        bottleneck=args.bottleneck or None, mouse_max=args.mouse_max, slot_group=args.slot_group,
        encode_window=args.encode_window,
        **(dict(repa_layer=args.repa_layer, repa_grid=repa_target.grid, repa_dim=repa_target.embed_dim) if args.repa else {}),
        **(dict(reg_model=args.reg_model) if args.reg else {}),
        **(dict(head_depth=args.head_depth) if args.head_depth else {}),
        **({k: data_stats[k] for k in ("latent_mean", "latent_std") if k in data_stats}),
        **(dict(action_ranges=data_stats["actions"]) if "actions" in data_stats else {}),
        **(dict(state_columns=data_stats["state"]) if "state" in data_stats else {}),
        **(dict(input_norm=True) if args.input_norm else {}),
        **(dict(views=len(views)) if len(views) > 1 else {}),
    )
    model = build_world_model(model_args).to(device)
    sync_params(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(params, lr=args.lr, weight_decay=args.weight_decay)
    ema = EMA(model, args.ema)
    print0(f"world model: {sum(p.numel() for p in params) / 1e6:.1f}M params on the {args.tokenizer} tokenizer")

    start_step = 0
    assert not (args.resume and args.init), "--resume continues a run, --init starts a new one"
    if args.init:
        ckpt = checkpoint.load(args.init, device)
        checkpoint.load_weights(model, ckpt)
        ema.load_state_dict(ckpt["ema"])
        print0(f"initialised from {args.init}")
    if args.resume:
        ckpt = checkpoint.load(args.resume, device)
        checkpoint.load_weights(model, ckpt)
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optim"]["wm"])
        start_step = ckpt["step"]
        print0(f"resumed from step {start_step}")

    # compiling the method puts the world model, its loss and the frozen tokenizer's encode in one graph
    # static shapes: short and long batches each get their own graph rather than one dynamic one
    loss_fn = torch.compile(model.loss, dynamic=False) if args.compile else model.loss

    loader_args = dict(seq_len=args.seq_len, batch_size=args.batch_size, num_workers=args.num_workers, shuffle_buffer=args.shuffle_buffer,
                       action_cols=list(data_stats.get("actions", {})) or None, state_cols=list(data_stats.get("state", {})) or None,
                       views=tuple(views))
    train_batches = batches(args.data, start_step=start_step, restart_every=args.loader_restart_every, seed=args.seed,
                            clips_per_read=args.clips_per_read, **loader_args)
    if args.long_seq_len:
        # Dreamer 4 alternates many short batches with occasional long ones: the short ones are cheap, the long
        # ones teach long-range consistency. Its loader needs only a share of the workers
        long_batches = batches(args.data, start_step=start_step, restart_every=args.loader_restart_every, seed=args.seed + 1,
                               **(loader_args | dict(seq_len=args.long_seq_len, batch_size=args.long_batch_size,
                                                     num_workers=max(2, args.num_workers // args.long_every),
                                                     clips_per_read=args.long_clips_per_read)))
    val_batches, perceptual, embedder, idm = None, None, None, None
    # with long batches, eval clips are as long and as many as theirs, so rollouts have room even with --seq-len 1
    val_len, val_batch = (args.long_seq_len, args.long_batch_size) if args.long_seq_len else (args.seq_len, args.batch_size)
    if master:
        # shuffled over all shards with a fixed seed, so the clips come from every environment
        val_loader = make_loader(args.val_data or args.data, seed=args.seed, **(loader_args | dict(
            num_workers=0, epochs=1, fill_buffer=True, seq_len=val_len, batch_size=val_batch, distributed=False)))
        # held once and reused: a fixed set of clips makes the eval curve comparable across steps
        val_batches = list(itertools.islice(val_loader, args.eval_batches))
        perceptual = PerceptualLoss().to(device) if args.rollout_context else None
        embedder = FrameEmbedder().to(device) if args.rollout_context else None
        if args.idm_ckpt:
            assert args.rollout_context and val_len >= 8, "the IDM scores rollouts of at least 8 frames"
            assert len(views) == 1, "the IDM sees one view"
            idm_ckpt = checkpoint.load(args.idm_ckpt, device)
            idm_args = idm_ckpt["model_args"]
            assert all(idm_args[k] == model_args[k] for k in ("height", "width", "mouse_max")), \
                "the IDM must see the same frame size and action space"
            idm = IDM(**idm_args).to(device)
            checkpoint.load_weights(idm, idm_ckpt)
            idm.eval().requires_grad_(False)  # small and frozen: it stays on the device for the whole run
        wandb.init(project=args.wandb, name=os.path.basename(args.run), dir=args.run, config=config,
                   mode=args.wandb_mode if args.wandb else "disabled")


    drop = lambda actions: torch.full_like(actions, float("nan")) if args.action_free else actions

    def psnr(pred, target) -> float:
        mse = (pred.float() - target.float()).pow(2).flatten(2).mean(-1)
        return float((10 * torch.log10(1 / mse.clamp_min(1e-10))).mean())


    reference = {}  # DINOv2 features of the eval clips' real frames, which never change
    suffixes = [""] if len(views) == 1 else [f"/{Path(v).stem}" for v in views]
    # each view on its own, as the embedder and the REPA encoder square their input; REPA's target is normalised per view
    split = lambda x: rearrange(x, "b t c h (v w) -> (v b) t c h w", v=len(views))
    embed = lambda x: embedder(split(x)).unflatten(0, (len(views), -1))
    repa_features = lambda x: rearrange(spatial_norm(repa_target(split(x)), args.repa_gamma), "(v b) t p d -> b t (v p) d", v=len(views))

    def by_view(name: str, score, *frames) -> dict[str, float]:
        return {name + s: score(*parts) for s, *parts in zip(suffixes, *(f.chunk(len(views), -1) for f in frames))}

    @torch.no_grad()
    def evaluate(show: int = 0) -> tuple[dict[str, float], wandb.Image | None]:
        """One-shot denoising PSNR plus rollout PSNR, LPIPS, KID, and optional IDM scores on fixed val clips."""
        model.eval()
        totals, fake, opening, real, recon, image = {}, [], [], [], [], None
        with torch.random.fork_rng(devices=[device] if device.startswith("cuda") else []):
            torch.manual_seed(0)
            for i, batch in enumerate(val_batches):
                frames = batch["frames"].to(device).float() / 255.0
                actions = drop(batch["actions"].to(device))
                x1 = model.encode(frames)
                pred, target = model.one_pass(x1, actions, signal_levels(*x1.shape[:2], device))
                # the head model predicts each frame from the ones before, so it has no target for the first
                reconstructed = model.decode(x1)
                offset = frames.shape[1] - target.shape[1]
                predicted, ceiling, scored = model.decode(pred), reconstructed[:, offset:], frames[:, offset:]
                scores = {"latent_mse": float((pred.float() - target.float()).pow(2).mean())}
                scores |= by_view("psnr", psnr, predicted, scored) | by_view("tokenizer", psnr, ceiling, scored)
                scores |= by_view("vs_tokenizer", psnr, predicted, ceiling)
                if args.rollout_context:
                    c = args.rollout_context
                    state = batch["state"][:, :c].to(device) if "state" in batch else None
                    video = rollout(model, frames[:, :c], actions, nfe=args.rollout_nfe, state=state)
                    imagined, target = video[:, c:], frames[:, c:]
                    lpips = lambda a, b: float(perceptual(a * 2 - 1, b * 2 - 1))
                    first = lambda score: lambda a, b: score(a[:, :1], b[:, :1])
                    scores |= by_view("rollout_psnr", psnr, imagined, target) | by_view("rollout_psnr@1", first(psnr), imagined, target)
                    scores |= by_view("rollout_lpips", lpips, imagined, target) | by_view("rollout_lpips@1", first(lpips), imagined, target)
                    fake.append(embed(imagined))
                    if not args.head_depth:
                        opening.append(embed(rollout(model, frames[:, :0], actions[:, :1], nfe=args.rollout_nfe)))
                    if not reference:
                        real.append(embed(target))
                        recon.append(embed(reconstructed[:, c:]))
                    if show and i == 0:
                        clips = torch.stack([frames[:show], video[:show]], 1).clamp(0, 1)
                        grid = rearrange(clips, "s r t c h w -> (s r h) (t w) c").mul(255).byte().cpu().numpy()
                        image = wandb.Image(grid, caption=f"real above imagined; the first {c} frames are context")
                    if idm is not None:
                        # transition c - 1 leads into the first imagined frame
                        scores["idm_logp"] = float(idm.score(video, actions)[:, c - 1 :].sum(-1).mean())
                        scores["idm_logp_ceiling"] = float(idm.score(reconstructed, actions)[:, c - 1 :].sum(-1).mean())
                for k, v in scores.items():
                    totals[k] = totals.get(k, 0.0) + v / len(val_batches)
        if args.rollout_context:
            if not reference:
                reference["real"] = torch.cat(real, 1).flatten(1, 2)
                reference["kid_tokenizer"] = [kid(r, ref) for r, ref in zip(torch.cat(recon, 1).flatten(1, 2), reference["real"])]
            for i, (s, f, ref, ceiling) in enumerate(zip(suffixes, torch.cat(fake, 1), reference["real"], reference["kid_tokenizer"])):
                totals |= {"rollout_kid" + s: kid(f.flatten(0, 1), ref), "rollout_kid@1" + s: kid(f[:, 0], ref), "kid_tokenizer" + s: ceiling}
                if opening:
                    totals["first_frame_kid" + s] = kid(torch.cat(opening, 1)[i, :, 0], ref)
        model.train()
        return totals, image


    autocast = torch.autocast(device.split(":")[0], torch.bfloat16, enabled=bool(args.bf16))
    t0, seen = time.time(), 0
    # the unweighted loss binned by signal level, summed between log steps
    t_bins = 5
    bin_loss, bin_count = torch.zeros(t_bins, device=device), torch.zeros(t_bins, device=device)
    for step in range(start_step, args.steps):
        long = args.long_seq_len and step % args.long_every == args.long_every - 1
        batch = next(long_batches if long else train_batches)
        frames = batch["frames"].to(device, non_blocking=True).float() / 255.0
        seen += frames.shape[0] * frames.shape[1]
        actions = drop(batch["actions"].to(device, non_blocking=True))
        state = batch["state"].to(device, non_blocking=True) if "state" in batch else None

        lr = get_lr(step, lr=args.lr, total=args.steps, warmup=args.warmup, min_fraction=args.lr_min)
        set_lr(optimizer, lr)
        with autocast:
            target = repa_features(frames) if args.repa else None
            if args.head_depth:
                mode_args = dict(context_min=args.context_min, head_samples=args.head_samples)
            else:
                mode_args = dict(noise_blocks=args.noise_blocks, noise_block_level=args.noise_block_level,
                                 **(dict(noise_block_max=args.long_noise_block_max, noise_block_len=args.long_noise_block_len) if long else {}),
                                 uniform_clips=args.uniform_clips, clean_prefix=args.clean_prefix, clean_min=args.clean_min,
                                 view_schedule=view_schedule, state_schedule=state_schedule,
                                 repa_target=target, repa_weight=args.repa, reg_weight=args.reg,
                                 **(dict(state=state, state_weight=args.state_weight) if state is not None else {}))
            loss, _, stats = loss_fn(frames, actions, t_dist=args.t_dist, ln_m=args.ln_m, ln_s=args.ln_s, t_shift=args.t_shift, **mode_args)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        sync_grads(params)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        optimizer.step()
        ema.update(model)
        if master:
            bins = (stats["t"].flatten() * t_bins).long().clamp(max=t_bins - 1)
            bin_loss.index_add_(0, bins, stats["frame_loss"].flatten())
            bin_count.index_add_(0, bins, torch.ones_like(stats["frame_loss"].flatten()))

        if master and step % args.log_every == 0:
            dt, t0 = time.time() - t0, time.time()
            frames_per_s, seen = seen * world_size / dt if step > start_step else 0.0, 0
            print0(f"step {step:6d} | loss {loss.item():.4f} | grad_norm {grad_norm.item():.3f} | lr {lr:.2e} | {frames_per_s:.0f} frames/s")
            by_t = {f"loss_by_t/{i / t_bins:.1f}-{(i + 1) / t_bins:.1f}": v / n
                    for i, (v, n) in enumerate(zip(bin_loss.tolist(), bin_count.tolist())) if n}
            bin_loss.zero_()
            bin_count.zero_()
            by_t |= {f"{k}_loss": stats[k].item() for k in ("repa", "reg", "state") if k in stats}
            if len(views) > 1:
                by_t |= {"frame_loss" + s: v for s, v in zip(suffixes, stats["frame_loss"].mean((0, 1)).tolist())}
            wandb.log({"loss": loss.item(), "grad_norm": grad_norm.item(), "lr": lr, "frames_per_s": frames_per_s} | by_t, step=step)

        if master and args.eval_every and step % args.eval_every == 0:
            scores, _ = evaluate()
            with ema.applied(model):
                ema_scores, image = evaluate(show=args.show_rollouts)
            logs = {"eval_ema/rollouts": image} if image is not None else {}
            for name, s in (("eval", scores), ("eval_ema", ema_scores)):
                print0(f"{name} {step:6d} | " + " ".join(f"{k} {v:.4g}" for k, v in s.items()))
                logs |= {f"{name}/{k}": v for k, v in s.items()}
            wandb.log(logs, step=step)

        if master and step > start_step and step % args.save_every == 0:
            checkpoint.save(args.run, step, model, model_args=model_args, config=config, ema=ema, optim={"wm": optimizer})

    if master:
        path = checkpoint.save(args.run, args.steps, model, model_args=model_args, config=config, ema=ema, optim={"wm": optimizer})
        print0(f"saved {path}")
        wandb.finish()
    compute_cleanup()


if __name__ == "__main__":
    main()
