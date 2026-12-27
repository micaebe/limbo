"""
Train the MAE tokenizer: masked autoencoding with MSE + LPIPS, optionally a patch GAN and a pretrained-feature target.

    python -m scripts.tok_train --data data/mcdoom
    torchrun --standalone --nproc_per_node=8 -m scripts.tok_train --data data/mcdoom
"""

import argparse
import itertools
import os
import time

import torch
import torch.distributed as dist
import wandb
from torchvision.utils import save_image

from limbo import checkpoint, latent_eval
from limbo.common import compute_cleanup, compute_init, get_lr, make_optimizer, print0, seed_everything, set_lr, sync_buffers, sync_grads, sync_params
from limbo.dataloader import batches, make_loader
from limbo.losses import PerceptualLoss
from limbo.tokenizer import MAETokenizer

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
# run
parser.add_argument("--run", default="runs/mae", help="run directory for checkpoints and panels")
parser.add_argument("--resume", default="", help="checkpoint or run dir to continue from")
parser.add_argument("--wandb", default="limbo", help="wandb project, empty to disable")
parser.add_argument("--wandb-mode", default="online", choices=["online", "offline"], help="offline: log into the run dir, `wandb sync` later")
parser.add_argument("--device", default="")
parser.add_argument("--seed", type=int, default=42)
# data
parser.add_argument("--data", required=True, help="comma-separated shard sources, a :n suffix weights one")
parser.add_argument("--val-data", default="", help="defaults to --data, which makes eval a train-set probe")
parser.add_argument("--probe-data", default="", help="fast-mc shards for the latent probes (limbo/latent_eval.py), '' disables")
parser.add_argument("--probe-clips", type=int, default=2048, help="clips held for the probes; half the recordings fit, half score")
parser.add_argument("--probe-steps", type=int, default=500, help="training steps of the latent predictor, 0 disables it")
parser.add_argument("--seq-len", type=int, default=8)
parser.add_argument("--num-workers", type=int, default=12)
parser.add_argument("--shuffle-buffer", type=int, default=20000)
parser.add_argument("--loader-restart-every", type=int, default=2000, help="rebuild dataloader every n steps, 0 disables")
# model
parser.add_argument("--height", type=int, default=128)
parser.add_argument("--width", type=int, default=128)
parser.add_argument("--dim", type=int, default=384)
parser.add_argument("--heads", type=int, default=6)
parser.add_argument("--depth", type=int, default=10)
parser.add_argument("--patch-size", type=int, default=8)
parser.add_argument("--enc-patch-size", type=int, default=0, help="encoder input patches, 0: same as --patch-size (the decoder's)")
parser.add_argument("--num-slots", type=int, default=64)
parser.add_argument("--latent-dim", type=int, default=32)
parser.add_argument("--latent-layout", default="seq", choices=["set", "seq"], help="slots positionally neutral, or at RoPE positions")
parser.add_argument("--latent-noise", type=float, default=0.85, help="max noise level in the latent the decoder sees, 0 disables; needs --adv 0")
parser.add_argument("--latent-noise-clean", type=float, default=0.85, help="fraction of clips kept clean under --latent-noise")
parser.add_argument("--lpips-noise", type=float, default=0.1, help="under --latent-noise, LPIPS fades out linearly up to this noise level")
parser.add_argument("--latent-noise-weight-power", type=float, default=2.0, help="under --latent-noise, MSE weight (1 - tau) ** power, the signal share left; 0: the linear ramp 0.9 (1 - tau) + 0.1")
parser.add_argument("--latent-norm", default="rms", choices=["tanh", "rms"], help="rms: each slot at RMS 1 (soft-clamped at ±3), so noise cannot be beaten by scale")
parser.add_argument("--attn-mask", type=int, default=0, help="1: encoder patches never read the latent, decoder latent never reads the patches")
# losses
parser.add_argument("--lpips", type=float, default=0.2)
parser.add_argument("--adv", type=float, default=0.0, help="patch GAN weight, 0 disables")
parser.add_argument("--adv-start", type=int, default=1000)
parser.add_argument("--adv-warmup", type=int, default=600)
parser.add_argument("--r1-gamma", type=float, default=0.005)
parser.add_argument("--r1-every", type=int, default=16)
parser.add_argument("--feat", type=float, default=0.0, help="pretrained feature target weight, 0 disables")
parser.add_argument("--feat-model", default="vit_small_patch16_dinov3.lvd1689m", help="any timm ViT")
parser.add_argument("--feat-layers", type=int, default=1, help="blocks in the head that predicts the features")
parser.add_argument("--feat-ffn", type=int, default=1, help="0: attention-only head, the features near-linear in the latent")
parser.add_argument("--normalize-losses", type=int, default=1)
parser.add_argument("--loss-norm-min", type=float, default=0.005)
# optimisation
parser.add_argument("--batch-size", type=int, default=16, help="per rank")
parser.add_argument("--steps", type=int, default=25000)
parser.add_argument("--lr", type=float, default=5e-4)
parser.add_argument("--disc-lr", type=float, default=1.5e-4)
parser.add_argument("--weight-decay", type=float, default=1e-4)
parser.add_argument("--warmup", type=int, default=1000)
parser.add_argument("--min-lr-fraction", type=float, default=0.05, help="the cosine decays to this fraction of --lr")
parser.add_argument("--grad-clip", type=float, default=5.0, help="the RMS-normalised loss holds the grad norm near 5")
parser.add_argument("--compile", type=int, default=1)
parser.add_argument("--bf16", type=int, default=1)
# logging
parser.add_argument("--log-every", type=int, default=10)
parser.add_argument("--eval-every", type=int, default=1000)
parser.add_argument("--eval-batches", type=int, default=8)
parser.add_argument("--eval-noise", default="0.1,0.2,0.3,0.5", help="noise levels for the decoder robustness curve, '' disables")
parser.add_argument("--save-every", type=int, default=5000)

def main():
    args = parser.parse_args()
    config = vars(args)

    rank, world_size, device = compute_init(args.device)
    master = rank == 0
    seed_everything(args.seed + rank)

    model_args = dict(
        height=args.height, width=args.width, dim=args.dim, heads=args.heads, depth=args.depth,
        patch_size=args.patch_size, enc_patch_size=args.enc_patch_size, num_slots=args.num_slots, latent_dim=args.latent_dim,
        latent_layout=args.latent_layout, attn_mask=bool(args.attn_mask), latent_noise=args.latent_noise,
        latent_noise_clean=args.latent_noise_clean, lpips_noise=args.lpips_noise, latent_noise_weight_power=args.latent_noise_weight_power,
        latent_norm=args.latent_norm,
        lpips_weight=args.lpips, adv_weight=args.adv, adv_start=args.adv_start, adv_warmup=args.adv_warmup,
        r1_gamma=args.r1_gamma, r1_every=args.r1_every, feat_weight=args.feat, feat_model=args.feat_model,
        feat_layers=args.feat_layers, feat_ffn=bool(args.feat_ffn),
        normalize_losses=bool(args.normalize_losses), loss_norm_min=args.loss_norm_min,
    )
    model = MAETokenizer(**model_args).to(device)
    sync_params(model)

    # the discriminator is an adversary, not part of the model being fit, so it gets its own optimizer
    disc_params = list(model.disc.parameters()) if model.disc is not None else []
    disc_ids = {id(p) for p in disc_params}
    gen_params = [p for p in model.parameters() if p.requires_grad and id(p) not in disc_ids]
    optimizer = make_optimizer(gen_params, lr=args.lr, weight_decay=args.weight_decay)
    d_optimizer = make_optimizer(disc_params, lr=args.disc_lr, weight_decay=0.0, betas=(0.5, 0.9)) if disc_params else None
    optim = {"gen": optimizer} | ({"disc": d_optimizer} if d_optimizer else {})
    print0(f"tokenizer: {sum(p.numel() for p in gen_params) / 1e6:.1f}M params, {model.encoder.num_patches} patches -> {args.num_slots}x{args.latent_dim} latent")

    start_step = 0
    if args.resume:
        ckpt = checkpoint.load(args.resume, device)
        checkpoint.load_weights(model, ckpt)
        for name, opt in optim.items():
            opt.load_state_dict(ckpt["optim"][name])
        start_step = ckpt["step"]
        print0(f"resumed from step {start_step}")

    if args.compile:
        # the GAN and R1 terms need double backward, so only the encoder and decoder are compiled
        model.encoder.forward = torch.compile(model.encoder.forward)
        model.decoder.forward = torch.compile(model.decoder.forward)

    loader_args = dict(seq_len=args.seq_len, batch_size=args.batch_size, num_workers=args.num_workers, shuffle_buffer=args.shuffle_buffer)
    train_batches = batches(args.data, start_step=start_step, restart_every=args.loader_restart_every, seed=args.seed, **loader_args)
    val_batches = None
    perceptual = None
    if master:
        os.makedirs(args.run, exist_ok=True)
        val_loader = make_loader(args.val_data or args.data, shuffle=False, seed=args.seed,
                                 **(loader_args | dict(num_workers=0, distributed=False)))
        val_batches = [b["frames"] for b in itertools.islice(val_loader, args.eval_batches)]
        probe_clips = []
        if args.probe_data:
            probe_loader = make_loader(args.probe_data, seq_len=args.seq_len, batch_size=16, num_workers=2, shuffle_buffer=2000,
                                       seed=args.seed, state=True, distributed=False)
            probe_clips = list(itertools.islice(probe_loader, args.probe_clips // 16))
        perceptual = model.perceptual or PerceptualLoss().to(device)
        wandb.init(project=args.wandb, name=os.path.basename(args.run), dir=args.run, config=config,
                   mode=args.wandb_mode if args.wandb else "disabled")


    eval_noise = [float(tau) for tau in args.eval_noise.split(",") if tau]

    @torch.no_grad()
    def evaluate(step: int) -> dict[str, float]:
        """Clean and noised-latent reconstruction PSNR/LPIPS plus optional latent probes."""
        model.eval()
        totals: dict[str, float] = {}
        psnr = lambda rec, frames: (10 * torch.log10(1 / (rec - frames).pow(2).flatten(2).mean(-1).clamp_min(1e-10))).mean()
        for i, frames in enumerate(val_batches):
            frames = frames.to(device).float() / 255.0
            z = model.encode(frames)
            rec = model.decode(z)
            scores = {
                "psnr": psnr(rec, frames),
                "lpips": perceptual(rec * 2 - 1, frames * 2 - 1),
                "z_abs_mean": z.abs().mean(),
                "z_saturated": (z.abs() > 0.98).float().mean(),
                "z_abs_max": z.abs().amax(),
            }
            eps = torch.randn(z.shape, generator=torch.Generator().manual_seed(i)).to(z)
            for tau in eval_noise:
                noisy = model.decode((1 - tau) * z + tau * eps)
                scores |= {f"psnr@{tau}": psnr(noisy, frames), f"lpips@{tau}": perceptual(noisy * 2 - 1, frames * 2 - 1)}
            scores |= latent_eval.context(model, frames)
            for k, v in scores.items():
                totals[k] = totals.get(k, 0.0) + float(v) / len(val_batches)
            if i == 0:  # per clip, rows over time: target, reconstruction, per frame (as the world model sees it), noise 0.3
                pick = torch.linspace(0, len(frames) - 1, min(4, len(frames))).long()
                rows = [frames[pick], rec[pick], model.decode_per_frame(model.encode_per_frame(frames[pick])),
                        model.decode(0.7 * z[pick] + 0.3 * eps[pick])]
                path = os.path.join(args.run, f"recon_{step:06d}.png")
                save_image(torch.stack(rows, 1).flatten(0, 2), path, nrow=frames.shape[1])
                wandb.log({"eval/recon": wandb.Image(path, caption="per clip: target, reconstruction, per frame, noise 0.3")}, step=step)
        if probe_clips:
            totals |= latent_eval.probes(model, probe_clips, device, args.probe_steps)
        model.train()
        return totals


    autocast = torch.autocast(device.split(":")[0], torch.bfloat16, enabled=bool(args.bf16))
    t0 = time.time()
    for step, batch in zip(range(start_step, args.steps), train_batches):
        frames = batch["frames"].to(device, non_blocking=True).float() / 255.0

        lr = get_lr(step, lr=args.lr, total=args.steps, warmup=args.warmup, min_fraction=args.min_lr_fraction)
        set_lr(optimizer, lr)
        with autocast:
            loss, metrics, (real, fake) = model.loss_gen(frames, step)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        sync_grads(gen_params)
        grad_norm = torch.nn.utils.clip_grad_norm_(gen_params, args.grad_clip)
        optimizer.step()
        if dist.is_initialized() and model.loss_norm is not None:
            dist.all_reduce(model.loss_norm.mean_sq, op=dist.ReduceOp.AVG)

        if d_optimizer is not None and step >= model.adv_start:
            with autocast:
                d_loss, d_metrics = model.loss_disc(real, fake, step)
            d_optimizer.zero_grad(set_to_none=True)
            d_loss.backward()
            sync_grads(disc_params)
            torch.nn.utils.clip_grad_norm_(disc_params, args.grad_clip)
            d_optimizer.step()
            sync_buffers(model.disc)
            metrics |= d_metrics

        if master and step % args.log_every == 0:
            dt, t0 = time.time() - t0, time.time()
            frames_per_s = args.log_every * args.batch_size * args.seq_len * world_size / dt if step > start_step else 0.0
            scalars = {k: float(v) for k, v in metrics.items()} | {"loss": loss.item(), "grad_norm": grad_norm.item(), "lr": lr}
            print0(f"step {step:6d} | " + " ".join(f"{k} {v:.4f}" for k, v in scalars.items()) + f" | {frames_per_s:.0f} frames/s")
            wandb.log(scalars | {"frames_per_s": frames_per_s}, step=step)

        if master and args.eval_every and step % args.eval_every == 0:
            scores = evaluate(step)
            print0(f"eval {step:6d} | " + " ".join(f"{k} {v:.4f}" for k, v in scores.items()))
            wandb.log({f"eval/{k}": v for k, v in scores.items()}, step=step)

        if master and step > start_step and step % args.save_every == 0:
            checkpoint.save(args.run, step, model, model_args=model_args, config=config, optim=optim)

    if master:
        path = checkpoint.save(args.run, args.steps, model, model_args=model_args, config=config, optim=optim)
        print0(f"saved {path}")
        wandb.finish()
    compute_cleanup()


if __name__ == "__main__":
    main()
