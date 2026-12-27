"""
Fine-tune a TAESD decoder on our frames with the encoder frozen, so the latents the world model trains on stay
exactly the same and only their decoding improves. MSE + LPIPS, plus a patch GAN: the TAESD decoders were trained
adversarially, and fine-tuning without one pulls them toward blur.

    python -m scripts.taesd_decoder_ft --run runs/taef2_dec_ft

Saves `decoder_<step>.pth` in the run dir, in TAESD's own format (`TAESD(decoder_path=...)` loads it); the
original weights in .cache/taesd are only read.
"""

import argparse
import itertools
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from limbo.common import get_lr, make_optimizer
from limbo.dataloader import batches, make_loader
from limbo.losses import PatchDiscriminator, PerceptualLoss, frozen, hinge_d_loss, hinge_g_loss, r1_penalty
from limbo.tokenizer import TAESDTokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", required=True)
parser.add_argument("--model", default="taef2")
parser.add_argument("--data", default="data/fastmc/wm")
parser.add_argument("--val-data", default="data/fastmc/eval/fresh")
parser.add_argument("--steps", type=int, default=8000)
parser.add_argument("--batch-size", type=int, default=8, help="clips per step")
parser.add_argument("--seq-len", type=int, default=4, help="frames per clip, decoded independently")
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--warmup", type=int, default=200)
parser.add_argument("--lpips", type=float, default=0.2)
parser.add_argument("--adv", type=float, default=0.05, help="patch GAN weight, 0 disables")
parser.add_argument("--adv-start", type=int, default=500, help="the discriminator trains from step 0, the decoder feels it from here")
parser.add_argument("--adv-warmup", type=int, default=500)
parser.add_argument("--disc-lr", type=float, default=1.5e-4)
parser.add_argument("--r1-gamma", type=float, default=0.005)
parser.add_argument("--r1-every", type=int, default=16)
parser.add_argument("--num-workers", type=int, default=8)
parser.add_argument("--eval-every", type=int, default=1000)
parser.add_argument("--eval-batches", type=int, default=8)
parser.add_argument("--save-every", type=int, default=2000)
parser.add_argument("--log-every", type=int, default=50)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
run = Path(args.run)
run.mkdir(parents=True, exist_ok=True)

tokenizer = TAESDTokenizer(args.model).to(device)
encoder, decoder = tokenizer.model.encoder.eval(), tokenizer.model.decoder.train().requires_grad_(True)
original = TAESDTokenizer(args.model).model.decoder.to(device).eval()  # the baseline every eval compares against
perceptual = PerceptualLoss().to(device)
disc = PatchDiscriminator().to(device) if args.adv else None
optimizer = make_optimizer(list(decoder.parameters()), lr=args.lr, weight_decay=0.0)
d_optimizer = make_optimizer(list(disc.parameters()), lr=args.disc_lr, weight_decay=0.0, betas=(0.5, 0.9)) if disc else None
autocast = torch.autocast(device, torch.bfloat16, enabled=device == "cuda")


@torch.no_grad()
def latents(frames):
    """(b, t, c, h, w) pixels in [0, 1] -> per-frame latents and the frames, flattened to (b t)."""
    x = frames.flatten(0, 1)
    with autocast:
        return encoder(x).float(), x


val_loader = make_loader(args.val_data, shuffle=False, seed=0, seq_len=args.seq_len, batch_size=args.batch_size, num_workers=0)
val = [latents(b["frames"].to(device).float() / 255.0) for b in itertools.islice(val_loader, args.eval_batches)]


@torch.no_grad()
def evaluate(step):
    scores = {}
    for name, dec in (("original", original), ("finetuned", decoder.eval())):
        mse, lp = [], []
        for z, x in val:
            with autocast:
                rec = dec(z).float().clamp(0, 1)
            mse.append((rec - x).pow(2).flatten(1).mean(1))
            lp.append(perceptual(rec[:, None] * 2 - 1, x[:, None] * 2 - 1))
        mse = torch.cat(mse)
        scores[name] = (float((10 * torch.log10(1 / mse.clamp_min(1e-10))).mean()), float(torch.stack(lp).mean()))
    decoder.train()
    (o_psnr, o_lp), (f_psnr, f_lp) = scores["original"], scores["finetuned"]
    print(f"eval {step:6d} | psnr {f_psnr:.2f} (original {o_psnr:.2f}) | lpips {f_lp:.4f} (original {o_lp:.4f})", flush=True)
    z, x = val[0]
    with autocast:
        grid = [x[:8], original(z[:8]).float().clamp(0, 1), decoder.eval()(z[:8]).float().clamp(0, 1)]
    decoder.train()
    save_image(torch.cat(grid), run / f"recon_{step:06d}.png", nrow=8, padding=2, pad_value=1)


train = batches(args.data, restart_every=1000, seed=0, seq_len=args.seq_len, batch_size=args.batch_size, num_workers=args.num_workers)
evaluate(0)
t0 = time.time()
for step in range(1, args.steps + 1):
    z, x = latents(next(train)["frames"].to(device, non_blocking=True).float() / 255.0)
    lr = get_lr(step, lr=args.lr, total=args.steps, warmup=args.warmup)
    for g in optimizer.param_groups:
        g["lr"] = lr

    with autocast:
        rec = decoder(z).float()
        mse = F.mse_loss(rec, x)
        lp = perceptual(rec[:, None] * 2 - 1, x[:, None] * 2 - 1)
        adv_weight = args.adv * min(1.0, max(0.0, (step - args.adv_start) / args.adv_warmup)) if disc else 0.0
        adv = torch.zeros((), device=device)
        if adv_weight:
            with frozen(disc):
                adv = hinge_g_loss(disc(rec.clamp(0, 1)[:, None] * 2 - 1))
        loss = mse + args.lpips * lp + adv_weight * adv
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
    optimizer.step()

    if disc is not None:
        real, fake = x[:, None] * 2 - 1, rec.detach().clamp(0, 1)[:, None] * 2 - 1
        with autocast:
            d_loss = hinge_d_loss(disc(real), disc(fake))
        if args.r1_gamma and step % args.r1_every == 0:
            d_loss = d_loss + 0.5 * args.r1_gamma * args.r1_every * r1_penalty(disc, real)
        d_optimizer.zero_grad(set_to_none=True)
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
        d_optimizer.step()

    if step % args.log_every == 0:
        dt, t0 = time.time() - t0, time.time()
        print(f"step {step:6d} | mse {mse.item():.5f} | lpips {lp.item():.4f} | adv {adv.item():.3f} (w {adv_weight:.3f})"
              + (f" | d {d_loss.item():.3f}" if disc else "") + f" | lr {lr:.2e} | {args.log_every / dt:.1f} it/s", flush=True)
    if step % args.eval_every == 0 or step == args.steps:
        evaluate(step)
    if step % args.save_every == 0 or step == args.steps:
        torch.save(decoder.state_dict(), run / f"decoder_{step:06d}.pth")
