"""
How much past does a context-encoded latent need to carry motion? The latent probes of tok_train
(limbo/latent_eval.py) on latents encoded in causal windows of each length, on tok_train's probe clips.

    python -m scripts.probe_window runs/p16_d12_s64x32_rms_n85c85_pow17_bs24_20k/ckpt_010000.pt --windows 1 2 4 8
"""

import argparse
import itertools

from limbo import latent_eval
from limbo.dataloader import make_loader
from limbo.tokenizer import build_tokenizer

parser = argparse.ArgumentParser()
parser.add_argument("ckpt")
parser.add_argument("--data", default="data/fastmc/eval/fresh")
parser.add_argument("--windows", type=int, nargs="+", default=[1, 2, 4, 8])
parser.add_argument("--seq-len", type=int, default=8, help="as tok_train, so the longest window is its clip encoding")
parser.add_argument("--clips", type=int, default=2048)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--device", default="cuda")
args = parser.parse_args()


class Windowed:
    """The probes read `encode` as the context latent; here it is the windowed one."""

    def __init__(self, tokenizer, window):
        self.encode_per_frame = tokenizer.encode_per_frame
        self.encode = lambda frames: tokenizer.encode_windowed(frames, window)


tokenizer = build_tokenizer("mae", args.ckpt).to(args.device)
loader = make_loader(args.data, seq_len=args.seq_len, batch_size=16, num_workers=2, shuffle_buffer=2000, seed=args.seed, state=True)
clips = list(itertools.islice(loader, args.clips // 16))
for window in args.windows:
    scores = latent_eval.probes(Windowed(tokenizer, window), clips, args.device, predictor_steps=0)
    print(f"window {window}: " + " ".join(f"{k} {v:.3f}" for k, v in scores.items() if k.startswith("probe_ctx/")), flush=True)
