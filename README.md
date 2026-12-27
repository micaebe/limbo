# limbo

Action-conditioned video world model in PyTorch, loosely following [Dreamer 4](https://arxiv.org/abs/2509.24527). Includes a causal MAE video tokenizer (or frozen TAESD), a flow-matching world model (diffusion forcing or MAR-style per-frame head), and a browser player (`scripts/play.py`) to drive rollouts with keyboard and mouse.

<p align="center">
  <img src="assets/explore.webp" width="49%" alt="Minecraft exploration rollout: real (left) vs imagined (right)"/>
  <img src="assets/craft.webp" width="49%" alt="Minecraft crafting rollout: real (left) vs imagined (right)"/>
</p>
<p align="center"><sub>Minecraft 128×128 rollouts at 10 fps — real (left) vs. imagined from 4 context frames under the recorded actions (right).</sub></p>

## Training stats (Minecraft, 1× RTX 5090)

| | Value |
|---|---|
| Model | `HeadWorldModel` — 12-layer causal backbone (`d=768`, 12 heads, `time_every=3`) + 8-layer per-frame head (**158M** params) |
| Tokenizer | Frozen `taef2` (`patch_size=2` → 64 tokens/frame) |
| Compute | **2h 08m** wall-clock on 1× RTX 5090 (~1,874 frames/s) |
| Schedule | 50k steps, 256 frames/step (**12.8M frames**; 16-frame clips + 64-frame clips every 4th step) |
| Eval (EMA, 12-frame rollout, 16 Euler steps) | 1-step PSNR **26.0 dB** (`34.0 dB` vs. tokenizer) · rollout PSNR **24.3 dB** (@1) / **21.6 dB** (mean) · LPIPS **0.180** (@1) / **0.295** (mean) · KID **6.91** (@1) / **8.23** (mean, tokenizer **5.28**) |
| Optional `taef2` decoder FT | 8k steps (~5 min on 1× 5090): tokenizer PSNR **26.1 → 31.6 dB**, LPIPS **0.092 → 0.041** |

## Usage

```bash
bash scripts/setup_box.sh && bash scripts/fetch_shards.sh   # data shards
python -m scripts.tok_train --data data/mcdoom --run runs/mae
python -m scripts.wm_train --data data/mcdoom --tokenizer mae --tokenizer-ckpt runs/mae --run runs/wm
python -m scripts.play runs/wm                              # drive in the browser
python -m pytest tests                                      # CPU smoke tests (~5s)
```

For the faster TAESD + per-frame head setup used above, skip `tok_train` and pass `--tokenizer taef2 --patch-size 2 --head-depth 8 --long-seq-len 64`. Every script documents its flags at the top (`python -m scripts.wm_train --help`).

## Notes

- **Differences from Dreamer 4:** plain x-prediction flow matching (16 Euler steps, no shortcut forcing); no imagination-based RL policy training yet (isolated agent tokens + policy/reward heads exist in `limbo/world_model.py`); optional `--head-depth` MAR-style denoising head, REPA/iREPA (`--repa`), REG (`--reg`), and multi-view/state robot support (`--stats`).
- **Multi-GPU:** `torchrun` support is wired up via manual gradient/buffer sync in `limbo/common.py`, but has only been tested on 1 GPU so far.
- **Checkpoints:** self-describing `.pt` files (`weights_only=True`) containing `model_args`, `config`, `step`, `model`, `ema`, and `optim`.

## Layout

```
limbo/
  world_model.py       diffusion-forcing space/time transformer, actions, state, agent heads
  head_world_model.py  causal backbone + per-frame denoising head (MAR-style)
  engine.py            KV-cached autoregressive frame sampler
  tokenizer.py         pixel, TAESD (taesd.py), and causal MAE tokenizers
  dataloader.py        tar-shard streaming video/action loader
  nn.py  losses.py     RoPE, GQA/isolated MHA, SwiGLU blocks, LPIPS/GAN/REPA losses
  idm.py  metrics.py   inverse dynamics model and DINOv2 KID
  common.py  checkpoint.py  latent_eval.py
scripts/
  tok_train.py  wm_train.py  idm_train.py  play.py
  data_stats.py  taesd_decoder_ft.py  setup_box.sh  fetch_shards.sh
```

## License

MIT. `limbo/taesd.py` is adapted from [madebyollin/taesd](https://github.com/madebyollin/taesd) (MIT).
