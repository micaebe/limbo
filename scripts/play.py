"""
Play a trained world model: drop in a video, it primes on the first frames, then you drive.

Each keypress generates exactly one frame. The model never sees the video again after priming --
everything from then on is imagination, conditioned on the actions you supply. The KV
cache carries the context, so a step costs one short denoising loop rather than a whole rollout.

    python -m scripts.play runs/wm --device cuda
    python -m scripts.play runs/wm/ckpt_030000.pt --context 8 --nfe 16

Controls once a video is loaded: W/S forward-back, A/D strafe, arrows look, space jump, Enter to
hold still for one frame, R sprint forward, C sneak, J attack, K use, E inventory, 1-9 hotbar.
"""

import argparse
import base64
import json
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


import torch
from torchvision.io import encode_jpeg

from limbo import checkpoint
from limbo.engine import make_engine
from limbo.world_model import ACTION_COLUMNS, build_world_model

FPS = 10  # the fast-mc recordings' frame rate; dropped-in videos are resampled to it


def to_jpeg(image: torch.Tensor, quality: int = 88) -> str:
    data = (image.clamp(0, 1) * 255).to(torch.uint8).cpu()
    return "data:image/jpeg;base64," + base64.b64encode(encode_jpeg(data, quality=quality).numpy()).decode()


def decode_video(data: bytes, size: int) -> torch.Tensor:
    """All frames at the recordings' frame rate, centre-cropped square and resized: uint8 (t, 3, size, size)."""
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(data)
        f.flush()
        vf = f"fps={FPS},crop='min(iw,ih)':'min(iw,ih)',scale={size}:{size}:flags=area"
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, size, size, 3).permute(0, 3, 1, 2)


class Player:
    """The engine with a person in the loop: `prime` on real frames, then one `step` per keypress."""

    def __init__(self, wm, device: str, nfe: int = 16, context_noise: float = 0.0):
        self.wm, self.device, self.nfe, self.context_noise = wm, device, nfe, context_noise
        self.engine = make_engine(wm)
        self.lock = threading.Lock()
        self.history: list[str] = []
        self.num_primed = 0
        self.video: torch.Tensor | None = None

    def _action(self, action: dict) -> torch.Tensor:
        a = torch.tensor([[[float(action.get(c, 0)) for c in ACTION_COLUMNS]]], device=self.device)
        return self.wm.action_embed.embed(a)

    def _jpeg(self, latent: torch.Tensor) -> str:
        return to_jpeg(self.wm.decode(latent)[0, -1])

    @torch.no_grad()
    def prime(self, frames: torch.Tensor) -> dict:
        """Encode the real context frames and fill the KV cache from them."""
        with self.lock:
            latents = self.wm.encode(frames)
            steps = latents.shape[1]
            # a fresh engine: the head engine's prime extends whatever cache it already holds
            self.engine = make_engine(self.wm, context_level=1.0 - self.context_noise)
            # the actions behind a dropped-in video are unknown, and a zero action is not "unknown"
            # -- it means "stood still". The mask token is what the model reads for no information.
            self.engine.prime(latents, self.wm.action_embed.mask.expand(1, steps, -1, -1))
            self.num_primed = steps
            self.history = [self._jpeg(latents[:, i : i + 1]) for i in range(steps)]
            return {"frames": self.history, "index": steps - 1, "generated": 0}

    @torch.no_grad()
    def reconstruct(self, frames: torch.Tensor) -> dict:
        """Tokenizer only: encode and decode real frames, with no world model involved."""
        with self.lock:
            recon = self.wm.decode(self.wm.encode(frames))[0].clamp(0, 1)
        mse = (recon - frames[0]).pow(2).flatten(1).mean(1)
        return {"raw": [to_jpeg(f) for f in frames[0]], "recon": [to_jpeg(f) for f in recon],
                "psnr": (10 * torch.log10(1 / mse.clamp_min(1e-10))).tolist()}

    @torch.no_grad()
    def step(self, action: dict) -> dict:
        """Generate one frame conditioned on `action`."""
        with self.lock:
            if self.num_primed == 0:
                return {"error": "load a video first"}
            if self.engine.length >= self.wm.sin_t.shape[0]:
                return {"error": f"reached the {self.wm.sin_t.shape[0]}-frame limit of the time RoPE"}
            self.engine.context_level = 1.0 - self.context_noise
            latent = self.engine.step(self._action(action), self.nfe)
            self.history.append(self._jpeg(latent))
            return {"frame": self.history[-1], "index": len(self.history) - 1,
                    "generated": len(self.history) - self.num_primed}


PAGE = """<!doctype html><meta charset=utf-8><title>world model</title>
<style>
:root{--bg:#0f0f12;--fg:#e6e6ea;--dim:#8a8a96;--card:#17171c;--line:#2a2a33}
body{background:var(--bg);color:var(--fg);font:13px/1.5 ui-sans-serif,system-ui;margin:0;padding:16px}
header{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}
h2{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);margin:0 0 8px}
canvas{image-rendering:pixelated;border-radius:4px;display:block;background:#000}
.row{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-start}
button{background:#22222a;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:5px 10px;cursor:pointer}
button.on{background:#2f4f7f}
.meta{color:var(--dim)}
kbd{background:#22222a;border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:11px}
#strip{display:flex;gap:3px;overflow-x:auto;max-width:90vw;padding-bottom:4px}
#strip canvas{width:64px;height:64px;opacity:.6}
#strip canvas.gen{opacity:1;outline:1px solid #e0af68}
</style>
<header>
  <b>world model</b> <span class="meta" id="meta"></span>
  <label>video <input type="file" id="file" accept="video/*"></label>
  <button id="auto">auto-run</button>
  <label>nfe <input type="range" id="nfe" min="2" max="48" value="16"><span class="meta" id="nfeval">16</span></label>
  <label>context noise <input type="range" id="cnoise" min="0" max="0.5" step="0.01" value="0"><span class="meta" id="cnoiseval">0.00</span></label>
  <label>context frames <input type="range" id="ctx" min="1" max="64"><span class="meta" id="ctxval"></span></label>
  <button id="reprime">reset</button>
  <span class="meta" id="status">drop a video to prime</span>
</header>
<main>
  <div class="row">
    <div class="card"><h2>Imagined frame</h2><canvas id="c-main" width="384" height="384"></canvas></div>
    <div class="card"><h2>Controls</h2>
      <p class="meta"><kbd>W</kbd><kbd>S</kbd> forward / back &middot; <kbd>A</kbd><kbd>D</kbd> strafe<br>
      <kbd>&larr;</kbd><kbd>&rarr;</kbd> yaw &middot; <kbd>&uarr;</kbd><kbd>&darr;</kbd> pitch<br>
      <kbd>space</kbd> jump &middot; <kbd>enter</kbd> hold still<br>
      <kbd>R</kbd> sprint forward &middot; <kbd>C</kbd> sneak<br>
      <kbd>J</kbd> attack / break &middot; <kbd>K</kbd> use / place<br>
      <kbd>E</kbd> inventory &middot; <kbd>1</kbd>&ndash;<kbd>9</kbd> hotbar<br>
      each key generates <b>one</b> frame</p>
      <div id="act" class="meta"></div>
    </div>
  </div>
  <div class="card" style="margin-top:12px"><h2>History &mdash; primed frames dim, imagined frames bright</h2>
    <div id="strip"></div></div>
  <div class="card" style="margin-top:12px"><h2>Tokenizer &mdash; raw (as the model sees it) vs reconstruction, no world model</h2>
    <header><button id="tok">play tokenizer view</button><span class="meta" id="tokstat">load a video first</span></header>
    <div class="row"><canvas id="c-raw" width="256" height="256"></canvas><canvas id="c-rec" width="256" height="256"></canvas></div>
  </div>
</main>
<script>
const $ = id => document.getElementById(id);
let busy = false, autoTimer = null, ctxLen = 0, nFrames = 0;

function post(path, body){ return fetch(path,{method:'POST',body:JSON.stringify(body||{})}).then(r=>r.json()); }

function draw(id, url){ const c=$(id), x=c.getContext('2d'), i=new Image();
  i.onload=()=>{ x.imageSmoothingEnabled=false; x.drawImage(i,0,0,c.width,c.height); }; i.src=url; }

function pushStrip(url, generated){ const c=document.createElement('canvas');
  c.width=c.height=64; if(generated) c.className='gen';
  const x=c.getContext('2d'), i=new Image();
  i.onload=()=>{ x.imageSmoothingEnabled=false; x.drawImage(i,0,0,64,64); }; i.src=url;
  $('strip').appendChild(c); $('strip').scrollLeft = $('strip').scrollWidth; }

$('ctx').max = $('meta').dataset.maxlen - 1;
$('ctx').value = $('meta').dataset.context; $('ctxval').textContent = $('ctx').value;
$('cnoise').value = $('meta').dataset.noise; $('cnoiseval').textContent = (+$('cnoise').value).toFixed(2);

async function prime(){
  if(!nFrames) return;
  stopAuto(); $('strip').innerHTML=''; $('status').textContent='priming...';
  // the first frames in a row, as in training: the video is already at the recordings' frame rate
  const n=Math.min(Math.max(1, +$('ctx').value), nFrames);
  const out = await post('/prime', {indices:[...Array(n).keys()], context_noise:+$('cnoise').value});
  if(out.error){ $('status').textContent=out.error; return; }
  ctxLen = out.frames.length;
  out.frames.forEach(u=>pushStrip(u,false));
  draw('c-main', out.frames[out.frames.length-1]);
  $('status').textContent = `primed on ${ctxLen} frames -- now drive`;
}

$('file').onchange = async e => {
  const f=e.target.files[0]; if(!f) return;
  nFrames = (await fetch('/video', {method:'POST', body:await f.arrayBuffer()}).then(r=>r.json())).frames;
  $('ctx').max = Math.min(nFrames, $('meta').dataset.maxlen - 1); $('ctxval').textContent = $('ctx').value;
  await prime();
};
$('reprime').onclick = prime;
$('ctx').oninput = e => $('ctxval').textContent = e.target.value;
$('ctx').onchange = prime;

const ACTIONS = {
  KeyW:{key_w:1}, KeyS:{key_s:1}, KeyA:{key_a:1}, KeyD:{key_d:1},
  ArrowLeft:{mouse_dx:-10}, ArrowRight:{mouse_dx:10}, ArrowUp:{mouse_dy:-10}, ArrowDown:{mouse_dy:10},
  Space:{key_space:1}, Enter:{},
  KeyR:{key_w:1, key_ctrl:1}, KeyC:{key_shift:1}, KeyJ:{btn_left:1}, KeyK:{btn_right:1}, KeyE:{key_e:1},
  ...Object.fromEntries([1,2,3,4,5,6,7,8,9].map(n => [`Digit${n}`, {hotbar:n}])),
};

async function act(action){
  if(busy || !ctxLen) return; busy=true;
  $('act').textContent = JSON.stringify(action);
  try{
    const out = await post('/step', {action, nfe:+$('nfe').value, context_noise:+$('cnoise').value});
    if(out.error){ $('status').textContent=out.error; return; }
    draw('c-main', out.frame); pushStrip(out.frame, true);
    $('status').textContent = `${out.generated} imagined frames`;
  } finally { busy=false; }
}

addEventListener('keydown', e => { const a=ACTIONS[e.code]; if(a===undefined) return;
  e.preventDefault(); act(a); });

function stopAuto(){ if(autoTimer) clearInterval(autoTimer); autoTimer=null; $('auto').classList.remove('on'); }
$('auto').onclick = () => { if(autoTimer){ stopAuto(); return; }
  $('auto').classList.add('on');
  autoTimer = setInterval(()=>act({key_w:1}), 120); };
$('nfe').oninput = e => $('nfeval').textContent = e.target.value;
$('cnoise').oninput = e => $('cnoiseval').textContent = (+e.target.value).toFixed(2);

// tokenizer view: consecutive frames at the data's 10 fps, in chunks of the tokenizer's 8-frame window;
// the next chunk is reconstructed while the current one plays
const FPS = 10, CHUNK = 8;
let tokRun = 0;
function reconChunk(start){
  const indices = [...Array(CHUNK).keys()].map(k=>start+k).filter(i=>i<nFrames);
  return indices.length ? post('/recon', {indices}) : null; }
$('tok').onclick = async () => {
  if(tokRun){ tokRun=0; $('tok').classList.remove('on'); return; }
  if(!nFrames){ $('tokstat').textContent='load a video first'; return; }
  const run = tokRun = Date.now(); $('tok').classList.add('on');
  let start = 0, sum = 0, n = 0, next = reconChunk(0);
  while(tokRun === run){
    const out = await next; if(!out) break;
    const first = start; start += CHUNK; next = reconChunk(start);
    for(let i=0;i<out.raw.length && tokRun===run;i++){
      draw('c-raw', out.raw[i]); draw('c-rec', out.recon[i]); sum += out.psnr[i]; n++;
      $('tokstat').textContent = `t ${((first + i)/FPS).toFixed(1)}s | psnr ${out.psnr[i].toFixed(2)} | mean ${(sum/n).toFixed(2)} dB`;
      await new Promise(r=>setTimeout(r, 1000/FPS));
    }
  }
  tokRun = 0; $('tok').classList.remove('on');
};
</script>"""


def make_handler(player: Player, page: str, size: int):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, payload: dict):
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            body = page.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"] or 0))
            if self.path == "/video":
                # the browser only uploads the file: grabbing frames from a <video> element is unreliable
                player.video = decode_video(body, size)
                self._send({"frames": len(player.video), "fps": FPS})
                return
            payload = json.loads(body or b"{}")
            if self.path in ("/prime", "/recon"):
                if player.video is None:
                    self._send({"error": "load a video first"})
                    return
                frames = player.video[payload["indices"]][None].to(player.device).float() / 255.0
                player.context_noise = float(payload.get("context_noise", player.context_noise))
                self._send(player.prime(frames) if self.path == "/prime" else player.reconstruct(frames))
            elif self.path == "/step":
                player.nfe = int(payload.get("nfe", player.nfe))
                player.context_noise = float(payload.get("context_noise", player.context_noise))
                self._send(player.step(payload.get("action", {})))
            else:
                self._send({"error": "unknown route"})

        def log_message(self, fmt, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="world-model run directory or checkpoint .pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--context", type=int, default=0, help="frames to prime on (default: half the training window)")
    parser.add_argument("--nfe", type=int, default=16, help="Euler steps per generated frame")
    parser.add_argument("--context-noise", type=float, default=0.0,
                        help="noise mixed into every cached frame, primed and generated, as in training: signal level 1 - this")
    parser.add_argument("--ema", action="store_true", help="use the EMA weights")
    parser.add_argument("--decoder", default="", help="TAESD decoder weights to show frames with, e.g. from scripts.taesd_decoder_ft")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    ckpt = checkpoint.load(args.checkpoint)
    wm = build_world_model(ckpt["model_args"])
    checkpoint.load_weights(wm, ckpt, use_ema=args.ema)
    if args.decoder:
        # only the decoding changes: the encoder, and so every latent the world model sees, stays as trained
        wm.tokenizer.model.decoder.load_state_dict(torch.load(args.decoder, map_location="cpu", weights_only=True))
    wm = wm.to(args.device).eval().requires_grad_(False)
    step = ckpt["step"]
    context = args.context or max(2, ckpt["config"]["seq_len"] // 2)
    player = Player(wm, args.device, nfe=args.nfe, context_noise=args.context_noise)

    meta = (f"step {step} | {wm.tokenizer.latent_tokens or ''} tokens/frame"
            f" | {'EMA' if args.ema else 'live'} | {args.device}")
    page = PAGE.replace('id="meta"></span>',
                        f'id="meta" data-context="{context}" data-noise="{args.context_noise}" data-maxlen="{wm.sin_t.shape[0]}">{meta}</span>')
    print(f"{meta}\nserving on http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(player, page, ckpt["model_args"].get("height", 128))).serve_forever()


if __name__ == "__main__":
    main()
