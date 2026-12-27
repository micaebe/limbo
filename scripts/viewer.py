"""Viewer for a trained MAE tokenizer: scrub a video or run the webcam live, and inspect the latents."""

import argparse
import base64
import json
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch
import torch.nn.functional as F
from torchvision.io import decode_jpeg, encode_jpeg

from limbo import checkpoint
from limbo.tokenizer import build_tokenizer

MAX_POINTS = 3000
PCA_COMPONENTS = 4  # -> the 6 distinct component pairs drawn as small multiples
MAX_COLUMNS = 400


def load_tokenizer(source: str, device: str):
    ckpt_path = checkpoint.latest(source)
    config = torch.load(ckpt_path, map_location="cpu", weights_only=True)["config"]
    return build_tokenizer("mae", str(ckpt_path)).to(device), config, ckpt_path


def to_jpeg(image: torch.Tensor, quality: int = 82) -> str:
    data = (image.clamp(0, 1) * 255).to(torch.uint8).cpu()
    return "data:image/jpeg;base64," + base64.b64encode(encode_jpeg(data, quality=quality).numpy()).decode()


def from_jpeg(data_url: str) -> torch.Tensor:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return decode_jpeg(torch.frombuffer(bytearray(raw), dtype=torch.uint8))


def square_resize(image: torch.Tensor, size: int) -> torch.Tensor:
    _, h, w = image.shape
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    crop = image[:, top : top + side, left : left + side]
    return F.interpolate(crop[None].float() / 255.0, size=(size, size), mode="area")[0]


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = (pred - target).pow(2).mean().clamp(min=1e-10)
    return float(10 * torch.log10(1.0 / mse))


def subsample(values: list, limit: int) -> list:
    if len(values) <= limit:
        return values
    stride = len(values) / limit
    return [values[int(i * stride)] for i in range(limit)]


class Viewer:
    def __init__(self, tokenizer, device: str, window: int):
        self.tokenizer = tokenizer
        self.device = device
        self.window = window
        self.lock = threading.Lock()
        self.live = deque(maxlen=window)
        self.reset_scan()

    def reset_scan(self):
        self.pending: list[torch.Tensor] = []
        self.results: list[dict] = []
        self.latents: list[torch.Tensor] = []

    @torch.no_grad()
    def _run(self, clip: torch.Tensor) -> tuple[list[dict], torch.Tensor]:
        z = self.tokenizer.encode(clip)
        rec = self.tokenizer.decode(z)
        frames = [
            {
                "original": to_jpeg(clip[0, t]),
                "recon": to_jpeg(rec[0, t]),
                "metrics": {"psnr": psnr(rec[0, t], clip[0, t])},
                "latents": slot_stats(z[0, t]),
            }
            for t in range(clip.shape[1])
        ]
        return frames, z[0].cpu()

    def step_live(self, frame: torch.Tensor) -> dict:
        with self.lock:
            self.live.append(frame)
            clip = torch.stack(list(self.live))[None].to(self.device)
            frames, _ = self._run(clip)
        result = frames[-1]
        result["frames"] = clip.shape[1]
        return result

    def scan_start(self):
        with self.lock:
            self.reset_scan()
            self.live.clear()

    def scan_add(self, frame: torch.Tensor) -> int:
        with self.lock:
            self.pending.append(frame)
            if len(self.pending) == self.window:
                self._flush()
            return len(self.results) + len(self.pending)

    def scan_finish(self) -> int:
        with self.lock:
            if self.pending:
                self._flush()
            return len(self.results)

    def _flush(self):
        clip = torch.stack(self.pending)[None].to(self.device)
        frames, z = self._run(clip)
        self.results.extend(frames)
        self.latents.extend(list(z))
        self.pending.clear()

    def frame(self, index: int) -> dict:
        with self.lock:
            index = max(0, min(index, len(self.results) - 1))
            result = dict(self.results[index])
        result["index"] = index
        result["total"] = len(self.results)
        return result

    def summary(self) -> dict:
        with self.lock:
            if not self.latents:
                return {"total": 0}
            z = torch.stack(self.latents).float()

        n, slots, dim = z.shape
        flat = z.reshape(-1, dim)
        centred = flat - flat.mean(0, keepdim=True)
        u, sv, _ = torch.linalg.svd(centred, full_matrices=False)
        comps = min(PCA_COMPONENTS, sv.numel())
        coords = (u[:, :comps] * sv[:comps]).tolist()
        slot_index = [i % slots for i in range(n * slots)]
        time_index = [i // slots for i in range(n * slots)]
        order = list(range(n * slots))
        keep = subsample(order, MAX_POINTS)

        var = sv.pow(2)
        explained = var / var.sum().clamp(min=1e-8)
        # participation ratio: how many directions actually carry the latent, which is the number to
        # compare against latent_dim when deciding whether the bottleneck is the binding constraint
        effective_rank = float(var.sum().pow(2) / var.pow(2).sum().clamp(min=1e-12))

        # relative latent movement per frame -- this is what the world model has to predict, and
        # cuts show up as spikes
        if n > 1:
            step = (z[1:] - z[:-1]).flatten(1).norm(dim=1)
            velocity = (step / z[1:].flatten(1).norm(dim=1).clamp(min=1e-8)).tolist()
        else:
            velocity = []

        # are the slots carrying different things, or duplicating each other? correlation between
        # each pair of slot trajectories over the whole clip
        traj = z.permute(1, 0, 2).reshape(slots, -1)
        traj = traj - traj.mean(dim=1, keepdim=True)
        unit = traj / traj.norm(dim=1, keepdim=True).clamp(min=1e-8)

        norms = z.norm(dim=2)
        columns = subsample(list(range(n)), MAX_COLUMNS)
        return {
            "total": n,
            "slots": slots,
            "dim": dim,
            "components": comps,
            "pca": [coords[i] for i in keep],
            "pca_slot": [slot_index[i] for i in keep],
            "pca_time": [time_index[i] / max(n - 1, 1) for i in keep],
            "explained": explained[:8].tolist(),
            "cumulative": explained.cumsum(0)[:8].tolist(),
            "effective_rank": effective_rank,
            "velocity": subsample(velocity, MAX_COLUMNS),
            "slot_similarity": (unit @ unit.T).tolist(),
            "slot_norms": [norms[i].tolist() for i in columns],
            "dim_std": flat.std(0).tolist(),
            "abs_mean": float(z.abs().mean()),
            "saturated": float((z.abs() > 0.99).float().mean()),
            "per_frame_abs": subsample(z.abs().mean(dim=(1, 2)).tolist(), MAX_COLUMNS),
        }


def slot_stats(z: torch.Tensor) -> dict:
    z = z.float()
    return {
        "grid": z.cpu().flatten().tolist(),
        "slots": z.shape[0],
        "dim": z.shape[1],
        "abs_mean": float(z.abs().mean()),
        "saturated": float((z.abs() > 0.99).float().mean()),
    }


def make_handler(viewer: Viewer, page: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, body: bytes, content_type: str):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload):
            self._send(json.dumps(payload).encode(), "application/json")

        def do_GET(self):
            route = urlparse(self.path)
            if route.path in ("/", "/index.html"):
                return self._send(page.encode(), "text/html; charset=utf-8")
            if route.path == "/seek":
                index = int(parse_qs(route.query).get("i", ["0"])[0])
                return self._json(viewer.frame(index))
            if route.path == "/summary":
                return self._json(viewer.summary())
            self.send_error(404)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            payload = json.loads(body) if body else {}

            if self.path == "/live":
                frame = square_resize(from_jpeg(payload["image"]), viewer.tokenizer.height)
                return self._json(viewer.step_live(frame))
            if self.path == "/scan/start":
                viewer.scan_start()
                return self._json({"ok": True})
            if self.path == "/scan/frame":
                frame = square_resize(from_jpeg(payload["image"]), viewer.tokenizer.height)
                return self._json({"count": viewer.scan_add(frame)})
            if self.path == "/scan/finish":
                return self._json({"total": viewer.scan_finish()})
            self.send_error(404)

    return Handler


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>MAE Tokenizer Viewer</title>
<style>
:root{--bg:#101014;--panel:#18181d;--line:#2a2a33;--fg:#e8e8ec;--dim:#8a8a96;--accent:#7aa2f7}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.5 ui-sans-serif,system-ui,-apple-system,sans-serif}
header{padding:12px 20px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:center;flex-wrap:wrap}
h1{font-size:14px;font-weight:600;margin:0}
.meta{color:var(--dim);font-size:12px}
main{padding:20px;display:flex;flex-direction:column;gap:18px;max-width:1240px}
.row{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px}
.card h2{font-size:11px;font-weight:600;color:var(--dim);margin:0 0 8px;text-transform:uppercase;letter-spacing:.06em}
canvas{display:block;border-radius:4px;background:#000;image-rendering:pixelated}
button,select,input[type=file]{background:#22222a;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px 11px;font:inherit;cursor:pointer}
button:hover{border-color:var(--accent)}
button.on{background:var(--accent);color:#0b0b0f;border-color:var(--accent)}
button.stale{border-color:#e0af68;color:#e0af68}
button:disabled{opacity:.4;cursor:default}
label{color:var(--dim);display:flex;gap:6px;align-items:center}
input[type=range]{accent-color:var(--accent)}
#scrub{width:100%}
.stats{display:flex;gap:18px;flex-wrap:wrap;color:var(--dim);font-variant-numeric:tabular-nums}
.stats b{color:var(--fg);font-weight:600}
video{display:none}
.hint{color:var(--dim);font-size:12px;margin:0}
.bar{height:4px;background:#22222a;border-radius:2px;overflow:hidden;flex:1;min-width:160px}
.bar i{display:block;height:100%;background:var(--accent);width:0}
.timeline{display:flex;gap:12px;align-items:center}
</style></head><body>
<header>
  <h1>MAE Tokenizer Viewer</h1>
  <span class="meta" id="meta"></span>
  <button id="cam">Webcam</button>
  <label>Video <input type="file" id="file" accept="video/*"></label>
  <label>stride <input type="range" id="stride" min="8" max="500" step="1" value="132"><span id="strideval" class="meta">132ms</span></label>
  <button id="native" disabled title="set stride to the video's own frame duration">native fps</button>
  <button id="rescan" disabled>Rescan</button>
  <span class="bar" id="progwrap" style="display:none"><i id="prog"></i></span>
</header>
<main>
  <div class="row">
    <div class="card"><h2>Original</h2><canvas id="c-original" width="256" height="256"></canvas></div>
    <div class="card"><h2>Reconstruction</h2><canvas id="c-recon" width="256" height="256"></canvas></div>
  </div>
  <div class="timeline">
    <button id="play" disabled>Play</button>
    <input type="range" id="scrub" min="0" max="0" value="0" disabled>
    <span class="meta" id="pos">-</span>
  </div>
  <p class="hint">Videos are scanned once in <span id="win">?</span>-frame chunks, then scrub freely.
     Changing the stride needs a Rescan (the button turns amber when the current view is stale).</p>
  <div class="stats" id="stats"></div>
  <div class="row">
    <div class="card"><h2>Slots x dims (this frame)</h2><canvas id="c-grid" width="384" height="160"></canvas></div>
    <div class="card"><h2>Slot PCA (whole video)</h2><canvas id="c-pca" width="486" height="330"></canvas>
      <div style="margin-top:6px"><button id="colour" class="on">colour: time</button></div></div>
    <div class="card"><h2>Explained variance</h2><canvas id="c-var" width="200" height="200"></canvas>
      <div class="meta" style="margin-top:4px">bars per component, line cumulative</div></div>
  </div>
  <div class="row">
    <div class="card"><h2>Slot norms over time</h2><canvas id="c-norms" width="560" height="150"></canvas></div>
    <div class="card"><h2>Per-dim std</h2><canvas id="c-dims" width="300" height="150"></canvas></div>
  </div>
  <div class="row">
    <div class="card"><h2>Latent velocity per frame</h2><canvas id="c-vel" width="560" height="150"></canvas>
      <div class="meta" style="margin-top:4px">relative change between consecutive frames; spikes are cuts</div></div>
    <div class="card"><h2>Slot similarity</h2><canvas id="c-sim" width="180" height="180"></canvas>
      <div class="meta" style="margin-top:4px">correlation of slot trajectories; off-diagonal heat means redundancy</div></div>
  </div>
</main>
<video id="v" playsinline muted></video>
<script>
const $ = id => document.getElementById(id);
const video = $('v'), grab = document.createElement('canvas'), gctx = grab.getContext('2d');
let liveTimer = null, busy = false, summary = null, colourByTime = true, playTimer = null;
let videoUrl = null, nativeStep = null;

function detectFps(){
  if(!video.requestVideoFrameCallback) return Promise.resolve(null);
  return new Promise(res => { let first=null, done=false;
    const stop = v => { if(!done){ done=true; video.pause(); video.currentTime=0; res(v); } };
    const tick = (_, md) => { if(first===null){ first=md.mediaTime; video.requestVideoFrameCallback(tick); }
      else { const d=md.mediaTime-first; stop(d>1e-4 && d<1 ? d : null); } };
    video.requestVideoFrameCallback(tick);
    video.play().catch(()=>stop(null));
    setTimeout(()=>stop(null), 1500); }); }
function markStale(){ if(videoUrl && !liveTimer) $('rescan').classList.add('stale'); }

function draw(id, url, after){ const c=$(id), x=c.getContext('2d'), i=new Image();
  i.onload=()=>{ x.imageSmoothingEnabled=false; x.drawImage(i,0,0,c.width,c.height); if(after) after(x,c); };
  i.src=url; }

function post(path, body){ return fetch(path,{method:'POST',body:JSON.stringify(body||{})}).then(r=>r.json()); }

function shot(){ grab.width=video.videoWidth; grab.height=video.videoHeight;
  gctx.drawImage(video,0,0); return grab.toDataURL('image/jpeg',.9); }

function stopAll(){ if(liveTimer) clearInterval(liveTimer); liveTimer=null;
  if(playTimer) clearInterval(playTimer); playTimer=null; $('play').textContent='Play'; }

async function tickLive(){ if(busy||video.readyState<2) return; busy=true;
  try{ render(await post('/live',{image:shot()})); }
  catch(e){ console.error(e); } finally{ busy=false; } }

function render(d){
  draw('c-original',d.original); draw('c-recon',d.recon);
  const l=d.latents;
  const rows=[['psnr',d.metrics.psnr.toFixed(2)],['|z| frame',l.abs_mean.toFixed(3)]];
  if(summary&&summary.total) rows.push(['eff. rank',summary.effective_rank.toFixed(1)+'/'+summary.dim],
    ['|z| video',summary.abs_mean.toFixed(3)],
    ['saturated',(summary.saturated*100).toFixed(2)+'%'],['frames',summary.total]);
  $('stats').innerHTML = rows.map(([k,v])=>`${k} <b>${v}</b>`).join('');
  heatmap(l);
  if(d.total!==undefined){ $('pos').textContent = `${d.index+1} / ${d.total}`; $('scrub').value = d.index; }
}

function heatmap(l){ const c=$('c-grid'), x=c.getContext('2d');
  const w=c.width/l.dim, h=c.height/l.slots; x.clearRect(0,0,c.width,c.height);
  for(let s=0;s<l.slots;s++) for(let d=0;d<l.dim;d++){
    const t=Math.max(-1,Math.min(1,l.grid[s*l.dim+d]));
    x.fillStyle = t>=0 ? `rgb(${122+133*t|0},${162-62*t|0},${247-100*t|0})` : `rgb(${24-24*t|0},${34+60*-t|0},${48+40*-t|0})`;
    x.fillRect(d*w,s*h,Math.ceil(w),Math.ceil(h)); } }

function pcaPairs(k){ const out=[]; for(let a=0;a<k;a++) for(let b=a+1;b<k;b++) out.push([a,b]); return out; }

function drawSummary(){ if(!summary||!summary.total) return;
  const p=$('c-pca'), x=p.getContext('2d'); x.clearRect(0,0,p.width,p.height);
  const pairs=pcaPairs(summary.components||2), grid=3, pad=6;
  const pw=p.width/grid, ph=p.height/Math.ceil(pairs.length/grid);
  pairs.forEach(([a,b],k)=>{
    const ox=(k%grid)*pw, oy=Math.floor(k/grid)*ph, cx=ox+pw/2, cy=oy+ph/2;
    // each panel is scaled to its own component pair, otherwise the later ones collapse to a dot
    let m=1e-6; summary.pca.forEach(c=>{ m=Math.max(m,Math.abs(c[a]),Math.abs(c[b])); });
    const sc=(Math.min(pw,ph)/2-pad-6)/m;
    x.strokeStyle='#2a2a33'; x.beginPath();
    x.moveTo(cx,oy+pad); x.lineTo(cx,oy+ph-pad); x.moveTo(ox+pad,cy); x.lineTo(ox+pw-pad,cy); x.stroke();
    summary.pca.forEach((c,i)=>{ const hue = colourByTime ? summary.pca_time[i]*280 : summary.pca_slot[i]*360/summary.slots;
      x.fillStyle=`hsl(${hue} 70% 60% / .5)`; x.fillRect(cx+c[a]*sc-1, cy+c[b]*sc-1, 2, 2); });
    x.fillStyle='#8a8a96'; x.font='9px sans-serif';
    const pct=(i)=>((summary.explained[i]||0)*100).toFixed(0);
    x.fillText(`PC${a+1}/PC${b+1}  ${pct(a)}% ${pct(b)}%`, ox+pad, oy+ph-pad); });

  const v=$('c-var'), xv=v.getContext('2d'); xv.clearRect(0,0,v.width,v.height);
  const w=v.width/summary.explained.length;
  summary.explained.forEach((e,i)=>{ xv.fillStyle='#7aa2f7'; xv.fillRect(i*w+3, v.height-e*v.height, w-6, e*v.height);
    xv.fillStyle='#8a8a96'; xv.font='9px sans-serif'; xv.fillText((e*100).toFixed(0), i*w+4, v.height-e*v.height-3); });
  if(summary.cumulative){ xv.strokeStyle='#e0af68'; xv.beginPath();
    summary.cumulative.forEach((c,i)=>{ const px=i*w+w/2, py=v.height-c*v.height;
      i?xv.lineTo(px,py):xv.moveTo(px,py); }); xv.stroke(); }

  const n=$('c-norms'), xn=n.getContext('2d'); xn.clearRect(0,0,n.width,n.height);
  const cols=summary.slot_norms, cw=n.width/cols.length, rh=n.height/summary.slots;
  const mx=Math.max(...cols.flat())||1;
  cols.forEach((col,t)=>col.forEach((val,s)=>{ const u=val/mx;
    xn.fillStyle=`hsl(${230-u*180} 70% ${12+u*50}%)`; xn.fillRect(t*cw,s*rh,Math.ceil(cw),Math.ceil(rh)); }));

  const d=$('c-dims'), xd=d.getContext('2d'); xd.clearRect(0,0,d.width,d.height);
  const dw=d.width/summary.dim_std.length, dm=Math.max(...summary.dim_std)||1;
  summary.dim_std.forEach((sd,i)=>{ xd.fillStyle='#7aa2f7';
    xd.fillRect(i*dw, d.height-(sd/dm)*d.height, Math.max(dw-1,1), (sd/dm)*d.height); });

  const vel=summary.velocity||[], q=$('c-vel'), xq=q.getContext('2d'); xq.clearRect(0,0,q.width,q.height);
  if(vel.length){ const vm=Math.max(...vel)||1, vw=q.width/vel.length;
    const mean=vel.reduce((a,b)=>a+b,0)/vel.length;
    xq.strokeStyle='#2a2a33'; xq.beginPath();
    xq.moveTo(0,q.height-(mean/vm)*q.height); xq.lineTo(q.width,q.height-(mean/vm)*q.height); xq.stroke();
    xq.strokeStyle='#9ece6a'; xq.beginPath();
    vel.forEach((val,i)=>{ const px=i*vw, py=q.height-(val/vm)*q.height; i?xq.lineTo(px,py):xq.moveTo(px,py); });
    xq.stroke();
    xq.fillStyle='#8a8a96'; xq.font='9px sans-serif';
    xq.fillText('max '+vm.toFixed(3)+'   mean '+mean.toFixed(3), 4, 10); }

  const sim=summary.slot_similarity||[], q2=$('c-sim'), x2=q2.getContext('2d');
  x2.clearRect(0,0,q2.width,q2.height);
  if(sim.length){ const cell=q2.width/sim.length;
    sim.forEach((row,i)=>row.forEach((val,j)=>{ const t=Math.max(-1,Math.min(1,val));
      x2.fillStyle = t>=0 ? `rgb(${24+200*t|0},${34+128*t|0},${48+60*t|0})`
                          : `rgb(${24-24*t|0},${34},${48+180*-t|0})`;
      x2.fillRect(j*cell,i*cell,Math.ceil(cell),Math.ceil(cell)); })); } }

function seekTo(i){ fetch('/seek?i='+i).then(r=>r.json()).then(render); }

async function scan(url){
  stopAll(); summary=null; $('rescan').classList.remove('stale');
  if(url!==videoUrl) nativeStep=null;
  video.srcObject=null; video.src=url; video.loop=false; video.muted=true;
  await new Promise(r=>video.onloadedmetadata=r);
  if(nativeStep===null){ nativeStep = await detectFps();
    if(nativeStep){ $('native').disabled=false;
      $('native').textContent = 'native '+(1/nativeStep).toFixed(2)+' fps'; } }
  const step=(+$('stride').value)/1000, total=Math.max(1,Math.floor(video.duration/step));
  if(total>1500 && !confirm(total+' frames at this stride. Scan anyway?')) { $('progwrap').style.display='none'; return; }
  await post('/scan/start');
  $('progwrap').style.display=''; $('scrub').disabled=true; $('play').disabled=true;
  for(let k=0;k<total;k++){
    video.currentTime = k*step;
    await new Promise(r=>video.onseeked=r);
    await post('/scan/frame',{image:shot()});
    $('prog').style.width = (100*(k+1)/total)+'%';
  }
  const fin = await post('/scan/finish');
  summary = await fetch('/summary').then(r=>r.json());
  $('progwrap').style.display='none';
  $('scrub').max = Math.max(fin.total-1,0); $('scrub').value=0;
  $('scrub').disabled=false; $('play').disabled=false; $('rescan').disabled=false;
  drawSummary(); seekTo(0);
}

$('scrub').oninput = e => seekTo(+e.target.value);
$('play').onclick = () => { if(playTimer){ stopAll(); return; }
  $('play').textContent='Pause';
  playTimer = setInterval(()=>{ const s=$('scrub'); const next=(+s.value+1);
    if(next > +s.max){ stopAll(); return; } s.value=next; seekTo(next); }, +$('stride').value); };
$('colour').onclick = e => { colourByTime=!colourByTime;
  e.target.textContent = 'colour: '+(colourByTime?'time':'slot'); drawSummary(); };
$('stride').oninput = e => { $('strideval').textContent=e.target.value+'ms'; markStale();
  if(liveTimer){ clearInterval(liveTimer); liveTimer=setInterval(tickLive,+e.target.value); } };
$('native').onclick = () => { if(!nativeStep) return;
  const ms=Math.round(nativeStep*1000); $('stride').value=ms;
  $('strideval').textContent=ms+'ms'; markStale(); };
$('rescan').onclick = () => videoUrl && scan(videoUrl);
$('cam').onclick = async () => { stopAll(); summary=null;
  $('scrub').disabled=true; $('play').disabled=true;
  await post('/scan/start');
  video.srcObject = await navigator.mediaDevices.getUserMedia({video:{width:640,height:480}});
  video.src=''; await video.play(); liveTimer=setInterval(tickLive,+$('stride').value); };
$('file').onchange = e => { if(!e.target.files[0]) return;
  if(videoUrl) URL.revokeObjectURL(videoUrl);
  videoUrl = URL.createObjectURL(e.target.files[0]); scan(videoUrl); };
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="run directory or checkpoint .pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    tokenizer, config, ckpt_path = load_tokenizer(args.checkpoint, args.device)
    window = config["seq_len"]
    viewer = Viewer(tokenizer, args.device, window)

    meta = (
        f"{Path(ckpt_path).name} | {tokenizer.encoder.num_slots} slots x {tokenizer.latent_channels}"
        f" | patch {tokenizer.encoder.patch_size} | window {window} | {args.device}"
    )
    page = PAGE.replace('id="meta"></span>', f'id="meta">{meta}</span>').replace('id="win">?<', f'id="win">{window}<')
    print(f"{meta}\nserving on http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(viewer, page)).serve_forever()


if __name__ == "__main__":
    main()
