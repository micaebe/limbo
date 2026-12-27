"""
Pack arbitrary videos into webdataset shards in the same format as the EgoGame data.

Each sample is `<key>.video.mp4` (h264, square, fixed fps), `<key>.traj.npy` (zeros, since these
clips have no actions) and `<key>.meta.json`. Defaults match the existing Minecraft shards: 128x128,
10 fps, 20 frames per clip, 256 clips per shard.

The clips carry `env: "video"` and `has_actions: false` in their metadata, so world-model training
can filter them out with `filter_fn` while the tokenizer keeps using them.

    python scripts/pack_videos.py --src /Volumes/Transcend/youtube --out data/video-shards \
        --trim-start 20 --trim-end 20 --exclude 'teens/*' --limit 20

`--limit` takes a handful of videos first; the run is resumable, so start small and repeat. `--fps`
doubles as frame skipping, since it resamples the source: 10 from a 30 fps video keeps every third
frame.
"""

import argparse
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchcodec.decoders import VideoDecoder

from limbo.world_model import ACTION_COLUMNS

EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}


def find_videos(src: Path, *, exclude: list[str], include: list[str]) -> list[Path]:
    """All videos under `src`, minus anything matching an --exclude glob on its relative path."""
    found = []
    for path in sorted(src.rglob("*")):
        if path.suffix.lower() not in EXTENSIONS or path.name.startswith("."):
            continue
        relative = path.relative_to(src).as_posix().lower()
        if any(fnmatch(relative, pattern.lower()) for pattern in exclude):
            continue
        if include and not any(fnmatch(relative, pattern.lower()) for pattern in include):
            continue
        found.append(path)
    return found


def probe_video(video: Path) -> tuple[float, int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(video)],
        check=True, capture_output=True, text=True, timeout=120,
    )
    width, height, duration = (v for v in out.stdout.split() if v)
    return float(duration), int(width), int(height)


def segment(video: Path, out_dir: Path, *, fps: int, frames: int,
            trim_start: float, trim_end: float, work_height: int) -> tuple[list[Path], int]:
    """
    Cut the video into clips of `frames` frames, at `fps`, keeping the full frame.

    No cropping happens here. The square crop is chosen per clip later, so that each clip can get its
    own scale and position; doing it in this pass would force one crop on the whole video.

    `fps` resamples the source, so it doubles as frame skipping: 10 from a 30 fps source keeps every
    third frame. Intros and outros are seeked past rather than encoded and discarded.
    """
    seconds = frames / fps
    duration, _, height = probe_video(video)
    span = None
    if trim_start or trim_end:
        span = duration - trim_start - trim_end
        if span < seconds:
            return [], height

    work = min(height, work_height)
    filters = f"fps={fps}" + (f",scale=-2:{work}" if height > work else "")

    command = ["ffmpeg", "-nostdin", "-v", "error"]
    if trim_start:
        command += ["-ss", str(trim_start)]
    command += ["-i", str(video)]
    if span is not None:
        command += ["-t", str(span)]
    command += [
        "-an", "-sn", "-dn", "-vf", filters,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-force_key_frames", f"expr:gte(t,n_forced*{seconds})",
        "-f", "segment", "-segment_time", str(seconds), "-reset_timestamps", "1",
        str(out_dir / "%05d.mp4"),
    ]
    subprocess.run(command, check=True, timeout=3600)
    return sorted(out_dir.glob("*.mp4")), work

def _offset(rng, span: int, p_wide: float = 0.2) -> int:
    if span <= 0:
        return 0
    u = rng.uniform(-1.0, 1.0) if rng.random() < p_wide else rng.uniform(-0.25, 0.25)
    return int(round(span / 2 * (1 + u)))

def crop_and_resize(clip: torch.Tensor, *, size: int, mode: str, min_crop: int, rng) -> tuple[torch.Tensor, dict]:
    """
    Take one square crop, identical across the clip's frames, and resample it to `size`.

    `random` varies the crop side between `min_crop` and the full frame height, which is scale
    augmentation: the same scene arrives at several apparent zoom levels. `center` takes the largest
    centred square, which is what a plain resize-then-crop would give.
    """
    _, _, height, width = clip.shape
    largest = min(height, width)
    if mode == "random" and largest > max(min_crop, size):
        side = int(rng.integers(max(min_crop, size), largest + 1))
        top = _offset(rng, height - side)
        left = _offset(rng, width - side)
    else:
        side = largest
        top, left = (height - side) // 2, (width - side) // 2

    crop = clip[..., top : top + side, left : left + side].float()
    # area resampling, so downscaling averages the discarded pixels instead of dropping them
    out = F.interpolate(crop, size=(size, size), mode="area").round().clamp(0, 255).to(torch.uint8)
    return out, {"crop_size": side, "crop_y": top, "crop_x": left}


def encode_clip(clip: torch.Tensor, fps: int, path: Path) -> bytes:
    """Re-encode a uint8 (t, 3, h, w) clip to mp4 and hand back the bytes."""
    _, _, height, width = clip.shape
    raw = clip.permute(0, 2, 3, 1).contiguous().numpy().tobytes()
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(path)],
        input=raw, check=True, timeout=300,
    )
    return path.read_bytes()


def scene_cut_score(clip: torch.Tensor) -> float:
    """Largest frame-to-frame change, as a fraction of full scale. Hard cuts score high."""
    if clip.shape[0] < 2:
        return 0.0
    diff = (clip[1:].float() - clip[:-1].float()).abs().flatten(1).mean(1) / 255.0
    return float(diff.max())


def prepare(video: Path, src_root: Path, *, size: int, fps: int, frames: int, cut_threshold: float,
            trim_start: float, trim_end: float, crop: str, min_crop: int, work_height: int) -> list[dict]:
    """Turn one video into ready-to-write samples, dropping clips that span a scene cut."""
    samples = []
    relative = video.relative_to(src_root)
    # seeded per video, so a re-run picks the same crops and the shards stay reproducible
    rng = np.random.default_rng(abs(hash(str(relative))) % (2**32))

    with tempfile.TemporaryDirectory() as tmp:
        try:
            pieces, work = segment(video, Path(tmp), fps=fps, frames=frames, trim_start=trim_start,
                                   trim_end=trim_end, work_height=work_height)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as error:
            print(f"  skip (ffmpeg): {video.name}: {error}", flush=True)
            return []

        encoded = Path(tmp) / "clip.mp4"
        for index, piece in enumerate(pieces):
            try:
                decoded = VideoDecoder(io.BytesIO(piece.read_bytes()), dimension_order="NCHW", seek_mode="exact")
                if decoded.metadata.num_frames < frames:
                    continue  # the tail of the video, or a short piece at a keyframe boundary
                clip = decoded.get_frames_at(list(range(frames))).data
            except Exception as error:  # noqa: BLE001 - one bad piece should not kill the run
                print(f"  skip (decode): {piece.name}: {error}", flush=True)
                continue

            cut = scene_cut_score(clip)
            if cut_threshold > 0 and cut > cut_threshold:
                continue  # a hard cut inside a clip makes its frames temporally unrelated

            framed, geometry = crop_and_resize(clip, size=size, mode=crop, min_crop=min_crop, rng=rng)
            try:
                data = encode_clip(framed, fps, encoded)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                print(f"  skip (encode): {piece.name}: {error}", flush=True)
                continue

            samples.append({
                "video.mp4": data,
                "traj.npy": np.zeros((frames, len(ACTION_COLUMNS)), dtype=np.float32),
                "meta.json": {
                    "env": "video",
                    "has_actions": False,
                    "category": relative.parts[0] if len(relative.parts) > 1 else "",
                    "source": str(relative),
                    "clip": index,
                    "fps": fps,
                    "cut_score": round(cut, 4),
                    "work_height": work,
                    **geometry,
                },
            })
    return samples


class ShardWriter:
    """Writes fixed-size tar shards, numbering samples the way the existing data does."""

    def __init__(self, out_dir: Path, prefix: str, per_shard: int, start_shard: int = 0):
        self.out_dir, self.prefix, self.per_shard = out_dir, prefix, per_shard
        self.shard_index, self.count, self.tar = start_shard, 0, None
        out_dir.mkdir(parents=True, exist_ok=True)

    def _open(self):
        self.path = self.out_dir / f"{self.prefix}-{self.shard_index:06d}.tar"
        self.partial = self.path.with_suffix(".tar.partial")
        self.tar = tarfile.open(self.partial, "w")

    def write(self, sample: dict):
        if self.tar is None:
            self._open()
        key = f"{self.shard_index * self.per_shard + self.count:06d}"
        for suffix, value in sample.items():
            if suffix.endswith(".json"):
                payload = json.dumps(value).encode()
            elif suffix.endswith(".npy"):
                buffer = io.BytesIO()
                np.save(buffer, value)
                payload = buffer.getvalue()
            else:
                payload = value
            info = tarfile.TarInfo(f"{key}.{suffix}")
            info.size = len(payload)
            self.tar.addfile(info, io.BytesIO(payload))
        self.count += 1
        if self.count >= self.per_shard:
            self.close()

    def close(self):
        if self.tar is None:
            return
        self.tar.close()
        self.partial.rename(self.path)  # only complete shards get the real name
        print(f"wrote {self.path.name} ({self.count} clips)", flush=True)
        self.tar, self.count, self.shard_index = None, 0, self.shard_index + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--frames", type=int, default=20, help="frames per clip; must exceed the training seq_length")
    parser.add_argument("--trim-start", type=float, default=0.0, help="seconds to drop from the start (intros)")
    parser.add_argument("--trim-end", type=float, default=0.0, help="seconds to drop from the end (outros)")
    parser.add_argument("--exclude", action="append", default=[],
                        help="glob on the path relative to --src, repeatable, e.g. --exclude 'teens/*'")
    parser.add_argument("--include", action="append", default=[],
                        help="if given, only paths matching one of these globs are packed")
    parser.add_argument("--per-shard", type=int, default=256)
    parser.add_argument("--prefix", default="video")
    parser.add_argument("--cut-threshold", type=float, default=0.12, help="0 disables; lower drops more clips")
    parser.add_argument("--crop", choices=("center", "random"), default="random",
                        help="'random' varies the square crop per clip (scale augmentation); "
                             "'center' always takes the largest centred square")
    parser.add_argument("--min-crop", type=int, default=256, help="smallest square crop, in source pixels")
    parser.add_argument("--work-height", type=int, default=480,
                        help="height the source is resampled to before cropping; cap it to save time")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="only process this many videos")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")

    manifest_path = args.out / "done.jsonl"
    done = set()
    if manifest_path.exists():
        done = {json.loads(line)["source"] for line in manifest_path.read_text().splitlines() if line.strip()}

    videos = [v for v in find_videos(args.src, exclude=args.exclude, include=args.include)
              if str(v.relative_to(args.src)) not in done]
    if args.limit:
        videos = videos[: args.limit]
    if not videos:
        print("nothing to do (all videos already packed)")
        return
    print(f"{len(videos)} videos to pack, {len(done)} already done", flush=True)

    # continue numbering after whatever is already there, so a resumed run never overwrites a shard
    existing = sorted(args.out.glob(f"{args.prefix}-*.tar"))
    start_shard = int(existing[-1].stem.split("-")[-1]) + 1 if existing else 0
    writer = ShardWriter(args.out, args.prefix, args.per_shard, start_shard=start_shard)

    work = dict(size=args.size, fps=args.fps, frames=args.frames, cut_threshold=args.cut_threshold,
                trim_start=args.trim_start, trim_end=args.trim_end, crop=args.crop,
                min_crop=args.min_crop, work_height=args.work_height)
    total = 0
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, manifest_path.open("a") as manifest:
        futures = {pool.submit(prepare, v, args.src, **work): v for v in videos}
        for future, video in futures.items():  # in submission order, so a resumed run is reproducible
            samples = future.result()
            for sample in samples:
                writer.write(sample)
            total += len(samples)
            manifest.write(json.dumps({"source": str(video.relative_to(args.src)), "clips": len(samples)}) + "\n")
            manifest.flush()
            print(f"{video.name}: {len(samples)} clips (total {total})", flush=True)
    writer.close()
    print(f"\ndone: {total} clips in {args.out}")


if __name__ == "__main__":
    main()
