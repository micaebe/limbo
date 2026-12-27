"""
Find where the dataloader's memory goes. Linux only (reads /proc), run it on the GPU box.

The old webdataset loader grew by ~0.65 MB per sample inside its workers until the host OOMed.
Each variant below streams batches with no model and reports memory (PSS, so pages shared after
fork are not double counted) of the main process plus its workers:

    wds         the old webdataset pipeline, the reference that leaked (needs `uv run --with webdataset`)
    tar         the plain tar loader in limbo/dataloader.py
    tar-w0      the same, in-process (num_workers=0): a leak here is not in the worker/IPC layer
    tar-arena   the same under MALLOC_ARENA_MAX=2: glibc arena fragmentation
    tar-trim    the same, calling malloc_trim(0) every 64 clips in each worker

    uv run --with webdataset python -m scripts.leak_probe --data data/mcdoom
    python -m scripts.leak_probe --data data/mcdoom --variants tar tar-arena --batches 3000

A slope near zero after warmup (the shuffle buffers filling) means no leak. If `tar` is flat,
drop `--loader-restart-every` to 0 in the trainers.
"""

import argparse
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

VARIANTS = ["wds", "tar", "tar-w0", "tar-arena", "tar-trim"]


def pss_gib(root: int) -> float:
    """PSS of a process and all its descendants."""
    children: dict[int, list[int]] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
            children.setdefault(int(fields[1]), []).append(int(stat.parent.name))
        except (OSError, IndexError, ValueError):
            continue
    total, stack = 0, [root]
    while stack:
        pid = stack.pop()
        stack += children.get(pid, [])
        try:
            for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    total += int(line.split()[1])
        except OSError:
            continue
    return total / 2**20


def wds_loader(args):
    """The pre-rewrite pipeline, kept here only as the reference that leaked."""
    import io
    import random

    import torch
    import webdataset as wds
    from torch.utils.data import IterableDataset
    from torchcodec.decoders import VideoDecoder

    from limbo.dataloader import shard_paths

    seq_len, batch_size = args.seq_len, args.batch_size

    class Clips(IterableDataset):
        def __iter__(self):
            rng = random.Random(0)

            def clips(data):
                for entry in data:
                    dec = VideoDecoder(io.BytesIO(entry["video.mp4"]), dimension_order="NCHW", seek_mode="exact", num_ffmpeg_threads=1)
                    traj = torch.as_tensor(entry["traj.npy"])
                    n = min(dec.metadata.num_frames, traj.shape[0])
                    if n < seq_len:
                        continue
                    start = int(rng.random() * (n - seq_len + 1))
                    idx = list(range(start, start + seq_len))
                    yield {"frames": dec.get_frames_at(idx).data, "actions": traj[idx], "meta": entry["meta.json"]}

            def collate(samples):
                return {"frames": torch.stack([s["frames"] for s in samples]), "actions": torch.stack([s["actions"] for s in samples])}

            shards = shard_paths(args.data) * 100
            yield from wds.DataPipeline(
                lambda: ({"url": u} for u in shards),
                wds.split_by_node, wds.split_by_worker, wds.tarfile_to_samples(),
                wds.shuffle(args.shuffle_buffer, rng=random.Random(1)), wds.decode(), clips,
                wds.shuffle(256, rng=random.Random(2)), wds.batched(batch_size, collation_fn=collate, partial=False),
            )

    return wds.WebLoader(Clips(), batch_size=None, num_workers=args.num_workers, pin_memory=False,
                         persistent_workers=True, prefetch_factor=4)


def tar_loader(args, variant: str):
    from torch.utils.data import DataLoader

    from limbo.dataloader import Clips

    class TrimmedClips(Clips):
        def _clips(self, sample, rng):
            self.count = getattr(self, "count", 0) + 1
            if self.count % 64 == 0:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            return super()._clips(sample, rng)

    dataset = (TrimmedClips if variant == "tar-trim" else Clips)(
        args.data, seq_len=args.seq_len, batch_size=args.batch_size, shuffle_buffer=args.shuffle_buffer)
    workers = 0 if variant == "tar-w0" else args.num_workers
    return DataLoader(dataset, batch_size=None, num_workers=workers, pin_memory=False,
                      persistent_workers=workers > 0, prefetch_factor=4 if workers else None)


def run_one(args) -> None:
    loader = wds_loader(args) if args.variant == "wds" else tar_loader(args, args.variant)
    samples, first, t0 = 0, None, time.time()
    for i, batch in enumerate(loader):
        samples += batch["frames"].shape[0]
        if i % args.every == 0:
            gib = pss_gib(os.getpid())
            if i == args.warmup:
                first = (samples, gib)
            slope = f"{(gib - first[1]) / (samples - first[0]) * 1000:+.3f} GiB/1000 samples" if first and samples > first[0] else "warming up"
            print(f"{args.variant:9s} batch {i:5d}  samples {samples:7d}  pss {gib:6.2f} GiB  {slope}  ({time.time() - t0:.0f}s)", flush=True)
        if i >= args.batches:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--variant", default="", help=argparse.SUPPRESS)  # set for the child process
    parser.add_argument("--batches", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=400, help="batches before the slope is measured")
    parser.add_argument("--every", type=int, default=100)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=10)
    parser.add_argument("--shuffle-buffer", type=int, default=20000)
    args = parser.parse_args()
    assert sys.platform == "linux", "this reads /proc, run it on the Linux box"
    assert args.warmup % args.every == 0, "--warmup must be a multiple of --every"

    if args.variant:
        return run_one(args)
    for variant in args.variants:
        # a fresh process per variant, so allocator settings apply from the first allocation on
        env = os.environ | ({"MALLOC_ARENA_MAX": "2"} if variant == "tar-arena" else {})
        subprocess.run([sys.executable, "-m", "scripts.leak_probe", *sys.argv[1:], "--variant", variant], env=env, check=False)


if __name__ == "__main__":
    main()
