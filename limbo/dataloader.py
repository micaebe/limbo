"""Stream (frames, actions[, state]) clips from tar shards of `<key>.video.mp4`, `<key>.traj.npy`, `<key>.meta.json`."""

import ctypes
import gc
import glob
import io
import itertools
import json
import logging
import random
import sys
import tarfile
import zlib
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torchcodec.decoders import VideoDecoder

if sys.platform == "linux":
    # glibc raises its mmap threshold after each large free, so freed clips stayed in fragmented arenas and the
    # loader grew past 26 GB in 1000 steps; pinned, they go back to the OS. Forked workers inherit it
    ctypes.CDLL("libc.so.6").mallopt(-3, 128 * 1024)  # M_MMAP_THRESHOLD


def shard_paths(spec: str) -> list[str]:
    """Comma-separated dirs, globs, or tar files; optional `:n` suffix repeats a source n times."""
    paths = []
    for source in spec.split(","):
        source, weight = source.strip(), 1
        head, _, tail = source.rpartition(":")
        if head and tail.isdigit():
            source, weight = head, int(tail)
        if Path(source).is_dir():
            found = sorted(str(p) for p in Path(source).rglob("*.tar"))
        else:
            found = sorted(glob.glob(source)) or ([source] if Path(source).is_file() else [])
        paths += found * weight
    return paths


def _shuffled(items: Iterator, size: int, rng: random.Random, initial: int = 100) -> Iterator:
    """Streaming shuffle buffer: starts yielding at `initial`, grows to `size` (2 reads per yield)."""
    items, buffer = iter(items), []
    for item in items:
        buffer.append(item)
        if len(buffer) < size:
            buffer.extend(itertools.islice(items, 1))
        if len(buffer) >= min(initial, size):
            i = rng.randrange(len(buffer))
            buffer[i], buffer[-1] = buffer[-1], buffer[i]
            yield buffer.pop()
    rng.shuffle(buffer)
    yield from buffer


def _tar_refs(path: str) -> Iterator[tuple[str, dict]]:
    """Index samples in a tar shard by byte offsets; skips the rest of a corrupt shard."""
    sample, key = {}, None
    try:
        with tarfile.open(path, "r:") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                k, _, ext = member.name.partition(".")
                if k != key and sample:
                    yield path, sample
                    sample = {}
                key = k
                sample[ext] = (member.offset_data, member.size)
    except (tarfile.TarError, OSError, EOFError) as e:
        logging.warning(f"skipping the rest of shard {path}: {e}")
        return  # the sample being indexed when it failed may be incomplete
    if sample:
        yield path, sample


def _read(ref: tuple[str, dict]) -> dict:
    """A referenced sample's members: {"video.mp4": bytes, "traj.npy": bytes, ...}."""
    path, members = ref
    with open(path, "rb") as f:
        out = {}
        for ext, (offset, size) in members.items():
            f.seek(offset)
            out[ext] = f.read(size)
    return out


def robot_columns(meta: dict, traj: np.ndarray, state) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Map a mujoco_wm_envs sample to named `robot/col` action and state columns."""
    r = meta["robot"]
    actions = {f"{r}/{c}": traj[:, i] for i, c in enumerate(meta["action_columns"])}
    groups = {
        "qpos": state["qpos"][:, : len(meta["joints"])],  # padded to 7 joints in the shard
        "gripper": state["gripper"][:, None],
        "tcp": state["tcp"] - [0.0, 0.0, meta["surface_z"]],  # height above the work surface
        "tcp_yaw": np.stack([np.cos(state["tcp_yaw"]), np.sin(state["tcp_yaw"])], -1),  # no jump at +-pi
        "ft": state["ft"][:, :3],  # wrist force; the torque is left out
    }
    return actions, {f"{r}/{g}.{i}": v[:, i] for g, v in groups.items() for i in range(v.shape[1])}


ENV_PRESETS = "ABCD"  # fast-mc's --env


class Clips(IterableDataset):
    def __init__(
        self,
        spec: str,
        *,
        seq_len: int,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 42,
        epochs: int = 1000,
        skip_epochs: int = 0,
        skip_shards: int = 0,
        shuffle_buffer: int = 20000,
        fill_buffer: bool = False,
        state: bool = False,
        action_cols: list[str] | None = None,
        state_cols: list[str] | None = None,
        views: tuple[str, ...] = ("video.mp4",),  # decoded side by side into one frame
        clips_per_read: int = 1,
        distributed: bool = True,
    ):
        super().__init__()
        self.shards = shard_paths(spec)
        assert self.shards, f"no shards found in '{spec}'"
        self.seq_len, self.batch_size, self.shuffle, self.seed = seq_len, batch_size, shuffle, seed
        self.epochs, self.skip_epochs, self.skip_shards = epochs, skip_epochs, skip_shards
        self.shuffle_buffer = shuffle_buffer if shuffle else 1
        self.buffer_initial = self.shuffle_buffer if fill_buffer else 100
        self.state, self.action_cols, self.state_cols, self.views = state, action_cols, state_cols, views
        self.clips_per_read, self.distributed = clips_per_read, distributed

    def _shard_stream(self) -> Iterator[str]:
        rng = random.Random(self.seed)
        for epoch in range(self.epochs):
            shards = list(self.shards)
            if self.shuffle:
                rng.shuffle(shards)
            if epoch < self.skip_epochs:
                continue
            yield from shards[self.skip_shards :] if epoch == self.skip_epochs else shards

    def _clips(self, ref: tuple[str, dict], rng: random.Random) -> list[dict]:
        try:
            sample = _read(ref)
            decoders = [VideoDecoder(sample[v], dimension_order="NCHW", seek_mode="exact", num_ffmpeg_threads=1) for v in self.views]
            traj = np.load(io.BytesIO(sample["traj.npy"]))
            n = min(*(d.metadata.num_frames for d in decoders), traj.shape[0])
            if n < self.seq_len:
                logging.warning(f"skipping a {n}-frame video, shorter than seq_len={self.seq_len}")
                return []
            named = state = None
            if self.action_cols:
                with np.load(io.BytesIO(sample["state.npz"])) as s:
                    named = robot_columns(json.loads(sample["meta.json"]), traj, s)
            if self.state:
                with np.load(io.BytesIO(sample["state.npz"])) as s:
                    state = {k: s[k] for k in s.files}
                env = ENV_PRESETS.find(json.loads(sample["meta.json"]).get("env_preset") or "?")
            missing = np.full(traj.shape[0], np.nan, np.float32)
            clips = []
            for _ in range(self.clips_per_read):
                start = rng.randrange(n - self.seq_len + 1)
                idx = list(range(start, start + self.seq_len))
                frames = torch.cat([d.get_frames_at(idx).data for d in decoders], dim=-1)
                clip = {"frames": frames, "actions": torch.from_numpy(traj[idx].copy())}
                if named is not None:
                    pick = lambda cols, have: torch.from_numpy(np.stack([have.get(c, missing) for c in cols], -1)[idx].astype(np.float32))
                    clip["actions"] = pick(self.action_cols, named[0])
                    if self.state_cols:
                        clip["state"] = pick(self.state_cols, named[1])
                if state is not None:
                    clip |= {f"state_{k}": torch.from_numpy(v[idx]) for k, v in state.items()}
                    clip["rec"] = torch.tensor(zlib.crc32(f"{ref[0]}:{ref[1][self.views[0]][0]}".encode()))
                    clip["env"] = torch.tensor(env)
                clips.append(clip)
            return clips
        except Exception as e:
            logging.warning(f"failed to decode a sample: {e}")
            return []

    def __iter__(self):
        rank, world = (dist.get_rank(), dist.get_world_size()) if (self.distributed and dist.is_initialized()) else (0, 1)
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        slot, slots = rank * workers + worker, world * workers
        rng = random.Random(f"{self.seed}-{slot}")

        shards = (s for i, s in enumerate(self._shard_stream()) if i % slots == slot)
        refs = (ref for shard in shards for ref in _tar_refs(shard))
        clips = (c for r in _shuffled(refs, self.shuffle_buffer, rng, self.buffer_initial) for c in self._clips(r, rng))
        # only mix decoded clips when multiple clips are cut per episode read; refs are already shuffled
        clip_buf = 256 if (self.shuffle and self.clips_per_read > 1) else 1
        batch = []
        for clip in _shuffled(clips, clip_buf, rng):
            batch.append(clip)
            if len(batch) == self.batch_size:
                yield {k: torch.stack([c[k] for c in batch]) for k in batch[0]}
                batch = []


def make_loader(spec: str, *, num_workers: int = 8, **kwargs) -> DataLoader:
    return DataLoader(
        Clips(spec, **kwargs),
        batch_size=None,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers else None,
    )


def batches(spec: str, *, start_step: int = 0, restart_every: int = 0, seed: int = 42, **kwargs) -> Iterator[dict]:
    """Infinite training batch iterator; optionally rebuilds the loader every `restart_every` steps."""
    step = start_step
    while True:
        loader = make_loader(spec, seed=seed + step, **kwargs)
        for batch in loader:
            yield batch
            step += 1
            if restart_every and step % restart_every == 0:
                break
        del loader
        gc.collect()
