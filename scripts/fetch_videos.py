"""
Download source video for the tokenizer with yt-dlp.

Aimed at continuous first-person footage -- walking tours, driving, hiking, game POV -- because that
is what carries the camera motion and parallax the latents need to encode. Single-take content also
survives the scene-cut filter in `pack_videos.py`, so the usable yield per gigabyte is far higher
than for cut-heavy documentary or animated material.

Everything is fetched at low resolution on purpose: `pack_videos.py` crops to 128x128, so 1080p
would cost roughly ten times the bandwidth and disk for pixels that are thrown away.

    python scripts/fetch_videos.py --preset walking --per-query 40
    python scripts/fetch_videos.py --preset minecraft --dest /Volumes/Transcend/youtube
    python scripts/fetch_videos.py --category custom --query "fpv drone flight forest" --simulate

Runs are resumable: yt-dlp keeps a per-category archive file and skips anything already fetched.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

# Queries rather than channel URLs: search survives channels being renamed or going away.
PRESETS = {
    "walking": {
        "queries": [
            "4k walking tour city",
            "walking tour japan 4k no commentary",
            "city walk 4k downtown",
            "4k walk through park nature trail",
            "night walk 4k city street",
        ],
        "duration": (600, 3200),  # long single takes are the whole appeal
    },
    "driving": {
        "queries": [
            "4k driving tour city no commentary",
            "pov driving countryside 4k",
            "dashcam 4k highway drive",
        ],
        "duration": (600, 3200),
    },
    "hiking": {
        "queries": [
            "pov hiking 4k no commentary",
            "first person hiking trail 4k",
            "4k forest walk pov",
        ],
        "duration": (300, 3200),
    },
    "fpv": {
        "queries": ["fpv drone flight 4k", "fpv freestyle raw footage", "drone flythrough"],
        "duration": (120, 1800),
    },
    "minecraft": {
        "queries": [
            "minecraft survival let's play no commentary",
            "minecraft longplay no commentary",
            "minecraft exploration gameplay",
        ],
        "duration": (600, 3200),
    },
    "robot": {
        "queries": [
            "robot operation pov no commentary",
            "robot exploration 4k pov no commentary",
            "robotic arm operation pov",
        ],
        "duration": (300, 3200),
    },
}


def build_command(*, out_dir: Path, archive: Path, target: str, per_query: int,
                  duration: tuple[int, int], height: int, simulate: bool) -> list[str]:
    low, high = duration
    command = [
        "yt-dlp",
        # video only, capped -- we downscale to 128 anyway. The fallbacks keep going when a video
        # has no separate mp4 stream at this height.
        "-f", f"bv*[height<={height}][ext=mp4]/bv*[height<={height}]/b[height<={height}]/b",
        # prefer h264 over AV1/VP9: ffmpeg reads all three, but QuickTime cannot open AV1 except on
        # very recent Apple silicon, so an AV1 download looks broken when you try to preview it
        "-S", f"res:{height},vcodec:h264",
        "--match-filter", f"duration > {low} & duration < {high} & !is_live",
        "--download-archive", str(archive),
        "--no-overwrites", "--ignore-errors", "--no-warnings",
        "--retries", "3", "--sleep-requests", "1",
        "--trim-filenames", "150",
        "-o", str(out_dir / "%(title)s [%(id)s].%(ext)s"),
    ]
    if simulate:
        command += ["--simulate", "--print", "%(duration)ss\t%(height)sp\t%(title).70s"]
    else:
        # the duration filter rejects after searching, so the pool is oversized and the cap is applied
        # to what actually downloads; yt-dlp exits 101 when it hits this, which the caller tolerates
        command += ["--max-downloads", str(per_query)]
    command.append(target)
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", type=Path, default=Path("/Volumes/Transcend/youtube"))
    parser.add_argument("--preset", choices=sorted(PRESETS), help="a curated set of search queries")
    parser.add_argument("--category", help="folder name; defaults to the preset name")
    parser.add_argument("--query", action="append", default=[], help="extra search or a channel/playlist URL")
    parser.add_argument("--per-query", type=int, default=25, help="videos per query")
    parser.add_argument("--height", type=int, default=480, help="max source height; 128 is the training size")
    parser.add_argument("--min-duration", type=int, default=None)
    parser.add_argument("--max-duration", type=int, default=None)
    parser.add_argument("--simulate", action="store_true", help="list what would be fetched, download nothing")
    args = parser.parse_args()

    if shutil.which("yt-dlp") is None:
        raise SystemExit("yt-dlp not found; pip install yt-dlp")
    if not args.preset and not args.query:
        raise SystemExit("give --preset and/or --query")

    preset = PRESETS.get(args.preset, {"queries": [], "duration": (300, 7200)})
    category = args.category or args.preset or "custom"
    duration = (args.min_duration or preset["duration"][0], args.max_duration or preset["duration"][1])

    out_dir = args.dest / category
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = args.dest / f"archive-{category}.txt"

    # search a larger pool than needed: many results fail the duration filter or are live streams
    pool = args.per_query * 3
    targets = [q if "://" in q else f"ytsearch{pool}:{q}" for q in preset["queries"] + args.query]
    print(f"{len(targets)} target(s) -> {out_dir}  (archive {archive.name})\n", flush=True)

    for target in targets:
        print(f"== {target}", flush=True)
        command = build_command(out_dir=out_dir, archive=archive, target=target, per_query=args.per_query,
                                duration=duration, height=args.height, simulate=args.simulate)
        result = subprocess.run(command)
        if result.returncode == 101:
            print(f"   (reached --max-downloads {args.per_query})", flush=True)
        elif result.returncode != 0:
            print(f"   (yt-dlp exited {result.returncode}, continuing)", file=sys.stderr, flush=True)

    if not args.simulate:
        count = sum(1 for p in out_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
        print(f"\n{count} files in {out_dir}")
        print(f"next: python scripts/pack_videos.py --src {args.dest} --out data/video-shards "
              f"--include '{category}/*' --cut-threshold 0")


if __name__ == "__main__":
    main()
