#!/usr/bin/env python3
"""
Trim WAV files in-place to a maximum duration.

Scans a directory recursively for WAV files and crops any that exceed
--max-duration seconds. Prints a summary of trimmed files and space saved.

Usage:
  python trim_audio.py data/BSD10k_48k/audio --max-duration 30
  python trim_audio.py data/BSD35k_48k/audio --max-duration 30 --dry-run
  python trim_audio.py data/FSL10K_48k/audio --max-duration 30
"""

import argparse
import random
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

# Bytes per sample for common soundfile subtypes
_SUBTYPE_BYTES = {
    "PCM_S8": 1, "PCM_U8": 1,
    "PCM_16": 2,
    "PCM_24": 3,
    "PCM_32": 4, "FLOAT": 4,
    "DOUBLE": 8,
}


def read_wav_info(path: Path) -> dict | None:
    try:
        info = sf.info(str(path))
        bps  = _SUBTYPE_BYTES.get(info.subtype, 2)
        return {
            "sr":            info.samplerate,
            "n_channels":    info.channels,
            "total_frames":  info.frames,
            "duration":      info.duration,
            "subtype":       info.subtype,
            "bytes_per_frame": info.channels * bps,
        }
    except Exception:
        return None


def estimate_savings(info: dict, max_seconds: float) -> int:
    """Bytes removed by trimming, estimated from metadata (no audio read needed)."""
    max_frames    = int(info["sr"] * max_seconds)
    excess_frames = max(0, info["total_frames"] - max_frames)
    return excess_frames * info["bytes_per_frame"]


def random_start_frame(info: dict, max_seconds: float, rng: random.Random) -> int:
    max_frames = int(info["sr"] * max_seconds)
    max_start  = info["total_frames"] - max_frames
    return int(rng.uniform(0, max_start))


def trim_wav(path: Path, info: dict, max_seconds: float, start_frame: int) -> int:
    """Random-crop path to max_seconds in-place. Returns actual bytes saved."""
    max_frames = int(info["sr"] * max_seconds)
    if info["total_frames"] <= max_frames:
        return 0

    data, sr = sf.read(str(path), start=start_frame, frames=max_frames, dtype="float64")
    original_size = path.stat().st_size
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), data, sr, subtype=info["subtype"])
    tmp.replace(path)
    return original_size - path.stat().st_size


def main():
    parser = argparse.ArgumentParser(
        description="Trim WAV files in-place to a maximum duration.",
    )
    parser.add_argument("dirs", nargs="+", type=Path,
                        help="Directory (or directories) to scan recursively")
    parser.add_argument("--max-duration", type=float, default=30.0, metavar="SECS",
                        help="Maximum duration in seconds (default: 30)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would be trimmed without changing files")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for crop start positions (default: 42)")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    wav_files = []
    for d in args.dirs:
        wav_files.extend(sorted(d.rglob("*.wav")))

    print(f"Scanning {len(wav_files)} WAV files "
          f"(max duration: {args.max_duration}s)...\n")

    trimmed     = 0
    errors      = 0
    bytes_saved = 0
    total_bytes = 0

    for path in tqdm(wav_files, desc="Checking"):
        info = read_wav_info(path)
        if info is None:
            tqdm.write(f"  error reading: {path}")
            errors += 1
            continue

        total_bytes += path.stat().st_size

        if info["duration"] <= args.max_duration:
            continue

        savings     = estimate_savings(info, args.max_duration)
        start_frame = random_start_frame(info, args.max_duration, rng)
        start_secs  = start_frame / info["sr"]

        if args.dry_run:
            tqdm.write(
                f"  {path.name}  "
                f"{info['duration']:.1f}s → {args.max_duration}s  "
                f"start={start_secs:.1f}s  "
                f"(-{savings / 1024 / 1024:.1f} MB)"
            )
            bytes_saved += savings
            trimmed += 1
        else:
            saved = trim_wav(path, info, args.max_duration, start_frame)
            bytes_saved += saved
            trimmed += 1
            tqdm.write(
                f"  {path.name}  "
                f"{info['duration']:.1f}s → {args.max_duration}s  "
                f"start={start_secs:.1f}s  "
                f"(-{saved / 1024 / 1024:.1f} MB)"
            )

    def fmt(b): return f"{b / 1024 / 1024:.1f} MB ({b / 1024 / 1024 / 1024:.2f} GB)"

    print(f"\n{'=' * 50}")
    action = "Would trim" if args.dry_run else "Trimmed"
    print(f"{action}:      {trimmed} / {len(wav_files)} files")
    print(f"Space saved: {fmt(bytes_saved)}")
    if total_bytes:
        print(f"Total scanned: {fmt(total_bytes)}")
        pct = bytes_saved / total_bytes * 100
        print(f"Reduction:     {pct:.1f}%")
    if errors:
        print(f"Errors:        {errors} files could not be read")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
