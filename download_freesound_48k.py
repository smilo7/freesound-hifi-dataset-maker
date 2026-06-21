#!/usr/bin/env python3
"""
Download native-48kHz WAV files from Freesound.

Supports three input sources:
  bsd     — Broad Sound Dataset metadata CSV (structured class taxonomy)
  fsl10k  — Freesound Loop Dataset (FSL10K) metadata JSON
  ids     — Plain list of Freesound IDs (file or inline)

Usage:
  python download_freesound_48k.py --source bsd \
      --metadata data/BSD10k_48k/metadata_original/BSD10k_metadata.csv \
      --output-dir data/BSD10k_48k [--check-only] [--balance 200]

  python download_freesound_48k.py --source fsl10k \
      --data-dir data/FSL10K --output-dir data/FSL10K_48k [--check-only]

  python download_freesound_48k.py --source ids \
      --ids-file my_ids.txt --output-dir data/custom_48k [--check-only]

  python download_freesound_48k.py --source ids \
      --ids 123456,789012,345678 --output-dir data/custom_48k
"""

import os
import sys
import csv
import json
import time
import argparse
import random
from pathlib import Path
from collections import Counter, defaultdict

import requests
import soundfile as sf
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CLIENT_ID     = os.getenv("FS_CLIENT_ID")
CLIENT_SECRET = os.getenv("FS_CLIENT_SECRET")
BASE_URL      = "https://freesound.org/apiv2"
TOKEN_FILE    = Path(__file__).parent / ".fs_token.json"

TARGET_SR  = 48000
BATCH_SIZE = 100


# ---------------------------------------------------------------------------
# Rate-limit handling
# ---------------------------------------------------------------------------

class DailyLimitError(Exception):
    """Raised when the Freesound daily request quota is exhausted."""


def handle_429(r: requests.Response, context: str) -> int:
    """Return seconds to sleep for a per-minute throttle, or raise DailyLimitError.

    Freesound returns two distinct 429 flavours: a per-minute throttle (retry
    after N seconds) and a daily quota hit (no point sleeping — raise instead).
    """
    detail = ""
    try:
        detail = r.json().get("detail", "")
    except ValueError:
        pass

    if "day" in detail.lower():
        raise DailyLimitError(detail or r.text.strip())

    retry_after = r.headers.get("Retry-After")
    try:
        wait = int(retry_after)
    except (TypeError, ValueError):
        wait = 60
    tqdm.write(f"  429 on {context}: {detail or 'throttled'} -> sleeping {wait}s")
    return wait


# ---------------------------------------------------------------------------
# Auth (OAuth2)
# ---------------------------------------------------------------------------

def _save_token(data: dict):
    data["expires_at"] = time.time() + data.get("expires_in", 86400)
    with open(TOKEN_FILE, "w") as f:
        json.dump(data, f)


def _try_refresh(refresh_tok: str) -> str | None:
    r = requests.post(
        f"{BASE_URL}/oauth2/access_token/",
        data={
            "client_id":     CLIENT_ID,
            "client_secret": CLIENT_SECRET,
            "grant_type":    "refresh_token",
            "refresh_token": refresh_tok,
        },
        timeout=30,
    )
    if r.status_code != 200:
        return None
    data = r.json()
    _save_token(data)
    return data["access_token"]


def authenticate() -> str:
    if TOKEN_FILE.exists():
        with open(TOKEN_FILE) as f:
            stored = json.load(f)
        if time.time() < stored.get("expires_at", 0) - 120:
            return stored["access_token"]
        if "refresh_token" in stored:
            tok = _try_refresh(stored["refresh_token"])
            if tok:
                print("Token refreshed.")
                return tok

    auth_url = (
        f"https://freesound.org/apiv2/oauth2/authorize/"
        f"?client_id={CLIENT_ID}&response_type=code"
    )
    print("\nOpen this URL in your browser and authorize the app:")
    print(f"\n  {auth_url}\n")
    print("After approving, copy the 'code' from the redirect URL.")
    code = input("Paste the code here: ").strip()

    r = requests.post(
        f"{BASE_URL}/oauth2/access_token/",
        data={
            "client_id":     CLIENT_ID,
            "client_secret": CLIENT_SECRET,
            "grant_type":    "authorization_code",
            "code":          code,
        },
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    _save_token(data)
    print("Token saved.\n")
    return data["access_token"]


# ---------------------------------------------------------------------------
# API layer
# ---------------------------------------------------------------------------

def fetch_metadata_batch(sound_ids: list[int], access_token: str) -> dict[int, dict]:
    """Fetch samplerate/bitdepth/type/etc for up to BATCH_SIZE IDs in one request."""
    id_filter = "id:(" + " OR ".join(str(i) for i in sound_ids) + ")"
    results = {}
    page = 1
    while True:
        r = requests.get(
            f"{BASE_URL}/search/text/",
            headers={"Authorization": f"Bearer {access_token}"},
            params={
                "query":     "",
                "filter":    id_filter,
                "fields":    "id,samplerate,bitdepth,type,filesize,duration",
                "page":      page,
                "page_size": BATCH_SIZE,
            },
            timeout=30,
        )
        if r.status_code == 429:
            time.sleep(handle_429(r, f"metadata batch (page {page})"))
            continue
        r.raise_for_status()
        data = r.json()
        for item in data.get("results", []):
            results[item["id"]] = {
                "samplerate": item.get("samplerate"),
                "bitdepth":   item.get("bitdepth"),
                "type":       item.get("type"),
                "filesize":   item.get("filesize"),
                "duration":   item.get("duration"),
            }
        if not data.get("next") or len(results) >= len(sound_ids):
            break
        page += 1
    return results


def load_cache(cache_file: Path) -> dict[int, dict]:
    if not cache_file.exists():
        return {}
    with open(cache_file) as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def save_cache(cache: dict[int, dict], cache_file: Path):
    with open(cache_file, "w") as f:
        json.dump({str(k): v for k, v in cache.items()}, f)


def fetch_all_metadata(
    sound_ids: list[int],
    access_token: str,
    cache_file: Path,
) -> dict[int, dict]:
    cache   = load_cache(cache_file)
    missing = [sid for sid in sound_ids if sid not in cache]

    if not missing:
        print(f"All {len(sound_ids)} IDs found in cache.")
        return cache

    print(f"Fetching API metadata for {len(missing)} sounds "
          f"({len(sound_ids) - len(missing)} already cached)...")

    batches = [missing[i:i + BATCH_SIZE] for i in range(0, len(missing), BATCH_SIZE)]
    found = 0
    for batch in tqdm(batches, desc="Metadata batches"):
        try:
            results = fetch_metadata_batch(batch, access_token)
            cache.update(results)
            found += len(results)
        except DailyLimitError as e:
            save_cache(cache, cache_file)
            print(f"\nDaily request quota exhausted: {e}")
            print(f"Progress saved ({found} fetched this run). Resume after quota resets.")
            raise SystemExit(1)
        except requests.HTTPError as e:
            print(f"  batch error: {e}")
        save_cache(cache, cache_file)
        time.sleep(1.1)
    print(f"Found {found}/{len(missing)} on Freesound "
          f"({len(missing) - found} not found/removed).")
    return cache


def download_sound(
    sound_id: int,
    out_path: Path,
    access_token: str,
    max_retries: int = 5,
    max_seconds: float = 120.0,
) -> bool:
    for attempt in range(max_retries):
        try:
            r = requests.get(
                f"{BASE_URL}/sounds/{sound_id}/download/",
                headers={"Authorization": f"Bearer {access_token}"},
                stream=True,
                timeout=(10, 30),  # (connect, read-between-chunks)
            )
        except requests.exceptions.RequestException as e:
            tqdm.write(f"  network error on {sound_id} "
                       f"(attempt {attempt + 1}/{max_retries}): {e}")
            time.sleep(5 * (attempt + 1))
            continue

        if r.status_code == 429:
            # Raises DailyLimitError on daily-quota hit — propagates to caller.
            time.sleep(handle_429(r, f"download {sound_id} "
                                     f"(attempt {attempt + 1}/{max_retries})"))
            continue
        if r.status_code != 200:
            tqdm.write(f"  HTTP {r.status_code} on {sound_id}: {r.text[:200]}")
            return False

        out_path.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        try:
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(65536):
                    f.write(chunk)
                    if time.time() - start > max_seconds:
                        raise TimeoutError(f"exceeded {max_seconds:.0f}s wall-clock")
        except (requests.exceptions.RequestException, TimeoutError) as e:
            out_path.unlink(missing_ok=True)  # discard partial file
            tqdm.write(f"  transfer aborted on {sound_id} "
                       f"(attempt {attempt + 1}/{max_retries}): {e}")
            time.sleep(2)
            continue
        return True
    return False


# ---------------------------------------------------------------------------
# Source loaders
#
# Each returns list[dict] with at minimum:
#   sound_id  int   — Freesound ID
#   out_path  Path  — where the file should be saved
# Plus any source-specific metadata fields carried through to the output.
# ---------------------------------------------------------------------------

def load_bsd(csv_path: Path, out_dir: Path) -> list[dict]:
    """BSD metadata CSV → records with class taxonomy. Audio: audio/<class>/<id>.wav"""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    records = []
    for row in rows:
        sid = int(row["sound_id"])
        cls = row["class"]
        records.append({
            "sound_id":  sid,
            "out_path":  out_dir / "audio" / cls / f"{sid}.wav",
            "class":     cls,
            "class_top": row.get("class_top", ""),
            "class_idx": row.get("class_idx", ""),
            "uploader":  row.get("uploader", ""),
            "license":   row.get("license", ""),
            "title":     row.get("title", ""),
            "tags":      row.get("tags", ""),
        })
    print(f"BSD: loaded {len(records)} entries from {csv_path.name}")
    return records


def load_fsl10k(data_dir: Path, out_dir: Path) -> list[dict]:
    """FSL10K metadata.json → records with loop metadata. Audio: audio/<id>.wav"""
    meta_path = data_dir / "metadata.json"
    with open(meta_path) as f:
        raw = json.load(f)
    records = []
    for sid_str, info in raw.items():
        sid = int(sid_str)
        records.append({
            "sound_id": sid,
            "out_path": out_dir / "audio" / f"{sid}.wav",
            "title":    info.get("name", ""),
            "uploader": info.get("username", ""),
            "license":  info.get("license", ""),
            "tags":     ",".join(info.get("tags", [])),
            "bpm":      info.get("annotations", {}).get("bpm", ""),
        })
    print(f"FSL10K: loaded {len(records)} entries from {meta_path}")
    return records


def load_ids(ids_source: str | Path, out_dir: Path) -> list[dict]:
    """Plain ID list (file or comma-separated string) → minimal records. Audio: audio/<id>.wav"""
    path = Path(ids_source)
    if path.exists():
        text = path.read_text()
        ids  = [int(x.strip()) for x in text.replace(",", "\n").splitlines() if x.strip()]
        print(f"IDs: loaded {len(ids)} IDs from {path}")
    else:
        ids = [int(x.strip()) for x in str(ids_source).split(",") if x.strip()]
        print(f"IDs: loaded {len(ids)} IDs from inline list")
    return [
        {"sound_id": sid, "out_path": out_dir / "audio" / f"{sid}.wav"}
        for sid in ids
    ]


# ---------------------------------------------------------------------------
# Filter & balance
# ---------------------------------------------------------------------------

def filter_records(
    records: list[dict],
    cache: dict[int, dict],
    min_bitdepth: int | None,
) -> list[dict]:
    kept = []
    skip_sr = skip_bd = skip_type = skip_missing = 0

    for rec in records:
        meta = cache.get(rec["sound_id"])
        if meta is None:
            skip_missing += 1
            continue
        if meta.get("samplerate") != TARGET_SR:
            skip_sr += 1
            continue
        if meta.get("type", "").lower() != "wav":
            skip_type += 1
            continue
        if min_bitdepth and (meta.get("bitdepth") or 0) < min_bitdepth:
            skip_bd += 1
            continue
        kept.append({**rec, **meta})

    print(f"\nFilter results ({len(records)} sounds):")
    print(f"  Pass:            {len(kept)}")
    print(f"  Not 48kHz:       {skip_sr}")
    print(f"  Not WAV:         {skip_type}")
    print(f"  Missing/removed: {skip_missing}")
    if min_bitdepth:
        print(f"  Bit depth <{min_bitdepth}:    {skip_bd}")
    return kept


def apply_balance(records: list[dict], max_per_class: int, seed: int = 42) -> list[dict]:
    """Cap each BSD class at max_per_class files. No-op for sources without a class field."""
    if not records or "class" not in records[0]:
        print("Warning: --balance requires BSD source (class taxonomy). Skipping.")
        return records
    rng      = random.Random(seed)
    by_class: dict[str, list] = defaultdict(list)
    for rec in records:
        by_class[rec["class"]].append(rec)
    balanced = []
    for cls, items in sorted(by_class.items()):
        selected = rng.sample(items, min(len(items), max_per_class))
        balanced.extend(selected)
        print(f"  {cls}: {len(items)} → {len(selected)}")
    return balanced


# ---------------------------------------------------------------------------
# Summary & output metadata
# ---------------------------------------------------------------------------

def print_summary(records: list[dict], source: str):
    if source == "bsd" and records and "class" in records[0]:
        class_counts = Counter(r["class"] for r in records)
        top_counts   = Counter(r.get("class_top", "") for r in records)
        print("\n48kHz WAV breakdown by top-level class:")
        for cls, count in sorted(top_counts.items()):
            print(f"  {cls}: {count}")
        print(f"\nSecond-level classes "
              f"(min {min(class_counts.values())}, max {max(class_counts.values())}):")
        for cls, count in sorted(class_counts.items()):
            print(f"  {cls}: {count}")
    else:
        print(f"\nTotal 48kHz WAV files: {len(records)}")


def write_metadata(records: list[dict], out_path: Path, source: str):
    if source == "bsd":
        fieldnames = ["sound_id", "class", "class_idx", "class_top",
                      "uploader", "license", "title", "tags",
                      "samplerate", "bitdepth", "duration", "filesize"]
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
    else:
        serializable = [
            {k: v for k, v in r.items() if k != "out_path"}
            for r in records
        ]
        with open(out_path, "w") as f:
            json.dump(serializable, f, indent=2)
    print(f"Metadata written to {out_path}")


# ---------------------------------------------------------------------------
# Dataset info
# ---------------------------------------------------------------------------

def write_dataset_info(out_dir: Path, args, counts: dict):
    import datetime
    info = {
        "created":      datetime.datetime.now().isoformat(timespec="seconds"),
        "source":       args.source,
        "max_duration": args.max_duration,
        "min_bitdepth": args.min_bitdepth,
        "balance":      args.balance,
        "counts":       counts,
    }
    if args.source == "bsd":
        info["metadata_csv"] = str(args.metadata)
    elif args.source == "fsl10k":
        info["data_dir"] = str(args.data_dir)
    out_path = out_dir / "dataset_info.json"
    with open(out_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"Dataset info written to {out_path}")


# ---------------------------------------------------------------------------
# Audio utilities
# ---------------------------------------------------------------------------

def crop_wav(path: Path, max_seconds: float, seed: int = 0):
    """Random crop of max_seconds from path in-place. No-op if already short enough.

    start position is chosen uniformly at random using seed, so the same
    seed + sound always produces the same crop.
    """
    info = sf.info(str(path))
    max_frames = int(info.samplerate * max_seconds)
    if info.frames <= max_frames:
        return
    max_start = info.frames - max_frames
    start_frame = int(random.Random(seed).uniform(0, max_start))
    data, sr = sf.read(str(path), start=start_frame, frames=max_frames, dtype="float64")
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), data, sr, subtype=info.subtype)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Progress tracking
# ---------------------------------------------------------------------------

def load_progress(progress_file: Path) -> set[int]:
    if not progress_file.exists():
        return set()
    with open(progress_file) as f:
        return set(json.load(f))


def save_progress(ids: set[int], progress_file: Path):
    with open(progress_file, "w") as f:
        json.dump(list(ids), f)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Download native-48kHz WAV files from Freesound.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--source", choices=["bsd", "fsl10k", "ids"], required=True,
        help="Input source: bsd | fsl10k | ids",
    )

    # Source-specific args
    parser.add_argument("--metadata", type=Path,
                        help="[bsd] Path to BSD metadata CSV")
    parser.add_argument("--data-dir", type=Path,
                        help="[fsl10k] FSL10K data directory (contains metadata.json). "
                             "Defaults to data/FSL10K/")
    parser.add_argument("--ids-file", type=Path,
                        help="[ids] Text file with one Freesound ID per line")
    parser.add_argument("--ids", type=str,
                        help="[ids] Comma-separated Freesound IDs")

    # Shared args
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Root output directory")
    parser.add_argument("--check-only", action="store_true",
                        help="Fetch metadata and show stats, skip download")
    parser.add_argument("--min-bitdepth", type=int, default=None, metavar="N",
                        help="Only include files with bit depth >= N (e.g. 24)")
    parser.add_argument("--balance", type=int, default=None, metavar="N",
                        help="[bsd] Cap each class at N files (random sample)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for --balance (default: 42)")
    parser.add_argument("--max-duration", type=float, default=None, metavar="SECS",
                        help="Crop downloaded files to SECS seconds (e.g. 30)")
    args = parser.parse_args()

    if not CLIENT_ID or not CLIENT_SECRET:
        sys.exit(
            "Error: FS_CLIENT_ID and FS_CLIENT_SECRET must be set.\n"
            "Add them to a .env file or export them as environment variables.\n"
            "See .env.example for the expected format."
        )

    out_dir       = args.output_dir
    cache_file    = out_dir / "api_metadata_cache.json"
    progress_file = out_dir / ".downloaded.json"
    meta_ext      = "csv" if args.source == "bsd" else "json"
    metadata_out  = out_dir / f"metadata_48k.{meta_ext}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load records from source
    if args.source == "bsd":
        if not args.metadata:
            parser.error("--source bsd requires --metadata <path/to/BSD_metadata.csv>")
        records = load_bsd(args.metadata, out_dir)

    elif args.source == "fsl10k":
        data_dir = args.data_dir or (Path(__file__).parent / "data" / "FSL10K")
        records  = load_fsl10k(data_dir, out_dir)

    else:  # ids
        if not args.ids_file and not args.ids:
            parser.error("--source ids requires --ids-file <file> or --ids <id1,id2,...>")
        records = load_ids(args.ids_file or args.ids, out_dir)

    sound_ids = [r["sound_id"] for r in records]

    # Authenticate + fetch API metadata (cached per output-dir)
    access_token = authenticate()
    cache        = fetch_all_metadata(sound_ids, access_token, cache_file)

    # Filter to 48kHz native WAV
    kept = filter_records(records, cache, args.min_bitdepth)
    print_summary(kept, args.source)

    if args.check_only:
        print("\n--check-only: stopping before download.")
        write_dataset_info(out_dir, args, {"candidates": len(records), "passed_filter": len(kept)})
        return

    # Balance (BSD only)
    if args.balance:
        print(f"\nBalancing to max {args.balance} per class:")
        kept = apply_balance(kept, args.balance, args.seed)
        print(f"Total after balancing: {len(kept)}")

    # Write filtered metadata
    write_metadata(kept, metadata_out, args.source)

    # Download
    downloaded  = load_progress(progress_file)
    to_download = [r for r in kept if r["sound_id"] not in downloaded]
    print(f"\nDownloading {len(to_download)} files "
          f"({len(kept) - len(to_download)} already done)...")

    ok = fail = 0
    pbar = tqdm(to_download, desc="Downloading")
    for rec in pbar:
        sid      = rec["sound_id"]
        out_path = rec["out_path"]
        pbar.set_postfix_str(f"id={sid}")

        if out_path.exists():
            downloaded.add(sid)
            ok += 1
            continue

        try:
            success = download_sound(sid, out_path, access_token)
        except DailyLimitError as e:
            save_progress(downloaded, progress_file)
            print(f"\nDaily request quota exhausted: {e}")
            print(f"Progress saved ({ok} downloaded this run). Resume after quota resets.")
            raise SystemExit(1)

        if success:
            if args.max_duration and rec.get("duration", 0) > args.max_duration:
                crop_wav(out_path, args.max_duration, seed=sid)
            downloaded.add(sid)
            save_progress(downloaded, progress_file)
            ok += 1
        else:
            fail += 1
            tqdm.write(f"  failed: {sid}")

        time.sleep(0.2)

    print(f"\nDone. Downloaded: {ok}  Failed: {fail}")
    print(f"Audio saved to: {(out_dir / 'audio').resolve()}")
    write_dataset_info(out_dir, args, {
        "candidates":    len(records),
        "passed_filter": len(kept),
        "downloaded":    ok,
        "failed":        fail,
    })


if __name__ == "__main__":
    main()
