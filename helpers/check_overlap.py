#!/usr/bin/env python3
"""
Find Freesound IDs that appear in more than one downloaded subset.

The three sources (BSD10k, BSD35k-CS, FSL10K) are independent datasets drawn
from the same site, so nothing stops the same upload from being in two of them.
Freesound IDs are global, so the filename stem IS the identity -- two subsets
holding <id>.wav hold the same original sound.

Why it matters: duplicates across subsets are a train/test leakage risk. Split a
combined dataset per-subset and the same audio can land on both sides. Split by
sound ID over the union instead, and the ids listed here are the ones to watch.

Same source does not always mean same bytes. trim_audio.py and the downloader's
--max-duration both take a RANDOM crop, seeded per file, so a long sound cropped
into two subsets gives two different 30 s windows of one recording. Those are
duplicate *sources* but distinct *audio* -- still leakage (same instrument, same
room), but not identical samples. The report separates the two cases:

  identical    byte-for-byte the same file
  same-length  equal duration, different bytes -- almost always different crops
  differing    different durations, e.g. one subset trimmed and the other not

Comparison cost is bounded: hashes are computed only for ids that actually
collide, not for the whole tree.

A subset and its own *_native derivative are skipped as a pair: the native tree
is built FROM the source tree, so every id in it collides by construction and
reporting that says nothing. Unrelated subsets are still compared across the
source/native divide.

Usage:
  python helpers/check_overlap.py                        # the source subsets
  python helpers/check_overlap.py --native               # the *_native subsets
  python helpers/check_overlap.py --all                  # both, minus derivative pairs
  python helpers/check_overlap.py --subsets BSD10k_48k FSL10K_48k
  python helpers/check_overlap.py --out data/overlap.csv
  python helpers/check_overlap.py --no-hash              # id-level only, no reads
"""

import argparse
import csv
import hashlib
import re
from itertools import combinations
from pathlib import Path

import soundfile as sf

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
SUFFIX = "_native"
CHUNK = 1 << 20


def is_derivative(a: str, b: str) -> bool:
    """True if one subset is the other's *_native tree -- overlap is guaranteed."""
    return a == b + SUFFIX or b == a + SUFFIX


def discover_subsets(native: bool | None = None) -> list[str]:
    """Subset dir names under data/ that hold an audio/ tree.

    native True -> only *_native, False -> only the source subsets, None -> both.
    """
    names = []
    for d in sorted(DATA.iterdir()):
        if not (d / "audio").is_dir():
            continue
        is_native = d.name.endswith("_native")
        if native is True and not is_native:
            continue
        if native is False and is_native:
            continue
        names.append(d.name)
    return names


def sound_id_of(path: Path) -> str | None:
    """Leading digit run of the filename -- the Freesound id.

    Downloaded trees name files <id>.wav, but the raw FSL10K distribution uses
    <id>_<analysis>.<origext>.wav (e.g. 433551_7052167.wav.wav), so keying on
    Path.stem would silently match nothing across the two.
    """
    m = re.match(r"(\d+)", path.name)
    return m.group(1) if m else None


def index_subset(subset: str) -> dict[str, Path]:
    """sound_id -> wav path. BSD nests by class, FSL10K and ids are flat."""
    adir = DATA / subset / "audio"
    if not adir.is_dir():
        return {}
    index: dict[str, Path] = {}
    for p in sorted(adir.rglob("*.wav")):
        sid = sound_id_of(p)
        if sid is not None:
            index.setdefault(sid, p)
    return index


def file_hash(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def duration(path: Path) -> float:
    try:
        return sf.info(str(path)).duration
    except Exception:
        return float("nan")


def compare(pa: Path, pb: Path, do_hash: bool) -> dict:
    """Classify one colliding pair. Resolves symlinks so *_native works."""
    ra, rb = pa.resolve(), pb.resolve()
    da, db = duration(ra), duration(rb)
    same_len = abs(da - db) < 0.01
    if not do_hash:
        # bytes were never read, so "identical" cannot be claimed or ruled out
        kind = "same-duration" if same_len else "differing"
    elif ra == rb or file_hash(ra) == file_hash(rb):
        kind = "identical"
    else:
        kind = "same-length" if same_len else "differing"
    return {"relation": kind, "duration_a": round(da, 3), "duration_b": round(db, 3),
            "bytes_a": ra.stat().st_size, "bytes_b": rb.stat().st_size}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsets", nargs="+",
                    help="subsets to compare (default: the source subsets under data/)")
    ap.add_argument("--native", action="store_true",
                    help="compare only the *_native subsets")
    ap.add_argument("--all", action="store_true",
                    help="compare source and *_native subsets together")
    ap.add_argument("--no-hash", action="store_true",
                    help="id-level comparison only; do not read audio to check bytes")
    ap.add_argument("--out", default=None, metavar="CSV",
                    help="write one row per overlapping id here")
    args = ap.parse_args()

    if args.native and args.all:
        raise SystemExit("--native and --all are mutually exclusive")
    which = None if args.all else (True if args.native else False)
    subsets = args.subsets or discover_subsets(which)
    if len(subsets) < 2:
        raise SystemExit(f"need at least 2 subsets to compare, found: {subsets or 'none'}")

    index = {s: index_subset(s) for s in subsets}
    print("subsets:")
    for s in subsets:
        print(f"  {s:<24} {len(index[s]):6d} files")
    missing = [s for s in subsets if not index[s]]
    if missing:
        print(f"\nwarning: no wavs found in {', '.join(missing)}")

    do_hash = not args.no_hash
    rows, total_pairs, skipped = [], 0, []
    print("\noverlaps:")
    for a, b in combinations(subsets, 2):
        if is_derivative(a, b):
            skipped.append((a, b))
            continue
        shared = sorted(set(index[a]) & set(index[b]), key=int)
        if not shared:
            print(f"  {a} vs {b}: none")
            continue
        total_pairs += len(shared)
        kinds: dict[str, int] = {}
        for sid in shared:
            cmp = compare(index[a][sid], index[b][sid], do_hash)
            kinds[cmp["relation"]] = kinds.get(cmp["relation"], 0) + 1
            rows.append({"sound_id": sid, "subset_a": a, "subset_b": b,
                         "path_a": str(index[a][sid].relative_to(REPO)),
                         "path_b": str(index[b][sid].relative_to(REPO)), **cmp})
        detail = ", ".join(f"{k}={v}" for k, v in sorted(kinds.items(), key=lambda x: -x[1]))
        print(f"  {a} vs {b}: {len(shared)} shared ids  ({detail})")

    if skipped:
        print("  (skipped as derivative pairs: "
              + ", ".join(f"{a}/{b}" for a, b in skipped) + ")")

    union = set().union(*(set(index[s]) for s in subsets))
    summed = sum(len(index[s]) for s in subsets)
    print(f"\nunion: {len(union)} unique ids across {summed} files "
          f"({summed - len(union)} duplicated)")
    if skipped:
        print("note: with source and *_native subsets mixed, the duplicated count "
              "above counts each native file against its own source too")

    if rows and do_hash:
        crops = [r for r in rows if r["relation"] == "same-length"]
        if crops:
            print(f"note: {len(crops)} pair(s) share a duration but not their bytes -- "
                  "a different random crop of one recording, or the same audio re-encoded "
                  "(the raw FSL10K tree is converted from the original uploads):")
            for r in crops[:8]:
                print(f"  {r['sound_id']} ({r['duration_a']:.2f}s) "
                      f"{r['subset_a']} vs {r['subset_b']}")

    if args.out and rows:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {len(rows)} rows -> {out}")
    elif args.out:
        print("\nno overlaps to write")


if __name__ == "__main__":
    main()
