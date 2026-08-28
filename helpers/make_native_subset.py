#!/usr/bin/env python3
"""
Build a "true 48 kHz" subset from files already downloaded.

Reads the per-file verdicts produced by detect_fake_48k.py
(data/native_48k_report.csv) and materialises only the files whose audio is
genuinely full-band 48 kHz into a parallel tree:

    data/<subset>_native/
      audio/<same relative path as the source>
      native_manifest.csv     the report rows kept, plus source/target paths

By default only `native` verdicts are kept (occupied bandwidth reaching
~Nyquist). `resampled` (provable upsamples), `bandlimited`, `inconclusive` and
`silent` are excluded. Use --include to widen that, e.g. to keep band-limited
files whose content still reaches near 48k territory:

    --include native bandlimited --min-cutoff 20000

Files are symlinked by default -- the subset costs no extra disk and stays in
sync with the source tree. Use --mode copy for a standalone, movable dataset,
or --mode hardlink for a no-duplication tree of real files.

NOTE on symlink/hardlink + trim_audio.py: both modes alias the same bytes, so
trimming one tree in-place also changes the other. Use --mode copy if the
subset needs to diverge from the source.

--exclude-subsets drops any sound already present in another subset. The three
sources are independent datasets drawn from the same site, so the same upload
can be in two of them (see helpers/check_overlap.py); a combined dataset split
per-subset would then leak the same audio into both sides. Excluding gives a
tree guaranteed disjoint from the named subsets:

    --subsets FSL10K_48k --exclude-subsets BSD10k_48k BSD35k_48k \
        --suffix _native_unique

Rebuilding into an existing directory prunes files that are no longer in the
keep set, so the tree always matches its manifest. --no-prune leaves them.

Usage:
  python helpers/make_native_subset.py                          # all subsets in the report
  python helpers/make_native_subset.py --subsets FSL10K_48k
  python helpers/make_native_subset.py --subsets FSL10K_48k --mode copy
  python helpers/make_native_subset.py --include native bandlimited --min-cutoff 20000
  python helpers/make_native_subset.py --dry-run
"""

import argparse
import csv
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
DEFAULT_REPORT = DATA / "native_48k_report.csv"
SUFFIX = "_native"


def load_report(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(
            f"report not found: {path}\n"
            "run helpers/detect_fake_48k.py first to generate the verdicts."
        )
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def index_audio(subset: str) -> dict[str, Path]:
    """sound_id -> source wav path (BSD nests by class, FSL10K/ids are flat)."""
    adir = DATA / subset / "audio"
    if not adir.exists():
        return {}
    return {p.stem: p for p in adir.rglob("*.wav")}


def subset_ids(subset: str) -> set[str]:
    """Every Freesound id in a subset, by leading digit run of the filename.

    Not index_audio(): the raw FSL10K tree names files <id>_<analysis>.<ext>.wav,
    so keying on Path.stem would match nothing and silently exclude nothing.
    """
    adir = DATA / subset / "audio"
    if not adir.exists():
        return set()
    ids = set()
    for p in adir.rglob("*.wav"):
        m = re.match(r"(\d+)", p.name)
        if m:
            ids.add(m.group(1))
    return ids


def keep(row: dict, include: set[str], min_cutoff: float) -> bool:
    if row["verdict"] not in include:
        return False
    # a cutoff floor only makes sense for the non-native verdicts; native files
    # already reach ~Nyquist by definition, and blank cutoffs (silent) fail out.
    if min_cutoff > 0 and row["verdict"] != "native":
        try:
            return float(row["cutoff_hz"]) >= min_cutoff
        except (TypeError, ValueError):
            return False
    return True


def materialise(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    if mode == "symlink":
        # relative target so the whole data/ tree stays movable as a unit
        dst.symlink_to(Path(os.path.relpath(src, dst.parent)))
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default=str(DEFAULT_REPORT),
                    help="verdict CSV from detect_fake_48k.py")
    ap.add_argument("--subsets", nargs="+",
                    help="subsets to build (default: every subset in the report)")
    ap.add_argument("--include", nargs="+", default=["native"],
                    help="verdicts to keep (default: native only). detect_fake_48k emits "
                         "native/bandlimited/inconclusive/resampled/silent; a CSV from "
                         "spectrogram_browser.export_verified() also has rejected/unsure")
    ap.add_argument("--min-cutoff", type=float, default=0.0,
                    help="Hz floor on occupied bandwidth, applied to non-native verdicts")
    ap.add_argument("--exclude-subsets", nargs="+", default=[], metavar="SUBSET",
                    help="drop sounds that also appear in these subsets (dedup across "
                         "datasets, e.g. --exclude-subsets BSD10k_48k BSD35k_48k)")
    ap.add_argument("--no-prune", action="store_true",
                    help="keep files already in the output dir that fell out of the keep set")
    ap.add_argument("--mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    ap.add_argument("--suffix", default=SUFFIX,
                    help=f"output dir suffix, data/<subset><suffix>/ (default: {SUFFIX})")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = load_report(Path(args.report))
    include = set(args.include)
    subsets = args.subsets or sorted({r["subset"] for r in rows})

    unknown = include - {r["verdict"] for r in rows}
    if unknown:
        print(f"warning: --include {', '.join(sorted(unknown))} matches no rows in the report")

    by_subset = defaultdict(list)
    for r in rows:
        if r["subset"] in subsets:
            by_subset[r["subset"]].append(r)

    excluded_ids: set[str] = set()
    for s in args.exclude_subsets:
        got = subset_ids(s)
        if not got:
            print(f"warning: --exclude-subsets {s} has no audio on disk, excludes nothing")
        excluded_ids |= got

    print(f"report: {args.report} ({len(rows)} rows)")
    print(f"keeping verdicts: {', '.join(sorted(include))}"
          + (f"  (non-native cutoff >= {args.min_cutoff:.0f} Hz)" if args.min_cutoff else ""))
    if args.exclude_subsets:
        print(f"excluding ids from: {', '.join(args.exclude_subsets)} "
              f"({len(excluded_ids)} ids)")
    print(f"mode: {args.mode}{'  [DRY RUN]' if args.dry_run else ''}\n")

    grand = Counter()
    for subset in subsets:
        srows = by_subset.get(subset, [])
        if not srows:
            print(f"{subset}: no rows in report -- skipped")
            continue
        src_index = index_audio(subset)
        out_dir = DATA / f"{subset}{args.suffix}"

        kept, missing, verdicts = [], [], Counter()
        dropped_dupe = 0
        for r in srows:
            verdicts[r["verdict"]] += 1
            if not keep(r, include, args.min_cutoff):
                continue
            if r["sound_id"] in excluded_ids:
                dropped_dupe += 1
                continue
            src = src_index.get(r["sound_id"])
            if src is None:
                missing.append(r["sound_id"])
                continue
            rel = src.relative_to(DATA / subset / "audio")
            dst = out_dir / "audio" / rel
            if not args.dry_run:
                materialise(src, dst, args.mode)
            kept.append({**r, "src_path": str(src.relative_to(REPO)),
                         "subset_path": str(dst.relative_to(REPO))})

        # a rebuild with different verdicts or exclusions leaves the files that
        # dropped out behind; without this the tree overstates its own manifest
        stale = []
        adir = out_dir / "audio"
        if adir.is_dir() and not args.no_prune:
            wanted = {Path(r["subset_path"]) for r in kept}
            stale = [p for p in sorted(adir.rglob("*.wav"))
                     if p.relative_to(REPO) not in wanted]
            if not args.dry_run:
                for p in stale:
                    p.unlink()

        if kept and not args.dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            man = out_dir / "native_manifest.csv"
            with open(man, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(kept[0].keys()))
                w.writeheader()
                w.writerows(kept)

        n = len(srows)
        print(f"{subset}: kept {len(kept)}/{n} ({100 * len(kept) / n:.1f}%) -> "
              f"{out_dir.relative_to(REPO)}/audio/")
        dropped = {v: c for v, c in verdicts.items() if v not in include}
        if dropped:
            print("  dropped: " + ", ".join(f"{v}={c}" for v, c in
                                            sorted(dropped.items(), key=lambda x: -x[1])))
        if dropped_dupe:
            print(f"  dropped {dropped_dupe} already in "
                  f"{', '.join(args.exclude_subsets)}")
        if stale:
            verb = "would prune" if args.dry_run else "pruned"
            print(f"  {verb} {len(stale)} file(s) left from an earlier build")
        if missing:
            print(f"  WARNING {len(missing)} in report but not on disk: "
                  f"{', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}")
        grand["kept"] += len(kept)
        grand["total"] += n
        grand["missing"] += len(missing)

    if len(subsets) > 1 and grand["total"]:
        print(f"\ntotal: kept {grand['kept']}/{grand['total']} "
              f"({100 * grand['kept'] / grand['total']:.1f}%)")
    if grand["missing"]:
        print(f"missing on disk: {grand['missing']} "
              "(re-run detect_fake_48k.py if the audio tree changed)")


if __name__ == "__main__":
    main()
