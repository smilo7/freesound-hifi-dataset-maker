"""
Scans all WAV files in the FSL10K audio folder and reports sample rate distribution.
"""

import wave
from pathlib import Path
from collections import Counter

AUDIO_DIR = Path(__file__).parent.parent / "data" / "FSL10K" / "audio" / "wav"
TARGET_SR = 48000


def get_sample_rate(filepath):
    try:
        with wave.open(str(filepath), "rb") as f:
            return f.getframerate()
    except Exception as e:
        return None


def main():
    wav_files = sorted(AUDIO_DIR.glob("*.wav"))
    total = len(wav_files)
    print(f"Scanning {total} WAV files in:\n  {AUDIO_DIR}\n")

    sr_counter = Counter()
    errors = []

    for i, path in enumerate(wav_files, 1):
        if i % 500 == 0 or i == total:
            print(f"  [{i}/{total}]", end="\r", flush=True)
        sr = get_sample_rate(path)
        if sr is None:
            errors.append(path.name)
        else:
            sr_counter[sr] += 1

    print()

    # Summary
    print("=" * 50)
    print("SAMPLE RATE SUMMARY")
    print("=" * 50)
    for sr, count in sorted(sr_counter.items(), key=lambda x: -x[1]):
        marker = " <-- TARGET" if sr == TARGET_SR else ""
        pct = count / total * 100
        print(f"  {sr:>6} Hz : {count:>5} files  ({pct:.1f}%){marker}")

    print("-" * 50)
    at_48k = sr_counter.get(TARGET_SR, 0)
    not_48k = total - at_48k - len(errors)
    print(f"  {'48000 Hz':<10}: {at_48k:>5} files  ({at_48k/total*100:.1f}%)")
    print(f"  {'Other SR':<10}: {not_48k:>5} files  ({not_48k/total*100:.1f}%)")
    if errors:
        print(f"  {'Errors':<10}: {len(errors):>5} files (could not be read)")
    print("=" * 50)

    if errors:
        print("\nFiles with read errors:")
        for name in errors:
            print(f"  {name}")


if __name__ == "__main__":
    main()
