"""
Detect "fake" 48 kHz files: WAVs that Freesound *reports* as 48 kHz but whose
audio was actually resampled up from a lower rate before upload.

Method (spectral brick-wall detection)
--------------------------------------
A genuinely native 48 kHz recording has (content-dependent) energy tapering
toward the ~24 kHz Nyquist. A file upsampled from a lower rate has NO real
energy above the original Nyquist -- the resampler's anti-imaging filter leaves
a sharp "brick wall" cliff, above which only numerical noise remains.

For each file we build a *max spectral envelope* (per-frequency-bin maximum
magnitude across all STFT frames). Taking the max over time is robust to silence
and quiet passages -- it reveals the highest frequency the signal EVER reaches.
From it we measure:
  * cutoff_hz  -- occupied bandwidth: highest freq within THRESH_DB of the peak
  * floor_db   -- energy in the top 5%% of the band (22.8-24 kHz), rel. to peak.
                  Very low => dead band above the cutoff => clean low-pass.

Verdict (see classify()):
  native        occupied bw reaches ~Nyquist -> genuine full-band 48k.
  resampled     dead top band AND the content edge snaps to a STANDARD downsample
                Nyquist (22050/16000/11025/8000 Hz) -> *provable* upsample.
  bandlimited   dead top band but at a non-standard edge -> most likely genuinely
                band-limited native content; cannot be proven a resample.
  inconclusive  low bandwidth but top band not dead -> undetermined.

Since the downloaded set is already lossless WAV (bitdepth-filtered at download),
a dead top band is a numerical zero region, not a lossy-codec low-pass -- which is
what lets us separate provable upsamples from merely band-limited content.

Validated on synthetic ground truth: ideal-lowpassed copies of native files are
always caught (never mislabelled native); true natives are never flagged.

Outputs a per-file CSV and a cutoff-frequency histogram (PNG if matplotlib is
available, always as text).
"""

import argparse
import csv
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
DEFAULT_SUBSETS = ["BSD35k_48k", "BSD10k_48k", "FSL10K_48k"]

# --- analysis params (overridable via CLI) ---
N_FFT = 4096
HOP = 2048
MAX_SECONDS = 120.0        # cap analysis length to bound cost on long files
THRESH_DB = 60.0           # occupied-bandwidth threshold below peak
FLOOR_DB = -110.0          # top-band level (rel peak) below which = numerically
                           # "dead" -> lossless resample. Validation: true natives
                           # bottom out ~-80..-95 dB, resamples hit -160..-173 dB,
                           # so -110 cleanly separates without flagging quiet-HF natives.
NATIVE_HZ = 23000.0        # occupied bw at/above this => native full-band 48k
SMOOTH_HZ = 200.0          # moving-average smoothing of the envelope
SNAP_TOL_HZ = 350.0        # content edge must land this close to a standard
                           # downsample Nyquist to count as a *provable* upsample

# Standard downsample Nyquist (Hz) -> source sample rate it implies. A content
# edge sitting exactly here is the tell-tale of resample-before-upload.
STD_NYQ = {22050: 44100, 16000: 32000, 11025: 22050, 8000: 16000}

_HANN = np.hanning(N_FFT).astype(np.float32)
_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / 48000.0)  # on-disk SR is always 48k here


def max_spectral_envelope(x, sr):
    """Per-bin max magnitude across framed STFT. x mono float32."""
    n = len(x)
    if n < N_FFT:
        x = np.pad(x, (0, N_FFT - n))
        n = N_FFT
    n_frames = 1 + (n - N_FFT) // HOP
    # strided frames (view) -> windowed rFFT magnitude, reduced with max over time
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    env = np.zeros(N_FFT // 2 + 1, dtype=np.float64)
    # chunk to keep memory bounded on very long files
    for start in range(0, n_frames, 512):
        block = x[idx[start:start + 512]] * _HANN
        mag = np.abs(np.fft.rfft(block, axis=1))
        env = np.maximum(env, mag.max(axis=0))
    return env


def analyze(env, sr):
    """Return dict of spectral features from a max envelope."""
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / sr)
    nyq = sr / 2.0
    peak = env.max()
    if peak <= 0:
        return None
    env_db = 20.0 * np.log10(env / peak + 1e-12)

    # smooth over ~SMOOTH_HZ so single-bin spikes/dither don't set the cutoff
    win = max(1, int(round(SMOOTH_HZ / (sr / N_FFT))))
    if win > 1:
        kern = np.ones(win) / win
        env_db_s = np.convolve(env_db, kern, mode="same")
    else:
        env_db_s = env_db

    # occupied bandwidth: highest freq within THRESH_DB of peak (content extent)
    above = np.where(env_db_s >= -THRESH_DB)[0]
    cutoff_hz = float(freqs[above[-1]]) if len(above) else 0.0

    # level in the top 5% of the band -- is it a numerically dead band?
    top = freqs >= 0.95 * nyq
    floor_db = float(np.median(env_db[top])) if top.any() else 0.0

    return dict(cutoff_hz=round(cutoff_hz, 1),
                floor_db=round(floor_db, 1))


def classify(feat):
    """Return (verdict, inferred_src_sr) from robust features only.

    Verdicts:
      native        occupied bw reaches ~Nyquist -> genuine full-band 48k.
      resampled     content ends early AND the top band is numerically dead AND
                    the content edge snaps to a STANDARD downsample Nyquist
                    (22050/16000/11025/8000 Hz) within TOL -> provable upsample.
                    (A native recording whose content ends *exactly* at 22.05 kHz
                    is very unlikely; that edge is the signature of 44.1k->48k.)
      bandlimited   dead top band but the edge is at a non-standard frequency ->
                    most likely genuinely band-limited native content (sub-bass,
                    hum, muffled FX). Cannot be proven a resample from spectrum.
      inconclusive  low bandwidth but the top band is NOT dead (quiet HF or
                    broadband noise) -> undetermined.
    """
    if feat is None:
        return "silent", ""
    c, f = feat["cutoff_hz"], feat["floor_db"]
    if c >= NATIVE_HZ:
        return "native", ""
    if f >= FLOOR_DB:
        return "inconclusive", ""
    # dead top band -> not full-band 48k; is the edge a standard Nyquist?
    dist, nyq = min((abs(c - n), n) for n in STD_NYQ)
    if dist <= SNAP_TOL_HZ:
        return "resampled", float(STD_NYQ[nyq])
    return "bandlimited", ""


def process(path):
    try:
        x, sr = sf.read(path, always_2d=True, dtype="float32")
    except Exception as e:
        return dict(path=path, error=str(e))
    if sr <= 0 or x.shape[0] == 0:
        return dict(path=path, error="empty")
    x = x.mean(axis=1)  # mono mixdown
    if len(x) > int(MAX_SECONDS * sr):
        x = x[: int(MAX_SECONDS * sr)]
    env = max_spectral_envelope(x, sr)
    feat = analyze(env, sr)
    verdict, inferred = classify(feat)
    return dict(path=path, on_disk_sr=sr, feat=feat,
                verdict=verdict, inferred_src_sr=inferred)


def load_cache(subset):
    p = DATA / subset / "api_metadata_cache.json"
    return json.load(open(p)) if p.exists() else {}


def collect_files(subsets):
    files = []
    for s in subsets:
        adir = DATA / s / "audio"
        if not adir.exists():
            print(f"  (skip {s}: no audio dir)")
            continue
        cache = load_cache(s)
        for f in sorted(adir.rglob("*.wav")):
            sid = f.stem
            files.append((str(f), s, cache.get(sid, {})))
    return files


def text_hist(cutoffs, width=50):
    edges = list(range(0, 25000, 1000))
    counts = Counter(min(int(c // 1000) * 1000, 24000) for c in cutoffs)
    mx = max(counts.values()) if counts else 1
    print("\ncutoff-frequency histogram (kHz):")
    for e in edges:
        n = counts.get(e, 0)
        bar = "#" * int(width * n / mx)
        print(f"  {e//1000:2d}-{e//1000+1:2d}k | {bar:<{width}} {n}")


def save_png(cutoffs, verdicts, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("  (matplotlib not installed -> skipping PNG; text histogram above)")
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(np.array(cutoffs) / 1000.0, bins=np.arange(0, 24.5, 0.5),
            color="#4c72b0", edgecolor="white", log=True)
    # dashed lines where a standard downsample would place the brick wall
    for hz, lbl in [(22.05, "from 44.1k"), (16, "from 32k"),
                    (11.025, "from 22.05k"), (8, "from 16k")]:
        ax.axvline(hz, color="#c44e52", ls="--", lw=1)
        ax.text(hz, ax.get_ylim()[1], lbl, rotation=90,
                va="top", ha="right", fontsize=8, color="#c44e52")
    ax.axvspan(23, 24.5, color="#55a868", alpha=0.12)
    ax.text(23.75, ax.get_ylim()[1], "native\nfull-band", ha="center",
            va="top", fontsize=8, color="#55a868")
    ax.set_xlabel("occupied bandwidth / cutoff frequency (kHz)")
    ax.set_ylabel("files (log scale)")
    ax.set_title(f"Reported-48k occupied-bandwidth distribution (n={len(cutoffs)})")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"  saved figure -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsets", nargs="+", default=DEFAULT_SUBSETS)
    ap.add_argument("--out-csv", default=str(REPO / "data" / "native_48k_report.csv"))
    ap.add_argument("--out-png", default=str(REPO / "data" / "native_48k_hist.png"))
    ap.add_argument("--limit", type=int, default=0, help="analyze only first N files (trial run)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    files = collect_files(args.subsets)
    if args.limit:
        files = files[: args.limit]
    print(f"Analyzing {len(files)} WAV files with {args.workers} workers\n")

    rows, verdicts, cutoffs, errors = [], Counter(), [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process, p): (p, s, m) for p, s, m in files}
        for fut in tqdm(as_completed(futs), total=len(futs)):
            p, subset, meta = futs[fut]
            r = fut.result()
            sid = Path(p).stem
            if r.get("error"):
                errors.append((sid, r["error"]))
                continue
            feat, v = r["feat"], r["verdict"]
            verdicts[v] += 1
            row = dict(sound_id=sid, subset=subset,
                       type=meta.get("type", ""), bitdepth=meta.get("bitdepth", ""),
                       duration=meta.get("duration", ""), on_disk_sr=r["on_disk_sr"],
                       cutoff_hz=feat["cutoff_hz"] if feat else "",
                       floor_db=feat["floor_db"] if feat else "",
                       inferred_src_sr=r["inferred_src_sr"],
                       verdict=v)
            rows.append(row)
            if feat:
                cutoffs.append(feat["cutoff_hz"])

    if rows:
        with open(args.out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {len(rows)} rows -> {args.out_csv}")

    n = sum(verdicts.values()) or 1
    print("\n" + "=" * 46)
    print("VERDICT SUMMARY")
    print("=" * 46)
    labels = {"native": "native (full-band)",
              "resampled": "resampled (provable)",
              "bandlimited": "bandlimited (ambiguous)",
              "inconclusive": "inconclusive",
              "silent": "silent"}
    for v in ["native", "resampled", "bandlimited", "inconclusive", "silent"]:
        c = verdicts.get(v, 0)
        print(f"  {labels[v]:<24}: {c:>6}  ({100*c/n:5.1f}%)")
    if errors:
        print(f"  {'read-errors':<24}: {len(errors):>6}")

    # inferred source SR breakdown for the provable resampled ones
    res_src = Counter(r["inferred_src_sr"] for r in rows if r["verdict"] == "resampled")
    if res_src:
        print("\ninferred original sample rate of PROVABLE resampled files:")
        for sr_, c in sorted(res_src.items(), key=lambda x: -x[1]):
            print(f"  {int(sr_):>6} Hz : {c}")

    if cutoffs:
        text_hist(cutoffs)
        save_png(cutoffs, verdicts, args.out_png)


if __name__ == "__main__":
    main()
