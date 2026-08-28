# Freesound 48kHz Dataset Maker

Download native-48kHz WAV files from [Freesound](https://freesound.org) using any of three input sources:

| Source | Description |
|--------|-------------|
| `bsd` | [Broad Sound Dataset](https://zenodo.org/records/19868804) metadata CSV — structured class taxonomy, two dataset versions |
| `fsl10k` | [Freesound Loop Dataset (FSL10K)](https://zenodo.org/records/3967852) metadata JSON — ~9.5k loops with BPM annotations |
| `ids` | Plain list of Freesound IDs — a file or comma-separated inline list |

The script queries the Freesound API for each sound's native sample rate and downloads only those that are 48kHz WAV. API responses are cached locally so the metadata fetch only runs once per output directory.

## Setup

Register a Freesound app at https://freesound.org/apiv2/apply/ to get a Client ID and Client Secret.

```bash
pip install requests tqdm python-dotenv
```

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
# then edit .env:
# FS_CLIENT_ID=your_client_id_here
# FS_CLIENT_SECRET=your_client_secret_here
```

`.env` is gitignored. Alternatively, export the variables directly in your shell — environment variables take priority over `.env`.

On first run, the script prints an OAuth2 authorization URL. Open it, approve the app, and paste the `code` from the redirect URL back into the terminal. The token is saved to `.fs_token.json` and auto-refreshed after that.

## Daily download limit

> ⚠️ Freesound caps authenticated API usage at roughly **2,000 requests per day**. Each metadata lookup *and* each file download counts against this quota, so fetching a full dataset will span **multiple days**.

The script is built for this: it caches API metadata (`api_metadata_cache.json`) and tracks completed downloads (`.downloaded.json`), so when the daily quota is hit it stops cleanly and saves progress. Just re-run the same command after the quota resets (≈24h) and it picks up exactly where it left off. Plan for several runs across several days when downloading BSD35k or other large sets.

## Usage

### BSD (Broad Sound Dataset)

Two versions are supported, included under their respective `data/<dataset>/metadata_original/` folders:

| Dataset | Total sounds | ~48kHz WAV |
|---------|-------------|------------|
| [BSD10k](https://zenodo.org/records/19868804) | 10,309 | ~2,100 |
| [BSD35k-CS](https://zenodo.org/records/19187100) | 33,829 | ~7,300 |

```bash
# Dry run — check how many pass before downloading
python download_freesound_48k.py --source bsd \
    --metadata data/BSD10k_48k/metadata_original/BSD10k_metadata.csv \
    --output-dir data/BSD10k_48k --check-only

# Download
python download_freesound_48k.py --source bsd \
    --metadata data/BSD10k_48k/metadata_original/BSD10k_metadata.csv \
    --output-dir data/BSD10k_48k

# With class balancing and 24-bit minimum
python download_freesound_48k.py --source bsd \
    --metadata data/BSD10k_48k/metadata_original/BSD10k_metadata.csv \
    --output-dir data/BSD10k_48k --balance 200 --min-bitdepth 24
```

BSD audio is organized by class: `audio/<class>/<id>.wav`. Classes follow the BSD taxonomy (e.g. `fx-o`, `ss-n`, `is-p`). See `BST_description.csv` for full names.

### FSL10K (Freesound Loop Dataset)

```bash
python download_freesound_48k.py --source fsl10k \
    --data-dir data/FSL10K --output-dir data/FSL10K_48k --check-only

python download_freesound_48k.py --source fsl10k \
    --data-dir data/FSL10K --output-dir data/FSL10K_48k
```

`--data-dir` defaults to `data/FSL10K/` if omitted. Audio saved flat: `audio/<id>.wav`.

### Custom ID list

```bash
# From a text file (one ID per line, or comma-separated)
python download_freesound_48k.py --source ids \
    --ids-file my_ids.txt --output-dir data/custom_48k

# Inline
python download_freesound_48k.py --source ids \
    --ids 123456,789012,345678 --output-dir data/custom_48k
```

Audio saved flat: `audio/<id>.wav`.

## Options

```
--check-only         Fetch metadata and show stats, skip download
--min-bitdepth N     Only include files with bit depth >= N (e.g. 24)
--max-duration SECS  Crop downloaded files to SECS seconds (e.g. 30)
--balance N          [bsd only] Cap each class at N files (random sample, seed 42)
--seed N             Random seed for --balance (default: 42)
```

## Output structure

All datasets live under `data/`. Each `--output-dir` (e.g. `data/BSD10k_48k`,
`data/BSD35k_48k`, `data/FSL10K_48k`) is laid out as:

```
data/<output-dir>/
  audio/                      downloaded WAV files
    <class>/<id>.wav          BSD (organized by class)
    <id>.wav                  FSL10K and IDs (flat)
  metadata_48k.csv            filtered metadata (BSD)
  metadata_48k.json           filtered metadata (FSL10K / IDs)
  api_metadata_cache.json     cached Freesound API responses
  .downloaded.json            download progress (for resuming)
```

The whole `data/` directory is gitignored.

## Helper scripts

Utilities live in `helpers/`:

**`helpers/trim_audio.py`** — trims already-downloaded WAV files in-place to a maximum duration (random crop), recursively scanning the given directories.
```bash
python helpers/trim_audio.py data/BSD10k_48k/audio --max-duration 30
python helpers/trim_audio.py data/FSL10K_48k/audio --max-duration 30 --dry-run
```

**`helpers/check_sample_rates.py`** — scans already-downloaded WAV files and reports the sample rate distribution. Useful for verifying a folder of files after download.
```bash
python helpers/check_sample_rates.py
```

**`helpers/detect_fake_48k.py`** — Freesound reports the *container* sample rate, so plenty of "48 kHz" uploads were actually resampled up from 44.1k or lower. This measures each file's real occupied bandwidth (max spectral envelope → brick-wall detection), writing `data/native_48k_report.csv` and a cutoff histogram.
```bash
python helpers/detect_fake_48k.py                       # all subsets
python helpers/detect_fake_48k.py --subsets FSL10K_48k --limit 200
```

| Verdict | Meaning |
|---------|---------|
| `native` | bandwidth reaches ~24 kHz — genuine full-band 48k |
| `resampled` | dead top band, edge snaps to a standard downsample Nyquist — provable upsample |
| `bandlimited` | dead top band at a non-standard edge — probably just band-limited content |
| `inconclusive` | low bandwidth but top band not dead |

Note that `--subsets X` **rewrites** the report with only `X` in it — re-run with no `--subsets` to rebuild them all.

**`helpers/make_native_subset.py`** — materialises a true-48kHz subset from those verdicts into `data/<subset>_native/audio/`, preserving the source layout (BSD stays class-nested) and writing a `native_manifest.csv` of what was kept. Symlinks by default, so the subset costs no extra disk.
```bash
python helpers/make_native_subset.py --dry-run              # preview counts
python helpers/make_native_subset.py                        # native only, all subsets
python helpers/make_native_subset.py --subsets FSL10K_48k --mode copy
python helpers/make_native_subset.py --include native bandlimited --min-cutoff 20000

# a tree disjoint from BSD: data/FSL10K_48k_native_unique/, 807 files
python helpers/make_native_subset.py --subsets FSL10K_48k \
    --exclude-subsets BSD10k_48k BSD35k_48k --suffix _native_unique
```

`--mode` is `symlink` (default), `hardlink`, or `copy`. Symlink and hardlink both alias the source bytes — running `trim_audio.py` over either tree changes both, so use `copy` if the subset needs to diverge. Rebuilding into an existing directory prunes files that fell out of the keep set, so the tree always matches its manifest; `--no-prune` leaves them.

**`helpers/check_overlap.py`** — the three sources are independent datasets drawn from the same site, so the
same upload can appear in two of them. This compares subsets by (global) Freesound ID and reports which
collisions are byte-identical and which are merely the same source — a different random crop, or a re-encode.
Duplicates are a train/test leakage risk: split a combined dataset by ID over the union, not per-subset.
```bash
python helpers/check_overlap.py                  # source subsets
python helpers/check_overlap.py --native         # the *_native subsets
python helpers/check_overlap.py --all --no-hash  # everything, id-level only
```

Currently **BSD10k and FSL10K share 99 sounds** (92 survive into the `_native` subsets, 89 byte-identical).
BSD35k-CS overlaps neither — its ID range (796810–843315) sits entirely above the other two.

**`helpers/spectrogram_browser.py`** — interactive audit of those verdicts. See below.

## Verifying by eye

The brick-wall detector is good but not infallible: a wall sitting just outside its 350 Hz snap tolerance gets
filed as `bandlimited` rather than `resampled`, and genuinely band-limited recordings land in that same bucket.
To audit the calls:

```bash
uv sync --group notebook
uv run jupyter lab notebooks/verify_native_48k.ipynb
```

```python
from helpers.spectrogram_browser import browse, export_verified, report_counts

report_counts()                       # verdict breakdown per subset
browse(sort="cutoff")                 # every data/*_native/ folder, most suspicious first

# the other direction — good files the detector threw out
browse(source="report", verdicts=["bandlimited", "inconclusive"], sort="cutoff-desc")
```

Browsing a `*_native/` folder shows only the files that *passed*, so it catches false positives; reading from
the report with the rejected verdicts catches false negatives. `cutoff-desc` puts the near-misses first — a
wall at 21 kHz may be native content with no top octave, while the tail of that list is band-limited beyond
argument.

Each file is drawn as a wide-dynamic-range spectrogram over the same max spectral envelope
`detect_fake_48k.py` measures, so the displayed `cutoff_hz` and `floor_db` match the report's. Dashed markers
sit at each standard rate's Nyquist, so a wall on the `from 44.1k` line is a 44.1 kHz upsample; `zoom
12–24 kHz` isolates the top octave, and a ~160 dB dyn range separates a numerically dead band from merely
quiet HF. Mark files with the green/red/amber buttons (keys **1**/**2**/**3**, **←**/**→** to move) —
decisions autosave to `data/native_48k_review.csv`, so a long session can be resumed.

`export_verified()` then folds your decisions into a report-shaped CSV that `make_native_subset.py` consumes
directly:

```python
export_verified()                    # -> data/native_48k_verified.csv
export_verified(only_reviewed=True)  # keep ONLY files you personally confirmed
```
```bash
python helpers/make_native_subset.py --report data/native_48k_verified.csv --suffix _verified
```

The script also runs headless to dump panels as PNGs:

```bash
python helpers/spectrogram_browser.py --subsets FSL10K_48k_native --limit 20 --out-dir /tmp/panels
python helpers/spectrogram_browser.py --source report --verdicts resampled --zoom --out-dir /tmp/panels
```
