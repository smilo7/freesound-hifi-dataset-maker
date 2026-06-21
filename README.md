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
