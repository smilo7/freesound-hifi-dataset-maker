#!/usr/bin/env python3
"""
Interactive spectrogram browser for verifying "true 48 kHz" files by eye.

Pairs with detect_fake_48k.py: that script's verdicts are automatic, this one
lets you audit them. For each file it shows

  * a wide-dynamic-range spectrogram (dB relative to peak) -- an upsampled file
    shows a hard horizontal edge with dead black above it,
  * the max spectral envelope (per-bin maximum over time, the exact curve
    detect_fake_48k measures) with dashed markers at the frequencies where a
    standard downsample would place its brick wall,

plus the metadata, the recorded verdict, and optional audio playback. You mark
each file native / not-native / unsure; decisions autosave to a review CSV so a
session can be interrupted and resumed.

Designed for fast scanning: analysis results are LRU-cached and the next few
files are decoded and FFT'd on background threads while you look at the current
one, so Next is usually instant. Spectrograms are max-pooled along time before
display (max, not mean -- averaging would smear the brick wall).

Typical use, from a notebook:

    from helpers.spectrogram_browser import browse
    browse()                                # all *_native subsets
    browse(subsets=["FSL10K_48k_native"])   # one folder
    browse(source="report", verdicts=["bandlimited", "resampled"])

Also runs headless to dump PNG panels for files you want to inspect outside a
notebook:

    python helpers/spectrogram_browser.py --subsets FSL10K_48k_native --limit 20
"""

import argparse
import csv
import io
import os
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402  (must follow use("Agg"))

# works both as `python helpers/spectrogram_browser.py` and as an import from the
# repo root (`from helpers.spectrogram_browser import browse`)
sys.path.insert(0, str(Path(__file__).resolve().parent))

# reuse the detector's parameters and scoring so displayed numbers match the CSV
from detect_fake_48k import (  # noqa: E402
    FLOOR_DB,
    HOP,
    MAX_SECONDS,
    N_FFT,
    NATIVE_HZ,
    STD_NYQ,
    analyze,
    classify,
)

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
DEFAULT_REVIEW_CSV = DATA / "native_48k_review.csv"
NATIVE_SUFFIX = "_native"

# The spectrogram is max-pooled to these dimensions before display. Pooling is
# what keeps a redraw near 130 ms instead of 220 ms (matplotlib's image
# resampling dominates the render), and it bounds the cache at ~0.4 MB/file.
# Always max, never mean: averaging would smear the brick wall we are hunting.
DISPLAY_COLS = 900      # time columns  (>= typical on-screen width)
DISPLAY_ROWS = 1025     # frequency rows (~23 Hz each at 48 kHz)
CACHE_SIZE = 24         # analysed files held in memory
PREFETCH_AHEAD = 3      # files decoded ahead of the cursor
PREVIEW_SECONDS = 12.0  # audio playback clip length

VERDICT_COLORS = {
    "native": "#55a868", "resampled": "#c44e52", "bandlimited": "#dd8452",
    "inconclusive": "#937860", "silent": "#8c8c8c", "": "#8c8c8c",
}
REVIEW_CHOICES = ["native", "not-native", "unsure"]


# --------------------------------------------------------------------------- #
# file discovery
# --------------------------------------------------------------------------- #

def _rel(p) -> str:
    """Repo-relative path for display, falling back to absolute when outside it."""
    p = Path(p)
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def discover_native(subsets=None) -> list[dict]:
    """Files from data/<subset>_native/, enriched from each native_manifest.csv."""
    if subsets:
        dirs = [DATA / s for s in subsets]
    else:
        dirs = sorted(p for p in DATA.glob(f"*{NATIVE_SUFFIX}") if (p / "audio").is_dir())

    items = []
    for d in dirs:
        adir = d / "audio"
        if not adir.is_dir():
            print(f"  (skip {d.name}: no audio/ dir)")
            continue
        meta = {r["sound_id"]: r for r in _read_csv(d / "native_manifest.csv")}
        for p in sorted(adir.rglob("*.wav")):
            r = meta.get(p.stem, {})
            items.append({
                "sound_id": p.stem, "subset": d.name, "path": p,
                "verdict": r.get("verdict", ""), "cutoff_hz": r.get("cutoff_hz", ""),
                "floor_db": r.get("floor_db", ""), "type": r.get("type", ""),
                "bitdepth": r.get("bitdepth", ""), "duration": r.get("duration", ""),
            })
    return items


def discover_report(report=None, subsets=None, verdicts=None) -> list[dict]:
    """Files straight from native_48k_report.csv -- lets you audit dropped files."""
    rows = _read_csv(Path(report) if report else DATA / "native_48k_report.csv")
    if not rows:
        raise SystemExit("no report rows; run helpers/detect_fake_48k.py first")
    index: dict[str, dict[str, Path]] = {}
    items = []
    for r in rows:
        if subsets and r["subset"] not in subsets:
            continue
        if verdicts and r["verdict"] not in verdicts:
            continue
        if r["subset"] not in index:
            adir = DATA / r["subset"] / "audio"
            index[r["subset"]] = {p.stem: p for p in adir.rglob("*.wav")} if adir.is_dir() else {}
        p = index[r["subset"]].get(r["sound_id"])
        if p is None:
            continue
        items.append({**r, "path": p})
    return items


def report_counts(report=None):
    """Print the verdict breakdown per subset -- how much there is to review.

    Also shows at a glance which subsets the report actually covers: a
    detect_fake_48k.py run with --subsets rewrites the CSV with only those
    subsets in it, so a missing row here means that subset needs re-analysing.
    """
    rows = _read_csv(Path(report) if report else DATA / "native_48k_report.csv")
    if not rows:
        raise SystemExit("no report rows; run helpers/detect_fake_48k.py first")
    subsets = sorted({r["subset"] for r in rows})
    verdicts = sorted({r["verdict"] for r in rows})
    grid: dict[tuple[str, str], int] = {}
    for r in rows:
        key = (r["subset"], r["verdict"])
        grid[key] = grid.get(key, 0) + 1
    print(f"{'subset':<20}" + "".join(f"{v:>14}" for v in verdicts) + f"{'total':>10}")
    for s in subsets:
        n = sum(grid.get((s, v), 0) for v in verdicts)
        print(f"{s:<20}" + "".join(f"{grid.get((s, v), 0):>14}" for v in verdicts)
              + f"{n:>10}")
    rejected = sum(n for (_, v), n in grid.items() if v != "native")
    print(f"\n{rejected} of {len(rows)} files rejected by the detector")


# --------------------------------------------------------------------------- #
# analysis (cached + prefetched)
# --------------------------------------------------------------------------- #

def _pool_time(mag_db: np.ndarray, cols: int) -> np.ndarray:
    """Max-pool along time to `cols` columns. Max keeps the brick wall crisp."""
    n = mag_db.shape[1]
    if n <= cols:
        return mag_db
    edges = np.linspace(0, n, cols + 1).astype(int)
    return np.stack([mag_db[:, a:b].max(axis=1) for a, b in zip(edges[:-1], edges[1:])], axis=1)


def _pool_freq(mag_db: np.ndarray, rows: int) -> tuple[np.ndarray, float]:
    """Max-pool along frequency to <= `rows` rows.

    Returns the pooled array and the fraction of the original band it now spans:
    the last group is zero-padded, so the pooled image reaches slightly past
    Nyquist and the caller must stretch the extent by that factor to keep the
    frequency axis honest.
    """
    n = mag_db.shape[0]
    if n <= rows:
        return mag_db, 1.0
    f = int(np.ceil(n / rows))
    pad = (-n) % f
    if pad:
        mag_db = np.concatenate(
            [mag_db, np.full((pad, mag_db.shape[1]), -300.0, mag_db.dtype)])
    return mag_db.reshape(-1, f, mag_db.shape[1]).max(axis=1), mag_db.shape[0] / n


def analyse(path: Path) -> dict:
    """Decode, STFT, and derive both the display spectrogram and the envelope.

    Uses detect_fake_48k's N_FFT/HOP/MAX_SECONDS and mono mixdown, so cutoff_hz
    and floor_db come out identical to the report's values.
    """
    x, sr = sf.read(str(path), always_2d=True, dtype="float32")
    info = sf.info(str(path))
    n_ch, full_dur = x.shape[1], len(x) / sr if sr else 0.0
    x = x.mean(axis=1)
    truncated = len(x) > int(MAX_SECONDS * sr)
    if truncated:
        x = x[: int(MAX_SECONDS * sr)]
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))

    win = np.hanning(N_FFT).astype(np.float32)
    n_frames = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    env = np.zeros(N_FFT // 2 + 1)
    blocks = []
    for start in range(0, n_frames, 512):
        block = x[idx[start:start + 512]] * win
        mag = np.abs(np.fft.rfft(block, axis=1))          # (frames, bins)
        env = np.maximum(env, mag.max(axis=0))
        blocks.append(mag.T)                              # (bins, frames)
    spec = np.concatenate(blocks, axis=1) if blocks else np.zeros((N_FFT // 2 + 1, 1))

    peak = float(env.max())
    ref = peak if peak > 0 else 1.0
    spec_db = _pool_time(20.0 * np.log10(spec / ref + 1e-12), DISPLAY_COLS)
    spec_db, band_scale = _pool_freq(spec_db, DISPLAY_ROWS)
    feat = analyze(env, sr)
    verdict, inferred = classify(feat)

    return dict(
        path=path, sr=sr, n_ch=n_ch, subtype=info.subtype, duration=full_dur,
        analysed=len(x) / sr, truncated=truncated, silent=peak <= 0,
        freqs=np.fft.rfftfreq(N_FFT, 1.0 / sr),
        env_db=20.0 * np.log10(env / ref + 1e-12),
        spec_db=spec_db.astype(np.float16), band_scale=band_scale,
        feat=feat, verdict=verdict, inferred_src_sr=inferred,
    )


class AnalysisCache:
    """Thread-safe LRU over analyse(), with background prefetch of upcoming files."""

    def __init__(self, size=CACHE_SIZE, workers=2):
        self._d: OrderedDict[Path, dict] = OrderedDict()
        self._size = size
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._pending: set[Path] = set()

    def _store(self, path, val):
        with self._lock:
            self._d[path] = val
            self._d.move_to_end(path)
            while len(self._d) > self._size:
                self._d.popitem(last=False)
            self._pending.discard(path)

    def get(self, path: Path) -> dict:
        with self._lock:
            if path in self._d:
                self._d.move_to_end(path)
                return self._d[path]
        try:
            val = analyse(path)
        except Exception as e:                       # unreadable file -> show the error
            val = {"path": path, "error": f"{type(e).__name__}: {e}"}
        self._store(path, val)
        return val

    def prefetch(self, paths):
        for p in paths:
            with self._lock:
                if p in self._d or p in self._pending:
                    continue
                self._pending.add(p)
            self._pool.submit(self._warm, p)

    def _warm(self, p):
        try:
            self._store(p, analyse(p))
        except Exception as e:
            self._store(p, {"path": p, "error": f"{type(e).__name__}: {e}"})


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #

class PanelRenderer:
    """Renders the two-panel view, reusing one figure and one set of artists.

    Rebuilding the figure (and especially the colorbar and a bbox_inches="tight"
    pass) each step costs ~200 ms; updating artist data in place costs ~60 ms,
    which is what makes holding Next down feel smooth.
    """

    def __init__(self, cmap="magma", figsize=(10, 5.6), dpi=92):
        self.fig = Figure(figsize=figsize, dpi=dpi, layout="constrained")
        self.ax1, self.ax2 = self.fig.subplots(2, 1, height_ratios=[2.6, 1])
        nyq_k = 24.0  # provisional; set per file in render()

        self.im = self.ax1.imshow(np.zeros((2, 2), dtype=np.float32), origin="lower",
                                  aspect="auto", cmap=cmap, vmin=-140, vmax=0,
                                  extent=[0, 1, 0, nyq_k], interpolation="nearest")
        self.ax1.set_ylabel("frequency (kHz)")
        cb = self.fig.colorbar(self.im, ax=self.ax1, pad=0.012, fraction=0.035)
        cb.set_label("dB rel. peak", fontsize=8)
        cb.ax.tick_params(labelsize=7)

        (self.env_line,) = self.ax2.plot([], [], lw=0.8, color="#4c72b0")
        self.ax2.set_xlabel("frequency (kHz)")
        self.ax2.set_ylabel("max env (dB)")
        self.ax2.grid(alpha=0.18, lw=0.5)

        # static guides: the native zone, the detector's dead-band threshold, and
        # the frequencies where a standard downsample would leave a brick wall
        self.ax2.axvspan(NATIVE_HZ / 1000.0, nyq_k, color="#55a868", alpha=0.12)
        self.ax2.axhline(FLOOR_DB, color="#8c8c8c", ls=":", lw=0.9)
        self.floor_txt = self.ax2.text(0, FLOOR_DB + 3,
                                       f"dead-band thresh {FLOOR_DB:.0f} dB",
                                       fontsize=7, color="#8c8c8c")
        for nyq_hz, src in sorted(STD_NYQ.items()):
            k = nyq_hz / 1000.0
            self.ax1.axhline(k, color="#c44e52", ls="--", lw=0.8, alpha=0.75)
            self.ax2.axvline(k, color="#c44e52", ls="--", lw=0.8, alpha=0.75)
            # Line sits at the Nyquist; label names the source rate implying it.
            # x in data coords, y in axes fraction, so the label stays pinned
            # inside the panel whatever the dyn-range does to ylim -- and
            # clip_on hides it entirely once zoomed past it.
            self.ax2.text(k, 0.96, f"from {src / 1000:g}k", fontsize=6.5,
                          color="#c44e52", ha="center", va="top", clip_on=True,
                          transform=self.ax2.get_xaxis_transform())

        # dynamic cutoff markers
        self.cut_v = self.ax2.axvline(0, color="#000000", lw=1.1, alpha=0.65)
        self.cut_h = self.ax1.axhline(0, color="#ffffff", lw=1.0, alpha=0.65)
        self.cut_txt = self.ax2.text(0, 0, "", fontsize=7.5)
        self.err_txt = self.fig.text(0.5, 0.5, "", ha="center", va="center",
                                     color="#c44e52", fontsize=11, visible=False)

    def render(self, res: dict, dyn_range=140.0, fmin=0.0) -> bytes:
        err = res.get("error")
        self.err_txt.set_visible(bool(err))
        for ax in (self.ax1, self.ax2):
            ax.set_visible(not err)
        self.im.colorbar.ax.set_visible(not err)
        if err:
            self.err_txt.set_text(f"could not read file\n{err}")
            return self._png()

        nyq_k = res["sr"] / 2000.0
        fmin_k = fmin / 1000.0

        self.im.set_data(res["spec_db"].astype(np.float32))
        # frequency pooling zero-pads the last group, so the image spans a hair
        # more than Nyquist -- stretch the extent to match, then clip via ylim
        self.im.set_extent([0, max(res["analysed"], 1e-6), 0,
                            nyq_k * res.get("band_scale", 1.0)])
        self.im.set_clim(-dyn_range, 0)
        self.ax1.set_ylim(fmin_k, nyq_k)
        self.ax1.set_xlabel("time (s)" + (f"  [first {MAX_SECONDS:.0f}s only]"
                                          if res["truncated"] else ""))

        self.env_line.set_data(res["freqs"] / 1000.0, res["env_db"])
        self.ax2.set_xlim(fmin_k, nyq_k)
        self.ax2.set_ylim(-dyn_range - 20, 5)
        self.floor_txt.set_x(fmin_k + 0.15)

        feat = res["feat"]
        for a in (self.cut_v, self.cut_h, self.cut_txt):
            a.set_visible(bool(feat))
        if feat:
            c = feat["cutoff_hz"] / 1000.0
            self.cut_v.set_xdata([c, c])
            self.cut_h.set_ydata([c, c])
            self.cut_txt.set_position((c, -dyn_range - 14))
            self.cut_txt.set_text(f" cutoff {c:.2f} kHz")
            self.cut_txt.set_ha("left" if c < nyq_k * 0.75 else "right")
        return self._png()

    def _png(self) -> bytes:
        buf = io.BytesIO()
        # light compression: the payload only crosses a local websocket, and
        # level 1 vs the default 6 is worth ~20 ms per redraw
        self.fig.savefig(buf, format="png", facecolor="white",
                         pil_kwargs={"compress_level": 1})
        return buf.getvalue()


_DEFAULT_RENDERER: PanelRenderer | None = None


def render_png(res: dict, dyn_range=140.0, fmin=0.0, renderer=None) -> bytes:
    """Two-panel PNG: spectrogram over max spectral envelope.

    Reuses a module-level renderer unless one is passed. Not thread-safe -- call
    it from a single thread (the browser only renders on the UI thread).
    """
    global _DEFAULT_RENDERER
    if renderer is None:
        if _DEFAULT_RENDERER is None:
            _DEFAULT_RENDERER = PanelRenderer()
        renderer = _DEFAULT_RENDERER
    return renderer.render(res, dyn_range=dyn_range, fmin=fmin)


def preview_wav(res: dict, seconds=PREVIEW_SECONDS) -> bytes:
    """Short mono clip as WAV bytes, so playback doesn't ship 100 MB to the browser."""
    x, sr = sf.read(str(res["path"]), always_2d=True, dtype="float32",
                    frames=int(seconds * res["sr"]))
    buf = io.BytesIO()
    sf.write(buf, x.mean(axis=1), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# review log
# --------------------------------------------------------------------------- #

class ReviewLog:
    """(subset, sound_id) -> decision, persisted to CSV after every change."""

    FIELDS = ["subset", "sound_id", "decision", "note", "auto_verdict", "cutoff_hz"]

    def __init__(self, path=DEFAULT_REVIEW_CSV):
        self.path = Path(path)
        self.rows: dict[tuple[str, str], dict] = {}
        for r in _read_csv(self.path):
            self.rows[(r["subset"], r["sound_id"])] = r

    def get(self, item) -> dict | None:
        return self.rows.get((item["subset"], item["sound_id"]))

    def set(self, item, decision, note=""):
        self.rows[(item["subset"], item["sound_id"])] = dict(
            subset=item["subset"], sound_id=item["sound_id"], decision=decision,
            note=note, auto_verdict=item.get("verdict", ""),
            cutoff_hz=item.get("cutoff_hz", ""))
        self.save()

    def clear(self, item):
        self.rows.pop((item["subset"], item["sound_id"]), None)
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=self.FIELDS)
            w.writeheader()
            w.writerows(self.rows.values())
        os.replace(tmp, self.path)

    def counts(self):
        c = {k: 0 for k in REVIEW_CHOICES}
        for r in self.rows.values():
            c[r["decision"]] = c.get(r["decision"], 0) + 1
        return c


# --------------------------------------------------------------------------- #
# the widget
# --------------------------------------------------------------------------- #

def browse(subsets=None, source="native", verdicts=None, report=None,
           review_csv=DEFAULT_REVIEW_CSV, unreviewed_only=False, sort="path"):
    """Build and display the browser. Returns the root widget.

    source   "native" -> data/<subset>_native/, "report" -> native_48k_report.csv
    verdicts (report source only) keep just these auto-verdicts
    sort     "path", "cutoff" (ascending -- most suspicious first),
             "cutoff-desc" (descending -- for rejected files, the ones closest
             to full band are the likeliest bad calls), or "duration"
    """
    import ipywidgets as W
    from IPython.display import display

    items = (discover_native(subsets) if source == "native"
             else discover_report(report, subsets, verdicts))
    if not items:
        raise SystemExit("no files found -- check --subsets / run make_native_subset.py")

    def _f(v, d=0.0):
        try:
            return float(v)
        except (TypeError, ValueError):
            return d

    if sort == "cutoff":
        items.sort(key=lambda i: _f(i.get("cutoff_hz"), 1e9))
    elif sort == "cutoff-desc":
        items.sort(key=lambda i: -_f(i.get("cutoff_hz"), 0.0))
    elif sort == "duration":
        items.sort(key=lambda i: -_f(i.get("duration")))

    log = ReviewLog(review_csv)
    cache = AnalysisCache()
    renderer = PanelRenderer()
    state = {"i": 0, "view": list(range(len(items))), "syncing": False}

    @contextmanager
    def syncing():
        """Suppress the slider observer while we drive the slider ourselves.

        hold_trait_notifications() is not enough -- it defers the notification
        rather than dropping it, so the observer still fires on exit and every
        step would render twice.
        """
        state["syncing"] = True
        try:
            yield
        finally:
            state["syncing"] = False

    # ---- controls ----
    subset_names = sorted({i["subset"] for i in items})
    w_subset = W.Dropdown(options=["(all)"] + subset_names, value="(all)",
                          description="folder:", layout=W.Layout(width="260px"))
    w_filter = W.Dropdown(options=[("all files", "all"), ("unreviewed only", "todo"),
                                   ("marked not-native", "not-native"),
                                   ("marked unsure", "unsure"),
                                   ("marked native", "native")],
                          value="todo" if unreviewed_only else "all",
                          description="show:", layout=W.Layout(width="240px"))
    w_prev = W.Button(description="◀ Prev", layout=W.Layout(width="90px"))
    w_next = W.Button(description="Next ▶", layout=W.Layout(width="90px"),
                      button_style="primary")
    w_slider = W.IntSlider(min=0, max=max(0, len(items) - 1), value=0, readout=False,
                           continuous_update=False, layout=W.Layout(width="340px"))
    w_pos = W.HTML(layout=W.Layout(width="150px"))
    w_dyn = W.FloatSlider(value=140, min=60, max=180, step=10, description="dyn range:",
                          readout_format=".0f", continuous_update=False,
                          layout=W.Layout(width="270px"))
    w_zoom = W.ToggleButton(value=False, description="zoom 12–24 kHz",
                            tooltip="Focus the top octave, where the brick wall lives",
                            layout=W.Layout(width="150px"))
    w_audio_on = W.ToggleButton(value=False, description="🔊 audio",
                                layout=W.Layout(width="100px"))
    w_head = W.HTML()
    w_img = W.Image(format="png", layout=W.Layout(width="100%"))
    w_audio = W.Output()
    w_note = W.Text(placeholder="note (optional)", layout=W.Layout(width="330px"))
    w_marks = [W.Button(description=d, layout=W.Layout(width="110px")) for d in REVIEW_CHOICES]
    w_clear = W.Button(description="clear", layout=W.Layout(width="80px"))
    w_stat = W.HTML()

    # ---- data plumbing ----
    def visible():
        sub, filt = w_subset.value, w_filter.value
        out = []
        for n, it in enumerate(items):
            if sub != "(all)" and it["subset"] != sub:
                continue
            rec = log.get(it)
            if filt == "todo" and rec:
                continue
            if filt in REVIEW_CHOICES and (not rec or rec["decision"] != filt):
                continue
            out.append(n)
        return out

    def refresh_view(keep_item=None):
        state["view"] = visible()
        n = len(state["view"])
        with syncing():
            w_slider.max = max(0, n - 1)
        if keep_item is not None and keep_item in state["view"]:
            state["i"] = state["view"].index(keep_item)
        state["i"] = min(state["i"], max(0, n - 1))

    def current():
        v = state["view"]
        return items[v[state["i"]]] if v else None

    def show():
        it = current()
        if it is None:
            w_head.value = "<b>no files match this filter</b>"
            w_img.value = b""
            w_pos.value = ""
            return
        res = cache.get(it["path"])
        w_img.value = render_png(res, dyn_range=w_dyn.value,
                                 fmin=12000.0 if w_zoom.value else 0.0,
                                 renderer=renderer)
        w_head.value = header_html(it, res, log.get(it))
        w_pos.value = f"<b>{state['i'] + 1}</b> / {len(state['view'])}"
        with syncing():
            w_slider.value = state["i"]
        update_stat()
        w_note.value = (log.get(it) or {}).get("note", "")
        show_audio(res)
        cache.prefetch([items[n]["path"] for n in
                        state["view"][state["i"] + 1: state["i"] + 1 + PREFETCH_AHEAD]])

    def show_audio(res):
        w_audio.clear_output()
        if not w_audio_on.value or res.get("error"):
            return
        with w_audio:
            display(W.Audio(value=preview_wav(res), format="wav", autoplay=False,
                            layout=W.Layout(width="420px")))

    def update_stat():
        c = log.counts()
        done = sum(c.values())
        w_stat.value = (
            f"reviewed <b>{done}</b> / {len(items)} &nbsp;·&nbsp; "
            + " &nbsp;".join(f"{k}: <b>{v}</b>" for k, v in c.items())
            + f" &nbsp;·&nbsp; <code>{_rel(log.path)}</code>")

    def step(d):
        if not state["view"]:
            return
        state["i"] = max(0, min(len(state["view"]) - 1, state["i"] + d))
        show()

    def mark(decision):
        it = current()
        if it is None:
            return
        log.set(it, decision, w_note.value.strip())
        if w_filter.value != "all":            # item may fall out of the filter
            here = state["view"][state["i"]]
            refresh_view()
            if here not in state["view"]:
                state["i"] = min(state["i"], max(0, len(state["view"]) - 1))
                show()
                return
        step(1)

    # ---- wiring ----
    def unmark(_):
        it = current()
        if it is None:
            return
        log.clear(it)
        refresh_view()
        show()

    w_prev.on_click(lambda _: step(-1))
    w_next.on_click(lambda _: step(+1))
    w_clear.on_click(unmark)
    for b, d in zip(w_marks, REVIEW_CHOICES):
        b.button_style = {"native": "success", "not-native": "danger",
                          "unsure": "warning"}[d]
        b.on_click(lambda _, d=d: mark(d))
    def on_slider(change):
        if state["syncing"]:
            return
        state["i"] = change["new"]
        show()

    w_slider.observe(on_slider, names="value")
    for w in (w_dyn, w_zoom, w_audio_on):
        w.observe(lambda _: show(), names="value")
    for w in (w_subset, w_filter):
        w.observe(lambda _: (refresh_view(), state.update(i=0), show()), names="value")

    # optional keyboard nav: j/k or arrows to move, 1/2/3 to mark
    keys = W.HTML("<i>keys: ←/j prev · →/k next · 1 native · 2 not-native · 3 unsure</i>")
    try:
        from ipyevents import Event
        box_keys = W.Box([])
        ev = Event(source=box_keys, watched_events=["keydown"])

        def on_key(e):
            k = e.get("key", "")
            if k in ("ArrowLeft", "j"):
                step(-1)
            elif k in ("ArrowRight", "k", " "):
                step(+1)
            elif k in ("1", "2", "3"):
                mark(REVIEW_CHOICES[int(k) - 1])

        ev.on_dom_event(on_key)
    except ImportError:
        box_keys = W.Box([])
        keys.value = "<i>pip install ipyevents for keyboard navigation</i>"

    ui = W.VBox([
        W.HBox([w_subset, w_filter, w_dyn, w_zoom, w_audio_on]),
        W.HBox([w_prev, w_next, w_slider, w_pos]),
        w_head, w_img, w_audio,
        W.HBox([*w_marks, w_clear, w_note]),
        w_stat, keys, box_keys,
    ])
    refresh_view()
    show()
    display(ui)
    return ui


def header_html(item, res, rec) -> str:
    v = res.get("verdict", item.get("verdict", ""))
    col = VERDICT_COLORS.get(v, "#8c8c8c")
    feat = res.get("feat")
    bits = [
        f"<b style='font-size:15px'>{item['sound_id']}</b>",
        f"<span style='color:#666'>{item['subset']}</span>",
    ]
    if res.get("error"):
        bits.append(f"<span style='color:#c44e52'>{res['error']}</span>")
    else:
        bits += [
            f"{res['sr'] / 1000:g} kHz · {res['subtype']} · "
            f"{'mono' if res['n_ch'] == 1 else str(res['n_ch']) + 'ch'} · "
            f"{res['duration']:.2f}s",
            f"<span style='background:{col};color:white;padding:1px 7px;"
            f"border-radius:3px'>{v or 'n/a'}</span>",
        ]
        if feat:
            bits.append(f"cutoff <b>{feat['cutoff_hz'] / 1000:.2f} kHz</b>"
                        f" · top-band {feat['floor_db']:.0f} dB")
        if res.get("inferred_src_sr"):
            bits.append(f"<span style='color:#c44e52'>implies "
                        f"{float(res['inferred_src_sr']) / 1000:g} kHz source</span>")
    if rec:
        note = f" — {rec['note']}" if rec.get("note") else ""
        bits.append(f"<span style='color:#0a0'>reviewed: <b>{rec['decision']}</b>{note}</span>")
    tail = f"<div style='color:#999;font-size:11px'>{_rel(item['path'])}</div>"
    return "<div style='font-family:sans-serif;font-size:12.5px'>" \
           + " &nbsp;·&nbsp; ".join(bits) + tail + "</div>"


# --------------------------------------------------------------------------- #
# feeding decisions back out
# --------------------------------------------------------------------------- #

def summary(review_csv=DEFAULT_REVIEW_CSV):
    """Print how the human decisions line up against the automatic verdicts."""
    log = ReviewLog(review_csv)
    if not log.rows:
        print(f"no decisions recorded yet in {log.path}")
        return
    grid: dict[tuple[str, str], int] = {}
    for r in log.rows.values():
        key = (r.get("auto_verdict", "") or "n/a", r["decision"])
        grid[key] = grid.get(key, 0) + 1
    autos = sorted({k[0] for k in grid})
    print(f"{len(log.rows)} reviewed  ->  {log.path}\n")
    print(f"{'auto verdict':<16}" + "".join(f"{d:>13}" for d in REVIEW_CHOICES))
    for a in autos:
        print(f"{a:<16}" + "".join(f"{grid.get((a, d), 0):>13}" for d in REVIEW_CHOICES))
    disagree = sum(v for (a, d), v in grid.items()
                   if (a == "native") != (d == "native"))
    print(f"\ndisagreements with the detector: {disagree}")


def export_verified(review_csv=DEFAULT_REVIEW_CSV, report=None,
                    out=DATA / "native_48k_verified.csv", only_reviewed=False):
    """Write a report-shaped CSV whose verdict column reflects the human review.

    The output slots straight into make_native_subset.py, so a hand-verified
    subset is two commands:

        # in the notebook / python
        export_verified()
        # then
        python helpers/make_native_subset.py \\
            --report data/native_48k_verified.csv --suffix _verified

    decision native      -> verdict "native"      (kept by --include native)
    decision not-native  -> verdict "rejected"    (never kept)
    decision unsure      -> verdict "unsure"      (never kept)
    not reviewed         -> detector's verdict, or "unreviewed" if only_reviewed
    """
    log = ReviewLog(review_csv)
    rows = _read_csv(Path(report) if report else DATA / "native_48k_report.csv")
    if not rows:
        raise SystemExit("no report rows; run helpers/detect_fake_48k.py first")

    mapping = {"native": "native", "not-native": "rejected", "unsure": "unsure"}
    counts: dict[str, int] = {}
    for r in rows:
        # review keys use the *_native subset name; the report uses the source name
        rec = (log.rows.get((r["subset"], r["sound_id"]))
               or log.rows.get((r["subset"] + NATIVE_SUFFIX, r["sound_id"])))
        if rec:
            r["verdict"] = mapping.get(rec["decision"], r["verdict"])
        elif only_reviewed:
            r["verdict"] = "unreviewed"
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1

    out = Path(out)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {_rel(out)}")
    for v, c in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {v:<12} {c:>6}")
    print("\nnext: python helpers/make_native_subset.py "
          f"--report {_rel(out)} --suffix _verified")
    return out


# --------------------------------------------------------------------------- #
# headless PNG dump
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsets", nargs="+")
    ap.add_argument("--source", choices=["native", "report"], default="native")
    ap.add_argument("--verdicts", nargs="+", help="report source: keep these verdicts")
    ap.add_argument("--out-dir", default=None, help="write panel PNGs here")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--dyn-range", type=float, default=140.0)
    ap.add_argument("--zoom", action="store_true", help="render 12-24 kHz only")
    args = ap.parse_args()

    items = (discover_native(args.subsets) if args.source == "native"
             else discover_report(None, args.subsets, args.verdicts))
    print(f"found {len(items)} files")
    if args.limit:
        items = items[: args.limit]
    out = Path(args.out_dir) if args.out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    renderer = PanelRenderer()
    for it in items:
        res = analyse(it["path"])
        feat = res["feat"]
        print(f"  {it['sound_id']:>10} {it['subset']:<20} "
              f"cutoff={feat['cutoff_hz'] / 1000 if feat else 0:6.2f}kHz "
              f"floor={feat['floor_db'] if feat else 0:7.1f}dB  {res['verdict']}")
        if out:
            png = render_png(res, dyn_range=args.dyn_range,
                             fmin=12000.0 if args.zoom else 0.0, renderer=renderer)
            (out / f"{it['subset']}_{it['sound_id']}.png").write_bytes(png)
    if out:
        print(f"wrote {len(items)} panels -> {out}")


if __name__ == "__main__":
    main()
