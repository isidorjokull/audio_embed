"""Indexing a folder: embed what is new or changed, store its outline and key, and make its render."""

import os
import sys
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio, keys, renders
from .labels import nfc
from .outlines import Outlines, beside
from .store import Store

# Optional, next to the index: {"/some/folder": {"source": "foley"}} labels everything under a folder.
LOCATIONS = "locations.json"
# How many files are decoded at once, so the model does not wait for ffmpeg between short files.
READERS = 6
# Decoding ahead stops at about this much decoded audio; a file that is larger by itself is read alone.
READ_AHEAD_BYTES = 1024**3
# How much larger a file gets when decoded to 48 kHz mono float: a generous guess from its size on disk.
DECODED_GROWTH = {".mp3": 12, ".m4a": 12, ".ogg": 12, ".opus": 12}
DECODED_GROWTH_OTHER = 4
# Files are embedded together once they hold this many batches of windows between them.
POOL_BATCHES = 8


def load_embedder(name: str):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import transformers

    transformers.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
    from . import models

    return models.load(name)


@dataclass
class Heard:
    """A decoded file."""

    samples: np.ndarray  # mono, at the model's sample rate
    spans: list[tuple[int, int]]  # the non-silent windows, in samples
    levels: np.ndarray  # the waveform outline of the whole file


def read_file(path: Path, sr: int, window_s: float) -> Heard:
    samples = audio.decode(path, sr)
    spans = [(a, b) for a, b in audio.window_spans(len(samples), sr, window_s) if not audio.is_silent(samples[a:b])]
    return Heard(samples, spans, audio.outline(samples))


def read_ahead(embedder, files: Iterable[tuple[Path, int]]) -> Iterator[tuple[Path, Heard | RuntimeError]]:
    """Decode (path, size on disk) files several at a time, and give them back in order.

    A file that cannot be read comes back with its error. No more is decoded ahead than READ_AHEAD_BYTES.
    """
    files = iter(files)
    waiting = deque()
    held = 0

    def upcoming():
        for path, size in files:
            return path, size * DECODED_GROWTH.get(path.suffix.lower(), DECODED_GROWTH_OTHER)
        return None

    with ThreadPoolExecutor(READERS) as pool:
        try:
            following = upcoming()
            while waiting or following:
                while following and len(waiting) < 2 * READERS and (not waiting or held + following[1] <= READ_AHEAD_BYTES):
                    path, cost = following
                    waiting.append((path, cost, pool.submit(read_file, path, embedder.sr, embedder.window_s)))
                    held += cost
                    following = upcoming()
                path, cost, reading = waiting.popleft()
                try:
                    heard = reading.result()
                except RuntimeError as e:
                    heard = e
                held -= cost
                yield path, heard
        finally:
            for _, _, reading in waiting:
                reading.cancel()


def embed_heard(embedder, files: list[Heard]) -> list[np.ndarray | RuntimeError]:
    """The vectors of each file's windows, or the error of a file that could not be embedded.

    Most files are a single window, so windows of different files share a batch. They go in order
    of length, because a model may pad a batch to its longest window.
    """
    windows = [(f, w, heard.samples[a:b]) for f, heard in enumerate(files) for w, (a, b) in enumerate(heard.spans)]
    windows.sort(key=lambda window: len(window[2]))
    vecs: list[list] = [[None] * len(heard.spans) for heard in files]
    errors: dict[int, RuntimeError] = {}

    def embed(batch) -> None:
        try:
            found = embedder.embed_audio([samples for _, _, samples in batch])
        except RuntimeError as e:
            if len(batch) == 1:
                errors[batch[0][0]] = e
                return
            # One at a time, so only the file at fault fails.
            for window in batch:
                embed([window])
            return
        for (f, w, _), vec in zip(batch, found, strict=True):
            vecs[f][w] = vec

    for i in range(0, len(windows), embedder.batch_size):
        embed(windows[i : i + embedder.batch_size])
    return [
        errors[f] if f in errors else np.stack(found) if found else np.zeros((0, 0), dtype=np.float32)
        for f, found in enumerate(vecs)
    ]


def embed_file(embedder, path: Path) -> np.ndarray:
    """One vector per non-silent window of a file."""
    found = embed_heard(embedder, [read_file(path, embedder.sr, embedder.window_s)])[0]
    if isinstance(found, RuntimeError):
        raise found
    return found


def index_path(store: Store) -> Path:
    """The file a store was opened on."""
    return Path(store.db.execute("PRAGMA database_list").fetchone()[2])


def within(path: str, root: Path) -> bool:
    """Whether `path` is under `root`, however the accents in either are spelled."""
    return Path(nfc(path)).is_relative_to(nfc(str(root)))


def index_folder(store: Store, embedder, root: Path, tag: str | None = None) -> None:
    from tqdm import tqdm

    files = audio.find_audio(root)
    outlines = Outlines(beside(index_path(store)))
    estimates = keys.Keys(keys.beside(index_path(store)))
    estimated = estimates.stamps()
    known = store.indexed(embedder.name)
    # macOS accepts an accented folder name composed or decomposed, so the same file can turn
    # up under two spellings. It keeps the one it was first indexed under.
    spelled = {nfc(p): p for p in store.paths()}
    names = {path: spelled.get(nfc(str(path)), str(path)) for path in files}
    gone = [p for p in known if within(p, root) and not Path(p).exists()]
    store.remove(embedder.name, gone)

    todo = []
    online = 0
    for path in files:
        stat = path.stat()
        if not stat.st_size:
            # A cloud placeholder: nothing to read until it is downloaded. If it was indexed
            # while it was here, that entry stays.
            online += 1
        elif known.get(names[path]) != (stat.st_size, stat.st_mtime):
            todo.append((path, stat))
    print(
        f"[{embedder.name}] {len(files)} audio files, {len(files) - len(todo) - online} already indexed,"
        f" {len(gone)} removed from index, {len(todo)} to embed"
        + (f", {online} online-only" if online else "")
    )

    stats = dict(todo)
    failed = []
    seconds = 0.0
    bar = tqdm(total=len(todo), desc=embedder.name, unit="file", disable=not todo)

    def finish(ready: list[tuple[Path, Heard]]) -> None:
        nonlocal seconds
        for (path, heard), vecs in zip(ready, embed_heard(embedder, [heard for _, heard in ready])):
            bar.update()
            if isinstance(vecs, RuntimeError):
                failed.append((path, str(vecs)))
                continue
            name, stamp = names[path], (stats[path].st_size, stats[path].st_mtime)
            duration = len(heard.samples) / embedder.sr
            spans = [(a / embedder.sr, b / embedder.sr) for a, b in heard.spans]
            # Estimated once per version of a file, by whichever model reaches it first. Not in the
            # reading threads: Essentia runs one at a time whatever thread it is called from.
            new = estimated.get(name) != stamp
            found = keys.estimate(heard.samples, embedder.sr) if new else None
            store.put(embedder.name, name, *stamp, duration, spans, vecs)
            outlines.put(name, *stamp, heard.levels)
            if new:
                estimates.put(name, *stamp, found)
            seconds += duration

    ready = []
    with bar:
        for path, heard in read_ahead(embedder, ((path, stat.st_size) for path, stat in todo)):
            if isinstance(heard, RuntimeError):
                bar.update()
                failed.append((path, str(heard)))
                continue
            ready.append((path, heard))
            windows = sum(len(h.spans) for _, h in ready)
            # The size counts too: silent files have no windows, but are held all the same.
            if windows >= POOL_BATCHES * embedder.batch_size or sum(h.samples.nbytes for _, h in ready) >= READ_AHEAD_BYTES:
                finish(ready)
                ready = []
        finish(ready)
    if todo:
        print(f"[{embedder.name}] embedded {seconds / 3600:.2f} h of audio")
    if tag:
        store.tag(list(names.values()), tag)
    for path, reason in failed:
        print(f"[{embedder.name}] FAILED {path}: {reason}", file=sys.stderr)


def common_root(paths: list[str]) -> str:
    return os.path.commonpath(paths) if len(paths) > 1 else os.path.dirname(paths[0])


def render_files(library: renders.Renders, paths: list[str], jobs: int = 6) -> None:
    """Give every local file among `paths` a current render, and say what is still missing.

    Without the drive, nothing can be made; the catalogue rows of files that have changed
    since their render are dropped, so no file is ever played from an older version of itself.
    """
    from collections import Counter

    from tqdm import tqdm

    have = library.stamps()
    todo, waiting = [], []
    for path in paths:
        try:
            stat = os.stat(path)
        except OSError:
            continue  # moved or deleted since it was indexed
        if not stat.st_size:
            if path not in have:
                waiting.append(path)
        elif have.get(path) != (stat.st_size, stat.st_mtime):
            todo.append((path, stat.st_size, stat.st_mtime))

    if not library.connected():
        library.forget([path for path, _, _ in todo if path in have])
        print(f"The render folder {library.root} is not there: {len(todo)} files are waiting for a render.")
        return

    def render(item):
        path, size, mtime = item
        try:
            return library.ensure(Path(path), size, mtime)
        except (RuntimeError, OSError):
            return "failed"

    counts = Counter()
    with ThreadPoolExecutor(jobs) as pool:
        for outcome in tqdm(pool.map(render, todo), total=len(todo), desc="renders", unit="file", disable=not todo):
            counts[outcome] += 1
    replaced, left = library.shrink()
    library.back_up()
    print(
        f"renders: {len(have)} in the catalogue, {counts['made']} made,"
        f" {counts['shared']} shared with an identical file"
        + (f", {counts['failed']} could not be read" if counts["failed"] else "")
    )
    if replaced or left:
        print(
            f"{replaced} renders were larger than their originals and are now exact copies of them"
            + (f"; {left} more are waiting for an original to be on this machine" if left else "")
        )
    if waiting:
        print(f"{len(waiting)} files are online-only and have no render yet. Most of them are in:")
        for folder, n in Counter(os.path.dirname(path) for path in waiting).most_common(10):
            print(f"  {n:5d}  {folder}")
