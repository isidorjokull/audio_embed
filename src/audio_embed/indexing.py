"""Indexing a folder: embed what is new or changed, store its outline and key, and make its render."""

import os
import sys
from pathlib import Path

import numpy as np

from . import audio, keys, renders
from .labels import nfc
from .outlines import Outlines, beside
from .store import Store

# Optional, next to the index: {"/some/folder": {"source": "foley"}} labels everything under a folder.
LOCATIONS = "locations.json"


def load_embedder(name: str):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import transformers

    transformers.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
    from . import models

    return models.load(name)


def embed_file(embedder, path: Path, key: bool = False):
    """Returns (duration_s, spans in seconds, vectors, waveform outline, estimated key) for a file.

    Spans and vectors cover the non-silent windows; the outline covers the whole file.
    The key is estimated only when `key` is set (see keys.estimate), and is None otherwise.
    """
    samples = audio.decode(path, embedder.sr)
    spans = [
        (a, b)
        for a, b in audio.window_spans(len(samples), embedder.sr, embedder.window_s)
        if not audio.is_silent(samples[a:b])
    ]
    batches = [
        embedder.embed_audio([samples[a:b] for a, b in spans[i : i + embedder.batch_size]])
        for i in range(0, len(spans), embedder.batch_size)
    ]
    vecs = np.concatenate(batches) if batches else np.zeros((0, 0), dtype=np.float32)
    seconds = [(a / embedder.sr, b / embedder.sr) for a, b in spans]
    found = keys.estimate(samples, embedder.sr) if key else None
    return len(samples) / embedder.sr, seconds, vecs, audio.outline(samples), found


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

    failed = []
    seconds = 0.0
    for path, stat in tqdm(todo, desc=embedder.name, unit="file", disable=not todo):
        # Estimated once per version of a file, by whichever model reaches it first.
        stamp = (stat.st_size, stat.st_mtime)
        try:
            duration, spans, vecs, levels, found = embed_file(embedder, path, key=estimated.get(names[path]) != stamp)
        except RuntimeError as e:
            failed.append((path, str(e)))
            continue
        store.put(embedder.name, names[path], stat.st_size, stat.st_mtime, duration, spans, vecs)
        outlines.put(names[path], stat.st_size, stat.st_mtime, levels)
        if estimated.get(names[path]) != stamp:
            estimates.put(names[path], stat.st_size, stat.st_mtime, found)
        seconds += duration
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
    from concurrent.futures import ThreadPoolExecutor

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
