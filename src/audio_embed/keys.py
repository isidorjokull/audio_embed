"""Estimated keys: the key Essentia hears in a file, for files whose name gives none.

Stored in their own SQLite file next to the index, one row per file path, keyed by
size and modification time like the outlines and for the same reason: the server
re-reads index.db whenever it changes. An estimate needs the audio, so it cannot
go in `labels`, which `audio-embed labels` rebuilds from names alone.

Every estimate is stored with its strength; only the sure ones are used (SURE).
Delete the file and `audio-embed keys`, or indexing, makes it again.
"""

import sqlite3
import threading
from pathlib import Path

import numpy as np

# Below this strength an estimate is not used. Measured on 2026-10-25 against 766 files with a key
# in their name: above it the root note is right about 7 times in 10 (single notes 9 in 10),
# against about 5 in 10 for all; and it leaves out 96% of drums, foley and noise. Re-measure
# (docs/research/scripts/key_strength.py) before changing it.
SURE = 0.85
# How much of a file is listened to. Measured on the first 30 seconds.
SECONDS = 30
# Essentia's key profile that agreed best with the names (docs/research/2026-10-23-ideas-from-a-usage-session.md).
PROFILE = "edma"
# One spelling per key, so "Eb" and "D#" are one value to filter on: sharps, as most names in the library use.
SHARPS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#", "Cb": "B", "Fb": "E", "E#": "F", "B#": "C"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS keys (
    path TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    key TEXT NOT NULL,
    strength REAL NOT NULL
)
"""


def spelled(key: str) -> str:
    """A key as "C#" or "C#m" whichever way it was written: "Ebm" -> "D#m"."""
    minor = key.endswith("m")
    root = key[:-1] if minor else key
    return SHARPS.get(root, root) + ("m" if minor else "")


def estimate(samples: np.ndarray, sr: int) -> tuple[str, float] | None:
    """(key, strength) of mono samples, e.g. ("Am", 0.91); None for less than half a second of sound."""
    samples = samples[: SECONDS * sr]
    if len(samples) < sr // 2 or not np.any(samples):
        return None
    import essentia.standard as es

    key, scale, strength = es.KeyExtractor(profileType=PROFILE, sampleRate=sr)(np.ascontiguousarray(samples, dtype=np.float32))
    return spelled(key + ("m" if scale == "minor" else "")), float(strength)


def beside(db_path: Path) -> Path:
    """Where the estimated keys for an index live."""
    return db_path.parent / "keys.db"


class Keys:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        # One connection shared by threads, guarded by a lock.
        self.db = sqlite3.connect(path, timeout=30, check_same_thread=False)
        self.db.execute(SCHEMA)
        self._lock = threading.Lock()

    def put(self, path: str, size: int, mtime: float, found: tuple[str, float] | None) -> None:
        """`found` is what `estimate` returned. A file with nothing to hear is stored too, so it is not tried again."""
        key, strength = found or ("", 0.0)
        with self._lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO keys VALUES (?, ?, ?, ?, ?)", (path, size, mtime, key, strength))

    def stamps(self) -> dict[str, tuple[int, float]]:
        """path -> (size, mtime) of the file version each stored estimate was made from."""
        with self._lock:
            return {path: (size, mtime) for path, size, mtime in self.db.execute("SELECT path, size, mtime FROM keys")}

    def sure(self) -> dict[str, str]:
        """path -> key, for every estimate at least SURE.

        Whatever version of the file it was made from: a file that has gone online-only
        is 0 bytes on disk now, and its estimate still stands.
        """
        with self._lock:
            return dict(self.db.execute("SELECT path, key FROM keys WHERE strength >= ?", (SURE,)))
