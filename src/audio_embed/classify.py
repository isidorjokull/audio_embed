"""Sound-type labels for files, assigned by CLAP from text descriptions.

Each category is a name and a description of how it sounds. A file gets the
category whose description its audio is closest to. Nothing is trained and
nothing is stored: labels are worked out from the index when the server starts,
so editing the list only needs a restart.

To use your own list, put a JSON file next to the index (data/categories.json):
    [{"name": "Drone", "description": "a sustained low drone"}, ...]
"""

import json
from pathlib import Path

import numpy as np

# The model the labels come from. Its text and audio vectors share one space.
MODEL = "clap"

DEFAULT_CATEGORIES = [
    ("Drone", "a sustained low drone"),
    ("Ambience", "the background ambience of a place"),
    ("Texture", "an abstract evolving noise texture"),
    ("Impact", "a single heavy impact or hit"),
    ("Whoosh", "a whoosh or swish passing by"),
    ("Water", "water flowing, splashing or dripping"),
    ("Wind and weather", "wind, rain or thunder"),
    ("Crackle", "crackling, popping or clicking noise"),
    ("Electricity", "electrical buzz, hum or sparks"),
    ("Machine", "a machine or engine running"),
    ("Vehicle", "a car, train or other vehicle"),
    ("Footsteps and movement", "footsteps or clothing movement"),
    ("Objects", "handling, dropping or scraping small objects"),
    ("Voice", "a human voice speaking, screaming or singing"),
    ("Crowd", "a crowd of people"),
    ("Animals", "birds, insects or other animals"),
    ("Drums", "drums or percussion"),
    ("Music", "music played on instruments"),
    ("Synth", "a synthesizer tone or musical note"),
]


def load_categories(path: Path) -> list[tuple[str, str]]:
    if path.exists():
        return [(c["name"], c["description"]) for c in json.loads(path.read_text(encoding="utf-8"))]
    return DEFAULT_CATEGORIES


def assign(file_vectors: np.ndarray, category_vectors: np.ndarray) -> np.ndarray:
    """For each file, the index of the category it is closest to."""
    return (file_vectors @ category_vectors.T).argmax(axis=1)


# Instruments CLAP picks out well enough to filter by, measured against the instrument words in the
# library's file and folder names (docs/research/scripts/instruments_threshold.py, 2026-10-26).
# Each is (the name on the page, the category words in a name that say it, descriptions whose mean
# vector is used, the score a file needs, and whether that score is taken less the file's best score
# among NOT_INSTRUMENTS). Guitar, synth, voice, bass and drums were measured too and left out: their
# best-scoring files are too often something else. Re-measure before changing the thresholds.
INSTRUMENTS = [
    ("Piano", {"piano"}, ["the sound of a piano", "a piano playing", "solo piano"], 0.165, True),
    ("Strings", {"strings", "cello"}, ["a string section", "violins and violas playing", "orchestral strings"], 0.205, True),
    ("Organ", {"organ"}, ["the sound of an organ", "a church or electric organ"], 0.331, False),
    ("Choir", {"choir"}, ["a choir singing", "many voices singing together"], 0.112, True),
    ("Bells", {"bell"}, ["a bell ringing", "bells"], 0.19, True),
]

# What a sound is when it is not an instrument: an instrument's score is taken less the best of these.
NOT_INSTRUMENTS = [d for name, d in DEFAULT_CATEGORIES if name not in ("Music", "Synth", "Drums", "Voice")] + [
    "a tambourine, shaker or cowbell",  # heard as bells otherwise
]


def instrument_vectors(embed_text) -> tuple[np.ndarray, np.ndarray]:
    """(one unit vector per instrument, one per NOT_INSTRUMENTS description), from a text embedder."""
    mine = np.stack([embed_text(descriptions).mean(axis=0) for _, _, descriptions, _, _ in INSTRUMENTS])
    return mine / np.linalg.norm(mine, axis=1, keepdims=True), embed_text(NOT_INSTRUMENTS)


def heard_instruments(file_vectors: np.ndarray, instruments: np.ndarray, others: np.ndarray) -> list[list[str]]:
    """For each file, the instruments CLAP hears in it (none for most files)."""
    scores = file_vectors @ instruments.T
    relative = scores - (file_vectors @ others.T).max(axis=1, keepdims=True)
    passes = np.stack([
        (relative if against else scores)[:, i] >= threshold
        for i, (_, _, _, threshold, against) in enumerate(INSTRUMENTS)
    ], axis=1)
    names = [name for name, *_ in INSTRUMENTS]
    return [[names[i] for i in np.flatnonzero(row)] for row in passes]


def named_instruments(categories: list[str]) -> list[str]:
    """The instruments a file's name or folders say it is, from its category labels."""
    return [name for name, words, *_ in INSTRUMENTS if words & set(categories)]
