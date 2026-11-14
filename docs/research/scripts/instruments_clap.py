"""How well CLAP picks out instruments by ear, measured against the instrument words in file and folder names.

NOT RUN YET: it loads the CLAP model to embed the instrument descriptions (the audio vectors are
already in the index), so it waits for a go-ahead to load a model. It only reads the index.

For each instrument it reports, over every file CLAP has indexed:
- AUC: how often a file named for the instrument scores above one that is not (0.5 is chance);
- precision of the top 100 and top 500 files by score, which is what a "piano" filter would show first.
Files named for an instrument are the ground truth; names miss many, so precision here is a floor.

Usage: uv run python docs/research/scripts/instruments_clap.py data/index.db
"""

import sqlite3
import sys

import numpy as np

from audio_embed import search
from audio_embed.indexing import load_embedder
from audio_embed.store import Store

# Instrument -> (the category word the names give it, the descriptions CLAP is asked about; their mean is used).
INSTRUMENTS = {
    "piano": ("piano", ["the sound of a piano", "a piano playing", "solo piano"]),
    "guitar": ("guitar", ["the sound of a guitar", "an acoustic or electric guitar playing"]),
    "strings": ("strings", ["a string section", "violins and violas playing", "orchestral strings"]),
    "cello": ("cello", ["the sound of a cello", "a cello playing"]),
    "bass": ("bass", ["a bass line", "a bass guitar or synth bass"]),
    "organ": ("organ", ["the sound of an organ", "a church or electric organ"]),
    "synth": ("synth", ["a synthesizer", "an analog synth sound"]),
    "vocal": ("vocal", ["a human voice singing", "vocals"]),
    "choir": ("choir", ["a choir singing", "many voices singing together"]),
    "bell": ("bell", ["a bell ringing", "bells"]),
    "drums": ("drums", ["drums", "a drum kit playing"]),
}


def read_only(db: str) -> Store:
    store = Store.__new__(Store)   # Store() would open the file for writing
    store.db = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    return store


def auc(scores: np.ndarray, positive: np.ndarray) -> float:
    ranks = scores.argsort().argsort() + 1
    n_pos, n_neg = positive.sum(), (~positive).sum()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main():
    store = read_only(sys.argv[1])
    matrix = store.load("clap")
    means = search.file_means(matrix)
    clap = load_embedder("clap")
    for name, (word, descriptions) in INSTRUMENTS.items():
        text = clap.embed_text(descriptions).mean(axis=0)
        text /= np.linalg.norm(text)
        scores = means @ text
        positive = np.array([word in labels.get("category", []) for labels in matrix.labels])
        if positive.sum() < 20:
            print(f"{name:8s} too few named files ({positive.sum()})")
            continue
        top = scores.argsort()[::-1]
        p100, p500 = positive[top[:100]].mean(), positive[top[:500]].mean()
        print(f"{name:8s} named {positive.sum():6d}  AUC {auc(scores, positive):.2f}  top 100 {p100:.0%}  top 500 {p500:.0%}")


if __name__ == "__main__":
    main()
