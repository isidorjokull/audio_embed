"""Where to draw the line for an instrument filter from CLAP: per instrument, how many files a score
threshold lets in and how many of those are named for the instrument.

Two scores are compared: CLAP's own (the file's closeness to the instrument's descriptions), and that
score less the file's closeness to the best of the sound categories in classify.py, which are not
instruments, so that a file that is plainly something else does not count. It loads the CLAP model to
embed the descriptions (the audio vectors are already in the index) and only reads the index.

Usage: uv run python docs/research/scripts/instruments_threshold.py COPY_OF_INDEX.db
"""

import sys
from pathlib import Path

import numpy as np

from audio_embed import classify, search
from audio_embed.indexing import load_embedder

sys.path.insert(0, str(Path(__file__).parent))
from instruments_clap import INSTRUMENTS, auc, read_only  # noqa: E402

NOT_INSTRUMENTS = [d for name, d in classify.DEFAULT_CATEGORIES if name not in ("Music", "Synth", "Drums", "Voice")]


def main():
    matrix = read_only(sys.argv[1]).load("clap")
    means = search.file_means(matrix)
    clap = load_embedder("clap")
    other = means @ clap.embed_text(NOT_INSTRUMENTS).T
    best_other = other.max(axis=1)
    for name, (word, descriptions) in INSTRUMENTS.items():
        text = clap.embed_text(descriptions).mean(axis=0)
        text /= np.linalg.norm(text)
        raw = means @ text
        named = np.array([word in labels.get("category", []) for labels in matrix.labels])
        for how, scores in (("raw", raw), ("relative", raw - best_other)):
            print(f"\n{name} ({how}): AUC {auc(scores, named):.3f}, {named.sum()} named")
            order = np.sort(scores)[::-1]
            for count in (50, 100, 200, 400, 800, 1600, 3200):
                if count > len(order):
                    break
                t = order[count - 1]
                above = scores >= t
                print(f"  threshold {t:+.4f}: {above.sum():5d} files, {named[above].mean():4.0%} named, "
                      f"{named[above].sum() / named.sum():4.0%} of the named")
        rel = raw - best_other
        top = np.argsort(-rel)
        unnamed = [i for i in top[:400] if not named[i]][:12]
        print("  unnamed in the top 400 (relative):")
        for i in unnamed:
            print("   ", "/".join(Path(matrix.paths[i]).parts[-3:])[:110])


if __name__ == "__main__":
    main()
