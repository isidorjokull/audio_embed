"""Where to draw the line for a sure key estimate (keys.SURE).

Essentia's key strength on (a) files with a key in their name, (b) files whose category label says they are
tonal (pad, piano, ...) or not (kick, rain, ...). Prints how often the root note is right above each strength,
and how many tonal and non-tonal files pass. Reads the index read-only. Pitch salience was measured too and
dropped: noise scored higher than tonal files.

Usage: uv run python docs/research/scripts/key_strength.py data/index.db 300
"""
import random, sqlite3, subprocess, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SR = 48000
SECONDS = 30
TONAL = {"pad", "synth", "piano", "strings", "chord", "organ", "bass", "drone", "bell", "choir", "guitar", "cello"}
NOT_TONAL = {"kick", "snare", "hat", "noise", "whoosh", "impact", "water", "footsteps", "crowd", "door", "rain",
             "wind", "machine", "fire", "crackle", "vehicle", "explosion", "rumble", "breath", "cymbal", "clap",
             "ambience", "electricity", "thunder", "stone", "glass", "wood", "metal"}


def measure(job):
    import essentia.standard as es
    path, group, named = job
    out = subprocess.run(["ffmpeg", "-v", "error", "-t", str(SECONDS), "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True)
    x = np.frombuffer(out.stdout, dtype="<f4").copy()
    if len(x) < SR // 2:
        return None
    key, scale, strength = es.KeyExtractor(profileType="edma", sampleRate=SR)(x)
    return dict(path=path, group=group, named=named, key=key, scale=scale, strength=float(strength),
                seconds=len(x) / SR)


def local(path):
    p = Path(path)
    return p.is_file() and p.stat().st_size > 0


if __name__ == "__main__":
    con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
    n = int(sys.argv[2])
    rnd = random.Random(7)
    jobs = []
    named = con.execute("""SELECT f.path, GROUP_CONCAT(l.value, '|') FROM labels l JOIN files f ON f.id = l.file_id
                           WHERE l.kind = 'key' GROUP BY f.id""").fetchall()
    named = [(p, v) for p, v in named if "|" not in v]
    rnd.shuffle(named)
    jobs += [(p, "named", v) for p, v in named if local(p)][: n * 3]
    cats = con.execute("""SELECT f.path, GROUP_CONCAT(l.value, '|') FROM labels l JOIN files f ON f.id = l.file_id
                          WHERE l.kind = 'category' GROUP BY f.id""").fetchall()
    rnd.shuffle(cats)
    for group, words in (("tonal", TONAL), ("not tonal", NOT_TONAL)):
        picked = [p for p, v in cats if set(v.split("|")) <= words and local(p)][:n]
        jobs += [(p, group, None) for p in picked]
    with Pool(8) as pool:
        rows = [row for row in pool.imap_unordered(measure, jobs) if row]
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    flats = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
    tonic = lambda k: names.index(flats.get(k, k))
    right = lambda r: tonic(r["named"].removesuffix("m")) == tonic(r["key"])
    for what, chosen in (("single notes", lambda r: r["seconds"] < 4), ("passages", lambda r: r["seconds"] >= 4)):
        group = [r for r in rows if r["group"] == "named" and chosen(r)]
        for floor in (0, 0.75, 0.8, 0.85, 0.9):
            kept = [r for r in group if r["strength"] >= floor]
            if kept:
                print(f"{what}, strength >= {floor}: {len(kept)}/{len(group)} kept, root note right {sum(map(right, kept)) / len(kept):.0%}")
    for group in ("tonal", "not tonal"):
        some = [r for r in rows if r["group"] == group]
        print(f"{group} ({len(some)}): " + "  ".join(f">= {f}: {sum(r['strength'] >= f for r in some) / len(some):.0%}" for f in (0.75, 0.8, 0.85, 0.9)))
