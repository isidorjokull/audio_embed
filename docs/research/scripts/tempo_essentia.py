"""How well Essentia's beat tracker reads the tempo written in loop names. Reads the index read-only.

Usage: uv run --no-project --python 3.11 --with essentia --with numpy python docs/research/scripts/tempo_essentia.py data/index.db 400
"""
import random, sqlite3, subprocess, sys
from pathlib import Path
import numpy as np
import essentia.standard as es

con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
rows = con.execute("""SELECT f.path, GROUP_CONCAT(l.value, '|') FROM labels l JOIN files f ON f.id = l.file_id
                      WHERE l.kind = 'bpm' GROUP BY f.id""").fetchall()
rows = [(p, float(v)) for p, v in rows if "|" not in v]
random.Random(2).shuffle(rows)
track = es.RhythmExtractor2013(method="multifeature")
acc1 = acc2 = n = 0
off = []
for path, named in rows:
    if n >= int(sys.argv[2]):
        break
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        continue
    out = subprocess.run(["ffmpeg", "-v", "error", "-t", "30", "-i", path, "-ac", "1", "-ar", "44100", "-f", "f32le", "-"], capture_output=True)
    x = np.frombuffer(out.stdout, dtype="<f4").copy()
    if len(x) < 44100 * 3:
        continue
    bpm = track(x)[0]
    n += 1
    ratio = bpm / named
    acc1 += abs(ratio - 1) <= 0.04
    acc2 += any(abs(ratio * k - 1) <= 0.04 for k in (1, 2, 0.5, 3, 1 / 3))
    off.append(abs(ratio - 1))
print(f"{n} loops of 3 s or more with a tempo in the name")
print(f"within 4% of the named tempo: {acc1 / n:.0%}; counting double, half and triple time as right: {acc2 / n:.0%}")
print(f"median error {np.median(off):.1%}")
