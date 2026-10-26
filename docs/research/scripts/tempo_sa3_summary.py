"""Summarise WORK/tempos.tsv (from tempo_sa3_read.py) against WORK/manifest.csv: how often a clip's read tempo matches the asked one.

Usage: python3 docs/research/scripts/tempo_sa3_summary.py WORK
"""
import csv, statistics, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(sys.argv[1])
read = {}
for line in (HERE / "tempos.tsv").read_text().splitlines():
    path, bpm, conf = line.split("\t")
    read[Path(path).name] = (float(bpm), float(conf))


def near(a, b, tol=0.04):
    return abs(a / b - 1) <= tol


def octave(a, b):
    return any(near(a * k, b) for k in (1, 2, 0.5, 1.5, 2 / 3))


groups = defaultdict(list)
for row in csv.DictReader(open(HERE / "manifest.csv")):
    bpm, conf = read[row["file"]]
    groups[(row["model"], row["source"], row["kind"], row["distance"])].append((row["tempo"], int(row["seed"]), bpm, conf))

for key, items in sorted(groups.items()):
    asked = [(int(t), b, c) for t, _, b, c in items if t]
    none = [b for t, _, b, c in items if not t]
    exact = sum(near(b, t) for t, b, c in asked)
    loose = sum(octave(b, t) for t, b, c in asked)
    errs = [abs(b / t - 1) for t, b, c in asked]
    sure = [(t, b) for t, b, c in asked if c >= 2.5]
    print(f"\n{' / '.join(k for k in key if k)}: {len(asked)} clips with a tempo asked")
    print(f"  within 4%: {exact}/{len(asked)}  counting half/double/3:2: {loose}/{len(asked)}  median error {statistics.median(errs):.1%}"
          f"  median confidence {statistics.median(c for _, _, c in asked):.2f}")
    if sure:
        print(f"  confident reads (>=2.5): {len(sure)}, within 4%: {sum(near(b, t) for t, b in sure)}")
    if key[1] == "loop100":
        print(f"  read as the sample's 100 BPM (or half/double): {sum(octave(b, 100) for t, b, c in asked)}/{len(asked)}")
    by_tempo = defaultdict(list)
    for t, b, c in asked:
        by_tempo[t].append(b)
    print("  per tempo: " + "  ".join(f"{t}->{','.join(f'{b:.0f}' for b in bs)}" for t, bs in sorted(by_tempo.items())))
    print(f"  no tempo in prompt: {', '.join(f'{b:.0f}' for b in none)}")
