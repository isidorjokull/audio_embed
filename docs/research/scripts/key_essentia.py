"""Essentia's KeyExtractor with several key profiles, on the same files as keys.py (ground truth from there).

Usage: uv run --no-project --python 3.11 --with essentia --with numpy python docs/research/scripts/key_essentia.py OUT_JSON  (the JSON written by key_from_names.py)
"""
import json, subprocess, sys
import numpy as np
import essentia.standard as es

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
ALIAS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
results = json.load(open(sys.argv[1]))

def decode(path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-t", "30", "-i", path, "-ac", "1", "-ar", "44100", "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(out.stdout, dtype="<f4").copy()

def parse(label):
    minor = label.endswith("m")
    root = label[:-1] if minor else label
    return NAMES.index(ALIAS.get(root, root)), ("minor" if minor else None)

audio = {r["path"]: decode(r["path"]) for r in results}
for profile in ["edma", "bgate", "temperley", "krumhansl", "shaath"]:
    extract = es.KeyExtractor(profileType=profile)
    notes = [0, 0]; tonic = [0, 0]; exact = [0, 0]; fifth_rel = [0, 0]; sure = []
    for r in results:
        key, scale, strength = extract(audio[r["path"]])
        g = NAMES.index(ALIAS.get(key, key))
        t, mode = parse(r["label"])
        if r["note"]:
            notes[0] += g == t; notes[1] += 1
            continue
        tonic[0] += g == t; tonic[1] += 1
        sure.append((strength, g == t))
        if mode == "minor" or r["label"].endswith("m"):
            exact[0] += g == t and scale == "minor"; exact[1] += 1
            rel = scale == "major" and (t + 3) % 12 == g
            fifth = scale == "minor" and (g - t) % 12 in (5, 7)
            fifth_rel[0] += rel or fifth; fifth_rel[1] += 1
    sure.sort(key=lambda s: -s[0])
    half = sure[: len(sure) // 2]; quarter = sure[: len(sure) // 4]
    print(f"{profile:9s}: single notes {notes[0]/notes[1]:.0%} | passages tonic {tonic[0]/tonic[1]:.0%}, "
          f"most sure half {sum(ok for _, ok in half)/len(half):.0%}, most sure quarter {sum(ok for _, ok in quarter)/len(quarter):.0%} | "
          f"minor named: exact {exact[0]/exact[1]:.0%}, a fifth or relative off {fifth_rel[0]/fifth_rel[1]:.0%}")
