"""How well a plain pitch-class key finder agrees with the keys written in file names.

Reads the index read-only and decodes audio with ffmpeg; writes only to stdout and a JSON file in the scratchpad.
Usage: uv run python docs/research/scripts/key_from_names.py data/index.db OUT_JSON [--limit N]
"""

import json
import random
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np

SR = 22050
SECONDS = 30
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#", "Cb": "B", "Fb": "E", "E#": "F", "B#": "C"}
PROFILES = {
    # Krumhansl and Kessler (1982), from listeners' ratings.
    "krumhansl": ([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
                  [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]),
    # Temperley (2007), from counts in the Kostka-Payne corpus.
    "temperley": ([0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400],
                  [0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330]),
}


def parse(label: str):
    """(tonic 0-11, 'major'/'minor' or None when the name does not say) from a label such as 'F#', 'Bbm', 'Em'."""
    minor = label.endswith("m")
    root = label[:-1] if minor else label
    root = FLATS.get(root, root)
    if root not in NAMES:
        return None
    return NAMES.index(root), "minor" if minor else None   # a bare "F#" in a name may be either


def decode(path: str) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-v", "error", "-t", str(SECONDS), "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True)
    return np.frombuffer(out.stdout, dtype="<f4")


def chroma(x: np.ndarray) -> np.ndarray:
    """Spectral magnitude per pitch class, from 30 Hz to 1 kHz, summed over the whole excerpt.

    Plain magnitudes: a log scale (tried first) let the noise floor of the many high bins outweigh the notes,
    and single notes were then right only 37% of the time instead of 70%.
    """
    n, hop = 16384, 8192
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop] * np.hanning(n)
    spectrum = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(n, 1 / SR)
    band = (freqs >= 30) & (freqs <= 1000)
    pitch = np.round(12 * np.log2(freqs[band] / 440.0)).astype(int) % 12   # 0 is A
    out = np.zeros(12)
    np.add.at(out, (pitch + 9) % 12, spectrum[:, band].sum(axis=0))    # move so that 0 is C
    return out


def scores(c: np.ndarray, profile) -> np.ndarray:
    """Correlation with each of the 24 keys: 0-11 major on C..B, 12-23 minor."""
    major, minor = (np.array(p) for p in profile)
    rows = [np.corrcoef(c, np.roll(major, k))[0, 1] for k in range(12)] + [np.corrcoef(c, np.roll(minor, k))[0, 1] for k in range(12)]
    return np.array(rows)


def judge(guess: int, tonic: int, mode: str | None) -> str:
    """How a guessed key relates to the named one, as in the MIREX key task."""
    g_tonic, g_mode = guess % 12, "minor" if guess >= 12 else "major"
    if mode is None:   # the name gives only the tonic
        return "same tonic" if g_tonic == tonic else ("relative" if (g_mode == "minor" and (g_tonic + 3) % 12 == tonic) or (g_mode == "major" and (g_tonic + 9) % 12 == tonic) else "other")
    if g_tonic == tonic and g_mode == mode:
        return "exact"
    if g_mode == mode and (g_tonic - tonic) % 12 in (5, 7):
        return "fifth"
    if g_mode != mode and ((mode == "minor" and (tonic + 3) % 12 == g_tonic) or (mode == "major" and (tonic + 9) % 12 == g_tonic)):
        return "relative"
    if g_tonic == tonic:
        return "parallel"
    return "other"


def named_keys(path: str) -> list[str]:
    from audio_embed import labels
    return sorted(labels._keys(labels.nfc(Path(path).stem)))


def single_note(path: str, seconds: float) -> bool:
    """A one-shot: short, and not named as a loop, a phrase or with a tempo."""
    name = Path(path).stem.lower()
    return seconds < 4 and not any(w in name for w in ("loop", "bpm", "phrase", "progression", "chord", "melod", "arp"))


def main():
    db, out = sys.argv[1], Path(sys.argv[2])
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 400
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("""SELECT f.path, GROUP_CONCAT(l.value, '|') FROM labels l JOIN files f ON f.id = l.file_id
                          WHERE l.kind = 'key' GROUP BY f.id""").fetchall()
    rows = [(path, named_keys(path)) for path, _ in rows]
    rows = [(path, keys) for path, keys in rows if len(keys) == 1]   # one key named, no doubt
    random.Random(1).shuffle(rows)
    results = []
    for path, (label,) in rows:
        if len(results) >= limit:
            break
        named = parse(label)
        p = Path(path)
        if named is None or not p.is_file() or p.stat().st_size == 0:   # skip online-only stand-ins
            continue
        x = decode(path)
        if len(x) < SR or np.sqrt(np.mean(x ** 2)) < 1e-4:
            continue
        c = chroma(x)
        entry = {"path": path, "label": label, "seconds": len(x) / SR, "note": single_note(path, len(x) / SR),
                 "top": int(np.argmax(c))}
        for name, profile in PROFILES.items():
            s = scores(c, profile)
            order = np.argsort(s)[::-1]
            entry[name] = {"guess": int(order[0]), "margin": float(s[order[0]] - s[order[1]]), "best": float(s[order[0]]),
                           "verdict": judge(int(order[0]), *named)}
        results.append(entry)
    out.write_text(json.dumps(results, indent=1))
    weights = {"exact": 1.0, "fifth": 0.5, "relative": 0.3, "parallel": 0.2, "other": 0.0}
    notes = [r for r in results if r["note"]]
    passages = [r for r in results if not r["note"]]
    print(f"{len(results)} files with one key in the name ({len(passages)} passages, {len(notes)} single notes), of {len(rows)}")
    print(f"single notes: strongest pitch class is the named one in {sum(r['top'] == parse(r['label'])[0] for r in notes) / max(1, len(notes)):.0%}")
    for name in PROFILES:
        for title, group in [("passages, mode named", [r for r in passages if "m" in r["label"][1:] or parse(r["label"])[1]]),
                             ("passages, any named key", passages)]:
            verdicts = [r[name]["verdict"] for r in group]
            print(f"\n{name}: {title} ({len(group)} files)")
            print("  " + "  ".join(f"{v} {verdicts.count(v) / max(1, len(verdicts)):.0%}" for v in ["exact", "same tonic", "fifth", "relative", "parallel", "other"]))
            print(f"  tonic right {sum(r[name]['guess'] % 12 == parse(r['label'])[0] for r in group) / max(1, len(group)):.0%}")
            for keep in (1.0, 0.5, 0.25):
                sure = sorted(group, key=lambda r: -r[name]["margin"])[: max(1, int(len(group) * keep))]
                tonic = sum(r[name]["guess"] % 12 == parse(r["label"])[0] for r in sure) / len(sure)
                print(f"  most confident {keep:.0%}: tonic right {tonic:.0%}")


if __name__ == "__main__":
    main()
