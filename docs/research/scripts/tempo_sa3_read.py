"""Read the tempo of each WAV given with Essentia's beat tracker; print path, bpm, confidence.

Usage: uv run --no-project --python 3.11 --with essentia --with numpy python docs/research/scripts/tempo_sa3_read.py WORK/clips/*.wav > WORK/tempos.tsv
"""
import subprocess, sys
import numpy as np
import essentia.standard as es
track = es.RhythmExtractor2013(method="multifeature")
for path in sys.argv[1:]:
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "44100", "-f", "f32le", "-"], capture_output=True)
    x = np.frombuffer(out.stdout, dtype="<f4").copy()
    bpm, beats, conf, _, _ = track(x)
    print(f"{path}\t{bpm:.1f}\t{conf:.2f}", flush=True)
