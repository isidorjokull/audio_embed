"""Generate the tempo-experiment clips with Stable Audio 3 into WORK/clips; skips clips already made, writes WORK/manifest.csv.

WORK must hold loop100.wav, a 100 BPM drum loop as 44.1 kHz 16-bit WAV (the run of 2026-10-24 used
SD_DrumLoop_Groove_100.wav from the user's library). Never point WORK into data/ or the library.

Usage: python3 docs/research/scripts/tempo_sa3_generate.py WORK
"""
import csv, subprocess, sys
from pathlib import Path

HERE = Path(sys.argv[1])
SA3 = Path("/Users/isidor/git/stable-audio-3/optimized/mlx")
FLOAT = Path("/Users/isidor/git/audio_embed/src/audio_embed/sa3_float.py")
MODELS = {"medium": ("medium", "same-l"), "music": ("sm-music", "same-s")}
TEMPOS = [80, 90, 100, 120, 140, 160, None]
SEEDS = [1, 2, 3, 4]
PROMPTS = {
    "drums": "Drum loop, tight acoustic drum kit groove with kick, snare and hi-hats",
    "pad": "Ambient synth pad, warm and evolving",
    "arp": "Synth arpeggio loop, plucky sequenced synth",
}
LOOP = HERE / "loop100.wav"

jobs = []
for model in MODELS:
    for tempo in TEMPOS:
        for seed in SEEDS:
            for kind, prompt in PROMPTS.items():
                jobs.append(dict(model=model, source="text", kind=kind, distance="", tempo=tempo or "", seed=seed,
                                 prompt=prompt + (f", {tempo} BPM" if tempo else ""), seconds=12))
            for distance in (0.6, 0.8):
                jobs.append(dict(model=model, source="loop100", kind="drums", distance=distance, tempo=tempo or "", seed=seed,
                                 prompt=PROMPTS["drums"] + (f", {tempo} BPM" if tempo else ""), seconds=9.6))

rows = []
for i, job in enumerate(jobs):
    name = f"{job['model']}_{job['source']}_{job['kind']}_d{job['distance'] or 0}_t{job['tempo'] or 'none'}_s{job['seed']}.wav"
    out = HERE / "clips" / name
    job["file"] = name
    rows.append(job)
    if out.exists():
        continue
    dit, decoder = MODELS[job["model"]]
    cmd = [str(SA3 / ".venv/bin/python"), str(FLOAT), str(SA3 / "scripts/sa3_mlx.py"), "--prompt", job["prompt"],
           "--dit", dit, "--decoder", decoder, "--seconds", str(job["seconds"]), "--seed", str(job["seed"]), "--out", str(out)]
    if job["source"] == "loop100":
        cmd += ["--init-audio", str(LOOP), "--init-noise-level", str(job["distance"])]
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(f"{i + 1}/{len(jobs)} {name} {'ok' if result.returncode == 0 else 'FAILED ' + result.stderr[-300:]}", flush=True)

with open(HERE / "manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("done", len(rows))
