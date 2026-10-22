"""Run Stable Audio 3's own script, with the clip it makes written as 32-bit float.

Its decoder often goes past full scale, and the script writes 16-bit WAV after
cutting everything past full scale off flat, so loud clips came back clipped.
Written as float, nothing is cut off, and this tool turns a clip down as a whole
where it has to (`splice.fit`). The checkout itself is not changed: its script is
loaded as it is and only the function that writes the WAV is swapped.

Run in the checkout's own Python, so it imports nothing from this project:

    <checkout>/.venv/bin/python sa3_float.py <checkout>/scripts/sa3_mlx.py <its arguments>

If the script no longer has a `save_wav`, it runs unchanged and writes 16-bit as before.
"""

import importlib.util
import struct
import sys
from pathlib import Path


def write_float_wav(path, audio, sample_rate: int) -> None:
    """Write (channels, samples) audio as a 32-bit float WAV, as it is: nothing past full scale is cut off."""
    import numpy as np

    audio = np.asarray(audio, dtype=np.float32)
    if not np.isfinite(audio).all():
        bad = int((~np.isfinite(audio)).sum())
        raise RuntimeError(f"refusing to write WAV — audio contains {bad} non-finite samples (NaN/Inf)")
    frames = np.ascontiguousarray(audio.T, dtype="<f4")
    channels = frames.shape[1]
    data = frames.tobytes()
    # Format 3 is IEEE float. A float WAV also carries a "fact" chunk with its length in samples.
    fmt = struct.pack("<HHIIHHH", 3, channels, sample_rate, sample_rate * channels * 4, channels * 4, 32, 0)
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 12 + 8 + len(data)) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt)
        f.write(b"fact" + struct.pack("<II", 4, frames.shape[0]))
        f.write(b"data" + struct.pack("<I", len(data)) + data)


def load(script: Path):
    """The Stable Audio 3 script as a module, with its WAV writer swapped. Nothing in it runs yet."""
    sys.path.insert(0, str(script.parent))
    spec = importlib.util.spec_from_file_location(script.stem, script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[script.stem] = module
    spec.loader.exec_module(module)
    if hasattr(module, "save_wav"):
        rate = getattr(module, "SAMPLE_RATE", 44100)

        def save_wav(path, audio, sample_rate=rate):
            write_float_wav(path, audio, sample_rate)

        module.save_wav = save_wav
    return module


def main() -> None:
    script = Path(sys.argv[1])
    sys.argv = [str(script), *sys.argv[2:]]
    load(script).main()


if __name__ == "__main__":
    main()
