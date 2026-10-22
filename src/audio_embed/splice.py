"""Arithmetic on the samples of a clip, with no model in it.

Stable Audio 3 can make one stretch of a clip anew while it hears the rest. It works
in steps of 4096 samples and keeps the rest exactly only in its own compressed form,
so this tool takes just the new stretch from what comes back and joins it into the
clip it sent. Everything here works on 44.1 kHz 16-bit stereo, the WAV that
`generate.cut` writes and Stable Audio 3 reads. What Stable Audio 3 writes back is
32-bit float (see sa3_float.py), which can go past full scale; a clip is turned
down as a whole when it does, never cut off.
"""

import math
import struct
import wave
from pathlib import Path

import numpy as np

SR = 44100
# One step of Stable Audio 3's compressed form, in samples.
STEP = 4096
# How long the old and the new audio overlap at each edge of a part: 30 ms.
FADE = round(0.03 * SR)
# Full scale in 16-bit units, and where the peak of a clip that went past it is brought down to: 0.3 dB below.
FULL = 32767
CEILING = FULL * 10 ** (-0.3 / 20)


def read(path: Path) -> np.ndarray:
    """The samples of a WAV as (n, 2) 16-bit integers."""
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (SR, 2, 2):
            raise ValueError(f"{path} is not a 44.1 kHz 16-bit stereo WAV.")
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1, 2).copy()


def read_made(path: Path) -> np.ndarray:
    """What Stable Audio 3 wrote, as (n, 2) floats in 16-bit units, so past full scale is past 32767.

    Reads its 32-bit float WAV, and the 16-bit one it writes when run without sa3_float.py.
    """
    data = Path(path).read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path} is not a WAV file.")
    chunks, at = {}, 12
    while at + 8 <= len(data):
        name, size = data[at:at + 4], struct.unpack("<I", data[at + 4:at + 8])[0]
        chunks.setdefault(name, data[at + 8:at + 8 + size])
        at += 8 + size + size % 2
    if b"fmt " not in chunks or b"data" not in chunks:
        raise ValueError(f"{path} is not a WAV file.")
    form, channels, rate, _, _, bits = struct.unpack("<HHIIHH", chunks[b"fmt "][:16])
    if (rate, channels) != (SR, 2) or (form, bits) not in ((1, 16), (3, 32)):
        raise ValueError(f"{path} is not 44.1 kHz stereo 16-bit or 32-bit float.")
    raw = chunks[b"data"]
    if form == 1:
        return np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<i2").reshape(-1, 2).astype(np.float64)
    return np.frombuffer(raw[: len(raw) // 8 * 8], dtype="<f4").reshape(-1, 2).astype(np.float64) * FULL


def fit(samples: np.ndarray) -> np.ndarray:
    """Samples in 16-bit units as 16-bit integers. A clip that goes past full scale is turned down as a whole to fit."""
    out = np.asarray(samples, dtype=np.float64)
    peak = float(np.abs(out).max()) if out.size else 0.0
    if peak > FULL + 0.5:
        out = out * (CEILING / peak)
    return np.clip(np.rint(out), -32768, 32767).astype("<i2")


def write(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(np.ascontiguousarray(samples, dtype="<i2").tobytes())


def snap(seconds: float) -> int:
    """The sample nearest a time that lies on a step."""
    return int(round(seconds * SR / STEP)) * STEP


def clock(samples: int) -> str:
    """A count of samples as the seconds Stable Audio 3 is told.

    It rounds seconds up to a whole step, so the time is written a little short
    (one to two millionths of a second): a whole number of steps is then never
    read as one step more, and the length of the file it writes is still exact.
    """
    return f"{max(0, math.floor(samples / SR * 1e6) - 1) / 1e6:.6f}"


def whole_steps(samples: np.ndarray) -> np.ndarray:
    """A clip without the end that does not fill a step."""
    return samples[: len(samples) // STEP * STEP]


def turn(samples: np.ndarray, by: int) -> np.ndarray:
    """A clip started `by` samples in, with what came before moved to the end, so its end and start meet inside it."""
    return np.roll(samples, -by, axis=0)


def turn_back(samples: np.ndarray, by: int) -> np.ndarray:
    return np.roll(samples, by, axis=0)


def join(original: np.ndarray, made: np.ndarray, start: int, end: int, fade: int = FADE) -> np.ndarray:
    """`original` with samples `start` to `end` taken from `made`, crossfaded just outside that part.

    An `end` past the end of `original` makes the clip that much longer.
    """
    if not 0 <= start < end:
        raise ValueError("The part to join has no length.")
    if len(made) < end:
        raise ValueError("Stable Audio 3 returned a shorter clip than was asked for.")
    kept = len(original)
    out = np.zeros((max(kept, end), 2), dtype=np.float64)
    out[:kept] = original
    out[start:end] = made[start:end]
    before = min(fade, start)
    if before:
        ramp = (np.arange(1, before + 1) / (before + 1))[:, None]
        out[start - before:start] = original[start - before:start] * (1 - ramp) + made[start - before:start] * ramp
    after = max(0, min(fade, kept - end, len(made) - end))
    if after:
        ramp = (np.arange(1, after + 1) / (after + 1))[:, None]
        out[end:end + after] = made[end:end + after] * (1 - ramp) + original[end:end + after] * ramp
    return fit(out)


def fade_out(samples: np.ndarray, fade: int = FADE) -> np.ndarray:
    """A clip with its last 30 ms taken down to nothing, for an end that new audio runs straight into."""
    out = samples.astype(np.float64)
    n = min(fade, len(out))
    if n:
        out[len(out) - n:] *= (np.arange(n, 0, -1) / (n + 1))[:, None]
    return fit(out)
