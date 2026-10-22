"""The server's routes, on a small library indexed with a stand-in model (no real model is loaded)."""

import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from starlette.testclient import TestClient

from audio_embed import server
from audio_embed.cli import index_folder
from audio_embed.store import Store


class Fake:
    name, sr, window_s, batch_size = "fake", 8000, 1.0, 2

    def embed_audio(self, windows):
        return np.tile(np.array([1, 0, 0], dtype=np.float32), (len(windows), 1))

    def embed_text(self, texts):
        return np.tile(np.array([1, 0, 0], dtype=np.float32), (len(texts), 1))


def write_wav(path: Path, pitch: float = 440, seconds: float = 1.0) -> Path:
    sr = 8000
    tone = (np.sin(2 * np.pi * pitch * np.arange(int(seconds * sr)) / sr) * 16000).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(tone.tobytes())
    return path


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A library of a few files, indexed, with the page's server over it."""
    lib = tmp_path / "lib"
    files = {
        "rain": write_wav(lib / "rain.wav", 300),
        "wind": write_wav(lib / "wind.wav", 500),
    }
    data = tmp_path / "data"
    data.mkdir()
    embedder = Fake()
    monkeypatch.setattr(server, "load_embedder", lambda name: embedder)

    def reindex():
        index_folder(Store(data / "index.db"), embedder, lib)

    reindex()
    page = TestClient(server.create_app(data / "index.db"))

    def file_id(path):
        return Store(data / "index.db").db.execute("SELECT id FROM files WHERE path = ?", (str(path),)).fetchone()[0]

    return SimpleNamespace(lib=lib, data=data, files=files, page=page, file_id=file_id, reindex=reindex)


def test_memberships_say_every_collection_a_file_is_in(site):
    rain, wind = site.file_id(site.files["rain"]), site.file_id(site.files["wind"])
    site.page.post("/api/collections/Picks", json={"id": rain, "keep": True})
    site.page.post("/api/collections/Drones", json={"id": rain, "keep": True})
    site.page.post("/api/collections/Drones", json={"id": wind, "keep": True})
    assert site.page.get("/api/memberships").json() == {str(rain): ["Drones", "Picks"], str(wind): ["Drones"]}


def test_a_run_can_be_stopped_from_the_page(site, monkeypatch):
    calls = []
    monkeypatch.setattr(server.generate.Generator, "stop", lambda self, run: calls.append(run) or run == "known")
    assert site.page.post("/api/generate/known/stop").json() == {"stopping": True}
    assert site.page.post("/api/generate/unknown/stop").status_code == 404
    assert calls == ["known", "unknown"]
