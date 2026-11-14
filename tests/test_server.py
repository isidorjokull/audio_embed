"""The server's routes, on a small library indexed with a stand-in model (no real model is loaded)."""

import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from starlette.testclient import TestClient

from audio_embed import server
from audio_embed.indexing import index_folder
from audio_embed.store import Store


class Fake:
    name, sr, window_s, batch_size = "clap", 8000, 1.0, 2  # listed as CLAP, the model results are shown for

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
    """A library of a few files, indexed, with the page's server over it.

    Every TestClient is made with base_url="http://127.0.0.1", because the server refuses any other host name.
    """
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
    page = TestClient(server.create_app(data / "index.db"), base_url="http://127.0.0.1")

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


@pytest.fixture
def copies(site, monkeypatch):
    """The bench library with a set of three identical files and a pair, and a Trash that is a list."""
    import shutil

    from audio_embed import duplicates

    lib = site.lib
    for name in ["a/kick.wav", "b/kick.wav", "c/kick.wav"]:
        write_wav(lib / name, 60)
    write_wav(lib / "a/snare.wav", 200, seconds=1.5)
    shutil.copy(lib / "a/snare.wav", lib / "b/snare.wav")
    site.reindex()
    site.page = TestClient(server.create_app(site.data / "index.db"), base_url="http://127.0.0.1")  # one that has read the index with the copies in it
    binned = []

    def trash(paths):
        for path in paths:
            binned.append(path)
            Path(path).unlink()
        return paths

    monkeypatch.setattr(duplicates, "trash", trash)
    site.binned = binned
    site.id = lambda name: site.file_id(lib / name)
    return site


def test_chosen_copies_go_to_the_trash_and_leave_the_index(copies):
    site = copies
    site.page.post("/api/collections/Kit", json={"id": site.id("b/kick.wav"), "keep": True})
    said = site.page.post("/api/duplicates/trash", json={"ids": [site.id("b/kick.wav"), site.id("c/kick.wav")]}).json()
    assert sorted(Path(p).relative_to(site.lib).as_posix() for p in site.binned) == ["b/kick.wav", "c/kick.wav"]
    assert said["freed"] == 2 * (site.lib / "a/kick.wav").stat().st_size and said["refused"] == []
    # The collection now points at the copy that stayed, and the copies that went are no longer listed anywhere.
    assert [hit["name"] for hit in site.page.get("/api/collections/Kit").json()["hits"]] == ["kick"]
    assert site.page.get("/api/collections/Kit").json()["missing"] == 0
    names = [hit["folder"] + "/" + hit["name"] for s in site.page.get("/api/duplicates").json()["sets"] for hit in s["hits"]]
    assert names == ["a/snare", "b/snare"]
    paths = [p for p, in Store(site.data / "index.db").db.execute(
        "SELECT f.path FROM files f JOIN indexed i ON i.file_id = f.id")]
    assert str(site.lib / "b/kick.wav") not in paths and str(site.lib / "a/kick.wav") in paths


def test_the_last_copy_of_a_set_never_goes(copies):
    site = copies
    said = site.page.post("/api/duplicates/trash", json={"ids": [site.id("a/snare.wav"), site.id("b/snare.wav")]}).json()
    assert site.binned == [] and said["trashed"] == []
    assert {r["why"] for r in said["refused"]} == {"Every copy was picked. At least one must stay."}


def test_a_copy_that_changed_since_it_was_listed_is_kept(copies):
    site = copies
    site.page.get("/api/duplicates")  # listed while identical
    with open(site.lib / "c/kick.wav", "r+b") as f:
        f.seek(100)
        f.write(b"\x01\x02")
    said = site.page.post("/api/duplicates/trash", json={"ids": [site.id("c/kick.wav")]}).json()
    assert site.binned == [] and said["refused"][0]["why"] == "It is no longer identical to the copy that stays."


def test_a_file_that_is_not_a_copy_of_anything_is_never_trashed(copies):
    site = copies
    said = site.page.post("/api/duplicates/trash", json={"ids": [site.file_id(site.files["rain"])]}).json()
    assert site.binned == [] and said["refused"][0]["why"] == "It is not one of a set of identical files."


def test_an_online_only_copy_is_never_trashed(copies):
    from audio_embed import duplicates

    site = copies
    sets = [[str(site.lib / "a/kick.wav"), str(site.lib / "b/kick.wav")]]
    (site.lib / "b/kick.wav").write_bytes(b"")  # what Dropbox leaves of a file that went online-only
    ok, refused = duplicates.removable(sets, {str(site.lib / "b/kick.wav")})
    assert ok == {} and "online-only" in refused[str(site.lib / "b/kick.wav")]
    ok, refused = duplicates.removable(sets, {str(site.lib / "a/kick.wav")})
    assert ok == {} and "No copy that stays" in refused[str(site.lib / "a/kick.wav")]


def test_files_like_a_collection_leave_out_its_own(site):
    rain = site.file_id(site.files["rain"])
    site.page.post("/api/collections/Weather", json={"id": rain, "keep": True})
    for how in ("typical", "any", "all"):
        hits = site.page.get(f"/api/similar?model=clap&collection=Weather&how={how}").json()
        assert [hit["name"] for hit in hits] == ["wind"], how
    assert site.page.get("/api/similar?model=clap&collection=Weather&how=most").status_code == 400
    assert site.page.get("/api/similar?model=clap&collection=Empty").json() == []


def test_a_key_heard_in_the_audio_fills_in_for_a_name_that_gives_none(site, monkeypatch):
    from audio_embed import keys

    monkeypatch.setattr(server, "RELOAD_EVERY_S", 0)
    drone = write_wav(site.lib / "drone Eb.wav", 311)
    site.reindex()
    Store(site.data / "index.db").set_labels({str(drone): {("key", "Eb")}})
    estimates = keys.Keys(keys.beside(site.data / "index.db"))
    estimates.put(str(site.files["rain"]), 1, 1.0, ("Am", keys.SURE + 0.05))
    estimates.put(str(site.files["wind"]), 1, 1.0, ("C", keys.SURE - 0.05))  # not sure enough to use
    estimates.put(str(drone), 1, 1.0, ("G", keys.SURE + 0.1))  # the name says otherwise, and the name wins

    def found(pick):
        hits = site.page.get(f"/api/search?model=clap&q=anything&f=key:{pick}").json()
        return {hit["name"]: hit["estimated_key"] for hit in hits}

    assert found("Am") == {"rain": "Am"}
    assert found("D%23") == {"drone Eb": None}  # spelled with a sharp, like every key on the page
    assert found("G") == found("C") == {}
    offered = {group["kind"]: group["values"] for group in site.page.get("/api/library").json()["filters"]}
    assert offered["key"] == [{"value": "Am", "count": 1}, {"value": "D#", "count": 1}]


def test_the_generate_view_offers_the_tempo_in_the_sample_name(site, monkeypatch):
    monkeypatch.setattr(server, "RELOAD_EVERY_S", 0)
    loop = write_wav(site.lib / "groove 100bpm.wav", 200)
    site.reindex()
    Store(site.data / "index.db").set_labels({str(loop): {("bpm", "100")}})
    assert site.page.get(f"/api/generated?from={site.file_id(loop)}").json()["tempo"] == 100
    assert site.page.get(f"/api/generated?from={site.file_id(site.files['rain'])}").json()["tempo"] is None
    assert site.page.get("/api/generated?text=1").json()["tempo"] is None


def test_a_run_says_the_prompt_it_was_sent_with_the_tempo_in_it(site, monkeypatch):
    asked = []
    monkeypatch.setattr(server.generate.Generator, "problem", lambda self, model: None)
    monkeypatch.setattr(server.generate.Generator, "start_from_text", lambda self, ask: asked.append(ask) or "run1")
    started = site.page.post("/api/generate", json={"prompt": "tight drums", "bpm": 120}).json()
    assert started == {"run": "run1", "prompt": "tight drums, 120 BPM"}
    assert asked[0].prompt == "tight drums, 120 BPM"
    refused = site.page.post("/api/generate", json={"prompt": "drums", "bpm": 500})
    assert refused.status_code == 400 and "tempo" in refused.json()["error"]


def test_a_collection_names_its_most_typical_file_to_generate_from(site):
    rain = site.file_id(site.files["rain"])
    assert site.page.get("/api/collections/Empty").json()["typical"] is None
    site.page.post("/api/collections/Weather", json={"id": rain, "keep": True})
    assert site.page.get("/api/collections/Weather").json()["typical"] == rain


def test_files_can_be_filtered_by_the_instrument_in_their_name(site, monkeypatch):
    monkeypatch.setattr(server, "RELOAD_EVERY_S", 0)
    keys = write_wav(site.lib / "soft piano.wav", 262)
    site.reindex()
    Store(site.data / "index.db").set_labels({str(keys): {("category", "piano")}})
    offered = {group["kind"]: group["values"] for group in site.page.get("/api/library").json()["filters"]}
    assert {"value": "Piano", "count": 1} in offered["instrument"]
    hits = site.page.get("/api/search?model=clap&q=anything&f=instrument:Piano").json()
    assert [hit["name"] for hit in hits] == ["soft piano"]


def test_a_request_sent_under_another_host_name_is_refused(site):
    assert site.page.get("/api/library", headers={"Host": "evil.example"}).status_code == 400


@pytest.mark.parametrize("origin", ["http://evil.example", "null", "http://localhost:3000", "https://127.0.0.1"])
def test_another_site_cannot_change_anything(site, origin):
    answer = site.page.post("/api/moods", content='{"name": "planted", "description": "x"}',
                            headers={"Origin": origin, "Content-Type": "text/plain"})
    assert answer.status_code == 403
    assert all(m["name"] != "planted" for m in site.page.get("/api/moods").json())


def test_the_page_itself_and_a_script_on_this_mac_may_post(site):
    own = site.page.post("/api/moods", json={"name": "a", "description": "b"}, headers={"Origin": "http://127.0.0.1"})
    script = site.page.post("/api/moods", json={"name": "c", "description": "d"})
    assert own.status_code == script.status_code == 200


def test_the_page_may_be_opened_as_localhost(site):
    named = {"Host": "localhost:8765", "Origin": "http://localhost:8765"}
    assert site.page.get("/api/library", headers={"Host": "localhost:8765"}).status_code == 200
    assert site.page.post("/api/moods", json={"name": "e", "description": "f"}, headers=named).status_code == 200


def test_foreign_reads_an_origin_against_the_host_it_was_sent_to():
    assert not server.foreign(None, "127.0.0.1:8765")
    assert not server.foreign("http://127.0.0.1:8765", "127.0.0.1:8765")
    assert server.foreign("http://127.0.0.1:9999", "127.0.0.1:8765")
    assert server.foreign("null", "127.0.0.1:8765")


def test_elsewhere_reads_what_the_browser_says_about_where_a_request_came_from():
    assert not server.elsewhere(None)
    assert not server.elsewhere("same-origin")
    assert not server.elsewhere("none")
    assert server.elsewhere("cross-site")
    assert server.elsewhere("same-site")


@pytest.mark.parametrize("came_from", ["cross-site", "same-site"])
def test_another_site_cannot_read_or_play_anything(site, came_from):
    rain = site.file_id(site.files["rain"])
    for address in (f"/audio/{rain}", f"/api/peaks/{rain}", "/api/library", "/api/search?model=clap&q=x"):
        assert site.page.get(address, headers={"Sec-Fetch-Site": came_from}).status_code == 403


@pytest.mark.parametrize("came_from", ["same-origin", "none"])
def test_the_page_and_a_typed_address_may_read(site, came_from):
    assert site.page.get("/api/library", headers={"Sec-Fetch-Site": came_from}).status_code == 200


def test_a_link_on_another_site_opens_the_page_but_cannot_frame_it(site):
    link = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}
    opened = site.page.get("/", headers=link)
    assert opened.status_code == 200 and opened.headers["x-frame-options"] == "DENY"
    assert site.page.get("/", headers={**link, "Sec-Fetch-Dest": "iframe"}).status_code == 403
    assert site.page.get("/api/library", headers=link).status_code == 403


def test_another_site_cannot_post_even_without_an_origin(site):
    answer = site.page.post("/api/moods", json={"name": "planted", "description": "x"}, headers={"Sec-Fetch-Site": "cross-site"})
    assert answer.status_code == 403
    assert all(m["name"] != "planted" for m in site.page.get("/api/moods").json())


def test_a_vote_is_saved_shown_on_the_result_and_steers_the_search(site):
    rain = site.file_id(site.files["rain"])
    asked = {"kind": "text", "text": "rain"}
    answer = site.page.post("/api/feedback", json={"id": rain, "verdict": -1, "query": asked, "model": "clap"})
    assert answer.json() == {"vote": -1}
    assert len((site.data / "feedback.jsonl").read_text().splitlines()) == 1
    rows = site.page.get("/api/search", params={"model": "clap", "q": "rain"}).json()
    assert {r["id"]: r["vote"] for r in rows}[rain] == -1
    steered = site.page.get("/api/search", params={"model": "clap", "q": "rain", "steer": "1"}).json()
    assert rain not in [r["id"] for r in steered]
    assert site.page.post("/api/feedback", json={"id": rain, "verdict": 5, "query": asked}).status_code == 400


def test_a_file_or_its_folder_can_be_hidden_from_searches_and_shown_again(site):
    rain = site.file_id(site.files["rain"])
    shown = lambda: [r["id"] for r in site.page.get("/api/search", params={"model": "clap", "q": "x"}).json()]
    assert site.page.post("/api/hidden", json={"id": rain, "hide": True}).json()["counts"]["files"] == 1
    assert rain not in shown()
    assert [h["id"] for h in site.page.get("/api/hidden").json()["hits"]] == [rain]
    site.page.post("/api/hidden", json={"id": rain, "hide": False})
    assert rain in shown()
    site.page.post("/api/hidden", json={"id": rain, "hide": True, "folder": True})
    assert shown() == []
    folders = site.page.get("/api/hidden").json()["folders"]
    assert [(f["name"], f["files"]) for f in folders] == [("lib", 2)]
    site.page.post("/api/hidden", json={"show_folder": folders[0]["folder"]})
    assert len(shown()) == 2
    assert site.files["rain"].is_file() and site.files["wind"].is_file()  # hiding never touches a file


def test_a_mood_is_saved_tidied_and_removed(site):
    saved = site.page.post("/api/moods", json={"name": "stormy", "description": "  heavy   rain "}).json()
    assert {"name": "stormy", "description": "heavy rain"} in saved
    assert site.page.post("/api/moods", json={"name": "", "description": "x"}).status_code == 400
    assert all(m["name"] != "stormy" for m in site.page.delete("/api/moods/stormy").json())


def test_a_file_is_played_drawn_and_revealed_by_its_id_and_not_once_it_is_gone(site, monkeypatch):
    rain = site.file_id(site.files["rain"])
    heard = site.page.get(f"/audio/{rain}")
    assert heard.headers["content-type"] == "audio/wav" and heard.content == site.files["rain"].read_bytes()
    stored = site.page.get("/api/outlines", params={"ids": f"{rain},999,abc"}).json()
    assert list(stored) == [str(rain)] and len(stored[str(rain)]) == 800
    assert len(site.page.get(f"/api/peaks/{rain}").json()) == 800
    ran = []
    monkeypatch.setattr(server.subprocess, "run", lambda command, **how: ran.append(command))  # never the real `open`
    assert site.page.post(f"/api/reveal/{rain}").status_code == 200
    assert ran == [["open", "-R", str(site.files["rain"])]]
    site.files["rain"].unlink()
    assert site.page.get(f"/audio/{rain}").status_code == 404
    assert site.page.post(f"/api/reveal/{rain}").status_code == 404
    assert len(ran) == 1


def test_a_library_with_no_songs_offers_none_to_hide(site):
    body = site.page.get("/api/songs").json()
    assert body["hits"] == [] and body["counts"] == {"files": 0, "songs": 0}


def test_likely_songs_are_listed_cleared_or_hidden_and_never_deleted(site):
    live = write_wav(site.lib / "x (live).wav", 220, seconds=60)
    site.reindex()
    page = TestClient(server.create_app(site.data / "index.db"), base_url="http://127.0.0.1")
    live_id = site.file_id(live)
    listed = page.get("/api/songs").json()
    assert [hit["id"] for hit in listed["hits"]] == [live_id] and listed["counts"]["songs"] == 1
    assert page.post("/api/songs", json={"id": live_id}).json()["counts"]["songs"] == 0
    assert page.get("/api/songs").json()["hits"] == []

    other = write_wav(site.lib / "y (live).wav", 330, seconds=60)
    site.reindex()
    page = TestClient(server.create_app(site.data / "index.db"), base_url="http://127.0.0.1")
    other_id = site.file_id(other)
    assert [hit["id"] for hit in page.get("/api/songs").json()["hits"]] == [other_id]  # the one said not to be a song stays off
    assert page.post("/api/songs", json={"hide_all": True}).json()["counts"]["files"] == 1
    found = page.get("/api/search", params={"model": "clap", "q": "x", "k": 100}).json()
    assert other_id not in [hit["id"] for hit in found] and live_id in [hit["id"] for hit in found]
    assert other.exists() and live.exists()


def test_a_collection_is_revealed_only_once_it_has_a_folder(site, monkeypatch):
    ran = []
    monkeypatch.setattr(server.subprocess, "run", lambda command, **how: ran.append(command))  # never the real `open`
    assert site.page.post("/api/collections/Picks/reveal").status_code == 404
    assert ran == []
    rain = site.file_id(site.files["rain"])
    site.page.post("/api/collections/Picks", json={"id": rain, "keep": True})
    assert site.page.post("/api/collections/Picks/reveal").status_code == 200
    assert ran == [["open", str(site.data / "collections" / "Picks")]]


def test_a_library_keeps_the_loader_it_was_made_with(site, monkeypatch):
    library = server.Library(site.data / "index.db")  # made while the test's stand-in is in place

    def real(name):
        raise AssertionError("the real loader was asked for")

    monkeypatch.setattr(server, "load_embedder", real)  # what a thread still running after a test has ended would find
    assert library.embedder("clap").name == "clap"
