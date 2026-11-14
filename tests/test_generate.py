import json
import math
import shutil
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from audio_embed import generate, labels, splice
from audio_embed.generate import Ask


def write_wav(path, seconds=1.0, sr=8000, channels=1):
    tone = np.sin(2 * np.pi * 440 * np.arange(int(seconds * sr)) / sr)
    frames = np.repeat((tone * 16000).astype("<i2")[:, None], channels, axis=1)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(frames.tobytes())


def tags(path):
    """The tags embedded in a file, read with ffprobe."""
    import subprocess

    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    return {key.lower(): value for key, value in json.loads(out.stdout).get("format", {}).get("tags", {}).items()}


def stand_in(calls=None, fails=False, short=0, wait=None):
    """Stable Audio 3 as far as this tool can tell: a program that writes --out from --init-audio.

    `short` makes its first clip that many samples shorter than was asked for; its first call waits for `wait`.
    """
    asked = []

    def run(command, **how):
        asked.append(command)
        if wait is not None and len(asked) == 1:
            wait.wait(5)
        if calls is not None:
            calls.append((command, how))
        if fails:
            return SimpleNamespace(returncode=1, stdout="", stderr="Traceback\nValueError: no such model\n")
        out = command[command.index("--out") + 1]
        seconds = float(command[command.index("--seconds") + 1])
        if "--inpaint-range" in command:
            # As Stable Audio 3 does it: it works in whole steps and moves the range to the nearest step. Inside the
            # range is a level no sample has; outside it is what it was given, padded with silence.
            given = splice.read(command[command.index("--init-audio") + 1])
            steps = math.ceil(seconds * 44100 / 4096)
            start, end = (min(steps, round(float(t) * 44100 / 4096)) * 4096 for t in command[command.index("--inpaint-range") + 1].split(","))
            made = np.zeros((steps * 4096, 2), dtype="<i2")
            made[: min(len(given), len(made))] = given[: len(made)]
            made[start:end] = 9000
            splice.write(out, made[: int(round(seconds * 44100)) - (short if len(asked) == 1 else 0)])
        elif "--init-audio" in command:
            shutil.copy(command[command.index("--init-audio") + 1], out)
        else:  # from text alone: a clip of the asked length
            write_wav(out, seconds=seconds, sr=44100, channels=2)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return run


def checkout(tmp_path, weights=generate.WEIGHTS["medium"]):
    """A folder that looks like a Stable Audio 3 checkout with these weight files in place."""
    sa3 = tmp_path / "sa3"
    for file in [".venv/bin/python", "scripts/sa3_mlx.py", *(f"models/mlx/{name}" for name in weights)]:
        (sa3 / file).parent.mkdir(parents=True, exist_ok=True)
        (sa3 / file).touch()
    return sa3


def generator(tmp_path, **changes):
    kept = tmp_path / "lib" / "Generated"
    kept.parent.mkdir(exist_ok=True)
    generate.setup(kept)
    how = {"cache": tmp_path / "data" / "generating", "sa3": checkout(tmp_path), "keep_root": kept, "run": stand_in()}
    return generate.Generator(**{**how, **changes})


def made(gen, source, ask=Ask(count=1), start_s=0.0, duration=2.0):
    """Start a run and wait for it; gives its clips as the page would see them."""
    run = gen.start(source, key=str(source), name=source.stem, duration=duration, start_s=start_s, ask=ask)
    for _ in range(500):
        progress = gen.progress(run)
        if progress["done"]:
            return progress["clips"]
        time.sleep(0.01)
    raise AssertionError("the run never finished")


@pytest.mark.parametrize("duration, matched_at, asked, want", [
    (11.3, 0.0, None, (0.0, 11.3)),       # a short sample is used whole
    (600.0, 200.0, None, (200.0, 60.0)),  # a long one from the matched passage, a minute of it
    (100.0, 90.0, None, (40.0, 60.0)),    # pulled back so the minute fits before the end
    (600.0, 200.0, 20.0, (200.0, 20.0)),  # an asked-for length
    (11.3, 0.0, 20.0, (0.0, 11.3)),       # never longer than the sample
    (600.0, -5.0, None, (0.0, 60.0)),     # never before the start
    (600.0, float("nan"), None, (0.0, 60.0)),
])
def test_passage_is_the_sample_or_a_minute_from_where_it_matched(duration, matched_at, asked, want):
    assert generate.passage(duration, matched_at, asked) == want


def test_command_runs_the_checkout_with_its_own_python():
    ask = Ask(prompt="slow metallic shimmer", distance="far", model="sfx")
    command = generate.command(Path("/sa3"), ask, Path("/c/ref.wav"), 11.3, 7, Path("/c/out.wav"))
    assert command == [
        "/sa3/.venv/bin/python", str(generate.FLOAT_RUNNER), "/sa3/scripts/sa3_mlx.py",
        "--prompt", "slow metallic shimmer", "--dit", "sm-sfx", "--decoder", "same-s",
        "--init-audio", "/c/ref.wav", "--init-noise-level", "0.8",
        "--seconds", "11.3", "--seed", "7", "--out", "/c/out.wav",
    ]


def test_command_passes_prompt_strength_and_what_to_avoid():
    ask = Ask(prompt="pad", avoid="drums, vocals", strength=3.0)
    command = generate.command(Path("/sa3"), ask, Path("/c/ref.wav"), 30.0, 1, Path("/c/out.wav"))
    assert command[-4:] == ["--cfg", "3.0", "--negative-prompt", "drums, vocals"]


def test_a_request_from_the_page_is_checked_and_given_defaults():
    assert generate.ask_from({}) == Ask(prompt="", avoid="", distance="medium", strength=1.0, count=4, seconds=None, model="medium")
    ask = generate.ask_from({"prompt": "  slow   shimmer ", "distance": "close", "count": 2, "seconds": 20, "model": "music", "strength": 2})
    assert ask == Ask(prompt="slow shimmer", distance="close", strength=2.0, count=2, seconds=20.0, model="music")
    # What to avoid does nothing at strength 1, so asking for it raises the strength.
    assert generate.ask_from({"avoid": "drums"}).strength == 3.0
    assert generate.ask_from({"avoid": "drums", "strength": 5}).strength == 5.0


@pytest.mark.parametrize("body", [
    {"distance": "nearby"}, {"model": "large"}, {"count": 0}, {"count": 9}, {"count": "many"},
    {"seconds": 0.2}, {"seconds": 500}, {"strength": -1}, {"strength": 11},
])
def test_a_request_outside_what_the_panel_offers_is_refused(body):
    with pytest.raises(ValueError):
        generate.ask_from(body)


def test_kept_name_says_the_sample_and_the_prompt_and_is_never_taken():
    assert generate.kept_name("Cmin 7th 3", "slow metallic shimmer", set()) == "Cmin 7th 3 - slow metallic shimmer 1.wav"
    taken = {"Cmin 7th 3 - slow metallic shimmer 1.wav", "cmin 7th 3 - slow metallic shimmer 2.WAV"}
    assert generate.kept_name("Cmin 7th 3", "slow metallic shimmer", taken) == "Cmin 7th 3 - slow metallic shimmer 3.wav"
    assert generate.kept_name("Cmin 7th 3", "", set()) == "Cmin 7th 3 - variation 1.wav"
    # Nothing a file name cannot hold, and no prompt so long that the name is unreadable.
    assert generate.kept_name("a", "rain / wind: heavy\\storm?", set()) == "a - rain wind heavy storm 1.wav"
    long = generate.kept_name("a", "one two three four five six seven eight nine ten eleven twelve thirteen", set())
    assert long == "a - one two three four 1.wav"


def test_description_says_where_a_clip_came_from():
    told = generate.describe({
        "name": "Cmin 7th 3", "start_s": 75.0, "seconds": 60.0, "prompt": "slow shimmer", "avoid": "drums",
        "distance": "far", "strength": 3.0, "model": "medium", "seed": 7,
    })
    assert told == (
        'Generated from "Cmin 7th 3" (1:15 to 2:15). Prompt: slow shimmer. Avoid: drums.'
        " Distance: far. Prompt strength: 3. Model: Stable Audio 3 medium. Seed: 7."
    )
    plain = generate.describe({
        "name": "a", "start_s": 0.0, "seconds": 2.0, "prompt": "", "avoid": "",
        "distance": "medium", "strength": 1.0, "model": "sfx", "seed": 1,
    })
    assert plain == 'Generated from "a". Distance: medium. Model: Stable Audio 3 sfx. Seed: 1.'


def test_cut_makes_the_reference_the_generator_reads(tmp_path):
    import subprocess

    plain = tmp_path / "plain.wav"
    write_wav(plain, seconds=3.0)
    source = tmp_path / "long.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(plain), "-c", "copy", "-metadata", "comment=from a sample pack", str(source)], check=True)
    assert tags(source)["comment"] == "from a sample pack"
    out = tmp_path / "ref.wav"
    generate.cut(source, 1.0, 1.5, out)
    with wave.open(str(out)) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (44100, 2, 2)
        assert f.getnframes() == pytest.approx(1.5 * 44100, abs=50)
    assert "comment" not in tags(out)  # the sample's own tags are not passed on to its clips


def test_a_run_makes_its_clips_one_per_seed_from_the_asked_passage(tmp_path):
    calls = []
    gen = generator(tmp_path, run=stand_in(calls))
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=2.0)
    clips = made(gen, source, Ask(prompt="shimmer", count=2), start_s=0.5, duration=2.0)
    assert [clip["state"] for clip in clips] == ["done", "done"]
    assert [clip["seconds"] for clip in clips] == [2.0, 2.0]

    commands = [command for command, _ in calls]
    seeds = [command[command.index("--seed") + 1] for command in commands]
    assert len(set(seeds)) == 2
    assert all(how["cwd"] == gen.sa3 for _, how in calls)
    # Every clip of a run is made from the same cut of the sample.
    assert len({command[command.index("--init-audio") + 1] for command in commands}) == 1
    for clip in clips:
        assert gen.clip(clip["id"]).is_file()
    assert [c["id"] for c in gen.clips_from(str(source))] == [clip["id"] for clip in clips]
    assert gen.clips_from(str(tmp_path / "another.wav")) == []


def test_a_failed_clip_says_why_and_the_run_still_ends(tmp_path):
    gen = generator(tmp_path, run=stand_in(fails=True))
    source = tmp_path / "tone.wav"
    write_wav(source)
    (clip,) = made(gen, source)
    assert clip["state"] == "failed"
    assert clip["error"] == "ValueError: no such model"
    assert gen.clips_from(str(source)) == []


def test_a_clip_id_is_never_a_way_to_another_file(tmp_path):
    gen = generator(tmp_path)
    source = tmp_path / "data" / "secret.wav"  # a file next to the cache folder
    source.parent.mkdir(parents=True, exist_ok=True)
    write_wav(source)
    (clip,) = made(gen, source)
    assert gen.clip(clip["id"]) is not None
    for bad in ("../secret", "..%2Fsecret", "", "secret", clip["id"] + "/../../secret", clip["id"].upper() + "0"):
        assert gen.clip(bad) is None
        assert gen.story(bad) is None


def test_keeping_copies_a_clip_into_the_marked_folder_with_its_story(tmp_path):
    from audio_embed import labels

    gen = generator(tmp_path)
    source = tmp_path / "Cmin 7th.wav"
    write_wav(source, seconds=1.0)
    first, second = made(gen, source, Ask(prompt="slow shimmer", count=2), duration=1.0)

    kept = gen.keep(first["id"])
    assert kept == gen.keep_root / "Cmin 7th - slow shimmer 1.wav"
    assert kept.is_file()
    assert gen.keep(first["id"]) == kept  # keeping it again is not a second copy
    assert gen.keep(second["id"]).name == "Cmin 7th - slow shimmer 2.wav"
    assert sorted(p.name for p in gen.keep_root.glob("*.wav")) == ["Cmin 7th - slow shimmer 1.wav", "Cmin 7th - slow shimmer 2.wav"]

    described = {value for kind, value in labels.read(kept, {}) if kind == "description"}
    assert len(described) == 1 and described.pop().startswith('Generated from "Cmin 7th". Prompt: slow shimmer.')
    assert [c["kept"] for c in gen.clips_from(str(source))] == [str(kept), str(gen.keep_root / "Cmin 7th - slow shimmer 2.wav")]


def test_a_clip_is_kept_in_a_folder_of_its_own_kind_inside_the_marked_one(tmp_path):
    gen = generator(tmp_path)
    source = tmp_path / "tone.wav"
    write_wav(source)
    first, second, third, fourth = made(gen, source, Ask(prompt="low hum", count=4))

    kept = gen.keep(first["id"], into="Drone")
    assert kept == gen.keep_root / "Drone" / "tone - low hum 1.wav"
    assert gen.keep(first["id"], into="Texture") == kept  # already kept: it stays where it is
    assert gen.keep(second["id"], into="Drone").name == "tone - low hum 2.wav"
    # Numbers are counted within the folder, and a name can only ever be one folder, directly inside.
    assert gen.keep(third["id"], into="Wind and weather") == gen.keep_root / "Wind and weather" / "tone - low hum 1.wav"
    assert gen.keep(fourth["id"], into="../../Rain / hail: ..").parent.parent == gen.keep_root
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "lib", "sa3", "tone.wav"]
    assert [p.name for p in (tmp_path / "lib").iterdir()] == ["Generated"]


@pytest.mark.parametrize("name, want", [
    ("Drone", "Drone"),
    ("Wind and weather", "Wind and weather"),
    ("Rain / hail: heavy", "Rain hail heavy"),
    ("../..", None),
    (".hidden", "hidden"),
    ("  ", None),
    (None, None),
])
def test_folder_name_is_one_plain_name_or_none(name, want):
    assert generate.folder_name(name) == want


def test_nothing_is_kept_in_a_folder_of_its_kind_without_the_marker(tmp_path):
    gen = generator(tmp_path)
    source = tmp_path / "tone.wav"
    write_wav(source)
    (clip,) = made(gen, source)
    (gen.keep_root / generate.MARKER).unlink()
    with pytest.raises(RuntimeError, match="audio-embed generator"):
        gen.keep(clip["id"], into="Drone")
    assert list(gen.keep_root.iterdir()) == []


def test_the_page_keeps_a_clip_under_its_sample_s_kind_of_sound_and_indexes_it_there(tmp_path, monkeypatch):
    from starlette.testclient import TestClient

    from audio_embed import server
    from audio_embed.store import Store

    class Clap:
        name, sr, window_s, batch_size = "clap", 8000, 1.0, 2

        def embed_text(self, texts):
            return np.eye(len(texts), 4, dtype=np.float32)

        def embed_audio(self, windows):  # every sound it hears is the first kind
            return np.tile(np.eye(1, 4, dtype=np.float32), (len(windows), 1))

    monkeypatch.setattr(server, "load_embedder", lambda name: Clap())
    gen = generator(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "categories.json").write_text(json.dumps(
        [{"name": "Drone", "description": "a low drone"}, {"name": "Wind and weather", "description": "wind"}]))
    generate.save(data / "settings.json", keep_root=gen.keep_root)
    source = tmp_path / "lib" / "gale.wav"
    write_wav(source)
    Store(data / "index.db").put("clap", str(source), 1, 1.0, 1.0, [(0.0, 1.0)], np.eye(4, dtype=np.float32)[1:2])
    (clip,) = made(gen, source, Ask(prompt="colder", count=1))
    gen.start_from_text(Ask(prompt="a deep hum", count=1))
    for _ in range(500):
        if gen.clips_from(generate.FROM_TEXT):
            break
        time.sleep(0.01)
    (worded,) = gen.clips_from(generate.FROM_TEXT)

    page = TestClient(server.create_app(data / "index.db"), base_url="http://127.0.0.1")
    kept = page.post(f"/api/generated/{clip['id']}/keep").json()
    assert (kept["kept"], kept["folder"]) == ("gale - colder 1.wav", str(gen.keep_root / "Wind and weather"))
    assert kept["not_indexed"] is None and kept["hit"]["name"] == "gale - colder 1"
    again = page.post(f"/api/generated/{clip['id']}/keep").json()
    assert (again["kept"], again["folder"]) == (kept["kept"], kept["folder"])
    # Listed again, the kept clip says which library file it now is, so it can be found similar to or shown in Finder.
    source_id = Store(data / "index.db").db.execute("SELECT id FROM files WHERE path = ?", (str(source),)).fetchone()[0]
    (listed,) = page.get(f"/api/generated?from={source_id}").json()["clips"]
    assert (listed["file"], listed["seed"]) == (kept["hit"]["id"], gen.story(clip["id"])["seed"])
    # A clip made from text alone has no sample, so it goes by what it sounds like itself.
    assert page.post(f"/api/generated/{worded['id']}/keep").json()["folder"] == str(gen.keep_root / "Drone")
    assert sorted(str(p.relative_to(gen.keep_root)) for p in gen.keep_root.rglob("*.wav")) == [
        "Drone/a deep hum 1.wav", "Wind and weather/gale - colder 1.wav"]


def test_nothing_is_kept_in_a_folder_without_the_marker(tmp_path):
    gen = generator(tmp_path)
    source = tmp_path / "tone.wav"
    write_wav(source)
    (clip,) = made(gen, source)
    (gen.keep_root / generate.MARKER).unlink()
    with pytest.raises(RuntimeError, match="audio-embed generator"):
        gen.keep(clip["id"])
    assert list(gen.keep_root.iterdir()) == []

    nowhere = generator(tmp_path, keep_root=None)
    (clip,) = made(nowhere, source)
    with pytest.raises(RuntimeError, match="audio-embed generator"):
        nowhere.keep(clip["id"])


def test_the_oldest_clips_go_once_the_cache_is_full(tmp_path):
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=1.0)
    gen = generator(tmp_path, cache_bytes=400_000)  # room for two of these 176 kB clips
    ids = []
    for _ in range(3):
        ids += [clip["id"] for clip in made(gen, source, duration=1.0)]
        time.sleep(0.02)
    assert gen.clip(ids[0]) is None
    assert gen.clip(ids[1]) is not None and gen.clip(ids[2]) is not None
    assert [c["id"] for c in gen.clips_from(str(source))] == ids[1:]
    assert sorted(p.suffix for p in gen.cache.iterdir()) == [".json", ".json", ".wav", ".wav"]


def test_what_is_missing_is_said_before_anything_is_started(tmp_path):
    assert generator(tmp_path).problem("medium") is None
    assert "audio-embed generator" in generator(tmp_path, sa3=None).problem("medium")
    assert "is not a Stable Audio 3 folder" in generator(tmp_path, sa3=tmp_path / "elsewhere").problem("medium")
    # The small models are a separate download.
    assert "dit_sm-sfx_f16.npz" in generator(tmp_path).problem("sfx")
    assert generator(tmp_path).models() == ["medium"]


def test_setup_remembers_both_folders_and_labels_the_kept_one(tmp_path):
    settings = tmp_path / "data" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"renders": "/Volumes/Drive/renders"}))
    locations = tmp_path / "data" / "locations.json"
    locations.write_text(json.dumps({"/lib/Foley": {"source": "downloaded sfx"}}))
    kept = tmp_path / "lib" / "Generated"
    kept.parent.mkdir()

    generate.setup(kept)
    generate.save(settings, sa3=checkout(tmp_path), keep_root=kept)
    assert generate.label_folder(locations, kept) is True
    assert generate.label_folder(locations, kept) is False  # already labelled: left as it is

    assert (kept / generate.MARKER).is_file()
    assert json.loads(settings.read_text())["renders"] == "/Volumes/Drive/renders"
    assert generate.saved(settings) == (tmp_path / "sa3", kept)
    assert json.loads(locations.read_text()) == {
        "/lib/Foley": {"source": "downloaded sfx"},
        str(kept): {"source": "generated"},
    }
    with pytest.raises(RuntimeError, match="is not there"):
        generate.setup(tmp_path / "unplugged" / "Generated")


class FakeEmbedder:
    name = "fake"
    sr = 8000
    window_s = 1.0
    batch_size = 2

    def embed_audio(self, windows):
        return np.tile(np.array([1, 0, 0], dtype=np.float32), (len(windows), 1))


def test_taking_in_the_kept_folder_makes_a_new_clip_searchable_at_once(tmp_path):
    from audio_embed.indexing import index_folder
    from audio_embed.server import Library
    from audio_embed.store import Store

    lib = tmp_path / "lib"
    lib.mkdir()
    write_wav(lib / "old.wav")
    kept = lib / "Generated"
    generate.setup(kept)
    data = tmp_path / "data"
    data.mkdir()
    (data / "locations.json").write_text(json.dumps({str(kept): {"source": "generated"}}))
    embedder = FakeEmbedder()
    index_folder(Store(data / "index.db"), embedder, lib)

    library = Library(data / "index.db")
    library._embedders["fake"] = embedder  # the model the server would have loaded
    assert [Path(p).name for p in library.matrices()["fake"].paths] == ["old.wav"]

    write_wav(kept / "old - shimmer 1.wav")
    library.take_in(kept)
    matrix = library.matrices()["fake"]  # re-read right away, not at the next spaced-out reload
    assert [Path(p).name for p in matrix.paths] == ["old - shimmer 1.wav", "old.wav"]
    assert matrix.labels[0]["source"] == ["generated"]
    assert library.path_of(matrix.ids[0]) == kept / "old - shimmer 1.wav"


def test_the_generator_command_sets_everything_up_and_says_what_is_ready(tmp_path, capsys, monkeypatch):
    from audio_embed import cli

    sa3 = checkout(tmp_path)
    kept = tmp_path / "lib" / "Generated"
    kept.parent.mkdir()
    db = tmp_path / "data" / "index.db"
    monkeypatch.setattr("sys.argv", ["audio-embed", "--db", str(db), "generator", "--sa3", str(sa3), "--keep-in", str(kept)])
    cli.main()

    assert (kept / generate.MARKER).is_file()
    assert generate.saved(db.parent / "settings.json") == (sa3.resolve(), kept.resolve())
    assert json.loads((db.parent / "locations.json").read_text()) == {str(kept.resolve()): {"source": "generated"}}
    said = capsys.readouterr().out
    assert "medium: ready" in said
    assert "sfx: not ready" in said and "dit_sm-sfx_f16.npz" in said

    # Asked again with nothing new, it only reports.
    monkeypatch.setattr("sys.argv", ["audio-embed", "--db", str(db), "generator"])
    cli.main()
    assert "medium: ready" in capsys.readouterr().out


def finished(gen, run):
    for _ in range(500):
        progress = gen.progress(run)
        if progress["done"]:
            return progress["clips"]
        time.sleep(0.01)
    raise AssertionError("the run never finished")


def test_command_from_text_alone_names_no_sample():
    command = generate.command(Path("/sa3"), Ask(prompt="dark low drone", model="sfx"), None, 10.0, 7, Path("/c/out.wav"))
    assert command == [
        "/sa3/.venv/bin/python", str(generate.FLOAT_RUNNER), "/sa3/scripts/sa3_mlx.py",
        "--prompt", "dark low drone", "--dit", "sm-sfx", "--decoder", "same-s",
        "--seconds", "10.0", "--seed", "7", "--out", "/c/out.wav",
    ]


def test_a_run_from_text_makes_clips_of_the_asked_length_with_no_sample(tmp_path):
    calls = []
    gen = generator(tmp_path, run=stand_in(calls))
    clips = finished(gen, gen.start_from_text(Ask(prompt="dark low drone", count=2, seconds=3.0)))
    assert [(clip["state"], clip["seconds"]) for clip in clips] == [("done", 3.0), ("done", 3.0)]
    assert all("--init-audio" not in command and "--init-noise-level" not in command for command, _ in calls)
    listed = gen.clips_from(generate.FROM_TEXT)
    assert [(c["id"], c["prompt"]) for c in listed] == [(clip["id"], "dark low drone") for clip in clips]

    # Ten seconds unless a length is asked for.
    (clip,) = finished(gen, gen.start_from_text(Ask(prompt="rain", count=1)))
    assert clip["seconds"] == 10.0


def test_a_run_from_text_needs_a_prompt(tmp_path):
    gen = generator(tmp_path)
    with pytest.raises(ValueError, match="what to generate"):
        gen.start_from_text(Ask(prompt=""))


def test_a_kept_clip_made_from_text_is_named_and_described_by_its_prompt(tmp_path):
    from audio_embed import labels

    gen = generator(tmp_path)
    (clip,) = finished(gen, gen.start_from_text(Ask(prompt="dark low drone", count=1, seconds=1.0, model="medium")))
    kept = gen.keep(clip["id"])
    assert kept.name == "dark low drone 1.wav"
    (described,) = {value for kind, value in labels.read(kept, {}) if kind == "description"}
    seed = gen.story(clip["id"])["seed"]
    assert described == f"Generated from text. Prompt: dark low drone. Model: Stable Audio 3 medium. Seed: {seed}."
    assert generate.kept_name("", "dark low drone", {"Dark Low Drone 1.wav"}) == "dark low drone 2.wav"


def test_a_request_says_what_to_make_and_where():
    ask = generate.ask_from({"make": "part", "span": [3, "4.5"], "prompt": "bells"})
    assert (ask.make, ask.span, ask.prompt) == ("part", (3.0, 4.5), "bells")
    assert generate.ask_from({"make": "loop", "join": "long"}).join == "long"
    longer = generate.ask_from({"make": "longer", "add": 10, "marker": 7.5})
    assert (longer.add, longer.marker) == (10.0, 7.5)
    assert generate.ask_from({"make": "longer"}).marker is None   # the end of the sample
    plain = generate.ask_from({})
    assert (plain.make, plain.span, plain.marker, plain.join, plain.add) == ("variations", None, None, "medium", 30.0)


@pytest.mark.parametrize("body, says", [
    ({"make": "remix"}, "What to make"),
    ({"make": "loop", "join": "huge"}, "The join"),
    ({"make": "part"}, "Mark the part"),
    ({"make": "part", "span": [5, 5]}, "start before it ends"),
    ({"make": "part", "span": [5, 4]}, "start before it ends"),
    ({"make": "part", "span": [-1, 4]}, "start before it ends"),
    ({"make": "part", "span": [1, 1.1]}, "at least 0.2 seconds"),
    ({"make": "part", "span": ["x", 4]}, "must be numbers"),
    ({"make": "part", "span": [4]}, "must be numbers"),
    ({"make": "part", "span": [float("nan"), 4]}, "start before it ends"),
    ({"make": "longer", "add": 0}, "Between 1 and 119"),
    ({"make": "longer", "add": 500}, "Between 1 and 119"),
    ({"make": "longer", "add": float("nan")}, "Between 1 and 119"),
    ({"make": "longer", "marker": 0}, "after the start"),
    ({"make": "longer", "marker": float("nan")}, "after the start"),
])
def test_a_request_for_a_part_a_loop_or_more_is_checked(body, says):
    with pytest.raises(ValueError, match=says):
        generate.ask_from(body)


def test_the_passage_for_a_part_is_placed_around_it():
    short = generate.plan(10.0, 0.0, Ask(make="part", span=(3.0, 5.0)))
    assert (short.start_s, short.seconds, short.whole, short.part, short.out_s) == (0.0, 10.0, True, (3.0, 5.0), 10.0)
    long = generate.plan(600.0, 0.0, Ask(make="part", span=(300.0, 310.0)))
    assert (long.start_s, long.seconds, long.whole) == (275.0, 60.0, False)   # as much before as after
    assert long.part == (25.0, 35.0)
    at_the_end = generate.plan(600.0, 0.0, Ask(make="part", span=(595.0, 600.0)))
    assert (at_the_end.start_s, at_the_end.part) == (540.0, (55.0, 60.0))     # pulled back to fit
    past = generate.plan(10.0, 0.0, Ask(make="part", span=(8.0, 99.0)))
    assert past.part == (8.0, 10.0)                                            # never past the end


@pytest.mark.parametrize("duration, span, says", [
    (10.0, (0.0, 9.5), "Mark a shorter part"),        # under a second would stay
    (600.0, (100.0, 160.0), "Mark a shorter part"),   # as long as the passage itself
    (10.0, (9.9, 12.0), "past the end"),
    (10.0, (20.0, 22.0), "past the end"),
])
def test_a_part_that_leaves_nothing_to_match_is_refused(duration, span, says):
    with pytest.raises(ValueError, match=says):
        generate.plan(duration, 0.0, Ask(make="part", span=span))


def test_a_loop_is_the_passage_variations_would_use_with_a_join_that_fits():
    loop = generate.plan(600.0, 200.0, Ask(make="loop", join="long", seconds=20.0))
    assert (loop.start_s, loop.seconds, loop.join_s, loop.part, loop.out_s) == (200.0, 20.0, 4.0, None, 20.0)
    tight = generate.plan(2.0, 0.0, Ask(make="loop", join="long"))
    assert tight.join_s == 1.0   # never more than half the clip
    with pytest.raises(ValueError, match="at least 2 seconds"):
        generate.plan(1.5, 0.0, Ask(make="loop"))


def test_longer_follows_on_from_the_marker_or_the_end():
    from_the_end = generate.plan(8.0, 0.0, Ask(make="longer", add=10.0))
    assert (from_the_end.start_s, from_the_end.seconds, from_the_end.whole) == (0.0, 8.0, True)
    assert (from_the_end.part, from_the_end.out_s) == ((8.0, 18.0), 18.0)
    pulled_back = generate.plan(8.0, 0.0, Ask(make="longer", add=10.0, marker=6.0))
    assert (pulled_back.seconds, pulled_back.whole, pulled_back.part) == (6.0, False, (6.0, 16.0))
    long = generate.plan(600.0, 0.0, Ask(make="longer", add=30.0))
    assert (long.start_s, long.seconds, long.out_s) == (540.0, 60.0, 90.0)     # the last minute of it
    most = generate.plan(600.0, 0.0, Ask(make="longer", add=100.0))
    assert (most.seconds, most.out_s) == (20.0, 120.0)                         # never more than two minutes in all
    beyond = generate.plan(8.0, 0.0, Ask(make="longer", add=10.0, marker=500.0))
    assert beyond.seconds == 8.0                                               # a marker past the end is the end
    with pytest.raises(ValueError, match="less than 1 second before the marker"):
        generate.plan(8.0, 0.0, Ask(make="longer", marker=0.5))


def test_variations_are_planned_as_before():
    plain = generate.plan(600.0, 200.0, Ask())
    assert (plain.start_s, plain.seconds, plain.whole, plain.part, plain.join_s, plain.out_s) == (200.0, 60.0, False, None, 0.0, 60.0)


def level(n, value=100):
    return np.full((n, 2), value, dtype="<i2")


def test_a_part_is_laid_out_on_steps_inside_the_passage():
    samples = level(10 * 44100)
    given, start, end, total, by = generate.lay_out("part", samples, generate.Plan(0.0, 10.0, True, (3.0, 5.0), 0.0, 10.0))
    assert given is samples and by == 0 and total == len(samples)
    assert (start, end) == (splice.snap(3.0), splice.snap(5.0))
    assert start % splice.STEP == 0 and end % splice.STEP == 0


def test_a_part_that_reaches_the_end_of_a_one_shot_takes_its_whole_tail():
    samples = level(int(3.2 * 44100))   # not a whole number of steps
    _, start, end, total, _ = generate.lay_out("part", samples, generate.Plan(0.0, 3.2, True, (2.5, 3.2), 0.0, 3.2))
    # Stable Audio 3 moves the end of the range to the nearest step, so the range runs to the end of the last
    # step it works on, past the end of the passage: no sliver of the old tail is left after the part.
    assert end == total == 35 * 4096
    made = level(total, 9000)
    out = generate.finish("part", samples, made, start, end, 0)
    assert len(out) == len(samples)                                   # the clip keeps its length
    assert np.all(out[start: len(out) - splice.FADE] == 9000)
    assert out[-1, 0] < 100                                           # and ends in a fade, not a cut
    exact = level(35 * 4096)
    _, _, end, total, _ = generate.lay_out("part", exact, generate.Plan(0.0, 3.25, True, (2.5, 3.25), 0.0, 3.25))
    assert end == total == len(exact)


def test_a_loop_is_turned_so_its_ends_meet_inside_the_join():
    samples = np.repeat(np.arange(60 * 4096 + 500, dtype="<i4")[:, None] % 30000, 2, axis=1).astype("<i2")
    given, start, end, total, by = generate.lay_out("loop", samples, generate.Plan(0.0, 5.58, True, None, 2.0, 5.58))
    assert total == len(given) == 60 * 4096      # trimmed to whole steps
    assert by == 30 * 4096
    seam = total - by                              # where the old end meets the old start
    assert start < seam < end and (end - start) == 22 * 4096   # two seconds is 21.5 steps
    assert given[seam - 1].tolist() == samples[total - 1].tolist() and given[seam].tolist() == samples[0].tolist()

    made = level(total, 9000)
    out = generate.finish("loop", given, made, start, end, by)
    assert len(out) == total
    # Turned back: the join is at the two ends, and the middle is the sample as it was.
    assert out[0, 0] == 9000 and out[-1, 0] == 9000
    middle = slice(by - 2 * 4096, by + 2 * 4096)
    assert np.array_equal(out[middle], samples[:total][middle])


def test_a_join_never_takes_more_than_half_a_short_loop():
    samples = level(22 * 4096)   # about two seconds
    _, start, end, total, _ = generate.lay_out("loop", samples, generate.Plan(0.0, 2.04, True, None, 4.0, 2.04))
    assert end - start == 11 * 4096 and 0 < start and end < total


def test_longer_asks_for_the_passage_and_what_follows_it():
    samples = level(8 * 44100)
    given, start, end, total, by = generate.lay_out("longer", samples, generate.Plan(0.0, 8.0, True, (8.0, 18.0), 0.0, 18.0))
    # The passage is filled out to whole steps with silence before it, so not a sample before the marker is lost.
    assert len(given) % 4096 == 0 and by == len(given) - len(samples) > 0
    assert np.all(given[:by] == 0) and np.array_equal(given[by:], samples)
    assert start == len(given) and end == total == len(given) + splice.snap(10.0)
    out = generate.finish("longer", given, level(total, 9000), start, end, by)
    assert len(out) == len(samples) + splice.snap(10.0) and out[-1, 0] == 9000 and out[0, 0] == 100
    exact = level(80 * 4096)
    given, _, _, _, by = generate.lay_out("longer", exact, generate.Plan(0.0, 7.4, True, (7.4, 17.4), 0.0, 17.4))
    assert by == 0 and given is exact


def test_command_for_a_part_names_the_stretch_and_not_a_distance():
    sa3 = Path("/sa3")
    cmd = generate.command(sa3, Ask(prompt="bells", make="part"), Path("/tmp/ref.wav"), 10.0, 7, Path("/tmp/out.wav"),
                           part=(12288, 20480, 45056))
    assert cmd[cmd.index("--init-audio") + 1] == "/tmp/ref.wav"
    assert cmd[cmd.index("--inpaint-range") + 1] == "0.278638,0.464398"
    assert cmd[cmd.index("--seconds") + 1] == "1.021677"
    assert "--init-noise-level" not in cmd
    assert cmd[-4:] == ["--seed", "7", "--out", "/tmp/out.wav"]


def story_of(gen, clip):
    return gen.story(clip["id"])


def test_a_redone_part_is_the_sample_with_only_that_part_new(tmp_path):
    calls = []
    gen = generator(tmp_path, run=stand_in(calls))
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=4.0, sr=44100, channels=2)
    (clip,) = made(gen, source, Ask(count=1, make="part", span=(1.0, 2.0)), duration=4.0)
    assert clip["state"] == "done"

    command = calls[0][0]
    start, end = splice.snap(1.0), splice.snap(2.0)
    assert command[command.index("--inpaint-range") + 1] == f"{splice.clock(start)},{splice.clock(end)}"
    out, original = splice.read(gen.clip(clip["id"])), splice.read(source)
    assert len(out) == len(original)
    assert np.all(out[start:end] == 9000)
    assert np.array_equal(out[: start - splice.FADE], original[: start - splice.FADE])
    assert np.array_equal(out[end + splice.FADE:], original[end + splice.FADE:])

    story = story_of(gen, clip)
    assert (story["make"], story["join"], story["add"], story["parent"]) == ("part", None, None, None)
    assert story["part"] == [round(start / 44100, 2), round(end / 44100, 2)]
    assert story["length"] == pytest.approx(4.0, abs=0.01) and story["seconds"] == 4.0


def test_a_loop_is_new_at_both_ends_and_untouched_in_the_middle(tmp_path):
    gen = generator(tmp_path)
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=4.0, sr=44100, channels=2)
    (clip,) = made(gen, source, Ask(count=1, make="loop", join="medium"), duration=4.0)
    out, original = splice.read(gen.clip(clip["id"])), splice.read(source)
    assert len(out) == len(original) // 4096 * 4096
    assert out[0, 0] == 9000 and out[-1, 0] == 9000
    middle = slice(len(out) // 2 - 4096, len(out) // 2 + 4096)
    assert np.array_equal(out[middle], original[middle])
    story = story_of(gen, clip)
    assert (story["make"], story["part"]) == ("loop", None)
    assert story["join"] == pytest.approx(2.0, abs=0.1)
    assert clip["seconds"] == pytest.approx(len(out) / 44100)


def test_a_longer_clip_is_the_sample_and_then_new_sound(tmp_path):
    calls = []
    gen = generator(tmp_path, run=stand_in(calls))
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=3.0, sr=44100, channels=2)
    (clip,) = made(gen, source, Ask(count=1, make="longer", add=2.0), duration=3.0)
    out, original = splice.read(gen.clip(clip["id"])), splice.read(source)
    kept = len(original)   # all of it, up to the marker: none of its end is given up to make whole steps
    assert len(out) == kept + splice.snap(2.0)
    assert np.array_equal(out[: kept - splice.FADE], original[: kept - splice.FADE])
    assert np.all(out[kept:] == 9000)
    command = calls[0][0]
    assert command[command.index("--seconds") + 1] == splice.clock(-(-kept // 4096) * 4096 + splice.snap(2.0))
    story = story_of(gen, clip)
    assert story["make"] == "longer" and story["add"] == pytest.approx(2.0, abs=0.1)
    assert story["part"] == [round(kept / 44100, 2), round(len(out) / 44100, 2)]
    assert clip["seconds"] == pytest.approx(len(out) / 44100)


def test_a_clip_that_comes_back_too_short_fails_and_the_run_goes_on(tmp_path):
    gen = generator(tmp_path, run=stand_in(short=30000))   # the first clip only
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=3.0, sr=44100, channels=2)
    clips = made(gen, source, Ask(count=3, make="longer", add=1.0), duration=3.0)
    assert [clip["state"] for clip in clips] == ["failed", "done", "done"]
    assert clips[0]["error"] == "Stable Audio 3 returned a shorter clip than was asked for."
    assert len(gen.clips_from(str(source))) == 2


def test_a_run_that_cannot_be_planned_is_refused_before_it_starts(tmp_path):
    gen = generator(tmp_path)
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=1.0)
    with pytest.raises(ValueError, match="at least 2 seconds"):
        gen.start(source, key=str(source), name="tone", duration=1.0, start_s=0.0, ask=Ask(make="loop"))
    with pytest.raises(ValueError, match="from text alone"):
        gen.start_from_text(Ask(prompt="rain", make="loop"))


BASE = {"name": "Pad 04", "start_s": 0.0, "seconds": 20.0, "whole": True, "prompt": "", "avoid": "",
        "distance": "medium", "strength": 1.0, "model": "medium", "seed": 7}


def test_description_says_what_was_made_anew():
    assert generate.describe({**BASE, "make": "part", "part": [12.0, 15.0], "prompt": "bells"}) == (
        'Generated from "Pad 04". 0:12.0 to 0:15.0 regenerated. Prompt: bells. Model: Stable Audio 3 medium. Seed: 7.')
    assert generate.describe({**BASE, "make": "loop", "join": 2.0}) == (
        'Generated from "Pad 04". Made to loop (2 s join). Model: Stable Audio 3 medium. Seed: 7.')
    assert generate.describe({**BASE, "make": "longer", "part": [20.0, 50.0], "add": 30.0}) == (
        'Generated from "Pad 04". Continued for 30 s from 0:20. Model: Stable Audio 3 medium. Seed: 7.')


def test_description_tells_a_part_to_a_tenth_of_a_second():
    # Whole seconds said "0:00 to 0:00" of a part of a one-shot.
    told = generate.describe({**BASE, "seconds": 0.9, "make": "part", "part": [0.21, 0.58]})
    assert told.startswith('Generated from "Pad 04". 0:00.2 to 0:00.6 regenerated.')
    told = generate.describe({**BASE, "seconds": 90.0, "make": "part", "part": [59.97, 75.5]})
    assert told.startswith('Generated from "Pad 04". 1:00.0 to 1:15.5 regenerated.')


def test_description_gives_a_join_and_an_added_length_in_round_figures():
    # Both are whole steps of Stable Audio 3, so a story holds 3.99 for a join of 4 seconds and 59.91 for a minute.
    assert "Made to loop (4 s join)." in generate.describe({**BASE, "make": "loop", "join": 3.99})
    assert "Made to loop (2 s join)." in generate.describe({**BASE, "make": "loop", "join": 2.04})
    assert "Made to loop (0.7 s join)." in generate.describe({**BASE, "seconds": 1.5, "make": "loop", "join": 0.74})
    assert "Continued for 60 s from 0:20." in generate.describe({**BASE, "make": "longer", "part": [20.0, 79.91], "add": 59.91})
    assert "Continued for 100 s from 0:20." in generate.describe({**BASE, "make": "longer", "part": [20.0, 119.94], "add": 99.94})
    assert "Continued for 1.5 s from 0:20." in generate.describe({**BASE, "make": "longer", "part": [20.0, 21.49], "add": 1.49})


def test_description_tells_the_whole_chain():
    first = generate.describe({**BASE, "distance": "far", "seed": 3})
    then = generate.describe({**BASE, "make": "loop", "join": 2.0, "seed": 9, "parent": first})
    assert then == ('Generated from "Pad 04". Distance: far. Model: Stable Audio 3 medium. Seed: 3.'
                    " Then made to loop (2 s join). Model: Stable Audio 3 medium. Seed: 9.")
    again = generate.describe({**BASE, "distance": "close", "seed": 4, "parent": then})
    assert again.endswith("Then a variation of it, distance close. Model: Stable Audio 3 medium. Seed: 4.")


def test_a_story_from_before_this_change_is_a_variation():
    assert generate.describe(dict(BASE)) == 'Generated from "Pad 04". Distance: medium. Model: Stable Audio 3 medium. Seed: 7.'


def test_a_run_can_start_from_a_clip_and_is_filed_with_it(tmp_path):
    calls = []
    gen = generator(tmp_path, run=stand_in(calls))
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=4.0, sr=44100, channels=2)
    (first,) = made(gen, source, Ask(count=1, prompt="shimmer"), duration=4.0)

    run = gen.start_from_clip(first["id"], Ask(count=1, make="loop"))
    for _ in range(500):
        if gen.progress(run)["done"]:
            break
        time.sleep(0.01)
    (second,) = gen.progress(run)["clips"]
    assert second["state"] == "done"
    # It was cut from the clip in the cache, not from the library file.
    assert calls[-1][0][calls[-1][0].index("--init-audio") + 1] != str(source)
    story = gen.story(second["id"])
    assert (story["key"], story["name"], story["make"]) == (str(source), "tone", "loop")
    assert story["parent"] == generate.describe(gen.story(first["id"]))
    assert [c["id"] for c in gen.clips_from(str(source))] == [first["id"], second["id"]]
    assert "Then made to loop" in generate.describe(story)


def test_a_clip_that_is_gone_cannot_be_worked_from(tmp_path):
    gen = generator(tmp_path)
    with pytest.raises(ValueError, match="no longer in the cache"):
        gen.start_from_clip("0123456789abcdef", Ask())
    with pytest.raises(ValueError, match="no longer in the cache"):
        gen.start_from_clip("../../etc/passwd", Ask())



def test_a_redone_tail_leaves_none_of_the_old_tail(tmp_path):
    gen = generator(tmp_path)
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=3.2, sr=44100, channels=2)   # 34.45 steps: a range ending there is moved back to step 34
    (clip,) = made(gen, source, Ask(count=1, make="part", span=(2.5, 3.2)), duration=3.2)
    assert clip["state"] == "done"
    out, original = splice.read(gen.clip(clip["id"])), splice.read(source)
    assert len(out) == len(original)
    assert np.all(out[splice.snap(2.5): len(out) - splice.FADE] == 9000)
    assert abs(int(out[-1, 0])) < 100


def test_the_clip_being_worked_from_is_not_cleared_by_its_own_run(tmp_path):
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=4.0, sr=44100, channels=2)       # 706 kB a clip
    gen = generator(tmp_path, cache_bytes=1_800_000)           # room for two and a half
    (first,) = made(gen, source, duration=4.0)
    time.sleep(0.02)
    clips = finished(gen, gen.start_from_clip(first["id"], Ask(count=3, make="loop")))
    assert [clip["state"] for clip in clips] == ["done", "done", "done"]
    assert gen.clip(first["id"]) is not None


def test_a_run_from_a_clip_that_was_cleared_while_it_waited_says_so(tmp_path):
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=4.0, sr=44100, channels=2)
    (first,) = made(generator(tmp_path), source, duration=4.0)
    hold = threading.Event()
    gen = generator(tmp_path, run=stand_in(wait=hold))         # the same cache, with a first run that takes its time
    gen.start(source, key=str(source), name="tone", duration=4.0, start_s=0.0, ask=Ask(count=1))
    waiting = gen.start_from_clip(first["id"], Ask(count=2, make="loop"))
    gen.clip(first["id"]).unlink()
    hold.set()
    clips = finished(gen, waiting)
    assert [clip["state"] for clip in clips] == ["failed", "failed"]
    assert clips[0]["error"] == "That clip is no longer in the cache. Generate it again."


def test_a_kept_clip_with_no_prompt_is_named_by_what_was_made(tmp_path):
    assert generate.kept_name("Pad 04", "", set(), "loop") == "Pad 04 - loop 1.wav"
    assert generate.kept_name("Pad 04", "", set(), "longer") == "Pad 04 - longer 1.wav"
    assert generate.kept_name("Pad 04", "", set(), "part") == "Pad 04 - redone 1.wav"
    assert generate.kept_name("Pad 04", "bells", set(), "loop") == "Pad 04 - bells 1.wav"
    assert generate.kept_name("", "", set(), "loop") == "loop 1.wav"
    gen = generator(tmp_path)
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=4.0, sr=44100, channels=2)
    (clip,) = made(gen, source, Ask(count=1, make="loop"), duration=4.0)
    assert gen.keep(clip["id"]).name == "tone - loop 1.wav"


def test_a_run_from_a_clip_can_use_a_later_passage_of_it(tmp_path):
    calls = []
    gen = generator(tmp_path, run=stand_in(calls))
    source = tmp_path / "tone.wav"
    write_wav(source, seconds=4.0, sr=44100, channels=2)
    (first,) = made(gen, source, duration=4.0)
    (second,) = finished(gen, gen.start_from_clip(first["id"], Ask(count=1, seconds=1.0), start_s=2.5))
    assert second["state"] == "done"
    story = gen.story(second["id"])
    assert (story["start_s"], story["seconds"], story["whole"]) == (2.5, 1.0, False)
    past = gen.story(finished(gen, gen.start_from_clip(first["id"], Ask(count=1, seconds=1.0), start_s=99.0))[0]["id"])
    assert past["start_s"] == 3.0   # pulled back to fit, as in a file


def test_a_seed_can_be_given_and_the_clips_after_the_first_take_the_next_ones(tmp_path):
    calls = []
    gen = generator(tmp_path, run=stand_in(calls))
    source = tmp_path / "s.wav"
    write_wav(source, seconds=2.0)
    clips = made(gen, source, Ask(count=3, seed=generate.SEEDS - 2))
    assert [command[command.index("--seed") + 1] for command, _ in calls] == [str(generate.SEEDS - 2), str(generate.SEEDS - 1), "0"]
    assert [clip["seed"] for clip in clips] == [generate.SEEDS - 2, generate.SEEDS - 1, 0]
    assert [gen.story(clip["id"])["seed"] for clip in clips] == [generate.SEEDS - 2, generate.SEEDS - 1, 0]


@pytest.mark.parametrize("seed, says", [("x", "must be numbers"), (-1, "A seed is"), (generate.SEEDS, "A seed is")])
def test_a_seed_from_the_page_is_checked(seed, says):
    with pytest.raises(ValueError, match=says):
        generate.ask_from({"seed": seed})
    assert generate.ask_from({"seed": "12"}).seed == 12
    assert generate.ask_from({}).seed is None


def test_a_stopped_run_keeps_the_clip_that_was_finished_and_starts_no_more(tmp_path):
    calls, go_on = [], threading.Event()
    gen = generator(tmp_path, run=stand_in(calls, wait=go_on))
    source = tmp_path / "s.wav"
    write_wav(source, seconds=2.0)
    run = gen.start(source, key=str(source), name="s", duration=2.0, start_s=0.0, ask=Ask(count=3))
    for _ in range(500):
        if gen.progress(run)["clips"][0]["state"] == "making":
            break
        time.sleep(0.01)
    assert gen.stop(run) and not gen.stop("no such run")
    go_on.set()
    clips = finished(gen, run)
    assert [clip["state"] for clip in clips] == ["done", "stopped", "stopped"]
    assert gen.progress(run)["stopped"] and len(calls) == 1


def test_stopping_ends_the_stable_audio_3_that_is_running(tmp_path):
    sa3 = checkout(tmp_path)
    python = sa3 / ".venv/bin/python"
    # `exec`, so that the stand-in is one program as the real one is: a stop ends the program it started and
    # then waits for its output to close, which a child left running behind a shell would hold open.
    python.write_text("#!/bin/sh\nexec sleep 30\n")
    python.chmod(0o755)
    gen = generator(tmp_path, sa3=sa3, run=None)
    run = gen.start_from_text(Ask(prompt="a hum", count=2))
    for _ in range(500):
        if gen._process is not None:
            break
        time.sleep(0.01)
    began = time.monotonic()
    gen.stop(run)
    clips = finished(gen, run)
    assert time.monotonic() - began < 5
    assert [clip["state"] for clip in clips] == ["stopped", "stopped"]
    assert not list(gen.cache.glob("*.wav"))


def test_a_run_stopped_while_it_waits_makes_nothing(tmp_path):
    calls, go_on = [], threading.Event()
    gen = generator(tmp_path, run=stand_in(calls, wait=go_on))
    first = gen.start_from_text(Ask(prompt="a hum", count=1))
    second = gen.start_from_text(Ask(prompt="a hiss", count=2))
    gen.stop(second)
    go_on.set()
    assert [clip["state"] for clip in finished(gen, first)] == ["done"]
    assert [clip["state"] for clip in finished(gen, second)] == ["stopped", "stopped"]
    assert len(calls) == 1


def test_the_float_runner_loads_the_script_unchanged_but_for_its_wav_writer(tmp_path):
    from audio_embed import sa3_float

    script = tmp_path / "scripts" / "sa3_mlx.py"
    script.parent.mkdir()
    script.write_text(
        "import sys\nimport numpy as np\nSAMPLE_RATE = 44100\n"
        "def save_wav(path, audio, sample_rate=SAMPLE_RATE):\n    raise AssertionError('the 16-bit writer ran')\n"
        "def main():\n    out = sys.argv[sys.argv.index('--out') + 1]\n"
        "    save_wav(out, np.full((2, 4410), 1.5, dtype=np.float32))\n"
    )
    module = sa3_float.load(script)
    out = tmp_path / "out.wav"
    import sys
    argv = sys.argv
    sys.argv = [str(script), "--out", str(out)]
    try:
        module.main()
    finally:
        sys.argv = argv
    made = splice.read_made(out)
    assert made.shape == (4410, 2) and np.allclose(made, 1.5 * splice.FULL)


def test_a_clip_that_comes_back_past_full_scale_is_turned_down_not_cut_off(tmp_path):
    from audio_embed.sa3_float import write_float_wav

    def loud(command, **how):
        out = command[command.index("--out") + 1]
        t = np.arange(44100) / 44100
        tone = np.sin(2 * np.pi * 110 * t) * 2.0
        write_float_wav(out, np.stack([tone, tone]), 44100)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    gen = generator(tmp_path, run=loud)
    run = gen.start_from_text(Ask(prompt="a hum", count=1, seconds=1.0))
    (clip,) = finished(gen, run)
    samples = splice.read(gen.clip(clip["id"]))
    assert abs(int(np.abs(samples).max()) - round(splice.CEILING)) <= 1
    assert (np.abs(samples) >= splice.FULL).sum() == 0


def test_a_clip_can_be_kept_trimmed_with_short_fades_where_it_was_cut(tmp_path):
    gen = generator(tmp_path)
    run = gen.start_from_text(Ask(prompt="a hum", count=1, seconds=2.0))
    (clip,) = finished(gen, run)
    whole = splice.read(gen.clip(clip["id"]))
    kept = gen.keep(clip["id"], trim=(0.5, 1.25))
    part = splice.read_made(kept)
    assert len(part) == round(0.75 * splice.SR)
    middle = slice(generate.TRIM_FADE, len(part) - generate.TRIM_FADE)
    assert np.array_equal(part[middle], whole[round(0.5 * splice.SR):][: len(part)][middle])
    assert abs(part[0, 0]) < abs(whole[round(0.5 * splice.SR), 0]) or whole[round(0.5 * splice.SR), 0] == 0
    assert "Kept from 0:00.5 to 0:01.2." in tags(kept)["comment"] or "Kept from 0:00.5 to 0:01.3." in tags(kept)["comment"]
    # The clip in the cache is whole, and says nothing of the trim.
    assert len(splice.read(gen.clip(clip["id"]))) == len(whole) and "trim" not in gen.story(clip["id"])


@pytest.mark.parametrize("trim", [(1.0, 1.05), (1.5, 1.0), (-1, 0.5), (3.0, 4.0)])
def test_a_trim_that_keeps_nothing_is_refused(tmp_path, trim):
    gen = generator(tmp_path)
    (clip,) = finished(gen, gen.start_from_text(Ask(prompt="a hum", count=1, seconds=2.0)))
    with pytest.raises(ValueError, match="Mark at least"):
        gen.keep(clip["id"], trim=trim)
    assert not list(gen.keep_root.rglob("*.wav"))


def test_a_tempo_from_the_page_is_added_to_the_end_of_the_prompt():
    assert generate.ask_from({"prompt": "tight drums", "bpm": 120}).prompt == "tight drums, 120 BPM"
    assert generate.ask_from({"prompt": "tight drums.", "bpm": "92.5"}).prompt == "tight drums, 92.5 BPM"
    assert generate.ask_from({"bpm": 90}).prompt == "90 BPM"
    assert generate.ask_from({"prompt": "drums", "bpm": ""}).prompt == "drums"
    # A prompt that already names the same tempo is left as it is.
    assert generate.ask_from({"prompt": "drums at 120 bpm", "bpm": 120}).prompt == "drums at 120 bpm"


@pytest.mark.parametrize("body, says", [
    ({"bpm": "fast"}, "must be numbers"), ({"bpm": 10}, "A tempo is"), ({"bpm": 400}, "A tempo is"),
    ({"bpm": float("nan")}, "A tempo is"), ({"prompt": "drums, 100 BPM", "bpm": 120}, "already names a tempo"),
])
def test_a_tempo_from_the_page_is_checked(body, says):
    with pytest.raises(ValueError, match=says):
        generate.ask_from(body)


def test_a_kept_name_keeps_the_tempo_of_a_long_prompt_so_the_file_gets_its_bpm():
    long = "a dark heavy industrial drum loop with metallic hits and hiss, 120 BPM"
    name = generate.kept_name("Groove", long, set())
    assert name == "Groove - a dark heavy industrial, 120 BPM 1.wav"
    assert ("bpm", "120") in labels.from_path(Path("/lib/Generated") / name)
    # Within the first words it is left where it is.
    assert generate.kept_name("", "drums at 92.5 bpm, tight", set()) == "drums at 92.5 bpm 1.wav"
    # Cut off between its number and "BPM", it is not said twice.
    assert generate.kept_name("", "one two three 140 BPM", set()) == "one two three, 140 BPM 1.wav"


def test_a_tempo_is_kept_on_the_request_as_well_as_in_the_prompt():
    ask = generate.ask_from({"prompt": "drums", "bpm": "120", "make": "loop"})
    assert ask.bpm == 120.0 and ask.prompt == "drums, 120 BPM"
    assert generate.ask_from({}).bpm is None


@pytest.mark.parametrize("seconds, bpm, bars", [(10.0, 120, 4), (8.0, 120, 4), (7.9, 120, 2), (2.0, 120, 1), (1.9, 120, 0), (60.0, 90, 16)])
def test_a_loop_at_a_tempo_is_a_power_of_two_bars_that_fits_the_passage(seconds, bpm, bars):
    assert generate.loop_bars(seconds, bpm) == bars


def test_a_loop_at_a_tempo_is_planned_as_whole_bars():
    shape = generate.plan(10.0, 0.0, Ask(make="loop", bpm=120.0))
    assert (shape.start_s, shape.seconds, shape.bars, shape.out_s, shape.whole) == (0.0, 8.0, 4, 8.0, False)
    assert generate.plan(10.0, 0.0, Ask(make="loop")).bars == 0
    with pytest.raises(ValueError, match="a bar at 60 BPM is 4 seconds"):
        generate.plan(3.0, 0.0, Ask(make="loop", bpm=60.0))
    with pytest.raises(ValueError, match="at least 2 seconds"):
        generate.plan(10.0, 0.0, Ask(make="loop", bpm=200.0, seconds=1.5))


def test_a_loop_of_whole_bars_is_exactly_as_long_and_its_join_is_on_steps():
    n = round(8.0 * 44100)                                   # four bars at 120 BPM: not a whole number of steps
    samples = np.repeat(np.arange(n + 3000, dtype="<i4")[:, None] % 30000, 2, axis=1).astype("<i2")
    given, start, end, total, by = generate.lay_out("loop", samples, generate.Plan(0.0, 8.0, False, None, 2.0, 8.0, 4))
    assert len(given) == n and total == -(-n // 4096) * 4096
    seam = n - by
    assert seam % 4096 == 0 and start % 4096 == 0 and end % 4096 == 0 and start < seam < end <= n
    assert given[seam].tolist() == samples[0].tolist() and given[seam - 1].tolist() == samples[n - 1].tolist()
    out = generate.finish("loop", given, level(total, 9000), start, end, by)
    assert len(out) == n
    assert np.array_equal(out[by - 4096: by + 4096], samples[by - 4096: by + 4096])


def test_a_loop_at_a_tempo_comes_out_exactly_its_bars_long(tmp_path):
    calls = []
    gen = generator(tmp_path, run=stand_in(calls))
    source = tmp_path / "groove.wav"
    write_wav(source, seconds=5.0, sr=44100, channels=2)
    (clip,) = made(gen, source, Ask(count=1, make="loop", bpm=120.0, prompt="groove, 120 BPM"), duration=5.0)
    assert clip["state"] == "done"
    assert len(splice.read(gen.clip(clip["id"]))) == 4 * 44100        # two bars at 120 BPM, to the sample
    story = story_of(gen, clip)
    assert story["bars"] == 2 and story["length"] == 4.0
    assert "Made to loop: 2 bars at 120 BPM" in generate.describe(story)


@pytest.mark.parametrize("stem, sample", [
    ("Piano hsequence - harmonic movement, keeping the 1", "Piano hsequence"),
    ("Eftir fyrstu senu_2 - eftir símtalið - darker 3", "Eftir fyrstu senu_2 - eftir símtalið"),
    ("a tight funk drum, 120 BPM 1", ""),          # made from text: there was no sample
    ("Pad 04 - loop 12", "Pad 04"),
    ("renamed by hand", "renamed by hand"),         # not a name this tool gave, so left as it is
])
def test_the_sample_a_kept_clip_was_named_after_is_read_back_from_its_name(stem, sample):
    assert generate.named_after(stem) == sample


def test_a_clip_of_a_kept_clip_is_named_after_the_first_sample(tmp_path):
    gen = generator(tmp_path)
    kept = tmp_path / "lib" / "Generated" / "Texture"
    kept.mkdir()
    source = kept / "Piano hsequence - harmonic movement, keeping the 1.wav"
    write_wav(source, seconds=2.0, sr=44100, channels=2)
    (clip,) = made(gen, source, Ask(count=1, prompt="darker and slower"))
    assert gen.keep(clip["id"], "Texture").name == "Piano hsequence - darker and slower 1.wav"
    # A file elsewhere keeps its whole name, whatever it looks like.
    outside = tmp_path / "Field - rain on tin 2.wav"
    write_wav(outside, seconds=2.0, sr=44100, channels=2)
    (clip,) = made(gen, outside, Ask(count=1, prompt="darker"))
    assert gen.keep(clip["id"]).name == "Field - rain on tin 2 - darker 1.wav"
