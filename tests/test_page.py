"""The page in headless Chrome, against a small library indexed with a stand-in model and a stand-in
Stable Audio 3 (no real model is loaded). Run with `uv run pytest -m page`; they need Google Chrome.
"""

import json
import shutil
import socket
import sys
import threading
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
import pytest

from audio_embed import duplicates, generate, server
from audio_embed.indexing import index_folder
from audio_embed.store import Store

sync_api = pytest.importorskip("playwright.sync_api")

pytestmark = pytest.mark.page

# Stable Audio 3 as the page can tell: logs its command line and writes a tone as long as it was asked for,
# rounded up to whole 4096-sample steps as the real one does.
FAKE_SA3 = '''#!{python}
import math, os, sys, time, wave
import numpy as np
args = sys.argv[1:]
if os.path.exists({slow!r}):
    time.sleep(3)
with open({log!r}, "a") as log:
    log.write(" ".join(args) + "\\n")
out, seconds = args[args.index("--out") + 1], float(args[args.index("--seconds") + 1])
n = math.ceil(seconds * 44100 / 4096) * 4096
tone = (np.sin(2 * np.pi * 330 * np.arange(n) / 44100) * 9000).astype("<i2")
with wave.open(out, "wb") as f:
    f.setnchannels(2); f.setsampwidth(2); f.setframerate(44100)
    f.writeframes(np.repeat(tone[:, None], 2, axis=1).tobytes())
'''


class Fake:
    name, sr, window_s, batch_size = "clap", 8000, 1.0, 2

    def embed_audio(self, windows):
        return np.tile(np.array([1, 0, 0], dtype=np.float32), (len(windows), 1))

    def embed_text(self, texts):
        return np.tile(np.array([1, 0, 0], dtype=np.float32), (len(texts), 1))


def write_wav(path: Path, pitch: float, seconds: float = 4.0) -> Path:
    sr = 8000
    tone = (np.sin(2 * np.pi * pitch * np.arange(int(seconds * sr)) / sr) * 16000).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(tone.tobytes())
    return path


class Bench:
    """The scratch library, its server and a browser."""

    def __init__(self, root: Path, url: str, browser):
        self.root, self.url, self.browser = root, url, browser
        self.kept = root / "lib" / "Generated"
        self.calls = root / "sa3" / "calls.log"
        self.slow = root / "sa3" / "slow"     # while it is there, every clip takes three seconds
        self.trash = root / "trash"            # where the stand-in Trash puts files

    def id_of(self, name: str) -> int:
        db = Store(self.root / "data" / "index.db").db
        return db.execute("SELECT id FROM files WHERE path LIKE ?", (f"%/{name}.wav",)).fetchone()[0]

    def api(self, path: str, body=None):
        request = urllib.request.Request(self.url + path, data=json.dumps(body).encode() if body is not None else None,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as answer:
            return json.load(answer)

    def open(self, address: str):
        page = self.browser.new_page(viewport={"width": 1300, "height": 950})
        page.errors = []
        page.on("pageerror", lambda e: page.errors.append(str(e)))
        page.goto(self.url + "/" + address)
        return page


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    root = tmp_path_factory.mktemp("page")
    lib, data = root / "lib", root / "data"
    data.mkdir()
    for name, pitch in [("groove 100bpm", 200), ("rain", 300), ("wind", 500), ("soft piano", 262)]:
        write_wav(lib / f"{name}.wav", pitch)
    sa3 = root / "sa3"
    (sa3 / ".venv/bin").mkdir(parents=True)
    (sa3 / "scripts").mkdir()
    (sa3 / "scripts/sa3_mlx.py").write_text("# a stand-in\n")
    (sa3 / "models/mlx").mkdir(parents=True)
    for name in generate.WEIGHTS["medium"]:
        (sa3 / "models/mlx" / name).touch()
    runner = sa3 / ".venv/bin/python"
    runner.write_text(FAKE_SA3.format(python=sys.executable, log=str(sa3 / "calls.log"), slow=str(sa3 / "slow")))
    # Two identical copies of one file, for the duplicate finder.
    shutil.copy(write_wav(lib / "dups" / "a" / "kick.wav", 60, 0.5), (lib / "dups" / "b").mkdir(parents=True) or lib / "dups" / "b" / "kick.wav")
    runner.chmod(0o755)

    embedder = Fake()
    patch = pytest.MonkeyPatch()
    patch.setattr(server, "load_embedder", lambda name: embedder)
    patch.setattr(server, "RELOAD_EVERY_S", 0)
    (root / "trash").mkdir()

    def trash(paths):   # never the real Trash
        for path in paths:
            shutil.move(path, root / "trash" / f"{len(list((root / 'trash').iterdir()))}-{Path(path).name}")
        return paths

    patch.setattr(duplicates, "trash", trash)
    db = data / "index.db"
    index_folder(Store(db), embedder, lib)
    Store(db).set_labels({
        str(lib / "groove 100bpm.wav"): {("bpm", "100")},
        str(lib / "soft piano.wav"): {("category", "piano")},
    })
    generate.setup(lib / "Generated")
    generate.save(data / "settings.json", sa3, lib / "Generated")

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    import uvicorn

    web = uvicorn.Server(uvicorn.Config(server.create_app(db), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=web.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/api/library")
            break
        except OSError:
            time.sleep(0.1)
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", headless=True)
        except Exception as e:  # no Chrome on this machine
            pytest.skip(f"Chrome could not be started: {e}")
        yield Bench(root, url, browser)
        browser.close()
    web.should_exit = True
    thread.join(5)
    patch.undo()


def generated(page, says="made"):
    page.wait_for_function(f"document.querySelector('.gen-says')?.textContent.includes({says!r})", timeout=20000)
    return page.locator(".gen-says").inner_text()


def test_the_tempo_row_offers_the_sample_tempo_and_puts_it_on_the_prompt(bench):
    page = bench.open(f"#generate={bench.id_of('groove 100bpm')}&name=groove")
    tempo = page.locator('[data-row="Tempo"]')
    tempo.get_by_role("button", name="100, the sample's").click()
    assert tempo.locator("input").input_value() == "100"
    assert tempo.get_by_role("button").count() == 0          # offered only while the field says otherwise
    page.fill('[data-row="Prompt"] input', "tight drums")
    page.get_by_role("button", name="Generate 4").click()
    generated(page)
    assert "--prompt tight drums, 100 BPM" in bench.calls.read_text()
    assert "tight drums, 100 BPM" in page.locator("form.gen ~ ol .folder").first.inner_text()
    # Kept, its name carries the tempo, so it gets a tempo of its own in the library.
    page.locator("form.gen ~ ol .keep-clip").first.click()
    page.wait_for_function("document.querySelector('form.gen ~ ol .keep-clip').textContent === 'Kept'", timeout=20000)
    assert [p.name for p in bench.kept.rglob("*.wav")] == ["groove 100bpm - tight drums, 100 BPM 1.wav"]
    assert page.errors == []


def test_a_tempo_out_of_range_is_refused_in_words(bench):
    page = bench.open(f"#generate={bench.id_of('rain')}&name=rain")
    page.fill('[data-row="Tempo"] input', "999")
    page.get_by_role("button", name="Generate 4").click()
    assert generated(page, "tempo") == "A tempo is from 40 to 300 BPM."
    assert page.errors == []


def test_a_loop_at_a_tempo_shows_and_makes_whole_bars(bench):
    page = bench.open(f"#generate={bench.id_of('wind')}&name=wind&make=loop")
    page.fill('[data-row="Tempo"] input', "100")
    hint = page.locator("form.gen > .gen-hint").inner_text()
    assert hint.startswith("The loop is 1 bar of 4/4 at 100 BPM, 2.4 s")
    assert "uses 2.4 s" in page.locator("ol.hits").first.inner_text()
    page.fill('[data-row="Tempo"] input', "30")       # not a tempo the server takes: the loop is as before
    assert not page.locator("form.gen > .gen-hint").inner_text().startswith("The loop is")
    page.fill('[data-row="Tempo"] input', "200")
    page.get_by_role("button", name="Generate 4").click()
    generated(page)
    loops = [clip for clip in bench.api(f"/api/generated?from={bench.id_of('wind')}")["clips"] if clip["make"] == "loop"]
    assert len(loops) == 4 and all(round(clip["seconds"] * 44100) == 105840 for clip in loops)   # 2 bars at 200 BPM
    assert page.errors == []


def test_a_collection_opens_the_generate_panel_on_its_most_typical_file(bench):
    for name in ("rain", "wind"):
        bench.api("/api/collections/Weather", {"id": bench.id_of(name), "keep": True})
    page = bench.open("#collection=Weather")
    row = page.locator('[data-row="Generate"]')
    row.wait_for(timeout=20000)
    row.get_by_role("button").click()
    page.wait_for_selector("form.gen", timeout=20000)
    assert page.locator("p.seed").first.inner_text().startswith("Generate from rain")
    assert page.errors == []


def test_files_can_be_filtered_by_instrument(bench):
    page = bench.open("#q=anything")
    page.wait_for_selector(".hit", timeout=20000)
    page.get_by_role("button", name="Instrument", exact=True).click()
    page.locator("#filters .values button", has_text="Piano").click()
    page.wait_for_function("location.hash.includes('instrument')", timeout=20000)
    page.wait_for_timeout(500)
    assert [name.inner_text() for name in page.locator(".hit .name").all()] == ["soft piano"]
    assert page.errors == []


def test_a_run_can_be_stopped(bench):
    bench.slow.touch()
    try:
        page = bench.open(f"#generate={bench.id_of('rain')}&name=rain")
        page.get_by_role("button", name="Generate 4").click()
        page.get_by_role("button", name="Stop").click()
        assert generated(page, "Stopped").startswith("Stopped.")
        assert page.get_by_role("button", name="Generate 4").is_visible()
    finally:
        bench.slow.unlink()


def test_same_seed_makes_the_next_clips_from_that_seed_and_the_numbers_after_it(bench):
    page = bench.open(f"#generate={bench.id_of('wind')}&name=wind")
    page.get_by_role("button", name="Generate 4").click()
    generated(page)
    row = page.locator("form.gen ~ ol li").first
    row.hover()                                  # a row's own buttons show while it is under the pointer
    row.get_by_role("button", name="Same seed").click()
    seed = int(page.locator('[data-row="Seed"] .gen-hint').inner_text().split(",")[0])
    before = len(bench.calls.read_text().splitlines())
    page.get_by_role("button", name="Generate 4").click()
    generated(page)
    sent = [line.split("--seed ")[1].split()[0] for line in bench.calls.read_text().splitlines()[before:]]
    assert sent == [str((seed + n) % generate.SEEDS) for n in range(4)]


def test_the_prompt_field_goes_back_through_earlier_prompts(bench):
    page = bench.open(f"#generate={bench.id_of('rain')}&name=rain")
    field = page.locator('[data-row="Prompt"] input')
    for prompt in ("first words", "second words"):
        field.fill(prompt)
        page.get_by_role("button", name="Generate 4").click()
        generated(page)
    field.fill("a draft")
    field.press("ArrowUp")
    assert field.input_value() == "second words"
    field.press("ArrowUp")
    assert field.input_value() == "first words"
    field.press("ArrowDown")
    field.press("ArrowDown")
    assert field.input_value() == "a draft"


def test_home_starts_over(bench):
    page = bench.open("#q=anything&f=instrument:Piano")
    page.wait_for_selector(".hit", timeout=20000)
    page.locator("#home").click()
    page.wait_for_function("!location.hash.includes('q=')", timeout=20000)
    assert page.locator("#q").input_value() == ""
    assert "instrument" not in page.evaluate("location.hash")
    assert page.errors == []


def test_the_shortcuts_open_from_the_button_and_from_the_question_mark(bench):
    page = bench.open("")
    page.wait_for_selector("#filters .group", timeout=20000)
    page.locator("#show-keys").click()
    assert page.locator("#keys").evaluate("d => d.open")
    page.keyboard.press("Escape")
    assert not page.locator("#keys").evaluate("d => d.open")
    page.locator("body").click()
    page.keyboard.press("?")
    assert page.locator("#keys").evaluate("d => d.open")


def test_a_picked_duplicate_goes_to_the_trash_after_asking_once_more(bench):
    page = bench.open("#duplicates=1")
    boxes = page.locator("input.pick")
    boxes.first.wait_for(timeout=20000)
    assert boxes.count() == 2
    boxes.first.check()
    assert boxes.nth(1).is_disabled()           # one copy of every set stays
    page.get_by_role("button", name="Move to the Trash").click()
    assert "to the Trash?" in page.locator(".pick-bar").inner_text()
    assert list(bench.trash.iterdir()) == []      # nothing moves before the second click
    page.get_by_role("button", name="Yes, move it").click()
    page.wait_for_function("document.querySelector('.note')?.textContent.startsWith('Moved 1 file')", timeout=20000)
    assert [p.name.split("-", 1)[1] for p in bench.trash.iterdir()] == ["kick.wav"]
    assert len(list((bench.root / "lib" / "dups").rglob("kick.wav"))) == 1
    assert page.errors == []


def test_part_of_a_clip_can_be_kept_and_the_kept_clip_acts_as_its_library_file(bench):
    page = bench.open(f"#generate={bench.id_of('soft piano')}&name=soft piano")
    page.get_by_role("button", name="Generate 4").click()
    generated(page)
    row = page.locator("form.gen ~ ol li").first
    wave_box = row.locator("canvas.wave").bounding_box()
    y = wave_box["y"] + wave_box["height"] / 2
    page.mouse.move(wave_box["x"] + wave_box["width"] * 0.25, y)
    page.mouse.down()
    page.mouse.move(wave_box["x"] + wave_box["width"] * 0.5, y, steps=5)
    page.mouse.move(wave_box["x"] + wave_box["width"] * 0.75, y, steps=5)
    page.mouse.up()
    keep = row.locator(".keep-clip")
    assert keep.inner_text() == "Keep part"
    keep.click()
    page.wait_for_function("document.querySelector('form.gen ~ ol .keep-clip').textContent === 'Kept'", timeout=20000)
    (kept,) = [p for p in bench.kept.rglob("*.wav") if p.name.startswith("soft piano")]
    with wave.open(str(kept)) as f:
        assert 0.4 < f.getnframes() / f.getframerate() / 4.0 < 0.6        # about half of the four seconds
    # The kept clip is now a library file: Find similar starts from it.
    row.locator("button.play").click()
    page.locator("#deck-like").click()
    page.wait_for_function("location.hash.includes('like=')", timeout=20000)
    assert kept.stem in page.locator("p.seed").first.inner_text()
    assert page.errors == []
