# Land the work, close the gaps, and change how agents work here

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Get five weeks of unpushed work onto `main`, close the four gaps the review found (a server any website can talk to, an index that appears wherever a command is run, routes and a page with thin tests, indexing code living in the CLI), and write down a working agreement so the same problems do not grow back.

**Architecture:** No new features. One middleware pair in `server.py`, one function in `cli.py`, one new module (`indexing.py`) that is a move and not a rewrite, new tests in `tests/test_server.py`, a versioned git hook, and two documents (`docs/open-questions.md`, a section of `CLAUDE.md`).

**Tech Stack:** Python 3.12, `uv`, Starlette, pytest, Playwright with the installed Google Chrome, git hooks.

**Spec:** Part 1 of this file is the review the plan argues from. Read it before Part 2.

Written 2026-11-14 from: the 44 commits, `.remember/` session notes of 2026-10-08 to 2026-10-27, the memory directory, the SDD ledger of the inpainting build, every file under `docs/`, `server.py` and `cli.py` read in full, both test suites run (259 fast and 12 page tests pass on `bf0d9e6`), and three probes described where they are used.

## What happened when this plan was run (2026-11-14)

Carried out the same day, on branch `harden` (not merged, not pushed: see question 15 in `docs/open-questions.md`).

- Task 1: `main` pushed at `7a71147`; the three stale branches deleted.
- Tasks 2 to 6: done as written, each reviewed.
- Task 7: done; the section is in `CLAUDE.md`.
- **The plan was wrong in one place.** Task 2's rule let every read through. The whole-branch review showed that a page on another site could still make the server convert audio, run the text model and hash the library, play library files in its own page, and show this page inside a frame. Fixed: the server now also refuses any request a browser says came from another site (`Sec-Fetch-Site`), other than opening the page, and refuses to be framed.
- **Two older faults turned up along the way and were fixed.** The test of Stop passed or failed by timing (its stand-in was a shell with a child). And the "no models" tests asked for the real CLAP model once per run, from a warm-up thread that outlived its test; a library now keeps the loader it was made with, and asking for a real model in a test is an error.
- Also changed after review: `index` on a mistyped folder and `generator` with no options no longer make an index; the hook finds `uv` from a bare PATH and runs the page tests for any change under `src/audio_embed/`.
- Tests at the end: 287 fast, 12 page.

---

# Part 1: Review of how the work has been done

## What the earlier agents did well. Keep doing it.

- **Constants are measured, not guessed.** `STEER_WEIGHT`, `BORROW_FLOOR`, `keys.SURE` and the instrument thresholds each have a measurement behind them, and the scripts are kept in `docs/research/scripts/`. A wrong idea was dropped on evidence (embedding-based duplicates).
- **The safety rules held.** Nothing in the notes or the code shows a write to the library outside the two marked exceptions. Tests use a stand-in Trash, a stand-in Stable Audio 3 and scratch indexes. Path and id handling in the server was probed (`clip=../../etc` and the like).
- **The inpainting build was done properly:** a spec, a plan, a ledger with a failing test before each fix, and a fresh reviewer at the end who found four real bugs.
- **Status was reported honestly.** The notes say "unconfirmed", "not run against real CLAP", "results unchecked" where that was true.
- **Commits are small and say what changed for the person using the tool.**

## What went wrong

**1. Finished work does not land.** `origin/main` is at `6188955` (2026-10-09). Everything since is 16 commits and about 3,600 lines on `ideas-2026-10-23`, which exists only on this Mac. Seven features sat uncommitted from 2026-10-23 to 2026-10-27 because each session ended with "commits await user go-ahead", and were then committed in one sitting and tested per commit afterwards. Three branches are stale (`inpainting`, `generator-plans`, and the date-named one that became the trunk).

**2. Questions for the user get lost.** At least fifteen items are "waiting on the user" and they are spread over five places: `.remember/`, the memory directory, the SDD ledger, the tops of plan files, and two notes inside `data/`. Some date from 2026-10-08. No session saw all of them, so each asked about a few and the rest aged. The full list is in Task 0. This is the main reason the user has become the bottleneck without being told.

**3. A security gap that every review missed.** The reviews checked paths and ids. Nobody asked what another website open in the same browser can do. Probe (scratch server, 2026-11-14): a `POST /api/moods` with `Origin: http://evil.example` and `Content-Type: text/plain` was accepted and the mood was saved; a `GET /api/library` with `Host: evil.example` was answered. So any page the user visits can hide files, save moods, start Stable Audio 3 (noise, in a theatre), keep clips into the library, and send duplicate copies to the Trash; and a page using DNS rebinding can read file names and audio. `removable` limits the Trash case to true duplicates, which is why this is a gap and not a disaster. It breaks "nothing is sent anywhere".

**4. The page and the routes are tested far less than the logic.** `index.html` is 2,114 lines with 74 functions and has 12 browser tests. The 53 browser checks run on 2026-10-23 were throwaway scripts and were not kept. Of 30 routes, the fast tests reach 16: nothing touches votes, hiding, moods, songs, playback, outlines or reveal. The page tests are left out of the default run, so they are run only when someone remembers.

**5. State and notes are untidy in ways that mislead the next agent.**
- Agents wrote working notes into `data/`, which `CLAUDE.md` calls the user's state: two working notes, a list of copied files, two `locations.json.bak-*`.
- `data/data/index.db` is an empty index, made on 2026-10-19 by a command run from the wrong folder. `Store` creates an index wherever it is pointed and the default path is relative to the current folder, so the command printed nothing wrong.
- The memory file for this branch was used as a work log and ended up false ("all uncommitted"). Corrected on 2026-11-14.
- "`source`/`project` counts -12, unexplained" (2026-10-26) is explained: 12 indexed files under a show's Bounce folder and 1 under a sound design folder are no longer on disk.
- `festure_ideas.md`, the user's own list and the source of most of this branch, is untracked and exists in one copy.

**6. Smaller findings in the code.**
- `server.py` imports its indexing from `cli.py` (`index_folder`, `embed_file`, `load_embedder`, `render_files`, `common_root`, `LOCATIONS`). The command-line module should depend on the indexer, not the server on the command line.
- `tqdm` is imported in five places and is not in `pyproject.toml`; it is installed only because `transformers` needs it.
- Deferred by the inpainting review and still open: a malformed number in a request is a 500, not a sentence. The page never sends one. Left alone (see "Not in this plan").

## An observation, not a fault

Since 2026-10-09 almost every commit has been about generating. That is what the user asked for. But the tool's stated purpose is search, the last vote was cast on 2026-10-19, and `generate.py` with its tests is now the largest part of the project. Worth a conscious choice by the user about what comes next, which Task 0 asks for.

---

# Part 2: The plan

## Global Constraints

- Every hard rule in `CLAUDE.md` applies. In particular: never write to the real `data/`, the library, the kept folder, the render drive or the real Trash from a test or a trial.
- **No model may be loaded** (CLAP, EmbeddingGemma, Stable Audio 3) by any task here. None needs one. The fast and page tests use stand-ins.
- Work on a branch named `harden`, cut from `main` after Task 1. Never commit to `main` directly.
- **Committing:** commit at the end of a task only if the user said yes to question 2 in Task 0. Otherwise stop at the end of each task and ask.
- **Never push, merge into `main`, delete a branch, or delete anything under `data/` without the user saying so in that session.**
- Before every commit: `uv run pytest -q` and `uv run pytest -m page -q` both pass. Baseline on `bf0d9e6`: 259 passed and 12 passed.
- Commit messages follow the existing style: one plain sentence saying what changed for the person using the tool, no prefix.
- Text the user reads (error messages, README) is plain words, in the voice of the existing messages ("That file is not in the index.").

## Review Focus

Conditions the tasks' own tests would not otherwise meet, most likely first. Each has its test in the task named.

1. The user opens the page as `http://localhost:8765` instead of `127.0.0.1`: everything must still work, posts included (Task 2).
2. A script or `curl` posts with no `Origin` header (the page tests' own `bench.api` does): must still be accepted (Task 2).
3. A page on another local port (`http://localhost:3000`) posts to the server: must be refused, it is not this page (Task 2).
4. `--db SCRATCH/index.db generator --sa3 ... --keep-in ...` on a scratch folder with no index yet, as `CLAUDE.md` tells agents to do: must still work (Task 3).
5. A file that was indexed and has since been deleted is played or revealed: a 404 with a sentence, and `open` is not run (Task 4).

---

### Task 0: The user's decisions (no code)

**Files:**
- Create: `docs/open-questions.md`

Nothing below is the agent's to decide. Put each question to the user, a few at a time, with the recommendation given. Record every answer in `docs/open-questions.md` under a dated heading, and move a question to a "Settled" list at the bottom when it is answered. From now on this file is the only place a question for the user is kept (Task 7 writes that rule down).

| # | Question | Recommendation | Where it came from |
|---|---|---|---|
| 1 | Push `ideas-2026-10-23` to GitHub and merge it into `main`? | Yes. It is the only copy of five weeks of work. | review, finding 1 |
| 2 | May agents commit on a topic branch without asking, once both test suites pass? (Never push or merge without asking.) | Yes. Waiting for a go-ahead is what left four days of work uncommitted. | review, finding 1 |
| 3 | After the merge, delete `inpainting` (local and on GitHub), `generator-plans` and `ideas-2026-10-23`? All three are fully contained in `main` by then. | Yes | `git branch -a` |
| 4 | Listen to one real generation that used to clip (the "Piano hsequence" case). Does it still clip? | Measured clean on 4 clips on 2026-10-26, never confirmed by ear. | memory, `festure_ideas.md` |
| 5 | Suggested tags for generated clips: tags you pick from a fixed list built from your folder names, or tags CLAP proposes for you to confirm? | Asked on 2026-10-27, not answered. See "Suggested tags" in `docs/research/2026-10-23-ideas-from-a-usage-session.md`. | `.remember` 2026-10-27 |
| 6 | Adapters per kind of sound: read `docs/superpowers/specs/2026-10-08-adapters-design.md` and say whether to run the trial (an evening with the fans on). | The user's call. Not reviewed since 2026-10-08. | memory |
| 7 | 1,543 indexed files have no `source` label: the 1,432 files of one collection on the external drive, and 111 others (in five folders). Which of the four values for each folder? | The collection: `sample pack` or `downloaded sfx`, the user knows. The rest look like `own show work`. | index, read-only, 2026-11-14 |
| 8 | 13 index rows point at files that are gone (12 in a show's Bounce folder, 1 in a sound design folder). Re-run `index` on those two folders to drop them? It loads the models. | Yes, in a session where the Mac may make noise. | index, read-only, 2026-11-14 |
| 9 | Strays in `data/`: `data/data/` (an empty index made by mistake), two working notes, a list of copied files, `locations.json.bak-2026-10-08`, `locations.json.bak-2026-10-09`. Delete, or move the notes to `docs/`? | Delete `data/data/`; the user says for the rest. | `ls data` |
| 10 | Track `festure_ideas.md` in git (as `docs/ideas.md`), so the list has a history? | Yes. Its status as of today is in the table below. | review, finding 5 |
| 11 | Time Machine includes `data/` and `CLAUDE.md`, which are in no repository, but its drive could not be reached on 2026-11-14. Is there a recent backup? | Check once. `feedback.jsonl`, `hidden.json`, `collections/` and `locations.json` cannot be rebuilt. | `tmutil` |
| 12 | Found in old notes with the context lost: "~5k `.ogg` removal confirm", "9 listening copies", 138 online-only files under Exports to make available offline. Do any of these still matter? | Ask; drop the ones that do not. | `.remember/archive.md` |
| 13 | Safari has never been tried. Does the user use it for this page? | If not, write "Chrome only" in the README and close it. | SDD ledger |
| 14 | What comes next: more generating features, or a return to search (re-measure steering on the 252 votes, more votes, better filters)? | The user's call. See "An observation" in Part 1. | review |

**Where `festure_ideas.md` stands (for question 10 and for the user to tick off):**

| Idea | State |
|---|---|
| Add to collections after generating | Done (`7db4840`): a kept clip acts as its library file |
| Suggested tags when generating | **Open**, question 5 |
| Sort by instrument | Filter built (`7d3ad62`): piano, strings, organ, choir, bells. Sorting not built |
| Better names for kept clips | Done (`911e1ff`) |
| Generate from a collection | Done (`52c4e60`): from its most typical file |
| Keep only part of a clip | Done (`761b874`) |
| Stop button, Home button, prompt history, shortcuts button, reuse a seed | Done (`545646e`, `b15bedb`) |
| Shorten and move the selected passage | Done (`761b874`, `782d86d`) |
| Mark files kept in other collections | Done (`7db4840`) |
| Multi-select delete in the duplicate finder | Done (`d289b5d`), to the Trash after asking |
| More in the README | Done (`4ce7254`) |
| Does the model follow a BPM? | Answered: drums yes, arpeggios loosely, pads cannot be measured. Tempo field built (`911e1ff`, `22b508d`) |
| Can a key be guessed? | Answered and built (`67b6b7f`): shown only above strength 0.85 |
| Clips that clip | Fixed (`545646e`); question 4 |
| Show in Finder / Find similar on a kept clip | Fixed (`7db4840`) |
| Synth patch from a sound; MIDI generation | Out of scope, noted in the research file |

- [ ] **Step 1:** Create `docs/open-questions.md` with the fourteen questions above under "## Open", each with its recommendation, and an empty "## Settled".
- [ ] **Step 2:** Ask the user questions 1, 2 and 3 first. They gate Task 1 and how every later task ends.
- [ ] **Step 3:** Ask the rest in groups of at most four. Record each answer with its date. Questions the user defers stay under "Open".

---

### Task 1: Land the branch

Gated on the user's yes to question 1. No code changes.

- [ ] **Step 1:** `git status --short` shows only `.DS_Store` and `festure_ideas.md`. `uv run pytest -q` gives 259 passed; `uv run pytest -m page -q` gives 12 passed.
- [ ] **Step 2:** Confirm the merge is a fast-forward: `git rev-list --left-right --count main...ideas-2026-10-23` prints `0	16`.
- [ ] **Step 3:** Add `.DS_Store` to `.gitignore`. If question 10 was a yes, move `festure_ideas.md` to `docs/ideas.md` with plain `mv` (it is untracked, so `git mv` will not take it) and `git add` it. Commit both on `ideas-2026-10-23`.
- [ ] **Step 4:** `git switch main && git merge --ff-only ideas-2026-10-23`, then run both test suites again on `main`.
- [ ] **Step 5:** With the user's yes in this session: `git push origin main`.
- [ ] **Step 6:** If question 3 was a yes: check each with `git branch --merged main`, then `git branch -d inpainting generator-plans ideas-2026-10-23` and `git push origin --delete inpainting`. `-d`, never `-D`: git refuses if anything is not merged.
- [ ] **Step 7:** `git switch -c harden`.

---

### Task 2: The server answers only its own page

**Files:**
- Modify: `src/audio_embed/server.py` (a function and a middleware class above `create_app`; the `Starlette(...)` call at the end of it)
- Modify: `tests/test_server.py:55`, `tests/test_server.py:92`, `tests/test_generate.py:328` (the three `TestClient(...)` calls)
- Test: `tests/test_server.py`

**Interfaces:**
- Produces: `server.LOCAL_HOSTS = ("127.0.0.1", "localhost")`; `server.foreign(origin: str | None, host: str) -> bool`; class `server.OwnPageOnly` (ASGI middleware). Every `TestClient` in the tests is made with `base_url="http://127.0.0.1"` from now on.

The rule, in full: a request whose `Host` is not `127.0.0.1` or `localhost` (any port) is refused with 400. A request that is not `GET` or `HEAD` and carries an `Origin` header is refused with 403 unless that header is exactly `http://` followed by the request's own `Host` header. A request with no `Origin` is let through: browsers always send one on a cross-site post, and scripts on this Mac do not.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2:** Change the three `TestClient(server.create_app(...))` calls to pass `base_url="http://127.0.0.1"`. Run `uv run pytest tests/test_server.py -q`. Expected: the first, second (all four origins) and fifth fail (200 where 400 or 403 is expected, `foreign` not defined). The third and fourth pass already and must keep passing: they are what stops the guard from locking the page out.
- [ ] **Step 3:** Implement `foreign` and `OwnPageOnly` in `server.py`, and give the app `middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=list(LOCAL_HOSTS)), Middleware(OwnPageOnly)]`. `TrustedHostMiddleware` is Starlette's own and ignores the port. `OwnPageOnly` answers with `error("This page can only be used from the address it was opened at.", 403)`. Update the module docstring's first paragraph to say what is refused.
- [ ] **Step 4:** `uv run pytest -q` and `uv run pytest -m page -q`. Expected: all pass. The page tests matter here: they prove the real page's posts (which carry an `Origin`) and `bench.api` (which carries none) both still work.
- [ ] **Step 5:** Add one line to `CLAUDE.md` under "Things that are not obvious", after the line that begins "The server serves audio by file id only": the server refuses a foreign `Host` and a foreign `Origin` on anything but a read; make every `TestClient` with `base_url="http://127.0.0.1"`.
- [ ] **Step 6:** Commit: "Answer only the page itself: refuse requests from other sites and other host names".

---

### Task 3: Only `index` and `generator` make a new index

**Files:**
- Modify: `src/audio_embed/cli.py` (new function above `main`; the last line of `main`)
- Test: `tests/test_core.py`

**Interfaces:**
- Produces: `cli.open_index(db: Path, create: bool) -> Store`

- [ ] **Step 1: Write the failing test**

```python
def test_only_a_command_that_sets_up_makes_a_new_index(tmp_path):
    from audio_embed import cli

    db = tmp_path / "data" / "index.db"
    with pytest.raises(SystemExit) as stopped:
        cli.open_index(db, create=False)
    assert "No index at" in str(stopped.value) and str(db) in str(stopped.value)
    assert not db.parent.exists()
    cli.open_index(db, create=True)
    assert db.is_file()
    cli.open_index(db, create=False)  # there now, so it opens
```

- [ ] **Step 2:** Run `uv run pytest tests/test_core.py::test_only_a_command_that_sets_up_makes_a_new_index -q`. Expected: FAIL, `open_index` not defined.
- [ ] **Step 3:** Implement `open_index`. When `create` is false and `db` is not a file it exits with: `No index at {db}. Run this from the project folder, or give the index with --db PATH.` In `main`, replace `args.fn(args, Store(args.db))` with `args.fn(args, open_index(args.db, create=args.fn in (cmd_index, cmd_generator)))`. `cmd_generator` is included because setting up a scratch generator on a folder with no index yet is how `CLAUDE.md` tells agents to test, and `tests/test_generate.py` does it through `cli.main()`.
- [ ] **Step 4:** `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5:** Commit: "Say when there is no index instead of making an empty one".

---

### Task 4: Tests for the routes that had none

**Files:**
- Test: `tests/test_server.py` (append)

These describe what the server does today. Each was run against `bf0d9e6` on 2026-11-14 and passes, so there is no failing-test step: if one fails, the code changed underneath it and that is a finding to report, not a test to bend. They use the existing `site` fixture (two files, `rain` and `wind`, in `site.lib`; every vector is the same, so every search returns both).

- [ ] **Step 1: Add the tests**

```python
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
```

- [ ] **Step 2:** `uv run pytest tests/test_server.py -q`. Expected: all pass (13 on `bf0d9e6`, plus Task 2's, plus these five).
- [ ] **Step 3:** Prove each new test can fail. For each of the five, break the one line of `server.py` it guards (for example make `hidden_change` skip `hidden.hide`), see that test fail, and restore the line. `git diff src/` must be empty afterwards.
- [ ] **Step 4:** Commit: "Test the routes for votes, hiding, moods, playback and reveal".

---

### Task 5: The tests run before every commit

**Files:**
- Create: `hooks/pre-commit` (executable)
- Modify: `README.md` (a short "Working on the code" section at the end, before the licence)
- Modify: `CLAUDE.md` (the "Commands" block)

- [ ] **Step 1:** Create `hooks/pre-commit`:

```sh
#!/bin/sh
# Run by git before every commit, once `git config core.hooksPath hooks` has been set (see the README).
# The fast tests always; the page in headless Chrome as well when the page or what serves it has changed.
set -e
uv run pytest -q
if git diff --cached --name-only | grep -qE '^src/audio_embed/(web/|server\.py|generate\.py)'; then
    uv run pytest -q -m page
fi
```

- [ ] **Step 2:** `chmod +x hooks/pre-commit && git config core.hooksPath hooks`. Check: `git config --get core.hooksPath` prints `hooks`, and `sh hooks/pre-commit; echo $?` ends with `0`.
- [ ] **Step 3:** Prove it stops a bad commit: add `assert False` to the top of any test, `git add` it, `git commit -m x`. Expected: the commit is refused and `git log -1` still shows the previous commit. Restore the test with `git restore --staged --worktree` on that file.
- [ ] **Step 4:** README: three sentences. The tests (`uv run pytest -q`, and `-m page` for the page, which needs Google Chrome), the one-time `git config core.hooksPath hooks`, and that the hook runs both. `CLAUDE.md` Commands block: add the `git config` line with the comment "once per clone: run the tests before every commit".
- [ ] **Step 5:** Commit (the hook now runs on its own commit): "Run the tests before every commit".

---

### Task 6: Indexing moves out of the command line

**Files:**
- Create: `src/audio_embed/indexing.py`
- Modify: `src/audio_embed/cli.py`, `src/audio_embed/server.py:25`, `pyproject.toml`
- Modify: the imports in `tests/test_core.py:7`, `tests/test_server.py:12`, `tests/test_page.py:19`, `tests/test_generate.py:419`
- Modify: `CLAUDE.md` (the Architecture list)

**Interfaces:**
- Produces: `audio_embed.indexing` with, unchanged in name, signature and body: `LOCATIONS`, `load_embedder`, `embed_file`, `index_path`, `within`, `index_folder`, `common_root`, `render_files`.

A move, not a rewrite. No function body changes. No test changes but its import line.

- [ ] **Step 1:** Move the eight names from `cli.py` to `indexing.py` with the imports they need. Module docstring: "Indexing a folder: embed what is new or changed, store its outline and key, and make its render."
- [ ] **Step 2:** `cli.py` imports what its commands use from `.indexing`. `server.py:25` becomes `from .indexing import LOCATIONS, common_root, embed_file, index_folder, load_embedder, render_files`. The tests' `monkeypatch.setattr(server, "load_embedder", ...)` keeps working because the name is still bound in `server`.
- [ ] **Step 3:** Change the four test imports from `audio_embed.cli` to `audio_embed.indexing`. Check: `grep -rn "from .cli\|audio_embed.cli import index_folder" src tests` prints nothing.
- [ ] **Step 4:** `uv add tqdm` (it is imported directly in five places and was installed only as a dependency of `transformers`). Check: `grep -n tqdm pyproject.toml` prints the new line.
- [ ] **Step 5:** `uv run pytest -q` and `uv run pytest -m page -q`. Expected: all pass, same counts as before this task.
- [ ] **Step 6:** `CLAUDE.md` Architecture: add an `indexing.py` line (the incremental indexer: skips files whose size and mtime are unchanged, does not record failures so they are retried) and cut that sentence from the `cli.py` line, which becomes "argparse entry point".
- [ ] **Step 7:** Commit: "Move the indexer out of the command line module".

---

### Task 7: Write the working agreement down

**Files:**
- Modify: `CLAUDE.md` (a new section between "Hard rules" and "Architecture")
- Modify: the memory directory (see Step 3)

`CLAUDE.md` is the user's instruction file. Show the user this text and get a yes before adding it; change it to match their answers in Task 0 (the commit line depends on question 2).

- [ ] **Step 1:** Add this section:

```markdown
## How work is done here

- **One list of questions.** Anything that waits on the user goes in `docs/open-questions.md`, with a recommendation, and nowhere else. Read it at the start of a session and say what is on it before starting new work. Move a question to "Settled" with the answer and the date.
- **Work lands.** One branch per piece of work, named for what it does, cut from `main`. Commit when a piece works and both test suites pass (the pre-commit hook runs them); the user has said agents may commit on a topic branch without asking (2026-11-14). Never push, merge into `main` or delete a branch without the user saying so in that session. At the end of a session, say what is committed, what is not, and what is not pushed.
- **Loading a model needs a yes in that session** (CLAP, EmbeddingGemma, Stable Audio 3, a trainer). The Mac makes noise and the user works in theatres. An earlier day's yes does not carry over.
- **Every change to the page gets a test in `tests/test_page.py`, and every new route one in `tests/test_server.py`.** A check done by hand in a browser counts for nothing once the session ends.
- **Nothing of an agent's goes in `data/`.** Notes, plans and lists go in `docs/` or the session's scratch folder. Before changing a file in `data/` by hand, copy it to the scratch folder first.
- **Memory holds standing facts and preferences, not the state of the work.** What is done is in git; what is open is in `docs/open-questions.md`.
- **Say what was not checked.** "Built, not heard by the user" and "passes with stand-ins, not run with the real model" are different from "done".
```

- [ ] **Step 2:** In `CLAUDE.md`, the gitignore comment calls it "kept on this machine only", so it has no history. Do not change that. Tell the user it is covered only by Time Machine (question 11).
- [ ] **Step 3:** In the memory directory: delete `ideas-branch-2026-10-23.md` and its line in `MEMORY.md` once Task 1 is done (the branch is merged and its open points are in `docs/open-questions.md`); bring `generator-next-steps-inpainting-and-adapters.md` up to date with the user's answer to question 6.
- [ ] **Step 4:** Commit `docs/open-questions.md` if it has changed since Task 0. `CLAUDE.md` is not tracked and is not committed.

---

## Not in this plan, and why

- **Splitting `index.html` or `create_app`.** One file with no build step is a deliberate choice (it must work offline) and the routes are readable. More tests, not more files, is what they lack.
- **Turning a malformed number in a request into a 400.** The page never sends one, the server is now closed to other sites, and a 500 on a hand-typed address harms nothing.
- **A `backup` command for `data/`.** Time Machine already includes it. If the answer to question 11 is "there is no backup", write a plan for one then.
- **Continuous integration on GitHub.** The work is done on one Mac and pushed rarely; the hook catches what CI would, at the moment it matters. Installing torch and Essentia on a Linux runner is a project of its own.
- **Pruning `CLAUDE.md`.** It is long (19 KB) but nearly every line is a trap someone fell into. Leave it.
- **Any new feature.** Suggested tags, adapters, sorting by instrument and a return to search quality each wait on an answer in Task 0, and each gets its own plan.

## After this plan

In the order the answers to Task 0 allow: suggested tags (question 5); the adapters trial, which already has a plan at `docs/superpowers/plans/2026-10-08-adapters-trial.md` (question 6); labelling the 1,543 files and dropping the 13 dead rows (questions 7 and 8); and whatever the user chooses in question 14.
