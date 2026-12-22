# Questions waiting on the user

The one place a question for the user is kept. Each has a recommendation. When one is answered, move it to "Settled" with the answer and the date.

## Open

4. **Listen to one real generation that used to clip** (the "Piano hsequence" case). Does it still clip? Measured clean on 4 clips on 2026-10-26, never confirmed by ear.
5. **Suggested tags for generated clips:** tags you pick from a fixed list built from your folder names, or tags CLAP proposes for you to confirm? Asked on 2026-10-27. See "Suggested tags" in `docs/research/2026-10-23-ideas-from-a-usage-session.md`.
6. **Adapters per kind of sound:** read `docs/superpowers/specs/2026-10-08-adapters-design.md` and say whether to run the trial (an evening with the fans on). Not reviewed since 2026-10-08.
7. **1,543 indexed files have no `source` label:** the 1,432 files of one collection on the external drive, and 111 others (in five folders). Which of the four values for each folder? Recommendation: the 111 look like `own show work`; the collection is yours to say.
8. **13 index rows point at files that are gone** (12 in a show's Bounce folder, 1 in a sound design folder). Re-run `index` on those two folders to drop them? It loads the models. Recommendation: yes, in a session where the Mac may make noise.
9. **Strays in `data/`:** `data/data/` (an empty index made by mistake), two working notes, a list of copied files, two `locations.json.bak-*`. Delete, or move the notes to `docs/`? Recommendation: delete `data/data/`; yours to say for the rest.
10. **Track `festure_ideas.md` in git** (as `docs/ideas.md`), so the list has a history? Recommendation: yes. Its state on 2026-11-14 is in `docs/superpowers/plans/2026-11-14-land-and-harden.md`.
11. **Is there a recent Time Machine backup?** `data/` and `CLAUDE.md` are in no repository. Time Machine includes them, but its drive could not be reached on 2026-11-14. `feedback.jsonl`, `hidden.json`, `collections/` and `locations.json` cannot be rebuilt.
12. **Found in old notes with the context lost:** "~5k `.ogg` removal confirm", "9 listening copies", 138 online-only files under Exports to make available offline. Do any still matter?
13. **Safari has never been tried.** Do you use it for this page? If not, the README says "Chrome only" and this closes.
14. **What comes next:** more generating features, or a return to search (re-measure steering on the 252 votes, better filters)?
15. **May this file and the plan beside it be public?** This one blocks merging `harden` into `main`. The repository is on GitHub. Both documents name folders of yours, the external drive and the stray files in `data/`, and say what was found wrong. `CLAUDE.md` was taken out of the public history once for that kind of reason. Three ways: publish as they are; take the names out first (recommended: the questions lose nothing an agent cannot count again from the index); or keep both off GitHub like `CLAUDE.md`, with no history. Until you say, `harden` is neither merged nor pushed.
16. **If Stable Audio 3 ever starts helper programs of its own, Stop would wait for them to finish.** It does not today, so nothing was changed in the tool; only the test's stand-in was made to behave like the real program. Say if you would rather Stop end everything a run started (it needs care so that Ctrl+C on the server still ends a run).
17. **A link on another site can open the page on any view.** The page acts on the address it is opened at, so such a link can start a search, open the duplicate finder (which reads every file once) or open the generate panel, as if you had typed the address. It cannot change or read anything. Recommendation: when the page is opened from another site, start at the home view and ignore the rest of the address. Small; say if you want it.
18. **Time the batched indexer with the real models?** Branch `batch-indexing` (2026-12-22) embeds windows of different files together and decodes ahead. With a stand-in model, 200 real files gave the same index rows as before in 4.3 s instead of 16.9 s, with 14 model calls instead of 200. Not run with CLAP or EmbeddingGemma. Recommendation: yes, before merging: index a small folder into a scratch index both ways, and check that the vectors agree. It loads the models, so it needs a yes in that session.

## Settled

- **1. Push `ideas-2026-10-23` and merge it into `main`?** Yes ("go ahead", 2026-11-14). Done: `origin/main` is at `7a71147`.
- **2. May agents commit on a topic branch without asking, once both test suites pass?** Yes ("go ahead", 2026-11-14). Never push or merge without asking.
- **3. Delete `inpainting`, `generator-plans` and `ideas-2026-10-23` after the merge?** Yes ("go ahead", 2026-11-14). Done, after `git branch --merged main` listed all three.
