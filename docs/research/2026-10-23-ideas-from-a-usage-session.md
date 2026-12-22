# Ideas from a usage session: findings

Researched 2026-10-23, overnight, from the list in `festure_ideas.md`. **No model was loaded**
(the user's instruction for the night): no CLAP, no EmbeddingGemma, no Stable Audio 3. What
was measured used signal processing only (FFTs, Essentia's key and beat trackers), reading
the library and the index without writing to either. The scripts are in `scripts/` next to
this file. The tempo experiment was run the next day, 2026-10-24, with Stable Audio 3, on the
user's go-ahead.

How sure each finding is:

- **Measured**: run here, on the user's own library, with the numbers given.
- **Verified**: read at the primary source (code or official documentation).
- **Inferred**: concluded from reading code, not run.
- **Not measured**: needs a model to run, so it waits for a go-ahead.

---

## Generated clips that clip

**Found (measured).** 24 of the 36 clips in `data/generating/` peaked at exactly 0 dBFS, one
with 164,841 samples at full scale. Stable Audio 3's own writer (`save_wav` in
`scripts/sa3_mlx.py`) does `np.clip(audio, -1.0, 1.0)` before converting to 16-bit, so any
overshoot of the decoder is cut off flat (verified). Upstream knows the decoder overshoots:
the checkout's latest merge is "bake output limiter into SAME decoders", for the TFLite build
only (verified, `git log`).

**Done.** `sa3_float.py` runs the checkout's script unchanged except for that one function,
which now writes 32-bit float, and `splice.fit` turns a clip that goes past full scale down
as a whole, to 0.3 dB below it. The checkout itself is not touched. Tested with a stand-in
for Stable Audio 3 that returns audio 5 dB over, through the real runner: the kept file
peaks at -0.3 dBFS with no flat tops (measured). The real script loads through the runner
and its writer is swapped (verified, without calling its `main`).

**Measured with the real model, 2026-10-26.** Four variations of the kept clip "Piano hsequence -
harmonic movement, keeping the stutters and resonances 1" with the settings in its comment tag
(medium distance, prompt strength 3, medium model): two went past full scale and were turned
down to exactly -0.30 dBFS, the other two peak at -0.39 and -0.10; none has a sample at full
scale. Of the eleven "Piano hsequence" clips kept before the fix, five have flat-topped
clipping: 258 to 53,096 samples at full scale, in up to 3,029 flat runs.

**Still to hear.** Whether a clip turned down sounds right by ear. A clip turned down is
quieter than its sample by the amount it went over; if that is a nuisance, a gentle limiter
on the peaks only is the alternative.

---

## Can we tell what key a sample is in?

Ground truth: 1,098 indexed files have a key in their name. 700 that are on this Mac were
used: 588 passages (loops, phrases) and 112 single notes (one-shots under 4 s).

**A bug found on the way (fixed).** `labels.py` dropped the mode when it was a word of its
own: "Anarchy Reese F# Minor" was filed as the key F# (major), and "C Major" was not read at
all. 78 indexed names are affected. Fixed in this branch; `audio-embed labels` reads them
again.

**Results (measured).** "Tonic right" is the root note, major or minor aside. "Exact" counts
only files whose name says minor.

| Method | Single notes: pitch class right | Passages: tonic right | Most sure quarter: tonic right | Exact, minor named |
|---|---|---|---|---|
| Own FFT chroma, Krumhansl profile | 70% | 48% | 54% | 35% |
| Essentia `KeyExtractor`, `edma` profile | 73% | 55% | 73% | 42% |
| Essentia, `bgate` | 73% | 52% | 63% | 40% |
| Essentia, `shaath` | 73% | 53% | 69% | 36% |
| Essentia, `temperley` | 69% | 36% | 35% | 20% |

Most wrong answers are a fifth away or the relative major/minor, the usual confusions. The
first version of the FFT chroma used a log scale and got single notes right only 37% of the
time: the noise floor of the many high-frequency bins outweighed the notes.

**In short.** Good enough to *suggest* a key, not to state one. Shown only where the
detector is sure (about three in four right for the top quarter), labelled "estimated",
and never over a key in the file's name. It means nothing for most of the library (foley,
impacts, noise), so it should only be offered for tonal material. Essentia is a large
dependency (47 MB installed; wheels for this Mac exist, measured); the own FFT version is 40 lines of NumPy
and about 10 points worse. Like outlines, an estimate needs the audio, so it would be stored
beside the index, not in `labels` (which `audio-embed labels` rebuilds from names alone).

**Decided, 2026-10-25: built, with Essentia** (`keys.py`, `audio-embed keys`). Before building,
the line for "sure" was measured again (`scripts/key_strength.py`, 766 files with a key in their
name, 287 named as tonal, 149 named as drums, foley or noise; first 30 s at 48 kHz):

| Strength at least | Passages kept | Root note right | Single notes right | Tonal files passing | Drums, foley, noise passing |
|---|---|---|---|---|---|
| (any) | 100% | 50% | 70% | 100% | 100% |
| 0.75 | 73% | 56% | 80% | 61% | 18% |
| 0.8 | 55% | 61% | 84% | 49% | 8% |
| 0.85 | 35% | 65% | 92% | 34% | 4% |
| 0.9 | | | | 12% | 1% |

0.85 was chosen: about 7 in 10 right over passages and notes together, and the few "not tonal"
files that still pass are mostly pitched after all (bowed metal, ambient synth presets). Tried and
dropped as gates: pitch salience (noise scored higher than tonal files), agreement between the
two halves of a file (no better than strength alone, and it halves the files kept), and the
margin between the best and second-best key. At 16 kHz (EmbeddingGemma's rate) the results were
the same (70% right above 0.85), so the indexer estimates from whichever model's samples it has.
A key in the name always wins over an estimate.

**Looked at again, 2026-12-22.** Three things were tried on 1,409 files with a key in their name and
1,289 with a note in it.

- **Notes in names ("Steinway_A#5", "violin_Cs4"): built** (`labels._note`). 3,870 indexed files gain a
  key and none changes. Where one of them already had a sure estimate, the name gave the same root for
  1,363 of 1,444 (94%). A choir's files, where B1 and A2 are voices beside a chord, are left alone.
- **Key profiles learnt from the user's own names: not built** (`scripts/key_learned.py`). Among the
  surest third of loops and phrases the whole key, major or minor included, is right 57% of the time
  against 51% today, but the gain is anywhere from -6 to +19 points depending on the packs it is tested
  on. On sounds under 4 s it was no better where it was sure.
- **Sounds under half a second get no estimate at all**, 192 of the 1,409. The strongest partial below
  400 Hz is their root note 82% of the time, but these are nearly all kicks tuned and named by their
  makers; it was not measured on kicks that are not tuned, and nothing yet tells the two apart.

Only 51% of today's sure estimates have the whole key right on files that state major or minor. A
detector trained by others on far more music is the untried way to do better on loops.

---

## Can Stable Audio 3 follow a tempo?

**Verified.** There is no tempo input. The official prompt guide (`docs/guides/prompting.md`
in the checkout) lists "BPM — Specify tempo, e.g. *120 BPM*" as one of the things to put in
a music or stem prompt, and the README's examples end prompts with "124 BPM". Nothing
published says how closely it follows.

**The measuring tool (measured).** To test adherence, a tempo has to be read off the clips
it makes. Essentia's beat tracker, on 400 of the user's loops with a tempo in the name: 51%
within 4% of the named tempo, 65% counting double, half or triple time as right; median
error 2.5%. Many of those loops are pads and drones with no clear beat, so drum-led clips
will read better.

**Measured, 2026-10-24: the experiment.** 280 clips, read with the same beat tracker
(scripts `tempo_sa3_generate.py`, `tempo_sa3_read.py`, `tempo_sa3_summary.py`). Asked 80, 90,
100, 120, 140 and 160 BPM, and no tempo, by ending the prompt with ", 120 BPM"; seeds 1 to 4
at every tempo, so only the prompt changes between tempos; the medium model and the small
music model. From text: 12 s clips of a drum prompt, a pad prompt and an arpeggio prompt. As
variations: of a 100 BPM drum loop from the library (`SD_DrumLoop_Groove_100.wav`, which the
tracker reads as 99.9 with high confidence), at distance medium (0.6) and far (0.8). A clip
takes about 3.4 s to make, so the whole run took 12 minutes.

| | asked tempo, within 4% | counting half or double time | sample's 100 BPM kept |
|---|---|---|---|
| Drums from text, medium | 16 / 24 | 22 / 24 | |
| Drums from text, music | 20 / 24 | 24 / 24 | |
| Drum loop variation, medium distance (0.6), medium | 4 / 24 | 4 / 24 | 24 / 24 |
| Drum loop variation, medium distance (0.6), music | 8 / 24 | 8 / 24 | 20 / 24 |
| Drum loop variation, far (0.8), medium | 19 / 24 | 23 / 24 | 5 / 24 |
| Drum loop variation, far (0.8), music | 21 / 24 | 24 / 24 | 4 / 24 |
| Arpeggio from text, medium | 7 / 24 | 17 / 24 | |
| Arpeggio from text, music | 6 / 24 | 16 / 24 | |
| Pad from text, either model | 6 / 48 | 13 / 48 | |

- **Drums follow the asked tempo, and exactly.** When a drum clip matched, it was within
  0.2% of the asked tempo for most clips (the tracker's own precision); the misses are
  half or double time, mostly at 80 and 160, where the two are hard to tell apart (and the
  tracker reads either one as 162). Asked for no tempo, every drum clip from text came out
  at 85 BPM (or 170), in both models.
- **A variation takes the sample's tempo at medium distance and the prompt's when far.** At
  0.6, the variations of the 100 BPM loop stayed at 100 whatever the prompt asked; at 0.8
  they moved to the asked tempo (90 → 90, 120 → 120, 140 → 140 nearly every time). Without
  a tempo in the prompt they stayed at 100 at both distances. So "far + a BPM in the prompt"
  re-plays a loop at another tempo; *how much it still sounds like the loop* was not judged
  (that needs listening).
- **Arpeggios follow loosely.** About two in three are at the asked tempo or a simple ratio
  of it (double, half, 3:2), but each tempo tends to come out at one fixed wrong ratio
  across all four seeds (90 asked → 178 read, 160 → 107). The tracker is less sure of
  these (median confidence 2.9 against 3.7 for drums), so part of this may be the tracker.
- **Pads cannot be measured this way.** The tracker's confidence is around 1.5 (it is above
  3.5 for clear drums); the readings are noise.

**In short.** A BPM in the prompt works for drum-led material, from text and as a far
variation of a loop, and lands on the tempo rather than near it. It is unreliable for
tonal rhythmic material and meaningless for pads. It is still worth putting in the prompt
when the user wants a tempo. **Done, 2026-10-26:** a Tempo field in the generate panel adds
", N BPM" to the prompt, and offers the sample's named tempo with a click. Through the panel with
the real model, "a tight funk drum loop, dry kick and snare" from text, seeds 7 to 9, read
90.1, 90.1, 90.1 at 90 and 120.2, 119.7, 119.8 at 120. The 4096-sample step below still
decides whether a clip *loops* at that tempo.

**Inferred: why a loop cannot simply be made "at 120 BPM".** Stable Audio 3 works in steps of
4096 samples (92.9 ms). A 4/4 bar at 120 BPM is 2.000 s, which is 21.5 steps, so a one-bar
loop comes out 1.950 s or 2.043 s long: 2.2% off the tempo, which drifts audibly against a
grid within a few bars. Two ways round it:
1. Make the clip a little longer than needed and cut the loop to the exact bar length
   (the loop's join is already made by `splice.py`, so its length is ours to choose).
2. Time-stretch the finished clip to the exact tempo. This Mac's ffmpeg has `atempo` but not
   the better `rubberband` filter (measured). A 2% stretch is hard to hear on most material.

**Built, 2026-10-26: the first.** A Loop with a tempo is cut to the most whole bars of 4/4, in
powers of two, that fit the passage, and comes out exactly that long: the passage is sent padded
to steps, and the seam and the join are on steps inside it. With the real model, three 2-bar
loops of `SD_DrumLoop_Groove_100.wav` at 100 BPM were 211,680 samples each (4.8000 s), and four
repeats of each read 100.0 BPM; a loop of whole steps would have been 4.92 s, 97.6 BPM.

---

## Reusing a seed

**Verified, from `sa3_mlx.py`.** The seed draws the starting noise, of shape
`(1, 256, T_lat)` where `T_lat` depends only on `--seconds`. So:

- The same seed with another prompt, prompt strength, "avoid", model or distance starts from
  the **same** noise: the clip stays a close relative. For variations, distance sets how much
  of that noise is mixed with the sample (`init * (1 - σ) + noise * σ`), so the same seed at a
  different distance is closely related too.
- The same seed at **another length** draws noise of another shape: a different clip.
- Within a run, clip *n* now gets seed + *n* - 1, so a run with a reused seed is reproducible.

**Done.** "Same seed" on a clip row. Every kept file's comment tag already carried its seed.

---

## Sorting by instrument

**Ground truth (measured, from names and folders):** drums 12,928, bass 4,231, strings 1,844,
synth 1,691, piano 932, vocal 766, organ 434, guitar 244, bell 181, choir 153, cello 92 files.

**Measured, 2026-10-26: CLAP zero-shot.** The audio vectors are already in the index, so only
the text side ("the sound of a cello") needed the model (`scripts/instruments_clap.py`, run on
a copy of the index). Per instrument, the AUC against the files named for it (how often a named
file scores above one that is not; 0.5 is chance), and how many of the top 100 and top 500
files by score are named for it:

| | named files | AUC | top 100 | top 500 |
|---|---|---|---|---|
| organ | 434 | 0.97 | 72% | 51% |
| cello | 91 | 0.96 | 10% | 5% |
| choir | 149 | 0.95 | 15% | 8% |
| strings | 1,844 | 0.94 | 61% | 53% |
| bell | 181 | 0.91 | 29% | 11% |
| piano | 1,021 | 0.85 | 19% | 24% |
| guitar | 270 | 0.83 | 36% | 12% |
| synth | 1,725 | 0.78 | 27% | 19% |
| vocal | 815 | 0.76 | 8% | 9% |
| drums | 12,961 | 0.66 | 66% | 61% |
| bass | 4,231 | 0.61 | 31% | 27% |

- **CLAP ranks organ, cello, choir, strings and bells well** (AUC 0.91 and up): a named file
  nearly always scores above an unnamed one. Piano and guitar are fair.
- **The top of the list is where it is weak for rare instruments.** Of the 100 files that score
  highest for "cello", 10 are named for a cello. Names miss many instruments, so these
  percentages are floors: the other 90 were not listened to, and some will be cellos (or violas
  and basses, which CLAP is unlikely to tell apart).
- **Bass and drums are near chance by AUC**, but for different reasons: "bass" in a name is
  as often a bass drum, a sub or a bass synth as a bass line, and "drums" covers most of the
  library, so a high score in it is common. Their top lists are still mostly right (two thirds
  of the top 100 for drums).
- **Vocals are weak** (AUC 0.76, 8% of the top 100): the library's vocal files are mostly
  chops and processed voices.

**Built, 2026-10-26: an Instrument filter** for piano, strings (cello included), organ, choir and
bells. A file gets an instrument when its name says so, or when CLAP's score passes a threshold
set per instrument (`scripts/instruments_threshold.py`). Two scores were compared: CLAP's own,
and that score less the file's best score among the non-instrument sound categories. The second
was better for piano, strings, choir and bells, the first for organ. A tambourine, shaker or
cowbell description was added to the non-instruments, since bells otherwise took in mostly
tambourines. Thresholds were chosen by reading the names of a random dozen of the unnamed files
each lets in, from the lower half of the scores, where mistakes would be:

| | heard by CLAP | named | in the filter | at the threshold |
|---|---|---|---|---|
| Strings | 621 | 1,922 | 2,043 | Fauré, The Tempest, orchestral MIDI-clip previews; some brass |
| Piano | 374 | 493 | 742 | Steinway samples, piano bounces; a few pads and organ chords |
| Organ | 100 | 434 | 462 | the top hundred only: below it, drones and brass |
| Choir | 169 | 149 | 268 | choir parts (T1, T2, B1, B2), "Kór" textures; some crowd singing |
| Bells | 58 | 181 | 200 | bells, a doorbell, a metal rod; a few organ and brass hits |

Of the 1,021 files whose names said "piano", 528 were orchestral samples named in the
Philharmonia's way, `violin_D4_1_mezzo-piano_con-sord`, where "piano" is how loud the note is
played (440 violin, 72 mandolin, and percussion). `labels.py` now leaves such a dynamic out, which
takes effect with `audio-embed labels`; the piano figures above are with it. With the corrected
names, CLAP's piano AUC is 0.84 and 41% of its top 100 are named for a piano (19% before).

Guitar, synth, vocal, bass and drums were left out: their best-scoring files are too often
something else, and Drums, Voice and Synth are sound categories already.

The earlier verdict stands: an instrument sort or filter from CLAP is good for orchestral and keyboard
instruments, fair for guitar and synth, and poor for bass, drums and vocals. Listening to the
top 20 of a few instruments would show how much the names undercount. A tagger trained on
AudioSet's instrument classes (below) is the next step only if that falls short.

If CLAP is weak on some instruments, the alternative is a tagger trained on AudioSet's
instrument classes (PANNs, EfficientAT, BEATs). That is a new model to index the whole library
with again, so worth it only if CLAP falls short.

---

## Generating from a collection

Stable Audio 3 takes text and one audio file, not an embedding, so an average vector cannot be
handed to it. What the average, the max and the min *can* do is search:

**Done.** A collection's view has "Similar: Typical of it / Like any of its files / Like all of
its files". Typical is the mean of its files' vectors; "any" scores each window by the closest
file of the collection (the max), "all" by the farthest (the min). Its own files are left out.

Ways to then *generate* from a collection, simplest first:

1. **From its most typical file.** The member closest to the collection's mean, used as the
   sample. No new code beyond picking it.
2. **From a prompt the collection suggests.** Score a vocabulary of descriptions (the sound
   categories, the instrument list, mood words) against the collection's mean with CLAP's
   text side, and offer the best few words as the prompt. Needs CLAP's text model at runtime,
   which the server already loads.
3. **From an adapter trained on it.** A collection is exactly the training set the planned
   per-kind LoRA adapters need (see `docs/superpowers/specs/2026-10-08-adapters-design.md`).
   "Train an adapter on this collection" is the strongest form, and the most work.

**Decided, 2026-10-26: the first.** A collection's view has "Generate from its most typical
file", which opens the generate panel on the member nearest the collection's average
(`search.by_typicality`), skipping one that cannot be heard. On the user's collections it picks,
for "Taktar", `MMM_loop_01_04.wav`, and leaves `SYNC_KIT_30__120__Full.wav` as the least typical.

---

## Naming of kept clips

Now: `<sample> - <first 8 words of the prompt> <n>.wav`, or `<sample> - loop <n>.wav` (and
"redone", "longer", "variation") when there was no prompt. A loop *with* a prompt loses the
word "loop". On the page, a clip is "Variation 3", "Loop 2", numbered within the view.

Options, to choose from or mix:

- **Say what was made, always:** `gale - loop - colder 1.wav`.
- **Lead with the kind of sound** (already the folder it lands in): `Wind - gale - colder 1.wav`.
- **Add the seed**, so a name finds its siblings: `gale - colder - s1581158491.wav`.
- **Shorter prompt words** (3 or 4 instead of 8), or the prompt's nouns only.
- **On the page**, name a clip by its prompt instead of "Variation 3".

**Decided, 2026-10-26: fewer prompt words.** A kept name now takes the first 4 words of the
prompt (it took 8), and always the tempo when the prompt names one.

---

## Suggested tags for generated clips

The `tags` table is for hand-made labels only, and the page may write to the index only when
it keeps a clip. So suggestions would be offered *before* keeping, as chips to switch on, and
written with the kept file. Sources for suggestions, no new model needed: the sample's own
tags; the prompt's words that match an existing tag or category; the clip's CLAP sound
category (already worked out to choose its folder).

**Decision needed:** what tags are for in the user's work (a few broad ones, or many
specific), which decides how many to suggest.

---

## Out of scope, noted

- **A synth patch from a sound.** Commercial: Sonic Charge's Synplant 2 ("Genopatch") makes a
  patch for its own synth from a sample. Research calls it sound matching; no open tool makes
  patches for common synths reliably.
- **MIDI instead of audio.** Not generation, but close and local: audio-to-MIDI transcription
  (Spotify's open-source Basic Pitch) could export a MIDI file of a tonal loop, to play with
  another instrument in a DAW.
