"""The local browser interface: a small server that keeps the models loaded.

Bound to 127.0.0.1 only. A request sent under another host name is refused; so is
any request a browser says came from another site, other than opening the page,
and any change whose Origin is not the page's own. Audio is served by file id,
so only indexed files are reachable; a generated clip is served by its clip id, from the clip cache only.
A file whose original has gone online-only is played from its render when the
render drive is connected. The library is never written to, with one exception:
a generated clip the user keeps is added to the folder marked for that (see
generate.py), and that folder is then indexed, the only time the server writes
to the index.
"""

import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from . import audio, classify, duplicates, facets, generate, keys, labels, models, renders, search
from .indexing import LOCATIONS, common_root, embed_file, index_folder, load_embedder, render_files
from .feedback import Feedback
from .hidden import Hidden
from .outlines import Outlines, beside
from .saved import Collections, Moods, clean_name
from .store import Matrix, Store

PAGE = Path(__file__).parent / "web" / "index.html"
# Files a browser cannot play are converted on first play; the oldest copies are dropped past this size.
PREVIEW_CACHE_BYTES = 2 * 1024**3
# Formats served straight from disk (with up to two channels); anything else is converted.
# How often the index is re-read at most while something is writing to it.
RELOAD_EVERY_S = 15
# How hard the user's votes pull a search, relative to the search itself. On the first
# 89 real votes, 2 ranked a held-out liked file above a held-out rejected one in 97% of
# pairs, against 82% with no steering; 1 and 4 were slightly worse.
STEER_WEIGHT = 2.0
# How alike two text searches must be before votes on one start to count toward the other
# (they count for more the closer the searches are). Each model has its own scale: two
# unrelated searches are about 0.26 alike to CLAP and 0.65 to EmbeddingGemma. On the first
# 204 real votes, borrowed votes alone ranked a liked file above a rejected one in 69% of
# pairs for CLAP and 64% for EmbeddingGemma, against 42% and 46% with no votes; added to a
# search's own votes they changed nothing. A model that is not listed borrows nothing.
BORROW_FLOOR = {"clap": 0.6, "gemma": 0.8}
# The duplicate finder shows the sets that would free the most space.
DUPLICATE_SETS_SHOWN = 200
# How many rows the lists of hidden files and of likely songs show at most.
HIDDEN_SHOWN = 300
# How many stored waveform outlines one request may ask for.
OUTLINES_PER_REQUEST = 60
BROWSER_PLAYABLE = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
}


class Library:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        # The loader as it is when the library is made, so that a thread still warming up after a test has ended keeps that test's stand-in and never reaches the real one.
        self._load = load_embedder
        self.cache = db_path.parent / "previews"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.outlines = Outlines(beside(db_path))
        self.renders = renders.beside(db_path)
        self.hidden = Hidden(db_path.parent / "hidden.json")
        self.keys = keys.Keys(keys.beside(db_path))
        self._estimated = (None, 0.0, {})  # (keys.db mtime when read, when, path -> sure estimated key)
        self._matrices: dict[str, Matrix] = {}
        self._loaded_mtime = None
        self._loaded_at = 0.0
        self.categories = classify.load_categories(db_path.parent / "categories.json")
        self._category_vectors = None
        self._instrument_vectors = None  # (instruments, what is not an instrument), from classify.py
        self._facets = {}  # id(matrix) -> (matrix, estimates read, sound category per file, filter index, estimated key per file)
        self._vectors = {}  # id(matrix) -> (matrix, one vector per file, path -> position)
        self._roots = {}  # id(matrix) -> (matrix, the folder all its files share)
        self._duplicates = {}  # id(matrix) -> (matrix, sets of identical files)
        self._left_out = {}  # id(matrix) -> (matrix, version of the hidden list, hidden files, likely songs)
        self._digests = {}  # content hashes, kept across reloads of the index
        self._embedders = {}
        self._text_vectors = {}
        self._lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._preview_lock = threading.Lock()

    def matrices(self) -> dict[str, Matrix]:
        """Every model's vectors, reloaded when the index file changes.

        While an indexing run is writing, the file changes constantly, so reloads
        are spaced out; new files show up within RELOAD_EVERY_S seconds.
        """
        with self._lock:
            mtime = self.db_path.stat().st_mtime
            waited = time.monotonic() - self._loaded_at > RELOAD_EVERY_S
            if mtime != self._loaded_mtime and (waited or not self._matrices):
                store = Store(self.db_path)
                self._matrices = {name: store.load(name) for name in store.models()}
                self._matrices = {n: m for n, m in self._matrices.items() if m.paths}
                self._loaded_mtime = mtime
                self._loaded_at = time.monotonic()
                self._facets, self._vectors, self._duplicates, self._roots, self._left_out = {}, {}, {}, {}, {}
            return self._matrices

    def widest(self) -> tuple[str, Matrix] | None:
        """The model that covers the most files, used for views that are not a search."""
        matrices = self.matrices()
        if not matrices:
            return None
        name = max(matrices, key=lambda n: len(matrices[n].paths))
        return name, matrices[name]

    def root(self, matrix: Matrix) -> str:
        """The folder every file of a matrix is under."""
        cached = self._roots.get(id(matrix))
        if cached is None or cached[0] is not matrix:
            cached = (matrix, common_root(matrix.paths))
            self._roots[id(matrix)] = cached
        return cached[1]

    def vectors(self, matrix: Matrix):
        """(one vector per file, path -> position in the matrix)."""
        cached = self._vectors.get(id(matrix))
        if cached is None or cached[0] is not matrix:
            cached = (matrix, search.file_means(matrix), {p: i for i, p in enumerate(matrix.paths)})
            self._vectors[id(matrix)] = cached
        return cached[1], cached[2]

    def duplicates(self, matrix: Matrix) -> list[tuple[list[int], int]]:
        cached = self._duplicates.get(id(matrix))
        if cached is None or cached[0] is not matrix:
            cached = (matrix, duplicates.groups(matrix.paths, self._digests))
            self._duplicates[id(matrix)] = cached
        return cached[1]

    def left_out(self, matrix: Matrix) -> tuple[np.ndarray, list[int]]:
        """(which files of a matrix are hidden, the positions of the ones that look like songs and are not).

        Worked out again only when the index or the list of hidden files has changed.
        """
        cached = self._left_out.get(id(matrix))
        if cached is None or cached[0] is not matrix or cached[1] != self.hidden.version:
            version = self.hidden.version
            cached = (matrix, version, self.hidden.mask(matrix.paths), self.hidden.suggested(matrix.paths, matrix.durations))
            self._left_out[id(matrix)] = cached
        return cached[2], cached[3]

    def ready(self, name: str) -> bool:
        return name in self._embedders

    def estimated(self) -> dict[str, str]:
        """path -> the sure estimated key of a file (see keys.py), re-read when keys.db changes.

        Like the index, it is re-read at most every RELOAD_EVERY_S while something is writing to it.
        """
        with self._lock:
            mtime = self.keys.path.stat().st_mtime
            read_mtime, read_at, found = self._estimated
            if mtime != read_mtime and (time.monotonic() - read_at > RELOAD_EVERY_S or read_mtime is None):
                self._estimated = (mtime, time.monotonic(), self.keys.sure())
            return self._estimated[2]

    def filters(self, matrix: Matrix):
        """(sound category per file, filter index) for a matrix.

        The sound category comes from CLAP (see classify.py), so it is None for
        files CLAP has not indexed. Every other kind comes from `matrix.labels`,
        but for the key of a file whose name gives none, which is estimated from its audio.
        """
        _, _, sounds, index, _ = self._filtered(matrix)
        return sounds, index

    def guessed(self, matrix: Matrix) -> list[str | None]:
        """The estimated key of each file of a matrix: None for a file whose name gives its key, or with no sure estimate."""
        return self._filtered(matrix)[4]

    def _filtered(self, matrix: Matrix):
        estimated = self.estimated()
        cached = self._facets.get(id(matrix))
        if cached is not None and cached[0] is matrix and cached[1] is estimated:
            return cached
        clap = self.matrices().get(classify.MODEL)
        sound_of, heard_in = {}, {}
        if clap is not None:
            if self._category_vectors is None:
                embedder = self.embedder(classify.MODEL)
                with self._model_lock:
                    # The instrument vectors first: the test above reads the category vectors without the lock.
                    self._instrument_vectors = classify.instrument_vectors(embedder.embed_text)
                    self._category_vectors = embedder.embed_text([d for _, d in self.categories])
            clap_means = search.file_means(clap)
            best = classify.assign(clap_means, self._category_vectors)
            sound_of = {path: self.categories[b][0] for path, b in zip(clap.paths, best)}
            heard_in = dict(zip(clap.paths, classify.heard_instruments(clap_means, *self._instrument_vectors)))
        sounds = [sound_of.get(path) for path in matrix.paths]
        extra = getattr(matrix, "labels", None) or [{}] * len(matrix.paths)
        per_file = []
        for path, sound, labels in zip(matrix.paths, sounds, extra):
            # An instrument a name gives counts whatever CLAP hears.
            played = sorted(set(heard_in.get(path, [])) | set(classify.named_instruments(labels.get("category", []))))
            per_file.append({**labels, **({"sound": [sound]} if sound else {}), **({"instrument": played} if played else {})})
        guessed = []
        for path, labels in zip(matrix.paths, per_file):
            if "bpm" in labels:
                labels["bpm"] = sorted({r for r in map(facets.tempo_range, labels["bpm"]) if r})
            # A key in the name always wins over one heard in the audio.
            if "key" in labels:
                labels["key"] = sorted({keys.spelled(k) for k in labels["key"]})
                guessed.append(None)
            else:
                guessed.append(estimated.get(path))
                if guessed[-1]:
                    labels["key"] = [guessed[-1]]
        cached = (matrix, estimated, sounds, facets.build(per_file), guessed)
        self._facets[id(matrix)] = cached
        return cached

    def sound_for(self, sample: str | None, clip: Path) -> str | None:
        """The sound category a generated clip is filed under: that of the library file it was made from.

        A clip made from text alone, or from a file CLAP has not indexed, is heard by CLAP itself.
        None when CLAP has indexed nothing or the clip is silent.
        """
        clap = self.matrices().get(classify.MODEL)
        if clap is None:
            return None
        sounds, _ = self.filters(clap)
        if sample in clap.paths:
            return sounds[clap.paths.index(sample)]
        embedder = self.embedder(classify.MODEL)
        with self._model_lock:
            vecs = embed_file(embedder, clip)[2]
        if not len(vecs):
            return None
        return self.categories[classify.assign(search.unit_mean(vecs)[None], self._category_vectors)[0]][0]

    def embedder(self, name: str):
        with self._model_lock:
            if name not in self._embedders:
                self._embedders[name] = self._load(name)
            return self._embedders[name]

    def text_vector(self, model: str, text: str):
        key = (model, text)
        if key not in self._text_vectors:
            embedder = self.embedder(model)
            with self._model_lock:
                self._text_vectors[key] = embedder.embed_text([text])[0]
        return self._text_vectors[key]

    def path_of(self, file_id: int) -> Path | None:
        for matrix in self.matrices().values():
            if file_id in matrix.ids:
                return Path(matrix.paths[matrix.ids.index(file_id)])
        return None

    def id_of(self, path: str) -> int | None:
        """The file id of an indexed path, from the first model that has it."""
        for matrix in self.matrices().values():
            _, where = self.vectors(matrix)
            if path in where:
                return matrix.ids[where[path]]
        return None

    def entry(self, file_id: int) -> tuple[str, Matrix, int] | None:
        """(model, matrix, position) of an indexed file, from the first model that has it."""
        for name, matrix in self.matrices().items():
            if file_id in matrix.ids:
                return name, matrix, matrix.ids.index(file_id)
        return None

    def take_in(self, folder: Path) -> None:
        """Index and label what is new in one folder, as `audio-embed index` would, and show it at once.

        Used after a generated clip has been kept: the one time the server writes to the index.
        """
        store = Store(self.db_path)
        for name in self.matrices():
            embedder = self.embedder(name)
            with self._model_lock:
                index_folder(store, embedder, folder)
        paths = [p for p in store.paths() if Path(p).is_relative_to(folder)]
        locations = labels.load_locations(self.db_path.parent / LOCATIONS)
        earlier = store.labels()
        store.set_labels({p: labels.read(Path(p), locations, earlier.get(p, set())) for p in paths})
        if self.renders.root is not None:
            render_files(self.renders, paths)
        with self._lock:
            self._loaded_at = 0.0  # the next request re-reads the index instead of waiting its turn

    def heard_from(self, path: Path) -> tuple[str, Path | None]:
        """Where a file can be listened to: ("original", path), ("render", its copy) or ("none", None)."""
        if audio.is_local(path):
            return "original", path
        copy = self.renders.copy_of(str(path))
        return ("render", copy) if copy else ("none", None)

    def cached(self, file_id: int, path: Path, suffix: str) -> Path:
        # Recreated on demand, so deleting the folder to free space is safe while running.
        self.cache.mkdir(parents=True, exist_ok=True)
        stat = path.stat()
        return self.cache / f"{file_id}-{stat.st_size}-{int(stat.st_mtime)}{suffix}"

    def preview(self, file_id: int, path: Path) -> Path:
        out = self.cached(file_id, path, ".m4a")
        with self._preview_lock:
            if out.exists():
                os.utime(out)
                return out
            partial = out.with_suffix(".partial")
            audio.write_preview(path, partial)
            partial.rename(out)
            self._trim_previews()
        return out

    def _trim_previews(self) -> None:
        files = sorted(self.cache.glob("*.m4a"), key=lambda p: p.stat().st_mtime, reverse=True)
        total = 0
        for f in files:
            total += f.stat().st_size
            if total > PREVIEW_CACHE_BYTES:
                f.unlink()

    def peaks(self, path: Path, build: bool = True) -> list[float] | None:
        """A file's waveform outline. Normally stored already; built and stored here if not.

        With `build` off, a missing outline gives None instead of reading the audio.
        An online-only file has no audio to read: it gets the outline stored while it was here.
        """
        if not audio.is_local(path):
            return self.outlines.latest(str(path))
        stat = path.stat()
        levels = self.outlines.get(str(path), stat.st_size, stat.st_mtime)
        if levels is None and build:
            made = audio.outline(audio.decode(path, 8000))
            self.outlines.put(str(path), stat.st_size, stat.st_mtime, made)
            levels = (made / 255).round(3).tolist()
        return levels


def hits_json(
    matrix: Matrix, model: str, hits: list[search.Hit], vote=lambda path: 0, sounds=None, root=None,
    heard=lambda path: "original", estimated=None,
) -> list[dict]:
    """`vote` gives the saved thumbs up (1) or down (-1) for a path under the current search.

    `sounds` is the sound category of each file of the matrix, when known. `root` is the
    folder all of the matrix's files share; pass it when known, since finding it reads every path.
    `heard` says what a path plays from: "original", "render", or "none" when it cannot be played.
    `estimated` is the estimated key of each file of the matrix, where it has one (Library.guessed).
    """
    root = root or common_root(matrix.paths)
    out = []
    for hit in hits:
        folder = os.path.relpath(os.path.dirname(hit.path), root)
        out.append({
            "id": matrix.ids[hit.index],
            "name": Path(hit.path).stem,
            "folder": "" if folder == "." else folder,
            # The two nearest folder names: enough to place a file when the library root is far up.
            "near": "/".join(Path(hit.path).parent.parts[-2:]),
            "score": round(hit.score, 3),
            "start": hit.start_s,
            "duration": matrix.durations[hit.index],
            "window": models.EMBEDDERS[model].window_s,
            "tags": hit.tags,
            "sound": sounds[hit.index] if sounds else None,
            "estimated_key": estimated[hit.index] if estimated else None,
            "vote": vote(hit.path),
            "audio": heard(hit.path),
        })
    return out


def counted_votes(feedback: Feedback, asked: dict, vector, vector_of, floor: float | None) -> list[tuple[str, int, float]]:
    """Every vote that bears on a search, as (file path, 1 or -1, how much it counts).

    The search's own votes count fully. For a text search, the votes on other text
    searches count by how alike the two searches are (see `search.closeness`), so a
    new wording starts from what was learnt on similar ones. `vector_of` gives the
    query vector of a search text. With no `floor`, nothing is borrowed.
    """
    counted = [(path, verdict, 1.0) for path, verdict in feedback.votes(asked).items()]
    if asked["kind"] != "text" or floor is None:
        return counted
    others = {text: votes for text, votes in feedback.by_text().items() if text != asked["text"]}
    if not others:
        return counted
    counts = search.closeness(vector, np.stack([vector_of(text) for text in others]), floor)
    for votes, count in zip(others.values(), counts):
        if count > 0:
            counted += [(path, verdict, float(count)) for path, verdict in votes.items()]
    return counted


def error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


# The only names the page is opened under (any port). A request under another name is
# refused, which stops a foreign site from reaching this server by pointing its own name at 127.0.0.1.
LOCAL_HOSTS = ("127.0.0.1", "localhost")


def foreign(origin: str | None, host: str) -> bool:
    """Whether a request came from another site: it names an origin that is not the host it was sent to."""
    return origin is not None and origin != f"http://{host}"


def elsewhere(site: str | None) -> bool:
    """Whether the browser says a request came from another site. A sender that does not say
    (a script, an older browser) passes."""
    return site is not None and site not in ("same-origin", "none")


class OwnPageOnly:
    """Refuses what another site sent. A change (anything but GET or HEAD) is refused when its Origin
    is not the page's own; any request a browser says came from another site is refused too, except
    opening the page itself from a link. A script on this Mac sends none of these headers and passes."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            method, path = scope["method"], scope["path"]
            opening = (
                method == "GET" and path == "/"
                and headers.get("sec-fetch-mode") == "navigate" and headers.get("sec-fetch-dest") == "document"
            )
            changing_from_afar = method not in ("GET", "HEAD") and foreign(headers.get("origin"), headers.get("host", ""))
            if changing_from_afar or (elsewhere(headers.get("sec-fetch-site")) and not opening):
                answer = error("This page can only be used from the address it was opened at.", 403)
                return await answer(scope, receive, send)
        await self.app(scope, receive, send)


def create_app(db_path: Path) -> Starlette:
    library = Library(db_path)
    feedback = Feedback(db_path.parent / "feedback.jsonl")
    collections = Collections(db_path.parent / "collections")
    moods = Moods(db_path.parent / "moods.json")
    generator = generate.beside(db_path)
    hidden = library.hidden

    def matrix_for(request):
        return library.matrices().get(request.query_params.get("model", ""))

    def heard(path: str) -> str:
        return library.heard_from(Path(path))[0]

    def limit(request) -> int:
        return max(1, min(100, int(request.query_params.get("k", 20))))

    def narrowed(request, matrix):
        """The sound categories of a matrix's files, and which files pass the request's filters.

        Filters: `min` and `max` length in seconds, and any number of `f=kind:value`
        (a file must match one value of every kind that is given). A hidden file never passes.
        """
        sounds, index = library.filters(matrix)
        params = request.query_params
        keep = ~library.left_out(matrix)[0]
        if "min" in params or "max" in params:
            lengths = np.array(matrix.durations)
            keep &= (lengths >= float(params.get("min", 0))) & (lengths < float(params.get("max", "inf")))
        picks: dict[str, set[str]] = {}
        for item in params.getlist("f"):
            kind, _, value = item.partition(":")
            picks.setdefault(kind, set()).add(value)
        if picks:
            keep &= facets.mask(index, len(matrix.paths), picks)
        return sounds, keep

    def steered(request, matrix, model, vector, asked, keep):
        """With `steer` in the request, bend the search by the user's votes.

        The query moves toward the files they liked and away from the ones they
        rejected, on this search and (counting for less) on similar ones. The
        files rejected for this very search are left out.
        """
        if "steer" not in request.query_params:
            return vector, keep
        means, where = library.vectors(matrix)
        votes = counted_votes(
            feedback, asked, vector, lambda text: library.text_vector(model, text), BORROW_FLOOR.get(model)
        )
        votes = [(where[path], verdict, count) for path, verdict, count in votes if path in where]
        if not votes:
            return vector, keep
        liked = np.array([i for i, verdict, _ in votes if verdict == 1], dtype=int)
        rejected = np.array([i for i, verdict, _ in votes if verdict == -1], dtype=int)
        liked_counts = np.array([count for _, verdict, count in votes if verdict == 1])
        rejected_counts = np.array([count for _, verdict, count in votes if verdict == -1])
        keep = keep.copy()
        own = feedback.votes(asked)
        keep[np.array([where[p] for p, verdict in own.items() if verdict == -1 and p in where], dtype=int)] = False
        steered = search.steer(vector, means[liked], means[rejected], STEER_WEIGHT, liked_counts, rejected_counts)
        return steered, keep

    def listed(matrix, model, positions):
        """Result rows for files picked by position rather than by a search."""
        sounds, _ = library.filters(matrix)
        hits = [search.Hit(matrix.paths[i], 0.0, 0.0, i, matrix.tags[i]) for i in positions]
        return hits_json(matrix, model, hits, sounds=sounds, root=library.root(matrix), heard=heard, estimated=library.guessed(matrix))

    def page(request):
        return FileResponse(PAGE, headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"})

    def library_info(request):
        matrices = library.matrices()
        every_path = [p for m in matrices.values() for p in m.paths]
        # Filters are offered from the model that covers the most files, once CLAP has loaded.
        widest = max(matrices.values(), key=lambda m: len(m.paths), default=None)
        offered = None
        if widest is not None and (classify.MODEL not in matrices or library.ready(classify.MODEL)):
            offered = facets.summary(library.filters(widest)[1])
        return JSONResponse({
            "filters": offered,
            "root": common_root(every_path) if every_path else "",
            "files": len(set(every_path)),
            "hidden": hidden_counts(),
            "renders": {
                "folder": str(library.renders.root) if library.renders.root else None,
                "connected": library.renders.connected(),
            },
            "models": [
                {"name": name, "label": models.EMBEDDERS[name].label, "files": len(m.paths)}
                for name, m in matrices.items()
            ],
            # Offered on the page once a Stable Audio 3 folder has been chosen.
            "generator": generator.sa3 is not None,
        })

    def text_search(request):
        matrix = matrix_for(request)
        query = request.query_params.get("q", "").strip()
        if matrix is None or not query:
            return error("Pick a model and type a description.", 400)
        model = request.query_params["model"]
        vector = library.text_vector(model, query)
        asked = {"kind": "text", "text": query}
        sounds, keep = narrowed(request, matrix)
        vector, keep = steered(request, matrix, model, vector, asked, keep)
        hits = search.rank(matrix, vector, limit(request), keep=keep)
        return JSONResponse(
            hits_json(matrix, model, hits, lambda p: feedback.verdict(asked, p), sounds, library.root(matrix), heard,
                      library.guessed(matrix))
        )

    def similar(request):
        matrix = matrix_for(request)
        if matrix is None:
            return error("Unknown model.", 400)
        if "collection" in request.query_params:
            return like_collection(request, matrix)
        path = library.path_of(int(request.query_params.get("id", -1)))
        vector = search.file_vector(matrix, str(path)) if path else None
        if vector is None:
            return JSONResponse([])
        model = request.query_params["model"]
        asked = {"kind": "like", "path": str(path)}
        sounds, keep = narrowed(request, matrix)
        vector, keep = steered(request, matrix, model, vector, asked, keep)
        hits = search.rank(matrix, vector, limit(request), exclude=str(path), keep=keep)
        return JSONResponse(
            hits_json(matrix, model, hits, lambda p: feedback.verdict(asked, p), sounds, library.root(matrix), heard,
                      library.guessed(matrix))
        )

    def like_collection(request, matrix):
        """Files that sound like a collection: typical of it, like any one of its files, or like all of them (`how`).

        The collection's own files are left out. Not steered by votes: votes are cast on a text or a file.
        """
        name, how = clean_name(request.query_params["collection"]), request.query_params.get("how", "typical")
        if name is None or how not in ("typical", "any", "all"):
            return error("Name a collection, and how to blend it: typical, any or all.", 400)
        means, where = library.vectors(matrix)
        paths = [path for path in collections.paths(name) if path in where]
        if not paths:
            return JSONResponse([])
        query, every = search.blend(means[[where[path] for path in paths]], how)
        sounds, keep = narrowed(request, matrix)
        hits = search.rank(matrix, query, limit(request), exclude=set(paths), keep=keep, every=every)
        return JSONResponse(hits_json(matrix, request.query_params["model"], hits, sounds=sounds, root=library.root(matrix), heard=heard,
                                      estimated=library.guessed(matrix)))

    async def vote(request):
        """Save a thumbs up (1), thumbs down (-1) or cleared vote (0) on one result of one search."""
        body = await request.json()
        asked, verdict = body.get("query") or {}, body.get("verdict")
        path = library.path_of(int(body.get("id", -1)))
        if path is None or verdict not in (-1, 0, 1):
            return error("That vote could not be saved.", 400)
        if asked.get("kind") == "text" and str(asked.get("text", "")).strip():
            asked = {"kind": "text", "text": asked["text"].strip()}
        else:
            seed = library.path_of(int(asked.get("id", -1))) if asked.get("kind") == "like" else None
            if seed is None:
                return error("That vote could not be saved.", 400)
            asked = {"kind": "like", "path": str(seed)}
        shown = {k: body[k] for k in ("model", "rank", "score", "start_s", "window_s") if k in body}
        feedback.record(asked, str(path), verdict, **shown)
        return JSONResponse({"vote": verdict})

    def collection_list(request):
        return JSONResponse([{"name": name, "count": count} for name, count in collections.names()])

    def collection_members(request):
        """Which collections every indexed file is in, as {file id: [collection names]}."""
        members: dict[int, list[str]] = {}
        for name, _ in collections.names():
            for path in collections.paths(name):
                file_id = library.id_of(path)
                if file_id is not None:
                    members.setdefault(file_id, []).append(name)
        return JSONResponse({str(file_id): names for file_id, names in members.items()})

    def collection_files(request):
        name = clean_name(request.path_params["name"])
        widest = library.widest()
        if name is None or widest is None:
            return error("No such collection.", 404)
        model, matrix = widest
        means, where = library.vectors(matrix)
        paths = collections.paths(name)
        positions = [where[path] for path in paths if path in where]
        hits = listed(matrix, model, positions)
        # The file to generate from for the collection as a whole: the one nearest its average that can be heard.
        typical = next((hits[i]["id"] for i in search.by_typicality(means[positions]) if hits[i]["audio"] != "none"),
                       None) if positions else None
        return JSONResponse({
            "hits": hits,
            "missing": len(paths) - len(positions),
            "folder": str(collections.folder(name)),
            "typical": typical,
        })

    async def collection_change(request):
        """Put a file in a collection ({"id": ..., "keep": true}) or take it out (false)."""
        body = await request.json()
        name = clean_name(request.path_params["name"])
        path = library.path_of(int(body.get("id", -1)))
        if name is None:
            return error("A collection name cannot be empty, start with a dot, or contain / : or \\.", 400)
        if path is None:
            return error("That file is not in the index.", 400)
        if body.get("keep"):
            collections.add(name, path)
        else:
            collections.remove(name, path)
        return JSONResponse({"count": len(collections.paths(name))})

    def collection_reveal(request):
        name = clean_name(request.path_params["name"])
        if name is None or not collections.folder(name).is_dir():
            return error("That collection has no folder yet. Keep a file in it first.", 404)
        subprocess.run(["open", str(collections.folder(name))], check=False)
        return JSONResponse({"revealed": str(collections.folder(name))})

    def duplicate_files(request):
        """Sets of byte-identical files, the ones wasting the most space first."""
        widest = library.widest()
        if widest is None:
            return JSONResponse({"sets": [], "set_count": 0, "spare_bytes": 0})
        model, matrix = widest
        found = library.duplicates(matrix)
        return JSONResponse({
            "sets": [
                {"bytes_each": size, "hits": listed(matrix, model, positions)}
                for positions, size in found[:DUPLICATE_SETS_SHOWN]
            ],
            "set_count": len(found),
            "spare_files": sum(len(positions) - 1 for positions, _ in found),
            "spare_bytes": sum(size * (len(positions) - 1) for positions, size in found),
        })

    async def duplicates_trash(request):
        """Move chosen copies of identical files to the Trash ({"ids": [...]}), keeping at least one of every set.

        Each is read again first and must still be identical to a copy that stays (see `duplicates.removable`).
        Shortcuts to a copy that went now point at the one that stayed, and it leaves the index.
        """
        body = await request.json()
        widest = library.widest()
        if widest is None:
            return error("The index is empty.", 400)
        _, matrix = widest
        try:
            asked = {int(i) for i in body.get("ids") or []}
        except (TypeError, ValueError):
            return error("Pick files by their ids.", 400)
        by_path = {str(library.path_of(i)): i for i in asked if library.path_of(i) is not None}
        found = library.duplicates(matrix)
        sets = [[matrix.paths[i] for i in positions] for positions, _ in found]
        size_of = {matrix.paths[i]: size for positions, size in found for i in positions}
        ok, refused = duplicates.removable(sets, set(by_path))
        gone = duplicates.trash(list(ok))
        refused.update({path: "The Trash would not take it." for path in ok if path not in gone})
        for path in gone:
            collections.repoint(path, ok[path])
        if gone:
            store = Store(db_path)
            for model in library.matrices():
                store.remove(model, gone)
            with library._lock:
                library._loaded_at = 0.0  # the next request re-reads the index instead of waiting its turn
        return JSONResponse({
            "trashed": [by_path[path] for path in gone],
            "freed": sum(size_of.get(path, 0) for path in gone),
            "refused": [{"id": by_path[path], "why": why} for path, why in refused.items()],
        })

    def hidden_counts() -> dict:
        """How many indexed files are hidden, and how many more look like songs."""
        widest = library.widest()
        if widest is None:
            return {"files": 0, "songs": 0}
        mask, songs = library.left_out(widest[1])
        return {"files": int(mask.sum()), "songs": len(songs)}

    def hidden_files(request):
        """What is hidden: the folders, and the files that were hidden one by one."""
        widest = library.widest()
        if widest is None:
            return JSONResponse({"folders": [], "hits": [], "more": 0, "counts": hidden_counts()})
        model, matrix = widest
        under: dict[str, int] = {}
        single = []
        for i in np.flatnonzero(library.left_out(matrix)[0]):
            folder = hidden.folder_of(matrix.paths[i])
            if folder is None:
                single.append(int(i))
            else:
                under[folder] = under.get(folder, 0) + 1
        return JSONResponse({
            "folders": [{"folder": f, "name": Path(f).name, "files": under.get(f, 0)} for f in hidden.folders()],
            "hits": listed(matrix, model, single[:HIDDEN_SHOWN]),
            "more": max(0, len(single) - HIDDEN_SHOWN),
            "counts": hidden_counts(),
        })

    async def hidden_change(request):
        """Hide a file ({"id": ..., "hide": true}) or the folder it is in (with "folder": true),
        show a file again ("hide": false), or show a hidden folder again ({"show_folder": its path}).

        A folder is only ever hidden as the folder of an indexed file, and showing one again
        only takes it off the list, so no path from the page is acted on.
        """
        body = await request.json()
        if "show_folder" in body:
            hidden.show_folder(str(body["show_folder"]))
            return JSONResponse({"counts": hidden_counts()})
        path = library.path_of(int(body.get("id", -1)))
        if path is None:
            return error("That file is not in the index.", 400)
        if not body.get("hide"):
            hidden.show(str(path))
        elif body.get("folder"):
            hidden.hide_folder(str(path.parent))
        else:
            hidden.hide(str(path))
        widest = library.widest()
        beside = labels.nfc(str(path.parent)) + "/"
        return JSONResponse({
            "counts": hidden_counts(),
            # The folder the file is in, so the page can offer to hide all of it.
            "folder": {
                "folder": str(path.parent),
                "name": path.parent.name,
                "files": sum(labels.nfc(p).startswith(beside) for p in widest[1].paths) if widest else 0,
            },
        })

    def song_files(request):
        """The files whose names and lengths say they are songs, for the user to hide or clear."""
        widest = library.widest()
        if widest is None:
            return JSONResponse({"hits": [], "more": 0, "counts": hidden_counts()})
        model, matrix = widest
        songs = library.left_out(matrix)[1]
        return JSONResponse({
            "hits": listed(matrix, model, songs[:HIDDEN_SHOWN]),
            "more": max(0, len(songs) - HIDDEN_SHOWN),
            "counts": hidden_counts(),
        })

    async def song_change(request):
        """Hide every likely song ({"hide_all": true}), or say that one file is not a song ({"id": ...})."""
        body = await request.json()
        widest = library.widest()
        if body.get("hide_all"):
            if widest is not None:
                hidden.hide_all([widest[1].paths[i] for i in library.left_out(widest[1])[1]])
            return JSONResponse({"counts": hidden_counts()})
        path = library.path_of(int(body.get("id", -1)))
        if path is None:
            return error("That file is not in the index.", 400)
        hidden.not_a_song(str(path))
        return JSONResponse({"counts": hidden_counts()})

    def mood_list(request):
        return JSONResponse(moods.all())

    async def mood_save(request):
        body = await request.json()
        name, description = clean_name(body.get("name", "")), " ".join(str(body.get("description", "")).split())
        if name is None or not description:
            return error("A mood needs a short name and a description.", 400)
        moods.save(name, description)
        return JSONResponse(moods.all())

    def mood_remove(request):
        moods.remove(request.path_params["name"])
        return JSONResponse(moods.all())

    def located(request):
        file_id = int(request.path_params["file_id"])
        path = library.path_of(file_id)
        return file_id, path if path and path.is_file() else None

    def peaks(request):
        file_id, path = located(request)
        if path is None:
            return error("That file is no longer on disk.", 404)
        try:
            levels = library.peaks(path)
        except RuntimeError as e:
            return error(str(e), 500)
        if levels is None:
            return error("That file is online-only and no waveform was stored for it.", 404)
        return JSONResponse(levels)

    def stored_peaks(request):
        """The stored outlines of several files at once, as {id: levels}.

        Files without a stored outline are left out; the page then asks for those one by one.
        """
        out = {}
        for item in request.query_params.get("ids", "").split(",")[:OUTLINES_PER_REQUEST]:
            path = library.path_of(int(item)) if item.isdigit() else None
            if path is not None and path.is_file():
                levels = library.peaks(path, build=False)
                if levels is not None:
                    out[item] = levels
        return JSONResponse(out)

    def listen(request):
        """The original file when a browser can play it, otherwise a converted copy.

        The page asks again with ?converted=1 if the browser rejects the original.
        """
        file_id, path = located(request)
        if path is None:
            return error("That file is no longer on disk.", 404)
        source, file = library.heard_from(path)
        if source == "none":
            return error("The original is online-only and its render is not within reach.", 404)
        try:
            # A render is either the AAC copy or, where that would be larger, the original's own bytes.
            media_type = BROWSER_PLAYABLE.get(file.suffix.lower())
            direct = (
                "converted" not in request.query_params
                and media_type is not None
                and audio.channel_count(file) <= 2
            )
            if direct:
                return FileResponse(file, media_type=media_type)
            if source == "original" and file.suffix.lower() != renders.AAC:
                # The AAC render is the same conversion a preview is, so one that is current saves making it.
                stat = file.stat()
                copy = library.renders.copy_of(str(file), (stat.st_size, stat.st_mtime))
                if copy is not None and copy.suffix == renders.AAC:
                    return FileResponse(copy, media_type="audio/mp4")
            return FileResponse(library.preview(file_id, file), media_type="audio/mp4")
        except RuntimeError as e:
            return error(str(e), 500)

    def reveal(request):
        _, path = located(request)
        if path is None:
            return error("That file is no longer on disk.", 404)
        subprocess.run(["open", "-R", str(path)], check=False)
        return JSONResponse({"revealed": str(path)})

    def clip_json(story: dict) -> dict:
        make = story.get("make", "variations")
        # Only a variation of a sample or of a clip is near or far from something.
        varied = make == "variations" and (story["key"] != generate.FROM_TEXT or story.get("parent"))
        return {
            "id": story["clip"], "n": story["n"], "seconds": story.get("length", story["seconds"]),
            "prompt": story["prompt"], "make": make, "distance": story["distance"] if varied else None,
            "kept": Path(story["kept"]).name if story.get("kept") else None,
            # The kept copy as a library file, once it is indexed, so the page can treat it as one.
            "file": library.id_of(story["kept"]) if story.get("kept") else None,
            "seed": story.get("seed"),
        }

    def generated_from(request):
        """What a generate view shows: the file (none with ?text), the clips made so far, and what is ready."""
        source, key, tempo = None, generate.FROM_TEXT, None
        if "text" not in request.query_params:
            found = library.entry(int(request.query_params.get("from", -1)))
            if found is None:
                return error("That file is not in the index.", 404)
            model, matrix, position = found
            source, key = listed(matrix, model, [position])[0], matrix.paths[position]
            named = (getattr(matrix, "labels", None) or [{}] * len(matrix.paths))[position].get("bpm")
            tempo = float(named[0]) if named else None
        ready = generator.models()
        # A clip of this view that the panel should work from in place of the file.
        working_from, asked = None, request.query_params.get("clip")
        if asked:
            story = generator.story(asked)
            working_from = clip_json(story) if story is not None and story["key"] == key else None
        return JSONResponse({
            "source": source,
            "clips": [clip_json(story) for story in generator.clips_from(key)],
            "models": ready,
            "problem": None if ready else generator.problem("medium"),
            "keeps_in": str(generator.keep_root) if generator.keep_root else None,
            "longest": generate.LONGEST_ASKED_S,
            # The tempo the sample's name or tags give, for the panel to offer.
            "tempo": tempo,
            "working_from": working_from,
            "gone": bool(asked) and working_from is None,
        })

    async def generate_start(request):
        """Start making clips: {"id", "start", "prompt", "avoid", "distance", "count", "make", ...}.

        With "clip" they are made from that clip in the cache; with neither "id" nor "clip", from the prompt alone.
        """
        body = await request.json()
        clip_id = body.get("clip")
        from_text = body.get("id") is None and not clip_id
        try:
            found = None if from_text or clip_id else library.entry(int(body["id"]))
            start = float(body.get("start") or 0)
            ask = generate.ask_from(body)
        except (TypeError, ValueError) as e:
            return error(str(e), 400)
        if found is None and not from_text and not clip_id:
            return error("That file is not in the index.", 400)
        why = generator.problem(ask.model)
        if why:
            return error(why, 409)
        try:
            if clip_id:
                run = generator.start_from_clip(str(clip_id), ask, start)
            elif from_text:
                run = generator.start_from_text(ask)
            else:
                _, matrix, position = found
                path = Path(matrix.paths[position])
                _, source = library.heard_from(path)
                if source is None:
                    return error("The original is online-only and its render is not within reach, so there is nothing to generate from.", 409)
                run = generator.start(source, str(path), path.stem, matrix.durations[position], start, ask)
        except ValueError as e:
            return error(str(e), 400)
        # The prompt as it was sent, with the tempo in it, for the clips' rows.
        return JSONResponse({"run": run, "prompt": ask.prompt})

    def generate_progress(request):
        progress = generator.progress(request.path_params["run"])
        if progress is None:
            return error("That run is not known. The server may have been restarted.", 404)
        return JSONResponse(progress)

    def generate_stop(request):
        """Stop a run: the clip being made is abandoned and no more are started."""
        if not generator.stop(request.path_params["run"]):
            return error("That run is not known. The server may have been restarted.", 404)
        return JSONResponse({"stopping": True})

    def generated_listen(request):
        clip = generator.clip(request.path_params["clip"])
        if clip is None:
            return error("That clip is no longer in the cache.", 404)
        return FileResponse(clip, media_type="audio/wav")

    def generated_peaks(request):
        clip = generator.clip(request.path_params["clip"])
        if clip is None:
            return error("That clip is no longer in the cache.", 404)
        return JSONResponse(audio.peaks(clip))

    async def generated_keep(request):
        """Copy a clip into the kept folder, under its kind of sound, then index that folder so the clip can be searched.

        With {"trim": [start, end]} only that stretch of the clip is kept.
        """
        clip_id = request.path_params["clip"]
        body = await request.json() if await request.body() else {}
        try:
            trim = None if not body.get("trim") else (float(body["trim"][0]), float(body["trim"][1]))
        except (TypeError, ValueError, IndexError):
            return error("The stretch to keep must be two times in seconds.", 400)
        clip, story = generator.clip(clip_id), generator.story(clip_id)
        sound = None
        if clip is not None and story is not None and not story.get("kept"):
            try:
                sound = library.sound_for(None if story["key"] == generate.FROM_TEXT else story["key"], clip)
            except Exception:  # a clip whose kind cannot be told is kept in the top of the folder
                pass
        try:
            kept = generator.keep(clip_id, into=sound, trim=trim)
        except ValueError as e:
            return error(str(e), 400)
        except RuntimeError as e:
            return error(str(e), 409)
        hit, why = None, None
        try:
            library.take_in(generator.keep_root)
            for model, matrix in library.matrices().items():
                if str(kept) in matrix.paths:
                    hit = listed(matrix, model, [matrix.paths.index(str(kept))])[0]
                    break
        except Exception as e:  # the clip is safely kept either way; say that indexing is still owed
            why = str(e)[:200]
        return JSONResponse({"kept": kept.name, "folder": str(kept.parent), "hit": hit, "not_indexed": why})

    def warm_up():
        for name in library.matrices():
            library.embedder(name)
        for matrix in library.matrices().values():
            library.filters(matrix)

    threading.Thread(target=warm_up, daemon=True).start()

    return Starlette(middleware=[
        Middleware(TrustedHostMiddleware, allowed_hosts=list(LOCAL_HOSTS)),
        Middleware(OwnPageOnly),
    ], routes=[
        Route("/", page),
        Route("/api/library", library_info),
        Route("/api/search", text_search),
        Route("/api/similar", similar),
        Route("/api/peaks/{file_id:int}", peaks),
        Route("/api/outlines", stored_peaks),
        Route("/audio/{file_id:int}", listen),
        Route("/api/reveal/{file_id:int}", reveal, methods=["POST"]),
        Route("/api/feedback", vote, methods=["POST"]),
        Route("/api/collections", collection_list),
        Route("/api/memberships", collection_members),
        Route("/api/collections/{name}", collection_files),
        Route("/api/collections/{name}", collection_change, methods=["POST"]),
        Route("/api/collections/{name}/reveal", collection_reveal, methods=["POST"]),
        Route("/api/duplicates", duplicate_files),
        Route("/api/duplicates/trash", duplicates_trash, methods=["POST"]),
        Route("/api/hidden", hidden_files),
        Route("/api/hidden", hidden_change, methods=["POST"]),
        Route("/api/songs", song_files),
        Route("/api/songs", song_change, methods=["POST"]),
        Route("/api/moods", mood_list),
        Route("/api/moods", mood_save, methods=["POST"]),
        Route("/api/moods/{name}", mood_remove, methods=["DELETE"]),
        Route("/api/generate", generate_start, methods=["POST"]),
        Route("/api/generate/{run}", generate_progress),
        Route("/api/generate/{run}/stop", generate_stop, methods=["POST"]),
        Route("/api/generated", generated_from),
        Route("/api/generated/{clip}/peaks", generated_peaks),
        Route("/api/generated/{clip}/keep", generated_keep, methods=["POST"]),
        Route("/generated/{clip}", generated_listen),
    ])
