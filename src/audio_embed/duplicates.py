"""Finding exact copies: files whose contents are byte-for-byte identical.

Embeddings are deliberately not used. They cannot tell two adjacent notes of
the same bass patch apart, so "sounds almost identical" produced false matches
on real sample packs. Comparing contents is never wrong: files are grouped by
size, and only files that share a size with another are read and hashed.

The extra copies can be moved to the Trash from the page, the one way this tool
ever takes a file out of the library. It is done only on the user's word, never to
the last copy of a set, and only once the copy that stays has been read again and
found identical. A file goes to the Trash, so Finder can put it back.
"""

import hashlib
import os
import shutil
import subprocess

from .audio import is_local

Stamp = tuple[str, int, float]  # path, size, modification time


def digest(path: str) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def groups(paths: list[str], known: dict[Stamp, str] | None = None) -> list[tuple[list[int], int]]:
    """Sets of identical files as (positions in `paths`, size of each file in bytes).

    Largest saving first. `known` remembers hashes between calls, keyed by path,
    size and modification time, so unchanged files are not read twice.
    """
    known = {} if known is None else known
    by_size: dict[int, list[tuple[int, Stamp]]] = {}
    for position, path in enumerate(paths):
        try:
            stat = os.stat(path)
        except OSError:
            continue  # moved or deleted since it was indexed
        if stat.st_size:  # empty files are placeholders, not copies of each other
            by_size.setdefault(stat.st_size, []).append((position, (path, stat.st_size, stat.st_mtime)))

    found = []
    for size, same_size in by_size.items():
        if len(same_size) < 2:
            continue
        by_content: dict[str, list[int]] = {}
        for position, stamp in same_size:
            if stamp not in known:
                try:
                    known[stamp] = digest(stamp[0])
                except OSError:
                    continue
            by_content.setdefault(known[stamp], []).append(position)
        found += [(positions, size) for positions in by_content.values() if len(positions) > 1]
    return sorted(found, key=lambda group: (-group[1] * (len(group[0]) - 1), group[0][0]))


def removable(sets: list[list[str]], chosen: set[str], read=digest) -> tuple[dict[str, str], dict[str, str]]:
    """Which of the chosen files may go to the Trash, as {path: the copy that stays}, and {path: why not} for the rest.

    `sets` are the sets of identical files as paths. Every file is read again now: a set must keep at least one copy
    that is on this Mac, and a chosen file must still be identical to it. An online-only file is never chosen,
    since its contents cannot be compared.
    """
    ok, refused = {}, {}
    placed = set()
    for paths in sets:
        mine = [path for path in paths if path in chosen]
        if not mine:
            continue
        placed.update(mine)
        stays = [path for path in paths if path not in chosen]
        if not stays:
            refused.update({path: "Every copy was picked. At least one must stay." for path in mine})
            continue
        keeper = next((path for path in stays if is_local(path)), None)
        if keeper is None:
            refused.update({path: "No copy that stays is on this Mac to compare with." for path in mine})
            continue
        try:
            kept = read(keeper)
        except OSError:
            refused.update({path: "The copy that stays could not be read." for path in mine})
            continue
        for path in mine:
            if not is_local(path):
                refused[path] = "It is online-only, so it cannot be compared."
                continue
            try:
                same = read(path) == kept
            except OSError:
                same = False
            if same:
                ok[path] = keeper
            else:
                refused[path] = "It is no longer identical to the copy that stays."
    refused.update({path: "It is not one of a set of identical files." for path in chosen - placed})
    return ok, refused


def trash(paths: list[str]) -> list[str]:
    """Move files to the Trash, where Finder can put them back. Gives the ones that are gone from where they were."""
    if not paths:
        return []
    if shutil.which("trash"):  # macOS 15 and later
        subprocess.run(["trash", *paths], capture_output=True)
    else:
        for path in paths:
            script = 'on run argv\ntell application "Finder" to delete (POSIX file (item 1 of argv) as alias)\nend run'
            subprocess.run(["osascript", "-e", script, path], capture_output=True)
    return [path for path in paths if not os.path.lexists(path)]
