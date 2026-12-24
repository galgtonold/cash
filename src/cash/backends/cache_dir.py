"""The file cache directory itself: its format stamp, its `.gitignore`, temp files.

Everything here is about the directory as a whole rather than about one entry:
`CacheDirStamp` keeps the format stamp that says which layout the entries use
and doubles as the directory's generation token, `recreate_cache_dir` builds a
missing directory the way the file backend would, and `create_temp_file` is the
temp-file primitive the entry writes and the writability probe share.

It also holds the one list of what cash writes into a cache directory
(`is_cash_file`): the name of every sidecar store is defined here, so ``cash
clear`` (which removes nothing else) and the file tracker (which never makes
these a dependency of user code) cannot drift from the writers.
"""

from __future__ import annotations

import glob
import logging
import os
import socket
import time
import zlib
from collections.abc import Callable
from typing import Any

from .._type_memo import class_name
from ..diagnostics import warn_diagnostic
from ..exceptions import CashCacheStoreFailedWarning
from .entry_format import ENTRY_SUFFIX, MAGIC, MAGICS

logger = logging.getLogger(__name__)

__all__ = [
    "ANALYTICS_DB_FILENAME",
    "CASH_KEYS_FILENAME",
    "CACHE_FORMAT_VERSION",
    "COMPUTE_BASELINES_FILENAME",
    "DB_FILENAME",
    "ENTRY_GLOB",
    "EVICTIONS_FILENAME",
    "FILE_DIGESTS_FILENAME",
    "LIBRARY_MAP_FILENAME",
    "LIBRARY_RECORDS_FILENAME",
    "FILE_VERSIONS_FILENAME",
    "WRITTEN_IN_PLACE_FILENAME",
    "HEAVY_LOOPS_FILENAME",
    "KEYS_DIRNAME",
    "CHUNK_DIRNAME",
    "SHADOW_DIRNAME",
    "CHUNK_SUFFIX",
    "CLAIM_SUFFIX",
    "PACK_SUFFIX",
    "chunk_files",
    "LOOP_SPLIT_FILENAME",
    "MISS_GUARD_FILENAME",
    "RANK_INDEX_FILENAME",
    "VERSIONS_INDEX_FILENAME",
    "VERSION_FILENAME",
    "CacheDirStamp",
    "NewerCacheFormat",
    "warn_newer_format",
    "create_temp_file",
    "entry_totals",
    "format_tag",
    "is_store_entry_name",
    "is_cash_file",
    "owned_temp_prefix",
    "recreate_cache_dir",
    "remove_orphan_temp_files",
    "warn_if_unwritable",
    "write_all",
]

#: Version of the on-disk cache format (the ``*.entry`` layout in
#: ``entry_format``, and the digests keys and file records are made of).
#: Bump it when a change makes entries written by an older build undecodable
#: by this one, or makes its keys and records unreadable alongside the new
#: ones: a directory stamped with a lower version is cleared on open, and
#: those results are lost. One stamped with a higher version belongs to a
#: newer cash and is left as it is (`NewerCacheFormat`). A new entry layout this build still reads
#: alongside the old ones (``entry_format.MAGICS``: the split payloads of
#: ``MAGIC_SPLIT``) needs no bump; an older build reads the unknown magic as
#: a miss.
#:
#: 3: arrays, columns and files are digested by `cash.bulk_digest`. An old
#: entry could never match a new key -- every digest of the new scheme is
#: taken over different bytes -- but it would never be used again either.
#: 4: statements that draw on pyplot's figures, hand a call a function that
#: changes state, or read a name sharing an object with another now always
#: run or key differently. An older build stored entries for some of them
#: (``sns.barplot(...)``, ``s.apply(tracker.record)``) that this build would
#: still find and serve, so they are cleared.
#: 5: a statement or a cached call whose helper writes, creates or removes a
#: file by name, or one that lists a folder, now runs every time or keys on
#: what it lists. An older build stored entries for some of them that this
#: build would still find and serve, skipping the write or returning a
#: stale listing, so they are cleared.
#: 6: a split entry's table names the buffers kept in the chunk store
#: (`chunk_store`); an older split entry has no such table.
#: 7: a value pickled whole is digested over the bytes a store keeps of it
#: (`stored_pickle.object_digest`), so the keys, lineages and call digests
#: built on such digests changed; and a statement's entry may hold a value's
#: pickle nested in its own (`stored_pickle.load_part`), which an older
#: build cannot load.
#: 8: a statement's entry keeps only the RNG streams the statement moved or
#: seeded, and a hit replays only those. An older entry holds every stream,
#: and a hit on it put back streams the statement never touched, so the
#: next draw repeated one already made; they are cleared.
#: 9: a cell's value is no longer kept among its statement's displays: IPython's
#: display hook sends it, with its Out[N] label, on a computed and a served
#: run alike. An older entry still holds it as a display, and a hit on it
#: would show the value twice; they are cleared.
#: 10: a statement that filled or emptied a helper's ``functools`` memo is
#: stored with the pairs it put in, which a hit puts back. An older build
#: reads such an entry as one that only read the memo, and would serve it
#: with the memo left as it was; they are cleared.
#: 11: a statement's entry refers to the file records of the entries its
#: inputs came from rather than holding a copy (`file_records`), and keeps
#: a relative read's second spelling in its absolute twin's record. An
#: older build reads such an entry as one that depends on none of those
#: files, and would serve it after they changed; they are cleared.
#: 12: what of the process a statement changed is kept in its effects record
#: (`statement_effects_key`), with the variables its runs changed that its
#: text does not bind. An older cache holds it under a key this build does
#: not read, so a restart's rebuild would leave those settings unmade; they
#: are cleared.
CACHE_FORMAT_VERSION = 12


def format_tag() -> str:
    """``f<N>``: the format's name inside a shared store's key or object names.

    A Redis server or an S3 prefix is one store for every machine that reaches
    it, on whatever cash each runs. Entries carry the format in their name, so
    a build reads and writes only its own format's, and two versions sharing
    the store neither serve nor delete each other's.
    """
    return f"f{CACHE_FORMAT_VERSION}"


def is_store_entry_name(rest: str, separator: str, suffixes: tuple[str, ...], *, untagged: bool) -> bool:
    """Is *rest*, a name in a shared store with the configured prefix taken
    off, one cash wrote?

    ``f<N><separator><key><suffix>`` for any format N: clearing takes every
    format's entries. With *untagged*, also ``<key><suffix>`` with no ``/``
    in it, the name of an entry from before names carried the format. Only
    for a store with a prefix: without one, that would be any name with the
    suffix. Anything else is not cash's and is never removed (a prefix such
    as ``team`` also starts ``team-reports/...``).
    """
    if not rest.endswith(suffixes):
        return False
    tag, found, key = rest.partition(separator)
    if found and key and tag[:1] == "f" and tag[1:].isdigit():
        return True
    return untagged and "/" not in rest


#: The per-directory format stamp. No entry suffix, so entry globs skip it.
VERSION_FILENAME = "CACHE_VERSION"

# Everything else cash writes into a cache directory. None of these has the
# entry suffix, so every entry glob (listing, sizing, clearing, format
# migration) passes them by. A new sidecar gets its name here, or `cash clear`
# refuses to remove a directory holding it.

#: What keeps the directory out of version control.
GITIGNORE_FILENAME = ".gitignore"
#: SQLiteBackend's database, when a tier gives a cache directory, not a path.
DB_FILENAME = "cache.db"
#: The file tier's eviction priorities (`rank_index`).
RANK_INDEX_FILENAME = "_rank.log"
#: The file tier's superseded versions (`versions`).
VERSIONS_INDEX_FILENAME = "_versions.log"
#: The file tier's notes of what its cap evicted (`eviction_log`).
EVICTIONS_FILENAME = "_evicted.log"
#: The notebook's statement miss guard.
MISS_GUARD_FILENAME = "_miss_guard.json"
#: The notebook's loop-split verdicts.
LOOP_SPLIT_FILENAME = "_loop_split.json"
#: The notebook's per-iteration cost of loops that ran as one unit.
HEAVY_LOOPS_FILENAME = "_heavy_loops.json"
#: The notebook's measured compute costs, for ``%cash_stats``.
COMPUTE_BASELINES_FILENAME = "_compute_baselines.json"
#: What each ``__cash_key__`` stood for when first checked (`KeyCheck`).
CASH_KEYS_FILENAME = "_cash_keys.json"
#: The digests of settled input files, by stat identity (`digest_table`).
FILE_DIGESTS_FILENAME = "_file_digests.log"
#: Versions of input files found to hold an earlier version's bytes (`file_versions`).
FILE_VERSIONS_FILENAME = "_file_versions.log"
#: Files a process mapped to write in place, by identity (`written_in_place`).
WRITTEN_IN_PLACE_FILENAME = "_written_in_place.log"
#: The analytics database, in the per-user cache root.
ANALYTICS_DB_FILENAME = "analytics.db"
#: Which installed distribution provides each top-level module, in the
#: per-user cache root (`library_versions`): ``_library_map.<slot>.json``,
#: a file per environment and search path.
LIBRARY_MAP_FILENAME = "_library_map.json"
#: A digest of each installed distribution's file list, by its ``RECORD``'s
#: stat, in the per-user cache root (`library_versions`).
LIBRARY_RECORDS_FILENAME = "_library_records.json"
#: The decorator's stored-key records: one ``<function>.json`` each.
KEYS_DIRNAME = ".keys"
#: The file tier's big buffers, one file per distinct content (`chunk_store`).
CHUNK_DIRNAME = "chunks"
#: The stored analysis (`cash.analysis.scan_store`): one folder per Python
#: and cash, holding a JSON file per module scan, helper file or function.
ANALYSIS_DIRNAME = "analysis"
#: What each stored statement and cached call ran (`cash.notebook.shadow`):
#: ``traces.jsonl``, and ``log.jsonl`` under ``CASH_SHADOW=1``.
SHADOW_DIRNAME = "shadow"
_SHADOW_FILE_NAMES = frozenset({"traces.jsonl", "log.jsonl"})
CHUNK_SUFFIX = ".chunk"
#: A file of several chunks, written by one entry (`cash.backends.chunk_store`).
PACK_SUFFIX = ".pack"
#: A process rewriting a pack (`ChunkStore._compact_one`) holds ``<pack>.claim``.
CLAIM_SUFFIX = ".claim"

#: Files SQLite creates beside a database: the WAL, its shared-memory index,
#: and the rollback journal of a database not in WAL mode.
_SQLITE_COMPANIONS = ("-wal", "-shm", "-journal")
_CASH_FILE_NAMES = frozenset(
    {
        VERSION_FILENAME,
        GITIGNORE_FILENAME,
        RANK_INDEX_FILENAME,
        VERSIONS_INDEX_FILENAME,
        EVICTIONS_FILENAME,
        MISS_GUARD_FILENAME,
        LOOP_SPLIT_FILENAME,
        HEAVY_LOOPS_FILENAME,
        COMPUTE_BASELINES_FILENAME,
        CASH_KEYS_FILENAME,
        FILE_DIGESTS_FILENAME,
        FILE_VERSIONS_FILENAME,
        WRITTEN_IN_PLACE_FILENAME,
        LIBRARY_MAP_FILENAME,
        *(db + companion for db in (DB_FILENAME, ANALYTICS_DB_FILENAME) for companion in ("", *_SQLITE_COMPANIONS)),
    }
)

#: Every live entry in a cache directory.
ENTRY_GLOB = f"*{ENTRY_SUFFIX}"

GITIGNORE_TEXT = "# Created by cash: this directory is a cache.\n*\n"

#: How many names `create_temp_file` tries. Only a name we just created can
#: collide with a fresh 48-bit random one, so more than a handful means
#: something retrying cannot fix.
_TEMP_NAME_ATTEMPTS = 8


def entry_totals(cache_dir: str) -> tuple[int, int] | None:
    """``(entries, bytes)`` of the entry files in *cache_dir*, the chunks
    they keep apart (`chunk_store`) counted in the bytes, or None when the
    directory cannot be listed.

    One ``scandir`` and a ``stat`` per file, no file opened. The eviction cap
    and ``cash info`` both count with this, so the size a cap is compared with
    is the size the CLI reports.
    """
    count = size = 0
    for path in chunk_files(cache_dir):
        try:
            size += os.stat(path).st_size
        except OSError:
            continue
    try:
        with os.scandir(cache_dir) as found:
            for entry in found:
                if not entry.name.endswith(ENTRY_SUFFIX):
                    continue
                try:
                    size += entry.stat().st_size
                except OSError:
                    continue  # removed while we looked
                count += 1
    except OSError:
        return None
    return count, size


def chunk_files(cache_dir: str) -> list[str]:
    """Every chunk file in *cache_dir*'s chunk store; none when it has none."""
    try:
        with os.scandir(os.path.join(cache_dir, CHUNK_DIRNAME)) as found:
            return [e.path for e in found if e.name.endswith((CHUNK_SUFFIX, PACK_SUFFIX))]
    except OSError:
        return []


def _is_temp_of(name: str, owner: Callable[[str], bool]) -> bool:
    """Is *name* the temp file of a write that replaces a file *owner* accepts?

    The stores write ``<name>.tmp``, ``<name>.<pid>.tmp`` or
    ``<name>.<pid>.<thread>.tmp`` beside the file and rename it into place.
    """
    if not name.endswith(".tmp"):
        return False
    base = name[: -len(".tmp")]
    while True:
        head, dot, tail = base.rpartition(".")
        if not dot or not tail.isdigit():
            break
        base = head
    return owner(base)


def _is_cash_name(name: str) -> bool:
    return name in _CASH_FILE_NAMES or name.endswith(ENTRY_SUFFIX) or _is_library_map_slot(name)


def _is_library_map_slot(name: str) -> bool:
    """``_library_map.<slot>.json``: one saved library map (`library_versions`)."""
    stem, dot, ext = LIBRARY_MAP_FILENAME.rpartition(".")
    head = f"{stem}."
    tail = f".{ext}"
    return name.startswith(head) and name.endswith(tail) and _is_hex(name[len(head) : -len(tail)])


def _is_hex(text: str) -> bool:
    return bool(text) and all(c in "0123456789abcdef" for c in text)


def is_cash_file(relpath: str) -> bool:
    """Did cash write *relpath*, a path relative to a cache directory?

    An entry, a chunk of the chunk store, the format stamp, the
    ``.gitignore``, a sidecar store, a stored-key record, a stored analysis
    file (``analysis/<fingerprint>/<slot>.json``), a trace file
    (``shadow/traces.jsonl``, ``shadow/log.jsonl``), an SQLite database
    with its companions, or the temp
    file of a write to one of these (``create_temp_file``'s ``.tmp-*.part``
    and ``.probe-*.tmp`` included). Anything else is the user's.
    """
    parts = relpath.replace("\\", "/").split("/")
    if len(parts) == 2 and parts[0] == KEYS_DIRNAME:
        name = parts[1]
        return name.endswith(".json") or _is_temp_of(name, lambda base: base.endswith(".json"))
    if len(parts) == 2 and parts[0] == CHUNK_DIRNAME:
        name = parts[1]
        return name.endswith((CHUNK_SUFFIX, PACK_SUFFIX, CLAIM_SUFFIX)) or (
            name.startswith(".tmp-") and name.endswith(".part")
        )
    if len(parts) == 2 and parts[0] == SHADOW_DIRNAME:
        return parts[1] in _SHADOW_FILE_NAMES
    if len(parts) == 3 and parts[0] == ANALYSIS_DIRNAME and _is_hex(parts[1]):
        name = parts[2]
        return (name.endswith(".json") and _is_hex(name[: -len(".json")])) or (
            name.startswith(".tmp-") and name.endswith(".json")
        )
    if len(parts) != 1:
        return False
    name = parts[0]
    if _is_cash_name(name) or _is_temp_of(name, _is_cash_name):
        return True
    return (name.startswith(".tmp-") and name.endswith(".part")) or (
        name.startswith(".probe-") and name.endswith(".tmp")
    )


def create_temp_file(directory: str, prefix: str = ".tmp-", suffix: str = ".part") -> tuple[int, str]:
    """Create a new file in *directory* and return ``(fd, path)``.

    ``tempfile.mkstemp`` without its retry of ``PermissionError``: CPython
    retries that up to 10,000 times behind an ``os.access`` check that on
    Windows knows nothing about ACLs, so a directory denied by ACL turned every
    write into a long hang. A cache write is best effort, so a permission error
    propagates at once and takes the ordinary failed-write path.

    Only ``FileExistsError`` is retried. ``os.urandom`` rather than ``random``:
    cash watches the process RNG, and must not draw from it itself. Six bytes
    keep the name as short as ``mkstemp``'s, for Windows' path-length limit.
    """
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_BINARY", 0)
    last: OSError | None = None
    for _ in range(_TEMP_NAME_ATTEMPTS):
        candidate = os.path.join(directory, f"{prefix}{os.urandom(6).hex()}{suffix}")
        try:
            return os.open(candidate, flags, 0o600), candidate
        except FileExistsError as exc:
            last = exc
            continue
    raise FileExistsError(
        f"could not find an unused temporary name in {directory!r} after {_TEMP_NAME_ATTEMPTS} attempts"
    ) from last


def owned_temp_prefix() -> str:
    """The prefix of a ``.tmp-*.part`` temp file that names its writer:
    ``.tmp-<host>.<pid>-``, so `remove_orphan_temp_files` can tell a write in
    progress from one whose process was killed (a kernel restart, an OOM kill)."""
    return f".tmp-{_host_tag()}.{os.getpid()}-"


def _host_tag() -> str:
    return f"{zlib.crc32(socket.gethostname().encode('utf-8', 'replace')) & 0xFFFF:04x}"


#: A ``.tmp-*.part`` file untouched this long is a dead write's, whoever wrote
#: it: a live write keeps writing into it. Only for one whose writer cannot be
#: asked: another machine's, or one whose pid is in use again.
ORPHAN_TEMP_AGE = 24 * 3600.0


def remove_orphan_temp_files(cache_dir: str) -> int:
    """Delete the temp files of entry and chunk writes whose process died mid-write.

    A write goes to a ``.tmp-*.part`` file renamed into place when complete;
    a process killed in between leaves it behind, up to an entry's size, and
    nothing else counts or evicts it. One written on this machine by a process
    that no longer runs goes now; any other once untouched for
    `ORPHAN_TEMP_AGE`. Returns how many were removed. psutil is imported
    only when there is a pid to ask: most caches hold no temp file, and a
    script that caches a call must not pay for the import.
    """
    host = _host_tag()
    removed = 0
    now = time.time()
    names = []
    for directory in (cache_dir, os.path.join(cache_dir, CHUNK_DIRNAME)):
        try:
            with os.scandir(directory) as found:
                names += [(e.name, e.path) for e in found if e.name.startswith(".tmp-") and e.name.endswith(".part")]
        except OSError:
            continue
    for name, path in names:
        owner = name[len(".tmp-") : -len(".part")].partition("-")[0]
        tag, _, pid = owner.partition(".")
        try:
            dead = tag == host and pid.isdigit() and not _pid_exists(int(pid))
            if dead or now - os.stat(path).st_mtime > ORPHAN_TEMP_AGE:
                os.remove(path)
                removed += 1
        except OSError:
            continue  # renamed into place or removed meanwhile
    return removed


def _pid_exists(pid: int) -> bool:
    import psutil

    return psutil.pid_exists(pid)


def write_all(fd: int, data: bytes) -> None:
    """``os.write`` until every byte is out; it may write fewer than asked."""
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _write_gitignore(cache_dir: str) -> None:
    """Keep a directory cash created out of version control, as ``.pytest_cache``
    does: a ``.gitignore`` of ``*`` inside it. Never over an existing file."""
    path = os.path.join(cache_dir, GITIGNORE_FILENAME)
    try:
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(GITIGNORE_TEXT)
    except OSError:
        logger.debug("Could not write %s", path, exc_info=True)


def recreate_cache_dir(cache_dir: str) -> bool:
    """Create *cache_dir* as the file backend would, if it is missing.

    For anything that writes a sidecar into the cache directory: a bare
    ``os.makedirs`` after ``cash clear`` left the next entry in a directory
    with no ``.gitignore`` and no format stamp. Returns whether it created it.
    Raises what ``os.makedirs`` raises.
    """
    if os.path.isdir(cache_dir):
        return False
    os.makedirs(cache_dir, exist_ok=True)
    _write_gitignore(cache_dir)
    path = os.path.join(cache_dir, VERSION_FILENAME)
    try:
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(str(CACHE_FORMAT_VERSION))
    except OSError:
        logger.debug("Could not write %s", path, exc_info=True)
    return True


#: An entry's file name: a SHA-256 in hex and the suffix. The longest name
#: cash writes into the directory, so the probe below is as long.
ENTRY_NAME_LENGTH = 64 + len(ENTRY_SUFFIX)

#: Windows' MAX_PATH, which applies unless long paths are enabled.
_WINDOWS_MAX_PATH = 260


def warn_unusable(path: str, exc: BaseException) -> None:
    """Say once that a disk tier cannot use *path* and is off for this run.

    A cache that cannot open its storage turns itself off instead of failing
    the caller's program: caching is best effort, and in a tiered stack the
    RAM tier still works.
    """
    try:
        warn_diagnostic(
            CashCacheStoreFailedWarning,
            "CACHE-DIR-UNWRITABLE",
            f"cash cannot use its cache directory {path} "
            f"({class_name(type(exc))}: {exc}). Nothing will be cached to disk "
            f"this run, so every call recomputes -- but the run itself "
            f"continues normally.",
            "point cash somewhere it can write -- cash.configure(cache_dir=...), "
            "CASH_CACHE_DIR, or the cache_dir= argument -- or grant this "
            "user write permission on that path.",
        )
    except Exception:  # noqa: BLE001 - a diagnostic must not become the failure
        logger.warning("Cash disabled its cache at %s: %s", path, exc)


class NewerCacheFormat(Exception):
    """A store is stamped with a higher format than this build writes.

    A newer cash wrote it. Its entries are that build's results, so this one
    neither reads nor removes them; the tier is off for the run.
    """

    def __init__(self, stored: int) -> None:
        super().__init__(f"written in cache format {stored}; this cash reads and writes format {CACHE_FORMAT_VERSION}")
        self.stored = stored


def warn_newer_format(path: str, stored: int) -> None:
    """Say once that the cache at *path* belongs to a newer cash and is left alone."""
    try:
        warn_diagnostic(
            CashCacheStoreFailedWarning,
            "CACHE-FORMAT-NEWER",
            f"the cache at {path} was written by a newer cash (cache format {stored}; "
            f"this cash reads and writes format {CACHE_FORMAT_VERSION}). It is left as it is: "
            f"nothing in it is read, changed or removed, and nothing is cached to disk "
            f"this run, so every call recomputes.",
            "upgrade cash in this environment to the version that wrote the cache, or give this "
            "environment a cache of its own -- cash.configure(cache_dir=...), CASH_CACHE_DIR, "
            "or the cache_dir= argument. To start over with this version instead, delete that cache.",
        )
    except Exception:  # noqa: BLE001 - a diagnostic must not become the failure
        logger.warning("Cash left the newer-format cache at %s alone (format %s)", path, stored)


def warn_if_unwritable(cache_dir: str, *, windows: bool = os.name == "nt") -> None:
    """Say at once, naming the path, if *cache_dir* cannot be written.

    Writes are asynchronous and best effort, so an unwritable directory
    otherwise has no symptom but a cache that never hits. One create and
    delete, on the first cache operation.

    The probe's name is as long as an entry's: on Windows without long
    paths, a cache_dir of about 188 characters or more takes entry paths past
    260 characters, and every entry write failed while a short probe passed,
    so nothing was ever stored and nothing was said until exit.
    """
    filler = ENTRY_NAME_LENGTH - len(".probe-") - 12 - len(".tmp")
    try:
        fd, probe = create_temp_file(cache_dir, prefix=".probe-", suffix=f"{'-' * filler}.tmp")
    except OSError as exc:
        entry_path = len(os.path.join(os.path.abspath(cache_dir), "x" * ENTRY_NAME_LENGTH))
        too_long = windows and entry_path >= _WINDOWS_MAX_PATH
        why = (
            f" An entry's path there is {entry_path} characters, over Windows' {_WINDOWS_MAX_PATH}-character limit."
            if too_long
            else ""
        )
        fix = (
            "use a cache_dir of at most "
            f"{_WINDOWS_MAX_PATH - ENTRY_NAME_LENGTH - 2} characters, or enable long paths in Windows "
            "(the LongPathsEnabled registry setting)."
            if too_long
            else "point cash somewhere writable -- cash.configure(cache_dir=...), "
            "CASH_CACHE_DIR, or the cache_dir= argument -- or grant this "
            "user write permission on that path."
        )
        warn_diagnostic(
            CashCacheStoreFailedWarning,
            "CACHE-DIR-UNWRITABLE",
            f"cash cannot write to its cache directory {cache_dir} "
            f"({class_name(type(exc))}: {exc}).{why} Nothing will be cached to disk "
            f"this run, so every call recomputes.",
            fix,
        )
        return
    os.close(fd)
    try:
        os.remove(probe)
    except OSError:
        logger.debug("Could not remove writability probe %s", probe, exc_info=True)


class CacheDirStamp:
    """The format stamp of one cache directory, and what it tells other processes.

    The stamp says which entry layout the directory holds. Its file identity is
    also the directory's generation: ``cash clear --all`` removes it with the
    directory, and a partial clear rewrites it, so a process holding
    results in RAM can tell the cache was cleared under it.
    """

    #: How many unstamped entries `_entries_are_current` reads. A sample, so
    #: opening stays O(1) in the entry count; an old-format cache fails on its
    #: first entry.
    FORMAT_SAMPLE = 16

    def __init__(self, cache_dir: str, untracked: Callable[[], Any]) -> None:
        self.cache_dir = cache_dir
        self.path = os.path.join(cache_dir, VERSION_FILENAME)
        self._untracked = untracked
        #: The token this process's last stamp write left, and how many it has
        #: written. A process that started cold saw no stamp and then wrote
        #: one; without these it could not tell a later clear from "still new".
        self.written: tuple | None = None
        self.writes = 0

    def entry_files(self) -> list[str]:
        """Every entry file in the directory, without it becoming a dependency."""
        with self._untracked():
            return glob.glob(os.path.join(self.cache_dir, ENTRY_GLOB))

    def token(self) -> tuple | None:
        """The stamp's file identity, or None when there is no stamp."""
        try:
            st = os.stat(self.path)
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size, st.st_ino)

    def write(self) -> None:
        """Write the current format stamp."""
        try:
            with open(self.path, "w", encoding="utf-8") as fh:
                fh.write(str(CACHE_FORMAT_VERSION))
        except OSError:
            logger.debug("Could not write cache format marker at %s", self.path, exc_info=True)
            return
        self.written = self.token()
        self.writes += 1

    def bump(self) -> None:
        """Give the stamp a new identity without changing what it says, so a
        running process notices that entries were removed under it. A missing
        stamp stays missing: the next write stamps the directory afresh."""
        if not os.path.exists(self.path):
            return
        tmp = self.path + ".tmp"
        try:
            with open(self.path, encoding="utf-8") as src, open(tmp, "w", encoding="utf-8") as dst:
                dst.write(src.read())
            os.replace(tmp, self.path)
        except OSError:
            logger.debug("Could not refresh %s", self.path, exc_info=True)

    def ignore_in_git(self) -> None:
        """Write the ``.gitignore`` of a directory cash just created."""
        _write_gitignore(self.cache_dir)

    def check(self) -> None:
        """Clear the entries if the stamp names an older format, then stamp.

        A missing or unreadable stamp counts as an older format, unless the
        entries themselves carry the current format's magic: a directory
        cleared under a live process and refilled by it looks exactly like
        that. A stamp naming a HIGHER format is a newer cash's cache: two
        environments on different versions that share the directory must not
        wipe each other's results in turn, so nothing is touched and
        `NewerCacheFormat` is raised for the caller to turn the tier off.
        """
        stored: int | None = None
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as fh:
                    stored = int(fh.read().strip())
            except (OSError, ValueError):
                stored = None

        if stored == CACHE_FORMAT_VERSION:
            return
        if stored is not None and stored > CACHE_FORMAT_VERSION:
            raise NewerCacheFormat(stored)
        entry_files = self.entry_files()
        if stored is None and self._entries_are_current(entry_files):
            entry_files = []
        if entry_files:
            logger.warning(
                "Cash cache at %s was written in format v%s but this build "
                "expects v%s; clearing %d stale file(s). Cache formats are not "
                "compatible across this change.",
                self.cache_dir,
                "<unstamped>" if stored is None else stored,
                CACHE_FORMAT_VERSION,
                len(entry_files),
            )
            for f in entry_files + chunk_files(self.cache_dir):
                try:
                    os.remove(f)
                except OSError:
                    logger.debug("Could not remove stale cache file %s", f, exc_info=True)
        self.write()

    @classmethod
    def _entries_are_current(cls, entry_files: list[str]) -> bool:
        """Do these unstamped entries carry the current format's magic?"""
        if not entry_files:
            return False
        for path in entry_files[: cls.FORMAT_SAMPLE]:
            try:
                with open(path, "rb") as fh:
                    if fh.read(len(MAGIC)) not in MAGICS:
                        return False
            except OSError:
                return False
        return True
