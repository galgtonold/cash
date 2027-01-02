"""Files as inputs: the ones ``file_depends_on=`` declares, the ones a body
read, and whether an entry's files are still as recorded."""

from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import time
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .._clock import perf_counter as _perf_counter
from .._paths import is_remote_url, normalize_path
from .._type_memo import class_name
from .._user_attrs import from_family, plain_getattr
from ..code_digest import own_source_digest
from ..content_hashers import lazy_frame_sources
from ..exceptions import CashCacheIneffectiveWarning, CashCacheStoreFailedWarning, CashWarning
from ..file_source import FileDataSource
from ..remote_source import (
    RemoteFileDataSource,
    measured_validation,
    remember_read_options,
    validation_is_expensive,
    warn_validation_cost_once,
)
from ..source_reading import SETTLED_SECONDS
from ..tracking.file_dep_snapshot import (
    attach_code_relative,
    dep_path_for_this_process,
    never_fresh,
    snapshot_dependencies,
    snapshot_is_fresh,
    walk_dataset_dir,
)
from ..tracking.file_tracker import unrecorded_reads, unseen_native_reads
from ..tracking.read_credit import IDLE_READS_PER_CODE, credited_reads, reads_not_kept
from ..tracking.tracker_context import active_tracker
from .cache_metadata import CacheMetadata
from .function_identity import CODE_KEYED_STATS, file_stamp
from .memo_watch import answered, glance, is_lru_memo, memo_name

if TYPE_CHECKING:
    from .cached_function import CachedFunction
    from .registry import FunctionRegistry
    from .reporting import Notices

logger = logging.getLogger(__name__)

#: `SETTLED_SECONDS` in nanoseconds: a code file written more recently is
#: compared by its text, not its stat (`FileDeps.code_moved_since_keyed`).
_SETTLED_NS = int(SETTLED_SECONDS * 1_000_000_000)


def snapshot_tracked_deps(tracker: Any, code_module: str | None = None) -> dict[str, dict[str, Any]] | None:
    """Snapshot everything *tracker* saw this call read - local and remote.

    Both land in one dict: they answer the same question ("did what this
    call read change since?"), and every consumer already routes that
    question through ``file_dep_is_fresh``, which branches on the entry.
    A remote entry holds the token the tracker took before the read
    (`FileAccessTracker.remote_as_read`): one metadata request per object,
    made then and not again here. That is the price of the read being
    tracked at all, and it is small against the download the entry exists
    to avoid.
    """

    read_stats = getattr(tracker, "read_stats", {})
    hashed_at = getattr(tracker, "read_hashed_at", {})
    known = {
        path: (read_stats[path], digest, hashed_at.get(path))
        for path, digest in getattr(tracker, "read_digests", {}).items()
        if path in read_stats
    }
    stats: dict[str, Any] = {}
    deps = snapshot_dependencies(
        tracker.get_accessed_files(),
        tracker.get_accessed_remote_urls(),
        tracker.get_absent_files(),
        known=known,
        unresolved=getattr(tracker, "unresolved_files", None),
        present=getattr(tracker, "present_files", None),
        stats=stats,
        # Each remote object under the token taken before its read.
        remote_as_read=getattr(tracker, "remote_as_read", None),
    )
    # The stat each file had as it was snapshotted: the check that no input
    # moved during the call reads it instead of a second stat per file.
    if hasattr(tracker, "snapshot_stats"):
        tracker.snapshot_stats = stats
    # A file beside the function's own code is part of this INSTALL, not a
    # fixed location: record where it sits relative to the code, so another
    # install or release checks its own copy.
    return attach_code_relative(deps, code_module) or None


def never_fresh_reads(tracker: Any, file_deps: dict[str, Any] | None) -> str | None:
    """Why a call that read something cash cannot check is not stored, or
    None. Such a read is kept as a dependency that is never fresh
    (``file_dep_is_fresh``), so its entry would be written and never served:
    a file a library opened in compiled code with the native file hook off
    (KEY-NATIVE-READ-UNSEEN), a read cash failed to record
    (KEY-READ-UNRECORDED), a path it cannot stat, a remote object it could
    not ask."""
    unseen = getattr(tracker, "native_reads_unseen", None)
    if unseen:
        reader, path, _where = unseen[0]
        return f"{reader} read {path} in compiled code, which cash cannot check"
    failed = unrecorded_reads(tracker)
    if failed is not None:
        return f"cash failed to record {failed}, so it cannot be checked"
    unchecked = sorted(path for path, entry in (file_deps or {}).items() if never_fresh(entry))
    if unchecked:
        return f"it read {unchecked[0]}, which cash cannot check"
    return None


def propagate_file_deps_to_active_tracker(metadata: CacheMetadata, func_name: str) -> None:
    """Register this entry's recorded deps with the enclosing
    ``FileAccessTracker`` (if any), so a cached function that calls this
    one on a *hit* still inherits its dependencies. Nothing to do with no
    tracker active. A failure is not swallowed: an enclosing entry stored
    without these files would be served after one of them changed.

    The enclosing tracker also learns that *func_name* was served from an
    entry: those files are all this call brings it, so what *func_name*'s code
    read for OTHER entries is not credited to it as a memo's reads
    (`FileDeps.credit_remembered_reads`)."""
    tracker = active_tracker.get()
    if tracker is None:
        return
    note_served = getattr(tracker, "note_served", None)
    if note_served is not None:
        note_served(func_name)
    snap = getattr(metadata, "auto_file_deps", None)
    if not snap:
        return
    for path, recorded in snap.items():
        # A remote entry must go back onto the remote channel: routed to
        # ``add_tracked`` it would enter the file set, be stat'ed, and be
        # dropped - so the outer entry would silently lose the dependency.
        if isinstance(recorded, dict) and recorded.get("remote"):
            if recorded.get("options"):
                # The store this entry's read went to, for the outer entry's check.
                remember_read_options(path, recorded["options"])
            # Under the token the entry was just found fresh by: an object
            # replaced from here on moved while the caller ran.
            tracker.add_tracked_remote(path, recorded.get("hash"))
        elif isinstance(recorded, dict) and recorded.get("absent"):
            # Looked for and missing: still an absence, not a file to stat.
            tracker.add_tracked_absent(dep_path_for_this_process(path, recorded))
        elif isinstance(recorded, dict) and "present" in recorded:
            tracker.add_tracked_present(dep_path_for_this_process(path, recorded), recorded["present"])
        else:
            # The file THIS process would read -- another install's copy
            # would give the enclosing entry the writer's path.
            # The hit just checked this file against the recorded hash, so
            # that hash is the file as it is: no second read to take it.
            digest = recorded.get("hash") if isinstance(recorded, dict) else None
            tracker.add_tracked(dep_path_for_this_process(path, recorded), digest)


def note_unentered_body(func_name: str) -> None:
    """Tell the enclosing tracker (if any) that the body of the cached
    *func_name* is running with no entry of its own, so its code's remembered
    reads are credited to the enclosing call as any helper's are."""
    tracker = active_tracker.get()
    note = getattr(tracker, "note_unentered", None)
    if note is not None:
        note(func_name)


def warn_if_validation_is_expensive(validation: Any, metadata: CacheMetadata) -> None:
    """Say so when checking freshness costs a serious share of the saving.

    A freshness check that has to ask the network is the one overhead a user
    cannot see: it happens on the HIT path, where the badge shows a saving
    and nothing shows what the saving cost to establish.
    """
    if not validation.count:
        return

    saved = metadata.execution_time
    if validation_is_expensive(validation.seconds, saved):
        warn_validation_cost_once(
            metadata.func_name or "a cached call",
            validation.count,
            validation.seconds,
            saved,
        )


def argument_paths(args: tuple, kwargs: dict) -> set[str]:
    """The resolved paths among a call's arguments, one container deep."""

    values: list[Any] = [*args, *kwargs.values()]
    for value in list(values):
        if isinstance(value, (list, tuple)) and len(value) <= 64:
            values.extend(value)
    found: set[str] = set()
    for value in values:
        if isinstance(value, os.PathLike) or (isinstance(value, str) and 0 < len(value) < 1024 and "\n" not in value):
            try:
                found.add(normalize_path(os.path.realpath(os.fspath(value))))
            except (TypeError, ValueError, OSError):
                continue
    return found


def _track_one(tracker: Any, path: str) -> None:
    """Record the existing *path* by its real path and, when it is relative,
    also as written, as a body's ``open`` of it is: that spelling is resolved
    against the working directory of each lookup, so a lookup from another
    directory checks the file there, not the one this call found."""
    tracker.add_tracked(normalize_path(os.path.realpath(path)))
    if not os.path.isabs(path):
        tracker.add_tracked(normalize_path(os.path.normpath(path)))


def _track_directory(tracker: Any, path: str) -> None:
    """A declared directory: every file under it by content, and every
    directory in it by its listing, so an edit, a new file and a removed one
    all count. The directory's own timestamp does not move when a file in
    it is edited, so it alone would not do. A linked sub-folder is walked
    into, as a dataset reader does (`walk_dataset_dir`)."""
    for root, _dirs, files in walk_dataset_dir(path):
        _track_one(tracker, root)
        for name in sorted(files):
            _track_one(tracker, os.path.join(root, name))


def _track_pattern(tracker: Any, pattern: str) -> None:
    """A declared glob (``data/*.csv``): each match by content, and the
    directories the matches were listed from, so a new match counts. It was
    recorded as a file of that literal name, which never exists, so nothing
    ever invalidated the entry."""
    listed = {_glob_base(pattern)}
    for match in sorted(glob.glob(pattern, recursive=True)):
        if os.path.isdir(match):
            _track_directory(tracker, match)
            continue
        listed.add(os.path.dirname(match) or ".")
        _track_one(tracker, match)
    for directory in sorted(listed):
        if os.path.isdir(directory):
            _track_one(tracker, directory)


def _track_declared(tracker: Any, path: str) -> None:
    """Record a declared path on *tracker*: a pattern's matches, a
    directory's files, a file, or its absence. A relative one is resolved in
    the working directory of this call and recorded as written too
    (`_track_one`)."""
    if glob.has_magic(path):
        _track_pattern(tracker, path)
    elif os.path.isdir(path):
        _track_directory(tracker, path)
    elif os.path.exists(path):
        _track_one(tracker, path)
    else:
        tracker.add_tracked_absent(normalize_path(os.path.abspath(path)))
        if not os.path.isabs(path):
            tracker.add_tracked_absent(normalize_path(os.path.normpath(path)))


def pass_dynamic_sources_up(sources: list[tuple[Any, str]], resolutions: dict[tuple, Any] | None = None) -> None:
    """Make the cached calls around this one depend on the sources its
    ``dynamic_depends_on=`` resolved to, each with the token the key took.

    They are folded into this call's own key, which an enclosing cached
    caller never sees: ``report()`` calling ``load("data.txt")`` kept serving
    its old result after ``data.txt`` changed, while ``load`` recomputed. A
    file -- local or remote -- is recorded on the enclosing tracker as a read,
    so the caller's entry checks it on every lookup, as for a file
    ``file_depends_on=`` names. Any other source is recorded with its token:
    the caller's entry keeps both and asks the source again on every lookup
    (`dynamic_sources_fresh`). Called while the key is built, on a hit as on
    a miss, when the active tracker is the caller's, and when a caller's own
    entry is served inside another cached call (`CallRunner._try_get_cached`).
    *resolutions* are the resolver calls behind them, by key, which this
    process asks again on a lookup of the caller (`dynamic_sources.Resolution`).
    """
    tracker = active_tracker.get()
    if tracker is None:
        return
    if resolutions:
        add_resolution = getattr(tracker, "add_dynamic_resolution", None)
        if add_resolution is not None:
            for key, resolution in resolutions.items():
                add_resolution(key, resolution)
    for source, token in sources:
        if isinstance(source, FileDataSource):
            _track_declared(tracker, source.filepath)
        elif isinstance(source, RemoteFileDataSource):
            if source.storage_options:
                remember_read_options(source.url, source.storage_options)
            tracker.add_tracked_remote(source.url, token)
        else:
            add = getattr(tracker, "add_dynamic_source", None)
            if add is not None:
                add(source.get_id(), source, token)


def note_unresolved_dynamic(func_name: str) -> None:
    """Tell the cached calls around this one that *func_name*'s
    ``dynamic_depends_on=`` resolver failed: what it depends on is unknown,
    so they are not stored (`ResultStore.refusal`). Recorded only when it
    failed, it left the caller's entry with no record of the dependency,
    served for good once the resolver worked again."""
    tracker = active_tracker.get()
    add = getattr(tracker, "add_unresolved_dynamic", None)
    if add is not None:
        add(func_name)


def _glob_base(pattern: str) -> str:
    """The deepest directory of *pattern* with no wildcard in it."""
    parts = pattern.replace("\\", "/").split("/")
    base: list[str] = []
    for part in parts[:-1]:
        if glob.has_magic(part):
            break
        base.append(part)
    return "/".join(base) or ("/" if pattern.startswith("/") else ".")


def _code_of(fn: Any) -> types.CodeType | None:
    """*fn*'s code object, or None. A class whose metaclass answers every
    attribute (a catch-all ``__getattr__``) hands back a value for
    ``__code__`` too; that is not code."""
    code = plain_getattr(fn, "__code__", None)
    return code if isinstance(code, types.CodeType) else None


def _reader_name(fn: Any) -> str:
    """How a warning names the helper *fn*."""
    name = plain_getattr(fn, "__qualname__", None) or plain_getattr(fn, "__name__", None)
    return name if isinstance(name, str) else "a helper"


class FileDeps:
    """The files a cached call depends on: declared with ``file_depends_on=``,
    and read by the body or its helpers."""

    def __init__(self, registry: FunctionRegistry, notices: Notices) -> None:
        self._registry = registry
        self._notices = notices
        #: The cached functions whose body ran in this process
        #: (`glance_memos`), and those a hit was checked for memos it left
        #: unfilled (`warn_memos_left_unfilled`): each checked once.
        self._body_ran: set[str] = set()
        self._hit_checked: set[str] = set()

    def fold_declared_files(self, cf: CachedFunction, state_hash: str) -> str:
        """Fold which files ``file_depends_on=`` names, as written, into the key.

        Their content is checked against the entry on lookup
        (`FileDeps.track_declared_files`); this is what makes adding, removing or
        re-pointing one a different key, since an entry that recorded file A
        would otherwise keep hitting after the declaration moved to file B.
        As written rather than absolute, so a relative path keys the same on
        every machine.
        """
        declared = cf.declared_files
        if not declared:
            return state_hash
        names = json.dumps(sorted(declared))
        return hashlib.sha256(f"{state_hash}:files:{names}".encode()).hexdigest()

    def track_declared_files(self, tracker: Any, cf: CachedFunction) -> None:
        """Record *cf*'s ``file_depends_on=`` paths on *tracker*.

        As reads, so the entry snapshots their content and every lookup checks
        it with ``file_dep_is_fresh``, exactly like a file the body opened: a
        ``touch`` does not recompute, and an edit that keeps the mtime does.
        Called inside the timed body, so the content hash is taken off the body
        time with the tracker's other read hashes.

        A relative path is resolved against the working directory of this
        call, as the body's own ``open`` of it would be, and is recorded as
        written too (`_track_one`): resolved once at decoration, a run from
        another directory checked, and was served, the first directory's file.
        """

        for path in cf.declared_files:
            _track_declared(tracker, path)

    def track_scanned_files(self, tracker: Any, args: tuple, kwargs: dict) -> None:
        """Record the files a polars ``LazyFrame`` argument scans on *tracker*.

        The frame is keyed by its plan, which names a ``scan_csv`` file by
        path, so after the file was edited the old result was served, with no
        warning (where no native file hook saw polars open it). Recorded as
        reads, like ``file_depends_on=``: a glob counts its matches and new
        ones, a relative path is resolved here. A remote source
        (``s3://...``) is recorded as a remote read, checked by its store's
        validator (its ETag, or a prefix's listing) as one the body read: keyed
        by its path alone, a changed object was served stale. One container
        deep, as `argument_paths` reads.
        """
        values: list[Any] = [*args, *kwargs.values()]
        for value in list(values):
            if issubclass(type(value), type):
                continue  # a class: ``isinstance`` would ask its metaclass's hook
            if isinstance(value, (list, tuple)) and len(value) <= 64:
                values.extend(value)
            elif isinstance(value, dict) and len(value) <= 64:
                values.extend(value.values())
        for value in values:
            cls = type(value)
            if class_name(cls) != "LazyFrame" or not from_family(cls, "polars"):
                continue
            for path in lazy_frame_sources(value) or ():
                if is_remote_url(path):
                    tracker.track_path(path)
                elif path.startswith("file://"):
                    from urllib.parse import urlparse
                    from urllib.request import url2pathname  # heavy: only for a file:// source

                    _track_declared(tracker, url2pathname(urlparse(path).path))
                else:
                    _track_declared(tracker, path)

    def auto_file_deps_fresh(self, metadata: CacheMetadata, *, quiet: bool = False) -> bool:
        """Return True if every file recorded in ``metadata.auto_file_deps``
        still matches on disk.

        Auto-tracked deps are captured during the first compute via
        `cash.tracking.file_tracker.FileAccessTracker` and stored as
        ``{path: {'mtime': float, 'size': int, 'hash': str}}``. If a recorded
        path is gone or its content changed, we invalidate the cache so the next
        compute re-reads the file. A path that disappears is also a change.

        Freshness is decided by the shared
        :func:`cash.tracking.file_dep_snapshot.snapshot_is_fresh` - the same
        content-authoritative check the notebook path uses, so
        the two subsystems can't drift. ``(mtime, size)`` alone is ambiguous in
        both directions: a touch (identical content, bumped mtime) would
        recompute needlessly, and a same-size edit under an indistinguishable
        mtime would be missed. The helper checks the cheap size first and
        only hashes when the size matches.

        *quiet* checks without saying that checking was expensive.
        """
        snap = metadata.auto_file_deps or {}
        if not snap:
            return True  # nothing to check
        if quiet:
            return snapshot_is_fresh(snap)[0]

        # Remote entries cost a network round trip each to check, so the check
        # itself is worth measuring - see warn_if_validation_is_expensive.
        #
        # Local ones are measured too, as what is left of the pass once the
        # remote resolutions are taken out. Hashing is not free either, and
        # file deps PROPAGATE: an aggregate that calls ten cached functions
        # inherits their inputs, so a fifty-file pipeline pays for fifty
        # checks on every one of those hits, and the user is told when that
        # costs a real share of the saving.
        started = _perf_counter()
        with measured_validation() as validation:
            fresh, stale = snapshot_is_fresh(snap)
        local_seconds = max(0.0, _perf_counter() - started - validation.seconds)
        local_count = sum(
            1 for recorded in snap.values() if not (isinstance(recorded, dict) and recorded.get("remote"))
        )
        if stale is not None:
            logger.debug("[FILE_DEP] stale (%s): %s", stale.reason, stale.path)
        warn_if_validation_is_expensive(validation, metadata)
        self._warn_if_local_validation_is_expensive(local_seconds, local_count, metadata)
        return fresh

    def _warn_if_local_validation_is_expensive(
        self,
        seconds: float,
        count: int,
        metadata: CacheMetadata,
    ) -> None:
        """Say so when hashing this entry's own files costs a real share of the
        saving.

        The same rule the remote channel uses (``validation_is_expensive``):
        more than half the compute it avoids past a 0.25 s floor, or more than
        2 s outright. Shared deliberately -- "proving it fresh cost more than
        recomputing would" is one judgement, and it should not depend on whether
        the input was a file or a URL.

        After the first check of a file this is microseconds (the digest is
        memoized per process), so reaching the threshold means many
        dependencies, very large ones, or a slow filesystem. Each of those is
        something the user can act on, and none of them shows up anywhere else.
        """
        if not count or not seconds:
            return

        saved = metadata.execution_time
        if not validation_is_expensive(seconds, saved):
            return
        label = metadata.func_name or "a cached call"
        against = f", against {saved:.2f}s of compute it avoids" if saved and saved > 0 else ""
        self._notices.warn_once(
            CashCacheIneffectiveWarning,
            label,
            "local-freshness-cost",
            f"cash spent {seconds:.2f}s checking {count} tracked "
            f"{'file' if count == 1 else 'files'} for freshness on {label}"
            f"{against}, so proving the result fresh costs a serious share of "
            f"what it saves.",
            code="CACHE-FRESHNESS-COST",
            fix="depend on fewer or smaller files -- cache a summary rather than "
            "every input -- or split the function so the expensive inputs are "
            "read by a callee whose deps the aggregates do not inherit.",
        )

    def warn_unrecorded_reads(self, func_name: str, tracker: Any) -> None:
        """KEY-READ-UNRECORDED when cash failed to record a read the body
        made: the call is not stored (`never_fresh_reads`), so every call
        runs again."""
        what = unrecorded_reads(tracker)
        if what is None:
            return
        self._notices.warn_once(
            CashCacheIneffectiveWarning,
            func_name,
            "read_unrecorded",
            f"@cash.cache on {func_name}: cash failed to record {what}, so the result is not "
            f"stored and the call runs again every time.",
            code="KEY-READ-UNRECORDED",
            fix="nothing to change in your code; please report the error so cash can record that read.",
        )

    def warn_unseen_native_reads(self, func_name: str, tracker: Any) -> None:
        """KEY-NATIVE-READ-UNSEEN when the body called a reader that opens its
        file in compiled code with the native file hook off: the call is not
        stored (`never_fresh_reads`), so every call runs again."""
        what = unseen_native_reads(tracker)
        if what is None:
            return
        self._notices.warn_once(
            CashCacheIneffectiveWarning,
            func_name,
            "native_read_unseen",
            f"@cash.cache on {func_name}: {what}. That library opens the file in compiled code, "
            f"which cash cannot see on this platform (the native file hook is off), so the result is "
            f"not stored and the call runs again every time.",
            code="KEY-NATIVE-READ-UNSEEN",
            fix="name the file with file_depends_on= so cash checks it, and the call is cached again.",
        )

    def glance_memos(
        self, func_name: str, tracker: Any, ledger: dict | None, state_hash: str | None, entry_unserved: bool
    ) -> None:
        """Before the body: the ``lru_cache`` memos the call reaches, the
        cached function itself among them, as `memo_watch.glance` sees them,
        kept on *tracker* for `credit_remembered_reads`. *entry_unserved*:
        the call found an entry for its key and could not serve it."""
        self._body_ran.add(func_name)
        func = self._registry.functions.get(func_name)
        if func is None or tracker is None:
            return
        memos = [fn for fn in self._registry.code_functions(func, func_name) if is_lru_memo(fn)]
        if memos:
            tracker.memo_glances = glance(dict.fromkeys(memos), func, ledger, state_hash, entry_unserved)

    def warn_memos_left_unfilled(self, func_name: str) -> None:
        """CACHE-MEMO-UNFILLED on the first hit of *func_name* in a process
        where its body has not run: an ``lru_cache`` memo its code calls,
        that reads a global, was not filled by the call the hit stood for.
        Run without cash, the body fills it, and a later call of the memo
        gets the answer it kept; after the hit it computes one from the
        globals as they are then, which differ once one was rebound.

        Asked once per function and process, so a hit costs one set lookup
        after the first: the walk over the code the call reaches
        (`FunctionRegistry.code_functions`) runs on that first hit only."""
        if func_name in self._hit_checked:
            return
        self._hit_checked.add(func_name)
        if func_name in self._body_ran:
            # The body ran here before: it filled the memos as a run does,
            # for the arguments it was called with.
            return
        func = self._registry.functions.get(func_name)
        if func is None:
            return
        try:
            memos = [
                fn
                for fn in dict.fromkeys(self._registry.code_functions(func, func_name))
                if is_lru_memo(fn) and fn is not func and _reads_a_global(fn)
            ]
        except Exception:  # noqa: BLE001 - fails closed: no warning; a warning must not fail a hit
            return
        if not memos:
            return
        names = ", ".join(sorted({memo_name(m) for m in memos}))
        first = memo_name(memos[0])
        self._notices.warn_once(
            CashWarning,
            func_name,
            "memo_unfilled",
            f"@cash.cache on {func_name}: a hit returned the stored result without running the body, so "
            f"the functools memo it calls ({names}) was not filled by this call. A later call of {first} "
            f"computes its answer from the globals as they are now, where a run without cash gets the "
            f"answer the memo kept from before a global changed.",
            code="CACHE-MEMO-UNFILLED",
            fix=f"put @cash.cache on {first} in place of the functools memo: it keys on the globals it "
            f"reads, so its answer is the same whether or not a call above it was a hit.",
            short=f"@cash.cache on {func_name}: a hit skipped the body, so it did not fill the functools memo "
            f"{first!r}; this matters only if a global {first!r} reads changes later in this run",
        )

    def credit_remembered_reads(self, func_name: str, tracker: Any, args: tuple, kwargs: dict) -> None:
        """Add the files a helper read in an EARLIER call to this call's inputs.

        A parse memoised with ``functools.lru_cache`` or a module dict: the
        first cached consumer read the file and recorded it; the second got
        the memoised rows, read nothing, and stored ``file_deps: None`` -- so
        after the file changed it kept serving the old total.

        For each function this call's code reaches that did NOT read a file in
        this call, its remembered files are added (`credited_reads`). A cached
        function reached only as entries served from the cache is not followed:
        each served entry already brought its own files, and what its code read
        for OTHER entries is not this call's input. Once its body ran here with
        no entry of its own (no key, a stream finished from the function), it
        is followed again. A memo
        keyed by a path the call was given (``parse(path)``) adds only that
        path when it is among them; a memo of a fixed file adds what it read.
        The cached function's own history is left out -- it is per argument
        -- unless it is itself an ``lru_cache`` memo that answered this call
        (`memo_watch.answered`): then what its code read for this argument
        is what it handed over.

        An ``lru_cache`` memo that answered the call after a global it reads
        moved while it held answers (`memo_watch.glance`) may have handed
        over an answer computed with the old value: it goes into
        ``stale_memo_globals``, and the store is refused.

        A remembered read also says which version of the file it was. When the
        file has changed since, the memo handed this call the OLD version's
        data -- right for this process until it refills, but not an answer
        for the file as it is now, which is what the entry would be stored
        against. Such a path goes into ``stale_memo_reads``, and the
        store is refused.
        """

        func = self._registry.functions.get(func_name)
        if func is None or tracker is None:
            return
        live = getattr(tracker, "reading_codes", set())
        own = _code_of(func)
        have = tracker.get_accessed_files()
        arg_paths: set[str] | None = None
        served = getattr(tracker, "served_functions", set()) - getattr(tracker, "unentered_functions", set())
        reached = self._registry.code_functions(func, func_name, served)
        for seen in answered(getattr(tracker, "memo_glances", ())):
            if seen.moved:
                tracker.stale_memo_globals[func_name if seen.own else memo_name(seen.memo)] = seen.moved
            if seen.own:
                # Its code ran for an earlier call with these arguments.
                reached.append(plain_getattr(seen.memo, "__wrapped__", None))
        for fn in reached:
            code = _code_of(fn)
            if code is None or code is own or code in live:
                continue
            remembered = credited_reads(code)
            # Not all it read is remembered (`read_credit.IDLE_READS_PER_CODE`):
            # only a path the call was given can still say which file a
            # memo handed over.
            partial = reads_not_kept(code)
            if not partial and (not remembered or remembered.keys() <= have):
                continue
            if arg_paths is None:
                arg_paths = argument_paths(args, kwargs)
            # Chosen BEFORE what is already tracked is taken away: `have` grows
            # as files are added, and a remainder that misses the arguments
            # would read as a memo of a fixed file.
            named = remembered.keys() & arg_paths
            if partial and not named:
                tracker.unknown_memo_readers.add(_reader_name(fn))
                continue
            chosen = named or set(remembered)
            for path in sorted(chosen - have):
                tracker.add_tracked(path)
                then = remembered[path]
                if then is not None and tracker.read_stats.get(path, then) != then:
                    if partial:
                        # Read again since, perhaps: past the bound, a later
                        # read of the file was not recorded.
                        tracker.unknown_memo_readers.add(_reader_name(fn))
                    else:
                        tracker.stale_memo_reads.add(path)
        self._warn_reads_not_kept(func_name, tracker)

    def _warn_reads_not_kept(self, func_name: str, tracker: Any) -> None:
        """KEY-READS-NOT-KEPT when a helper the call reaches read more files
        outside cached calls than cash remembers, and did not read in this
        call: the call is not stored (`ResultStore` refuses it)."""
        readers = getattr(tracker, "unknown_memo_readers", None)
        if not readers:
            return
        reader = sorted(readers)[0]
        self._notices.warn_once(
            CashCacheIneffectiveWarning,
            func_name,
            "reads_not_kept",
            f"@cash.cache on {func_name}: its helper {reader} read more than {IDLE_READS_PER_CODE} files "
            f"outside every cached call, more than cash remembers for one function. If {reader} keeps "
            f"what it read (a memo), this call may have been handed data from a file cash can no longer "
            f"name, so the result was returned but not cached.",
            code="KEY-READS-NOT-KEPT",
            fix=f"pass the path {reader} reads to {func_name} as an argument, or call {reader} only "
            f"inside cached functions, so each read is recorded with the call that used it.",
        )

    def code_moved_since_keyed(self, func: Callable, func_name: str) -> bool:
        """Did a file this call's code came from change after its key was read?

        A function is keyed by the text of its file, read once per process;
        the code that runs is what the process loaded -- or, for a worker a
        pool starts during the call, whatever the file holds THEN. Edited in
        between (a helper edited while a pooled call runs; a deploy that
        replaces a helper under a running job), the result of one version
        would be stored under the other's key. Nothing can say which version
        the result came from, so it is returned and not stored.

        Only THIS code's text counts: a file edited elsewhere -- another
        function, a comment -- runs the same code in a new worker, and the
        entry is still right.

        One ``os.stat`` per code file, on a miss only; the text is re-read only
        for a file that moved, or that was written within a tick of now
        (`cash.source_reading.stat_has_settled`'s window, on the mtime or
        the ctime): a same-size save in the tick its key was read in
        keeps the whole stat, so only the text can tell.
        """
        stats: dict[str, tuple[int, tuple[int, int, int]] | None] = {}
        racy: set[str] = set()
        moved: list[str] = []
        for fn in self._registry.code_functions(func, func_name):
            code = _code_of(fn)
            rec = CODE_KEYED_STATS.get(id(code)) if code is not None else None
            if rec is None or rec[0] is not code:
                continue
            path = rec[1]
            if path not in stats:
                try:
                    st = os.stat(path)
                    stats[path] = (st.st_size, file_stamp(st))
                    if time.time_ns() - max(st.st_mtime_ns, st.st_ctime_ns) <= _SETTLED_NS:
                        racy.add(path)
                except OSError:
                    stats[path] = None
            now = stats[path]
            if now is None or path in moved or (now == (rec[2], rec[3]) and path not in racy):
                continue
            # None -- the function is gone from the file -- is not the same text.
            same_text = own_source_digest(fn) == rec[4]
            if same_text:
                CODE_KEYED_STATS[id(code)] = (code, path, *now, rec[4])
            else:
                moved.append(path)
        if not moved:
            return False
        shown = ", ".join(moved[:3]) + (f" and {len(moved) - 3} more" if len(moved) > 3 else "")
        self._notices.warn_once(
            CashCacheStoreFailedWarning,
            func_name,
            "code_changed",
            f"@cash.cache on {func_name}: {shown} changed on disk after this "
            f"process read the code it keys {func_name} by. The result was "
            f"returned but not cached: a worker process started now runs the "
            f"file's new code, this process runs the old, and nothing can say "
            f"which one produced it.",
            code="STORE-CODE-CHANGED",
            fix="restart the process to run -- and cache -- the new code. A "
            "deploy that replaces files under a running job opens this window.",
        )
        return True

    def work_outlived_call(self, func_name: str, tracker: Any) -> bool:
        """Was work the call handed to another thread still running when it returned?

        Such work runs on after the entry's file fingerprints were taken: a
        file it reads from then on is in no fingerprint, and what it puts in
        the result after the store is not in the entry. A ``pool.submit``
        whose future the body never waited for (or a thread it never
        joined) filled the result from a file, and the next call served that file's old content after it
        changed.

        The result is still returned: it is what the body computed. It is
        only not cached.
        """
        if not getattr(tracker, "work_outlived_block", False):
            return False
        self._notices.warn_once(
            CashCacheStoreFailedWarning,
            func_name,
            "work_running",
            f"@cash.cache on {func_name}: wait for the work it hands to a thread or thread pool "
            f"before it returns, or leave that work out of it: the work was still running when the "
            f"call returned, so the result was returned but not cached. What that work reads or "
            f"changes from then on is outside the cached result.",
            code="STORE-WORK-RUNNING",
            fix="future.result(), concurrent.futures.wait or thread.join() before the return.",
        )
        return True

    def inputs_moved_during_call(self, func_name: str, tracker: Any) -> bool:
        """Did a file this call read change before the call returned?

        The entry's file fingerprints are taken when it is STORED. A file
        rewritten after the body read it but before it returned (a sync job
        overlapping a long pipeline; an outer aggregate re-fingerprinting a
        file its inner call had already read) would be fingerprinted in its
        new state, and the entry would match a file it was not computed
        from. Writing to a temp file and renaming does not avoid this: the
        rename lands before the store.

        The result is still returned: it is what the body computed. It is
        only not cached, because nothing can say which content it came from.
        """
        moved_fn = getattr(tracker, "inputs_changed_since_read", None)
        if moved_fn is None:
            return False
        try:
            moved = moved_fn()
        except Exception:  # noqa: BLE001 - fails closed: never let the check break a call
            # A check that could not finish never says the files held still:
            # the result is returned, not cached.
            return True
        if not moved:
            return False
        shown = ", ".join(moved[:3]) + (f" and {len(moved) - 3} more" if len(moved) > 3 else "")
        self._notices.warn_once(
            CashCacheStoreFailedWarning,
            func_name,
            "input_changed",
            f"@cash.cache on {func_name}: {shown} changed while the call was "
            f"running, after it had been read. The result was returned but not "
            f"cached, because it cannot be told which version of the file it "
            f"was computed from.",
            code="STORE-INPUT-CHANGED",
            fix="nothing, if something else writes these files while this runs "
            "-- the next call reads the settled file and caches normally. If "
            "the function reads a file and then writes to it, that is why: "
            "split the read and the write.",
        )
        return True


def _reads_a_global(memo: Any) -> bool:
    """Whether the function under the ``lru_cache`` *memo* reads a name of
    its module that holds data, or a closure variable: what can give a
    filled memo and an empty one different answers once it is rebound.
    ``return x + BASE`` does; ``return x * x``, ``return sqrt(x)`` (``from
    math import sqrt``), ``return np.sqrt(x)`` and ``return Point(x)`` do
    not: a name bound to a module, a class or another callable is left
    out. A function of the same module it calls is looked through, so
    ``return helper(x)`` does when ``helper`` reads ``BASE``."""
    fn = plain_getattr(memo, "__wrapped__", None)
    code = plain_getattr(fn, "__code__", None)
    globals_ = plain_getattr(fn, "__globals__", None)
    if not isinstance(code, types.CodeType) or not isinstance(globals_, dict):
        return False
    if code.co_freevars:
        return True
    seen = {id(code)}
    stack = [code]
    while stack:
        scope = stack.pop()
        for name in scope.co_names:
            if name not in globals_:
                continue
            value = globals_[name]
            if type(value) is types.FunctionType:
                # A helper of the module: what it reads, the memo reads.
                helper = value.__code__
                if value.__globals__ is globals_ and id(helper) not in seen:
                    if helper.co_freevars:
                        return True
                    seen.add(id(helper))
                    stack.append(helper)
                continue
            if isinstance(value, (type, types.ModuleType)) or callable(value):
                continue
            return True
        for const in scope.co_consts:
            if isinstance(const, types.CodeType) and id(const) not in seen:
                seen.add(id(const))
                stack.append(const)
    return False
    if code.co_freevars:
        return True
    stack = [code]
    while stack:
        scope = stack.pop()
        for name in scope.co_names:
            if name not in globals_:
                continue
            value = globals_[name]
            if value is memo or issubclass(type(value), types.ModuleType):
                continue
            return True
        stack.extend(const for const in scope.co_consts if isinstance(const, types.CodeType))
    return False
