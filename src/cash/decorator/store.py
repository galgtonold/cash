"""Storing a computed result: whether to, whole or in chunks, and the
lineage tag it carries."""

from __future__ import annotations

import contextvars
import dataclasses
import functools
import hashlib
import inspect
import logging
import secrets
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .. import identity_refs
from .._clock import perf_counter as _perf_counter
from .._memo import RESULT_TYPES, LruMemo
from .._type_memo import class_name
from .._user_attrs import from_family, plain_getattr, unwrapped
from ..backends.memory_backend import InMemoryBackend
from ..backends.serialization import PickleSerializer
from ..backends.tiered_backend import TieredBackend
from ..closure_sharing import closure_check_budget, closures_sharing
from ..content_hashers import builtin_family_of, builtin_hash
from ..effect_observer import EffectObserver
from ..exceptions import CacheBackendError, CashCacheIneffectiveWarning, CashCacheStoreFailedWarning
from ..kept_state import ReducerNotRun
from ..lineage_tag import own_tag, set_tags
from ..rewrite_in_place import ArgumentsLeft, ResultIsArgument
from ..sizing import estimate_object_size
from ..tracking.randomness import CashRandomnessWarning
from ..tracking.trace_recorder import other_thread_alive
from ..value_types import IMMUTABLE_PRIMS
from .arg_hashing import LINEAGE_SRC_DECORATOR, LINEAGE_SRC_FROZEN, call_polars, content_only
from .cache_metadata import CacheMetadata
from .cached_function import CachedFunction
from .call_state import HELD_BY_NAME, NO_WATCH, BodyRun, Call
from .dynamic_sources import DynamicSources, recorded_sources, remember_sources, source_key
from .explain import MissKind, not_persisted_reason
from .file_deps import never_fresh_reads, snapshot_tracked_deps
from .iterators import chunk_prefix
from .purity_checks import held_sentinels, sentinel_ref
from .refusal_verdicts import ArgumentRefusal, OnceReason
from .result_parts import split_by_a_hit

if TYPE_CHECKING:
    from .backend_slot import BackendSlot
    from .explain import MissHistory
    from .file_deps import FileDeps
    from .frozen import FrozenResults
    from .purity_checks import PurityChecks
    from .registry import FunctionRegistry
    from .reporting import Notices
    from .stored_keys import StoredKeyRecord

logger = logging.getLogger(__name__)

#: The result types whose content hash a ``frozen=True`` entry keeps
#: (`ResultStore._frozen_digest`): hashed in one pass over their memory.
_CARRIED_FAMILIES = frozenset({"pandas", "numpy", "polars", "pyarrow"})

STORE_FAILED_FIX = (
    "read the exception: a full disk, a cache_dir you cannot write to, or a "
    "value that cannot be pickled -- return the data, not the handle that "
    "produced it."
)

#: The fix when the notebook kept cash from running a reducer of the user's
#: that writes what the notebook holds (`kept_state.set_reducer_veto`).
REDUCER_NOT_RUN_FIX = (
    "the result's own __reduce__ / __getstate__ changes values the notebook "
    "holds, or cash cannot read what it changes, and pickling it to store it "
    "could change them where plain Python never does: have it only read, "
    "defined in a file cash can read, and change those values in the code "
    "that needs them."
)


def _store_error(store_errors: list[str]) -> Exception:
    """What the tiers' *store_errors* say went wrong: `ReducerNotRun` when
    one refused to run a reducer of the user's, so the warning says why."""
    message = "; ".join(str(e) for e in store_errors)
    if any(f": {ReducerNotRun.__name__}: " in str(e) for e in store_errors):
        return ReducerNotRun(message)
    return CacheBackendError(message)


#: Result types seen to refuse an attribute (dict, list, ndarray, ...): not
#: tried again (`ResultStore.attach_lineage`).
UNTAGGABLE_TYPES: LruMemo[type, bool] = LruMemo(RESULT_TYPES)


def _read_only_array(value: Any) -> bool | None:
    """False/True for a writable/read-only numpy array, None for anything else."""
    value_type = type(value)
    if value_type.__name__ != "ndarray" or not from_family(value_type, "numpy"):
        return None
    return not value.flags.writeable


def _snapshot(item: Any) -> Any:
    """A copy of a streamed *item* no later edit reaches, or *item* if it cannot be copied.

    An item that cannot be copied cannot be pickled either: its chunk's write
    fails and says so (STORE-CHUNK-FAILED), and the caller keeps its item.
    """
    if type(item) in IMMUTABLE_PRIMS:
        return item
    try:
        return InMemoryBackend._safe_deep_copy(item)
    except Exception:  # noqa: BLE001 - a copy is best effort; the write reports the failure
        return item


def _returned(value: Any) -> dict[str, Any]:
    """The manifest's record of a generator's return value (none for ``None``)."""
    return {} if value is None else {"return_value": value}


def lineage_hash(cache_key: str, auto_file_deps: dict | None) -> str:
    """The lineage hash a result carries downstream.

    It is the producer's ``cache_key`` PLUS a fingerprint of the files the
    producer read. The cache key alone omits file state (files invalidate
    via a freshness re-stat, not via the key), so without this a downstream
    function keyed on the lineage hash would return a STALE result after an
    upstream file changed - the producer recomputes, but its new output
    carries the same lineage hash as the old one. Folding the file deps in
    gives a changed file a distinct lineage. No deps -> unchanged key.

    The fingerprint is built from the recorded content ``hash`` plus the
    size, NOT the mtime. Content is the authoritative freshness
    signal everywhere else, and mtime is the untrustworthy one: keying
    lineage on it would hand a touched-but-identical file a new lineage and
    needlessly recompute every downstream consumer, while a same-size edit
    under an indistinguishable mtime would reuse the old lineage and serve
    stale. A snapshot with no ``hash`` falls back to the mtime so the
    entry still keeps a stable lineage.
    """
    if not auto_file_deps:
        return cache_key
    fp = hashlib.sha256(
        repr(sorted((p, d.get("hash") or d.get("mtime"), d.get("size")) for p, d in auto_file_deps.items())).encode(
            "utf-8"
        )
    ).hexdigest()
    return f"{cache_key}:fdeps:{fp}"


@dataclass(frozen=True)
class StoreRequest:
    """One result to store: the call it answers (its key, ttl and key
    segments, `Call`), and what the entry's metadata records besides."""

    call: Call
    func_name: str
    #: The wall-clock cost of the call; *body_seconds* replaces it when known.
    execution_time: float = 0.0
    auto_file_deps: dict[str, dict[str, float]] | None = None
    body_seconds: float | None = None
    saves_seconds: float | None = None
    #: The call was its function's first in this process (`hit_credit`).
    first_call: bool | None = None
    rng_replay: dict[str, Any] | None = None
    #: The fields that make the entry a chunked iterator's manifest
    #: (``iterator_storage``, ``n_chunks``, ``chunk_stream``).
    manifest: dict[str, Any] | None = None
    #: Why one of a manifest's chunks stayed in RAM, which leaves the entry
    #: RAM-only whatever happens to the manifest itself.
    chunks_not_persisted: str | None = None
    #: The non-file ``dynamic_depends_on=`` sources of the cached functions
    #: the call ran (`recorded_sources`).
    dynamic_sources: DynamicSources | None = None
    #: For a call that picks code by a run-time name, the trace of what it
    #: ran (`code_trace.build`).
    code_trace: list | None = None
    #: name -> digest of the environment variables an installed package
    #: read while the body ran (`env_reads.environment_digests`).
    env_reads: dict[str, str] | None = None
    #: The warnings state a result can see (`warning_state.stamp`), when the
    #: body warned.
    warned_under: str | None = None
    #: The library settings the body read (`library_reads.build`).
    lib_reads: list[tuple] | None = None
    #: What the result shared with an object outside the call, as the
    #: warning said it (`PurityChecks.warn_shared_result`): a hit says it too.
    shared_result: str | None = None
    #: ``{parameter: (before, state after)}`` of the arguments the call
    #: changed in place (`CallRunner.arguments_left`): stored with the
    #: result, written back into the arguments on a hit.
    args_left: dict[str, tuple[Any, Any]] | None = None
    #: What the code that call ran reads outside its arguments
    #: (`argument_sharing.reads_of`), kept with them for a hit to check.
    args_reads: tuple | None = None
    #: The parameter in *args_left* whose argument the result is, stored
    #: as `rewrite_in_place.ResultIsArgument` (`CallRunner.result_argument`).
    result_is: str | None = None


@dataclass
class _ChunkStream:
    """One iterator result's chunks while it streams (`ResultStore.stream_and_store`)."""

    #: The stream's `chunk_prefix`, and the id in it the manifest records.
    prefix: str
    stream: str
    #: The open chunk's items, and their estimated size.
    buffer: list[Any] = field(default_factory=list)
    buffer_bytes: int = 0
    #: Chunks written so far, the ones to drop if the stream is abandoned.
    written: int = 0
    total_items: int = 0
    #: The producer's time: only the spans inside `next()`.
    produced_seconds: float = 0.0
    #: Why a chunk written so far stayed in RAM, if one did.
    not_persisted: str | None = None


class ResultStore:
    """Deciding whether and how to store a result -- whole, or streamed in
    chunks -- and tagging it with its lineage."""

    def __init__(
        self,
        registry: FunctionRegistry,
        backend_slot: BackendSlot,
        frozen: FrozenResults,
        files: FileDeps,
        purity: PurityChecks,
        misses: MissHistory,
        notices: Notices,
        stored_keys: StoredKeyRecord,
    ) -> None:
        self._registry = registry
        self._backend_slot = backend_slot
        self._frozen = frozen
        self._files = files
        self._purity = purity
        self._misses = misses
        self._notices = notices
        self._stored_keys = stored_keys

    def refusal(self, *args: Any, narrowed: bool = False, **kwargs: Any) -> str | None:
        """`_refusal`, with what the key folded built again as the key built
        it: the classes of module data by their surface for a key that held
        them so (*narrowed*, `HELD_BY_NAME`), else by all their code."""
        token = HELD_BY_NAME.set(narrowed)
        try:
            return self._refusal(*args, **kwargs)
        finally:
            HELD_BY_NAME.reset(token)

    def _refusal(
        self,
        func: Callable,
        func_name: str,
        res: Any,
        rng_new: bool,
        cache_if: Callable[[Any], bool] | None,
        tracker: Any,
        capture_watch: Any = NO_WATCH,
        observer: EffectObserver | None = None,
        inputs_moved: Callable[[], bool] | None = None,
        cost: float = 0.0,
        watch_identities: dict | None = None,
        file_deps: dict[str, Any] | None = None,
        call_args: tuple[tuple, dict] | None = None,
    ) -> str | None:
        """Why *res* must not be stored, or ``None`` to store it.

        *call_args* is ``(args, kwargs)`` as the call was handed them: an
        ``id()`` of one of them in the result is one a hit would get wrong
        (`PurityChecks.refuses_identity_held`).

        *file_deps* is the call's snapshot of what it read
        (`snapshot_tracked_deps`): a read in it that is never fresh would make
        an entry that is never served (`never_fresh_reads`).

        *cost* is what the body took: the closure check may take twice it
        (`closure_check_budget`).

        *inputs_moved*, when given, says whether the program state the key
        read (its globals, class data, environment...) changed while the
        body ran (`CallRunner._inputs_moved_check`).

        One decision for the sync, async and streaming paths, and it says WHY,
        because "not stored" is the answer to the next call's "why did that
        miss?".
        """
        # Skip the write exactly once when THIS call revealed that the
        # function draws: its key was built before we knew, so an entry stored
        # now carries no seed epoch and would be rebuilt and matched forever --
        # serving a result computed under a seed the user has since changed.
        # The next call keys it correctly.
        if inspect.isawaitable(res):
            return self._refuse_awaitable(func_name, res)
        refusal = (
            "its first call drew random numbers the key did not yet cover; the next call keys them" if rng_new else None
        )
        if refusal is None and cache_if is not None:
            try:
                refusal = None if cache_if(res) else "cache_if returned False"
            except Exception as e:  # noqa: BLE001 - user predicate
                self._notices.cache_if_raised(func_name, e)
                refusal = "cache_if raised"
        # After the body ran, before deciding to store: a provisional global
        # this call moved must stop being folded.
        watched_moved = False
        rebound = self._purity.rebound_globals(func, watch_identities) if watch_identities else []
        if capture_watch is not NO_WATCH:
            alone = not inspect.iscoroutinefunction(func) and not other_thread_alive(None)
            watched_moved = self._purity.learn_mutating_captures(func, func_name, capture_watch, rebound, alone)
        if refusal is None and capture_watch is not NO_WATCH:
            changed = self._purity.moves_what_it_reads(func)
            if changed is not None:
                refusal = f"it changed in place {changed}, which it also reads, and a hit would not"
        if refusal is None and rebound:
            refusal = f"it bound an attribute of the global {rebound[0]!r} to a new object, which a hit would not do"
        if refusal is None and self._purity.refuses_identity_coupled(func_name, res):
            refusal = "the result is tied to the identity of an object in memory"
        if refusal is None and self._files.work_outlived_call(func_name, tracker):
            refusal = "work it handed to a thread or thread pool was still running when it returned"
        if refusal is None:
            # Before the check that what it read held still: a read that
            # cannot be checked is not a file that moved.
            refusal = never_fresh_reads(tracker, file_deps)
        if refusal is None and self._files.inputs_moved_during_call(func_name, tracker):
            refusal = "a file it read changed while it ran"
        # A watched value that moved is the drift guard's: it stops keying
        # it. Alone in the process the call itself moved it, and the entry
        # stays keyed on the state before the call; with other threads
        # running, one of them may have, and the result may come from the
        # new value: not stored.
        if refusal is None and inputs_moved is not None and (watched_moved or inputs_moved()):
            self._notices.warn_once(
                CashCacheStoreFailedWarning,
                func_name,
                "state_changed",
                f"@cash.cache on {func_name}: a global, class attribute or other program state its "
                f"key read changed while the call was running (another thread or task, or the call "
                f"itself, changed it). The "
                f"result was returned but not cached, because it cannot be told which value it "
                f"was computed from.",
                code="STORE-STATE-CHANGED",
                fix="nothing, if the state was reloaded on purpose (a config reload): the next call "
                "keys on the new value and caches normally. If calls overlap a writer all the time, "
                "pass the value in as an argument instead of reading it as a global.",
            )
            refusal = "a global or other state it read changed while it ran"
        stale_memo = getattr(tracker, "stale_memo_reads", None)
        if refusal is None and stale_memo:
            path = sorted(stale_memo)[0]
            refusal = (
                f"a memoised helper handed it data read from an earlier version of "
                f"{path}; a fresh process reads the file as it is now"
            )
            self._notices.warn_once(
                CashCacheStoreFailedWarning,
                func_name,
                "memo_stale",
                f"@cash.cache on {func_name}: a function it calls read {path} earlier in this process "
                f"and did not read it in this call, and the file has changed since. cash takes that "
                f"function for a memo (an lru_cache, a module dict, or an lru_cache under @cash.cache "
                f"itself) that handed the call the old version's data, so the result was returned but "
                f"not cached.",
                code="STORE-MEMO-STALE",
                fix="clear the memo when the file changes, or pass the path to the cached function as an "
                "argument so each call's read is recorded. If the function is no memo, read the file "
                "inside the cached call, where cash records it.",
            )
        stale_globals = getattr(tracker, "stale_memo_globals", None)
        if refusal is None and stale_globals:
            memo = sorted(stale_globals)[0]
            moved = ", ".join(sorted(stale_globals[memo]))
            refusal = (
                f"the lru_cache memo {memo} answered it from what it computed before {moved} changed; "
                f"a fresh process computes it with the value as it is now"
            )
            self._notices.warn_once(
                CashCacheStoreFailedWarning,
                func_name,
                "memo_stale_global",
                f"@cash.cache on {func_name}: {moved} changed after the functools.lru_cache memo {memo} "
                f"began holding answers, and the memo answered this call from what it computed earlier in "
                f"this process. That answer may come from the old value, so the result was returned but "
                f"not cached.",
                code="STORE-MEMO-STALE",
                fix=f"call {memo}.cache_clear() when what it reads changes, or pass the value to it as an "
                "argument, so the memo keys on it.",
            )
        unknown_memo = getattr(tracker, "unknown_memo_readers", None)
        if refusal is None and unknown_memo:
            refusal = (
                f"its helper {sorted(unknown_memo)[0]} read more files outside cached calls than cash "
                f"remembers, so the files a memo of it may have handed over cannot be named"
            )
        unresolved = getattr(tracker, "unresolved_dynamic", None)
        if refusal is None and unresolved:
            refusal = (
                f"a cached function it calls depends, through dynamic_depends_on=, on sources "
                f"nothing could record ({sorted(unresolved)[0]}), so nothing could tell when they change"
            )
        if refusal is None:
            refusal = self._unpicklable_source_refusal(func_name, recorded_sources(tracker))
        if refusal is None and self._files.code_moved_since_keyed(func, func_name):
            refusal = "its code changed on disk after this process keyed it"
        if refusal is None and observer is not None and observer.mock_called:
            # Wherever the mock sat -- below the library call the body makes,
            # or swapped in after the key's bindings were read -- the result
            # may be a test's fake, and the next real run would be served it.
            # Not waivable: no audit makes a fake the answer.
            refusal = "a unittest.mock object was called while it ran, so the result may be a test's fake"
        mutated = observer.mutated_args if observer is not None else None
        if refusal is None and mutated and self._registry.purity_mode(func_name) != "silent":
            # A hit returns the stored value and leaves the caller's object as
            # it was, where this call changed it: downstream of the call, the
            # program then differs between a hit and a miss (`a -= a.mean()`,
            # `rng.shuffle(a)`, `np.clip(..., out=a)`). Not
            # storing makes every call run, which is what the code means.
            # `assume_safe=True` is the audited opt-out.
            names = ", ".join(repr(n) for n in mutated)
            plural = "s" if len(mutated) > 1 else ""
            why = observer.unreplayable
            refusal = ArgumentRefusal(
                f"it changed its argument{plural} {names} in place, and a hit cannot replay it: {why}"
                if why
                else f"it changed its argument{plural} {names} in place, which a hit would not do",
                unreplayable=bool(why),
                once=isinstance(why, OnceReason) or observer.unknown_once,
            )
        if refusal is None and self._purity.refuses_identity_held(
            func, func_name, res, call_args, closure_check_budget(cost)
        ):
            refusal = "the result holds the id() of a live object, or a weak reference, which a hit would get wrong"
        split = split_by_a_hit(res) if refusal is None else None
        if split is not None:
            # ``return a, a[2:5]`` or ``return a, pl.Series(a)``: a hit copies
            # each part on its own, so a write to one stops reaching the other.
            part, other = split
            self._notices.warn_once(
                CashCacheStoreFailedWarning,
                func_name,
                "parts_shared",
                f"@cash.cache on {func_name}: {part} and {other} share memory, so a write to one "
                f"shows in the other. A cache hit would hand them back as separate "
                f"copies, where the write no longer shows, so the result was returned but not cached.",
                code="STORE-PARTS-SHARED",
                fix=f"return a copy of one of them (`{part}.copy()`, `pl.Series(a.copy())`) if the "
                "two need not share; if they must, do not cache the function.",
            )
            refusal = f"{part} and {other} share memory, which a hit would hand back apart"
        closures = closures_sharing({"result": res}, closure_check_budget(cost)) if refusal is None else None
        if closures is not None and not closures.finished:
            # A result too big to look through in the time: a function in it
            # past where the walk stopped could share a part with the rest.
            seconds = closure_check_budget(cost)
            self._notices.warn_once(
                CashCacheStoreFailedWarning,
                func_name,
                "closure_unchecked",
                f"@cash.cache on {func_name}: cash could not look through the whole result within "
                f"{seconds:.1f}s for a function whose closure holds another part of it, which a cache hit "
                "would hand back apart. The result was returned but not cached.",
                code="STORE-PARTS-UNCHECKED",
                fix="nothing, if the function is cheap: it runs every time. To cache it, return a smaller "
                "result, or its data without the objects that hold functions.",
            )
            refusal = "cash could not look through the whole result for a function sharing a part of it in time"
        elif closures is not None and closures.names:
            # ``return arr, lambda: arr``: a hit copies ``arr`` and keeps the
            # function, which cannot be pickled, by reference, so the
            # function no longer returns the array the caller holds.
            self._notices.warn_once(
                CashCacheStoreFailedWarning,
                func_name,
                "closure_shared",
                f"@cash.cache on {func_name}: the result holds a function whose closure holds another part "
                "of the result. A cache hit would copy that part and keep the function as it is, so the "
                "two would no longer share it; the result was returned but not cached.",
                code="STORE-PARTS-SHARED",
                fix="return the data the function reads, not the function, if they need not share; "
                "if they must, do not cache the function.",
            )
            refusal = "a function in the result closes over another part of it, which a hit would hand back apart"
        return refusal

    def _unpicklable_source_refusal(self, func_name: str, sources: DynamicSources | None) -> str | None:
        """Why the result is not stored when a cached function this call ran
        depends, through ``dynamic_depends_on=``, on a source that cannot be
        pickled with the entry, or None to store it.

        Only this process can ask such a source for its token, so the entry
        stays in RAM (`PersistencePolicy.decide`, ``process_local``). A
        backend with no RAM tier would write it where only this process can
        use it: not stored. Warned once either way, unless the backend keeps
        nothing past the process anyway."""
        if sources is None or sources.picklable:
            return None
        backend = self._backend_slot.backend
        if isinstance(backend, InMemoryBackend):
            return None
        kept = isinstance(backend, TieredBackend) and isinstance(backend.backends[0], InMemoryBackend)
        ids = sources.unpicklable_ids
        shown = ", ".join(ids[:3]) + (f" and {len(ids) - 3} more" if len(ids) > 3 else "")
        what = (
            "The result is kept in memory for this process only and not written to disk."
            if kept
            else "The result was returned but not cached."
        )
        self._notices.warn_once(
            CashCacheStoreFailedWarning,
            func_name,
            "untracked_source",
            f"@cash.cache on {func_name}: a cached function it calls depends on {shown} "
            f"through dynamic_depends_on=, and that source cannot be pickled, so a later "
            f"process could not ask it whether it changed. {what}",
            code="STORE-UNTRACKED-SOURCE",
            fix="make the source picklable (no open connection or lock held as an attribute: "
            "open it in state_token()), or call that function outside this one and pass its "
            "result in as an argument.",
        )
        if kept:
            return None
        return f"a cached function it calls depends on {ids[0]}, which cannot be pickled with the entry"

    def _result_ref(self, func_name: str, result: Any) -> list | None:
        """``["global" | "closure", name]`` when the body returns that sentinel (`sentinel_ref`)."""
        spec = self._registry.cached.get(func_name)
        if spec is None:
            return None
        return sentinel_ref(unwrapped(spec.func), result)

    def _held_refs(self, func_name: str, result: Any) -> list | None:
        """The sentinels the body names that *result* holds inside it (`identity_refs.find`)."""
        spec = self._registry.cached.get(func_name)
        if spec is None:
            return None
        named = held_sentinels(unwrapped(spec.func))
        return identity_refs.find(result, named) if named else None

    def _frozen_digest(self, func_name: str, result: Any) -> str | None:
        """*result*'s content hash, for a ``frozen=True`` function's frame,
        array or table: kept in its entry for whoever restores it
        (`FrozenResults.carry_digest`), and handed to this process's
        argument hasher now. Not hashed again by the consumer it is passed
        to, so the work moves rather than adds up when it is passed on."""
        if builtin_family_of(type(result)) not in _CARRIED_FAMILIES or not self._registry.is_frozen(func_name):
            return None
        if id(result) not in self._frozen.arrays and own_tag(result, "_cash_lineage_src") != LINEAGE_SRC_FROZEN:
            return None
        try:
            digest = builtin_hash(result)
        except Exception:  # noqa: BLE001 - a speedup: the consumer hashes it instead
            return None
        if digest is not None:
            self._frozen.carry_digest(result, digest)
        return digest

    def _warn_if_result_changed(
        self, func_name: str, cache_key: str, meta: CacheMetadata, file_deps: dict | None
    ) -> None:
        """CACHE-NONDETERMINISTIC when a key computed again gives a result
        whose content differs from the one this process stored under it.

        Only where both content hashes are already in hand, so a miss hashes
        nothing more: a ``frozen=True`` function's frame, array or table
        (`_frozen_digest`), stored earlier in this process and since evicted
        or cleared (a GONE miss). Not after a ttl, which says the source may
        change; nor when the files the call read, or a ``dynamic_depends_on=``
        source, differ from last time, since then the inputs did. With the
        same key and the same inputs a different result is a draw nothing
        seeded, or another input cash cannot see, and the stored value was
        one draw of it.
        """
        new = meta.content_digest
        if not new or meta.ttl or meta.dynamic_sources or meta.dynamic_resolvers:
            return
        cf = self._registry.cached.get(func_name)
        if cf is None or cf.allow_random:
            return
        prior = self._misses.outcome(cache_key)
        if not prior or not prior.get("digest") or prior["digest"] == new:
            return
        if prior.get("ttl") or prior.get("file_deps") != (file_deps or None):
            return
        reason = self._misses.pending_reason(cache_key)
        if reason is None or reason.kind is not MissKind.GONE:
            return
        self._notices.warn_once(
            CashRandomnessWarning,
            func_name,
            "_recomputed_differs",
            f"@cash.cache on {func_name}: computed again for the same arguments "
            f"and inputs after its entry was evicted or cleared, the result differs "
            f"from the one stored before. Something in the call is not "
            f"reproducible (an unseeded random draw, the clock, an input cash "
            f"does not see), so the value a hit returns is one draw of it.",
            code="CACHE-NONDETERMINISTIC",
            fix="seed what draws (random_state=<int>, np.random.seed(0)) or pass "
            "the changing input as an argument; or pass @cash.cache(allow_random=True) "
            "if any one of the results will do.",
        )

    def carry_digest(self, metadata: CacheMetadata, value: Any) -> None:
        """Hand a hit's stored content hash to the argument hasher
        (`FrozenResults.carry_digest`). Not for a result handed back as the
        variable that holds it (`restore_identity`): that object is what the
        variable holds now, not necessarily what was stored."""
        if metadata.content_digest and not metadata.result_ref:
            self._frozen.carry_digest(value, metadata.content_digest)

    def restore_identity(self, func_name: str, metadata: CacheMetadata, value: Any) -> Any:
        """What a hit hands back for *value*: the identity and flags the result had.

        A numpy array stored read-only is read-only again, and a sentinel
        stored as a module global or closure variable is that variable's
        object, when it still holds one of the same type (`CacheMetadata.result_ref`).
        """
        if metadata.read_only and _read_only_array(value) is False:
            try:
                value.flags.writeable = False
            except (AttributeError, ValueError):
                pass
        if metadata.held_refs:
            spec = self._registry.cached.get(func_name)
            if spec is not None:
                resolve = identity_refs.resolver(unwrapped(spec.func))
                value = identity_refs.put_back(value, metadata.held_refs, resolve)
        ref = metadata.result_ref
        if ref and len(ref) == 2:
            spec = self._registry.cached.get(func_name)
            if spec is not None:
                func = unwrapped(spec.func)
                kind, name = ref
                try:
                    if kind == "closure":
                        cells = dict(zip(func.__code__.co_freevars, func.__closure__ or ()))
                        current = cells[name].cell_contents
                    else:
                        current = func.__globals__[name]
                except (AttributeError, KeyError, ValueError):
                    return value
                if type(current) is type(value):
                    return current
        return value

    def _refuse_awaitable(self, func_name: str, res: Any) -> str:
        """CACHE-RETURNS-AWAITABLE: a sync function handed back a coroutine.

        ``@cash.cache`` over an ordinary sync wrapper (a retry or timing
        decorator) around an ``async def`` gets the coroutine, not its value:
        the wrapper is not a coroutine function, so the sync path ran and
        tried to pickle the coroutine on every call (STORE-FAILED, whose "return
        the data" fix does not apply). The body has not run yet -- the caller
        awaits it -- so nothing can be stored; the call goes through uncached.
        """
        kind = class_name(type(res))
        self._notices.warn_once(
            CashCacheIneffectiveWarning,
            func_name,
            "",
            f"@cash.cache on {func_name}: result not cached. It returned a {kind} "
            f"to await, not a value: the function under @cash.cache is a plain "
            f"(sync) function, typically a wrapper around an async def, so the "
            f"value is only produced after cash has returned.",
            code="CACHE-RETURNS-AWAITABLE",
            fix="put @cash.cache directly on the async def, under the wrapper: "
            "@retry above @cash.cache above async def.",
        )
        return f"it returned a {kind} to await, not a value"

    def attach_lineage(
        self,
        result: Any,
        cache_key: str,
        auto_file_deps: dict | None = None,
        ttl: int | None = None,
        func_name: str | None = None,
    ) -> None:
        """Tag *result* with its lineage hash, beside it (`cash.lineage_tag.set_tags`).

        Works with pandas, polars and modin frames and any other object that
        has a ``__dict__`` and takes a weak reference; the object itself is
        never changed.

        Skipped when the producer has a ``ttl``: a TTL'd value's identity is not
        captured by its cache key (the value changes over time while the key
        stays the same), so a downstream cached function keyed on the lineage
        hash would return a stale result after the upstream's TTL refresh. With
        no lineage hash, the downstream content-hashes the actual current value
        instead - correct, just without the large-value short-circuit.
        """
        if ttl is not None:
            return
        if type(result) in IMMUTABLE_PRIMS:
            # Nothing to attach and nothing worth sparing a hash of: under
            # CASH_DEBUG every int result logged "Cannot attach
            # _cash_lineage_hash to int".
            return
        frozen = self._registry.is_frozen(func_name)
        if frozen and type(result) in (list, tuple, dict):
            self._frozen.remember_container(result, func_name, lineage_hash(cache_key, auto_file_deps))
            return
        if frozen and class_name(type(result)) == "ndarray" and from_family(type(result), "numpy"):
            # An array cannot carry a tag, and read-only is a promise numpy
            # enforces: a write raises instead of going stale.
            try:
                self._frozen.remember_array(result, func_name)
            except (AttributeError, TypeError, ValueError):
                pass
            return
        if not frozen and UNTAGGABLE_TYPES.get(type(result)):
            return
        lineage = lineage_hash(cache_key, auto_file_deps)
        # Beside the value, never on it (`cash.lineage_tag.set_tags`): as
        # attributes the tags showed in the user's own data -- `vars()`,
        # a `__dict__`-based `==` or `repr`, the pickle -- and a function
        # returning its argument tagged the caller's object. Say who wrote
        # it: nothing will move this tag when the value is mutated, so
        # `ArgHasher.hash_payload` must not take it for the content -- unless
        # the function was declared frozen=True.
        tags = {
            "_cash_lineage_src": LINEAGE_SRC_FROZEN if frozen else LINEAGE_SRC_DECORATOR,
            "_cash_lineage_hash": lineage,
        }
        if func_name is not None:
            # Named in CACHE-NET-LOSS and KEY-FROZEN-MUTATED.
            tags["_cash_lineage_producer"] = func_name
        if set_tags(result, **tags):
            if frozen:
                # Proved unchanged from now on, where cash can (`FrozenResults.audit`).
                self._frozen.watch(result)
        else:
            if frozen:
                self._frozen.warn_has_no_effect(func_name, result)
            # Once per type, then never tried again: it logged on every call
            # returning a dict or an array, and meant nothing to the user
            # reading CASH_DEBUG.
            UNTAGGABLE_TYPES[type(result)] = True
            logger.debug(
                "results of type %s cannot carry a lineage tag, so a cached function taking one hashes its content",
                class_name(type(result)),
            )

    def store(self, request: StoreRequest, result: Any) -> bool:
        """Store *result* for *request*; True if a backend took it."""
        call, func_name = request.call, request.func_name
        cache_key, ttl = call.cache_key, call.ttl
        execution_time, body_seconds = request.execution_time, request.body_seconds
        dynamic = request.dynamic_sources
        try:
            serializer = PickleSerializer()

            # What a later hit saves is the BODY's time. The wall-clock cost
            # also holds cash's own work -- the first call's analysis, the key
            # -- which the next process pays again whether this entry exists
            # or not. Judged on wall-clock, a function that returns at once
            # would be persisted whenever a busy machine made that first-call
            # work cross the 0.1s floor.
            if body_seconds is not None:
                execution_time = body_seconds
            # The ttl the entry is WRITTEN with, a tier's default included: a
            # backend drops an expired entry on read, so the next miss can only
            # say "expired" -- rather than "evicted or cleared" -- if this
            # process and the stored-key record know it.
            ttl_declared = ttl is not None or None
            if ttl is None:
                ttl = self._backend_slot.tier_default_ttl()
            meta = CacheMetadata(
                key=cache_key,
                func_name=func_name,
                timestamp=time.time(),
                # The body's measured cost. ``TieredBackend`` reads this to
                # decide whether the value is expensive enough to promote past
                # RAM (otherwise the smart-persistence policy gates everything
                # at the 0.1s floor, and script runs that recompute the same
                # cheap value forever).
                execution_time=execution_time,
                # The body's own cost, so a later HIT can tell what it
                # actually saved. execution_time cannot answer that: it is
                # measured from the top of the wrapper and includes the
                # key hashing whose worth is the question.
                body_seconds=body_seconds,
                saves_seconds=request.saves_seconds,
                first_call=request.first_call,
                serializer_cls=type(serializer),
                ttl=ttl,
                ttl_declared=ttl_declared,
                args_hash=call.args_hash,
                # Every argument's hash, when ``key=`` decided ``args_hash``:
                # a later hit whose arguments differ was matched by it, which
                # explain() says. Parameters left out with ``ignore=`` are
                # never hashed, so there is nothing to record for them.
                call_args_hash=(
                    call.call_args_hash
                    if getattr(getattr(self._registry.cached.get(func_name), "arg_key", None), "key_fn", None)
                    is not None
                    else None
                ),
                state_hash=call.state_hash,
                # Each entry: path -> {'mtime': float, 'size': int}.
                # Validated on subsequent get() via FileDeps.auto_file_deps_fresh.
                auto_file_deps=request.auto_file_deps or None,
                rng_replay=request.rng_replay or None,
                # Decorating a function IS the decision to cache it, however
                # quick it is. The compute floor belongs to the notebook, where
                # cash caches every statement by itself; here it meant a script
                # run twice recomputed everything, which reads as "cash does
                # not cache".
                # Size caps and the tiers' own refusals still apply.
                decorator_entry=True,
                # A SEPARATE promise: the stored value is what the next call
                # hands back, so the RAM tier refuses one it cannot copy rather
                # than sharing it. Not for a `frozen=True` function: declaring
                # a result frozen says it is not modified, and handing the same
                # object back is what that promises for a result no pickle can
                # copy at all. Kept apart from `decorator_entry`, so that
                # `frozen=True` does not look undecorated to the rate ceiling
                # and lose disk persistence.
                copy_required=not self._registry.is_frozen(func_name),
                frozen=self._registry.is_frozen(func_name) or None,
                read_only=_read_only_array(result) or None,
                content_digest=self._frozen_digest(func_name, result),
                result_ref=(result_ref := self._result_ref(func_name, result)),
                held_refs=None if result_ref else self._held_refs(func_name, result),
                # The non-file sources its cached callees resolved, with their
                # tokens: a lookup asks them again (`dynamic_sources_fresh`).
                dynamic_sources=(dynamic.records or None) if dynamic is not None else None,
                dynamic_resolvers=(dynamic.resolver_records or None) if dynamic is not None else None,
                process_local=True if dynamic is not None and not dynamic.picklable else None,
                code_trace=[list(item) for item in request.code_trace] if request.code_trace is not None else None,
                env_reads=request.env_reads,
                warned_under=request.warned_under,
                lib_reads=[list(item) for item in request.lib_reads] if request.lib_reads else None,
                shared_result=request.shared_result,
                args_left=sorted(request.args_left) if request.args_left else None,
                **(request.manifest or {}),
            )

            # Kept, not a temporary: TieredBackend writes back where the value
            # landed, and "RAM only" is the answer to the next process's miss.
            meta_dict = meta.to_dict()
            if dynamic is not None:
                self._store_sources(dynamic)
            stored = (
                ArgumentsLeft(
                    ResultIsArgument(request.result_is) if request.result_is else result,
                    request.args_left,
                    request.args_reads,
                )
                if request.args_left
                else result
            )
            self._backend_slot.backend.set(cache_key, stored, meta_dict, serializer=serializer)
            call.stored_in = (
                None
                if meta_dict.get("result_ref") or meta_dict.get("held_refs") or meta_dict.get("args_left")
                else meta_dict.get("storage")
            )
            if dynamic is not None:
                remember_sources(cache_key, dynamic)
            # A tiered backend catches each tier's failure so one bad tier
            # cannot break a call; it reports them here instead, and a result
            # nothing could store is a STORE-FAILED like any other.
            store_errors = meta_dict.get("store_errors")
            if store_errors and not [t for t in (meta_dict.get("storage") or []) if t != "RAM"]:
                raise _store_error(store_errors)
            not_persisted = not_persisted_reason(meta_dict) or request.chunks_not_persisted
            self._warn_if_result_changed(func_name, cache_key, meta, request.auto_file_deps)
            self._misses.remember_outcome(
                cache_key,
                {
                    "stored_at": time.time(),
                    "ttl": ttl,
                    "not_persisted": not_persisted,
                    # For `_warn_if_result_changed`: what this result was, and
                    # the files it was computed from.
                    "digest": meta.content_digest,
                    "file_deps": request.auto_file_deps or None,
                },
            )
            ledger = functools.partial(self._misses.flat_ledger, func_name)
            if not_persisted is None:
                self._stored_keys.note_stored(func_name, cache_key, ttl, ledger)
            else:
                self._stored_keys.note_ram_only(func_name, cache_key, not_persisted, ledger)
            return True
        except Exception as e:  # noqa: BLE001 - a failed store must never fail the call
            # Not only I/O errors: a bare FileBackend or SQLiteBackend pickles
            # on this thread, and pickle raises AttributeError for a local
            # object and whatever a __reduce__ raises. The body has run; its
            # result goes back to the caller whatever happens here.
            self._misses.note_not_stored(cache_key, "the backend refused the write", func_name)
            backend_name = class_name(type(self._backend_slot.backend))
            self._notices.warn_once(
                CashCacheStoreFailedWarning,
                func_name,
                "",
                f"@cash.cache on {func_name}: backend {backend_name} failed to store "
                f"result ({class_name(type(e))}: {e}). Compute succeeded, nothing was "
                f"stored, and the next call recomputes.",
                code="STORE-FAILED",
                fix=REDUCER_NOT_RUN_FIX if isinstance(e, ReducerNotRun) else STORE_FAILED_FIX,
            )
            return False

    def _warn_cache_if_bypassed(self, spec: CachedFunction) -> None:
        """One-shot: the result outgrew a single chunk, so cache_if cannot run.

        Applying it would mean materializing every chunk back into memory,
        undoing the bound that chunking exists to provide.

        The fix line says **raise** the thresholds, and that direction is
        load-bearing. ``cache_if`` is consulted only in the ``chunk_index == 0``
        branch of ``ResultStore.stream_and_store`` -- the whole result fit one chunk -- and
        this fires at ``chunk_index == 1``, once it did not. Lowering the
        thresholds would produce more chunks and so guarantee the very bypass
        it is warning about.
        """
        self._notices.warn_once(
            CashCacheIneffectiveWarning,
            spec.name,
            "",
            f"@cash.cache on {spec.name}: the result exceeded a single chunk "
            f"(chunk_max_items={spec.chunk_max_items}, "
            f"chunk_max_bytes={spec.chunk_max_bytes}), so it was cached without "
            f"cache_if ever being consulted.",
            code="CACHE-IF-BYPASSED",
            fix="raise chunk_max_items / chunk_max_bytes above the size this "
            "result reaches, or return a list instead of an iterator, so "
            "the whole result arrives in one piece for the predicate to "
            "see.",
        )

    def stream_and_store(self, source: Iterator[Any], spec: CachedFunction, call: Call, run: BodyRun) -> Iterator[Any]:
        """Yield the producer's items as they come, and cache once it ends.

        Three things have to hold at once, and they are why this is not simply
        a `yield` added to a drain-then-store loop:

        **The tracker watches production, never consumption.** A generator's
        file reads happen while it is consumed, so the tracker has to be live
        across `next()`; leaving it live across the caller's `yield` would
        attribute the CALLER's reads to this function. It is entered once and
        suspended around each yield, which records the producer's lazy reads
        and nothing else.

        **Nothing is stored unless the producer ran to exhaustion.** A caller
        that breaks out, or a producer that raises, leaves no entry -- a
        truncated result under the full result's key is a wrong answer, not a
        slow one. Chunks already flushed are removed on the way out. The cost
        is real and accepted: a caller that takes two items leaves no entry.

        **Time is the producer's, not the wall clock.** Only the spans inside
        `next()` are summed, so a slow consumer cannot inflate the number the
        persistence decision reads.

        **Each stream writes its own chunks.** Two streams of one key overlap
        whenever two callers miss before either finishes (two threads, two
        requests, ``zip(gen(6), gen(6))``). Under shared chunk names the one
        that stops early would delete chunks the finished one stored, and two
        finished ones would store a result mixing chunks of both runs. So chunk
        names carry a stream id the manifest records (`chunk_prefix`): the
        manifest written last names a complete run of its own, and cleaning up
        touches only what this stream wrote.
        """
        tracker, observer = run.tracker, run.observer
        stream = secrets.token_hex(8)
        chunks = _ChunkStream(chunk_prefix(call.cache_key, stream), stream)
        committed = False
        returned: Any = None
        # Set when the stream ends at a `yield`: the caller closed it, threw
        # into it, or the garbage collector finalized it, at whatever point
        # some other code was running. The context then holds the CALLER's
        # tracker and observer, and resetting this stream's tokens there would
        # rewind them: a collection inside another cached call switched that
        # call's tracker off, and the file it read next was left out of its
        # key (a stale hit after the file changed).
        dropped = False

        try:
            # Entered ONCE. Per item we only suspend around the `yield`, which
            # is a ContextVar swap; `__enter__` reinstalls patches and rechecks
            # the import hook, which costs microseconds per item.
            tracker.__enter__()
            try:
                observer.__enter__()
                try:
                    while True:
                        started = _perf_counter()
                        try:
                            item = next(source)
                        except StopIteration as stop:
                            chunks.produced_seconds += _perf_counter() - started
                            # What `yield from` evaluates to: the caller gets it
                            # now, and a replay hands it back from the manifest.
                            returned = stop.value
                            break
                        chunks.produced_seconds += _perf_counter() - started
                        self._buffer_item(spec, call, chunks, item)

                        # The caller's own reads and effects are its own.
                        tracker_token = tracker.suspend()
                        observer_token = observer.suspend()
                        try:
                            yield item
                        except BaseException:
                            dropped = True
                            raise
                        observer.resume(observer_token)
                        tracker.resume(tracker_token)
                finally:
                    _leave(observer, dropped)
            finally:
                _leave(tracker, dropped)

            self._finish_stream(spec, call, run, chunks, returned)
            committed = True
            return returned
        finally:
            if not committed:
                self._drop_orphan_chunks(chunks)

    def _drop_orphan_chunks(self, chunks: _ChunkStream, _finalizing: Callable[[], bool] = sys.is_finalizing) -> None:
        """Delete the chunks an abandoned or failed stream wrote: no manifest
        names them. Best effort -- a killed process can still leave some
        behind, and so does a stream closed while the interpreter shuts down
        (its modules half torn down: a failed delete's own log line raised,
        logging's lock already gone). *_finalizing* is bound when this is
        defined, for the same reason."""
        if _finalizing():
            return
        for index in range(chunks.written):
            try:
                self._backend_slot.backend.delete(f"{chunks.prefix}:chunk_{index}")
            except Exception:  # noqa: BLE001 - cleanup must not raise
                logger.debug("[CORE] could not drop orphan chunk %d", index)

    def _buffer_item(self, spec: CachedFunction, call: Call, chunks: _ChunkStream, item: Any) -> None:
        """Add a streamed *item* to the open chunk, writing the chunk once it is full.

        The item as it is NOW, not a live reference pickled at the chunk's
        end: by then the caller may have edited it (`for row in rows():
        row.append(...)`) or the producer refilled it (a reused buffer), and
        every hit replayed that edit. The caller still gets the object itself.
        """
        snapshot = _snapshot(item)
        chunks.buffer.append(snapshot)
        chunks.buffer_bytes += estimate_object_size(snapshot)
        chunks.total_items += 1
        if len(chunks.buffer) >= spec.chunk_max_items or chunks.buffer_bytes >= spec.chunk_max_bytes:
            self._flush_chunk(spec, call, chunks)

    def _flush_chunk(self, spec: CachedFunction, call: Call, chunks: _ChunkStream) -> None:
        """Write the open chunk as the stream's next one and start a new one."""
        if chunks.written == 1 and spec.cache_if is not None:
            self._warn_cache_if_bypassed(spec)
        chunks.not_persisted = chunks.not_persisted or self._write_one_chunk(
            chunks.prefix,
            chunks.written,
            chunks.buffer,
            spec.name,
            ttl=call.ttl,
            execution_time=chunks.produced_seconds,
        )
        chunks.buffer = []
        chunks.buffer_bytes = 0
        chunks.written += 1

    def _finish_stream(
        self, spec: CachedFunction, call: Call, run: BodyRun, chunks: _ChunkStream, returned: Any
    ) -> None:
        """After the producer ran to exhaustion: the post-call checks, then the
        last chunk and the manifest that names the stream's chunks."""
        func_name = spec.name
        tracker, observer = run.tracker, run.observer
        with call_polars(call.polars_args), content_only(call.by_content):
            self._purity.check_argument_mutation(
                func_name, *(call.checked or (call.args, call.kwargs)), call.call_args_hash, observer
            )
        self._purity.check_bound_mutation(func_name, observer)
        self._purity.report_observed_effects(func_name, observer)
        self._files.credit_remembered_reads(func_name, tracker, call.args, call.kwargs)
        self._files.warn_unrecorded_reads(func_name, tracker)
        self._files.warn_unseen_native_reads(func_name, tracker)
        auto_file_deps = snapshot_tracked_deps(tracker, plain_getattr(spec.func, "__module__", None))

        if chunks.written == 0:
            # Everything fit in one chunk, so cache_if can still see the
            # whole result -- it gates STORAGE, never what the caller
            # already received.
            refusal = self.refusal(
                None,
                func_name,
                chunks.buffer,
                run.rng_new,
                spec.cache_if,
                tracker,
                observer=observer,
                cost=chunks.produced_seconds,
                file_deps=auto_file_deps,
                call_args=(call.args, call.kwargs),
            )
            if refusal is not None:
                self._misses.note_not_stored(call.cache_key, refusal, func_name)
                return
            if chunks.buffer:
                chunks.not_persisted = self._write_one_chunk(
                    chunks.prefix, 0, chunks.buffer, func_name, ttl=call.ttl, execution_time=chunks.produced_seconds
                )
            # An empty iterator still gets a zero-chunk manifest, so a
            # hit returns empty instead of recomputing.
            n_chunks = 1 if chunks.buffer else 0
        else:
            if chunks.buffer:
                self._flush_chunk(spec, call, chunks)
            n_chunks = chunks.written
        self._store_chunked_manifest(
            StoreRequest(
                call,
                func_name,
                execution_time=chunks.produced_seconds,
                auto_file_deps=auto_file_deps,
                chunks_not_persisted=chunks.not_persisted,
                dynamic_sources=recorded_sources(tracker),
                # Its body ran as the caller iterated, unrecorded: a key
                # that left the code of module data's classes to a trace
                # is checked on that code in full (`CallRunner._closure_check`).
                code_trace=call.closure_check,
            ),
            {"n_chunks": n_chunks, "total_items": chunks.total_items, **_returned(returned)},
            chunks.stream,
        )

    def _store_sources(self, dynamic: DynamicSources) -> None:
        """Store each source too large for a caller's entry once, under its
        `source_key`, unless an earlier caller stored it already. Written
        before the entry: an entry is never there without what it names.
        One that goes later (evicted, or not written) makes its callers miss.
        No ttl of its own: entries with different ttls may name it."""
        backend = self._backend_slot.backend
        for digest, data in dynamic.blobs.items():
            key = source_key(digest)
            if backend.peek_metadata(key) is not None:
                continue
            serializer = PickleSerializer()
            metadata = CacheMetadata(
                key=key,
                timestamp=time.time(),
                serializer_cls=type(serializer),
                # Goes where the entries naming it go (`_write_one_chunk`).
                decorator_entry=True,
                copy_required=False,
            ).to_dict()
            backend.set(key, data, metadata, serializer=serializer)

    def _write_one_chunk(
        self,
        prefix: str,
        chunk_index: int,
        chunk_buffer: list[Any],
        func_name: str,
        ttl: int | None = None,
        execution_time: float = 0.0,
    ) -> str | None:
        """Write a single chunk to the backend; why it stayed in RAM, if it did.

        The chunk's metadata is minimal - the authoritative manifest
        lives at the canonical cache_key. We need *some* metadata for
        the serializer to round-trip correctly; the timestamp and the
        key are enough. We also propagate the manifest's ``ttl`` so
        ``Cash.cleanup()`` (without a ``max_age`` argument) can reclaim
        expired chunks alongside the expired manifest.

        *prefix* is the stream's `chunk_prefix`.
        """
        chunk_key = f"{prefix}:chunk_{chunk_index}"
        serializer = PickleSerializer()
        chunk_metadata = CacheMetadata(
            key=chunk_key,
            timestamp=time.time(),
            serializer_cls=type(serializer),
            execution_time=execution_time,
            ttl=ttl,
            # A chunk is not a result whose worth is decided on its own: it is
            # part of a decorated result, and goes where that result goes.
            # Judged by the compute floor instead, on the time produced so
            # far, the early chunks of a quick generator stayed in RAM while
            # its manifest reached disk, and every later process found the
            # entry incomplete and recomputed it.
            decorator_entry=True,
            # The replay hands out the chunk's items: a copy, as for any
            # decorated result (`ResultStore.store`).
            copy_required=not self._registry.is_frozen(func_name),
        ).to_dict()
        try:
            self._backend_slot.backend.set(chunk_key, chunk_buffer, chunk_metadata, serializer=serializer)
            # A tiered backend reports a tier's failure on the metadata
            # instead of raising (`ResultStore.store`).
            store_errors = chunk_metadata.get("store_errors")
            if store_errors and not [t for t in (chunk_metadata.get("storage") or []) if t != "RAM"]:
                raise _store_error(store_errors)
        except Exception as e:  # noqa: BLE001 - as in `ResultStore.store`: the stream goes on
            backend_name = class_name(type(self._backend_slot.backend))
            self._notices.warn_once(
                CashCacheStoreFailedWarning,
                chunk_key,
                "",
                # NOT "you will get a truncated iterator". ``CallRunner._chunks_are_intact``
                # probes every chunk and turns a manifest with a hole into a
                # MISS, on both read paths, so the cost is a permanent recompute
                # rather than a short answer.
                f"@cash.cache: backend {backend_name} failed to store "
                f"chunk {chunk_index} of {prefix} ({class_name(type(e))}: {e}), "
                f"so the entry can never be read back and every later call "
                f"recomputes it.",
                code="STORE-CHUNK-FAILED",
                fix="clear the entry with f.cache_clear() before anything reads "
                "it, then fix the write the exception names.",
            )
            return None
        return not_persisted_reason(chunk_metadata)

    def _store_chunked_manifest(self, request: StoreRequest, manifest_data: dict[str, Any], stream: str) -> None:
        """Write the manifest entry for a chunked iterator at the call's key.

        The value stored at the key is the manifest dict (``n_chunks``,
        ``total_items``), stored as any decorated result is
        (`ResultStore.store`): the same persistence rules, and the same record
        of where it landed. Its metadata flags the entry as chunked so the
        hit path knows to use ``ChunkedCachedIterator``, and names the
        *stream* whose chunks it covers. The chunks of the manifest it
        replaces are deleted once it is written: nothing names them any more.
        """
        cache_key = request.call.cache_key
        replaced = self._replaced_stream(cache_key, stream)
        stored = self.store(
            dataclasses.replace(
                request,
                # The producer's time is all body: only the spans inside `next()`.
                body_seconds=request.execution_time,
                manifest={
                    "iterator_storage": "chunked",
                    "n_chunks": manifest_data["n_chunks"],
                    "chunk_stream": stream,
                },
            ),
            manifest_data,
        )
        if stored and replaced is not None:
            self._drop_chunks(*replaced)

    def _replaced_stream(self, cache_key: str, stream: str) -> tuple[str, int] | None:
        """The chunk prefix and count of the manifest at *cache_key* that a
        manifest for *stream* is about to replace, if there is one."""
        try:
            previous = self._backend_slot.backend.get_metadata(cache_key)
        except Exception:  # noqa: BLE001 - a lookup for cleanup must not fail a store
            return None
        if not previous or previous.get("iterator_storage") != "chunked":
            return None
        old = previous.get("chunk_stream")
        if not old or old == stream:
            return None
        return chunk_prefix(cache_key, old), int(previous.get("n_chunks") or 0)

    def _drop_chunks(self, prefix: str, n_chunks: int) -> None:
        """Delete the chunks a replaced manifest named. Best effort: a chunk
        left behind is unreferenced, and a reader still replaying it
        recomputes the rest (`ChunkedCachedIterator`)."""
        for index in range(n_chunks):
            try:
                self._backend_slot.backend.delete(f"{prefix}:chunk_{index}")
            except Exception:  # noqa: BLE001 - cleanup must not raise
                logger.debug("[CORE] could not drop replaced chunk %d of %s", index, prefix)


def _leave(
    scope: Any,
    dropped: bool,
    _copy_context: Callable[[], contextvars.Context] = contextvars.copy_context,
    _finalizing: Callable[[], bool] = sys.is_finalizing,
) -> None:
    """Exit a stream's tracker or observer *scope*.

    A stream *dropped* at a ``yield`` leaves in a copy of the context: its
    bookkeeping ends as usual, and the caller's context, which holds the
    caller's own tracker and observer, is left as it is (`reset_in_any_context`
    sets the restored value in the copy).

    A stream still open when the interpreter shuts down is closed while the
    modules are torn down, their globals (``contextvars`` here, ``sys.meta_path``
    in the reader patches) already None: nothing is left to restore then, so
    what fails is let go. The helpers are bound when this is defined.
    """
    try:
        if dropped:
            _copy_context().run(scope.__exit__, None, None, None)
        else:
            scope.__exit__(None, None, None)
    except Exception:
        if not _finalizing():
            raise
