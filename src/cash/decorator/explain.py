"""Why a call hit or missed: the miss reasons, `CacheExplanation`, and the
descriptions of what changed."""

from __future__ import annotations

import functools
import hashlib
import inspect
import os
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, NamedTuple

from .._active import EXPLAINING as _EXPLAINING
from .._memo import STATE_LEDGERS, LruMemo
from .._type_memo import class_name
from .._user_attrs import named_attr, plain_getattr
from ..backends._base import ttl_expired, written_at
from ..data_source import DataSource
from ..dependency_state import STATE_LEDGER
from ..tracking.file_dep_snapshot import dep_is_fresh, dep_path_for_this_process
from .arg_hashing import unhashable_arg_fix
from .cache_metadata import CacheMetadata
from .cached_function import CachedFunction
from .call_state import BuiltKey, KeyBuildFailed, UnhashableArgs, UnhashableDefault
from .iterators import is_one_shot_iterator
from .stored_keys import NOT_STORED_MARK

if TYPE_CHECKING:
    from ..config.schema import CashConfig
    from .arg_hashing import ArgHasher
    from .backend_slot import BackendSlot
    from .frozen import FrozenResults
    from .registry import FunctionRegistry
    from .runtime import CallRunner, KeyBuilder
    from .stored_keys import StoredKeyRecord

# Reason codes returned by `Explainer.explain` / ``f.explain(...)``.
# Kept as module-level constants so external code can match against them
# without string-typo risk: ``if e.reason == EXPLAIN_HIT: ...``.
EXPLAIN_HIT = "hit"
EXPLAIN_KEY_UNCOMPUTABLE = "key_uncomputable"
EXPLAIN_NO_ENTRY = "no_entry"
EXPLAIN_TTL_EXPIRED = "ttl_expired"
EXPLAIN_FILE_CHANGED = "file_changed"
EXPLAIN_DISABLED = "disabled"


def _shown(key: str, value: Any) -> Any:
    """A detail as `CacheExplanation` prints it. ``details`` keeps the
    numbers: a time as seconds since the epoch, a duration as a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if key == "cached_at":
        try:
            return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(value)) + " (local time)"
        except (OverflowError, OSError, ValueError):
            return value
    if isinstance(value, float) and (key.endswith("_seconds") or key == "execution_time_saved"):
        return f"{value:.3g} s"
    return value


@dataclass(frozen=True)
class CacheExplanation:
    """Why a specific call would hit or miss the cache *right now*.

    Returned by ``f.explain(*args, **kwargs)`` on any ``@cash.cache``-wrapped
    function. Inspecting an explanation does NOT mutate stats, call the
    underlying function, or write to the backend - it only reads what the
    cache already knows.

    Attributes:
        would_hit: True if the next call with these args would return a
            cached value (without recomputing).
        reason: Short stable string identifying the outcome. One of:
            ``"hit"``, ``"key_uncomputable"``, ``"no_entry"``,
            ``"ttl_expired"``, ``"file_changed"``, ``"disabled"``.
        func_name: Module-qualified name of the cached function.
        cache_key: The cache key computed for these args, or ``None``
            when key generation failed (``reason == "key_uncomputable"``).
        details: Reason-specific extras. Common keys:

            * ``hit``: ``cached_at`` (unix ts), ``execution_time_saved`` (s),
              ``cache_age_seconds``, and ``matched_by`` when ``key=`` or
              ignored parameters gave these arguments the key of a call
              with other arguments.
            * ``key_uncomputable``: ``arg_type`` (qualname or ``"<unknown>"``),
              ``error`` (exception type+message), ``hint``.
            * ``no_entry``: ``hint``, and ``why`` -- what this process
              knows about the key: never stored and why, stored and since
              evicted, or which part of the key moved since the last call
              (``new arguments``, ``code or state changed``, ...); for a
              code change, ``changed`` (what changed: ``helper
              ticks._parse changed``), and when that is code the function
              calls, a ``hint`` naming the call whose result it could be
              passed instead.
            * ``ttl_expired``: ``ttl_seconds``, ``age_seconds``, ``cached_at``
              when the decorator's ttl ran out; ``why`` when the entry
              expired under the ttl it was written with.
            * ``file_changed``: ``changed_files`` (dict of path -> reason),
              ``file_deps``.
            * ``file_deps`` (on ``hit`` and ``file_changed``): every file the
              entry recorded, with the fingerprint it was checked against.

    ``entry_id`` is the id ``cash inspect --function`` lists and
    ``cash clear --entry`` accepts. ``cache_dir`` is the directory the answer
    was read from (None for a cache with no directory): a nested
    ``pyproject.toml`` can point one project's functions at another cache,
    and an answer that does not say which one it read cannot show that.
    """

    would_hit: bool
    reason: str
    func_name: str
    cache_key: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    cache_dir: str | None = None

    @property
    def entry_id(self) -> str | None:
        """The id `cash inspect` lists and `cash clear --entry` takes."""
        return entry_id_of(self.cache_key) if self.cache_key else None

    def __str__(self) -> str:
        verdict = "HIT" if self.would_hit else "MISS"
        lines = [f"[{verdict}] {self.func_name} - {self.reason}"]
        if self.cache_dir:
            lines.append(f"  cache_dir: {self.cache_dir}")
        if self.cache_key:
            lines.append(f"  cache_key: {self.cache_key}")
            lines.append(f"  entry_id: {self.entry_id}")
        for k, v in self.details.items():
            if isinstance(v, dict):
                lines.append(f"  {k}:")
                for kk, vv in v.items():
                    lines.append(f"    {kk}: {vv}")
            else:
                lines.append(f"  {k}: {_shown(k, v)}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.__str__()


class MissKind(str, Enum):
    """Why a call missed: what the summary and ``cache_info()`` count.

    A ``str`` so that it counts, compares and prints as the words below.
    """

    FIRST = "no entry yet"
    ARGS = "new arguments"
    CODE = "code or state changed"
    DYNAMIC = "dynamic dependency changed"
    FILE = "file changed"
    TTL = "ttl expired"
    NOT_STORED = "not stored last time"
    GONE = "entry gone"
    INCOMPLETE = "entry incomplete"
    UNHASHABLE = "unhashable argument"
    KEY_FAILED = "key could not be built"
    MOCKED = "a helper is a mock"
    UNWALKABLE = "helpers could not all be keyed"
    HANDED = "handed a function that changes state"
    SCOPE_WRITE = "rebinds or changes a global or captured variable"
    UNTRACKABLE = "code picked by a run-time name"
    TRACE = "code picked by a run-time name changed"
    #: The trace kept beside the key (`code_trace`) saw code the call ran
    #: change, for a call that picks no code by name.
    RAN = "code the call ran changed"
    UNREAD_MODULE = "imports a module cash cannot read before it is loaded"
    ENVIRONMENT = "environment variable changed"
    WARNINGS = "warnings setting changed"
    LIBRARY = "library setting changed"
    RAISED = "raised"

    __str__ = str.__str__
    __format__ = str.__format__
    __hash__ = str.__hash__


_CODE_CHANGED = "the function's code, a helper it calls, or a value it reads changed"

#: A GONE miss the size cap's notes account for (`eviction_log`).
_EVICTED = "evicted to make room when the disk cache reached its size cap"


class MissReason(NamedTuple):
    """One miss: its kind, the detail the per-call line and explain() give,
    and for a code change, what changed (which the summary tallies)."""

    kind: MissKind
    detail: str = ""
    changed: str | None = None
    #: For an entry a size cap evicted, its `EvictionNote`.
    evicted: Any = None
    #: For a code change inside a helper or a cached function the body
    #: calls: the name the body calls it by ("" when cash cannot tell),
    #: for explain()'s pass-the-data-in hint (`callee_to_pass_in`).
    lift: str | None = None
    #: For an UNTRACKABLE reason from `FunctionRegistry.refresh_helper_bindings`:
    #: every run-time lookup is one by name, so the call is keyed and served
    #: on a trace of what it ran (`code_trace`), not run uncached.
    traced: bool = False

    @property
    def text(self) -> str:
        return f"{self.detail} -- {self.changed}" if self.changed else self.detail

    def __str__(self) -> str:
        return f"{self.kind}: {self.text}" if self.text else str(self.kind)


#: What each link of the state chain folds (`KeyBuilder.build`), for a
#: change that no named part of the ledger accounts for.
_STATE_STAGES = (
    "its code",
    "a variable it captures",
    "a parameter default",
    "the instance or values it is bound to",
    "a global it reads",
    "the random-seed epoch",
    "the environment it reads",
    "the class of an argument",
    "a function or class passed as an argument",
)


#: `file_dep_is_fresh` reason codes, as the miss reason and explain() say them.
STALE_REASON_TEXT = {
    "unreadable": "file missing",
    "missing": "file missing",
    "unrecorded": "no usable snapshot of it was recorded",
    "size": "size changed",
    "content": "content changed",
    "mtime": "mtime changed",
    "appeared": "a file the call looked for and did not find now exists",
    "vanished": "a file or folder the call checked for is no longer there",
    "unresolved": "the file was read but could not be stat'ed, so it is never proven fresh",
    "remote-changed": "remote object changed",
    "remote-unresolved": "remote object could not be checked",
}


#: How many keys' store outcomes to remember. It explains the recent past;
#: a long-running service does not need the whole history to do that.
STORE_OUTCOMES_MAX = 4096


def same_file_key(path: str) -> str:
    """One spelling per file: the tracker can record a file under the relative
    path the code opened it by AND its absolute path, which would list it
    twice."""
    try:
        return os.path.normcase(os.path.realpath(path))
    except (OSError, ValueError, TypeError):
        return path


def relative_twins(deps: dict[str, Any] | None) -> dict[str, str]:
    """``{relative path: absolute path}`` for each read recorded twice.

    A read by a relative path records the path as written beside the file it
    resolved to (``FileAccessTracker._unresolved_spelling``), so a chdir is
    seen. Both name one file, and a listing showed it twice
    (``reads: /abs/prices.csv, prices.csv``) and a miss reason named one file
    by either spelling, whichever came first. Paired without the cwd, which
    in ``cash inspect`` is not the call's: the absolute path ends with the
    relative one, and the two records agree on the file (device and inode,
    else content hash) where both say.
    """
    if not deps:
        return {}
    absolute: dict[str, list[str]] = {}
    for path in deps:
        if os.path.isabs(path):
            absolute.setdefault(os.path.basename(path), []).append(path)
    twins: dict[str, str] = {}
    for path, rec in deps.items():
        if os.path.isabs(path) or not isinstance(rec, dict):
            continue
        tail = os.path.normcase(os.path.normpath(path))
        for other in absolute.get(os.path.basename(path), ()):
            if not os.path.normcase(other).endswith(os.sep + tail):
                continue
            twin = deps[other]
            if not isinstance(twin, dict) or not _same_record(rec, twin):
                continue
            twins[path] = other
            break
    return twins


def _same_record(a: dict[str, Any], b: dict[str, Any]) -> bool:
    for fields in (("dev", "ino"), ("hash",)):
        if all(a.get(f) is not None and b.get(f) is not None for f in fields):
            return all(a[f] == b[f] for f in fields)
    return True


def describe_file_deps(deps: dict[str, Any] | None) -> dict[str, str]:
    """``{path: fingerprint}`` for the files an entry recorded, readably."""
    out: dict[str, str] = {}
    seen: set[str] = set()
    twins = relative_twins(deps)
    for path, rec in (deps or {}).items():
        if path in twins:
            continue  # listed under its absolute path
        same = same_file_key(path)
        if same in seen:
            continue
        seen.add(same)
        if not isinstance(rec, dict):
            out[path] = str(rec)
            continue
        if rec.get("absent"):
            out[path] = "absent when read"
            continue
        if "present" in rec:
            kind = {"file": "a file", "dir": "a folder"}.get(rec["present"], "there")
            out[path] = f"checked for: {kind}" if kind != "there" else "checked for: there"
            continue
        if rec.get("unresolved") and not rec.get("remote"):
            out[path] = "could not be stat'ed; never fresh"
            continue
        parts = ["remote"] if rec.get("remote") else []
        if rec.get("size") is not None:
            parts.append(f"{rec['size']} bytes")
        if rec.get("hash"):
            parts.append(f"hash {str(rec['hash'])[:12]}")
        out[path] = ", ".join(parts) or "recorded"
    return out


#: The ledger labels of how the arguments are keyed (``ArgKey``), as
#: ``KeyBuilder._fold_key_function`` notes them.
_IGNORED_LABEL = "ignored parameters "
_KEY_FN_LABEL = "key= function "


def _ignored(label: str) -> str:
    names = label[len(_IGNORED_LABEL) :]
    return ("parameters " if "," in names else "parameter ") + names


def _argument_key_phrases(gone: list[str], added: list[str]) -> list[str]:
    """Say a change to ``ignore=`` or ``key=`` as one, and take its labels
    out of *gone* and *added*: they decide which arguments the key reads,
    so a change re-keys every call, and "it now uses ignored parameters
    workers" said neither."""
    was = next((k for k in gone if k.startswith((_IGNORED_LABEL, _KEY_FN_LABEL))), None)
    now = next((k for k in added if k.startswith((_IGNORED_LABEL, _KEY_FN_LABEL))), None)
    for label in (was, now):
        if label is not None:
            (gone if label is was else added).remove(label)
    if was is None and now is None:
        return []
    if now is None:
        what = f"it no longer ignores {_ignored(was)}" if was.startswith(_IGNORED_LABEL) else "it no longer has key="
    elif now.startswith(_KEY_FN_LABEL):
        what = f"it now keys its arguments with key={now[len(_KEY_FN_LABEL) :]}"
    elif was is not None and was.startswith(_IGNORED_LABEL):
        what = f"the parameters it ignores changed from {was[len(_IGNORED_LABEL) :]} to {now[len(_IGNORED_LABEL) :]}"
    else:
        what = f"it now ignores {_ignored(now)}"
    return [what + ", so the calls stored before the change run again"]


def describe_state_change(old: dict[str, str], new: dict[str, str]) -> str | None:
    """What differs between two flattened state ledgers, in words, or None.

    Named parts first -- its source, each helper and cached function it calls,
    each global it reads. When none of them moved, the first link of the state
    chain that did says which fold changed (a capture, a default, ...).
    """

    def named(ledger: dict[str, str]) -> dict[str, str]:
        return {k: v for k, v in ledger.items() if not k.startswith("@")}

    before, after = named(old), named(new)
    gone = [k for k in before if k not in after]
    added = [k for k in after if k not in before]
    phrases: list[str] = []
    # A helper whose code arrived under another name: moved, not edited.
    for name in list(gone):
        if not name.startswith("helper "):
            continue
        twin = next((k for k in added if k.startswith("helper ") and after[k] == before[name]), None)
        if twin is not None:
            gone.remove(name)
            added.remove(twin)
            phrases.append(f"{name} moved to {twin.split(' ', 1)[1]}")
    for name in after:
        if name in before and before[name] != after[name]:
            phrases.append("its own source changed" if name == "source" else f"{name} changed")
    phrases += _argument_key_phrases(gone, added)
    phrases += [f"it no longer uses {name}" for name in gone]
    phrases += [f"it now uses {name}" for name in added]
    if not phrases:
        links = sorted((k for k in new if k.startswith("@")), key=lambda k: int(k[1:]))
        for link in links:
            i = int(link[1:])
            if old.get(link) != new[link] and i < len(_STATE_STAGES):
                return f"{_STATE_STAGES[i]} changed"
        return None
    shown = phrases[:3]
    if len(phrases) > 3:
        shown.append(f"and {len(phrases) - 3} more")
    return "; ".join(shown)


#: The decorator guide's recipe for a miss a called helper's edit caused.
PASS_DATA_IN_DOCS = "https://cash-lib.readthedocs.io/en/latest/decorator/#pass-data-in"


def callee_to_pass_in(old: dict[str, str], new: dict[str, str]) -> str | None:
    """For a change in code the function calls, the callee its body names,
    whose result it could be handed instead; None when nothing it calls
    changed.

    A helper deep down (``_parse``, read by ``load_ticks``) is followed up
    the "read by" chain to the global the body itself reads
    (``load_ticks``). ``""`` when that chain cannot be followed.
    """
    changed = [k for k, v in new.items() if k.startswith(("helper ", "cached function ")) and k in old and old[k] != v]
    if not changed:
        return None
    name = changed[0].split(" ", 2)[-1].rsplit(".", 1)[-1]
    seen: set[str] = set()
    while name not in seen:
        seen.add(name)
        if f"global {name}" in new:
            return name
        reader = next((k for k in new if k.startswith(f"global {name} (read by ")), None)
        if reader is None:
            return ""
        name = reader[len(f"global {name} (read by ") : -1]
    return ""


def pass_in_hint(func_name: str, callee: str) -> str:
    """explain()'s hint for a miss that code the function calls caused."""
    func = func_name.rsplit(".", 1)[-1]
    if callee:
        return (
            f"If {func} only needs what {callee} returns, call {callee} outside and pass its result "
            f"in as an argument: then {func} reruns only when that result changes ({PASS_DATA_IN_DOCS})."
        )
    return (
        f"If {func} only needs the result of the code that changed, compute it outside and pass it "
        f"in as an argument: then {func} reruns only when that result changes ({PASS_DATA_IN_DOCS})."
    )


def entry_id_of(cache_key: str) -> str:
    """The id `cash inspect` and `cash clear --entry` use for *cache_key*."""
    return hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:12]


def stale_file_deps(metadata: CacheMetadata) -> dict[str, str]:
    """``{path: what changed}`` for each recorded dependency that moved.

    The same freshness check a lookup makes, so the answer cannot
    contradict the behaviour it explains.
    """

    stale: dict[str, str] = {}
    seen: set[str] = set()
    #: the recorded paths found stale
    moved: set[str] = set()
    deps = metadata.auto_file_deps or {}
    twins = relative_twins(deps)
    # The absolute spelling first, so a file read by a relative path is named
    # the same way as every other (its relative twin is then skipped as the
    # same file); the twin still speaks when only it moved (a chdir).
    for path, recorded in sorted(deps.items(), key=lambda item: item[0] in twins):
        here = dep_path_for_this_process(path, recorded)
        same = same_file_key(here)
        if same in seen or twins.get(path) in moved:
            continue
        resolved, is_fresh, why = dep_is_fresh(path, recorded)
        if not is_fresh:
            seen.add(same)
            moved.add(path)
            stale[resolved or here] = STALE_REASON_TEXT.get(why or "", "changed")
    return stale


def not_persisted_reason(stored_meta: dict[str, Any]) -> str | None:
    """Why a stored value reached only RAM, or ``None`` if it went further.

    Only a tiered backend says where a value landed; anything else reports
    nothing, and nothing is claimed.
    """
    tiers = stored_meta.get("storage")
    skipped = stored_meta.get("persist_skipped")
    if not isinstance(tiers, list) or skipped is None or any(t != "RAM" for t in tiers):
        return None
    if skipped == "size":
        return "too big for the persistent tier's size cap"
    if skipped == "process_local":
        return "a dynamic_depends_on= source of a cached function it calls cannot be pickled"
    if skipped == "shared":
        # `TieredBackend.persist_from_memory`: written later only from a RAM
        # copy that holds nothing the caller can still change.
        return "the RAM copy shares a part with the returned value, so a later disk write could hold later edits"
    # The notebook's other reasons (the persistence floor, the cost model,
    # the rate ceiling) cannot apply to a decorated result: `@cash.cache`
    # persists what it is given, and only a size cap stops it (see
    # `TieredBackend.set`).
    return None


def describe_dynamic_dependencies(
    dynamic_depends_on: Callable[..., Any] | list[Callable[..., Any]] | None,
    args: tuple,
    kwargs: dict,
) -> list[str]:
    """Best-effort list of the ``DataSource`` ids a function's
    ``dynamic_depends_on`` resolves to for these args - so ``explain()`` can
    report *what* is being tracked. Returns ``[]`` when there are none or
    resolution fails (introspection must never raise)."""
    if not dynamic_depends_on:
        return []
    resolvers = dynamic_depends_on if isinstance(dynamic_depends_on, list) else [dynamic_depends_on]
    ids: list[str] = []
    for resolver in resolvers:
        try:
            ds_result = resolver(*args, **kwargs)
        except Exception:  # noqa: BLE001 - explain() is best-effort
            continue
        dss = ds_result if isinstance(ds_result, list) else [ds_result]
        for ds in dss:
            if isinstance(ds, DataSource):
                try:
                    ids.append(ds.get_id())
                except Exception:  # noqa: BLE001 - a user DataSource; explain() is best-effort
                    ids.append(repr(ds))
    return ids


def describe_stale_files(metadata: CacheMetadata) -> str:
    """The first file a stale entry read that has changed since, and why."""
    stale = stale_file_deps(metadata)
    if not stale:
        return "a file it read"
    path, why = next(iter(stale.items()))
    more = f" and {len(stale) - 1} more" if len(stale) > 1 else ""
    return f"{path} ({why}){more}"


class MissHistory:
    """What this process remembers about the keys it looked up and stored, so
    that a miss can say why it missed.

    In-process memory only, and bounded: it explains, it never decides
    anything. (The last key per function is on its `CachedFunction`.)
    """

    def __init__(
        self, cached: dict[str, CachedFunction], stored_keys: StoredKeyRecord, backend_slot: BackendSlot | None = None
    ) -> None:
        self._cached = cached
        self._stored_keys = stored_keys
        self._backend_slot = backend_slot
        #: cache_key -> what happened when it was last computed here.
        self.outcomes: OrderedDict[str, dict[str, Any]] = OrderedDict()
        # cache_key -> the reason for a lookup that just missed, taken by the
        # `CallLog.log` that reports it (`take_pending`).
        self._pending: dict[str, MissReason] = {}
        # (func_name, state segment) -> the ledger of the key build that first
        # produced it (`keep_state_ledger`).
        self._ledgers: LruMemo[tuple[str, str], dict] = LruMemo(STATE_LEDGERS)

    def note_miss(self, func_name: str, cache_key: str, reason: MissReason) -> None:
        """Hold *reason* for the `CallLog.log` that reports this miss."""
        if len(self._pending) > STORE_OUTCOMES_MAX:
            # Only a call that raised leaves one behind; never let those pile up.
            self._pending.clear()
        self._pending[cache_key] = reason
        cf = self._cached.get(func_name)
        if cf is not None:
            cf.last_key = cache_key

    def take_pending(self, cache_key: str) -> MissReason | None:
        """The reason `note_miss` held for *cache_key*, removed."""
        return self._pending.pop(cache_key, None)

    def pending_reason(self, cache_key: str) -> MissReason | None:
        """The reason held for *cache_key*'s miss, left for `take_pending`."""
        return self._pending.get(cache_key)

    def pending_eviction(self, cache_key: str) -> Any:
        """The `EvictionNote` of the miss held for *cache_key*, if a size cap
        had evicted its entry. Leaves the reason for `take_pending`."""
        reason = self._pending.get(cache_key)
        return reason.evicted if reason is not None else None

    def _eviction_note(self, cache_key: str) -> Any:
        """Did the backend's size cap evict *cache_key*'s entry? Only asks a
        backend already built, and never fails a call over it."""
        backend = self._backend_slot.built if self._backend_slot is not None else None
        if backend is None:
            return None
        try:
            return backend.eviction_note(cache_key)
        except Exception:  # noqa: BLE001 - a miss reason is a diagnostic
            return None

    def outcome(self, cache_key: str) -> dict[str, Any] | None:
        """What happened when *cache_key* was last computed here, if known."""
        return self.outcomes.get(cache_key)

    def absent_entry_reason(self, func_name: str, cache_key: str) -> MissReason:
        """Why there is no entry for *cache_key*. Reads state; changes none.

        This process's own history first. With none -- the first call of a
        function in a fresh process, which is where a script's misses are --
        the keys earlier runs stored for this function, recorded beside the
        cache (`StoredKeyRecord`). Without them every such miss read "no
        earlier run left one on disk", including after a code edit and a TTL
        expiry, whose entries were in fact on disk.
        """
        outcome = self.outcomes.get(cache_key)
        if outcome is not None:
            if outcome.get("not_stored"):
                return MissReason(MissKind.NOT_STORED, outcome["not_stored"])
            written_ttl = outcome.get("ttl")
            age = time.time() - outcome.get("stored_at", 0)
            if ttl_expired(outcome.get("stored_at", 0), written_ttl):
                return MissReason(MissKind.TTL, f"written {age:.1f}s ago with ttl={written_ttl}s")
            evicted = self._eviction_note(cache_key)
            if evicted is not None:
                return MissReason(
                    MissKind.GONE, f"stored earlier in this process and since {_EVICTED}", evicted=evicted
                )
            return MissReason(MissKind.GONE, "stored earlier in this process and since evicted or cleared")
        cf = self._cached.get(func_name)
        previous = cf.last_key if cf is not None else None
        since = "since the last call"
        # What the record says, asked of an index of it: reading the whole
        # record and walking every key cost more than the miss of a cheap
        # function's body. The whole record only for "what changed".
        facts = self._stored_keys.miss_facts(func_name, cache_key)
        if facts.stored is not None:
            stored_at, written_ttl = facts.stored[:2]
            age = time.time() - stored_at
            if ttl_expired(stored_at, written_ttl):
                return MissReason(MissKind.TTL, f"stored {age:.0f}s ago by an earlier run, with ttl={written_ttl}s")
            evicted = self._eviction_note(cache_key)
            if evicted is not None:
                return MissReason(MissKind.GONE, f"an earlier run stored it; it was {_EVICTED}", evicted=evicted)
            return MissReason(MissKind.GONE, "an earlier run stored it; it has since been evicted or cleared")
        if facts.ram_only is not None:
            why = facts.ram_only[1]
            if facts.ram_only[2:3] == [NOT_STORED_MARK]:
                return MissReason(MissKind.NOT_STORED, f"an earlier run computed it and did not store it: {why}")
            return MissReason(
                MissKind.NOT_STORED,
                f"an earlier run computed it but kept it in RAM only ({why}), so this process recomputed it",
            )
        # Stored so long ago that the record has let it go, but the cap's own
        # notes still know it.
        evicted = self._eviction_note(cache_key)
        if evicted is not None:
            return MissReason(MissKind.GONE, f"an earlier run stored it; it was {_EVICTED}", evicted=evicted)
        # The same arguments stored under another state: the code or a value
        # it reads changed. Asked of the record BEFORE the call-to-call
        # comparison, which after a code edit blamed "new arguments" on every
        # call of a loop but the first.
        new_parts = cache_key.rsplit(":", 3)
        if len(new_parts) == 4:
            if facts.same_arguments is not None:
                return self._code_changed(
                    func_name,
                    facts.same_arguments.rsplit(":", 3)[1],
                    new_parts[1],
                    self._stored_keys.read(func_name),
                    "since an earlier run stored it",
                )
            # Earlier runs stored entries, and none under the state this
            # process computes: every one of them is out of date, whatever the
            # arguments. A changed DEFAULT moves the arguments too (they are
            # keyed with defaults applied), so the match above cannot see it,
            # and the call-to-call comparison below called 3 of 4 such misses
            # "new arguments".
            if facts.newest_earlier is not None:
                return self._code_changed(
                    func_name,
                    facts.newest_earlier.rsplit(":", 3)[1],
                    new_parts[1],
                    self._stored_keys.read(func_name),
                    "since an earlier run stored its entries, so none of them applies",
                )
        if previous is None or previous == cache_key:
            if previous is None and facts.last_other is not None:
                previous = facts.last_other
                since = "since an earlier run stored it"
            if previous is None or previous == cache_key:
                return MissReason(
                    MissKind.FIRST, "the first call with these arguments in this process, and no earlier run stored one"
                )
        # Keys are `func:state:dynamic:args`; the parts that moved say why.
        old = previous.rsplit(":", 3)
        new = cache_key.rsplit(":", 3)
        if len(old) != 4 or len(new) != 4:
            return MissReason(MissKind.FIRST, "no entry for this key")
        moved: list[tuple[MissKind, str]] = []
        what = lift = None
        if old[1] != new[1]:
            moved.append((MissKind.CODE, f"{_CODE_CHANGED} {since}"))
            what, lift = self._what_changed(func_name, old[1], new[1], self._stored_keys.read(func_name))
        if old[2] != new[2]:
            moved.append((MissKind.DYNAMIC, "a dynamic_depends_on source changed"))
        if old[3] != new[3]:
            last = "on the last call" if since == "since the last call" else "in the last run"
            moved.append((MissKind.ARGS, f"called with arguments not seen {last}"))
        if not moved:
            return MissReason(MissKind.FIRST, "no entry for this key")
        return MissReason(moved[0][0], "; and ".join(detail for _, detail in moved), what, lift=lift)

    def _code_changed(self, func_name: str, old_state: str, new_state: str, doc: dict, since: str) -> MissReason:
        """A "code or state changed" reason, naming what changed when known."""
        what, lift = self._what_changed(func_name, old_state, new_state, doc)
        return MissReason(MissKind.CODE, f"{_CODE_CHANGED} {since}", what, lift=lift)

    def keep_state_ledger(self, slot: tuple[str, str], ledger: dict) -> None:
        """Keep the ledger of the first key build that produced this
        ``(func_name, state)``."""
        self._ledgers[slot] = ledger

    def has_ledger(self, slot: tuple[str, str]) -> bool:
        """Is a ledger kept for ``(func_name, state)``?"""
        return slot in self._ledgers

    def flat_ledger(self, func_name: str, state: str, doc: dict | None = None) -> dict[str, str] | None:
        """``{part: short digest}`` for *state*: this process's ledger, else the record's."""
        ledger = self._ledgers.get((func_name, state))
        if ledger is None:
            recorded = (doc or {}).get("states", {}).get(state)
            return recorded if isinstance(recorded, dict) else None

        def short(value: Any) -> str:
            return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:10]

        flat: dict[str, str] = {}
        grouped: dict[str, list] = {}
        for label, value in list(ledger.items()):
            if label == "@chain":
                for i, link in enumerate(value):
                    flat[f"@{i}"] = short(link)
            elif label == "source":
                flat["source"] = short(value)
            elif isinstance(label, tuple) and label[0] == "globals":
                via = f" (read by {label[1]})" if label[1] else ""
                for name, digest in value:
                    # `X#carried`, `X#cls:C`: more of what global X is.
                    grouped.setdefault(f"global {name.split('#', 1)[0]}{via}", []).append((name, digest))
            elif isinstance(label, tuple) and label[0] == "env":
                # Already worded: "environment variable TENANT".
                flat[label[1]] = short(value)
            elif isinstance(label, tuple):
                kind = "cached function" if label[0] == "calls" else label[0]
                flat[f"{kind} {label[1]}"] = short(value)
        for name, parts in grouped.items():
            flat[name] = short(sorted(parts))
        return flat

    def _what_changed(
        self, func_name: str, old_state: str, new_state: str, doc: dict | None = None
    ) -> tuple[str | None, str | None]:
        """Name what moved between two states of *func_name*, or None if
        unknown; and `callee_to_pass_in` for the two.

        "code or state changed" alone sends the user to diff their own edits: a moved helper, an edited constant, a changed default, a
        path whose case differed by launch mode all read the same.
        """
        old = self.flat_ledger(func_name, old_state, doc)
        new = self.flat_ledger(func_name, new_state, doc)
        if not old or not new:
            return None, None
        return describe_state_change(old, new), callee_to_pass_in(old, new)

    def remember_outcome(self, cache_key: str, outcome: dict[str, Any]) -> None:
        outcome.setdefault("at", time.time())
        self.outcomes[cache_key] = outcome
        self.outcomes.move_to_end(cache_key)
        while len(self.outcomes) > STORE_OUTCOMES_MAX:
            self.outcomes.popitem(last=False)

    def note_not_stored(self, cache_key: str, refusal: str, func_name: str | None = None) -> None:
        """*cache_key*'s result was not stored, for *refusal*. Given
        *func_name*, the record beside the cache keeps it too: the next
        run's miss of the same key says so, where it compared the key with
        other entries and named a change that has nothing to do with it."""
        self.remember_outcome(cache_key, {"not_stored": refusal})
        if func_name is not None:
            ledger = functools.partial(self.flat_ledger, func_name)
            self._stored_keys.note_ram_only(func_name, cache_key, refusal, ledger, not_stored=True)


def _owner_class(func: Callable[..., Any]) -> type | None:
    """The class a plain function was defined in, found through its
    ``__qualname__`` from its module's globals; None for a module-level or
    local function, or one whose class cannot be reached."""
    parts = plain_getattr(func, "__qualname__", "").split(".")
    if len(parts) < 2 or "<locals>" in parts:
        return None
    owner: Any = plain_getattr(func, "__globals__", {}).get(parts[0])
    for part in parts[1:-1]:
        owner = named_attr(owner, part, None)
    return owner if isinstance(owner, type) else None


def check_explain_arguments(cf: CachedFunction, args: tuple, kwargs: dict) -> None:
    """Refuse arguments no call of *cf* could be made with.

    ``m.score.explain(2)`` for a cached method: the instance is not passed,
    since ``explain`` is an attribute of the function, not of the bound
    method, so ``2`` was taken as ``self`` and the answer (``no_entry``) was
    for another call than ``m.score(2)``, which then hit. A method is
    explained through its class, ``Model.score.explain(m, 2)``.

    Raises:
        TypeError: the arguments do not bind to the signature, or a method's
            first argument is not an instance (or subclass, for ``cls``) of
            the class it is defined in.
    """
    func = cf.func
    signature = cf.signature
    if signature is not None:
        try:
            signature.bind(*args, **kwargs)
        except TypeError as exc:
            raise TypeError(
                f"{cf.name}.explain(...): these arguments cannot call it: {exc}.{_method_hint(cf)}"
            ) from None
    if not inspect.isfunction(func) or signature is None:
        return
    owner = _owner_class(func)
    params = list(signature.parameters.values())
    if owner is None or not params or not args or params[0].name not in ("self", "cls"):
        return
    first = args[0]
    if params[0].name == "self" and isinstance(first, owner):
        return
    if params[0].name == "cls" and isinstance(first, type) and issubclass(first, owner):
        return
    raise TypeError(
        f"{cf.name}.explain(...): the first argument is {class_name(type(first))} {first!r}, "
        f"not the {owner.__name__} {'class' if params[0].name == 'cls' else 'instance'} "
        f"the method is called on.{_method_hint(cf)}"
    )


def _method_hint(cf: CachedFunction) -> str:
    owner = _owner_class(cf.func) if inspect.isfunction(cf.func) else None
    if owner is None:
        return ""
    name = cf.func.__name__
    first = next(iter(cf.signature.parameters), None) if cf.signature is not None else None
    if first == "cls":
        return f" For a classmethod, pass the class: {owner.__name__}.{name}.__func__.explain({owner.__name__}, ...)."
    return (
        f" For a method, pass the instance: {owner.__name__}.{name}.explain(obj, ...). "
        f"obj.{name}.explain(...) does not pass it."
    )


def _uncomputable(func_name: str, details: dict[str, Any]) -> CacheExplanation:
    """The explanation for a call that has no key: it would run uncached."""
    return CacheExplanation(
        would_hit=False,
        reason=EXPLAIN_KEY_UNCOMPUTABLE,
        func_name=func_name,
        details=details,
    )


class Explainer:
    """``f.explain()``: why the next call with some arguments would hit or miss."""

    def __init__(
        self,
        config: CashConfig,
        registry: FunctionRegistry,
        keys: KeyBuilder,
        args: ArgHasher,
        frozen: FrozenResults,
        backend_slot: BackendSlot,
        misses: MissHistory,
        runner: CallRunner,
    ) -> None:
        self._runner = runner
        self._config = config
        self._registry = registry
        self._keys = keys
        self._args = args
        self._frozen = frozen
        self._backend_slot = backend_slot
        self._misses = misses

    def explain(self, cf: CachedFunction, args: tuple, kwargs: dict) -> CacheExplanation:
        """Return why a call with these args would hit or miss the cache.

        Pure introspection - does NOT call ``func``, does NOT touch
        `Cash` stats, does NOT emit warnings, and does NOT
        mutate the backend. The key comes from `KeyBuilder.build`, the same
        build a real call uses, and the entry is judged by
        `CallRunner.entry_verdict`, which a real lookup applies, so the answer
        reflects what would actually happen on the next real call.

        See `CacheExplanation` for the return shape.
        """
        check_explain_arguments(cf, args, kwargs)
        refused = self._refused_before_key(cf)
        if refused is not None:
            return refused
        built = self._build_key(cf, args, kwargs)
        if isinstance(built, CacheExplanation):
            return built
        cache_key = built.cache_key
        frozen_args = self._frozen.arg_names(built.normalized_args)

        # Looking, not reading: `get` would count this as a use (USES / LAST
        # USED in `cash inspect`) and make the file backend rewrite the entry.
        raw_metadata = self._backend_slot.backend.peek_metadata(cache_key)
        if raw_metadata is not None and raw_metadata.get("metadata_only"):
            raw_metadata = None  # nothing to restore: a real call misses
        if raw_metadata is None:
            return self._absent_entry(cf, cache_key, args, kwargs, frozen_args)
        answer = self._stored_entry(
            cf,
            cache_key,
            CacheMetadata.from_dict(raw_metadata),
            frozen_args,
            lambda: self._keys.carried_helpers_digest(cf, args, kwargs),
        )
        if answer.would_hit and cf.arg_key is not None:
            self._note_matched_by(cf, args, kwargs, built, raw_metadata, answer.details)
        return answer

    def _note_matched_by(
        self, cf: CachedFunction, args: tuple, kwargs: dict, built: BuiltKey, raw_metadata: dict, details: dict
    ) -> None:
        """Say so when a hit was matched by ``key=`` or ignored parameters:
        the entry was written by a call whose arguments differ from these.

        Ignored parameters are never hashed (`PurityChecks._checked_arguments`),
        so a hit under ``ignore=`` always says they were not compared."""
        if cf.arg_key.key_fn is None:
            details["matched_by"] = (
                f"{cf.arg_key.how}: left out of the key and never hashed, so cash cannot tell whether "
                f"they are the values the entry was written with"
            )
            return
        stored = raw_metadata.get("call_args_hash")
        token = _EXPLAINING.set(True)
        try:
            current = self._keys.call_args_hash(cf, args, kwargs, built)
        finally:
            _EXPLAINING.reset(token)
        if stored is None or current is None:
            if stored != current:
                details["matched_by"] = (
                    f"{cf.arg_key.how}: cash cannot tell whether these arguments are the ones the entry was "
                    f"written with, since not all of them can be hashed"
                )
            return
        if stored != current:
            details["matched_by"] = (
                f"{cf.arg_key.how}: the entry was written by a call with other arguments, "
                f"which get the same key as these"
            )

    def _refused_before_key(self, cf: CachedFunction) -> CacheExplanation | None:
        """The answer when no key is built at all: caching is disabled, or a
        helper binding makes the call run uncached. None otherwise."""
        func, func_name = cf.func, cf.name
        if self._config.disable:
            return CacheExplanation(
                would_hit=False,
                reason=EXPLAIN_DISABLED,
                func_name=func_name,
                details={"hint": "Caching is disabled (disable=True / CASH_DISABLE): every call runs the function."},
            )
        # Populate the dependency closure first so the state hash matches what
        # a real call computes (otherwise explain() reports a stale pre-analysis
        # key and a false `no_entry`). This only fills internal
        # analysis caches; it does not warn, run the function, or touch the
        # backend.
        self._registry.ensure_closure_analyzed(func)
        # Same binding check a real call makes first: a patched helper
        # changes the key, and a mock means the call would run uncached.
        unkeyable = self._registry.refresh_helper_bindings(func, func_name)
        if unkeyable is None or unkeyable.traced:
            return None
        return _uncomputable(
            func_name,
            {
                "error": unkeyable.kind.value,
                "hint": unkeyable.detail.replace("so the call ran uncached", "so the call would run uncached") + ".",
            },
        )

    def _build_key(self, cf: CachedFunction, args: tuple, kwargs: dict) -> BuiltKey | CacheExplanation:
        """The key a real call builds, built the same way, with every warning
        a step would give held back: explain() must stay silent. When no key
        can be built, the explanation of why."""
        func_name = cf.name
        readers = cf.arg_key is not None and cf.arg_key.key_fn is not None
        readers = readers or bool(self._args.type_hashers or self._args.override_hashers)
        if readers and any(is_one_shot_iterator(v) for v in (*args, *kwargs.values())):
            # The key= function or a registered hasher would read it, and an
            # iterator is read once: explain() would empty the caller's.
            return _uncomputable(
                func_name,
                {
                    "error": "KEY-ITERATOR-CONSUMED",
                    "hint": "An argument is an iterator, which building the key may read, and an iterator "
                    "can be read only once: explain() does not build the key, so the iterator is left "
                    "as it was. Pass a list or a tuple to see the key.",
                },
            )
        token = _EXPLAINING.set(True)
        # What the state is made of, kept as a real call keeps it
        # (`KeyBuilder.resolve`): explain() in a fresh process, before any
        # call, can then name what changed since an earlier run.
        ledger: dict = {}
        ledger_token = STATE_LEDGER.set(ledger)
        try:
            built = self._keys.build(cf, args, kwargs)
            slot = (func_name, built.state_hash)
            if ledger and not self._misses.has_ledger(slot):
                self._misses.keep_state_ledger(slot, ledger)
            return built
        except UnhashableDefault:
            return _uncomputable(
                func_name,
                {
                    "error": "unhashable parameter default",
                    "hint": (
                        "A parameter default could not be hashed, so cash "
                        "cannot detect a change to it and will not cache "
                        "this call."
                    ),
                },
            )
        except UnhashableArgs as e:
            if e.keyed is not None:
                args, kwargs = e.keyed
            arg_type_name = self._args.first_unhashable_arg_type(args, kwargs)
            return _uncomputable(
                func_name,
                {
                    "arg_type": arg_type_name,
                    "hint": (
                        unhashable_arg_fix(self._args.first_unhashable_arg(args, kwargs), arg_type_name)
                        if arg_type_name != "<unknown>"
                        else "Could not identify the offending argument; likely a nested unpicklable value."
                    ),
                },
            )
        except KeyBuildFailed as e:
            return _uncomputable(func_name, {"error": e.code, "hint": f"{e.message} {e.fix}"})
        except Exception as e:  # noqa: BLE001 - explain() reports, never raises
            return _uncomputable(
                func_name,
                {
                    "error": f"{class_name(type(e))}: {e}",
                    "hint": "Building the cache key raised, so the call would run uncached.",
                },
            )
        finally:
            STATE_LEDGER.reset(ledger_token)
            _EXPLAINING.reset(token)

    def _absent_entry(
        self, cf: CachedFunction, cache_key: str, args: tuple, kwargs: dict, frozen_args: Any
    ) -> CacheExplanation:
        """The answer when nothing is stored under *cache_key*."""
        func_name = cf.name
        details = {
            "hint": ("No matching cache entry. First call with these arguments, or the cache was cleared."),
        }
        # A tracked dynamic dependency that changed produces a NEW cache key,
        # so the miss surfaces as no_entry rather than file_changed. Make the
        # explanation say so and list what's tracked.
        dyn_ids = describe_dynamic_dependencies(cf.dynamic_depends_on, args, kwargs)
        if dyn_ids:
            details["dynamic_dependencies"] = dyn_ids
            details["hint"] = (
                "No matching cache entry. Either the first call with these "
                "arguments, or a tracked dynamic dependency changed - a "
                "dynamic_depends_on change yields a new cache key, so it "
                "shows up here as no_entry, not file_changed. Tracked "
                "dynamic dependencies: " + ", ".join(dyn_ids) + "."
            )
        # What this process knows about the key says more than "first call
        # or cleared": that it was never stored, why, or that it expired
        # under the ttl it was WRITTEN with -- which a backend drops on
        # read, so the entry looks absent.
        missed = self._misses.absent_entry_reason(func_name, cache_key)
        if missed.kind is MissKind.TTL:
            return CacheExplanation(
                would_hit=False,
                reason=EXPLAIN_TTL_EXPIRED,
                func_name=func_name,
                cache_key=cache_key,
                details={"why": missed.text},
            )
        details["why"] = str(missed)
        if missed.changed:
            details["changed"] = missed.changed
        if missed.kind is not MissKind.FIRST and "dynamic_dependencies" not in details:
            del details["hint"]  # the generic guess, now that we know
            if missed.lift is not None:
                details["hint"] = pass_in_hint(func_name, missed.lift)
        if frozen_args:
            details["frozen_args"] = frozen_args
        return CacheExplanation(
            would_hit=False,
            reason=EXPLAIN_NO_ENTRY,
            func_name=func_name,
            cache_key=cache_key,
            details=details,
        )

    def _stored_entry(
        self,
        cf: CachedFunction,
        cache_key: str,
        metadata: CacheMetadata,
        frozen_args: Any,
        carried: Callable[[], str] | None = None,
    ) -> CacheExplanation:
        """The answer for the entry stored under *cache_key*: a hit, or why a
        real lookup would not serve it."""
        func_name, ttl = cf.name, cf.ttl
        # Whether the entry is served: the judgement a real lookup makes.
        try:
            with self._runner.checking(cf):
                verdict = self._runner.entry_verdict(cache_key, metadata, ttl, quiet=True, carried=carried)
        except (TypeError, KeyError):
            verdict = MissReason(MissKind.INCOMPLETE, "the stored entry's metadata did not validate")
        if verdict is not None and verdict.kind is MissKind.TTL:
            timestamp = written_at(metadata) or 0
            return CacheExplanation(
                would_hit=False,
                reason=EXPLAIN_TTL_EXPIRED,
                func_name=func_name,
                cache_key=cache_key,
                details={
                    "ttl_seconds": self._backend_slot.entry_ttl(ttl, metadata),
                    "age_seconds": time.time() - timestamp,
                    "cached_at": timestamp,
                },
            )
        if verdict is not None and verdict.kind is MissKind.FILE:
            return CacheExplanation(
                would_hit=False,
                reason=EXPLAIN_FILE_CHANGED,
                func_name=func_name,
                cache_key=cache_key,
                details={
                    "changed_files": stale_file_deps(metadata),
                    "file_deps": describe_file_deps(metadata.auto_file_deps),
                },
            )
        if verdict is not None:
            # Present but not servable: a real call misses as on no entry.
            return CacheExplanation(
                would_hit=False,
                reason=EXPLAIN_NO_ENTRY,
                func_name=func_name,
                cache_key=cache_key,
                details={"why": str(verdict)},
            )

        timestamp = written_at(metadata) or 0
        details = {
            "cached_at": timestamp,
            "cache_age_seconds": time.time() - timestamp if timestamp else None,
            "execution_time_saved": metadata.execution_time or 0.0,
        }
        if metadata.auto_file_deps:
            details["file_deps"] = describe_file_deps(metadata.auto_file_deps)
        if frozen_args:
            details["frozen_args"] = frozen_args
        return CacheExplanation(
            would_hit=True,
            reason=EXPLAIN_HIT,
            func_name=func_name,
            cache_key=cache_key,
            details=details,
        )
