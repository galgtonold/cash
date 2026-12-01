"""A cached function's state segment, remembered while nothing it reads moved.

Every call of a ``@cash.cache`` function builds the state segment of its key
(`KeyBuilder._code_state`): the function's code, its helpers', its cached
callees', the globals all of them read, captures, defaults, the environment.
What the program alone decides of it -- code, captures, defaults, globals
(`KeyBuilder._code_state_pre`) -- is what this memo keeps; the rest -- the
RNG seed epoch, the environment and the installed library versions, ``key=``
(`KeyBuilder._code_state_post`) -- is folded onto it on every call, so a
function whose code reads the global stream still has its code served.
For a library of many small decorated functions that is most of what a call
costs cash -- pvlib's test suite with every function decorated ran 20 times
slower than plain, a third of it in this fold -- and nearly every call folds
exactly what the last one did.

The fold is remembered per function and served again while three things hold:

* **The world**: what the fold reads of the program, watched as the fast hit
  path watches it (`hit_memo.scan`): the function's code, globals, closures,
  defaults, classes, helpers and cached callees, transitively. Every value
  met must be one whose content cannot change unseen (an atom, a tuple of
  them, code, a watched plain dict), or data the memo reads whole again
  before each reuse (`hit_memo.ContentProbe`: a list or set of plain data,
  a numpy array without objects), served only while it reads the same;
  anything else (an instance, a list holding one) keeps the function on
  the ordinary path. A change to any of it
  moves the C extension's world epoch, and a renamed function, a rebound
  closure cell or a rebased class is checked on every reuse
  (`cwatch.world_holds`), as is what ABCs registered. A move that was
  only a plain rebinding in ``__main__`` (a script's loop rebinding its
  variables) leaves the memo standing when its world provably reads
  nothing of ``__main__`` (`main_rebinding`).
* **Cash's own state**: what the fold reads of cash -- the registrations, the
  analysis of each function and the graph of cached calls, the names a call
  was seen to change (`LearnedMutations`), the random streams a function was
  seen to draw from, the pinned own sources and the settings -- moves the
  generation `GEN` whenever it changes (`moved`). Unlike the fast hit path's
  cash epoch it does not move on a plain miss, which in a library's test
  suite is almost every call.
* **The context of the build**: a capture is served only into a context like
  the one it was taken in (`_mode`): the same containers present (ledger,
  drift-guard watch, folded code, reached TTLs, a key build's digests and
  folds) and all of them still empty, no walk of another cached function's
  state running around it but the function's own, the same explain mode.

A fold whose output does not come from the world alone is never remembered:
one that folded a file's content or a data source's token. An environment variable the fold read by name
(``os.environ.get("X")``, ``os.getenv("X")``, ``os.environ["X"]``) is the
exception: the capture keeps what each such read answered
(`effects.ENVIRONMENT_FOLDED`) and is served only while every one of them
answers the same, so a write to another variable -- numba's or a thread
pool's at import or call time -- leaves it standing, and a write to one it
read builds the segment again. The environment read as a whole is no such
read: the key folds the mapping's content as a value, which no watcher
covers, and the segment is not remembered.

What a fold leaves behind besides its digest -- the stages of the state
chain, the ledger that names each part for a miss's explanation, what the
drift guard watches, the code it folded, the run-time lookups by name in
the code a data global carries (`CARRIER_LOOKUPS`), the TTLs and digests of
the cached functions it reached, the classes and globals it folded for the rest of the
key, the cached functions its walk touched -- is captured whole: the fold
runs once into empty containers of its own (`_sandboxed`), and what they hold
afterwards is written into the caller's, on the first call as on every
reuse. A reuse therefore leaves exactly what building again would.

``CASH_STATE_MEMO=0`` turns it off; ``CASH_STATE_MEMO_VERIFY=1`` (or
``CASH_HITPATH_VERIFY=1``) builds the segment again behind every reuse and
raises `StateMemoMismatch` when the digest or anything it leaves behind
differs. Without the C extension there is no proof and nothing is reused.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .. import _native, _verify
from .._active import ACTIVE_CONFIG, EXPLAINING
from .._user_attrs import plain_getattr
from ..code_swaps import FOLDED_CODE, FoldedCode
from ..dependency_state import OUTSIDE_READS_FOLDED, STATE_LEDGER
from ..effects import ENVIRONMENT_FOLDED, ENVIRONMENT_READS, ENVIRONMENT_READS_FOLDED, environment_value_now
from . import hit_memo, main_rebinding, registry_reads, walk_scope
from .call_state import CAPTURE_WATCH, CARRIER_LOOKUPS, HELD_BY_NAME, REACHED_TTLS
from .class_data import CLASSES_FOLDED
from .global_values import KEY_BUILD_DIGESTS
from .globals_fold import READS_FOLDED
from .helper_fold_memo import STATE_CAPTURE

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from .cached_function import CachedFunction

__all__ = [
    "ENABLED",
    "GEN",
    "UNSCOPED",
    "GenerationDict",
    "NotedDict",
    "VERIFY",
    "StateMemoMismatch",
    "folded_outside_world",
    "fresh_context",
    "memo_for",
    "moved",
    "moved_registry",
    "status",
]

_cw = _native.cwatch


def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "false", "no", "off")


#: Is the memo on? Needs the extension's world watch.
ENABLED = hit_memo.ENABLED and _cw is not None and hasattr(_cw, "world_holds") and _flag("CASH_STATE_MEMO", "1")
#: Rebuild behind every reuse and compare.
VERIFY = ENABLED and (_verify.requested("CASH_STATE_MEMO_VERIFY") or hit_memo.VERIFY)

#: The epoch the memo is at: the core epoch, which a change to a name
#: libraries set and put back (`hit_memo._SCOPED_NAMES`: ``warnings.filters``
#: around each ``catch_warnings``, ``sys.stderr``) does not move. Such a
#: name the scan met is among its cells, at its own epoch (`_holds`).
_world_epoch = _cw.core_epoch if ENABLED else None
_world_holds = _cw.world_holds if ENABLED else None
#: `cwatch.core_moved_only_in`, or None with an extension without it: has
#: every move of the core epoch since been a plain rebinding in a
#: namespace the segment's world reads nothing of (`StateMemo.outside`)?
_moved_only_in = getattr(_cw, "core_moved_only_in", None) if ENABLED else None

#: The generation of cash's own state that a state segment reads. Moved by
#: `moved`, never on a plain call.
GEN = [0]
#: The moves of `GEN` that were not the registry's alone (`moved` rather
#: than `moved_registry`): what a fold that read nothing of the registry
#: (`registry_reads`) checks.
UNSCOPED = [0]

#: Folds whose output does not come from the world alone (a random stream's
#: epoch, an environment variable, a data source token): counted by
#: `folded_outside_world` and the modules it sums, and a
#: build that counted one is not remembered.
OUTSIDE = [0]

#: The stages `KeyBuilder._code_state_pre` appends to the chain: files,
#: closure, defaults, bound self, globals.
_PRE_STAGES = 5

#: Why a remembered segment had to be checked again: the world moved, or
#: cash's own state did (``status()``; for telling what keeps moving).
WHY: Counter = Counter()
#: Reuses, builds remembered, and reuses checked by the verify mode.
STATS = {"reused": 0, "remembered": 0, "verified": 0, "scans": 0, "scans_failed": 0, "moved_outside": 0}


def moved() -> None:
    """Something cash keeps that a state segment reads changed (a
    registration, an analysis, a learned mutation or draw, a pin, a
    setting, a clear): nothing remembered before is served again."""
    GEN[0] += 1
    UNSCOPED[0] += 1


def moved_registry() -> None:
    """`moved`, for a change to the registry of cached functions alone (a
    registration, an analysis, a pin): what read nothing of it
    (`registry_reads`) still stands."""
    GEN[0] += 1


class NotedDict(dict):
    """A dict of the registry whose every read is noted for the fold
    running (`registry_reads`). Writes are a plain dict's."""

    __slots__ = ()

    def __getitem__(self, key):
        registry_reads.note()
        return super().__getitem__(key)

    def get(self, key, default=None):
        registry_reads.note()
        return super().get(key, default)

    def __contains__(self, key) -> bool:
        registry_reads.note()
        return super().__contains__(key)

    def __iter__(self):
        registry_reads.note()
        return super().__iter__()

    def __len__(self) -> int:
        registry_reads.note()
        return super().__len__()

    def keys(self):
        registry_reads.note()
        return super().keys()

    def values(self):
        registry_reads.note()
        return super().values()

    def items(self):
        registry_reads.note()
        return super().items()


class GenerationDict(NotedDict):
    """A dict of the registry that a state segment reads (its source
    hashes, functions, data sources, reports): any write to it, through the
    registry or straight into it, is a `moved_registry`, and any read is
    noted for the fold running (`registry_reads`)."""

    __slots__ = ()

    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, value)
        moved_registry()

    def __delitem__(self, key) -> None:
        super().__delitem__(key)
        moved_registry()

    def __ior__(self, other):
        result = super().__ior__(other)
        moved_registry()
        return result

    def update(self, *args, **kwargs) -> None:
        super().update(*args, **kwargs)
        moved_registry()

    def setdefault(self, key, default=None):
        result = super().setdefault(key, default)
        moved_registry()
        return result

    def pop(self, *args):
        result = super().pop(*args)
        moved_registry()
        return result

    def popitem(self):
        result = super().popitem()
        moved_registry()
        return result

    def clear(self) -> None:
        super().clear()
        moved_registry()


def folded_outside_world() -> None:
    """The fold now running folded something no watcher sees."""
    OUTSIDE[0] += 1


def _outside() -> int:
    """Folds no watcher sees, the environment reads by name aside (they
    are checked on every reuse, `_Capture.env`)."""
    return OUTSIDE[0] + OUTSIDE_READS_FOLDED[0]


def _env_holds(env: tuple) -> bool:
    """Does every environment read *env* holds still answer the same?"""
    for entry, value in env:
        if environment_value_now(entry) != value:
            return False
    return True


def _env_replay(env: tuple) -> None:
    """What folding *env* again leaves behind: the counters moved, and the
    reads handed to a build running around this one."""
    if not env:
        return
    ENVIRONMENT_READS[0] += len(env)
    ENVIRONMENT_READS_FOLDED[0] += 1
    outer = ENVIRONMENT_FOLDED.get()
    if outer is not None:
        outer[0] += 1
        for entry, value in env:
            outer[1].setdefault(entry, value)
            if outer[1][entry] != value:
                outer[0] = -(1 << 30)


def status() -> dict:
    """What the memo did in this process."""
    return {"enabled": ENABLED, "verify": VERIFY, "generation": GEN[0], **STATS, **WHY}


class StateMemoMismatch(_verify.Mismatch):
    """``CASH_STATE_MEMO_VERIFY=1``: a reused state segment, or what it
    left behind, is not what building it again gives."""


@dataclass(frozen=True)
class _Capture:
    """Everything one fold of the state segment left behind (see the module doc)."""

    state: str
    chain: tuple
    ledger: dict
    watch: dict
    owners: dict
    reports: dict
    ttls: tuple
    digests: dict
    classes: frozenset
    reads: dict
    touched: frozenset
    low: int
    members: frozenset
    lookups: tuple
    #: The environment variables the fold read by name, with what each
    #: answered: served again only while each answers the same.
    env: tuple = ()
    #: Did every environment fold go through `ENVIRONMENT_FOLDED`? (False
    #: when one ran in another thread, or a read answered twice.)
    env_complete: bool = True
    #: The installed library versions the rest of the segment folded on a
    #: reuse of this capture, with the stamp they were read at
    #: (`EnvironmentFold.library_versions`): empty until then. Not part of
    #: what the fold left behind, so not compared by the verify mode.
    libraries: list = field(default_factory=list, compare=False)


def _mode(name: str, note: bool) -> tuple | None:
    """The context a capture taken now stands for, or None when a capture
    cannot: a container the fold writes into already holds something, or
    a walk other than this function's own is running around it."""
    ledger = STATE_LEDGER.get()
    if ledger is not None and (len(ledger) > 1 or (ledger and "@chain" not in ledger)):
        return None
    watch = CAPTURE_WATCH.get()
    folded = FOLDED_CODE.get()
    ttls = REACHED_TTLS.get()
    digests = KEY_BUILD_DIGESTS.get()
    classes = CLASSES_FOLDED.get()
    reads = READS_FOLDED.get()
    lookups = CARRIER_LOOKUPS.get()
    if watch or ttls or digests or classes or reads or lookups:
        return None
    if folded is not None and (folded.owners or folded.reports):
        return None
    from .runtime import CALLEE_STATES

    callees = CALLEE_STATES.get()
    if callees and callees != {name}:
        return None
    frames = walk_scope.stack()
    item = None
    if frames:
        if len(frames) > 1:
            return None
        frame = frames[0]
        if frame.touched or frame.members or frame.low != sys.maxsize:
            return None
        item = frame.item
    building = walk_scope.building_now()
    if building and building != (name,):
        return None
    if not walk_scope.walk_is_idle():
        return None
    config = ACTIVE_CONFIG.get()
    return (
        note,
        ledger is None,
        watch is None,
        folded is None,
        ttls is None,
        digests is None,
        classes is None,
        reads is None,
        lookups is None,
        bool(callees),
        item,
        building,
        EXPLAINING.get(),
        id(config) if config is not None else None,
        # The classes of module data by their surface or by all their code.
        HELD_BY_NAME.get(),
    )


def _sandboxed(build: Callable[[list], str]) -> _Capture:
    """Run *build* (the fold, into the chain list it is given) on empty
    containers of its own, one for each the caller has, and return what
    they hold afterwards."""
    ledger = STATE_LEDGER.get()
    watch = CAPTURE_WATCH.get()
    folded = FOLDED_CODE.get()
    ttls = REACHED_TTLS.get()
    digests = KEY_BUILD_DIGESTS.get()
    classes = CLASSES_FOLDED.get()
    reads = READS_FOLDED.get()
    new_ledger = None if ledger is None else {}
    new_watch = None if watch is None else {}
    new_folded = None if folded is None else FoldedCode()
    new_ttls = None if ttls is None else []
    new_digests = None if digests is None else {}
    new_classes = None if classes is None else set()
    new_reads = None if reads is None else {}
    new_lookups: list = []
    tokens = (
        (STATE_LEDGER, STATE_LEDGER.set(new_ledger)),
        (CAPTURE_WATCH, CAPTURE_WATCH.set(new_watch)),
        (FOLDED_CODE, FOLDED_CODE.set(new_folded)),
        (REACHED_TTLS, REACHED_TTLS.set(new_ttls)),
        (KEY_BUILD_DIGESTS, KEY_BUILD_DIGESTS.set(new_digests)),
        (CLASSES_FOLDED, CLASSES_FOLDED.set(new_classes)),
        (READS_FOLDED, READS_FOLDED.set(new_reads)),
        (CARRIER_LOOKUPS, CARRIER_LOOKUPS.set(new_lookups)),
    )
    frames = walk_scope.stack()
    chain: list = []
    env_folded: list = [0, {}]
    env_token = ENVIRONMENT_FOLDED.set(env_folded)
    env_before = ENVIRONMENT_READS_FOLDED[0]
    try:
        with walk_scope.apart(frames[0].item if frames else None) as own:
            state = build(chain)
    finally:
        ENVIRONMENT_FOLDED.reset(env_token)
        for var, token in reversed(tokens):
            var.reset(token)
    env = tuple(sorted(env_folded[1].items()))
    env_complete = env_folded[0] == ENVIRONMENT_READS_FOLDED[0] - env_before
    outer = ENVIRONMENT_FOLDED.get()
    if outer is not None and env_folded[0]:
        # A build around this one folded these reads too.
        outer[0] = outer[0] + env_folded[0] if env_complete else -(1 << 30)
        for entry, value in env:
            outer[1].setdefault(entry, value)
            if outer[1][entry] != value:
                outer[0] = -(1 << 30)
    return _Capture(
        state,
        tuple(chain),
        new_ledger or {},
        new_watch or {},
        dict(new_folded.owners) if new_folded is not None else {},
        dict(new_folded.reports) if new_folded is not None else {},
        tuple(new_ttls or ()),
        new_digests or {},
        frozenset(new_classes or ()),
        new_reads or {},
        frozenset(own.touched) if own is not None else frozenset(),
        own.low if own is not None else sys.maxsize,
        frozenset(own.members) if own is not None else frozenset(),
        tuple(new_lookups),
        env,
        env_complete,
    )


def _apply(cap: _Capture, chain: list) -> None:
    """Leave behind in the caller's containers what the fold left in its own."""
    chain.extend(cap.chain)
    ledger = STATE_LEDGER.get()
    if ledger is not None:
        ledger.update(cap.ledger)
    watch = CAPTURE_WATCH.get()
    if watch is not None:
        watch.update(cap.watch)
    folded = FOLDED_CODE.get()
    if folded is not None:
        folded.owners.update(cap.owners)
        folded.reports.update(cap.reports)
    ttls = REACHED_TTLS.get()
    if ttls is not None:
        ttls.extend(cap.ttls)
    digests = KEY_BUILD_DIGESTS.get()
    if digests is not None:
        digests.update(cap.digests)
    classes = CLASSES_FOLDED.get()
    if classes is not None:
        classes.update(cap.classes)
    reads = READS_FOLDED.get()
    if reads is not None:
        reads.update(cap.reads)
    lookups = CARRIER_LOOKUPS.get()
    if lookups is not None:
        lookups.extend(cap.lookups)
    frames = walk_scope.stack()
    if frames:
        frame = frames[0]
        frame.touched |= cap.touched
        frame.low = min(frame.low, cap.low)
        frame.members |= cap.members


def fresh_context(build: Callable[[list], str], chain: list) -> str:
    """Run *build* (a fold into the chain list it is given) on empty
    containers of its own, then leave behind in the caller's what it left
    in them, as `StateMemo.code_state` does around a fold it remembers.

    For a cached callee's state built inside another key build
    (`KeyBuilder.callee_state`): the caller's containers hold the caller's
    own folds (and the callee's TTL, added before its build), so the
    callee's memo would see a context it cannot capture in (`_mode`) and
    fold the whole segment again on every call. Built apart, the callee's
    memo serves it, and the caller's containers end up holding what
    building in place would have left. What a container holds before the
    build changes no digest a fold computes: the ledger, the watch, the
    folded code and the lookups only collect, the TTLs only append, and a
    key build's digests are served only where computing again gives the
    same digest (`walk_scope`)."""
    cap = _sandboxed(build)
    _apply(cap, chain)
    return cap.state


def _same(a: Any, b: Any, depth: int = 0) -> bool:
    if a is b:
        return True
    if depth > 40 or type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], depth + 1) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, depth + 1) for x, y in zip(a, b))
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - fails closed: not comparable: not the same
        return False


def _differences(kept: _Capture, built: _Capture) -> list[str]:
    out = [
        name
        for name in (
            "state",
            "chain",
            "ledger",
            "watch",
            "ttls",
            "classes",
            "touched",
            "low",
            "members",
            "lookups",
            "env",
        )
        if not _same(getattr(kept, name), getattr(built, name))
    ]
    for name in ("owners", "reports", "digests", "reads"):
        if getattr(kept, name).keys() != getattr(built, name).keys():
            out.append(name)
    return out


class StateMemo:
    """One cached function's remembered state segments, by context."""

    #: A scan is due this long after the last one, whatever the backoff
    #: (as `hit_memo.HitMemo.RESCAN_AFTER_S`).
    RESCAN_AFTER_S = 0.25

    def __init__(self, spec: CachedFunction) -> None:
        self.spec = spec
        #: The world epoch and generation the scan and the entries are at.
        self.world = -1
        self.gen = -1
        self.cells: tuple = ()
        self.tags: tuple = ()
        self.family: Any = None
        #: The namespaces the world provably reads nothing of
        #: (`main_rebinding.outside_namespaces`): a plain rebinding there
        #: moves the core epoch, not this memo.
        self.outside: frozenset[int] = frozenset()
        self.entries: dict[tuple, _Capture] = {}
        self.slow = 0
        self.backoff = 1
        self.scanned_at = 0.0
        self.reused_since_scan = 0
        #: Has a build asked for a scan yet? The first does not get one.
        self.asked = False
        #: Was the last build captured here remembered? While it was, the
        #: helper folds inside a capture are not recorded on their own
        #: (`helper_fold_memo.STATE_CAPTURE`).
        self.remembers = True

    def _holds(self) -> bool:
        if not _world_holds(self.cells, self.tags):
            return False
        family = self.family
        return family is None or family.holds([None] * 11)

    def _at_world(self) -> bool:
        """Is the scan at the world epoch now: the same, or every move
        since a plain rebinding in a namespace its world reads nothing of
        (a script's loop rebinding its variables between calls)? It is
        then moved on to the epoch now, and the next check looks only past
        it."""
        now = _world_epoch()
        if self.world == now:
            return True
        if self.world < 0 or not self.outside or not _moved_only_in(self.world, self.outside):
            return False
        self.world = now
        STATS["moved_outside"] += 1
        return True

    def _scan(self, registry: Any, code_in: Callable[[Any], tuple]) -> bool:
        """Watch the function's world now, when due; True when it is
        watched at the current world epoch and generation."""
        gen = GEN[0]
        if self._at_world() and self.gen == gen:
            return True
        if not self.asked:
            # Most functions of a library run once a process, and a scan
            # costs as much as tens of reuses: the first build is not
            # remembered (its body, importing and compiling, mostly moves
            # the world anyway), the second scans.
            self.asked = True
            return False
        self.slow += 1
        now = time.monotonic()
        if self.slow < self.backoff and now - self.scanned_at < self.RESCAN_AFTER_S:
            return False
        self.backoff = 1 if self.reused_since_scan else min(self.backoff * 2, 1024)
        self.slow = self.reused_since_scan = 0
        self.scanned_at = now
        self.world = -1
        self.outside = frozenset()
        self.entries = {}
        STATS["scans"] += 1
        watched: set[int] = set()
        reports: list = []
        try:
            cells, tags, _callees, family = main_rebinding.watching(
                watched,
                lambda: hit_memo.scan(
                    self.spec, registry, environment_ok=True, content=True, reports=reports, code_in=code_in
                ),
            )
            if _moved_only_in is not None:
                self.outside = main_rebinding.outside_namespaces(
                    reports, cells, tags, watched, (plain_getattr(self.spec.func, "__module__", None),)
                )
        except Exception:  # noqa: BLE001 - fails closed: Ineligible, or a scan that broke: the ordinary path
            STATS["scans_failed"] += 1
            return False
        self.cells, self.tags, self.family = cells, tags, family
        # What moved during the scan is not proven: the next call scans again.
        if GEN[0] != gen:
            return False
        self.world, self.gen = _world_epoch(), gen
        return True

    def code_state(self, keys: Any, spec: CachedFunction, chain: list, note: bool, served: list | None = None) -> str:
        """`KeyBuilder._code_state_pre`, served from the memo when it holds.
        A reuse appends to *served* the capture's `_Capture.libraries`: what
        the rest of the segment may remember under the same proof."""
        build_now = keys._code_state_pre
        mode = _mode(spec.name, note)
        if mode is None:
            WHY["why_context"] += 1
            return build_now(spec, chain, note=note)

        def fold(into: list) -> str:
            return build_now(spec, into, note=note)

        if self.gen == GEN[0] and self._at_world():
            if not self._holds():
                # A cell, a name or a class moved without a dict event:
                # scanned again at the next call.
                self.world = -1
                return build_now(spec, chain, note=note)
            cap = self.entries.get(mode)
            if cap is not None and cap.env and not _env_holds(cap.env):
                # A variable the segment read now answers otherwise: built
                # again below, and remembered with the new answer.
                WHY["why_environment"] += 1
                cap = None
            if cap is not None:
                _apply(cap, chain)
                _env_replay(cap.env)
                if served is not None:
                    served.append(cap.libraries)
                STATS["reused"] += 1
                self.reused_since_scan += 1
                if VERIFY:
                    self._verify(cap, fold)
                return cap.state
        else:
            WHY["why_world" if self.world != _world_epoch() else "why_generation"] += 1
            if not self._scan(keys._registry, keys._code_args.code_found_in):
                return build_now(spec, chain, note=note)
        world, gen, outside = self.world, self.gen, _outside()
        token = STATE_CAPTURE.set(True) if self.remembers else None
        try:
            cap = _sandboxed(fold)
        finally:
            if token is not None:
                STATE_CAPTURE.reset(token)
        _apply(cap, chain)
        remembered = (
            _world_epoch() == world
            and GEN[0] == gen
            and _outside() == outside
            and cap.env_complete
            and _env_holds(cap.env)
            and self.world == world
            and len(cap.chain) == _PRE_STAGES
            and self._holds()
        )
        self.remembers = remembered
        if remembered:
            self.entries[mode] = cap
            STATS["remembered"] += 1
        return cap.state

    def _verify(self, kept: _Capture, fold: Callable[[list], str]) -> None:
        world, gen = _world_epoch(), GEN[0]
        try:
            built = _sandboxed(fold)
        except Exception as e:
            raise StateMemoMismatch(f"state of {self.spec.name}: building it again raised {e!r}") from e
        if _world_epoch() != world or GEN[0] != gen:
            return  # the rebuild itself moved something: nothing to compare
        STATS["verified"] += 1
        diff = _differences(kept, built)
        if diff:
            raise StateMemoMismatch(
                f"state of {self.spec.name}: the reused segment differs from a rebuild in {', '.join(diff)} "
                f"({kept.state} reused, {built.state} built)"
            )


#: Set around a build that is neither a key nor a check (`set_aside`):
#: the state a miss stores before its body. It is built in full, and
#: leaves the memo as the key builds left it.
_SET_ASIDE: contextvars.ContextVar[bool] = contextvars.ContextVar("_cash_state_memo_set_aside", default=False)


@contextlib.contextmanager
def set_aside() -> Iterator[None]:
    """No memo for what is built in this block (`memo_for` gives None).

    A miss builds its state with the classes of module data keyed in full
    before its body (`CallRunner._closure_check`), once a call. Through
    the memo it took the turn the memo leaves the function's first build
    (`StateMemo._scan`) and scanned its world for a segment no key reads,
    and the key's own segment was scanned for again a call later, after
    its fast hits had started: it was never reused."""
    token = _SET_ASIDE.set(True)
    try:
        yield
    finally:
        _SET_ASIDE.reset(token)


def memo_for(spec: CachedFunction) -> StateMemo | None:
    """*spec*'s memo, made on first use; None when the memo is off or the
    function cannot take one (see `hit_memo.state_spec`), or inside
    `set_aside`."""
    if _SET_ASIDE.get():
        return None
    memo = spec.state_memo
    if memo is not None:
        return memo or None
    if not ENABLED or not hit_memo.state_spec(spec):
        spec.state_memo = False
        return None
    memo = spec.state_memo = StateMemo(spec)
    return memo
