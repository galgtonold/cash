"""The ``functools.lru_cache`` memos a cached call reaches, and what they handed it.

A memo answers a call from what it computed earlier, under the globals as
they were then, and runs none of its code. The key reads those globals as
they are now: after one moved, a call misses, the memo hands back the answer
it computed with the old value, and the entry would store it under the new
one -- served to the next process, which computes it afresh.

`glance` runs before the body: for each memo the call reaches, how often it
has answered so far, and what its code reads as the key read it. A memo
seen under other values while it held answers may hold answers from them
(`_Seen.moved`); so does a cached function that is itself a memo, when its
entry for the arguments was found and could not be served. After the body,
`answered` says which memos answered the call (their hit count rose). The
store is refused for such a memo whose globals moved
(`FileDeps.credit_remembered_reads`).

A memo filled before cash first looked at it is taken as filled under the
values cash then sees: a global that moved before that is not caught.

Only ``functools.lru_cache`` and ``functools.cache`` are recognised: both
return a ``functools._lru_cache_wrapper`` (``lru_cache`` builds one in
``Lib/functools.py``, ``cache`` is ``lru_cache(maxsize=None)``), which keeps
the function in ``__wrapped__`` (``update_wrapper``) and counts its hits in
``cache_info()``. Where that is the pure-Python fallback, a function and no
type, nothing is recognised.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable
from typing import Any, NamedTuple

from .. import _weak
from .._user_attrs import plain_getattr

__all__ = ["Glance", "answered", "glance", "is_lru_memo", "memo_name"]

_LRU_WRAPPER = getattr(functools, "_lru_cache_wrapper", None)

#: What a memo the cached function is itself reads, as a warning names it:
#: its key's state, not split by global.
OWN_STATE = "the state its key reads"
#: The same, when the call found its entry and could not serve it: what the
#: entry recorded moved (a global its code read, a file), and the memo's
#: answer for these arguments is the one computed before.
OWN_ENTRY = "an input its entry recorded (a global its code read, or a file)"


def is_lru_memo(fn: Any) -> bool:
    """Is *fn* a ``functools.lru_cache`` (or ``functools.cache``) wrapper?
    By its type: ``isinstance`` asks an object of another type for its
    ``__class__``, which runs a metaclass's ``__getattribute__``."""
    return isinstance(_LRU_WRAPPER, type) and issubclass(type(fn), _LRU_WRAPPER)


def memo_name(memo: Any) -> str:
    """How a warning names *memo*: the function it wraps."""
    inner = plain_getattr(memo, "__wrapped__", None)
    name = plain_getattr(inner, "__qualname__", None) or plain_getattr(memo, "__qualname__", None)
    return name if isinstance(name, str) else "a memo"


class _Seen(NamedTuple):
    """What a memo's code read when cash last looked (``digest``: name ->
    digest, as the key folded it), and the names that moved since it began
    holding answers (``moved``)."""

    digest: dict[str, str]
    moved: frozenset[str]


#: memo -> `_Seen`, weakly: a memo nothing can call any more is forgotten.
_seen: _weak.WeakKeyDictionary = _weak.WeakKeyDictionary()


class Glance(NamedTuple):
    """One memo the call reaches, before its body: its hit count, the
    globals that moved while it held answers, and the function it is."""

    memo: Any
    hits: int
    moved: frozenset[str]
    own: bool


def _parts(value: Any) -> Iterable[tuple[str, str]]:
    """The ``(name, digest)`` parts of a globals entry of the key's ledger."""
    if isinstance(value, list):
        for part in value:
            if isinstance(part, tuple) and len(part) == 2 and isinstance(part[0], str):
                yield part[0], str(part[1])


def _base(name: str) -> str:
    """The global a ledger part names (``CFG#code``, ``conf.RATE`` -> the
    first name)."""
    return name.split("#", 1)[0].split(".", 1)[0]


def _digest(memo: Any, own: bool, ledger: dict, state_hash: str | None) -> dict[str, str]:
    """What *memo*'s code reads, as the key folded it. For the cached
    function itself, its whole state segment; for a helper, its own globals
    entry of the ledger and the parts another reader folded for it (a global
    the cached function also reads is folded once, as the cached function's)."""
    if own:
        return {OWN_STATE: state_hash} if state_hash else {}
    inner = plain_getattr(memo, "__wrapped__", None)
    qualname = plain_getattr(inner, "__qualname__", None)
    code = plain_getattr(inner, "__code__", None)
    names = set(getattr(code, "co_names", ()))
    found: dict[str, str] = {}
    for label, value in ledger.items():
        if not (isinstance(label, tuple) and len(label) == 2 and label[0] == "globals"):
            continue
        mine = label[1] == qualname
        for name, digest in _parts(value):
            if mine or _base(name) in names:
                found[name] = digest
    return found


def glance(
    memos: Iterable[Any], root: Any, ledger: dict | None, state_hash: str | None, entry_unserved: bool
) -> list[Glance]:
    """Look at each memo before the body runs, and remember what it read.

    *entry_unserved*: the call found an entry for its key and could not
    serve it. For a memo the cached function is itself, that says something
    the entry recorded moved since the memo computed its answer for these
    arguments."""
    found: list[Glance] = []
    for memo in memos:
        info = memo.cache_info()  # the C wrapper's counters: no user code runs
        own = memo is root
        now = _digest(memo, own, ledger or {}, state_hash)
        seen = _seen.get(memo)
        if info.currsize == 0:
            moved: frozenset[str] = frozenset()  # empty: nothing from before to hand over
        elif seen is None:
            # Filled before cash first looked: taken as filled under the
            # values as they are now.
            moved = frozenset()
        else:
            # Only a name both looks folded: one cached caller folds a
            # global the memo shares with it as its own, another as the
            # memo's, and a part missing from one ledger is no change.
            changed = {name for name in seen.digest.keys() & now.keys() if seen.digest[name] != now[name]}
            moved = seen.moved | changed
        _seen[memo] = _Seen(now if seen is None else {**seen.digest, **now}, moved)
        if own and entry_unserved and info.currsize:
            moved = moved | {OWN_ENTRY}
        found.append(Glance(memo, info.hits, moved, own))
    return found


def answered(glances: Iterable[Glance]) -> list[Glance]:
    """The memos among *glances* that answered a call since (their hit
    count rose)."""
    out = []
    for seen in glances:
        if seen.memo.cache_info().hits > seen.hits:
            out.append(seen)
    return out
