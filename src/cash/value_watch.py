"""Reuse a value's digest while watchers prove it unchanged (`digest`).

cash hashes the same values again and again: a notebook variable before and
after every statement that reads it, a big argument on every call of a
cached function. The optional C extension ``cash._cwatch`` watches what a
value's digest is computed from -- its dicts through CPython's dict
watchers, its classes through type watchers, the functions it names through
function watchers, its lists and sets by a snapshot of their item pointers
-- and says when none of it has changed since the digest was taken. That
digest is then handed back instead of hashing the value again.

The digest itself always comes from cash's own Python hashing, so a key is
the same with the extension and without it. Without it (a pure-Python
install, PyPy, a free-threaded build, or
``CASH_PURE_PYTHON=1``), `digest` simply hashes: no value is ever "provably
unchanged", which is what cash did before. ``CASH_CWATCH_VERIFY=1`` hashes
again behind every reuse and raises `WatchMismatch` when the two differ.

Which values are watched (`classify` and the C walker): exact dicts, lists,
sets, tuples and frozensets, instances of plain classes, and the classes
and functions they name, over atoms (None, bool, int, float, str, bytes,
and a naive datetime, date, time or timedelta).
A value holding anything else -- an array, a frame, a C object, an instance
of a class that chooses its own pickled state or looks attributes up
itself -- is hashed every time, as before. A value is watched only from
the second time it is hashed, only when it is big enough for hashing to
cost more than watching (``CASH_CWATCH_MIN_BYTES``, 64 KiB), and only while
the watch table fits its budget (``CASH_CWATCH_BUDGET``, 2% of RAM).
"""

from __future__ import annotations

import abc
import contextlib
import copyreg
import itertools
import os
import sys
import types
import weakref
from collections.abc import Callable
from time import perf_counter
from typing import Any

from . import _native, _verify, _weak, kept_state
from ._native import REASON
from ._native import cwatch as _cw
from ._type_memo import class_dict, class_flags, class_module, class_name, class_qualname
from ._user_attrs import plain_getattr
from .loaded_modules import loaded_module

__all__ = [
    "KIND_HANDED",
    "KIND_NO_STREAM",
    "KIND_PLAIN_KEY",
    "KIND_VALUE",
    "KIND_WALKED",
    "add_namespace",
    "adopt",
    "arm_at_first_sight",
    "shells",
    "WatchMismatch",
    "classify",
    "digest",
    "enabled",
    "forget",
    "namespaces",
    "gen",
    "peek",
    "reset",
    "stats",
    "status_line",
]

#: Consumer kinds: each keeps its own digest of a watched value, valid for
#: the value's version it was taken at.
KIND_VALUE = 0  # value_hash.compute_hash
KIND_PLAIN_KEY = 1  # the decorator's key part for plain data (arg_hashing.plain_key_part)
KIND_WALKED = 2  # a token for an argument the decorator's key walked (`tag`)
KIND_NO_STREAM = 3  # "holds no stream" for what a function holds (call_key.holds_a_stream)
KIND_HANDED = 4  # a copy the memory tier handed out, unchanged since (handed_copies)
KIND_FROZEN = 5  # a frozen=True result passed on as an argument, unchanged since (decorator.frozen)


class WatchMismatch(_verify.Mismatch):
    """``CASH_CWATCH_VERIFY=1``: a digest the watchers called unchanged is
    not the digest hashing the value again gives."""


VERIFY = _verify.requested("CASH_CWATCH_VERIFY")

_FIRST = _ARM = _ALREADY = _ARMED = _NEED_TYPE = _KEPT = -1
if _cw is not None:
    _FIRST, _ARM = _cw.FIRST, _cw.ARM
    _ARMED, _ALREADY, _NEED_TYPE, _KEPT = _cw.ARMED, _cw.ALREADY, _cw.NEED_TYPE, _cw.KEPT


def _default_budget() -> int:
    raw = os.environ.get("CASH_CWATCH_BUDGET")
    if raw:
        from .units import parse_size

        return parse_size(raw)
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        ram = 8 << 30
    return max(32 << 20, min(ram // 50, 2 << 30))


def _default_min_bytes() -> int:
    raw = os.environ.get("CASH_CWATCH_MIN_BYTES")
    if raw:
        from .units import parse_size

        return parse_size(raw)
    return 64 << 10


if _cw is not None:
    _cw.configure(
        budget=_default_budget(),
        min_bytes=_default_min_bytes(),
        dispatch_table=copyreg.dispatch_table,
        extension_registry=getattr(copyreg, "_extension_registry", None),
    )


#: Is the fast path on? Read by the hashing entry points before they call in.
WATCHING = _cw is not None


def enabled() -> bool:
    """Is the watcher fast path on in this process?"""
    return _cw is not None


#: Names a class may not define anywhere in its MRO (but `object`) for its
#: instances to be watched: each changes what pickle stores (its state, its
#: reduce, its new-arguments), what an attribute lookup returns
#: (``__getattr__``, ``__getattribute__``), what class pickle sees
#: (``__class__``) or what cash keys instead of the content (``__cash_key__``).
_FORBIDDEN = frozenset(
    {
        "__reduce__",
        "__reduce_ex__",
        "__getstate__",
        "__getnewargs__",
        "__getnewargs_ex__",
        "__getattr__",
        "__getattribute__",
        "__class__",
        "__cash_key__",
    }
)

_HEAPTYPE = 1 << 9

#: Metaclasses a watched class may have besides ``type``: each defines no
#: attribute lookup, no reduction and no data descriptor of the names pickle
#: reads off a class, so its classes pickle by name and read their
#: attributes as plain classes do. The C walker records its version tag and
#: ``copyreg.dispatch_table`` at it as for any class it names.
_PLAIN_METACLASSES = (type, abc.ABCMeta)


def classify(t: type) -> tuple[bool, tuple, bool]:
    """Do instances of *t* pickle from their ``__dict__`` and slots alone,
    by cash's pickling (`kept_state.dumps` keyed) as by ``pickle``?
    ``(ok, slot member descriptors, views)``.

    Only a plain class: the ``type`` metaclass (or ``abc.ABCMeta``,
    `_PLAIN_METACLASSES`), every class of its MRO but
    `object` defined in Python, none of `_FORBIDDEN` defined, no reducer
    registered with ``copyreg``, nothing a library content hasher claims,
    and a name pickle can find (not defined inside a function). Its slots
    must resolve to its own slot descriptors (a subclass property of a base
    slot's name would be read instead).

    *views*: cash's key leaves the ``functools.cached_property`` values of
    such an instance that are views of it out of its state
    (`kept_state.derived_views`, asked through `_views_of` while walking).
    """
    try:
        return _classify(t)
    except Exception:  # noqa: BLE001 - fails closed: a class that cannot even be inspected: not watched
        return False, (), False


def _classify(t: type) -> tuple[bool, tuple, bool]:
    no = (False, (), False)
    if type(t) not in _PLAIN_METACLASSES or not (t.__flags__ & _HEAPTYPE) or t.__itemsize__:
        return no
    mro = t.__mro__
    if mro[-1] is not object:
        return no
    for klass in mro[:-1]:
        if type(klass) not in _PLAIN_METACLASSES or not (class_flags(klass) & _HEAPTYPE):
            return no
        own = class_dict(klass)
        if not _FORBIDDEN.isdisjoint(own):
            return no
        held_dict = own.get("__dict__")
        if held_dict is not None and type(held_dict) is not types.GetSetDescriptorType:
            return no
    if not isinstance(t.__module__, str) or "<locals>" in t.__qualname__:
        return no
    if t in copyreg.dispatch_table:
        return no
    from .backends.serialization import stored_reducers

    if t in (stored_reducers() or ()):
        return no  # pickled by a reducer of cash's own (`stored_pickle.pickle_value`)
    from .content_hashers import builtin_hash_family

    if t.__name__ in ("DataFrame", "Series", "ndarray") or builtin_hash_family(t) is not None:
        return no
    slots: list = []
    for klass in mro[:-1]:
        for name, member in class_dict(klass).items():
            if type(member) is not types.MemberDescriptorType or member.__objclass__ is not klass:
                continue
            for first in mro:
                if name in first.__dict__:
                    if first.__dict__[name] is not member:
                        return no
                    break
            slots.append(member)
    # ``__annotations__`` read off a class with none of its own (below 3.14)
    # writes an empty dict into it, moving its version tag: an ``isinstance``
    # against an ABC a runtime-checkable Protocol is registered with (as
    # scikit-learn's import does to ``Sized``) reads it. Written now, before
    # the verdict.
    for klass in mro[:-1]:
        try:
            klass.__annotations__  # read for what it writes
        except Exception:  # noqa: BLE001 - fails closed: nothing to write
            pass
    # What pickle reads its slots by (none, for most), worked out now:
    # `copyreg._slotnames` writes ``__slotnames__`` into the class the first
    # time an instance is pickled, slots or not, which would move its version
    # tag right after the verdict -- and an instance watched before its
    # class was first pickled (a frozen result, watched as it is handed out
    # and stored after) would read as changed.
    copyreg._slotnames(t)
    # What the keyed pickle asks, remembered per class as it remembers it.
    views = bool(kept_state.cached_properties(t))
    return True, tuple(slots), views


def _views_of(obj: Any) -> frozenset | None:
    """The attributes of *obj* its key leaves out as views of it
    (`kept_state.derived_views`), when each is an object whose attributes
    the walker can record as pointers (`_plain_view_class`); else None, and
    *obj*'s value is hashed every time. Called by the C walker."""
    try:
        views = kept_state.derived_views(obj)
        if views:
            held = obj.__dict__
            if not all(_plain_view_class(type(held[name])) for name in views):
                return None
        return frozenset(views)
    except Exception:  # noqa: BLE001 - fails closed: what the key's own call would raise: hashed every time
        return None


#: A view's class may have one of these metaclasses (networkx's views are
#: ``collections.abc`` mappings and sets).
_VIEW_METACLASSES = (type, abc.ABCMeta)


def _plain_view_class(t: type) -> bool:
    """Does reading an instance's attributes the way `derived_views` does
    (its ``__dict__`` and its ``__slots__`` by name) read only the pointers
    the instance holds, with no code of its class run?"""
    if type(t) not in _VIEW_METACLASSES or not (t.__flags__ & _HEAPTYPE):
        return False
    mro = t.__mro__
    for klass in mro[:-1]:
        if type(klass) not in _VIEW_METACLASSES or not (class_flags(klass) & _HEAPTYPE):
            return False
        own = class_dict(klass)
        if "__getattribute__" in own or "__getattr__" in own:
            return False
        held_dict = own.get("__dict__")
        if held_dict is not None and type(held_dict) is not types.GetSetDescriptorType:
            return False
        slots = own.get("__slots__")
        for name in (slots,) if isinstance(slots, str) else (slots or ()):
            if not isinstance(name, str):
                return False
            if name in ("__dict__", "__weakref__"):
                continue
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{class_name(klass).lstrip('_')}{name}"
            first = next((k.__dict__[name] for k in mro if name in k.__dict__), None)
            if type(first) is not types.MemberDescriptorType:
                return False
    return True


if _cw is not None:
    _cw.configure(views_of=_views_of, metaclasses=_PLAIN_METACLASSES[1:])


#: Shells cash runs a notebook in (`add_namespace`), newest first, held
#: weakly so an old shell's namespace is not kept alive.
_SHELLS: list[weakref.ref] = []


def add_namespace(shell: Any) -> None:
    """cash runs notebook code in *shell*'s ``user_ns``: a value bound to a
    name in it can be watched even when nothing else can prove its identity
    (`_anchors`). The last few shells are remembered."""
    try:
        ref = _weak.ref(shell)
    except TypeError:
        return
    _SHELLS[:] = [ref, *(other for other in _SHELLS if other() is not None and other() is not shell)][:4]


def shells() -> list:
    """The shells cash runs a notebook in (`add_namespace`) still alive."""
    return [shell for shell in (ref() for ref in _SHELLS) if shell is not None]


def namespaces() -> tuple:
    """The namespaces the notebook binds its variables in (`_anchors`)."""
    return _anchors()


def _anchors() -> tuple:
    """Namespaces that may hold a value with no other proof of identity (a
    list, a set, a tuple): the notebook's (`add_namespace`, or IPython's
    ``user_ns``) and ``__main__``'s globals. Such a value is watched only
    while one of them holds it under a name, and stops being watched when
    that name is rebound or deleted."""
    found = []
    for ref in _SHELLS:
        user_ns = getattr(ref(), "user_ns", None)
        if isinstance(user_ns, dict) and all(user_ns is not other for other in found):
            found.append(user_ns)
    main = sys.modules.get("__main__")
    ns = plain_getattr(main, "__dict__", None)
    if isinstance(ns, dict) and all(ns is not other for other in found):
        found.append(ns)
    ipython = loaded_module("IPython")
    if ipython is not None:
        try:
            shell = ipython.get_ipython()
        except Exception:  # noqa: BLE001 - fails closed: no shell
            shell = None
        user_ns = getattr(shell, "user_ns", None)
        if isinstance(user_ns, dict) and all(user_ns is not other for other in found):
            found.append(user_ns)
    return tuple(found)


def _arm(value: Any) -> int:
    cw = _cw
    for _ in range(64):
        status, detail = cw.arm(value, _anchors())
        if status != _NEED_TYPE:
            return status
        ok, slots, views = classify(detail)
        cw.set_type_verdict(detail, ok, slots, views)
    return -1


#: The ids of the values `digest` arms at their first sight
#: (`arm_at_first_sight`), each with how many of its blocks are open.
_ARM_FIRST: dict[int, int] = {}


@contextlib.contextmanager
def arm_at_first_sight(value: Any):
    """Inside it, `digest` arms *value* the first time it sees it, where it
    otherwise only notes the sighting and arms it at the second: for a
    value certain to be digested again soon, unchanged or not (a loop's
    candidate, fingerprinted before the loop and after it). The digest is
    the same; the one after it is then handed back while the watchers prove
    the value unchanged. Only *value* itself, never what it holds: the
    caller keeps it alive while the block lasts, so its id names no other
    object."""
    if _cw is None:
        yield
        return
    key = id(value)
    _ARM_FIRST[key] = _ARM_FIRST.get(key, 0) + 1
    try:
        yield
    finally:
        left = _ARM_FIRST[key] - 1
        if left:
            _ARM_FIRST[key] = left
        else:
            del _ARM_FIRST[key]


def digest(
    value: Any,
    compute: Callable[[Any], Any],
    kind: int = KIND_VALUE,
    keep: Callable[[Any, Any], bool] | None = None,
    agree: Callable[[Any, Any], bool] | None = None,
) -> Any:
    """``compute(value)``, or the digest it gave before when the watchers
    prove *value* unchanged since then. *keep* says whether a computed
    digest may be reused at all (an identity fallback may not). *agree*,
    for a digest that holds of *value* only with what the caller reads
    again on each reuse: whether a reused digest and a fresh one give the
    caller the same answer, which ``CASH_CWATCH_VERIFY=1`` checks in place
    of their equality."""
    cw = _cw
    if cw is None:
        return compute(value)
    found = cw.check(value, kind)
    if type(found) is not int:
        if VERIFY:
            _verify(value, compute, found, agree)
        return found
    if found == _FIRST and id(value) not in _ARM_FIRST:
        t0 = perf_counter()
        result = compute(value)
        cw.seen(value, perf_counter() - t0)
        return result
    if found != _ARM and found != _FIRST:
        return compute(value)
    status = _arm(value)
    if status == _KEPT:
        # Re-armed after keys were added that the walk found all views, which
        # no digest reads (`kept_state.derived_views`): the digests stand.
        found = cw.check(value, kind)
        if type(found) is not int:
            if VERIFY:
                _verify(value, compute, found, agree)
            return found
        status = _ARMED
    if status != _ARMED and status != _ALREADY:
        return compute(value)
    t0 = perf_counter()
    result = compute(value)
    seconds = perf_counter() - t0
    if keep is None or keep(value, result):
        cw.commit(value, kind, result, seconds)
    return result


def adopt(value: Any, found: Any, kind: int = KIND_VALUE) -> bool:
    """Arm *value* now and keep *found* as its digest of *kind*, as
    `digest` keeps one it computed: *found* must be the very digest that
    kind's ``compute`` gives *value* as it is now, worked out by the caller
    from the same bytes (a call's store digested its result, and only the
    binding of a name ran since). The next `digest` of *value* is handed
    back while the watchers prove it unchanged. True when kept."""
    cw = _cw
    if cw is None:
        return False
    status = _arm(value)
    if status != _ARMED and status != _ALREADY and status != _KEPT:
        return False
    return bool(cw.commit(value, kind, found, 0.0))


#: Tokens `tag` hands out, each once in this process.
_TOKENS = itertools.count()


def tag(value: Any) -> None:
    """Give *value*, an argument the decorator's key walked as it is (no
    marker stands for it), a token of its own while the watchers prove it
    unchanged since it was armed: the fast hit path (`hit_memo`) keys a call
    by it. A new token for each version, never one seen before, so a value
    that changed and an equal copy never share one. Nothing when *value* is
    not armed or changed since."""
    cw = _cw
    if cw is None or cw.peek(value, KIND_WALKED) is not None:
        return
    cw.commit(value, KIND_WALKED, ("__cash_walked__", next(_TOKENS)), 0.0)


def gen(value: Any) -> int | None:
    """The arm generation of *value* while it is tracked and not seen
    changed, else None: one number per arm in this process, never handed
    out twice. Reads no content, so a write shows only at the next check
    (`peek`)."""
    cw = _cw
    if cw is None:
        return None
    return cw.gen(value)


def peek(value: Any, kind: int = KIND_VALUE) -> Any:
    """The digest of *kind* kept for *value* when the watchers prove it
    unchanged since, else None. Unlike `digest` it counts no sighting."""
    if _cw is None:
        return None
    return _cw.peek(value, kind)


#: Reuses checked by ``CASH_CWATCH_VERIFY=1`` in this process.
VERIFIED = [0]


def _verify(
    value: Any, compute: Callable[[Any], Any], reused: Any, agree: Callable[[Any, Any], bool] | None = None
) -> None:
    fresh = compute(value)
    VERIFIED[0] += 1
    if fresh != reused if agree is None else not agree(reused, fresh):
        raise WatchMismatch(
            f"cash._cwatch reused a stale digest for a {class_module(type(value))}.{class_qualname(type(value))}: "
            f"{reused!r} != {fresh!r}"
        )


def forget(value: Any) -> None:
    """Stop watching *value*."""
    if _cw is not None:
        _cw.forget(value)


def reset() -> None:
    """Drop every watched value and every class verdict."""
    if _cw is not None:
        _cw.reset()
        _cw.configure(
            dispatch_table=copyreg.dispatch_table,
            extension_registry=getattr(copyreg, "_extension_registry", None),
            views_of=_views_of,
            metaclasses=_PLAIN_METACLASSES[1:],
        )


def stats() -> dict:
    """The watch table's counters and size, or ``{"enabled": False, ...}``."""
    if _cw is None:
        return {"enabled": False, "reason": REASON}
    found = dict(_cw.stats())
    found["enabled"] = True
    found["verify"] = VERIFY
    return found


def status_line() -> str:
    """``%cash_status``'s ``fast_path``: on or off and why (`_native`), and
    while on, how big the watch table is and how often it saved a hash."""
    line = _native.status_line()
    if _cw is None:
        return line
    from .units import human_bytes

    s = _cw.stats()
    return (
        f"{line}; watch table {human_bytes(s['table_bytes'])} of {human_bytes(s['budget'])}, "
        f"{s['roots']} value{'s' if s['roots'] != 1 else ''} watched, "
        f"{s['hits']} hash{'es' if s['hits'] != 1 else ''} skipped" + (", verify mode" if VERIFY else "")
    )


#: Arm the watchers on *value*, for callers outside this module.
arm_value = _arm
