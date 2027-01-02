"""The settings of a library a cached body read as it ran, checked on lookup.

A library keeps settings outside any argument: ``sc.settings.n_jobs`` (a
property of the settings class's metaclass returning ``cls._n_jobs``),
``sklearn.set_config(transform_output="pandas")`` (a dict in a thread-local),
``pd.set_option("display.precision", 2)`` (a module's dict), NumPy's print
options (a ``ContextVar``), a ``ContextVar`` of the user's. The key reads the
user's code, and a library only by its installed version, so a call made
after a setting changed was served the result made under the old one.

What a body reads of them is found as it runs: the code it ran, the user's
and the libraries' (`code_trace` records both: library code is armed for
it on first sight), each read by the global names its bytecode loads and the
attribute chains it follows from them (``settings.n_jobs``,
``_threadlocal.global_config``, ``VAR.get``). What each chain ends on is
taken as the first code reading it starts in the call (`first_reads`) and
kept with the entry (`build`): the result came of the value the body read,
not of what it left there: torch's ``cached_backends``, which an optimizer
step fills, was kept filled, and a new process, which starts it empty, was
never served. What the call changed as it ran is checked on what it read
first: a counter it bumps (``n += 1``, ``state["n"] += 1``, a list it
appends to) misses once bumped. Only a dict it added entries to and changed
no entry of is a cache (``"a"`` and ``"w"`` below). What a module the body
imports sets as it loads is read after the body. A name or attribute the
code that ran binds before any of it read it, or binds only to constants (a
latch set once, numba's ``_already_initialized = True``), is not kept: what
the call set, a hit finds set the same. Nor is a value of `PROCESS_STATE`, a
library's counter its source shows only names what it makes, or a list it
makes of a set in the order each process hashes it. What is kept:

``("v", module, "a.b", fingerprint)``
    plain data: an atom, an enum member, or lists, tuples, sets and dicts of
    them (a library's ``_global_config``);
``("c", module, "VAR", fingerprint)``
    a ``ContextVar``: the value it holds in the context the body ran in;
``("k", module, "a.b#[keys]", fingerprint)``
    one entry of a dict of settings: a chain only ever subscripted by
    constant strings (``config["display"]["precision"]``), or the dict a
    `KEYED_READERS` function reads by the key it is handed (pandas'
    ``get_option``). Only the entries read are checked: pandas' registry
    holds defaults a script and a notebook kernel set apart, and grows as
    modules register options. A dict read any other way is checked whole;
``("a", module, "a.b#[key]", fingerprint)`` and ``("w", module, "a.b", keys)``
    a dict the call itself added entries to as it ran, a cache it fills
    (NumPy's ``iinfo._max_vals``, torch's ``cached_backends``): each entry
    it held as first read is a ``"k"`` item, each one the call added is
    either not there or what the call put there, and ``"w"`` (a JSON list)
    holds every key it may have. A new process that has not filled it yet,
    or has filled it the same, is served; one holding another key is not.
    ``("a", module, "a.b", fingerprint)``, with no keys: an attribute of a
    per-thread holder (``threading.local``) the thread did not have when
    the call first read it, served while the thread has none or holds
    what the call left there (`ABSENT`: while it has none);
``("x", module, "a.b", [process, fingerprint, compiled module, name])``
    a table a compiled module filled as it loaded (numba's ``c_helpers``,
    its C helpers' addresses), or an entry of one: compared in the process
    that stored it; in another, only that the chain still reaches the
    compiled module's table;
``("t", module, "Cls.name", fingerprint)``
    an attribute of a library's class a method that ran reads off ``self``
    or ``cls`` (`self_names`), by the class it ran on (`class_reads`): an
    atom, an enum member or a tuple of them, which a program sets on the
    class (``Model.scale = 5``) as a setting, as the method first read it.
    Checked as a ``"v"`` item; a fast hit needs no check while the class is
    watched (`classes_watched`). A method that may read one is never `QUIET`
    (`_reads_class_settings`): each traced miss sees the class it runs on;
``("s", name, "", fingerprint)``
    state kept in C that no chain reaches: NumPy's error handling
    (``np.errstate``, ``np.seterr``) for a call that reached NumPy,
    ``decimal``'s context for one that reached ``decimal``, the locale for
    one that reached ``locale``; or the answer of a getter in C of a
    process-wide setting the call reached (``atexit._ncallbacks``,
    ``sys.getrecursionlimit``, ``socket.getdefaulttimeout``,
    ``time.strftime`` by the time zone: `_GETTERS`). One that cannot be
    read here (the umask, off Linux) keeps the call from being stored.

``("r", "", recipe, digest)``
    an object pickled by reference that the body found by a lookup as it
    ran (`lookups_seen.watching_call`): what a call returns
    (``logging.getLogger('app')``, which pickles as that call) or a
    module's attribute (``logging.root``), with the state it had when
    found. *recipe* finds it again (`reference_states`): a lookup serves
    the entry only while what it finds digests the same, so
    ``logging.getLogger('app').level`` is read under the level set now.
    One that could not be read keeps the call from being stored
    (`with_looked_up`).

A chain passing a per-thread holder (``threading.local``) reads its
attribute as the thread reading it sees it, in its per-thread ``__dict__``:
scikit-learn's ``_threadlocal.global_config``, which ``set_config`` and
``config_context`` change and ``_global_config`` never sees. A thread that
has not set one yet reads the library's default for it where
`THREAD_DEFAULTS` names one, else reads it as absent.

A lookup follows each chain again and serves the entry only while every one
ends on the same fingerprint (`changed`). A chain ending on anything else (a
function, a class, a cache of objects) is not kept: code is keyed by the
library's version, and objects are not settings. Nor is what a method of an
object reads (``options.get("x")``): an object's ``__dict__`` holds the
caches it fills lazily too (numba's types cache their ``str``), and a new
process, which has not filled them yet, would never be served. A ``ContextVar`` holding a
value that is not plain data cannot be checked: the call is not stored
(`build` says why), and runs with a warning. The standard library's own
module state is not followed, except the specials above and an object
found by a lookup (``"r"``).

Names the code that ran binds itself (``global _cache; _cache = ...``) are
left out: what the call set, a hit would find set the same.
"""

from __future__ import annotations

import copy
import dis
import enum
import hashlib
import importlib
import json
import os
import re
import sys
import threading
import types
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextvars import ContextVar
from typing import Any

from .. import _weak
from .._frame_locals import frame_local
from .._type_memo import class_dict, class_module, class_mro, class_name, class_qualname
from .._user_attrs import attribute_or, named_attr, plain_getattr, static_attr
from ..loaded_modules import loaded_module

__all__ = [
    "KEYED_NAMES",
    "LOOKUPS_PAST_BUDGET",
    "LOOKUP_UNREAD",
    "build",
    "changed",
    "counts_file",
    "first_reads",
    "keyed_argument",
    "note_served",
    "reaches_library",
    "read_before",
    "refusal_text",
    "with_looked_up",
]

_MISSING = object()
#: The fingerprint of a settings entry that is not there.
ABSENT = "absent"
_ATOMS = (type(None), bool, int, float, complex, str, bytes)
#: How many items one fingerprint looks through before giving up.
_BUDGET = 20000
#: How many items one call keeps at most: more, and the call is not stored.
_MAX_ITEMS = 2000

_STDLIB = frozenset(getattr(sys, "stdlib_module_names", ())) | {"builtins", "__future__"}
#: Top-level packages whose state lives in C, read by `_SPECIALS`.
_SPECIAL_TOPS = frozenset({"numpy", "decimal", "_decimal", "_pydecimal"})

_lock = threading.Lock()

#: Per-thread holders (``threading.local``, and the pure-Python one of
#: ``_threading_local``): a library keeps settings in one so each thread
#: has its own (scikit-learn's ``_threadlocal.global_config``, which
#: ``set_config`` and ``config_context`` change). An attribute of one is
#: read as the thread reading it sees it, in its per-thread ``__dict__``.
_LOCALS: tuple[type, ...] = (threading.local,)
try:
    import _threading_local  # noqa: PLC2701 - the pure-Python threading.local, a class to recognise

    _LOCALS = (threading.local, _threading_local.local)
except ImportError:  # pragma: no cover - always there in CPython
    pass

#: What a thread that has not set a per-thread holder's attribute yet reads
#: there, as the library makes it on first use: ``(module, holder,
#: attribute)`` -> the global of *module* it is a copy of. Curated from each
#: library's source. A thread without the attribute reads as holding that
#: global, so a call that read it on a thread before the library made it is
#: served on one that has it the same, and in a new process. Any other
#: attribute a thread did not have is read as absent (see `build`).
THREAD_DEFAULTS: dict[tuple[str, str, str], str] = {
    # sklearn/_config.py, ``_get_threadlocal_config``: ``if not
    # hasattr(_threadlocal, "global_config"): _threadlocal.global_config =
    # _global_config.copy()``; ``set_config`` and ``config_context`` change
    # that copy in place.
    ("sklearn._config", "_threadlocal", "global_config"): "_global_config",
}


def _thread_default(holder: Any, name: str) -> Any:
    """What *holder* (a per-thread holder without attribute *name* on this
    thread) reads as by `THREAD_DEFAULTS`; `_MISSING` for none."""
    for (module, local, attr), source in THREAD_DEFAULTS.items():
        if attr != name:
            continue
        mod = sys.modules.get(module)
        if mod is not None and mod.__dict__.get(local) is holder:
            return mod.__dict__.get(source, _MISSING)
    return _MISSING


def _local_attr(holder: Any, name: str) -> Any:
    """*holder*'s attribute *name* as this thread sees it, or its
    `THREAD_DEFAULTS` value; `_MISSING` for neither."""
    held = holder.__dict__.get(name, _MISSING)
    return _thread_default(holder, name) if held is _MISSING else held


class CodeSet:
    """Code objects, by identity. Two code objects compare equal when their
    bytecode, names and constants do, whatever file they come from: a
    module imported again from another folder (or a function of the user's
    written like a library's) is other code, and a ``WeakSet`` took it for
    the code it had."""

    __slots__ = ("_refs",)

    def __init__(self) -> None:
        self._refs: dict[int, Any] = {}

    def __contains__(self, code: Any) -> bool:
        ref = self._refs.get(id(code))
        return ref is not None and ref() is code

    def __len__(self) -> int:
        return len(self._refs)

    def __iter__(self) -> Iterator[types.CodeType]:
        """The code held, alive."""
        return iter([code for code in (ref() for ref in list(self._refs.values())) if code is not None])

    def add(self, code: types.CodeType) -> None:
        key = id(code)
        refs = self._refs

        def gone(ref: Any, key: int = key) -> None:
            if refs.get(key) is ref:
                del refs[key]

        refs[key] = _weak.ref(code, gone)

    def discard(self, code: types.CodeType) -> None:
        if code in self:
            del self._refs[id(code)]


class CodeMap:
    """Code object -> a value, held weakly and by identity (see `CodeSet`).

    Not a ``WeakKeyDictionary``: a code object does not keep its hash, so
    each lookup there hashed the code's bytecode, names and constants
    again, about 4 us for a pandas method. The recorder looks code up
    several times at each start of a library's code a traced call runs:
    a ``pvlib`` call starting 160 of pandas' methods spent more on those
    hashes than on its own body."""

    __slots__ = ("_held",)

    def __init__(self) -> None:
        self._held: dict[int, tuple[Any, Any]] = {}

    def get(self, code: Any, default: Any = None) -> Any:
        found = self._held.get(id(code))
        if found is None or found[0]() is not code:
            return default
        return found[1]

    def __contains__(self, code: Any) -> bool:
        found = self._held.get(id(code))
        return found is not None and found[0]() is code

    def __getitem__(self, code: Any) -> Any:
        found = self._held.get(id(code))
        if found is None or found[0]() is not code:
            raise KeyError(code)
        return found[1]

    def __setitem__(self, code: types.CodeType, value: Any) -> None:
        key = id(code)
        held = self._held
        found = held.get(key)
        if found is not None and found[0]() is code:
            held[key] = (found[0], value)
            return

        def gone(ref: Any, key: int = key) -> None:
            entry = held.get(key)
            if entry is not None and entry[0] is ref:
                del held[key]

        held[key] = (_weak.ref(code, gone), value)

    def __len__(self) -> int:
        return len(self._held)


#: code -> ``(chains, globals it binds)`` of its bytecode.
_CHAINS = CodeMap()


#: A library's code that reads no setting: every chain it follows ends on
#: code or an object. The recorder stops arming it (`code_trace`), which
#: is most of what watching a library costs a miss.
QUIET = CodeSet()
#: Whether this process has said KEY-LIBRARY-STATE-UNSEEN: a call stored
#: without its body recorded (``CASH_TRACE=0``, a coroutine),
#: or a notebook statement stored without its run recorded, has no setting
#: checked, said once (`CallRunner._warn_settings_unseen`, the statement
#: processor's `_warn_settings_unseen`).
UNSEEN_SAID = False
#: filename -> whether code there is a library's (`counts_file`).
_FILES: dict[str, bool] = {}


# -- what code counts -----------------------------------------------------------


def counts_file(filename: str) -> bool:
    """Is code in *filename* a library's: installed, not the standard
    library's, not cash's, not the user's?"""
    known = _FILES.get(filename)
    if known is not None:
        return known
    from ..install_paths import interpreter_roots, is_cash_path, is_installed_path, normcase_path

    verdict = False
    if filename and not filename.startswith("<"):
        try:
            path = normcase_path(filename)
            verdict = (
                is_installed_path(filename)
                and not is_cash_path(filename)
                and not (path.startswith(interpreter_roots()) and "site-packages" not in path)
            )
        except Exception:  # noqa: BLE001 - a path that cannot be judged is not a library's
            verdict = False
    if len(_FILES) > 8192:
        _FILES.clear()
    _FILES[filename] = verdict
    return verdict


def _top(name: Any) -> str:
    return name.partition(".")[0] if isinstance(name, str) else ""


def _owner(v: Any) -> str:
    """The top-level package that owns *v*: a module's, a class's or
    function's ``__module__``, else its type's."""
    # A class first, by its real type: ``isinstance(v, ModuleType)`` would
    # ask it for its ``__class__``, which a metaclass's hook answers.
    if isinstance(v, (type, types.FunctionType, types.BuiltinFunctionType)):
        return _top(plain_getattr(v, "__module__", None))
    if isinstance(v, types.ModuleType):
        return _top(class_name(v))
    return _top(class_module(type(v)))


def _library_owner(top: str) -> bool:
    if not top or top in _STDLIB or top == "cash":
        return False
    mod = sys.modules.get(top)
    if mod is None:
        return False
    from ..install_paths import is_user_module

    try:
        return not is_user_module(mod)
    except Exception:  # noqa: BLE001 - a module that cannot be judged is not followed
        return False


def reaches_library(values: Iterable[Any]) -> bool:
    """Is one of *values* a library's: a module, class or function of an
    installed package outside the standard library, or an object of such a
    class? What a statement reads that says it may run library code, where
    nothing records what it ran (`UNSEEN_SAID`)."""
    return any(_library_owner(_owner(v)) for v in values)


# -- the chains a code reads ----------------------------------------------------


_OP = dis.opmap
_LOAD_GLOBAL, _LOAD_NAME, _LOAD_ATTR = _OP["LOAD_GLOBAL"], _OP["LOAD_NAME"], _OP["LOAD_ATTR"]
_STORES = frozenset({_OP["STORE_GLOBAL"], _OP["DELETE_GLOBAL"]})
_ATTR_STORES = frozenset({_OP["STORE_ATTR"], _OP["DELETE_ATTR"]})
_EXTENDED_ARG, _CACHE = _OP["EXTENDED_ARG"], _OP.get("CACHE", -1)
_NOP = _OP.get("NOP", -1)
_LOAD_DEREF = _OP.get("LOAD_DEREF", -1)
_LOAD_CONST = _OP["LOAD_CONST"]
#: What a store's target is loaded with between its value and the store.
_TARGET_LOADS = frozenset(
    code for name, code in _OP.items() if name.startswith(("LOAD_FAST", "LOAD_GLOBAL", "LOAD_NAME", "LOAD_DEREF"))
) | {_LOAD_ATTR, _OP.get("LOAD_SMALL_INT", -1), _OP.get("PUSH_NULL", -1)}
#: A subscript: its own op before 3.14, a ``BINARY_OP`` from it.
_BINARY_SUBSCR = _OP.get("BINARY_SUBSCR", -1)
_BINARY_OP = _OP.get("BINARY_OP", -1)
_NB_SUBSCR = next((i for i, (name, _sign) in enumerate(getattr(dis, "_nb_ops", ())) if name == "NB_SUBSCR"), -1)
#: A chain from a closure's variable, not a global, starts with this mark.
DEREF = "@"
#: LOAD_GLOBAL and LOAD_ATTR keep a flag in the low bit of their argument:
#: the name index is the rest.
_SHIFT_GLOBAL = 1
_SHIFT_ATTR = 1


def _chains(
    code: types.CodeType,
) -> tuple[tuple[tuple[str, ...], ...], frozenset[str], Mapping[tuple[str, ...], frozenset]]:
    """The attribute chains *code* follows from a global name, the globals
    it binds (and, as ``".name"``, the attributes it sets), the chains it
    only ever subscripts by constant strings -> those key paths
    (``config["display"]["precision"]``), and the names and attributes it
    binds to something other than a constant: read off its bytecode, once."""
    held = _CHAINS.get(code)
    if held is not None:
        return held
    names = code.co_names
    consts = code.co_consts
    raw = code.co_code
    chains: set[tuple[str, ...]] = set()
    stores: set[str] = set()
    #: Stores of a value that is not a constant (``n += 1``, ``x = f()``).
    computed: set[str] = set()
    #: A constant was loaded, and since then only what a store's target
    #: is loaded with: the next store binds that constant.
    const = False
    paths: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
    whole: set[tuple[str, ...]] = set()
    cur: list[str] | None = None
    #: The constant keys the chain in *cur* was subscripted by so far, and
    #: a constant loaded after them not yet seen subscripting it.
    keys: list[str] | None = None
    pending: Any = _MISSING

    def end() -> None:
        if not cur:
            return
        chain = tuple(cur)
        chains.add(chain)
        if keys:
            # What the subscripts reached, its whole value (a constant
            # loaded after them is an operand of what follows).
            paths.setdefault(chain, set()).add(tuple(keys))
        else:
            whole.add(chain)

    ext = 0
    for i in range(0, len(raw), 2):
        op = raw[i]
        arg = raw[i + 1] | ext
        if op == _EXTENDED_ARG:
            ext = arg << 8
            continue
        ext = 0
        if op == _CACHE or op == _NOP:
            continue
        if op in _STORES or op in _ATTR_STORES:
            name = names[arg] if op in _STORES else "." + names[arg]
            if not const:
                computed.add(name)
        if op == _LOAD_CONST:
            const = True
        elif op not in _TARGET_LOADS:
            const = False
        if cur is not None:
            if op == _LOAD_ATTR and keys is None:
                cur.append(names[arg >> _SHIFT_ATTR])
                continue
            if op == _LOAD_CONST and pending is _MISSING and type(consts[arg]) is str:
                pending = consts[arg]
                continue
            if pending is not _MISSING and (op == _BINARY_SUBSCR or (op == _BINARY_OP and arg == _NB_SUBSCR)):
                keys = [*(keys or ()), pending]
                pending = _MISSING
                continue
            end()
            cur, keys, pending = None, None, _MISSING
        if op == _LOAD_GLOBAL or op == _LOAD_NAME:
            cur = [names[arg >> _SHIFT_GLOBAL if op == _LOAD_GLOBAL else arg]]
            continue
        if op == _LOAD_DEREF:
            try:
                name = code._varname_from_oparg(arg)  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001 - a Python without it: closures are not followed
                continue
            if name in code.co_freevars:
                cur = [DEREF + name]
            continue
        if op in _STORES:
            stores.add(names[arg])
        elif op in _ATTR_STORES:
            stores.add("." + names[arg])
    end()
    keyed = {chain: frozenset(found) for chain, found in paths.items() if chain not in whole}
    held = (tuple(sorted(chains)), frozenset(stores), keyed, frozenset(computed))
    with _lock:
        _CHAINS[code] = held
    return held


# -- fingerprints ---------------------------------------------------------------


class _TooBig(Exception):
    pass


def _canon(v: Any, out: list[str], budget: list[int]) -> bool:
    """Append *v*'s canonical text to *out*; False when it is not plain data."""
    budget[0] -= 1
    if budget[0] < 0:
        raise _TooBig
    t = type(v)
    if t in _ATOMS:
        out.append(f"{t.__name__}:{v!r}")
        return True
    if isinstance(v, enum.Enum):
        out.append(f"E:{t.__module__}.{t.__qualname__}.{v.name}")
        return True
    if t is tuple or t is list or (isinstance(v, tuple) and hasattr(t, "_fields")):
        out.append(f"{t.__name__}(")
        for x in v:
            if not _canon(x, out, budget):
                return False
        out.append(")")
        return True
    if t is set or t is frozenset:
        parts = []
        for x in v:
            one: list[str] = []
            if not _canon(x, one, budget):
                return False
            parts.append("".join(one))
        out.append(f"{t.__name__}{{{','.join(sorted(parts))}}}")
        return True
    if t is dict:
        parts = []
        for k, x in list(v.items()):
            one = []
            if not (_canon(k, one, budget) and _canon(x, one, budget)):
                return False
            parts.append("\0".join(one))
        out.append(f"dict{{{','.join(sorted(parts))}}}")
        return True
    return False


def fingerprint(v: Any) -> str | None:
    """*v*'s fingerprint as plain data, or None when it is not."""
    t = type(v)
    if t in _ATOMS:
        text = f"{t.__name__}:{v!r}"
        return text if len(text) <= 96 else "#" + hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()
    out: list[str] = []
    try:
        if not _canon(v, out, [_BUDGET]):
            return None
    except (_TooBig, RecursionError):
        return None
    except Exception:  # noqa: BLE001 - a container changed while read: not plain enough
        return None
    text = "".join(out)
    return text if len(text) <= 96 else "#" + hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()


def _plain(v: Any) -> bool:
    t = type(v)
    # A class is neither: ``isinstance`` would ask it for its ``__class__``,
    # which a metaclass's hook of the user's answers.
    return (
        t in _ATOMS
        or t in (tuple, list, set, frozenset, dict)
        or (not issubclass(t, type) and isinstance(v, (enum.Enum, tuple)))
    )


#: ``[extobj, state]`` of the last `_numpy_state`: NumPy 2 keeps the error
#: handling in one object a ContextVar holds, replaced on every change.
_NUMPY_LAST: list[Any] = [_MISSING, ""]


def _numpy_state() -> str:
    np = loaded_module("numpy")
    if np is None:
        return "absent"
    config = loaded_module("numpy._core._ufunc_config")
    var = getattr(config, "_extobj_contextvar", None)
    if type(var) is not ContextVar:
        return _numpy_compute(np)
    # Never set in this context: the default, the same object each time.
    ext = var.get(None)
    if ext is _NUMPY_LAST[0]:
        return _NUMPY_LAST[1]
    state = _numpy_compute(np)
    _NUMPY_LAST[:] = [ext, state]
    return state


def _numpy_compute(np: Any) -> str:
    try:
        call = np.geterrcall()
        name = None if call is None else f"{getattr(call, '__module__', '?')}.{getattr(call, '__qualname__', '?')}"
        return repr((sorted(np.geterr().items()), np.getbufsize(), name))
    except Exception:  # noqa: BLE001 - a numpy without them
        return "unreadable"


def _decimal_state() -> str:
    mod = loaded_module("decimal")
    if mod is None:
        return "absent"
    try:
        ctx = mod.getcontext()
        traps = sorted(k.__name__ for k, on in ctx.traps.items() if on)
        return repr((ctx.prec, ctx.rounding, ctx.Emin, ctx.Emax, ctx.capitals, ctx.clamp, traps))
    except Exception:  # noqa: BLE001 - unreadable context
        return "unreadable"


_SPECIALS = {"numpy": _numpy_state, "decimal": _decimal_state}


def _module_now(name: str) -> Any:
    """Module *name*, imported when it is not yet: a special is read on a
    lookup in a process that may not have imported it."""
    return sys.modules.get(name) or importlib.import_module(name)


def _answer(module: str, name: str) -> Any:
    """A special reading what getter *name* of *module* answers, called
    with no argument."""
    return lambda: repr(getattr(_module_now(module), name)())


def _handler_name(handler: Any) -> str:
    """A signal handler as the same in another process: a default (an
    int, ``SIG_DFL``) by its value, a function by its qualified name."""
    if handler is None or type(handler) is int or isinstance(handler, enum.Enum):
        return repr(int(handler)) if handler is not None else "None"
    return f"{plain_getattr(handler, '__module__', '?')}.{plain_getattr(handler, '__qualname__', '?')}"


def _signal_handlers() -> str:
    signal = _module_now("signal")
    found = []
    for signum in sorted(signal.valid_signals()):
        try:
            found.append((int(signum), _handler_name(signal.getsignal(signum))))
        except (OSError, ValueError):
            continue
    return repr(found)


def _resource_limits() -> str:
    resource = _module_now("resource")
    found = []
    for name in sorted(n for n in dir(resource) if n.startswith("RLIMIT_")):
        try:
            found.append((name, resource.getrlimit(getattr(resource, name))))
        except (OSError, ValueError):
            continue
    return repr(found)


def _locale_state() -> str:
    """Every category's locale, as ``setlocale(LC_ALL)`` asks: what
    ``locale.getlocale``, ``localeconv``, ``strxfrm``, ``atof`` and
    ``format_string`` answer by."""
    mod = loaded_module("_locale")
    if mod is None:
        return "absent"
    return repr(mod.setlocale(mod.LC_ALL))


def _time_zone() -> str:
    """The zone ``time.tzset`` last read from ``TZ``, and the ``LC_TIME``
    locale: what ``time.localtime``, ``mktime``, ``ctime`` and
    ``strftime`` answer by."""
    time = _module_now("time")
    mod = loaded_module("_locale")
    names = mod.setlocale(mod.LC_TIME) if mod is not None else "absent"
    return repr((time.timezone, time.altzone, time.daylight, time.tzname, names))


def _umask() -> str | None:
    """The process's umask, read without setting it (``/proc/self/status``,
    Linux); None where it cannot be: ``os.umask`` sets one to answer the
    one it replaced, so a call reaching it is not stored (`build`)."""
    from ..tracking.tracker_context import untracked

    try:
        with untracked(), open("/proc/self/status", encoding="ascii", errors="replace") as status:
            for line in status:
                if line.startswith("Umask:"):
                    return line.split()[1]
    except OSError:
        return None
    return None


#: The getters of process-wide settings kept in C that no chain reaches
#: (`process_registries` counts some as registries): ``(module, name)`` ->
#: the special a call reaching one keeps, with its answer, by the getter's
#: dotted name unless named here. A body returning
#: ``atexit._ncallbacks()`` was served the count of the run that stored it,
#: after a cell had registered another; ``socket.getdefaulttimeout()``,
#: ``gc.get_threshold()``, ``threading.stack_size()`` or
#: ``resource.getrlimit(...)`` the setting of the run before. Settings fixed
#: for the life of a process (``sys.getdefaultencoding``,
#: ``sys.getfilesystemencoding``, ``sys.flags``) are not here, nor what a
#: chain reaches (``warnings.filters``) or another special reads (NumPy's
#: ``geterr``, ``decimal.getcontext``).
_GETTERS: dict[tuple[str, str], str] = {
    ("atexit", "_ncallbacks"): "atexit._ncallbacks",
    ("sys", "getrecursionlimit"): "sys.getrecursionlimit",
    ("sys", "getswitchinterval"): "sys.getswitchinterval",
    ("sys", "get_int_max_str_digits"): "sys.get_int_max_str_digits",
    ("sys", "getdlopenflags"): "sys.getdlopenflags",
    ("sys", "get_coroutine_origin_tracking_depth"): "sys.get_coroutine_origin_tracking_depth",
    ("gc", "get_threshold"): "gc.get_threshold",
    ("gc", "isenabled"): "gc.isenabled",
    ("socket", "getdefaulttimeout"): "socket.getdefaulttimeout",
    ("_socket", "getdefaulttimeout"): "socket.getdefaulttimeout",
    ("threading", "stack_size"): "threading.stack_size",
    ("_thread", "stack_size"): "threading.stack_size",
    ("signal", "getsignal"): "signal handlers",
    ("resource", "getrlimit"): "resource limits",
    ("os", "umask"): "os.umask",
    ("time", "localtime"): "time zone",
    ("time", "mktime"): "time zone",
    ("time", "ctime"): "time zone",
    ("time", "strftime"): "time zone",
}
_SPECIALS.update(
    {
        dotted: _answer(*dotted.split("."))
        for dotted in set(_GETTERS.values())
        if "." in dotted and " " not in dotted and dotted != "os.umask"
    }
)
_SPECIALS.update(
    {
        "signal handlers": _signal_handlers,
        "resource limits": _resource_limits,
        "time zone": _time_zone,
        "os.umask": _umask,
        "locale": _locale_state,
    }
)
#: How a special that is not a library's is named in a miss reason.
_SPECIAL_TEXT = {
    "signal handlers": "the signal handlers",
    "resource limits": "the process's resource limits",
    "time zone": "the time zone and the time locale",
    "os.umask": "the umask",
    "locale": "the locale",
}
#: ``id(getter) -> (getter, its special)``, for each module of `_GETTERS`
#: loaded so far (`_getter_special`), and ``len(sys.modules)`` when filled.
_GETTER_SPECIALS: dict[int, tuple[Any, str]] = {}
_GETTERS_AT = [-1]


def _getter_special(root: Any, chain: tuple[str, ...]) -> str | None:
    """The special of the `_GETTERS` getter *chain* reaches from *root*,
    the object its first name is bound to: the getter itself (``from sys
    import getrecursionlimit``) or a module's attribute
    (``atexit._ncallbacks``)."""
    if _GETTERS_AT[0] != len(sys.modules):
        with _lock:
            _GETTERS_AT[0] = len(sys.modules)
            for (module, name), special in _GETTERS.items():
                mod = sys.modules.get(module)
                getter = plain_getattr(mod, name, None) if mod is not None else None
                if getter is not None:
                    _GETTER_SPECIALS[id(getter)] = (getter, special)
    v = root
    if issubclass(type(root), types.ModuleType) and len(chain) > 1:
        v = root.__dict__.get(chain[1], _MISSING)
    held = _GETTER_SPECIALS.get(id(v))
    return held[1] if held is not None and held[0] is v else None


_SPECIAL_OF = {
    "numpy": "numpy",
    "decimal": "decimal",
    "_decimal": "decimal",
    "_pydecimal": "decimal",
    "locale": "locale",
    "_locale": "locale",
}
#: The ContextVars whose value is C state a special reads instead.
_SPECIAL_VARS = {"numpy.ufunc.extobj": "numpy"}


# -- following a chain ------------------------------------------------------------

_PLAIN_DESCRIPTORS = (
    property,
    types.MemberDescriptorType,
    types.GetSetDescriptorType,
    types.FunctionType,
    types.BuiltinFunctionType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    classmethod,
    staticmethod,
)


def _step(v: Any, name: str) -> Any:
    """``getattr(v, name)``, for an attribute a plain lookup or a property
    gives; `_MISSING` for one only ``__getattr__`` or another descriptor
    would."""
    if isinstance(v, types.ModuleType):
        return v.__dict__.get(name, _MISSING)
    if isinstance(v, _LOCALS):
        # This thread's attributes: `inspect.getattr_static` reads the
        # holder's own ``__dict__`` slot, which is no thread's.
        try:
            held = _local_attr(v, name)
        except Exception:  # noqa: BLE001 - an unreadable holder is not followed
            return _MISSING
        if held is not _MISSING:
            return held
    found = static_attr(v, name, _MISSING)
    if found is _MISSING:
        return _MISSING
    if hasattr(type(found), "__get__") and not isinstance(found, _PLAIN_DESCRIPTORS):
        return _MISSING
    try:
        return getattr(v, name)
    except Exception:  # noqa: BLE001 - an attribute that raises is not read
        return _MISSING


#: code -> the attributes it loads off its first argument (`self_names`).
_SELF_NAMES = CodeMap()


def self_names(code: types.CodeType) -> tuple[str, ...]:
    """The attributes *code* loads off its first argument (``self.scale``,
    ``cls.scale``), dunders left out: what a method reads of its class's
    attributes. Empty for code with no argument. Read off its bytecode, once."""
    held = _SELF_NAMES.get(code)
    if held is not None:
        return held
    names: set[str] = set()
    if code.co_argcount or code.co_posonlyargcount:
        try:
            names = _attrs_off_first(code) if _RAW_SCAN else _attrs_off_first_dis(code)
        except Exception:  # noqa: BLE001 - unreadable bytecode: nothing read off it
            names = set()
    held = tuple(sorted(names))
    with _lock:
        _SELF_NAMES[code] = held
    return held


def _attrs_off_first_dis(code: types.CodeType) -> set[str]:
    """`self_names` read through `dis`, where `_attrs_off_first` does not
    know the bytecode (`_raw_scan_opcodes`)."""
    names: set[str] = set()
    first = code.co_varnames[0]
    on_first = False
    for ins in dis.get_instructions(code):
        if on_first and ins.opname == "LOAD_ATTR" and isinstance(ins.argval, str):
            if not ins.argval.startswith("__"):
                names.add(ins.argval)
        if ins.opname.startswith("LOAD_FAST"):
            val = ins.argval
            on_first = (val[-1] if isinstance(val, tuple) and val else val) == first
        else:
            on_first = False
    return names


def _attrs_off_first(code: types.CodeType) -> set[str]:
    """`self_names` read off the raw bytecode: each
    ``LOAD_ATTR`` right after a load of local 0, the first argument (the
    second of a packed pair, ``LOAD_FAST_LOAD_FAST``, which is the one on
    top), its name ``co_names[arg >> 1]``. An ``EXTENDED_ARG`` is part of
    the instruction it extends, and a cache entry (opcode 0) is skipped.

    `dis.get_instructions` built an object per instruction: 0.24 ms per
    pandas method, paid for each library function the first traced call
    of a process ran (0.1 s of a 0.02 s GeoDataFrame constructor)."""
    names: set[str] = set()
    raw = code.co_code
    co_names = code.co_names
    on_first = False
    ext = 0
    for i in range(0, len(raw), 2):
        op = raw[i]
        if op == _CACHE:
            continue
        arg = raw[i + 1] | ext
        if op == _EXTENDED_ARG:
            ext = arg << 8
            continue
        ext = 0
        if on_first and op == _LOAD_ATTR:
            name = co_names[arg >> 1]
            if not name.startswith("__"):
                names.add(name)
        if op in _LOAD_LOCAL:
            on_first = arg == 0
        elif op in _LOAD_LOCAL_PAIR:
            on_first = arg & 15 == 0
        else:
            on_first = False
    return names


def _raw_scan_opcodes() -> tuple[bool, int, int, int, frozenset[int], frozenset[int]]:
    """What `_attrs_off_first` reads: whether this Python's bytecode is the
    one it knows, and the opcodes it looks for."""
    import opcode

    opmap = opcode.opmap
    single = frozenset(
        code for name, code in opmap.items() if name.startswith("LOAD_FAST") and name.count("LOAD_FAST") == 1
    )
    pair = frozenset(code for name, code in opmap.items() if name.count("LOAD_FAST") == 2)
    known = opmap.get("CACHE") == 0 and "LOAD_ATTR" in opmap and bool(single)
    return known, opmap.get("CACHE", -1), opmap.get("EXTENDED_ARG", -1), opmap.get("LOAD_ATTR", -1), single, pair


_RAW_SCAN, _CACHE, _EXTENDED_ARG, _LOAD_ATTR, _LOAD_LOCAL, _LOAD_LOCAL_PAIR = _raw_scan_opcodes()


def receiver_class(code: types.CodeType, frame: Any) -> type | None:
    """The class of what a method reading attributes off its first argument
    is starting on (the class itself for ``cls``), as it starts in *frame*."""
    if not self_names(code):
        return None
    try:
        recv = frame_local(frame, code.co_varnames[0])
    except Exception:  # noqa: BLE001 - unreadable locals: no receiver
        return None
    if recv is None:
        return None
    return recv if isinstance(recv, type) else type(recv)


def _frozen_plain(v: Any) -> bool:
    """Is *v* plain data that cannot change in place: an atom, an enum
    member, or a tuple or frozenset of such? A class's list, dict or set is
    most often a cache its methods fill (a registry, a memo): another in the
    next process, never a setting a program assigns."""
    t = type(v)
    if t in _ATOMS or isinstance(v, enum.Enum):
        return True
    if t is tuple or t is frozenset:
        return all(_frozen_plain(x) for x in v)
    return False


def _class_name(cls: Any) -> tuple[str, str] | None:
    """``(module, qualname)`` under which *cls* is found again (`_resolve`),
    or None for a class no name finds."""
    module = plain_getattr(cls, "__module__", None)
    qualname = plain_getattr(cls, "__qualname__", None)
    if not isinstance(module, str) or not isinstance(qualname, str) or "<" in qualname:
        return None
    try:
        if _resolve(module, tuple(qualname.split("."))) is not cls:
            return None
    except Exception:  # noqa: BLE001 - not found by its name
        return None
    return module, qualname


def _setting_on(cls: type, name: str) -> Any:
    """The library class of *cls*'s MRO that holds *name* as a class
    setting (`_frozen_plain`), or None."""
    for k in class_mro(cls) if isinstance(cls, type) else attribute_or(cls, "__mro__", ()):
        held = class_dict(k).get(name, _MISSING)
        if held is _MISSING:
            continue
        if _frozen_plain(held) and _library_owner(_owner(k)) and not _compiled(class_module(k)):
            return k
        return None
    return None


def class_reads(code: types.CodeType, cls: Any) -> dict[tuple[str, str], str]:
    """The attributes of a library's class *code* (a method that ran on
    *cls* or an instance of it) reads off ``self``/``cls``, plain data that
    cannot change in place: ``(module, "Cls.name")`` -> fingerprint now.
    Assigned on the class by the program (``Model.scale = 5``), one is what
    a later call reads: a key holding the library by its version alone
    served the old result."""
    found: dict[tuple[str, str], str] = {}
    if not isinstance(cls, type):
        return found
    holder: Any = _MISSING
    for name in self_names(code):
        k = _setting_on(cls, name)
        if k is None:
            continue
        if holder is _MISSING:
            # The receiver's class by its name; a class only the program
            # holds (a user's subclass) by the library class the attribute
            # is on.
            holder = _class_name(cls) if _library_owner(_owner(cls)) else None
        where = holder or _class_name(k)
        if where is None:
            continue
        try:
            fp = fingerprint(attribute_or(_resolve(where[0], tuple(where[1].split("."))), name, asked=True))
        except Exception:  # noqa: BLE001 - not read again by its name: not kept
            fp = None
        if fp is not None and (where[0], f"{where[1]}.{name}") not in PROCESS_STATE:
            found[(where[0], f"{where[1]}.{name}")] = fp
    return found


#: code -> may it read a class setting (`_reads_class_settings`).
_CLASS_READERS = CodeMap()
#: The most subclasses `_reads_class_settings` looks through.
_MAX_SUBCLASSES = 512


def _reads_class_settings(code: types.CodeType, g: Mapping[str, Any]) -> bool:
    """May *code*, a library's method, read a class setting off
    ``self``/``cls`` (`class_reads`) on some class it can run on: its own
    class or any subclass of it now loaded? Then it is never `QUIET`: each
    traced miss sees the class it runs on, so a call running it on a class
    whose attribute the program set is checked, whatever class an earlier
    call ran it on. True when its class cannot be found."""
    held = _CLASS_READERS.get(code)
    if held is not None:
        return held
    names = self_names(code)
    verdict = False
    if names:
        owner: Any = _MISSING
        qualname = code.co_qualname
        if "<" not in qualname and "." in qualname:
            owner = g.get(qualname.split(".")[0], _MISSING)
            for part in qualname.split(".")[1:-1]:
                owner = named_attr(owner, part, _MISSING) if owner is not _MISSING else _MISSING
        if not isinstance(owner, type):
            verdict = True
        else:
            seen: set[int] = set()
            todo = [owner]
            while todo and not verdict:
                cls = todo.pop()
                if id(cls) in seen:
                    continue
                seen.add(id(cls))
                if len(seen) > _MAX_SUBCLASSES:
                    verdict = True
                    break
                verdict = any(_setting_on(cls, name) is not None for name in names)
                try:
                    todo.extend(type.__subclasses__(cls))
                except TypeError:
                    pass
    with _lock:
        _CLASS_READERS[code] = verdict
    return verdict


def deref_roots(code: types.CodeType) -> tuple[str, ...]:
    """The closure variables of *code* a chain starts from."""
    return tuple(sorted({chain[0][1:] for chain in _chains(code)[0] if chain[0].startswith(DEREF)}))


def _follow(
    g: Mapping[str, Any], chain: tuple[str, ...], user: bool, *, unset: bool = False
) -> tuple[str, tuple[str, ...], Any] | None:
    """Where *chain* ends in *g*: ``(kind, the chain up to there, value)``,
    or None when it ends on nothing kept (see the module doc). *unset*:
    a chain stopping at an attribute a per-thread holder does not have
    (yet, on this thread) ends there as ``("l", the chain up to that
    attribute, holder)``."""
    v = g.get(chain[0], _MISSING)
    if v is _MISSING:
        return None
    if type(v) is not ContextVar and (user or not _plain(v)) and not (not user and isinstance(v, _LOCALS)):
        top = _owner(v)
        if user or top in _STDLIB:
            if not _library_owner(top) and top not in _SPECIAL_TOPS:
                return None
    i = 1
    while True:
        if type(v) is ContextVar:
            return None if _cash_var(v) else ("c", chain[:i], v)
        if _plain(v) and not isinstance(v, types.ModuleType):
            return ("v", chain[:i], v) if (i > 1 or not user) else None
        if i >= len(chain):
            return None
        nv = _step(v, chain[i])
        if nv is _MISSING:
            return ("l", chain[: i + 1], v) if unset and isinstance(v, _LOCALS) else None
        v = nv
        i += 1


#: ``[len(sys.modules) when taken, ids of cash's module-level ContextVars]``.
_CASH_VARS: list[Any] = [-1, frozenset()]


def _cash_var(v: ContextVar) -> bool:
    """Is *v* a ``ContextVar`` of cash's own (the file tracker in force,
    ``cash.tracking.tracker_context.active_tracker``)? Cash's state, set
    around the very code it records, never a setting the result came of,
    under whatever name the code that ran reads it."""
    if _CASH_VARS[0] != len(sys.modules):
        ids = set()
        for name, mod in list(sys.modules.items()):
            if (name == "cash" or name.startswith("cash.")) and mod is not None:
                ids.update(id(x) for x in list(plain_getattr(mod, "__dict__", {}).values()) if type(x) is ContextVar)
        _CASH_VARS[:] = [len(sys.modules), frozenset(ids)]
    return id(v) in _CASH_VARS[1]


def _resolve(module: str, names: tuple[str, ...]) -> Any:
    """The value at *names* in *module* now, as `_follow` reached it."""
    mod = sys.modules.get(module)
    if mod is None:
        mod = importlib.import_module(module)
    v = mod.__dict__[names[0]]
    for name in names[1:]:
        if isinstance(v, types.ModuleType):
            v = v.__dict__[name]
        elif isinstance(v, _LOCALS) and name not in v.__dict__:
            v = _local_attr(v, name)
            if v is _MISSING:
                raise AttributeError(name)
        else:
            v = named_attr(v, name)
    return v


#: The types whose value cannot change while the same object: a chain that
#: ends on the very object it ended on last time ends on the same value.
_FIXED = frozenset({type(None), bool, int, float, complex, str, bytes})


class _Check:
    """One item, ready to be checked again: its chain split, and the object
    it ended on last (when that object cannot change in place)."""

    __slots__ = ("dotted", "fp", "kind", "last", "module", "names", "path", "snap")

    def __init__(self, item: Any) -> None:
        self.kind, self.module, self.dotted, self.fp = item
        chain, _sep, keys = ("", "", "") if self.kind == "r" else self.dotted.partition(_KEYS)
        self.names = tuple(chain.split(".")) if chain else ()
        #: The entry of the dict *names* ends on that the item reads.
        self.path: tuple[str, ...] = tuple(json.loads(keys)) if keys else ()
        self.last: Any = _MISSING
        #: A copy of the container it ended on last, which matched *fp*.
        self.snap: Any = _MISSING
        if self.kind == "w":
            # The keys the dict may hold.
            self.snap = frozenset(json.loads(self.fp))
        elif self.kind == "x":
            self.snap = tuple(json.loads(self.fp))

    def holds(self) -> bool:
        kind = self.kind
        if kind == "s":
            return _SPECIALS[self.module]() == self.fp
        if kind == "r":
            from ..tracking import reference_states

            return reference_states.changed({self.dotted: self.fp}) is None
        if kind == "a" and not self.path:
            # An attribute the call made on a per-thread holder: holds
            # while this thread has none yet, as the call found it.
            holder = _resolve(self.module, self.names[:-1])
            if isinstance(holder, _LOCALS) and _local_attr(holder, self.names[-1]) is _MISSING:
                return True
        v = _resolve(self.module, self.names)
        if kind == "w":
            return type(v) is dict and self.snap.issuperset(v)
        if kind == "x":
            token, fp, mod, name = self.snap
            table = getattr(sys.modules.get(mod) or importlib.import_module(mod), name, _MISSING)
            if v is not table:
                return False
            if token != _PROCESS:
                return True
            v = _entry(v, self.path) if self.path else v
            return (ABSENT if v is _MISSING else fingerprint(v)) == fp

        if self.path:
            v = _entry(v, self.path)
            if v is _MISSING:
                return kind == "a" or self.fp == ABSENT
        if kind == "c":
            v = v.get(_MISSING)
            if v is _MISSING:
                v = "unset"
        if v is self.last:
            return True
        snap = self.snap
        if snap is not _MISSING and type(v) is type(snap):
            # Compared in C: a container equal to the copy taken when it
            # last matched holds the same data. (Equal numbers of another
            # type, ``1`` for ``True``, count as the same.)
            try:
                if v == snap:
                    return True
            except Exception:  # noqa: BLE001 - not comparable: fingerprinted below
                pass
        if fingerprint(v) != self.fp:
            return False
        if type(v) in _FIXED or isinstance(v, enum.Enum):
            self.last = v
        elif type(v) in (dict, list, tuple, set, frozenset):
            try:
                self.snap = copy.deepcopy(v)
            except Exception:  # noqa: BLE001 - not copied: fingerprinted each time
                self.snap = _MISSING
        return True

    def text(self) -> str:
        if self.kind == "r":
            from ..tracking import reference_states

            return reference_states.describe_key(self.dotted)
        if self.kind == "s":
            if self.module in _SPECIAL_TOPS:
                return f"{self.module}'s {'error handling' if self.module == 'numpy' else 'context'}"
            return _SPECIAL_TEXT.get(self.module) or f"what {self.module}() answers"
        chain = ".".join(self.names)
        keys = " (the keys it holds)" if self.kind == "w" else ""
        return f"{self.module}.{chain}" + "".join(f"[{key!r}]" for key in self.path) + keys


#: ``id(items)`` -> ``(items, their checks)``: an entry's list, checked on
#: every hit, is split once.
_COMPILED: dict[int, tuple[Any, tuple[_Check, ...]]] = {}


def _checks(items: Any) -> tuple[_Check, ...]:
    held = _COMPILED.get(id(items))
    if held is not None and held[0] is items:
        return held[1]
    checks = tuple(_Check(item) for item in items)
    with _lock:
        if len(_COMPILED) > 4096:
            _COMPILED.clear()
        _COMPILED[id(items)] = (items, checks)
    return checks


# -- recording --------------------------------------------------------------------

#: code -> ``(globals, user, roots, kept chains, specials)``: what `_plan`
#: found, standing while every root name holds the object it held.
_PLANS = CodeMap()


def _plan(
    code: types.CodeType, g: Mapping[str, Any], user: bool, *, memo: bool = True
) -> tuple[tuple[tuple[str, ...], ...], frozenset[str]]:
    """The chains of *code* that end on something kept, and the specials
    its reads reach. A chain that ends on code or an object is passed
    over until a name it starts from is bound to another object."""
    held = _PLANS.get(code)
    if held is not None and held[0] is g and held[1] == user:
        get = g.get
        if all(get(name, _MISSING) is value for name, value in held[2]):
            return held[3], held[4]
    chains = _chains(code)[0]
    kept: list[tuple[str, ...]] = []
    specials: set[str] = set()
    roots: dict[str, Any] = {}
    for chain in chains:
        if chain[0].startswith("__"):
            continue  # a module's own __name__, __file__, __spec__
        root = g.get(chain[0], _MISSING)
        roots[chain[0]] = root
        if root is _MISSING:
            continue
        if _SPECIAL_OF.get(_owner(root)):
            specials.add(_SPECIAL_OF[_owner(root)])
        getter = _getter_special(root, chain)
        if getter is not None:
            specials.add(getter)
        try:
            # A per-thread holder's attribute this thread has not set yet
            # is kept: it may be set before the next call, and the plan
            # stands while the holder is the same object.
            hit = _follow(g, chain, user, unset=True)
        except Exception:  # noqa: BLE001 - a chain that cannot be followed now is followed next time
            kept.append(chain)
            continue
        if hit is not None:
            kept.append(chain)
    plan = (tuple(kept), frozenset(specials))
    if not memo:
        return plan
    quiet = not (kept or specials) and not user and not _reads_class_settings(code, g)
    with _lock:
        _PLANS[code] = (g, user, tuple(roots.items()), *plan)
        if quiet:
            QUIET.add(code)
        else:
            QUIET.discard(code)
    return plan


#: module name -> whether it is a compiled extension (`_compiled`).
_COMPILED_MODULES: dict[str, bool] = {}


def _compiled(name: str) -> bool:
    known = _COMPILED_MODULES.get(name)
    if known is None:
        file = getattr(sys.modules.get(name), "__file__", None)
        known = isinstance(file, str) and not file.endswith((".py", ".pyc", ".pyw"))
        _COMPILED_MODULES[name] = known
    return known


def _rooted(g: Mapping[str, Any], module: str, upto: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    """*upto* in *g* (of *module*) as read from the last module it passes
    through: ``np.nan`` read in ten modules is ``numpy``'s ``nan``, checked
    once, and a library module a cell or an ``exec`` namespace holds is
    found again by its name."""
    v: Any = g
    at = (module, upto)
    for j, name in enumerate(upto[:-1]):
        v = v.get(name) if j == 0 else v.__dict__.get(name)
        if not isinstance(v, types.ModuleType):
            break
        mod_name = plain_getattr(v, "__name__", None)
        if isinstance(mod_name, str) and sys.modules.get(mod_name) is v:
            at = (mod_name, upto[j + 1 :])
    return at


class _WithCells(dict):
    """A user's code's globals, and the library modules its closure holds
    under `DEREF` names: a chain from either is followed alike."""

    __slots__ = ("g",)

    def __init__(self, g: Mapping[str, Any], cells: Mapping[str, Any]) -> None:
        super().__init__({DEREF + k: v for k, v in cells.items()})
        self.g = g

    def get(self, name: str, default: Any = None) -> Any:
        if name.startswith(DEREF):
            return dict.get(self, name, default)
        return self.g.get(name, default)

    def __getitem__(self, name: str) -> Any:
        return dict.__getitem__(self, name) if name.startswith(DEREF) else self.g[name]


#: Library functions that read one entry of a dict of settings by a key
#: their caller names: ``(module, qualname)`` -> ``(the global the dict is
#: bound to, the argument naming the entry as a dotted path)``, or None as
#: that argument for one that reads no entry's value. The recorder notes
#: the key of each start of them (`code_trace`), so a call is checked on
#: the options it read, not on every option a library registered: pandas'
#: option registry holds defaults a script and a notebook kernel set apart
#: (``display.max_columns``, ``display.encoding``) and grows as modules
#: register theirs.
KEYED_READERS: dict[tuple[str, str], tuple[str, str | None]] = {
    # ``get_option``, ``pd.options.a.b``, ``option_context``, ``set_option``.
    ("pandas._config.config", "_get_root"): ("_global_config", "key"),
    # Adds an option with its default; what it reads (is the name taken?)
    # is no value of a setting.
    ("pandas._config.config", "register_option"): ("_global_config", None),
}
#: The qualnames of `KEYED_READERS`, for the recorder's first look.
KEYED_NAMES = frozenset(qualname for _module, qualname in KEYED_READERS)
#: The separator between an item's chain and the keys (a JSON list) it
#: subscripts by: no name in a chain holds it.
_KEYS = "#"


def keyed_argument(code: types.CodeType, g: Mapping[str, Any]) -> str | None:
    """The argument of *code* (with globals *g*) naming the settings entry
    it reads, when it is one of `KEYED_READERS` that reads one."""
    spec = KEYED_READERS.get((g.get("__name__"), code.co_qualname))
    return spec[1] if spec else None


def _entry(v: Any, path: tuple[str, ...]) -> Any:
    """What ``v[path[0]][path[1]]...`` reads; `_MISSING` where an entry is
    not there."""
    for key in path:
        if type(v) is not dict:
            return _MISSING
        v = v.get(key, _MISSING)
        if v is _MISSING:
            return _MISSING
    return v


def _wants(
    codes: Mapping[types.CodeType, tuple[Mapping[str, Any], bool]],
    keys: Mapping[types.CodeType, set[str | None]],
    cells: Mapping[types.CodeType, Mapping[str, Any]] | None,
) -> tuple[
    list[tuple[Mapping[str, Any], bool, tuple[str, ...], set | None]],
    set[str],
    dict[int, set[str]],
    dict[int, set[str]],
]:
    """Per globals and chain the code that ran reads something kept by:
    ``(globals, user, chain, key paths)``, the paths None where a code
    reads the whole of it; the specials reached; what each globals' code
    binds, and of that what it binds only to constants."""
    specials: set[str] = set()
    stores: dict[int, set[str]] = {}
    computed: dict[int, set[str]] = {}
    wants: dict[tuple[int, tuple[str, ...]], list] = {}
    for code, (g, user) in codes.items():
        if code.co_name == "<module>" or not isinstance(g.get("__name__"), str):
            continue
        cs = _chains(code)
        if cs[1]:
            stores.setdefault(id(g), set()).update(cs[1])
        if cs[3]:
            computed.setdefault(id(g), set()).update(cs[3])
        spec = KEYED_READERS.get((g["__name__"], code.co_qualname))
        held = cells.get(code) if cells else None
        if held:
            g = _WithCells(g, held)
            kept, found = _plan(code, g, user, memo=False)
        else:
            kept, found = _plan(code, g, user)
        specials |= found
        for chain in kept:
            paths: set | None
            if spec is not None and chain == (spec[0],):
                if spec[1] is None:
                    continue
                paths = _paths_read(keys.get(code))
            else:
                found_paths = cs[2].get(chain)
                paths = set(found_paths) if found_paths else None
            want = wants.get((id(g), chain))
            if want is None:
                wants[(id(g), chain)] = [g, user, chain, paths]
            elif want[3] is not None:
                if paths is None:
                    want[3] = None
                else:
                    want[3] |= paths
    latched = {key: names - computed.get(key, set()) for key, names in stores.items()}
    return [tuple(w) for w in wants.values()], specials, stores, latched  # type: ignore[misc]


def _served_place(item: tuple) -> tuple | None:
    """Where an item an entry served inside the call reads, as `build`
    tells containers apart: the object it ends on, whatever it is called;
    an attribute of a per-thread holder by its name (``(module, names)``),
    as `_targets` names it."""
    kind, module, dotted, _fp = item
    if kind not in ("v", "k", "a"):
        return None
    chain, _sep, keys = dotted.partition(_KEYS)
    names = tuple(chain.split("."))
    try:
        v = _resolve(module, names)
    except Exception:  # noqa: BLE001 - not there now: kept as named
        return None
    if _per_thread(module, chain):
        return None if keys else (module, names)
    if type(v) not in (dict, list, set):
        return None
    return ("obj", id(v), keys) if keys else ("obj", id(v))


def read_before(first: Mapping[tuple, Any], item: tuple) -> bool:
    """Had the call read the place *item* (of an entry served inside it
    now) reads before, by *first* (`first_reads`)? Then the entry was
    served under what the call found there or set there itself, and the
    call is checked on what it read first (`build`)."""
    kind, module, dotted, _fp = item
    if kind not in ("v", "k", "a"):
        return False
    if (kind, module, dotted) in first:
        return True
    if kind in ("v", "a") and ("a" if kind == "v" else "v", module, dotted) in first:
        # A per-thread attribute: first read as the default or as absent.
        return True
    try:
        place = _served_place(item)
    except Exception:  # noqa: BLE001 - not placed: kept
        return False
    return place is not None and place[0] == "obj" and (kind, *place) in first


def _targets(
    g: Mapping[str, Any], chain: tuple[str, ...], user: bool, paths: set | None, skip: Any = ()
) -> list[tuple]:
    """What *chain* in *g* reads, as an entry keeps it: ``(kind, module,
    dotted, where it reads, value, written, exported)`` each -- the value an
    entry's (`_MISSING` where it is not there), a ``ContextVar``, or the
    plain data the chain ends on; *written*, the name (``.attribute``) by
    which the code that ran binds it (*skip*: those it binds), or None;
    *exported*, ``(module, name)`` of the compiled module whose container it
    reads (`_exported`), or None. Empty when it ends on nothing kept."""
    hit = _follow(g, chain, user, unset=True)
    if hit is None:
        return []
    kind, upto, v = hit
    if kind == "l":
        # An attribute this thread's holder does not have: read as absent.
        kind, v = "a", _MISSING
    written = None
    if len(upto) > 1 and "." + upto[-1] in skip:
        written = "." + upto[-1]
    elif upto[0] in skip:
        written = upto[0]
    where, upto = _rooted(g, g["__name__"], upto)
    if _import_hook(where):
        # An editable install's import hook: where the project's files
        # are (setuptools' ``MAPPING``), under a name holding its version.
        # Import machinery, no setting: the code it finds is keyed by its
        # own content.
        return []
    if _compiled(where):
        # What a compiled module holds is set by its own code as it
        # loads: numba's table of C helper addresses, pyarrow's type
        # ids. The same in a process, other in the next, and no
        # setting a program changes.
        return []
    dotted = ".".join(upto)
    if (where, dotted) in PROCESS_STATE:
        return []
    if kind in ("c", "a"):
        return [(kind, where, dotted, (where, upto), v, written, None)]
    ext = _exported(v)
    # A per-thread holder's container is this thread's (or the global a
    # thread without one reads, `THREAD_DEFAULTS`): told apart by its name.
    own = type(v) in (dict, list, set) and not _per_thread(where, dotted)
    if paths is not None and type(v) is dict and len(upto) == len(chain):
        # Read only by constant keys, or by the keys a reader of it was
        # handed: those entries are what the call read. A container
        # bound to several names (pandas' _global_config) is one
        # object, its entries checked once.
        out = []
        for path in sorted(paths):
            text = json.dumps(list(path))
            same = ("obj", id(v), text) if own else (where, upto, text)
            out.append(("k", where, dotted + _KEYS + text, same, _entry(v, path), written, ext))
        return out
    same = ("obj", id(v)) if own else (where, upto)
    return [(kind, where, dotted, same, v, written, ext)]


#: The modules an editable install's import hook is: setuptools'
#: ``__editable___<project>_<version>_finder``, scikit-build-core's
#: ``_<project>_editable``, and the ``editables`` package's (hatchling's,
#: pdm-backend's) ``_editable_impl_<project>`` and its redirector.
_HOOK_NAME = re.compile(r"^(__editable___\w+_finder|_\w+_editable|_editable_impl_\w+|editables(\..+)?)$")


#: Values of a library's module or class that are state of the process, not
#: settings: ``(module, dotted)`` as `_targets` and `class_reads` name them.
#: Each only names or numbers what the library makes as it runs and never
#: reaches a result. A call served from the cache skips the work that
#: bumps it, so the next process holds another value, and a call checked on
#: it there missed (stumpy: one ``njit`` served, the next one's compile read
#: the counter lower). Curated from each library's source, never inferred:
#: a counter a body bumps can as well be what its result comes of.
PROCESS_STATE: frozenset[tuple[str, str]] = frozenset(
    {
        # numba/core/ir_utils.py: ``mk_unique_var(prefix)`` returns
        # ``prefix + "." + str(_unique_var_count)`` and bumps it; the name
        # of a generated IR variable, read nowhere else.
        ("numba.core.ir_utils", "_unique_var_count"),
        # numba/parfors/array_analysis.py, ``ArrayAnalysis.run``: saved as
        # ``aa_count_save`` and bumped, read only by the
        # ``config.DEBUG_ARRAY_OPT`` prints ("Starting ArrayAnalysis:").
        ("numba.parfors.array_analysis", "ArrayAnalysis.aa_count"),
        # numba/parfors/parfor.py, ``Parfor.__init__``: ``self.id =
        # type(self).id_counter`` then bumped; ``Parfor.id`` keys the
        # diagnostics (``fusion_info``, ``hoist_info``, the parallel report)
        # and its ``repr``, nothing the lowered code computes with.
        ("numba.parfors.parfor", "Parfor.id_counter"),
        # numba/stencils/stencil.py, ``StencilFunc.__init__``: the same
        # pattern; ``self.id`` names the typing class
        # (``"StencilFuncTyping_" + str(self.id)``) and the generated
        # function (``"__numba_stencil_%s_%s"``).
        ("numba.stencils.stencil", "StencilFunc.id_counter"),
        # threadpoolctl.py: ``list(set(...))`` of its controllers' names,
        # in the order string hashing gives a set, which each process
        # seeds anew; read as names to look up, never by position. Kept,
        # a scikit-learn fit was never served in another process.
        ("threadpoolctl", "_ALL_PREFIXES"),
        ("threadpoolctl", "_ALL_USER_APIS"),
    }
)


def _per_thread_item(items: set, first: Mapping, kind: str, where: str, dotted: str, v: Any) -> str | None:
    """Add the item an attribute of a per-thread holder is checked by, and
    return its fingerprint. Not there when the call first read it: served
    while this thread has none yet or holds what the call left (``"a"``,
    `ABSENT` when the call left none). There then and gone now: checked on
    the value first read (``"v"``)."""
    pre = first.get(("v", where, dotted))
    if kind == "a" and pre is not None:
        if pre[0] is not None:
            items.add(("v", where, dotted, pre[0]))
        return pre[0]
    fp = _fingerprint_of("a", v)
    if fp is not None:
        items.add(("a", where, dotted, fp))
    return fp


def _per_thread(module: str, dotted: str) -> bool:
    """Is *dotted* in *module* an attribute of a per-thread holder
    (`_LOCALS`)?"""
    names = tuple(dotted.split("."))
    if len(names) < 2 or _KEYS in dotted:
        return False
    try:
        return isinstance(_resolve(module, names[:-1]), _LOCALS)
    except Exception:  # noqa: BLE001 - not found again: no holder
        return False


def _import_hook(module: str) -> bool:
    """Is *module* an editable install's import hook (`_HOOK_NAME`)?"""
    return _HOOK_NAME.match(module) is not None


#: ``[len(sys.modules) when built, id -> (container, module, name)]``: the
#: dicts, lists and sets compiled modules hold (`_exported`).
_EXPORTS: list[Any] = [-1, {}]


def _exported(v: Any) -> tuple[str, str] | None:
    """``(module, name)`` when *v* is a container a compiled module holds:
    a table its C code filled as it loaded (numba's ``c_helpers``, the
    addresses of its C helpers), bound under another name by a module that
    imported it. What it holds is this process's, other in the next."""
    if type(v) not in (dict, list, set):
        return None
    mods = sys.modules
    if _EXPORTS[0] != len(mods):
        index: dict[int, tuple] = {}
        for name, mod in list(mods.items()):
            if not isinstance(mod, types.ModuleType) or not _compiled(name):
                continue
            for attr, x in list(plain_getattr(mod, "__dict__", {}).items()):
                if type(x) in (dict, list, set) and not attr.startswith("__"):
                    index[id(x)] = (x, name, attr)
        _EXPORTS[:] = [len(mods), index]
    held = _EXPORTS[1].get(id(v))
    return (held[1], held[2]) if held is not None and held[0] is v else None


#: This process: an item of a compiled module's table (``"x"``) is compared
#: in the process that stored it only.
_PROCESS = os.urandom(8).hex()


def _fingerprint_of(kind: str, v: Any) -> str | None:
    """The fingerprint an item of *kind* keeps for *v* (`_targets`)."""
    if kind == "c":
        value = v.get(_MISSING)
        return fingerprint("unset" if value is _MISSING else value)
    if kind in ("k", "a") and v is _MISSING:
        return ABSENT
    return fingerprint(v)


def _paths_read(read: set[str | None] | None) -> set | None:
    """The key paths a `KEYED_READERS` code's starts read, None for the
    whole dict (a start whose key could not be read)."""
    ok = bool(read) and all(isinstance(k, str) for k in read)  # type: ignore[union-attr]
    return {tuple(k.split(".")) for k in read} if ok else None  # type: ignore[union-attr]


def first_reads(
    code: types.CodeType,
    g: Mapping[str, Any],
    user: bool,
    cells: Mapping[str, Any] | None = None,
    keys: set[str | None] | None = None,
    receiver: type | None = None,
) -> list[tuple[tuple[str, str, str], tuple[str | None, dict | None]]]:
    """What *code* (with globals *g*) is about to read, as it starts:
    ``((kind, module, dotted), (fingerprint, entries))`` each, *entries*
    the fingerprint of each entry of a small dict (`_entries`). The recorder takes them
    at a code's first start in a call, and `build` keeps the first one
    taken for each place, and for a dict, list or set also as
    ``(kind, "obj", id, [keys])``, so the earliest read of one container
    under any of its names wins: the call's result came of the value it read, not
    of what it (or an optimizer step filling ``cached_backends``) left
    there. *keys*: for a `KEYED_READERS` code, the key this start reads;
    without it, its dict is left to that start."""
    name = g.get("__name__")
    if code.co_name == "<module>" or not isinstance(name, str):
        return []
    out: list = []
    if receiver is not None:
        # *receiver*: the class a method reading off ``self``/``cls`` runs on.
        for (where, dotted), fp in class_reads(code, receiver).items():
            out.append((("t", where, dotted), (fp, None)))
    if cells:
        g = _WithCells(g, cells)
        kept, _found = _plan(code, g, user, memo=False)
    else:
        kept, _found = _plan(code, g, user)
    if not kept:
        return out
    spec = KEYED_READERS.get((name, code.co_qualname))
    keyed = _chains(code)[2]
    for chain in kept:
        paths: set | None
        if spec is not None and chain == (spec[0],):
            if spec[1] is None or keys is None:
                continue
            paths = _paths_read(keys)
        else:
            found = keyed.get(chain)
            paths = set(found) if found else None
        try:
            targets = _targets(g, chain, user, paths)
        except Exception:  # noqa: BLE001 - not followed now: read after the body
            continue
        for kind, where, dotted, same, v, _written, _ext in targets:
            if kind == "c" and _SPECIAL_VARS.get(v.name):
                continue
            if _initializing(where):
                # A module the body imports, filling its own tables as it
                # loads (NumPy's ``_docstrings_list``): what it holds once
                # loaded, as a process that imported it before the call
                # holds it, is read after the body.
                continue
            try:
                fp = _fingerprint_of(kind, v)
                entries = _entries(v) if kind == "v" and fp is not None else None
            except Exception:  # noqa: BLE001 - unreadable now: read after the body
                continue
            out.append(((kind, where, dotted), (fp, entries)))
            if same[0] == "obj":
                # The container itself, whatever name reached it: the
                # earliest read of it under any name is what the call read
                # first (`build`).
                out.append(((kind, *same), (fp, entries)))
    return out


def _initializing(name: str) -> bool:
    """Is module *name*, or a package it is in, still running its own
    top-level code? A package imported inside the body loads its
    submodules and then fills their tables (numba's ``__init__`` adding to
    a cache-prefix list of ``numba.core``'s): a submodule done loading is
    still filled until its package is."""
    while name:
        spec = getattr(sys.modules.get(name), "__spec__", None)
        if getattr(spec, "_initializing", False):
            return True
        name = name.rpartition(".")[0]
    return False


#: The most entries a dict the call fills is checked entry by entry with.
_MAX_ENTRIES = 64


def _entries(v: Any) -> dict | None:
    """Each entry of *v* -> its fingerprint, for a dict of at most
    `_MAX_ENTRIES` keyed by strings and ints; None otherwise."""
    if type(v) is not dict or len(v) > _MAX_ENTRIES:
        return None
    out = {}
    for key, x in list(v.items()):
        if type(key) not in (str, int):
            return None
        fp = fingerprint(x)
        if fp is None:
            return None
        out[key] = fp
    return out


def _grown(where: str, dotted: str, pre: dict, v: Any) -> list[tuple] | None:
    """The items of a dict the call added entries to (see the module doc):
    *pre*, each entry's fingerprint as first read; *v*, the dict now. None
    when it cannot be checked that way."""
    now = _entries(v)
    if now is None or not set(pre).issubset(now):
        return None
    items = [("w", where, dotted, json.dumps(sorted(now, key=lambda k: (type(k) is str, k))))]
    for key, fp in now.items():
        text = json.dumps([key])
        if key in pre:
            items.append(("k", where, dotted + _KEYS + text, pre[key]))
        else:
            items.append(("a", where, dotted + _KEYS + text, fp))
    return items


def build(
    codes: Mapping[types.CodeType, tuple[Mapping[str, Any], bool]],
    served: Iterable[tuple] = (),
    cells: Mapping[types.CodeType, Mapping[str, Any]] | None = None,
    keys: Mapping[types.CodeType, set[str | None]] | None = None,
    first: Mapping[tuple[str, str, str], tuple[str | None, dict | None]] | None = None,
    receivers: Mapping[types.CodeType, type] | None = None,
    *,
    changed_kept: bool = True,
    late: Collection[tuple] = (),
) -> tuple[list[tuple] | None, str | None]:
    """The items the code a body ran reads (*codes*: code -> ``(its
    globals, whether it is the user's)``), with those of the entries
    served inside it (*served*); and why the call cannot be stored, if so.
    *keys*: a `KEYED_READERS` code -> the keys its starts read. *first*:
    ``(kind, module, dotted)`` -> its fingerprint as the call first read
    it, and a small dict's entries' (`first_reads`); a place not in it is
    read as the body left it. *receivers*: a method's code that ran -> the
    class it first ran on (`class_reads`). With *changed_kept* False, a
    place the call itself changed as it ran is left out, not checked on
    what it first read: a notebook statement's, where the first use of a
    library in a process (a registry its lazy imports fill, a flag it works
    out once) ran the statement again on its next run. *late*: the items of
    *served* an entry was served under after the call had read their place
    itself (`read_before`): where the call is checked on what it read there
    first, the served value (what the call's own code set there, as
    ``_fit_context``'s ``config_context`` does around a cached method) is
    no input of the call's."""
    items: set[tuple] = set()
    wants, specials, stores, latched = _wants(codes, keys or {}, cells)
    first = first or {}
    #: Where each item reads -> its fingerprint.
    places: dict[tuple, str | None] = {}
    for g, user, chain, paths in wants:
        skip = stores.get(id(g), ())
        latches = latched.get(id(g), ())
        try:
            targets = _targets(g, chain, user, paths, skip)
        except Exception:  # noqa: BLE001 - a chain that cannot be followed is not kept
            continue
        for kind, where, dotted, same, v, written, ext in targets:
            # A container reached under two names (pandas' ``_global_config``
            # as ``pandas._config.config``'s and ``pandas._config``'s) is
            # taken as first read under either: xarray's ``infer_freq``
            # reads it by one name before its ``option_context`` and by the
            # other inside it, and which name a want came under first
            # decided which value was kept.
            held = first.get((kind, *same)) if same[0] == "obj" else None
            if held is None:
                held = first.get((kind, where, dotted))
            if kind == "a" or (
                held is None
                and (
                    ("a", where, dotted) in first or (written and written not in latches and _per_thread(where, dotted))
                )
            ):
                # An attribute of a per-thread holder this thread did not
                # have when the call first read it, or does not have now.
                if same not in places:
                    places[same] = _per_thread_item(items, first, kind, where, dotted, v)
                continue
            if written and (held is None or written in latches):
                # Bound by the code that ran and never read before it was:
                # what the call set, a hit finds set the same. Or bound
                # only to constants: a latch it sets once (numba's
                # ``_already_initialized = True``), which holds what it
                # held or what the call set it to, whatever was first read.
                continue
            if same in places:
                continue
            if kind == "c":
                places[same] = None
                special = _SPECIAL_VARS.get(v.name)
                if special:
                    specials.add(special)
                    continue
            fp = _fingerprint_of(kind, v)
            if ext is not None and kind in ("v", "k"):
                # A compiled module's table: checked in this process only.
                fp = held[0] if held is not None else fp
                places[same] = fp
                if fp is not None:
                    items.add(("x", where, dotted, json.dumps([_PROCESS, fp, *ext])))
                continue
            if held is not None and held[0] != fp and kind != "c":
                if not changed_kept:
                    places[same] = None
                    continue
                # The call changed it as it ran: checked on what it read
                # first, the value its result came of.
                pre_fp, pre = held
                places[same] = pre_fp
                if pre_fp is None:
                    continue
                grown = _grown(where, dotted, pre, v) if pre is not None and type(v) is dict else None
                if grown is not None:
                    # Only entries added: a cache it fills.
                    items.update(grown)
                elif fp is None:
                    # Filled with objects, not plain data: no settings
                    # (numba's ``_ufunc_db``, None until first used).
                    continue
                else:
                    items.add((kind, where, dotted, pre_fp))
                continue
            if held is not None:
                fp = held[0]
            if kind == "c":
                if fp is None:
                    value = v.get(_MISSING)
                    return None, (
                        f"the context variable {v.name!r} ({where}.{dotted}) it read holds a "
                        f"{class_qualname(type(value))}, which cash cannot compare between calls"
                    )
            else:
                places[same] = fp
            if fp is not None:
                items.add((kind, where, dotted, fp))
    if receivers:
        attr_stores = {name for names in stores.values() for name in names if name.startswith(".")}
        for code, cls in receivers.items():
            for (where, dotted), fp in class_reads(code, cls).items():
                held = first.get(("t", where, dotted))
                if held is not None:
                    # As the method first read it: the value its result came of.
                    fp = held[0]
                elif "." + dotted.rpartition(".")[2] in attr_stores:
                    continue  # set by the code that ran: a counter of its own
                same = (where, tuple(dotted.split(".")))
                if same in places:
                    continue
                places[same] = fp
                if fp is not None:
                    items.add(("t", where, dotted, fp))
    for item in served:
        item = tuple(item)
        same = _served_place(item)
        if same is not None:
            held_fp = places.get(same, _MISSING)
            if held_fp == item[3]:
                # The same object under another name, read the same.
                continue
            if held_fp is not _MISSING and held_fp is not None and item in late:
                # Served after the call read the place: under what the call
                # itself set there. Checked on what it read first.
                continue
            places.setdefault(same, item[3])
        items.add(item)
    for name in specials:
        answer = _SPECIALS[name]()
        if answer is None:
            return None, f"it read {_SPECIAL_TEXT.get(name, name)}, which cash cannot read here to check on a lookup"
        items.add(("s", name, "", answer))
    if len(items) > _MAX_ITEMS:
        return None, f"it read more than {_MAX_ITEMS} library settings, too many to check on every lookup"
    return sorted(items), None


def changed(items: Any) -> str | None:
    """The first item of *items* (`build`) whose value moved, as text for a
    miss reason; None when every one holds."""
    from .. import kept_state
    from ..tracking import reference_states

    # The objects found by a lookup (``"r"``, a logger each) are digested in
    # one keying: every logger holds the root logger and its handlers, told
    # once. A new keying is started before anything else runs that could
    # change one of them.
    with kept_state.state_digests_together() as fresh:
        for check in _checks(items):
            if check.kind != "r" or not reference_states.finds_without_change(check.dotted):
                fresh()
            try:
                same = check.holds()
            except Exception:  # noqa: BLE001 - a chain that no longer resolves moved
                same = False
            if not same:
                return check.text()
    return None


def classes_watched(items: Any, watch: Any) -> bool:
    """Are *items* all attributes of classes (``"t"``), each class and its
    bases now watched by *watch* (``world_watch_type``: a change to one
    moves the world epoch, which ends every fast hit)? Then a fast hit
    needs no check of its own."""
    for item in items:
        if item[0] != "t":
            return False
        try:
            cls = _resolve(item[1], tuple(item[2].split("."))[:-1])
        except Exception:  # noqa: BLE001 - not found again: checked on each hit
            return False
        if not isinstance(cls, type):
            return False
        for k in class_mro(cls):
            if k.__flags__ & _HEAPTYPE and watch(k) is None:
                return False
    return True


_HEAPTYPE = 1 << 9


def note_served(items: Iterable[Any]) -> None:
    """An entry was served inside the bodies being recorded: what its run
    read, they read too; and a statement being watched around it, the
    objects it found by a lookup (``"r"``)."""
    from . import code_trace

    items = list(map(tuple, items))
    code_trace.note_library_items(items)
    found = {item[2]: item[3] for item in items if item[0] == "r"}
    if found:
        from ..tracking import lookups_seen

        lookups_seen.note(found)


#: Why a call is not stored when what its body found by a lookup could not
#: be read (`with_looked_up`).
LOOKUP_UNREAD = (
    "an object it found by a lookup as it ran (such as a logger by its name) could not be read, "
    "so a change to it could not be seen"
)
#: Why a call is not stored when reading what its body found by a lookup
#: took longer than the time allowed for it (`lookups_seen.PAST_BUDGET`):
#: that call only, the next is read again.
LOOKUPS_PAST_BUDGET = (
    "reading the objects it found by a lookup as it ran (such as a logger by its name) took longer "
    "than the time cash allows for it, so a change to one could not be seen"
)


def refusal_text(func_name: str, why: str) -> tuple[str, str]:
    """The message and the fix of KEY-LIBRARY-STATE-UNREAD for a call not
    stored because of *why* (`build`, `with_looked_up`). Only a context
    variable's value is the user's to make plain data; a call refused for
    time (`LOOKUPS_PAST_BUDGET`) is that call alone."""
    if why == LOOKUPS_PAST_BUDGET:
        return (
            f"{func_name}: {why}, so this call's result was not stored; the next call is checked again, "
            "and stored when reading what it finds fits in time.",
            "nothing, if this is rare (a garbage collection landing in the read, say). If it is said for "
            "most calls, look the object up outside the function and pass in what the body needs from it "
            "(a logger's level, say) as an argument.",
        )
    what = f"{func_name}: {why}, so a later call made under another value could be served this one's result: "
    what += "calls like this run uncached."
    if why.startswith("the context variable "):
        fix = (
            "hold plain data (numbers, strings, tuples, dicts of them) in the context variable, or pass "
            "the value in as an argument."
        )
    elif why == LOOKUP_UNREAD:
        fix = (
            "look the object up outside the function and pass in what the body needs from it (a logger's "
            "level, say) as an argument."
        )
    else:
        fix = "pass the value the body reads in as an argument."
    return what, fix


def with_looked_up(
    lib_reads: tuple[list[tuple] | None, str | None], looked_up: Mapping[str, str] | None
) -> tuple[list[tuple] | None, str | None]:
    """*lib_reads* (`build`'s answer) with the objects pickled by reference
    a body found by a lookup (*looked_up*, `lookups_seen.watching_call`) as
    ``"r"`` items, code read through a module (``np.sum``) left out
    (`reference_states.finds_code`); or why the call cannot be stored, when
    one could not be read or found again (`lookups_seen.UNSEEN`). None or
    empty: nothing to add."""
    if not looked_up:
        return lib_reads
    items, why = lib_reads
    if why is not None:
        return lib_reads
    from ..tracking import lookups_seen, reference_states

    if lookups_seen.PAST_BUDGET in looked_up:
        return None, LOOKUPS_PAST_BUDGET
    added = set(items or ())
    for key, digest in looked_up.items():
        if key == lookups_seen.UNSEEN or not digest or digest == reference_states.UNFINDABLE:
            return None, LOOKUP_UNREAD
        if not reference_states.finds_code(key):
            added.add(("r", "", key, digest))
    if len(added) > _MAX_ITEMS:
        return None, f"it read more than {_MAX_ITEMS} library settings, too many to check on every lookup"
    return sorted(added), None
