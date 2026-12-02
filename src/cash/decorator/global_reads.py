"""Which module data a function's code reads, from its bytecode and source:
the globals it loads, its ``module.ATTR`` chains, the names imports in its
body bind, the names its decorators read, whether it reads a docstring.
Analysis only, memoized per code object; the folds hash what it names."""

from __future__ import annotations

import ast
import builtins
import contextlib
import dis
import sys
import textwrap
import threading
import types
from collections.abc import Callable, Iterator
from typing import Any

from .._memo import CODE_OBJECTS, LruMemo
from .._type_memo import class_dict
from .._user_attrs import importable_attr, plain_getattr
from ..analysis import text_store
from ..analysis.annotations import line_assumes_safe, may_hold_waiver_block
from ..analysis.bytecode import GLOBAL_WRITES, argvals, instructions
from ..analysis.helper_bindings import dotted_imports, local_import_map
from ..analysis.helper_code import own_code_is_user
from ..analysis.purity_policy import REPORTED_METHODS
from ..exceptions import SOURCE_RETRIEVAL_ERRORS
from ..source_reading import getsource, getsourcelines, own_source
from .closure_fold import iter_code_scopes, unsafe_uses_of, waived_use_filter
from .lazy_init import lazy_gates

#: Dunder globals that are machine or import machinery, never user data.
#:
#: These are skipped: ``__file__`` and ``__name__`` differ per checkout and
#: per invocation, so folding them would make a cache key un-shareable
#: between two machines and between ``python job.py`` and ``python -m
#: job``. Every other dunder is folded like any global, because a library
#: declares its data that way too: a bumped ``__version__`` must invalidate
#: what a report stamped with it.
MACHINERY_DUNDERS = frozenset(
    {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__loader__",
        "__spec__",
        "__builtins__",
        "__path__",
        "__cached__",
        "__debug__",
        "__annotations__",
        "__dict__",
        "__module__",
        "__qualname__",
    }
)


#: Names whose load means the code reads a docstring at run time.
DOCSTRING_READS = frozenset({"__doc__", "getdoc", "cleandoc"})


#: A plain operand load: the key between a global's load and a subscript store.
#: 3.12 adds LOAD_FAST_CHECK (a local that may be unbound); 3.14 loads most
#: locals with LOAD_FAST_BORROW and small int constants with LOAD_SMALL_INT, so
#: without them `G[k] = v` and `del G[0]` read as plain reads there.
_OPERAND_LOADS = frozenset(
    {"LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_BORROW", "LOAD_CONST", "LOAD_SMALL_INT", "LOAD_DEREF", "LOAD_NAME"}
)


def bytecode_written_attrs(code: types.CodeType) -> set[str]:
    """Attribute names *code* stores, deletes or mutates in place:
    ``C.count += 1``, ``self.n = 0``, ``cls.registry[k] = v``,
    ``type(self).seen.append(x)``. Exact shapes, as for
    `bytecode_mutated_globals`."""
    found: set[str] = set()
    instrs = instructions(code)
    for i, (opname, argval) in enumerate(instrs):
        if opname in ("STORE_ATTR", "DELETE_ATTR"):
            found.add(argval)
            continue
        if opname not in ("LOAD_ATTR", "LOAD_METHOD"):
            continue
        after = instrs[i + 1 : i + 3]
        if not after:
            continue
        first, first_val = after[0]
        if first in ("LOAD_ATTR", "LOAD_METHOD") and first_val in REPORTED_METHODS:
            found.add(argval)
        elif len(after) == 2 and first in _OPERAND_LOADS and after[1][0] in ("STORE_SUBSCR", "DELETE_SUBSCR"):
            found.add(argval)
    return {n for n in found if isinstance(n, str)}


def bytecode_mutated_globals(scopes: tuple, names: set[str]) -> set[str]:
    """The *names* compiled code plainly writes into, for code without source.

    A load of the global followed by a writing method (`REPORTED_METHODS`:
    ``append``, ``update``, ...) or an attribute store (``obj.x = v``), or
    by one operand and a subscript store (``table[k] = v``). Exact shapes
    only: a global read as the VALUE stored (``d[k] = G``) must stay
    folded. What this misses is caught at run time by the provisional
    watch, one miss later.
    """
    found: set[str] = set()
    for scope in scopes:
        instrs = instructions(scope)
        for i, (opname, argval) in enumerate(instrs):
            if opname != "LOAD_GLOBAL" or argval not in names:
                continue
            after = instrs[i + 1 : i + 3]
            if not after:
                continue
            first, first_val = after[0]
            if (first in ("LOAD_ATTR", "LOAD_METHOD") and first_val in REPORTED_METHODS) or first in (
                "STORE_ATTR",
                "DELETE_ATTR",
            ):
                found.add(argval)
            elif len(after) == 2 and first in _OPERAND_LOADS and after[1][0] in ("STORE_SUBSCR", "DELETE_SUBSCR"):
                found.add(argval)
    return found


#: What may follow an attribute chain read off a global without it being
#: written or called through: a store or delete of an attribute or item of
#: the value the chain reached, a copy for an augmented assignment.
_CHAIN_END_WRITES = frozenset(
    {"STORE_ATTR", "DELETE_ATTR", "STORE_SUBSCR", "DELETE_SUBSCR", "COPY", "DUP_TOP", "SWAP", "ROT_TWO"}
)
_CALLS = frozenset({"CALL", "CALL_FUNCTION", "PRECALL"})


def _method_load(ins: dis.Instruction) -> bool:
    """Is *ins* a load of a method to call (``obj.m(...)``)?"""
    if ins.opname == "LOAD_METHOD":
        return True
    return ins.opname == "LOAD_ATTR" and bool((ins.arg or 0) & 1)


def _called(ins: list[dis.Instruction], k: int) -> bool:
    """Is the global the ``LOAD_GLOBAL`` at *k* loads called itself? One
    loaded with a call's NULL (``name(...)``) is, unless an attribute is
    read off it next: Python 3.12 loads a name an import bound with the
    NULL ahead of it when an attribute of it is called (``m.f(x)``,
    ``console.log(x)``), where 3.13 pushes the NULL after the chain."""
    if not (ins[k].arg or 0) & 1:
        return False
    return not (k + 1 < len(ins) and ins[k + 1].opname == "LOAD_ATTR")


def global_attr_chains(scopes: tuple, name: str, getattr_is_builtin: bool) -> tuple[tuple[str, ...], ...] | None:
    """The attribute chains *scopes* read off the global *name*, when every
    load of it heads one: ``name.a.b`` (``LOAD_ATTR`` after ``LOAD_GLOBAL``)
    or ``getattr(name, "a")`` with a constant name. None when any load of
    it is anything else -- the global handed on, stored, compared,
    returned, iterated, subscripted, a method called on it or on a link
    of the chain, an attribute of a link stored or deleted -- or it is
    read by a name only a class body or ``exec`` looks up."""
    chains: set[tuple[str, ...]] = set()
    for scope in scopes:
        try:
            ins = [i for i in dis.get_instructions(scope) if i.opname not in ("CACHE", "EXTENDED_ARG", "NOP")]
        except Exception:  # noqa: BLE001 - fails closed: code dis cannot read: keyed whole
            return None
        for k, op in enumerate(ins):
            if op.argval != name:
                continue
            if op.opname in ("LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS", "LOAD_DEREF", "LOAD_CLASSDEREF"):
                return None
            if op.opname != "LOAD_GLOBAL":
                continue
            if _called(ins, k):
                return None  # `name(...)`: called
            chain: tuple[str, ...] = ()
            j = k + 1
            prev = ins[k - 1] if k else None
            if (
                getattr_is_builtin
                and prev is not None
                and prev.opname == "LOAD_GLOBAL"
                and prev.argval == "getattr"
                and j < len(ins)
                and ins[j].opname in ("LOAD_CONST", "LOAD_SMALL_INT")
                and isinstance(ins[j].argval, str)
                and ins[j].argval.isidentifier()
            ):
                c = j + 1
                while c < len(ins) and ins[c].opname == "PRECALL":
                    c += 1
                if c < len(ins) and ins[c].opname in _CALLS and ins[c].arg == 2:
                    chain, j = (ins[j].argval,), c + 1
            while j < len(ins) and ins[j].opname in ("LOAD_ATTR", "LOAD_METHOD"):
                if _method_load(ins[j]):
                    return None
                chain = (*chain, ins[j].argval)
                j += 1
            if not chain:
                return None
            if j < len(ins) and ins[j].opname in _CHAIN_END_WRITES:
                return None
            if j + 1 < len(ins) and ins[j + 1].opname in ("STORE_ATTR", "DELETE_ATTR", "STORE_SUBSCR", "DELETE_SUBSCR"):
                return None
            chains.add(chain)
    return tuple(sorted(chains)) or None


def module_attr_chains(scopes: tuple, path: tuple[str, ...]) -> tuple[tuple[str, ...], ...] | None:
    """The attribute chains *scopes* read off the value a module holds,
    reached as *path* (``("m", "settings")`` for ``m.settings.n``,
    ``("pkg", "m", "settings")`` for ``pkg.m.settings.n``), when every load
    of the global ``path[0]`` that may reach it heads one: the rule of
    `global_attr_chains`, read through a module. None when any of them is
    anything else -- the module or the value taken whole (``m``,
    ``m.settings`` handed on, compared, returned), a method called on it or
    on a link of a chain, an attribute of a link stored or deleted -- or the
    module's name is read by a name only a class body or ``exec`` looks up.
    A load that goes on to another attribute of the module (``m.OTHER``)
    is no read of it."""
    head, prefix = path[0], path[1:]
    chains: set[tuple[str, ...]] = set()
    for scope in scopes:
        try:
            ins = [i for i in dis.get_instructions(scope) if i.opname not in ("CACHE", "EXTENDED_ARG", "NOP")]
        except Exception:  # noqa: BLE001 - fails closed: code dis cannot read: keyed whole
            return None
        for k, op in enumerate(ins):
            if op.argval != head:
                continue
            if op.opname in ("LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS", "LOAD_DEREF", "LOAD_CLASSDEREF"):
                return None
            if op.opname != "LOAD_GLOBAL":
                continue
            if _called(ins, k):
                return None  # `m(...)`: called
            attrs: list[str] = []
            methods: list[bool] = []
            j = k + 1
            while j < len(ins) and ins[j].opname in ("LOAD_ATTR", "LOAD_METHOD"):
                attrs.append(ins[j].argval)
                methods.append(_method_load(ins[j]))
                j += 1
            n = len(prefix)
            if tuple(attrs[:n]) != prefix[: len(attrs[:n])]:
                continue  # another attribute of the module
            if len(attrs) <= n or any(methods[n - 1 :]):
                # The module or the value itself taken whole, or a method
                # called on the value or a link of its chain.
                return None
            if j < len(ins) and ins[j].opname in _CHAIN_END_WRITES:
                return None
            if j + 1 < len(ins) and ins[j + 1].opname in ("STORE_ATTR", "DELETE_ATTR", "STORE_SUBSCR", "DELETE_SUBSCR"):
                return None
            chains.add(tuple(attrs[n:]))
    return tuple(sorted(chains)) or None


#: A miss in `GlobalReads._local_binding_cache`, whose entries may be None.
_NO_PLAN = object()


def _is_cash_decorator(deco: ast.expr, module_globals: dict[str, Any]) -> bool:
    """Whether the decorator expression *deco* is cash's own ``@app.cache``.

    Its names configure the caching, not the result, and the ``Cash``
    instance they reach cannot be hashed: ``@app.cache`` over a
    ``functools.wraps`` decorator warned that the function read the
    unhashable global ``app``.
    """
    from ..core import Cash  # deferred: core builds this module

    root = deco
    while isinstance(root, (ast.Call, ast.Attribute)):
        root = root.func if isinstance(root, ast.Call) else root.value
    if not isinstance(root, ast.Name):
        return False
    value = module_globals.get(root.id)
    return isinstance(value, Cash) or value is sys.modules.get("cash")


#: The opcodes that read a module global by name (``LOAD_NAME`` in a class
#: body or at module level; ``LOAD_FROM_DICT_OR_GLOBALS`` in 3.12+ class bodies).
_GLOBAL_LOADS = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"})

#: Names through which code reads a module namespace by a string:
#: ``globals()[name]``, ``vars(mod)[name]``, ``eval(name)``,
#: ``sys.modules[__name__]``, ``mod.__dict__``, a frame's ``f_globals``.
NAMESPACE_BY_NAME = frozenset(
    {"globals", "vars", "eval", "exec", "__dict__", "modules", "f_globals", "import_module", "__import__"}
)


#: code object -> (does it name a `NAMESPACE_BY_NAME` accessor, the global
#: names its instructions load), over it and its nested scopes. A fact of the
#: code alone, so it holds for as long as the code object lives.
_REACH_FACTS: LruMemo[Any, tuple[bool, tuple[str, ...]]] = LruMemo(CODE_OBJECTS)


def _reach_facts(code: types.CodeType) -> tuple[bool, tuple[str, ...]]:
    """`_REACH_FACTS` for *code* and every scope nested in it."""
    cached = _REACH_FACTS.get(code)
    if cached is None:
        accessor = False
        loads: dict[str, None] = {}
        for scope in iter_code_scopes(code):
            if NAMESPACE_BY_NAME.intersection(scope.co_names or ()):
                accessor = True
            for name in argvals(scope, _GLOBAL_LOADS):
                if isinstance(name, str):
                    loads[name] = None
        cached = (accessor, tuple(loads))
        _REACH_FACTS[code] = cached
    return cached


_PASS = threading.local()


@contextlib.contextmanager
def reach_pass() -> Iterator[None]:
    """One analysis pass, in which a module's bindings do not move: a
    `reaches_namespace_by_name` walk that ends "no" marks every function it
    visited "no" for the rest of the pass, since it walked everything each
    of them reaches. A chain of helpers analysed one after another is then
    walked once, not once per helper. Nothing is remembered past the pass,
    so a helper rebound later is followed as it is then. Nests."""
    if getattr(_PASS, "no", None) is not None:
        yield
        return
    _PASS.no = {}
    try:
        yield
    finally:
        _PASS.no = None


def reaches_namespace_by_name(scopes: tuple, module_globals: dict[str, Any]) -> bool:
    """Can a string in *scopes* name a global of *module_globals*?

    True when the code itself names a `NAMESPACE_BY_NAME` accessor, or a
    function of the same module it loads does (followed transitively, its
    own methods included for a class): ``get("K")`` with ``def get(name):
    return globals()[name]``. Without one, a string is just text.

    What each code object names and loads is read from its bytecode once
    (`_reach_facts`); which function a loaded name is is looked up in
    *module_globals* on every walk, so a helper rebound since is followed
    as it is now. A chain of helpers each calling the next costs a dict
    lookup per link here, not a bytecode walk.
    """
    known_no = getattr(_PASS, "no", None)
    namespace_id = id(module_globals)
    seen: dict[int, Any] = {}
    stack = list(scopes)
    while stack:
        code = stack.pop()
        if id(code) in seen:
            continue
        seen[id(code)] = code
        if known_no is not None and known_no.get((namespace_id, id(code)), (None,))[0] is code:
            continue  # everything it reaches was walked this pass: no accessor
        accessor, loads = _reach_facts(code)
        if accessor:
            return True
        for name in loads:
            value = module_globals.get(name)
            members = class_dict(value).values() if isinstance(value, type) else (value,)
            for member in members:
                member = importable_attr(member, "__func__", member)
                member = importable_attr(member, "__wrapped__", member)  # a cached helper
                if type(member) is types.FunctionType and member.__globals__ is module_globals:
                    stack.append(member.__code__)
    if known_no is not None:
        # Held with the code and its namespace, so neither id is reused while remembered.
        for code_id, code in seen.items():
            known_no[(namespace_id, code_id)] = (code, module_globals)
    return False


#: The opcodes that read an attribute (``LOAD_METHOD`` before 3.12).
_ATTR_OPS = frozenset({"LOAD_ATTR", "LOAD_METHOD"})

#: The loads that can read a module global by name: ``LOAD_GLOBAL`` in a
#: function, ``LOAD_NAME`` in a class body (``class Row: width =
#: settings.WIDTH``, which looks in the class's own names first), and
#: ``LOAD_FROM_DICT_OR_GLOBALS`` in the body of a generic class. A class body
#: that shadows the name reads no global through it: the pair then names an
#: attribute the code does not read, which only adds a part.
GLOBAL_NAME_LOADS = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"})


class GlobalReads:
    """The module data each function's code reads, worked out once per code
    object: the names alone, never their values."""

    def __init__(self) -> None:
        # code object -> global names its decorator expressions read
        self._decorator_names_cache: LruMemo[Any, tuple[str, ...]] = LruMemo(CODE_OBJECTS)
        # code object -> (tuple of global names it reads, the names among them
        # folded only provisionally, the names it loads that its module did
        # not bind yet). One entry, so the three never disagree.
        # See `read_global_data_names`; a missing entry means "unknown", which
        # `GlobalsFold.fold_read_globals` treats as "watch everything".
        self._global_read_cache: LruMemo[Any, tuple[tuple[str, ...], frozenset, tuple[str, ...]]] = LruMemo(
            CODE_OBJECTS
        )
        # (module_global, attribute) read pairs per code object; see
        # `module_attr_pairs`.
        self._module_attr_cache: LruMemo[Any, tuple[tuple[str, str], ...]] = LruMemo(CODE_OBJECTS)
        self._local_binding_cache: LruMemo[Any, tuple | None] = LruMemo(CODE_OBJECTS)
        # code object -> whether it reads a docstring; see `reads_docstrings`.
        self._docstring_reads: LruMemo[Any, bool] = LruMemo(CODE_OBJECTS)
        # code object -> whether folding its globals can find anything; see
        # `may_read_data`.
        self._reads_anything: LruMemo[Any, bool] = LruMemo(CODE_OBJECTS)
        #: code -> {(global name, getattr is the builtin): `global_attr_chains`}.
        self._attr_chains: LruMemo[Any, dict] = LruMemo(CODE_OBJECTS)

    def provisional_names(self, code: Any) -> frozenset | None:
        """The names `read_global_data_names` folds only provisionally for
        *code*, or None when it has not been worked out ("unknown", which
        the fold treats as "watch every folded name")."""
        cached = self._global_read_cache.get(code)
        return cached[1] if cached is not None else None

    def _current_entry(self, code: Any, g: dict) -> tuple | None:
        """The remembered analysis of *code*, or None when there is none or
        it is out of date: a name the code loads that its module had not
        bound when it was worked out (``scale(1, "b")`` before ``A = 2``
        further down the file) is bound now. Then the folded names and
        `may_read_data`'s answer are both dropped, so the next fold keys
        the new global. A few dict lookups per call, one per pending name."""
        cached = self._global_read_cache.get(code)
        if cached is None:
            return None
        pending = cached[2]
        if pending and any(name in g for name in pending):
            self._global_read_cache.pop(code, None)
            self._reads_anything.pop(code, None)
            return None
        return cached

    def known_module_attr_pairs(self, code: Any) -> tuple[tuple[str, str], ...]:
        """`module_attr_pairs` as already worked out for *code*; ``()`` when
        it has not been."""
        return self._module_attr_cache.get(code) or ()

    def read_global_data_names(self, func: Callable) -> tuple[str, ...]:
        """Global names *func* references that are candidates for data-folding.

        ``co_names`` intersected with the function's globals, minus the import
        machinery dunders (``MACHINERY_DUNDERS``) and minus any global the
        function WRITES (``STORE_GLOBAL`` /
        ``DELETE_GLOBAL``). A written global is a side-effect accumulator (a
        ``global counter; counter += 1``) whose value drifts every call - folding
        it would make every call miss (the lesson, applied to globals).
        Modules / callables / classes are filtered per-call at fold time (a
        name's bound value can change). Cached per code object.

        Both bytecode-derived channels walk the NESTED scopes too:
        a global read only inside a genexp/lambda otherwise never invalidated
        (silent stale results), and — the reason the two must move together —
        the ``STORE_GLOBAL`` of a walrus accumulator inside a genexp lives in
        the genexp's own code object, so collecting nested reads without
        collecting nested writes would fold a drifting counter and miss
        forever. The in-place-mutation exclusion below needs no such change:
        it is AST-based, and ``ast.walk`` over the function's source already
        descends into comprehension and lambda bodies.
        """
        code = plain_getattr(func, "__code__", None)
        if code is None:
            return ()
        g = plain_getattr(func, "__globals__", {}) or {}
        cached = self._current_entry(code, g)
        if cached is not None:
            return cached[0]

        scopes = tuple(iter_code_scopes(code))
        written = {name for scope in scopes for name in argvals(scope, GLOBAL_WRITES)}
        lazy: frozenset[str] = frozenset()
        if written:
            # A global the body only loads lazily is read by its value: a
            # call runs keyed by it only once it is loaded (`lazy_init`).
            nested = {name for scope in scopes[1:] for name in argvals(scope, GLOBAL_WRITES)}
            lazy = frozenset(set(lazy_gates(code) or ()) - nested)
            written -= lazy
        # Names LOADED as globals, not every name in ``co_names``: that also
        # holds attribute names, so `b.lock` read the module's unrelated `lock`
        # and warned KEY-UNHASHABLE-GLOBAL about a global never read.
        loaded = {
            name
            for scope in scopes
            for name in argvals(scope, _GLOBAL_LOADS)
            if name not in MACHINERY_DUNDERS and name not in written
        }
        candidates = {name for name in loaded if name in g}
        # A loaded name the module has not bound yet (a builtin, or a global
        # defined further down the file than the first call) is remembered as
        # pending: once the module binds it, `_current_entry` drops this
        # analysis and the next fold keys it. Leaving it out for good served
        # the old result after the global changed.
        pending = loaded - candidates
        # A name spelled as a string reads the same global: `globals()["K"]`
        # is a LOAD_CONST, so `co_names` never had it and editing K served the
        # old answer -- 20 where an uncached run gives 500. The code channel already resolves string
        # constants this way (`CodeRefs.targets`); this is its data twin.
        # Only where a string CAN reach the namespace: code that reads it by
        # name, its own or a same-module helper's. Otherwise a column label
        # `frame["x"]` or an f-string piece `f"t{i}"` folded the unrelated
        # global `x` or `t`, hashed in full on every hit and recomputing
        # whenever a loop moved it.
        if reaches_namespace_by_name(scopes, g):
            spelled = {
                c
                for scope in scopes
                for c in (scope.co_consts or ())
                if isinstance(c, str) and c.isidentifier() and c not in MACHINERY_DUNDERS and c not in written
            }
            candidates |= {c for c in spelled if c in g}
            pending |= {c for c in spelled if c not in g}
        # Also exclude globals the body mutates IN PLACE (``g['k'] += 1``,
        # ``g.append(...)``) - a STORE_GLOBAL-free accumulator that would
        # otherwise drift every call and cause a permanent miss.
        #
        # `hard` is that set: mutations visible in this function's own source.
        # `provisional` is the weaker case - a name merely PASSED to a call. Those are folded (so a change
        # invalidates) and confirmed at runtime by
        # `PurityChecks.learn_mutating_captures`, which demotes any that the call is actually
        # observed to mutate.
        provisional: frozenset = frozenset()
        if candidates:
            try:
                source = getsource(func)
                hard, provisional = _mutated_globals(func, source, frozenset(candidates))
                if hard & lazy:
                    # Its lazy load is an assignment, not a change in place.
                    hard = hard - lazy | _changed_in_place(func, source, hard & lazy)
                candidates -= hard
            except SOURCE_RETRIEVAL_ERRORS:
                # No source (`python - <<EOF`, `python -c`, `exec`): the
                # bytecode stands in for the AST. What it plainly writes
                # (`calls.append(x)`, `table[k] = v`) stays out; the rest is
                # folded PROVISIONALLY -- watched after a miss, and dropped
                # once a call is seen to move it. Folding none of them
                # served a stale result whenever a global it reads changed.
                candidates -= bytecode_mutated_globals(scopes, candidates)
                provisional = frozenset(candidates)
        names = tuple(sorted(candidates))
        # A MISSING entry is not "nothing is provisional" --
        # `GlobalsFold.fold_read_globals` reads that as "watch every folded
        # name", which costs an extra hash per miss and is the safe direction.
        self._global_read_cache[code] = (names, provisional, tuple(sorted(pending)))
        return names

    def attr_chains(self, func: Callable, name: str) -> tuple[tuple[str, ...], ...] | None:
        """`global_attr_chains` of *func*'s code and every scope nested in
        it, for its global *name*; None when it is not read only that way,
        or its code can reach the namespace by a string. Cached per code
        object and name."""
        code = plain_getattr(func, "__code__", None)
        if code is None:
            return None
        g = plain_getattr(func, "__globals__", None) or {}
        per_code = self._attr_chains.get(code)
        if per_code is None:
            per_code = self._attr_chains[code] = {}
        getattr_is_builtin = g.get("getattr", builtins.getattr) is builtins.getattr
        slot = (name, getattr_is_builtin)
        if slot not in per_code:
            scopes = tuple(iter_code_scopes(code))
            per_code[slot] = (
                None if reaches_namespace_by_name(scopes, g) else global_attr_chains(scopes, name, getattr_is_builtin)
            )
        return per_code[slot]

    def module_attr_chains(self, func: Callable, path: str) -> tuple[tuple[str, ...], ...] | None:
        """`module_attr_chains` of *func*'s code and every scope nested in
        it, for the value its module holds at the dotted *path*
        (``m.settings``); None when it is not read only that way, or its
        code can reach a namespace by a string. Cached per code object and
        path."""
        code = plain_getattr(func, "__code__", None)
        if code is None:
            return None
        per_code = self._attr_chains.get(code)
        if per_code is None:
            per_code = self._attr_chains[code] = {}
        slot = ("module", path)
        if slot not in per_code:
            scopes = tuple(iter_code_scopes(code))
            g = plain_getattr(func, "__globals__", None) or {}
            per_code[slot] = (
                None if reaches_namespace_by_name(scopes, g) else module_attr_chains(scopes, tuple(path.split(".")))
            )
        return per_code[slot]

    def reads_docstrings(self, code: Any) -> bool:
        """Does *code* read a docstring at run time (``f.__doc__``,
        ``inspect.getdoc(tool)``, ``getattr(C, "__doc__")``)? Cached per code."""
        cached = self._docstring_reads.get(code)
        if cached is None:
            cached = any(
                DOCSTRING_READS & set(scope.co_names or ()) or "__doc__" in (scope.co_consts or ())
                for scope in iter_code_scopes(code)
            )
            self._docstring_reads[code] = cached
        return cached

    @staticmethod
    def function_defaults(func: Callable) -> list[types.FunctionType]:
        """The user functions among *func*'s parameter defaults."""
        found: list[types.FunctionType] = []
        for container in (
            getattr(func, "__defaults__", None) or (),
            (getattr(func, "__kwdefaults__", None) or {}).values(),
        ):
            for value in container:
                if (
                    type(value) is types.FunctionType
                    and value is not func
                    and own_code_is_user(value, plain_getattr(func, "__module__", None))
                ):
                    found.append(value)
        return found

    def may_read_data(self, fn: Any) -> bool:
        """Could `GlobalsFold.fold_read_globals` find anything in *fn*? False for
        a method that reads no global, no ``module.attr``, no import in its
        body, no docstring and has no function default -- most of a class's
        methods, and every one a dataclass generates -- so a class costs a
        lookup per such method instead of a fold."""
        code = fn.__code__
        # Re-checks the pending names first: a False remembered before the
        # module bound a global the code loads is no longer true.
        self._current_entry(code, plain_getattr(fn, "__globals__", None) or {})
        cached = self._reads_anything.get(code)
        if cached is None:
            cached = bool(
                self.read_global_data_names(fn)
                or self.module_attr_pairs(fn)
                or self.reads_docstrings(code)
                or self.local_binding_plan(fn)
            )
            self._reads_anything[code] = cached
        return cached or bool(self.function_defaults(fn))

    def decorator_global_names(self, fn: Callable) -> tuple[str, ...]:
        """Names the decorator expressions on *fn*'s ``def`` read from its module.

        ``@np.vectorize(otypes=OT)`` is evaluated once, at import, from the
        module's ``OT`` -- a name the function's body never mentions, so
        changing it changed nothing the key could see. Only the function a
        decorator wraps has these lines (its source starts at the first
        decorator); the values are folded like any other read global, so
        modules and callables among them are skipped there. Cached per code.
        """
        code = plain_getattr(fn, "__code__", None)
        if code is None:
            return ()
        cached = self._decorator_names_cache.get(code)
        if cached is not None:
            return cached
        names: tuple[str, ...] = ()
        try:
            tree = ast.parse(textwrap.dedent(getsource(code)))
            node = next((n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
            if node is not None and node.decorator_list:
                g = plain_getattr(fn, "__globals__", None) or {}
                names = tuple(
                    dict.fromkeys(
                        n.id
                        for deco in node.decorator_list
                        if not _is_cash_decorator(deco, g)
                        for n in ast.walk(deco)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                    )
                )
        except SOURCE_RETRIEVAL_ERRORS + (SyntaxError, ValueError):
            names = ()
        self._decorator_names_cache[code] = names
        return names

    def module_attr_pairs(self, func: Callable) -> tuple[tuple[str, str], ...]:
        """``(module_path, attribute)`` pairs the body reads, from bytecode.

        ``conf.RATE``, ``pkg.conf.RATE`` and ``m = pkg.conf; m.RATE`` are
        three spellings of one dependency, and the global the body names is
        a module in each: none of them reaches
        `GlobalReads.read_global_data_names`, so the attribute is keyed here.

        * A global followed by a chain of attribute loads
          (``LOAD_GLOBAL pkg; LOAD_ATTR conf; LOAD_ATTR RATE``) gives one
          pair per link: ``("pkg", "conf")`` and ``("pkg.conf", "RATE")``.
          A class body in the code loads the global by another instruction
          (`GLOBAL_NAME_LOADS`) and counts the same.
          `ModuleAttrFold.module_attr_parts` resolves the dotted path and folds
          the pairs whose path is a user module.
        * A module the code takes whole (bound to a local, passed on, or read
          with ``vars(conf)["K"]`` / ``getattr(conf, "K")``) is paired with
          every attribute name and identifier-shaped string constant in the
          code. A pair that names nothing is dropped at fold time; one that
          names an attribute the code does not read only adds a part.

        Nested scopes count: a read inside a genexp is a read of the body.
        """
        code = plain_getattr(func, "__code__", None)
        if code is None:
            return ()
        cached = self._module_attr_cache.get(code)
        if cached is not None:
            return cached

        g = plain_getattr(func, "__globals__", None) or {}
        pairs: set[tuple[str, str]] = set()
        whole: set[str] = set()
        names: set[str] = set()
        scopes = list(iter_code_scopes(code))
        for scope in scopes:
            names.update(c for c in scope.co_consts or () if isinstance(c, str) and c.isidentifier())
            instrs = [ins for ins in instructions(scope) if ins[0] != "EXTENDED_ARG"]
            for i, (opname, argval) in enumerate(instrs):
                if opname in _ATTR_OPS and isinstance(argval, str):
                    names.add(argval)
                if opname not in GLOBAL_NAME_LOADS or not isinstance(argval, str):
                    continue
                path = argval
                value = g.get(path)
                j = i + 1
                while j < len(instrs) and instrs[j][0] in _ATTR_OPS and isinstance(instrs[j][1], str):
                    attr = instrs[j][1]
                    if attr.startswith("__"):
                        break
                    pairs.add((path, attr))
                    path = f"{path}.{attr}"
                    value = importable_attr(value, attr) if issubclass(type(value), types.ModuleType) else None
                    j += 1
                else:
                    if issubclass(type(value), types.ModuleType):
                        whole.add(path)
        for path in whole:
            pairs.update((path, n) for n in names if not n.startswith("__"))
        result = tuple(sorted(pairs))
        self._module_attr_cache[code] = result
        return result

    def local_binding_plan(self, func: Callable) -> tuple | None:
        """What `ModuleAttrFold.local_binding_parts` needs from *func*'s source, per code object.

        ``(imports, attr_reads, bare_reads, dotted)``: the names an import
        written in the body binds (``name -> (module, prefix)``), the
        ``name.ATTR`` reads of any local or closure name, the bare reads of
        local names, and the dotted modules ``import pkg.sub`` loads.
        """
        code = plain_getattr(func, "__code__", None)
        if code is None:
            return None
        cached = self._local_binding_cache.get(code, _NO_PLAN)
        if cached is not _NO_PLAN:
            return cached
        try:
            source = own_source(func)
        except SOURCE_RETRIEVAL_ERRORS:
            plan = None
        else:
            # The text, the package a relative import resolves in and the
            # code's free names are all the plan reads: kept across
            # processes with them (`text_store`).
            g = plain_getattr(func, "__globals__", None)
            package = g.get("__package__") if isinstance(g, dict) else None
            module = plain_getattr(func, "__module__", "") or ""
            freevars = tuple(code.co_freevars or ())
            plan = text_store.kept(
                "local-binding-plan",
                source,
                repr((package, module, freevars)),
                lambda: _binding_plan(source, func, freevars),
                _plan_encoded,
                _plan_decoded,
            )
        self._local_binding_cache[code] = plan
        return plan


# --- answers read off a function's text, kept across processes ---


def _binding_plan(source: str, func: Callable, freevars: tuple[str, ...]) -> tuple | None:
    """`GlobalReads.local_binding_plan` worked out from *source*, *func*'s
    own text (*func* gives only the package a relative import resolves in)."""
    try:
        tree = ast.parse(textwrap.dedent(source))
    except (SyntaxError, ValueError):
        return None
    func_def = next(
        (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))), None
    )
    if func_def is None:
        return None
    imports = local_import_map(func_def, func)
    watched = set(imports) | set(freevars)
    attr_reads: dict[str, set[str]] = {}
    bare_reads: set[str] = set()
    for node in ast.walk(func_def):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in watched
            and not node.attr.startswith("__")
        ):
            attr_reads.setdefault(node.value.id, set()).add(node.attr)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in imports:
            bare_reads.add(node.id)
    if attr_reads or bare_reads:
        return (imports, attr_reads, bare_reads, dotted_imports(func_def))
    return None


def _plan_encoded(plan: tuple | None) -> Any:
    if plan is None:
        return None
    imports, attr_reads, bare_reads, dotted = plan
    return [
        sorted([k, m, list(p)] for k, (m, p) in imports.items()),
        sorted([k, sorted(v)] for k, v in attr_reads.items()),
        sorted(bare_reads),
        sorted([k, list(v)] for k, v in dotted.items()),
    ]


def _strs(value: Any) -> list[str]:
    if not isinstance(value, list) or not all(type(v) is str for v in value):
        raise ValueError("not a list of names")
    return value


def _plan_decoded(value: Any) -> tuple | None:
    if value is None:
        return None
    imports_, attrs_, bare_, dotted_ = value
    imports = {}
    for k, m, p in imports_:
        if type(k) is not str or type(m) is not str:
            raise ValueError("not an import")
        imports[k] = (m, tuple(_strs(p)))
    attr_reads = {}
    for k, v in attrs_:
        if type(k) is not str:
            raise ValueError("not a name")
        attr_reads[k] = set(_strs(v))
    dotted = {}
    for k, v in dotted_:
        if type(k) is not str:
            raise ValueError("not a name")
        dotted[k] = tuple(_strs(v))
    return (imports, attr_reads, set(_strs(bare_)), dotted)


def _mutated_globals(func: Callable, source: str, candidates: frozenset[str]) -> tuple[set[str], frozenset[str]]:
    """``(hard, provisional)``: the *candidates* *func*'s body (*source*, its
    text) plainly mutates, and those it only passes to a call (see
    `GlobalReads.read_global_data_names`). Kept across processes with the
    text and the candidates (`text_store`) when no waiver can reach it: a
    ``# @cash:assume-safe`` comment is read from the file (the line above the
    ``def`` too), and a ``with`` block may be the waiver under another name.
    A function with either is worked out every time."""
    if _waiver_comment_near(func, source):
        return _mutated_globals_now(func, ast.parse(textwrap.dedent(source)), candidates)

    def compute() -> tuple[set[str], frozenset[str], bool]:
        tree = ast.parse(textwrap.dedent(source))
        hard, provisional = _mutated_globals_now(func, tree, candidates)
        return hard, provisional, may_hold_waiver_block(tree)

    def encoded(answer: tuple[set[str], frozenset[str], bool]) -> Any:
        if answer[2]:
            raise ValueError("a block a waiver may hold")
        return [sorted(answer[0]), sorted(answer[1])]

    def decoded(value: Any) -> tuple[set[str], frozenset[str], bool]:
        hard, provisional = value
        return set(_strs(hard)), frozenset(_strs(provisional)), False

    hard, provisional, _ = text_store.kept(
        "mutated-globals", source, "\0".join(sorted(candidates)), compute, encoded, decoded
    )
    return hard, provisional


def _changed_in_place(func: Callable, source: str, names: frozenset[str]) -> set[str]:
    """Which of *names*, globals *func* assigns to as a lazy load
    (`lazy_init`), its body also changes in place: `_mutated_globals_now`
    with each plain assignment to one of them left out."""
    tree = ast.parse(textwrap.dedent(source))
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(node, field, None)
            if not isinstance(stmts, list):
                continue
            for i, stmt in enumerate(stmts):
                target = stmt.targets[0] if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else None
                if isinstance(target, ast.Name) and target.id in names:
                    stmts[i] = ast.copy_location(ast.Expr(value=stmt.value), stmt)
    return _mutated_globals_now(func, tree, names)[0]


def _waiver_comment_near(func: Callable, source: str) -> bool:
    """Does a line `waived_use_filter` may read for *func* -- its own, and
    the one above its ``def`` -- carry the ``# @cash:assume-safe`` marker?"""
    import inspect
    import linecache

    try:
        filename = inspect.getsourcefile(func) or inspect.getfile(func)
        first = getsourcelines(func)[1]
    except SOURCE_RETRIEVAL_ERRORS:
        return False
    if not filename:
        return False
    last = first + source.count("\n") + 1
    # ``linecache.getline`` of each line, from one ``getlines``: each
    # ``getline`` looked the file up again, ~3,500 times over the helpers
    # of one of nilearn's cached functions.
    lines = linecache.getlines(filename)
    lo = max(first - 1, 1)
    return any(line_assumes_safe(line) for line in lines[lo - 1 : last])


def _mutated_globals_now(func: Callable, tree: ast.AST, candidates: frozenset[str]) -> tuple[set[str], frozenset[str]]:
    hard = set(unsafe_uses_of(tree, candidates, bare_args=False, mutating_methods_only=True))
    suspected = unsafe_uses_of(tree, candidates) - hard
    provisional = unsafe_uses_of(tree, suspected, waived=waived_use_filter(func, tree))
    # Suspected only on waived lines (`LEDGER.record(r)  # @cash:assume-safe`,
    # or inside `with cash.assume_safe():`): the audited effect moves it on
    # every call, so keying on it made every hit impossible and demoting it
    # warned about the very line that was audited.
    hard |= suspected - provisional
    return hard, provisional
