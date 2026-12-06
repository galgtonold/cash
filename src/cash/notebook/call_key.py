"""Keying one intercepted call: :func:`call_cache_key` and the tests it rests on.

A call's key is the statement path's key (:func:`compute_cache_key`, under the
``"call"`` namespace) extended with the parts a call needs that a statement
does not: its computed arguments, the enclosing loops' variables, the globals
the callee writes, and -- when everything the call reads is plain data or
code (:func:`_keys_by_content`) -- the values it receives instead of the
statement it sits in.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import collections
import contextlib
import dataclasses
import datetime as _dt
import decimal as _decimal
import fractions as _fractions
import functools
import hashlib
import itertools
import logging
import operator
import pathlib as _pathlib
import random
import reprlib
import sys
import types as _types
import weakref
from collections.abc import Callable, Iterable, Mapping
from types import ModuleType as _ModuleType
from typing import TYPE_CHECKING, Any

from cash import _native, _plain_data
from cash._memo import CODE_OBJECTS, LruMemo
from cash._paths import MAIN_MODULE_NAMES, is_pseudo_filename
from cash._referents import get_referents
from cash._user_attrs import attribute_or, builtin_items, has_attribute, instance_of
from cash.analysis.ast_util import walk_tree
from cash.analysis.bytecode import NAME_LOADS, argvals
from cash.analysis.callee_effects import resolve_function_def, source_global_mutations
from cash.analysis.mutations import MUTATING_METHODS
from cash.analysis.namespace_effects import bound_to_state, capturable_globals, function_handoffs, state_bound
from cash.exceptions import SOURCE_RETRIEVAL_ERRORS
from cash.install_paths import is_user_code_module, is_user_path
from cash.notebook import shadow as _shadow
from cash.notebook.cache_key import CacheKeyContext, body_imports_of, compute_cache_key, remember_body_imports
from cash.notebook.call_effects import closure_cells, rebinds_its_closure
from cash.notebook.shared_objects import library_exact_values
from cash.sizing import pandas_nbytes
from cash.source_reading import own_source, wrapper_layers
from cash.value_hash import compute_hash

from .. import _weak
from .._type_memo import class_dict

if TYPE_CHECKING:
    from cash.notebook.call_interception import CallSite

logger = logging.getLogger(__name__)

__all__ = [
    "CallKeys",
    "call_cache_key",
    "callee_mutated_globals",
    "callee_watched_defaults",
    "callee_watched_globals",
    "code_loads",
    "functions_reached_in",
    "changes_its_closure",
    "holds_a_writer",
    "global_digests",
    "global_names_reached",
    "TooMuchToLookThrough",
    "holds_a_closure_with_state",
]


def _is_dunder_loop_var(name: str) -> bool:
    """True if *name*'s own bare portion is dunder-prefixed.

    Handles both shapes `loop_vars` can arrive in: a bare name (`"x"` --
    every direct caller/test that predates depth-keying, e.g.
    `test_call_unit_key.py`'s hand-built dicts) and a depth-prefixed one
    (`"0:x"` -- the production path,
    `CallRouting.current_loop_vars_for_call_key`). A depth-prefixed
    dunder (`"0:__iterable_lineage__"`) no longer starts with `"__"` itself
    once the prefix is on -- checking the combined string, as this used to,
    would silently stop catching it and turn the enforced reorder guard back
    into a merely documented one. Splitting off the depth at the first colon
    before checking is what keeps the guard live for both shapes.
    """
    _, _, bare = name.partition(":")
    return (bare or name).startswith("__")


def _loop_var_digest(name: str, value: object, loop_var_digests: Mapping[str, str]) -> str:
    """The discriminating hash for one loop-var entry: its whole content.

    A loop variable is the per-iteration discriminator: a hash of a long
    list's ends would give two items agreeing there one entry (a wrong value
    on the first run). The fallback is ``compute_hash``, the digest
    ``for_handler`` records.

    A full hash of a large value can cost more than the call it keys, and is
    paid per call, so *loop_var_digests* -- the hashes ``for_handler`` took
    when it bound each loop variable, carried down ``CallRouting``'s
    ``loop_vars_scope`` stack -- are used when present. Not
    ``variable_lineage``: it is keyed by bare name and never popped, so after
    an inner loop reusing the outer loop's name it holds the inner value.
    """
    digest = loop_var_digests.get(name)
    return digest if digest is not None else compute_hash(value)


#: ``code object -> the globals its body mutates``, before the namespace filter.
#:
#: Keyed on the code object so that a hit skips ``inspect.getsource``, which is
#: the whole cost of the analysis and would otherwise be paid on every
#: intercepted call. A redefined function has a new code object, so an edit is
#: never served the old verdict. It is the code of the function ``getsource``
#: reads: a ``functools.wraps`` wrapper's own code, each layer read apart.
_GLOBAL_MUTATION_CACHE: LruMemo[Any, tuple[str, ...]] = LruMemo(CODE_OBJECTS)


def callee_mutated_globals(fn) -> tuple[str, ...]:
    """Names in *fn*'s own globals, or in its closure, that calling *fn*
    changes, sorted.

    The same analysis the statement path applies to a callee it finds by name
    (:func:`~cash.analysis.callee_effects.source_global_mutations`), read from
    the live function object instead. Never raises: a callee whose source
    cannot be read (a C builtin, an ``exec``'d string, a partial) yields
    ``()``, so its writes are not captured -- as for any call cash cannot see
    into.
    """
    globals_dict = attribute_or(fn, "__globals__", None)
    if not isinstance(globals_dict, dict):
        return ()
    # A name the callee reads from its closure is one too: `seen.append(x)`
    # on a list a factory made. Not in any namespace, so the filter below
    # drops it, and the second `add('a')` was served the first one's length.
    cells = closure_cells(fn)
    found: set[str] = set()
    # Every layer of a ``functools.wraps`` wrapper runs: a ``counted``
    # decorator's ``calls[name] += 1`` as much as the wrapped body.
    for layer in wrapper_layers(fn):
        layer_globals = attribute_or(layer, "__globals__", None)
        if not isinstance(layer_globals, dict):
            continue
        # The functions the layer reaches in the same namespace write those
        # globals too, at any depth: a hit skips them along with *fn*.
        cached = {name for reached in functions_reached_in(layer_globals, layer) for name in _source_mutations(reached)}
        if not cached:
            continue
        # Filtered per call, not memoised: whether a name is bound (and not
        # a module) can change between calls, and the memo is about the
        # source.
        capturable = capturable_globals(cached, layer_globals)
        # Not a class: a copy of one is the class, and the restore would put
        # back what is there (`callee_watched_globals` watches it instead).
        written = {n for n in cached if n in cells or (n in capturable and not instance_of(layer_globals[n], type))}
        if layer_globals is globals_dict:
            found |= written
        elif written:
            # Globals of another module, which the capture (reading *fn*'s
            # own globals) cannot put back: a name no namespace holds makes
            # the capture refuse, so the call is never stored.
            found.add(FOREIGN_GLOBALS)
    return tuple(sorted(found))


#: What `callee_mutated_globals` names for globals a wrapped layer writes in
#: another module's namespace: no namespace holds it, so no entry is stored.
FOREIGN_GLOBALS = "<globals of another module>"


#: ``code object -> _code_names(code)``, so a call does not disassemble its
#: callee on every invocation.
_CODE_NAMES: LruMemo[Any, frozenset[str]] = LruMemo(CODE_OBJECTS)


def code_loads(code: _types.CodeType) -> frozenset[str]:
    """The global names *code* and the code nested in it load (`_code_names`)."""
    return _code_names(code)


def functions_reached_in(globals_dict: dict, fn) -> list:
    """*fn* and every function it calls by a global name, at any depth, that
    lives in *globals_dict* too."""
    reached = [fn]
    seen = {id(fn)}
    pending = [fn]
    while pending:
        code = attribute_or(pending.pop(), "__code__", None)
        if code is None:
            continue
        names = _CODE_NAMES.get(code)
        if names is None:
            names = _CODE_NAMES[code] = _code_names(code)
        for name in names:
            value = globals_dict.get(name)
            if type(value) is _types.FunctionType and value.__globals__ is globals_dict and id(value) not in seen:
                seen.add(id(value))
                reached.append(value)
                pending.append(value)
    return reached


def _source_mutations(fn) -> tuple[str, ...]:
    """The free names *fn*'s own source mutates in place, sorted, memoised
    on its code: a ``functools.wraps`` wrapper's own body, not the wrapped
    function's (`own_source`)."""
    memo_key = attribute_or(fn, "__code__", None)
    cached = _GLOBAL_MUTATION_CACHE.get(memo_key) if memo_key is not None else None
    if cached is None:
        try:
            cached = tuple(sorted(source_global_mutations(own_source(fn))))
        except SOURCE_RETRIEVAL_ERRORS:
            cached = ()
        if memo_key is not None:
            _GLOBAL_MUTATION_CACHE[memo_key] = cached
    return cached


def callee_watched_globals(fn, captured: tuple[str, ...]) -> tuple[str, ...]:
    """Globals of *fn*'s own module a call of it may change in place that
    the entry does not capture (*captured*, `callee_mutated_globals`),
    sorted: what it hands to code whose effect on them its text cannot
    decide (`function_handoffs`: ``bisect.insort(LOG, x)``,
    ``DQ.appendleft(x)``, ``getattr(LOG, 'append')(x)``), a bound method it
    loads (``PUSH = LOG.append``), a class it writes (a copy of a class is
    the class), and every global a function whose text cannot be read loads
    (an ``exec``'d ``def``). The functions it reaches in the same namespace
    count too, as for `callee_mutated_globals`.

    Read on a miss only: each is hashed before and after the call, and a
    call that changed one is not stored, as for an argument it changed. A
    hit would skip the change.
    """
    globals_dict = attribute_or(fn, "__globals__", None)
    if not isinstance(globals_dict, dict):
        return ()
    found: set[str] = set()
    for layer in wrapper_layers(fn):
        if attribute_or(layer, "__globals__", None) is not globals_dict:
            continue
        for reached in functions_reached_in(globals_dict, layer):
            try:
                found |= _watched_names(reached, globals_dict)
            except Exception:  # noqa: BLE001 - not read is every global it loads
                found |= _CODE_NAMES.get(reached.__code__) or _code_names(reached.__code__)
    return tuple(sorted(n for n in found if n not in captured and _worth_watching(globals_dict.get(n, _NOT_BOUND))))


def callee_watched_defaults(fn) -> tuple:
    """``(function, parameter, default)`` of each default of *fn*, and of
    the functions it reaches in its own module, that a call may change in
    place: each is hashed before and after
    a miss, as `callee_watched_globals` are, and a call that changed one is
    not stored. ``def inner(x, L=[])`` changes its own default, which no
    global need hold (or holds deeper than a lookup reaches: ``L=K.l``,
    ``L=CFG['a']['b']['c']``)."""
    globals_dict = attribute_or(fn, "__globals__", None)
    if not isinstance(globals_dict, dict):
        return ()
    found: dict[int, tuple[str, str, object]] = {}
    for layer in wrapper_layers(fn):
        if attribute_or(layer, "__globals__", None) is not globals_dict:
            continue
        for reached in functions_reached_in(globals_dict, layer):
            if type(reached) is not _types.FunctionType:
                continue
            for function in (reached, *_methods_named_in(reached, globals_dict)):
                for param, value in _defaults_by_name(function).items():
                    if id(value) not in found and _worth_watching(value) and not _only_reads(function, param, value):
                        found[id(value)] = (function.__qualname__, param, value)
    return tuple(found.values())


def _only_reads(fn, param: str, value) -> bool:
    """Does *fn*'s text only read its parameter *param*, whose default is
    *value*, so a call cannot change that default? ``def f(x, buf=BIG):
    return x + buf[0]``: a 40 MB array hashed before and after every miss
    cost 9 ms a call, where a global read the same way is not hashed.

    Only for a library's value (a user class's ``__add__`` is its own code),
    and only when every use of *param* is read in place: through
    ``.attr`` and ``[i]`` into an operator, an f-string or a builtin that
    only reads (``len``, ``float``). Anything else is watched: handed to a
    call, a method called on it, bound to another name, iterated, returned,
    stored, written, or named in a ``def`` or ``lambda`` inside. A library
    container holding a value of the user's (``buf=[Vec(1)]``, ``x +
    buf[0]`` runs ``Vec.__add__``) is watched too (`_holds_users_value`)."""
    if _holds_users_value(value):
        return False
    fdef = _own_def(fn)
    if fdef is None:
        return False
    found = _PARAM_ONLY_READ.get((fdef, param), _UNREAD)
    if found is _UNREAD:
        found = _PARAM_ONLY_READ[(fdef, param)] = _builtins_reading(fdef, param)
    # ``len`` there is the builtin, not a function of the module's own.
    namespace = attribute_or(fn, "__globals__", None) or {}
    return found is not None and not any(name in namespace for name in found)


def _holds_users_value(value, limit: int = 4096) -> bool:
    """Is *value* of a class of the user's, or does it hold one in its
    builtin containers or object arrays, all the way down? An operator on
    an item (``buf[0] + x``) runs that class's own code, which may write.
    A frame or series with an object column, or more than *limit* objects
    to open, counts as holding one: it is watched, not read."""
    np = sys.modules.get("numpy")
    pd = sys.modules.get("pandas")
    todo = [value]
    seen: set[int] = set()
    while todo:
        item = todo.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if len(seen) > limit or _users_type(type(item)):
            return True
        if np is not None and type(item) is np.ndarray:
            if item.dtype.hasobject:
                todo.extend(itertools.islice(item.flat, limit + 1))
            continue
        if pd is not None and instance_of(item, (pd.DataFrame, pd.Series)):
            dtypes = [item.dtype] if instance_of(item, pd.Series) else list(item.dtypes)
            if any(str(dtype) in ("object", "category") for dtype in dtypes):
                return True
            continue
        items = builtin_items(item)
        if items is not None:
            todo.extend(items)
    return False


#: ``(def, parameter) -> _builtins_reading``; the trees are only read.
_PARAM_ONLY_READ: LruMemo[Any, Any] = LruMemo(1024)

#: Builtins that read what they are handed and keep nothing of it.
_READING_BUILTINS = frozenset(
    {
        "len",
        "float",
        "int",
        "str",
        "repr",
        "bool",
        "abs",
        "round",
        "print",
        "format",
        "isinstance",
        "id",
        "hash",
        "type",
    }
)

#: Parents a read ends in: each makes a new value of what it reads.
_CONSUMING = (ast.BinOp, ast.UnaryOp, ast.Compare, ast.FormattedValue)


def _builtins_reading(fdef: ast.FunctionDef | ast.AsyncFunctionDef, param: str) -> frozenset[str] | None:
    """The builtins *fdef*'s body hands *param* to when every use of it
    only reads it (`_only_reads`); None when one may not."""
    parents: dict[int, ast.AST] = {}
    called: set[str] = set()
    uses = []
    for stmt in fdef.body:
        for node in walk_tree(stmt):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                if any(isinstance(n, ast.Name) and n.id == param for n in walk_tree(node)):
                    return None
            for child in ast.iter_child_nodes(node):
                parents[id(child)] = node
            if isinstance(node, ast.Name) and node.id == param:
                uses.append(node)
    for name in uses:
        if not isinstance(name.ctx, ast.Load):
            return None
        node: ast.AST = name
        parent = parents.get(id(node))
        while (
            isinstance(parent, (ast.Subscript, ast.Attribute))
            and parent.value is node
            and isinstance(parent.ctx, ast.Load)
        ):
            node, parent = parent, parents.get(id(parent))
        if isinstance(parent, _CONSUMING):
            continue
        if (
            isinstance(parent, ast.Call)
            and node is not parent.func
            and node in parent.args
            and isinstance(parent.func, ast.Name)
            and parent.func.id in _READING_BUILTINS
        ):
            called.add(parent.func.id)
            continue
        return None
    return frozenset(called)


#: How many methods `_methods_named_in` gives for one function.
_METHODS_NAMED = 256


def _methods_named_in(fn, globals_dict: dict) -> list:
    """The methods of the classes of this module *fn* names, or whose
    objects it names, that it may call by an attribute (``c.m(x)`` over
    ``c = C()``): read off the class, no code of theirs run."""
    names = set(fn.__code__.co_names)
    out: list = []
    seen: set[int] = set()
    for name in names:
        value = globals_dict.get(name, _NOT_BOUND)
        cls = value if issubclass(type(value), type) else type(value)
        if id(cls) in seen or _CLASS_MODULE(cls) != globals_dict.get("__name__"):
            continue
        seen.add(id(cls))
        for klass in _CLASS_MRO(cls):
            if _CLASS_MODULE(klass) != globals_dict.get("__name__"):
                continue
            for attr, member in list(_CLASS_DICT(klass).items()):
                if attr not in names:
                    continue
                if issubclass(type(member), (staticmethod, classmethod)):
                    member = member.__func__
                if type(member) is _types.FunctionType:
                    out.append(member)
                    if len(out) >= _METHODS_NAMED:
                        return out
    return out


def _defaults_by_name(fn) -> dict[str, object]:
    """``parameter -> default`` of the function *fn*."""
    code = fn.__code__
    positional = code.co_varnames[: code.co_argcount]
    defaults = fn.__defaults__ or ()
    named = dict(zip(positional[len(positional) - len(defaults) :], defaults))
    named.update(fn.__kwdefaults__ or {})
    return named


def _watched_names(fn, globals_dict: dict) -> set[str]:
    code = attribute_or(fn, "__code__", None)
    if code is None:
        return set()
    loads = _CODE_NAMES.get(code)
    if loads is None:
        loads = _CODE_NAMES[code] = _code_names(code)
    fdef = _own_def(fn)
    if fdef is None:
        # Nothing to read what it does with them from: every global it
        # loads, and every default (an ``exec``'d ``def f(x, L=LOG)``, a
        # lambda's ``L=LOG``).
        return {*loads, *_default_holders(fn, None, globals_dict)}
    params, handed = function_handoffs(fdef, globals_dict, functools.partial(_user_source, globals_dict))
    bound = {name for name in loads if bound_to_state(globals_dict.get(name))}
    return {
        *handed,
        *bound,
        *_default_holders(fn, params, globals_dict),
        *(name for name in _source_mutations(fn) if instance_of(globals_dict.get(name), type)),
    }


def _default_holders(fn, params: frozenset[str] | None, globals_dict: dict) -> set[str]:
    """The globals holding an object *fn* got as a default of a parameter
    it changes (*params*, every one when None): ``def f(x, L=LOG):
    L.append(x)`` changes ``LOG`` when called without ``L``, and no argument
    names it. Held directly, or as an item of a dict, list or tuple a global
    holds (``L=CFG['a']``), two levels down."""
    defaults = _defaults_by_name(fn)
    held = {
        id(value)
        for name, value in defaults.items()
        if (params is None or name in params) and type(value) not in _EXACT_ATOMS
    }
    if not held:
        return set()
    return {name for name, value in list(globals_dict.items()) if _holds_one_of(value, held, 2)}


#: How many items of one container `_holds_one_of` looks at.
_HOLDER_SCAN = 1000


def _holds_one_of(value, ids: set[int], depth: int) -> bool:
    """Is *value*, or an item of a dict, list or tuple it is, *depth* levels
    down, one of the objects *ids* names?"""
    if id(value) in ids:
        return True
    if depth <= 0:
        return False
    if type(value) is dict:
        items = list(value.values())
    elif type(value) in (list, tuple):
        items = list(value)
    else:
        return False
    return len(items) <= _HOLDER_SCAN and any(_holds_one_of(item, ids, depth - 1) for item in items)


#: ``code object -> its function's parsed def``, or None when its text cannot be read.
_OWN_DEFS: LruMemo[Any, Any] = LruMemo(CODE_OBJECTS)
_UNREAD = object()


def _own_def(fn):
    code = fn.__code__
    found = _OWN_DEFS.get(code, _UNREAD)
    if found is _UNREAD:
        source = _own_source_or_none(fn)
        found = _OWN_DEFS[code] = resolve_function_def(fn.__name__, lambda _name: source)
    return found


def _own_source_or_none(fn) -> str | None:
    try:
        return own_source(fn)
    except SOURCE_RETRIEVAL_ERRORS:
        return None


def _user_source(globals_dict: dict, name: str) -> str | None:
    """The text of the function of the same namespace *name* names, for
    `function_handoffs` to follow what it hands its parameters."""
    value = globals_dict.get(name)
    if type(value) is not _types.FunctionType or value.__globals__ is not globals_dict:
        return None
    return _own_source_or_none(value)


_NOT_BOUND = object()
_LRU_WRAPPER = attribute_or(functools, "_lru_cache_wrapper", None)


def _worth_watching(value) -> bool:
    """Whether a change *value* takes in place could be missed: not a
    module, a function or a memo (followed instead), a library class, or a
    value with nothing inside to change."""
    if value is _NOT_BOUND or type(value) in _EXACT_ATOMS or type(value) is _LRU_WRAPPER:
        # A memo: what a call leaves in it is followed as for every call
        # (`helper_memos`), and its hash cannot be read.
        return False
    if instance_of(value, (_ModuleType, _types.FunctionType, _types.BuiltinFunctionType)) and not bound_to_state(value):
        return False
    return not instance_of(value, type) or is_user_code_module(sys.modules.get(attribute_or(value, "__module__", None)))


def changes_its_closure(fn) -> bool:
    """Whether calling *fn* rebinds a variable of the function it was made
    in, or changes an object one of them holds: ``nonlocal count; count +=
    1``, ``seen.append(x)``."""
    if type(fn) is not _types.FunctionType:
        return False
    cells = closure_cells(fn)
    if cells and (
        rebinds_its_closure(fn) or any(n in cells for n in _source_mutations(fn)) or _draws_on_its_closure(fn, cells)
    ):
        return True
    return holds_a_stream(fn)


def holds_a_writer(fn) -> bool:
    """Whether *fn* holds, in its closure, its defaults or its attributes,
    something that changes what it is bound to or handed when called
    (`_a_writer`): ``note = calls.append``, ``functools.partial(setattr,
    r, 'v')``. A call of it changes that object, and the trace records no
    code that says so. Only what *fn* holds itself: deeper (a helper's
    closure, a dict of hooks) is `holds_a_stream`'s walk, asked of a hit."""
    if type(fn) is not _types.FunctionType:
        return False
    parts = held_by(fn)
    return bool(parts) and any(map(_a_writer, parts))


#: The types of the builtin callables `_builtin_writes` tells apart.
_BUILTIN_CALLABLES = frozenset(
    {
        _types.BuiltinMethodType,
        _types.MethodWrapperType,
        _types.MethodDescriptorType,
        _types.WrapperDescriptorType,
        _types.ClassMethodDescriptorType,
    }
)
#: Types whose objects never change: a method of one only reads.
_UNCHANGING = frozenset({tuple, frozenset, range, slice})
_METHODCALLER = operator.methodcaller


def _a_writer(value) -> bool:
    """Whether calling *value* may change an object it is bound to or
    handed, with no code of the user's a trace would record:

    - a builtin (`_builtin_writes`): ``calls.append``, ``setattr``;
    - a library's Python method bound to an object, named as a method that
      changes its object (``MUTATING_METHODS``: ``counter.update``,
      ``series.update``); the user's own methods are left to the trace;
    - a ``partial`` of one, one handed ``out=`` a mutable object
      (``partial(np.add, a, 1, out=a)``), or one whose function is named
      as such a method and is handed a mutable object, as a bound method;
    - an ``operator.methodcaller`` of a method not on `_READER_NAMES`: what
      it is called on is known only then;
    - a numpy function that writes its first argument (``np.copyto``)."""
    kind = type(value)
    if kind in _BUILTIN_CALLABLES:
        return _builtin_writes(value)
    if kind is _types.MethodType:
        return _library_method_writes(value)
    if kind is _METHODCALLER:
        return _methodcaller_writes(value)
    if issubclass(kind, functools.partial):
        return _partial_writes(value)
    return id(value) in _numpy_parts().first_argument_writers


def _builtin_writes(value) -> bool:
    """Whether the builtin *value* may change what it is bound to or handed.

    A function of a module (``setattr``, ``operator.setitem``,
    ``heapq.heappush``) is one when it is on `_WRITING_FUNCTIONS`, the
    exact list of those that change an argument. A method bound to an
    object (``calls.append``, ``d.__setitem__``, ``arr.fill``) or an
    unbound one (``list.append``) is one unless the object cannot change (a
    number, a text, a tuple, a numpy scalar) or it is on the exact list of
    methods that only read (`_read_only_methods`), checked against the
    method the object's own class holds: what a library's method does is
    not known, so it is taken as changing its object. A method bound to a
    class is one when the class can be changed and the method is not on
    that list."""
    kind = type(value)
    if kind is _types.BuiltinMethodType or kind is _types.MethodWrapperType:
        owner = value.__self__
        owner_kind = type(owner)
        if owner is None or owner_kind is _ModuleType:
            return value in _WRITING_FUNCTIONS
        if owner_kind in _EXACT_ATOMS or owner_kind in _UNCHANGING:
            return False
        if issubclass(owner_kind, type) and _TYPE_FLAGS(owner) & _IMMUTABLE_TYPE:
            return False  # a class that cannot be changed: ``dict.fromkeys``
        numpy = _numpy_parts()
        if numpy.scalar is not None and issubclass(owner_kind, numpy.scalar) and not issubclass(owner_kind, numpy.void):
            return False  # a numpy scalar; a structured one views its array
        if _stream_type(owner_kind) is _RNG:
            # ``np.random.normal``, ``random.random``: a draw from the
            # module's generator is replayed with its state; one of the
            # function's own is a stream (`holds_a_stream`).
            return _rng_of_its_own(owner)
        name = value.__name__
        method = _class_lookup(owner_kind, name)
        if method is None or method not in numpy.read_only:
            return True
        if name == "__getitem__" and _class_lookup(owner_kind, "__missing__") is not None:
            return True  # ``defaultdict``: a missing key is inserted
        try:
            return method.__get__(owner, owner_kind) != value
        except Exception:  # noqa: BLE001 - not the method it is named after
            return True
    objclass = value.__objclass__
    return objclass not in _EXACT_ATOMS and objclass not in _UNCHANGING and value not in _numpy_parts().read_only


def _library_method_writes(method) -> bool:
    """A library's Python method bound to an object it changes, told by its
    name as for a statement's text (``counter.update``): the trace records
    the user's code, not a library's."""
    func = method.__func__
    if type(func) is _types.FunctionType and _users_code(func.__code__):
        return False
    return attribute_or(func, "__name__", None) in MUTATING_METHODS and any(
        not _plain_value(owner) for owner in state_bound(method)
    )


def _users_code(code: _types.CodeType) -> bool:
    filename = code.co_filename
    return is_pseudo_filename(filename) or is_user_path(filename)


def _partial_writes(value) -> bool:
    try:
        func, keywords = value.func, value.keywords
    except Exception:  # noqa: BLE001 - a partial subclass that cannot be read
        return True
    if _a_writer(func) or _hands_out_a_mutable(keywords):
        return True
    return attribute_or(func, "__name__", None) in MUTATING_METHODS and any(
        not _plain_value(owner) for owner in state_bound(value)
    )


def _hands_out_a_mutable(keywords: Mapping[str, Any]) -> bool:
    """``out=`` a mutable object: numpy's ufuncs and reductions write it."""
    return "out" in keywords and not _plain_value(keywords["out"])


def _methodcaller_writes(caller) -> bool:
    """``operator.methodcaller('append', 1)``: the object is known only at
    the call, so the method is judged by its name alone."""
    try:
        made_by, args = caller.__reduce__()[:2]
        if type(made_by) is functools.partial:  # keywords given
            name, keywords = made_by.args[0], made_by.keywords
        else:
            name, keywords = args[0], {}
    except Exception:  # noqa: BLE001 - not read: taken as one that writes
        return True
    return name not in _READER_NAMES or _hands_out_a_mutable(keywords)


def _named_class_members(kind: type) -> list:
    """What a class of the user's its module names, and its user's bases,
    hold, read without asking it."""
    return [value for base in _CLASS_MRO(kind) if _users_type(base) for value in _CLASS_DICT(base).values()]


def _class_lookup(kind: type, name: str) -> Any:
    """What *kind* or a base holds under *name*, read without asking it."""
    for base in _CLASS_MRO(kind):
        found = _CLASS_DICT(base).get(name)
        if found is not None:
            return found
    return None


#: ``Py_TPFLAGS_IMMUTABLETYPE``: a class whose attributes cannot be set.
_IMMUTABLE_TYPE = 1 << 8
_TYPE_FLAGS = type.__dict__["__flags__"].__get__


def _writing_functions() -> frozenset:
    """The builtin functions of a module that change an argument:
    ``setattr``, ``delattr``, ``next``, ``exec``, ``operator``'s item
    setters and in-place operators, ``heapq``'s functions on a heap, and
    ``bisect``'s inserts."""
    import bisect
    import heapq

    found = [builtins.setattr, builtins.delattr, builtins.next, builtins.exec]
    found += [operator.setitem, operator.delitem, operator.__setitem__, operator.__delitem__]
    found += [vars(operator).get(spelled) for name in _IN_PLACE for spelled in (f"i{name}", f"__i{name}__")]
    found += [vars(heapq).get(name) for name in _HEAP_FUNCTIONS]
    found += [bisect.insort, bisect.insort_left, bisect.insort_right]
    return frozenset(value for value in found if type(value) is _types.BuiltinFunctionType)


_IN_PLACE = frozenset(
    {"add", "and", "concat", "floordiv", "lshift", "matmul", "mod", "mul", "or", "pow", "rshift", "sub", "truediv", "xor"}
)  # fmt: skip
#: ``heapq``'s functions that change the heap they are handed, by the
#: names each Python version has.
_HEAP_FUNCTIONS = (
    "heappush", "heappop", "heapify", "heapreplace", "heappushpop",
    "heappush_max", "heappop_max", "heapify_max", "heapreplace_max", "heappushpop_max",
    "_heapify_max", "_heappop_max", "_heapreplace_max",
)  # fmt: skip

#: Method names that only read on every class `_read_only_methods` lists.
#: An ``operator.methodcaller`` of one is taken as reading.
_READERS = frozenset(
    {
        "__contains__", "__copy__", "__dir__", "__eq__", "__format__", "__ge__", "__getitem__",
        "__getstate__", "__gt__", "__hash__", "__iter__", "__le__", "__len__", "__lt__", "__ne__",
        "__reduce__", "__reduce_ex__", "__repr__", "__reversed__", "__sizeof__", "__str__",
        "__add__", "__radd__", "__mul__", "__rmul__", "__mod__", "__rmod__", "__or__", "__ror__",
        "__and__", "__rand__", "__sub__", "__rsub__", "__xor__", "__rxor__",
        "__truediv__", "__rtruediv__", "__floordiv__", "__rfloordiv__", "__pow__", "__rpow__",
        "__matmul__", "__rmatmul__", "__neg__", "__pos__", "__abs__", "__invert__",
        "__float__", "__int__", "__bool__", "__index__", "__complex__", "__array__",
        "copy", "count", "index", "get", "keys", "values", "items",
        "difference", "intersection", "union", "symmetric_difference", "isdisjoint", "issubset", "issuperset",
        "decode", "endswith", "startswith", "find", "rfind", "rindex", "hex",
        "match", "search", "fullmatch", "findall", "finditer", "split", "sub", "subn",
        "mro", "__subclasses__", "__instancecheck__", "__subclasscheck__",
        "tolist", "tobytes", "pack", "unpack", "unpack_from", "iter_unpack",
        "astype", "searchsorted", "view", "reshape", "transpose", "flatten", "ravel", "nonzero",
        "argsort", "item", "squeeze", "swapaxes",
    }
)  # fmt: skip
#: A ``defaultdict`` inserts a missing key on ``__getitem__``.
_READER_NAMES = _READERS - {"__getitem__"}


def _read_only_methods() -> frozenset:
    """The methods that only read the object, of the standard containers,
    ``struct.Struct`` and ``array.array``: each the method object its class
    holds, so a method of another class with the same name is not one of
    them. ``ndarray``'s are added once numpy is imported (`_NumpyParts`);
    none of those takes ``out=``."""
    import array
    import re
    import struct

    classes = (
        object, type, list, dict, set, bytearray, collections.deque, collections.OrderedDict,
        collections.defaultdict, re.Pattern, struct.Struct, array.array,
    )  # fmt: skip
    return frozenset(
        method
        for kind in classes
        for name, method in class_dict(kind).items()
        if name in _READERS and method is not None
    )


_WRITING_FUNCTIONS = _writing_functions()


class _NumpyParts:
    """What `_a_writer` reads off numpy, once numpy is imported: the read-only
    methods with ``ndarray``'s, the scalar types, and the functions that
    write their first argument (``np.copyto``, ``np.put``, ``np.putmask``,
    ``np.place``), by id."""

    __slots__ = ("first_argument_writers", "read_only", "scalar", "void", "writer_kinds")

    def __init__(self, np: Any = None) -> None:
        self.scalar = self.void = None
        self.first_argument_writers: dict[int, Any] = {}
        #: Their types but a Python function's, which the walk reads anyway.
        self.writer_kinds: frozenset[type] = frozenset()
        self.read_only = _read_only_methods()
        if np is None:
            return
        ndarray, scalar, void = (vars(np).get(name) for name in ("ndarray", "generic", "void"))
        if isinstance(ndarray, type):
            # Not ``__getitem__``: a slice is a view of the array, which a
            # stored copy is not.
            self.read_only = self.read_only | frozenset(
                method
                for name, method in vars(ndarray).items()
                if name in _READERS and name != "__getitem__" and method is not None
            )
        if isinstance(scalar, type) and isinstance(void, type):
            self.scalar, self.void = scalar, void
        writers = (vars(np).get(name) for name in ("copyto", "put", "putmask", "place"))
        self.first_argument_writers = {id(fn): fn for fn in writers if fn is not None}
        self.writer_kinds = frozenset(map(type, self.first_argument_writers.values())) - {_types.FunctionType}


_NO_NUMPY = _NumpyParts()
_NUMPY: list[_NumpyParts] = []


def _numpy_parts() -> _NumpyParts:
    if _NUMPY:
        return _NUMPY[0]
    np = sys.modules.get("numpy")
    if np is None or "copyto" not in vars(np):  # not imported, or still importing
        return _NO_NUMPY
    _NUMPY.append(_NumpyParts(np))
    return _NUMPY[0]


def holds_a_stream(fn) -> bool:
    """Whether a function holds a random generator or an iterator, however
    deeply, in its closure, its defaults (``def h(it=it)``,
    ``g=np.random.default_rng(0)``) or its attributes: calling it draws
    from it whatever method it calls (``g.normal()``), so the function
    changes what it holds. Stored, a hit handed back the function the last
    run made, its generator moved on by every draw since: after a restart
    ``x = h()`` gave the second number, not the first. Looked for in tuples,
    lists, sets and dicts (``st = {'it': iter(...)}``), in an object of the
    user's (``self.it``), and in another function's closure (a helper ``g``
    that holds it). A builtin that may change what it is bound to or
    handed (`_a_writer`), held anywhere the walk reaches (``pl =
    dq.popleft``, ``note = calls.append`` in a helper's closure, ``hooks =
    {'n': d.__setitem__}``, ``functools.partial(setattr, r, 'v')``), is
    taken as one: what calling it changes, the text that calls it does not
    show, and a hit skipped the change that a run after a restart makes.

    Told by type, read off the class (`_stream_type`): no ``__iter__`` of
    the user's runs. Read a level at a time, each level's objects in one
    ``gc.get_referents`` call and told apart by type: a closure over 100,000
    records took a quarter of a second object by object, ten times the call
    it guarded. Numbers, text and dates are passed over uncounted: a lookup
    table of millions of them is not a holder. Past `_STREAM_HOLDERS_AT`
    functions and classes, or `_STREAM_ITEMS_AT` other objects, not known:
    taken as holding one."""
    if type(fn) is not _types.FunctionType:
        return False
    parts = held_by(fn)
    if not parts or _EXACT_ATOMS.issuperset(map(type, parts)):
        return False
    if any(map(_a_writer, parts)):
        return True
    from cash import value_watch

    # The shell (``get_ipython = lambda: shell``) holds the whole session:
    # the kernel's own, never the function's stream, and past the bounds.
    walk = _StreamWalk(fn, value_watch.shells())
    for part in parts:
        kind = type(part)
        if kind in _EXACT_ATOMS:
            continue
        if kind in _EXACT_CONTAINERS and value_watch.WATCHING:
            # What a lookup table or a list of records holds is read once:
            # while the watchers prove it unchanged since (no item, key or
            # attribute of it set), it holds no stream still.
            # Walked with a seen set of its own: a function another part
            # met first is met here too, so the verdict kept is this
            # part's alone.
            # A kept `_HoldersMet` holds of the part only with its holders
            # read again: ``CASH_CWATCH_VERIFY`` compares what it answers
            # then (`_same_answer`), not the walk that went into them.
            # Reused is told by identity, not by whether `compute` ran:
            # the check runs it behind a reuse too.
            computed: list[Any] = []
            found = value_watch.digest(
                part,
                lambda value: _noted(computed, walk.part(value, walk.fresh_seen())),
                value_watch.KIND_NO_STREAM,
                _kept_as_clean,
                functools.partial(_same_answer, fn),
            )
            if type(found) is _HoldersMet and all(found is not done for done in computed):
                # The table is as it was; the functions and classes it
                # holds may not be: what they hold is read again.
                found = walk.holders_now(found.holders)
        else:
            found = walk.part(part)
        if found is _HOLDS:
            return True
    return False


#: `_StreamWalk.part`'s answers: a stream found; none, and nothing the
#: watchers cannot see met (`_kept_as_clean`); none, past a function, a
#: method or a class.
_HOLDS, _CLEAN, _UNSEEN = object(), object(), object()


class _HoldersMet:
    """`_StreamWalk.part`'s answer for a part holding no stream, which met
    *holders*: functions, methods and classes, a list of objects of the
    user's reaching their class. The watchers see no attribute set on them,
    so a kept answer reads them again (`_StreamWalk.holders_now`) and the
    rest of the part not. Kept as ``_UNSEEN`` was, every call walked a list
    of 100,000 objects again for their one class."""

    __slots__ = ("holders",)

    def __init__(self, holders: tuple) -> None:
        self.holders = holders

    def __eq__(self, other: object) -> bool:
        return (
            type(other) is _HoldersMet
            and len(other.holders) == len(self.holders)
            and all(a is b for a, b in zip(self.holders, other.holders))
        )

    __hash__ = None  # type: ignore[assignment]


def _kept_as_clean(_value: Any, found: Any) -> bool:
    return found is _CLEAN or type(found) is _HoldersMet


def _noted(computed: list, found: Any) -> Any:
    computed.append(found)
    return found


def _same_answer(fn: Any, kept: Any, fresh: Any) -> bool:
    """Whether a part's *kept* verdict, its holders read again as
    `holds_a_stream` reads them, finds a stream exactly when a *fresh*
    walk of the whole part does. Not ``kept == fresh``: a stream set on a
    holder since (``helper.it = iter(...)``) is one the watchers never
    see on the part, and the fresh walk, which goes into the holders,
    finds it where the kept verdict leaves it to `holders_now`. Read with a
    walk of its own, so the check adds nothing to the bounds of the
    function's."""
    if type(kept) is _HoldersMet:
        from cash import value_watch

        holds = _StreamWalk(fn, value_watch.shells()).holders_now(kept.holders) is _HOLDS
    else:
        holds = kept is _HOLDS
    return holds == (fresh is _HOLDS)


class _StreamWalk:
    """`holds_a_stream`'s walk, one held part at a time, its bounds and the
    objects it met shared by the parts of one function."""

    __slots__ = ("fn_id", "holders", "items", "kernels", "object_kinds", "seen", "skipped_ids", "ways")

    def __init__(self, fn: Any, skipped: Iterable[Any] = ()) -> None:
        self.kernels = _native.kernels
        # Without the kernels an object is met by its address over the
        # least size of an object (`_new_in`), with them by its address.
        shift = 0 if self.kernels is not None else _ID_SHIFT
        self.fn_id = id(fn) >> shift
        #: Objects never walked (the shell), met as the function is.
        self.skipped_ids = frozenset(id(obj) >> shift for obj in skipped)
        self.seen: set[int] = self.fresh_seen()
        self.ways: dict[type, Any] = {}
        self.object_kinds: set[type] = set()
        self.holders = self.items = 0

    def fresh_seen(self) -> set[int]:
        """A set of the objects met: the function and the skipped ones."""
        return {self.fn_id, *self.skipped_ids}

    def part(self, part: Any, seen: set[int] | None = None) -> Any:
        """``_HOLDS``, ``_CLEAN``, ``_HoldersMet`` or ``_UNSEEN`` for *part*
        and what it holds. ``_HoldersMet`` once a function, a method or a
        class was met, with them: the watchers see neither a closure cell
        set nor an attribute set on a function or a class (``X.it =
        iter(...)``). ``_UNSEEN`` once a random generator held elsewhere
        was met. *seen*: the objects met already, the function's shared set
        if not given."""
        kernels = self.kernels
        ways = self.ways
        if seen is None:
            seen = self.seen
        children = [part]
        types: list[type] = []
        clean = True
        holders: list[Any] = []
        while children:
            if kernels is not None:
                kinds = kernels.type_set(children)
            else:
                types = list(map(type, children))
                kinds = set(types)
            for kind in kinds - ways.keys():
                ways[kind] = _way_in(kind)
            # Each level, not only where a type is first met: *ways* outlives
            # this part, and a walk that found a stream and went on (the
            # self-check's walk behind a kept verdict) has its type in it.
            if any(ways[kind] is _STREAM for kind in kinds):
                return _HOLDS
            if any(ways[kind] is _RNG for kind in kinds):
                clean = False
                if any(_rng_of_its_own(item) for item in children if ways[type(item)] is _RNG):
                    return _HOLDS
            skipped = {kind for kind in kinds if ways[kind] not in _WALKED}
            next_children: list[Any] = []
            for kind, group in _by_kind(kernels, children, skipped, kinds, types):
                new = kernels.new_in(group, False, seen) if kernels is not None else _new_in(group, seen)
                if not new:
                    continue
                self.items += len(new)
                way = ways[kind]
                if way is _HELD:  # a function, a method or a class: `held_by`
                    self.holders += len(new)
                    holders.extend(new)
                    if any(map(_a_writer, new)):
                        return _HOLDS  # ``counter.update``, ``np.copyto``
                    for item in new:
                        held = held_by(item)
                        if held:
                            next_children.extend(held)
                        elif held is None and kind is not _types.FunctionType and _users_type(item):
                            # A class of the user's its module names, which
                            # `held_by` leaves to the live class: a writer
                            # on it (``class H: hooks = {'n': calls.append}``)
                            # changes its object all the same.
                            next_children.extend(_named_class_members(item))
                elif way is _BUILTIN:
                    # ``calls.append``, ``setattr`` in a ``partial``: a call
                    # changes what it is bound to or handed (`_a_writer`).
                    if any(map(_a_writer, new)):
                        return _HOLDS
                elif way is _OBJECT:
                    if issubclass(kind, functools.partial) and any(map(_partial_writes, new)):
                        return _HOLDS  # ``partial(np.add, a, 1, out=a)``
                    # A user's object, a namespace, a ``partial``: what it
                    # holds (its ``__dict__``, its slots, its class), read
                    # without asking it.
                    self.object_kinds.add(kind)
                    next_children.extend(get_referents(*new))
                elif not (
                    kernels is not None
                    and kind in _EXACT_CONTAINERS
                    and (kernels.dict_children if way is _DICT else kernels.seq_children)(
                        new, _EXACT_ATOMS, next_children
                    )
                    is None
                ):
                    if way is _DICT:
                        items = itertools.chain(
                            itertools.chain.from_iterable(map(dict.keys, new)),
                            itertools.chain.from_iterable(map(dict.values, new)),
                        )
                    else:
                        items = itertools.chain.from_iterable(new)
                    items = list(items)
                    # Told apart at C speed: 100,000 records are hundreds of
                    # thousands of items, a Python test each most of a hit.
                    next_children.extend(
                        itertools.compress(items, map(operator.not_, map(_EXACT_ATOMS.__contains__, map(type, items))))
                    )
                if self.holders + len(self.object_kinds) > _STREAM_HOLDERS_AT or self.items > _STREAM_ITEMS_AT:
                    return _HOLDS
            children = next_children
        if not clean:
            return _UNSEEN
        return _HoldersMet(tuple(holders)) if holders else _CLEAN

    def holders_now(self, holders: tuple) -> Any:
        """``_HOLDS`` when one of *holders*, met in a part kept as holding no
        stream, holds one now."""
        seen = self.fresh_seen()
        for holder in holders:
            if self.part(holder, seen) is _HOLDS:
                return _HOLDS
        return _CLEAN


def _by_kind(
    kernels: Any, children: list, skipped: set[type], kinds: set[type], types: list[type]
) -> list[tuple[type, list]]:
    """*children* but those of a *skipped* type, by exact type; *kinds* are
    their types, *types* the type of each without the kernels."""
    groups = kernels.split_level(children, skipped, set()) if kernels is not None else NotImplemented
    if groups is not NotImplemented:
        return groups
    if len(kinds) == 1:
        # One type: the level as it is, with no pass over it.
        (kind,) = kinds
        return [] if kind in skipped else [(kind, children)]
    # A pass at C speed per type, not a Python step per child: the types of
    # a level are a few. In the order they are first met, as before.
    return [
        (kind, list(itertools.compress(children, map(operator.is_, types, itertools.repeat(kind)))))
        for kind in dict.fromkeys(types)
        if kind not in skipped
    ]


def _new_in(group: list, seen: set[int]) -> list:
    """Each of *group* once, none in *seen*, which this adds them to. An
    object is met by its address over the least size of an object (16
    bytes): no two objects share it, and a set of addresses, all multiples
    of 16, took three times as long to fill."""
    if group and type(group[0]) in _BY_IDENTITY:
        # Classes and functions, hashed by identity: a list of 100,000
        # objects meets their one class 100,000 times, told apart here
        # without an id made for each.
        group = list(dict.fromkeys(group))
    ids = list(map(operator.rshift, map(id, group), itertools.repeat(_ID_SHIFT)))
    if seen.isdisjoint(ids):
        before = len(seen)
        seen.update(ids)
        if len(seen) - before == len(ids):
            return group
        # None met before, some twice in *group*.
        return list(dict(zip(ids, group)).values())
    found = dict(zip(ids, group))
    for key in seen & found.keys():
        del found[key]
    seen.update(found)
    return list(found.values())


#: An object's address over the least size of an object, as a shift: two
#: objects alive at once never share it.
_ID_SHIFT = object.__basicsize__.bit_length() - 1
#: Types whose objects hash by identity, whatever they hold: their groups
#: are told apart by the objects themselves.
_BY_IDENTITY = frozenset((type, _types.FunctionType))


#: How many functions and classes `holds_a_stream` looks into.
_STREAM_HOLDERS_AT = 10_000
#: How many objects other than numbers, text and dates `holds_a_stream` reads.
_STREAM_ITEMS_AT = 2_000_000
_RNG, _STREAM, _NOTHING, _OBJECT, _SEQUENCE, _DICT, _HELD, _BUILTIN = (object() for _ in range(8))
_WALKED = frozenset((_OBJECT, _SEQUENCE, _DICT, _HELD, _BUILTIN))


def _way_in(kind: type) -> Any:
    """How `holds_a_stream` reads an object of *kind*: ``_RNG`` or
    ``_STREAM`` (`_stream_type`), item by item (``_SEQUENCE``, ``_DICT``),
    by what it holds (``_OBJECT``, ``_HELD``: `held_by`), as a builtin
    that may write (``_BUILTIN``: `_a_writer`), or not at all."""
    if kind in _EXACT_ATOMS:
        return _NOTHING
    if kind in _BUILTIN_CALLABLES or kind is _METHODCALLER or kind in _numpy_parts().writer_kinds:
        return _BUILTIN
    # Asked once per kind per walk, not kept: a class given ``__next__``
    # later is a stream from then on.
    found = _stream_type(kind)
    if found is not _NOTHING:
        return found
    if kind in (tuple, list, set, frozenset):
        return _SEQUENCE
    if kind is dict:
        return _DICT
    if issubclass(kind, dict) and not _users_type(kind):
        # A library's dict (``OrderedDict``, ``defaultdict``): its items,
        # read through ``dict``'s own methods.
        return _DICT
    if kind is _types.FunctionType or kind is _types.MethodType or issubclass(kind, type):
        return _HELD
    if issubclass(kind, (*_MEMBER_HOLDERS, *_PLAIN_HOLDERS)) or _users_type(kind):
        return _OBJECT
    return _NOTHING


def _stream_type(kind: type) -> Any:
    """``_RNG`` for a random generator's type, ``_STREAM`` for a stream's
    (an iterator, a generator, a queue: reading it moves it), ``_NOTHING``
    otherwise. Read off the class: a class with ``__iter__`` and
    ``__next__`` is taken as an iterator without asking its ``__iter__``
    whether it hands back itself, which ran the user's code at every
    object of the walk."""
    from cash.notebook.consumables import GENERATOR_TYPES, QUEUE_TYPES

    if issubclass(kind, type):
        return _NOTHING  # a class: its members are looked into, not its iteration
    if issubclass(kind, random.Random) or _numpy_rng_type(kind):
        return _RNG
    if issubclass(kind, (*GENERATOR_TYPES, *QUEUE_TYPES)):
        return _STREAM
    mro = _CLASS_MRO(kind)
    if any("__next__" in _CLASS_DICT(c) for c in mro) and any("__iter__" in _CLASS_DICT(c) for c in mro):
        return _STREAM
    return _NOTHING


def _numpy_rng_type(kind: type) -> bool:
    np_random = sys.modules.get("numpy.random")
    if np_random is None:
        return False
    rng_types = tuple(
        t for t in (np_random.__dict__.get(n) for n in ("Generator", "RandomState")) if isinstance(t, type)
    )
    return issubclass(kind, rng_types)


def _rng_of_its_own(item) -> bool:
    """A random generator that is not the module's own (``random``'s, or
    ``np.random``'s): those the module state replays."""
    if item is random.__dict__.get("_inst"):
        return False
    mtrand = sys.modules.get("numpy.random.mtrand")
    return mtrand is None or item is not mtrand.__dict__.get("_rand")


def _draws_on_its_closure(fn, cells: Mapping[str, _types.CellType]) -> bool:
    """Whether a cell of *fn* holds an iterator, generator or stream, or
    *fn* changes a cell in a way the shared reader leaves out (``next(c)``,
    ``heapq.heappush(h, x)``), or its text cannot be read and a cell holds
    more than a plain value. ``lambda: next(c)`` over ``c =
    itertools.count()`` changes nothing the shared reader names, and a hit
    handed back the closure the last run had drawn on."""
    from .consumables import is_stream
    from .statement.unseen_writes import own_writes

    held = {}
    for name, cell in cells.items():
        try:
            held[name] = cell.cell_contents
        except ValueError:  # an empty cell
            continue
    if any(is_stream(value) for value in held.values()):
        return True
    # A number, a text or a tuple of them: nothing in it a call can change,
    # whatever the text does with it (``next(held)`` over ``(1, 2)`` raises).
    held = {name: value for name, value in held.items() if not _plain_value(value)}
    writes: set[str] = set()
    for layer in wrapper_layers(fn):
        code = attribute_or(layer, "__code__", None)
        if isinstance(code, _types.CodeType):
            writes |= own_writes(code)
    if "?" in writes:
        return any(not callable(value) for value in held.values())
    return any(name in held for name in writes)


def _plain_value(value) -> bool:
    """A number, a text or a date, or a tuple or frozenset of them."""
    kind = type(value)
    if kind in _EXACT_ATOMS:
        return True
    return kind in (tuple, frozenset) and len(value) <= 1000 and all(_plain_value(item) for item in value)


#: Values with nothing inside them to look at: skipped without a call.
_ATOMS = (int, float, complex, str, bytes, bool, type(None))

#: The same, by exact type, plus dates: one set lookup instead of a scan of `_ATOMS`.
_EXACT_ATOMS = frozenset({*_ATOMS, _dt.datetime, _dt.date, _dt.time, _dt.timedelta})

#: ``functools.cache`` / ``lru_cache``'s wrapper: a memo that fills as it is called.
#: A type where the C ``_functools`` is there; otherwise a function, and unused.
_MEMO_WRAPPER = functools.__dict__.get("_lru_cache_wrapper")
if not isinstance(_MEMO_WRAPPER, type):
    _MEMO_WRAPPER = None

#: How many functions, partials, methods, objects and classes the walk looks
#: into. Past it, what the rest holds is not known: the value is taken as
#: holding state, and not served (one rerun), rather than served unchecked.
_HOLDERS_LOOKED_INTO = 100_000
#: How many values the walk takes in all, plain records included: past it,
#: as past `_HOLDERS_LOOKED_INTO`, not known. A million records took 2.7 s
#: to the end; this many take about a second.
_STEPS_AT = 300_000

#: ``type -> whether it is a class of the user's`` (its module is user code).
#: Weak: a class a call made is not kept alive, nor the memo on it.
_USERS_TYPES: weakref.WeakKeyDictionary[type, bool] = _weak.WeakKeyDictionary()

#: Read through ``type``'s own descriptors: a metaclass's
#: ``__getattribute__`` is not asked.
_CLASS_DICT = type.__dict__["__dict__"].__get__
_CLASS_MRO = type.__dict__["__mro__"].__get__
_CLASS_MODULE = type.__dict__["__module__"].__get__
_CLASS_NAME = type.__dict__["__name__"].__get__

#: Plain attribute bags and containers of the library, read like the user's
#: objects: what they hold is what was put in them.
_PLAIN_HOLDERS = (
    _types.SimpleNamespace,
    argparse.Namespace,
    collections.deque,
    collections.UserDict,
    collections.UserList,
    collections.ChainMap,
)

#: What a class body holds a function in: read for what it holds.
_MEMBER_HOLDERS = (
    functools.partial,
    classmethod,
    staticmethod,
    property,
    functools.partialmethod,
    functools.cached_property,
)

#: The containers read item by item; a user's subclass of one is read as the
#: user's object (`held_by`), without asking it for its items.
_CONTAINERS = (tuple, list, set, frozenset, dict)
_EXACT_CONTAINERS = frozenset(_CONTAINERS)


def _repr_guards() -> frozenset[_types.CodeType]:
    """The code of the standard library's guard against a ``__repr__``
    calling itself (``reprlib.recursive_repr``, and dataclasses' own copy
    of it before 3.13): a closure over a set it adds to and takes from on
    each call, which leaves nothing behind once the call returns."""

    def plain(self):
        return ""

    guards = {reprlib.recursive_repr()(plain).__code__}
    own = dataclasses.__dict__.get("_recursive_repr")
    if callable(own):
        guards.add(own(plain).__code__)
    return frozenset(guards)


_REPR_GUARDS = _repr_guards()
#: By id, the codes kept alive above: a code object hashes its whole body.
_REPR_GUARD_IDS = frozenset(map(id, _REPR_GUARDS))


def _plain_record(attrs: dict, atoms: frozenset) -> bool:
    """Does an object's *attrs* hold only plain values, or lists and tuples
    of them: nothing inside to look at?"""
    for v in attrs.values():
        t = type(v)
        if t in atoms:
            continue
        if (t is list or t is tuple) and atoms.issuperset(map(type, v)):
            continue
        return False
    return True


#: How the walk reads a type (`_reading`): skipped, item by item, by its
#: referents, or one at a time (functions, methods, classes, memos).
_SKIP, _ITEMS, _REFERENTS, _ONE = range(4)


def _reading(kind: type) -> int:
    if kind in _EXACT_ATOMS or issubclass(kind, _ATOMS):
        return _SKIP
    if kind in _EXACT_CONTAINERS:
        return _ITEMS
    if kind is _types.FunctionType or kind is _types.MethodType or issubclass(kind, type):
        return _ONE
    if _MEMO_WRAPPER is not None and issubclass(kind, _MEMO_WRAPPER):
        return _ONE
    users = _users_type(kind)
    if issubclass(kind, _CONTAINERS) and not users:
        return _ITEMS
    if users or issubclass(kind, (*_MEMBER_HOLDERS, *_PLAIN_HOLDERS)):
        return _REFERENTS
    return _SKIP  # a library object: not looked into


class TooMuchToLookThrough(Exception):
    """`holds_a_closure_with_state` looked into `_HOLDERS_LOOKED_INTO`
    objects, or took `_STEPS_AT` values, and found more: what the rest
    holds is not known."""


def _plain_part(part: Any, ptype: type, atoms: frozenset) -> bool:
    """Is *part*, something a holder holds, a plain value or a list or
    tuple of them: nothing inside to look at? A record's attribute dict
    of them is too (`_plain_record`). On 3.12+ an instance hands over its
    attributes themselves, not a dict, until something asks for its
    ``__dict__``."""
    if ptype is list or ptype is tuple:
        return atoms.issuperset(map(type, part))
    return ptype is dict and _plain_record(part, atoms)


class _FlatRecords:
    """Which records of a walk hold only plain values (`record`).

    Plain is *leaves*: the atoms, and the types the walk does not look into
    (`_SKIP`: a numpy scalar, a ``Decimal``), added to as they are met. A
    record of them held by a record (a ``Point`` in a ``Segment``, an Enum
    member) is plain too: its class goes in *nested*, to be looked at once
    for its memos. *flat* holds the ids of the records so held, alive
    inside the value walked: an Enum member every row holds is judged once.
    """

    __slots__ = ("flat", "leaves", "nested", "readings")

    def __init__(self, atoms: frozenset, readings: dict[type, int]) -> None:
        self.leaves = set(atoms)
        self.readings = readings
        self.nested: set[type] = set()
        self.flat: set[int] = set()

    def record(self, item: Any, kind: type, top: bool = True) -> bool:
        """Does *item*, an object of *kind*, hold only plain values (its
        class aside): its attributes, or lists and tuples of them, or an
        attribute dict of them?"""
        leaves = self.leaves
        for part in get_referents(item):
            ptype = type(part)
            if ptype in leaves or part is kind:
                continue
            if ptype is list or ptype is tuple:
                if leaves.issuperset(map(type, part)):
                    continue
                return False
            if ptype is dict:
                for v in part.values():
                    if type(v) not in leaves and not self._part(v, kind, top):
                        return False
            elif not self._part(part, kind, top):
                return False
        return True

    def _part(self, part: Any, kind: type, top: bool) -> bool:
        ptype = type(part)
        if part is kind or id(part) in self.flat:
            return True
        if ptype is list or ptype is tuple:
            return self.leaves.issuperset(map(type, part))
        reading = self.readings.get(ptype)
        if reading is None:
            reading = self.readings[ptype] = _reading(ptype)
        if reading == _SKIP:
            self.leaves.add(ptype)
            return True
        if reading == _REFERENTS and top and self.record(part, ptype, top=False):
            self.nested.add(ptype)
            self.flat.add(id(part))
            return True
        return False


def _memos_on(cls: type) -> list[tuple[str, Any, Any, bool]]:
    """``(name, memo, its wrapped function, reachable by name)`` for each
    ``functools.cache`` memo a class body member holds: itself, or inside
    a ``staticmethod`` or ``classmethod`` (reachable by its name), or a
    ``property`` or ``partialmethod`` (not). Read through ``type``'s
    descriptors and the wrappers' own slots, and kept per class while the
    members it holds are the same objects."""
    members = _CLASS_DICT(cls)
    stamp = tuple(map(id, members.values()))
    try:
        known = _CLASS_MEMOS.get(cls)
    except TypeError:  # not weakly referable
        known = None
    if known is not None and known[0] == stamp:
        names = known[1]
    else:
        names = tuple(name for name, value in members.items() if _memo_member(value) is not None)
        with contextlib.suppress(TypeError):
            _CLASS_MEMOS[cls] = (stamp, names)
    return [(name, *_memo_member(members[name])) for name in names]  # type: ignore[misc]


def _memo_member(value: Any) -> tuple[Any, Any, bool] | None:
    """``(memo, its wrapped function, reachable by name)`` for a class body
    member that holds a ``functools.cache`` memo (`_memos_on`), else None."""
    kind = type(value)
    named = True
    if kind is staticmethod or kind is classmethod:
        value = value.__func__
    elif kind is property:
        value, named = value.fget, False
    elif kind is functools.partialmethod:
        value, named = value.func, False
    if _MEMO_WRAPPER is not None and type(value) is _MEMO_WRAPPER:
        return value, value.__dict__.get("__wrapped__"), named
    return None


#: ``class -> (the ids of its members, the names of those holding a memo)``.
#: Names, not the memos: a memo's function holds its globals, the class in
#: them, and a weak key its own value refers to never goes.
_CLASS_MEMOS: weakref.WeakKeyDictionary[type, tuple[tuple[int, ...], tuple[str, ...]]] = _weak.WeakKeyDictionary()


def _named_class_memo_changed(
    cls: type, ran: Any, memos: list[dict] | None = None, before: Mapping[int, int] | None = None
) -> bool:
    """Is a memo on a class its module names (*cls* or a base of the
    user's) one a served result cannot stand for? Served, the next run
    finds the class's memo as the first run left it, where plain Python
    makes it again or fills it. Counted:

    - a memo whose function is not the class body's own: it was set on it
      from outside (``Holder.memo = staticmethod(cache(f))``);
    - one holding answers whose function ran in the call (*ran*, the codes
      its trace recorded): the call filled it, and a served entry would
      replay what that run printed where a run that finds it filled
      prints nothing;
    - one holding answers, with no trace, that *memos* has no record of
      and whose miss count moved since *before* (``id(memo) -> misses``
      before the call, `helper_memos.misses_before`), or that *before*
      did not know: the call may have filled it;
    - one holding answers, without *memos*: an earlier fill cannot be told
      from this call's.

    Otherwise a memo holding answers is recorded in *memos*
    (`helper_memos.class_memo_record`): the entry is served only while it
    holds them all again, so after a restart, with the memo empty, the
    call runs and fills it."""
    for base in _CLASS_MRO(cls):
        if not (_users_type(base) and _named(base)):
            continue
        prefix = type.__dict__["__qualname__"].__get__(base) + "."
        for name, memo, wrapped, named in _memos_on(base):
            if type(wrapped) is not _types.FunctionType or not wrapped.__qualname__.startswith(prefix):
                return True
            if not memo.cache_info().currsize:
                continue
            if memos is None or (ran is not None and wrapped.__code__ in ran):
                return True
            from cash.notebook import helper_memos

            record = helper_memos.class_memo_record(base, name, memo) if named else None
            if record is None:
                return True
            if any(known.get("where") == record["where"] for known in memos):
                continue  # read, and recorded, by `helper_memos.used`
            if ran is None and (before or {}).get(id(memo)) != memo.cache_info().misses:
                return True
            memos.append(record)
    return False


def _named(kind: type) -> bool:
    """Is *kind* the class its module holds under its name: a pickle or a
    copy of an instance comes back with this very class, so a memo on it is
    the one the next run uses as plain Python would, not one the result
    carries? A class a call made (``<locals>`` in its name) is not."""
    try:
        name = _CLASS_NAME(kind)
        qualname = type.__dict__["__qualname__"].__get__(kind)
        found: Any = sys.modules.get(_CLASS_MODULE(kind))
        if found is None or "<locals>" in qualname:
            return False
        for part in qualname.split("."):
            if issubclass(type(found), type):
                found = _CLASS_DICT(found).get(part)
            elif type(found) is _ModuleType:
                found = found.__dict__.get(part)
            else:
                return False
        return found is kind and bool(name)
    except Exception:  # noqa: BLE001 - not known to be named: looked into
        return False


_TYPE_FLAGS = type.__dict__["__flags__"].__get__
_HEAP_TYPE = 1 << 9  # Py_TPFLAGS_HEAPTYPE: made by a class statement or `type()`


def _users_type(kind: type) -> bool:
    try:
        known = _USERS_TYPES.get(kind)
    except TypeError:  # not weakly referable
        known = None
    if known is None:
        try:
            # A class made in a notebook cell: `__main__`, which under a
            # test runner is the runner's own module; or made by `exec` in a
            # namespace with no `__name__`, which names it `builtins`. Not
            # one of the interpreter's own types that ``builtins`` does not
            # name (``module``, ``function``): looked into, every statement
            # with an ``import`` was not stored, numpy's memos counted as its.
            module = _CLASS_MODULE(kind)
            known = (
                module in MAIN_MODULE_NAMES
                or (
                    module == "builtins"
                    and _TYPE_FLAGS(kind) & _HEAP_TYPE
                    and builtins.__dict__.get(_CLASS_NAME(kind)) is not kind
                )
                or (isinstance(module, str) and is_user_code_module(sys.modules.get(module)))
            )
        except Exception:  # noqa: BLE001 - not known to be the user's: not looked into
            known = False
        with contextlib.suppress(TypeError):
            _USERS_TYPES[kind] = known
    return known


def held_by(item) -> list | None:
    """What a holder that is not a container keeps a function or a memo in:
    a function's closure, defaults and attributes, a ``partial``'s function
    and arguments, a bound method's function and object, what a
    ``SimpleNamespace``, an ``argparse.Namespace``, a ``deque`` or a user's
    object holds (its class included), and the members of a user's class
    and of its user's bases. None for anything else: a library object is
    not looked into. Read without asking the object (``gc.get_referents``,
    ``type``'s own descriptors): an object's ``__getattr__``, a ``__dict__``
    property or a metaclass runs no code here."""
    kind = type(item)
    if kind is _types.FunctionType:
        parts = [cell.cell_contents for cell in item.__closure__ or () if _filled(cell)]
        parts.extend(item.__defaults__ or ())
        parts.extend((item.__kwdefaults__ or {}).values())
        return parts + list(item.__dict__.values())
    if kind is _types.MethodType:
        return [item.__func__, item.__self__]
    if issubclass(kind, type):
        # A class its module names: what is on it is the live class's, which
        # the next run uses in plain Python too (a module-level dataclass, a
        # class with a ``functools.cache`` method).
        if not _users_type(item) or _named(item):
            return None
        return [
            value
            for base in _CLASS_MRO(item)
            if _users_type(base) and not _named(base)
            for value in _CLASS_DICT(base).values()
        ]
    if issubclass(kind, (*_MEMBER_HOLDERS, *_PLAIN_HOLDERS)) or _users_type(kind):
        # A user's list or dict subclass included: its items and its own
        # attributes, without asking it (``__iter__``, ``values``).
        return get_referents(item)
    return None


def _filled(cell) -> bool:
    try:
        cell.cell_contents  # an empty cell raises
    except ValueError:
        return False
    return True


def holds_a_closure_with_state(
    value, ran: Any = None, memos: list[dict] | None = None, before: Mapping[int, int] | None = None
) -> bool:
    """Whether *value* is, or holds however deeply nested, a function that
    changes what its closure holds when called (a counter or a log a factory
    returned), or a ``functools.cache`` memo. Looked for in tuples, lists,
    sets and dicts, and in what a function, a ``partial``, a bound method, a
    ``SimpleNamespace``, a user's object or a user's class holds
    (`held_by`); a library object is not looked into.

    Such a value cannot be served from the cache. The store keeps a function
    by reference, so a hit hands back the closure the last run made, with
    everything it has counted or collected since: ``counter =
    make_counter(0)`` run again gave a counter that went on from 2. A
    ``functools.cache`` memo is one too: ``functools.cache(g)`` stored, then
    filled later in the statement, came back already filled after a restart,
    and ``g`` did not run (or print) where plain Python ran it; held on an
    object (``SimpleNamespace(f=cache(g))``), in a wrapper's closure or in a
    ``partial``, a deep copy of the result still holds the same memo, as a
    function or a class copies as itself. Only two
    levels of containers were looked into, so ``{"on": {"click":
    [counter]}}`` was served; a seen set now ends a container that holds
    itself.

    A class its module names is looked into for its memos only: a copy of
    the result comes back with that very class, whose memo the next run
    uses in plain Python too (a dataclass, a class with a
    ``functools.cache`` method), unless the call put the memo there or
    filled it; one it only read is recorded in *memos* (what
    `helper_memos.used` recorded, added to) for the entry to be served only
    while the memo holds its answers again (`_named_class_memo_changed`;
    *ran* is the code the call's trace recorded, None without one, and
    *before* the memos' miss counts before it). A class
    a call made is looked into
    whole. The standard library's guard on a dataclass's ``__repr__`` keeps
    no state between calls. Past `_HOLDERS_LOOKED_INTO` objects with
    something inside to look at, or `_STEPS_AT` values in all, it raises
    `TooMuchToLookThrough`: not known, so not served.
    """
    if _plain_data.is_tree(value):
        # JSON-like data holds no function: answered a level at a time at C
        # speed, where the walk below takes a Python step per container --
        # seconds for a million parsed records.
        return False
    stack = [value]
    seen: set[int] = set()
    looked_into = 0
    # NumPy's scalars and pandas' times too (`library_exact_values`): a
    # list of a million ``np.float64`` or ``Timedelta`` (``list(series)``)
    # holds no function, and was pushed a value at a time, past `_STEPS_AT`.
    extra = library_exact_values()
    atoms = _EXACT_ATOMS if extra <= _EXACT_ATOMS else _EXACT_ATOMS | extra
    # How each type is read, for this walk: thousands of records share one.
    readings: dict[type, int] = {}
    record_kinds: set[type] = set()  # classes of flat records, pushed once
    flat_records = _FlatRecords(atoms, readings)
    nested = flat_records.nested
    steps = 0
    while stack:
        item = stack.pop()
        steps += 1
        if steps > _STEPS_AT:
            raise TooMuchToLookThrough
        # By type, not `isinstance`: that asks an object for its
        # `__class__`, which may be the user's code.
        kind = type(item)
        reading = readings.get(kind)
        if reading is None:
            reading = readings[kind] = _reading(kind)
        if reading == _SKIP:
            continue
        if reading == _ONE:
            if kind is _types.FunctionType:
                if (
                    item.__closure__ is None
                    and item.__defaults__ is None
                    and not item.__kwdefaults__
                    and not item.__dict__
                ):
                    continue  # holds nothing of its own: most functions
                if id(item.__code__) in _REPR_GUARD_IDS:
                    continue  # a dataclass's ``__repr__``: its set is empty between calls
                if changes_its_closure(item):
                    return True
            elif _MEMO_WRAPPER is not None and issubclass(kind, _MEMO_WRAPPER):
                return True
        if reading != _ITEMS:
            if id(item) in seen:
                continue
            seen.add(id(item))  # a class each record holds is looked at once
            if reading == _ONE and issubclass(kind, type) and _users_type(item):
                # Its bases its module names, and itself when it is one:
                # their memos only (`_named_class_memo_changed`).
                if _named_class_memo_changed(item, ran, memos, before):
                    return True
                if _named(item):
                    continue
            held = get_referents(item) if reading == _REFERENTS else held_by(item)
            if held:
                pushed = False
                for part in held:
                    ptype = type(part)
                    if ptype in atoms or id(part) in seen:
                        continue
                    if _plain_part(part, ptype, atoms):
                        continue  # a record's attributes: nothing inside to look at
                    stack.append(part)
                    pushed = True
                if pushed:
                    # Only an object with something inside to look at counts:
                    # 100,000 records of plain values are looked through.
                    looked_into += 1
                    if looked_into > _HOLDERS_LOOKED_INTO:
                        raise TooMuchToLookThrough
            continue
        if id(item) in seen:
            continue
        if kind is dict:
            children = item.values()
        elif kind in _EXACT_CONTAINERS:
            children = item
        else:
            # A subclass's own ``values()`` or ``__iter__`` may raise:
            # what the builtin type holds.
            children = builtin_items(item)
        # Only atoms, by exact type: asked at C speed, where the loop
        # below took a Python step per item (22 ms for 200,000 ints).
        if atoms.issuperset(map(type, children)):
            continue
        # A container holding only atoms (a million small tuples of a
        # record list) has nothing to look into and is not remembered.
        pushed = False
        for child in children:
            ctype = type(child)
            if ctype in atoms:
                continue
            if ctype is tuple:
                for part in child:
                    if type(part) not in atoms:
                        break
                else:
                    continue
            reading = readings.get(ctype)
            if reading is None:
                reading = readings[ctype] = _reading(ctype)
            if reading == _REFERENTS and (nested.clear() or flat_records.record(child, ctype)):
                # A record of plain values (a dataclass row): looked at here,
                # with no step of its own, so a million rows are not past
                # the bound. Its class, and those of the records it holds,
                # are looked at once, for their memos.
                nested.add(ctype)
                if not record_kinds.issuperset(nested):
                    stack.extend(nested - record_kinds)
                    record_kinds |= nested
                    pushed = True
                continue
            stack.append(child)
            pushed = True
        if pushed:
            seen.add(id(item))  # the containers stay alive inside *value*
    return False


def call_cache_key(
    site: CallSite,
    *,
    ctx: CacheKeyContext,
    arg_digests: list[str],
    loop_vars: dict[str, object],
    loop_var_digests: Mapping[str, str] | None = None,
    global_digests: Mapping[str, str] | None = None,
    by_content: bool = False,
    name_digests: Mapping[str, str] | None = None,
    code_names: frozenset[str] = frozenset(),
) -> str | None:
    """The cache key for one intercepted call, or ``None`` to refuse caching it.

    Built by :func:`compute_cache_key` (the only place a key is assembled) from
    the *call's* source and free names, under the ``"call"`` namespace. The
    callee is one of the free names, so editing it re-keys the call and the
    globals it reaches are folded in; bare-name arguments resolve through the
    lineage ladder, a dict lookup per call. Then, each hashed and
    ``|``-delimited so no two parts can run together:

    * *arg_digests*: a content hash of each argument that is not a bare name,
      one per ``site.computed_arg_positions``. Required: ``compute(next(it))``
      reads an ``it`` whose lineage never moves, so without it every
      iteration would share one entry. A count mismatch returns ``None``;
      the caller then runs the call uncached.
    * *loop_vars*: the enclosing loops' variables, by value, keyed
      ``"{depth}:{name}"`` so a name reused by a nested loop keeps both.
      Values, not the iteration context: they are order-independent and
      stable across runs, so reordering an iterable or re-running only a
      loop's tail keys correctly. Dunder entries (``__iterable_lineage__``,
      which changes for every iteration on a reorder) are filtered out here,
      past the depth prefix. *loop_var_digests* are their precomputed full
      hashes (see :func:`_loop_var_digest`); leaving it out is correct, only
      slower.
    * *global_digests*: the pre-call state of each global the callee writes,
      so a call entered with a different accumulator is not served another's
      end state.
    * ``site.stmt_identity``: the enclosing statement, so two statements
      making the same call (``fetch_next(conn)`` in two cells' loops) keep
      their own entries.

    *by_content* keys the call on what it receives: the names read only in
    computed arguments, and the bare names in *name_digests* (full hashes of
    those arguments), leave the base, and the statement's identity leaves the
    key, so fixing some of a frame's rows re-runs only the calls whose inputs
    changed. Only the caller can say that is safe: :class:`CallUnit` does
    when everything the call reads is plain data or code.

    *code_names* are the names read by the arguments whose value is a
    function (``fu.fit_ets`` in ``backtest(y, fu.fit_ets, cuts)``): under
    content keying they stay in the base, as the callee's names do, and the
    call keeps its spelled source, so a module read is narrowed to the
    functions the call names (``fit_ets`` among them) and an edit to one
    moves the key. A function's pickled bytes are its name, not its code.
    """
    free_names = set(site.free_names)
    source, occurrence = site.source, site.occurrence_index
    if by_content:
        free_names -= site.content_names - code_names
        free_names -= set(name_digests or ()) - code_names
        # The call's shape, not its spelling: the computed arguments' values
        # are in the key. And no occurrence: the same call on the same values
        # twice in a cell is the same result, which is what content keying
        # already asserts across statements.
        if code_names:
            occurrence = 0
        elif attribute_or(site, "content_source", ""):
            source, occurrence = site.content_source, 0
    keyed = compute_cache_key(
        source,
        free_names,
        ctx=ctx,
        occurrence_index=occurrence,
        namespace="call",
    )
    if keyed.matches_nothing:
        # No entry could ever match it: the call runs uncached, as its
        # statement does, and stores nothing.
        return None
    base = keyed.cache_key
    # A collapsed key is a wrong answer; an uncached call is merely slow.
    if len(arg_digests) != len(site.computed_arg_positions):
        return None

    filtered_loop_vars = {name: value for name, value in loop_vars.items() if not _is_dunder_loop_var(name)}

    if not arg_digests and not filtered_loop_vars and not site.stmt_identity and not global_digests and not by_content:
        return base
    # Length-prefixed and `|`-delimited, so two calls cannot collide on a join.
    parts = [f"{len(arg_digests)}"]
    parts.extend(arg_digests)
    resolved_digests: Mapping[str, str] = loop_var_digests or {}
    parts.extend(
        f"{name}={_loop_var_digest(name, value, resolved_digests)}"
        for name, value in sorted(filtered_loop_vars.items())
    )
    # `g:`, `n:`: a global or a name cannot take a loop variable's slot.
    if global_digests:
        parts.extend(f"g:{name}={digest}" for name, digest in sorted(global_digests.items()))
    if by_content:
        parts.extend(f"n:{name}={digest}" for name, digest in sorted((name_digests or {}).items()))
        # Marked, so a key without the statement can never equal one with it.
        parts.append("by=content")
    elif site.stmt_identity:
        # Hashed, so the statement's own text cannot break the delimiting.
        parts.append("stmt=" + hashlib.sha256(site.stmt_identity.encode("utf-8")).hexdigest())
    key = "call:" + hashlib.sha256((base + "|" + "|".join(parts)).encode("utf-8")).hexdigest()
    imported = body_imports_of(base)
    if imported:
        # A hit imports them as the call would (`import_body_modules`).
        remember_body_imports(key, imported)
    return key


#: Values whose content is all there is to them: nothing about them can change
#: while their hash stays put. The test :func:`_keys_by_content` applies to
#: everything a call reads before keying it without its statement.
_PLAIN_ATOMS = (
    int,
    float,
    complex,
    str,
    bytes,
    type(None),
    _decimal.Decimal,
    _fractions.Fraction,
    _dt.date,
    _dt.time,
    _dt.timedelta,
    _pathlib.PurePath,
    range,
)
#: How many values one call may have looked at before the answer is "not
#: plain" -- a long list is keyed the old way rather than walked.
_PLAIN_BUDGET = 10_000
#: Computed arguments are hashed in full under content keying; past this many
#: bytes the hash could cost more than the call saves, so the old key stays.
_CONTENT_KEY_MAX_BYTES = 64 * 1024 * 1024
#: An argument passed by name is hashed per call only up to this size; a
#: bigger one keeps its lineage, a dict lookup.
_NAME_CONTENT_MAX_BYTES = 1024 * 1024


def _is_plain_data(value, budget: list[int]) -> bool:
    """True when *value* is data whose content hash covers all of its state.

    Scalars, strings, dates, paths; numpy arrays and scalars without Python
    objects inside; pandas frames, series and indexes (hashed cell by cell);
    builtin containers of those. Anything else -- a connection, an iterator,
    a model, a user class -- may hold state its key cannot see.
    """
    budget[0] -= 1
    if budget[0] < 0:
        return False
    if not issubclass(type(value), type) and isinstance(value, _PLAIN_ATOMS):
        return True
    np = sys.modules.get("numpy")
    if np is not None:
        if isinstance(value, np.ndarray):
            return not value.dtype.hasobject
        if isinstance(value, np.generic):
            return not isinstance(value, np.object_)
    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(value, (pd.DataFrame, pd.Series, pd.Index)):
        return True
    if type(value) in (list, tuple, set, frozenset):
        return all(_is_plain_data(item, budget) for item in value)
    if type(value) is dict:
        return all(_is_plain_data(k, budget) and _is_plain_data(v, budget) for k, v in value.items())
    return False


#: `_code_names`'s answers, by the code object, held weakly: a code object
#: never changes. Not a bounded memo: a loop calling ``pd.concat`` walks
#: some thousands of pandas functions (`global_names_reached`), and a
#: 1024-entry memo read them all from their bytecode again for each loop.
_CODE_NAMES: weakref.WeakKeyDictionary[_types.CodeType, frozenset[str]] = _weak.WeakKeyDictionary()


def _code_names(code: _types.CodeType) -> frozenset[str]:
    """Global names *code* and the functions nested in it load.

    From the bytecode, not ``co_names``, which holds attribute names too:
    ``os.open`` would read as the global ``open`` -- cash's file-tracking
    wrapper in a notebook.
    """
    try:
        return _CODE_NAMES[code]
    except KeyError:
        pass
    names = set(argvals(code, NAME_LOADS))
    for const in code.co_consts:
        if isinstance(const, _types.CodeType):
            names |= _code_names(const)
    answer = _CODE_NAMES[code] = frozenset(names)
    return answer


def _plain_or_code(value, seen: set[int], budget: list[int]) -> bool:
    if type(value) is _types.FunctionType:
        if attribute_or(value, "_is_file_tracker_patch", False) or attribute_or(value, "_cash_cached", False):
            return True  # cash's own: keyed or tracked by cash itself

        filename = attribute_or(value.__code__, "co_filename", "") or ""
        # A cell's code has a `<cash-...>` / `<ipython-...>` name: the user's.
        if filename and not is_pseudo_filename(filename) and not is_user_path(filename):
            # A library's function is code, as its classes are. Its module
            # state is no more in a lineage key than in a content key, and
            # walking it refused: sklearn's `normalize` is a validating
            # wrapper whose globals hold non-plain state, so `fit_vectors`
            # re-fitted on byte-identical text.
            return True
        return _callee_state_is_plain(value, seen, budget)
    # ``type`` first: a class is one by its real type, and is never asked
    # for a ``__class__`` its metaclass's hook would answer.
    if isinstance(value, (type, _ModuleType, _types.BuiltinFunctionType)):
        return True
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, np.ufunc):
        return True
    return _is_plain_data(value, budget)


def _callee_state_is_plain(fn, seen: set[int], budget: list[int]) -> bool:
    """True when every global, closure cell and default *fn* can reach --
    through the functions it calls too -- is plain data or code."""
    if id(fn) in seen:
        return True
    seen.add(id(fn))
    namespace = attribute_or(fn, "__globals__", None) or {}
    for name in _code_names(fn.__code__):
        if name in namespace and not _plain_or_code(namespace[name], seen, budget):
            return False
    for cell in fn.__closure__ or ():
        try:
            contents = cell.cell_contents
        except ValueError:  # an empty cell: nothing bound yet
            continue
        if not _plain_or_code(contents, seen, budget):
            return False
    defaults = (*(fn.__defaults__ or ()), *(fn.__kwdefaults__ or {}).values())
    return all(_is_plain_data(value, budget) for value in defaults)


def _nbytes(value) -> int:
    """Roughly how many bytes a full content hash of *value* reads."""
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, np.ndarray):
        return int(value.nbytes)
    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(value, (pd.DataFrame, pd.Series)):
        sized = pandas_nbytes(value)
        if sized is not None:
            return int(sized)
        usage = value.memory_usage(index=True, deep=False)
        return int(usage.sum() if has_attribute(usage, "sum") else usage)
    if isinstance(value, (str, bytes)):
        return len(value)
    return 0


def global_names_reached(fn, seen: set[int] | None = None) -> set[str]:
    """Global names *fn* loads, and those of the functions and classes it
    reaches, however deep: a loop variable read seven calls down was not
    seen, so it was left out of the call's key and the call served the
    value from another iteration. *seen* ends cycles."""
    seen = set() if seen is None else seen
    names: set[str] = set()
    pending = [fn]
    while pending:
        current = pending.pop()
        code = attribute_or(current, "__code__", None)
        if code is None or id(current) in seen:
            continue
        seen.add(id(current))
        own = _code_names(code)
        names |= own
        namespace = attribute_or(current, "__globals__", None) or {}
        for name in own:
            value = namespace.get(name)
            if type(value) is _types.FunctionType:
                pending.append(value)
            elif isinstance(value, type) and id(value) not in seen:
                # A class the callee builds or calls into: its methods read globals too.
                seen.add(id(value))
                for member in vars(value).values():
                    member = attribute_or(member, "__func__", member)
                    if type(member) is _types.FunctionType:
                        pending.append(member)
    return names


def _user_global_names_reached(fn) -> set[str]:
    """`global_names_reached` through the user's own code only: a library's
    function reads its library's globals, never a notebook's loop variable,
    and walking a library's classes (``SARIMAX``'s methods, and theirs)
    cost seconds per call."""
    names: set[str] = set()
    seen: set[int] = set()
    pending = [fn]
    while pending:
        current = pending.pop()
        code = attribute_or(current, "__code__", None)
        if code is None or id(current) in seen:
            continue
        seen.add(id(current))
        filename = code.co_filename or ""
        if filename and not is_pseudo_filename(filename) and not is_user_path(filename):
            continue
        own = _code_names(code)
        names |= own
        namespace = attribute_or(current, "__globals__", None) or {}
        for name in own:
            value = namespace.get(name)
            if type(value) is _types.FunctionType:
                pending.append(value)
            elif isinstance(value, type) and id(value) not in seen:
                # A class it builds: its methods are followed as far as they
                # are the user's (the file test above).
                seen.add(id(value))
                pending.extend(
                    member
                    for member in (attribute_or(m, "__func__", m) for m in vars(value).values())
                    if type(member) is _types.FunctionType
                )
    return names


def _loop_vars_the_call_can_read(
    fn,
    site: CallSite,
    loop_vars: Mapping[str, object],
    name_digests: Mapping[str, str] | None,
    handed: list | tuple = (),
) -> dict[str, object]:
    """The enclosing loops' variables a content-keyed call can still read
    without them being in its key.

    A loop variable is in a call's key to close a channel the arguments do not
    cover: hidden state behind a name, or a global the callee reads. Keyed on
    what it receives, a call's arguments are hashed by value, so a loop
    variable passed in (`make_features(cleaned[mid], win)`) is already there,
    and one the call never reads cannot change its result. Kept anyway, it
    made the sweep's keys differ from the same call outside a loop: scoring
    with the chosen window re-fitted all 200 machines the sweep had just fitted.
    Kept: a loop variable the callee, or a function it
    calls, reads as a global; and one named in the call itself but not hashed
    by value (an argument too big to hash per call). Only a variable the
    arguments carry is dropped: one the call does not mention stays, since
    what the callee can reach is followed through functions and classes but
    not every path (a dispatch table, an object's attribute). The functions
    *handed* to the call as arguments run too: what they read counts.
    """
    hashed = set(name_digests or ()) | set(site.content_names)
    reached = None
    kept = {}
    for key, value in loop_vars.items():
        bare = key.split(":", 1)[1] if ":" in key else key
        if bare in hashed:
            if reached is None:
                reached = global_names_reached(fn)
                for other in handed:
                    reached |= _user_global_names_reached(other)
            if bare not in reached:
                continue
        kept[key] = value
    return kept


def _is_code_arg(value, budget: list[int]) -> bool:
    """True when *value*, an argument, is a function whose own state is plain
    (`_plain_or_code`): a fit function handed to a backtest. Only a plain
    function, a builtin or a ufunc; a class, a module or a bound method is
    not taken for code here."""
    if type(value) is _types.FunctionType:
        return _plain_or_code(value, set(), budget)
    if type(value) is _types.BuiltinFunctionType:
        return True
    np = sys.modules.get("numpy")
    return np is not None and isinstance(value, np.ufunc)


def code_arg_positions(site: CallSite, args: tuple, kwargs: dict) -> tuple[int, ...] | None:
    """Positions of the arguments that are functions (see `_is_code_arg`),
    or None when one is not a plain reference to a name
    (``CallSite.arg_names``): its code could not be keyed by name."""
    combined = (*args, *kwargs.values())
    np = sys.modules.get("numpy")
    positions = tuple(
        pos
        for pos, value in enumerate(combined)
        if issubclass(type(value), (_types.FunctionType, _types.BuiltinFunctionType))
        or (np is not None and isinstance(value, np.ufunc))
    )
    if not positions:
        return ()
    names = attribute_or(site, "arg_names", ())
    if len(names) != len(combined) or any(names[pos] is None for pos in positions):
        return None
    return positions


def _keys_by_content(
    fn,
    site: CallSite,
    args: tuple,
    kwargs: dict,
    loop_vars: Mapping[str, object],
    code_positions: tuple[int, ...] = (),
) -> bool:
    """Whether the call may be keyed on what it receives (see
    :func:`call_cache_key`'s *by_content*).

    Only when nothing it reads can change while its key stays put: every
    argument, every loop variable around it, and everything the callee
    reaches is plain data or code, and the arguments to hash in full are
    small enough to be worth it. An argument at one of *code_positions* may
    be a function (`_is_code_arg`): the key holds its code through its names
    (*code_names* of `call_cache_key`).
    """
    combined = (*args, *kwargs.values())
    budget = [_PLAIN_BUDGET]
    if not all(
        _is_code_arg(value, budget) if pos in code_positions else _is_plain_data(value, budget)
        for pos, value in enumerate(combined)
    ):
        return False
    if not all(_is_plain_data(value, budget) for name, value in loop_vars.items() if not _is_dunder_loop_var(name)):
        return False
    computed = sum(_nbytes(combined[pos]) for pos in site.computed_arg_positions if pos < len(combined))
    if computed > _CONTENT_KEY_MAX_BYTES:
        return False
    return _callee_state_is_plain(fn, set(), budget)


def global_digests(fn, names: tuple[str, ...]) -> dict[str, str]:
    """PRE-call content hashes of the globals *fn* writes, for the key.

    ``compute_hash``, every byte, for the same reason
    :func:`_loop_var_digest` documents: this IS the discriminator. Two
    accumulator states that agree at both ends must not key alike, and an
    accumulator is precisely the shape that grows in the middle.

    The cost this admits is real and bounded by how rare the case is: a
    callee that writes a global at all is uncommon, and the hash is over
    the accumulator, not over the arguments.

    A name that cannot be hashed at all is omitted, which makes the key
    LESS discriminating -- so ``call_effects.capture_globals`` independently
    refuses to store any entry whose capture is not sound, and the pair of
    them fails closed.
    """
    globals_dict = attribute_or(fn, "__globals__", None) or {}
    cells = closure_cells(fn)
    digests: dict[str, str] = {}
    for name in names:
        try:
            value = cells[name].cell_contents if name in cells else globals_dict[name]
            digests[name] = compute_hash(value)
        except Exception:  # noqa: BLE001 - a missing digest only widens the key
            logger.debug("call unit: could not digest global %r", name)
    return digests


#: Call sites (with their loop values, see `CallKeys._site_id`) whose key
#: parts are kept for the miss reason; the least recently keyed go first.
_SITE_PARTS_KEPT = 4096


class CallKeys:
    """Builds each intercepted call's key from the live processor state, and
    remembers what each call site was keyed on so a miss can say what moved.

    The providers are read at key time, not captured: one ``CallCache``
    serves every statement, and each brings its own lineage and loop.
    """

    def __init__(
        self,
        ctx_provider: Callable[[], CacheKeyContext],
        loop_vars_provider: Callable[[], dict[str, object]] | None = None,
        loop_var_digests_provider: Callable[[], Mapping[str, str]] | None = None,
    ):
        self._ctx_provider = ctx_provider
        # See `call_cache_key`'s `loop_vars` section. `None` means "no loop
        # context available", which degrades to `{}`: the key a call gets
        # outside any loop.
        self._loop_vars_provider = loop_vars_provider or (lambda: {})
        # See `call_cache_key`'s `loop_var_digests` section and
        # `_loop_var_digest`'s docstring. `None` is always CORRECT (every
        # entry falls through to a fresh `compute_hash`), only slower.
        self._loop_var_digests_provider = loop_var_digests_provider or (lambda: {})
        # Per call SITE: what its key was built from last time, and what moved
        # since -- the badge's answer to "why did this re-run?".
        self._site_parts: dict[tuple, tuple[str, dict]] = {}
        self._site_reason: dict[tuple, str | None] = {}
        # Sites already keyed in THIS statement run. A site called once per
        # loop item keys differently per item BY DESIGN -- that is the loop
        # variable doing its job, not something to explain. Only the first
        # call of each run is compared, against the first call of the last.
        self._keyed_this_run: set = set()

    def context(self) -> CacheKeyContext:
        """The key context of the statement under way."""
        return self._ctx_provider()

    def begin_statement(self) -> None:
        """A new statement run: each site's first call is compared again."""
        self._keyed_this_run.clear()

    def key(
        self, site: CallSite, args: tuple, kwargs: dict, global_digests: Mapping[str, str] | None = None, fn=None
    ) -> str | None:
        """The call's key. With *fn*, keyed on what it receives when
        :func:`_keys_by_content` allows it."""
        if site.has_unpacking and fn is not None:
            return self._build_unpacked_key(site, args, kwargs, fn)
        if site.has_unpacking:
            # `*args`/`**kwargs` unpacking means the call's live arity is not
            # statically known. `site.computed_arg_positions` is a STATIC
            # count (every position, fail-closed -- see
            # `_computed_arg_positions`), which need not match the RUNTIME
            # flattened `(*args, *kwargs.values())` length: `compute(*pair())`
            # has one static position but the pair unpacks to two live
            # arguments, and indexing only position 0 would hash the first
            # element and silently ignore the rest (reproduced as a second, DIFFERENT pair() result being served the
            # first call's cached value). Refuse the whole site rather than
            # mint a key that looks discriminated but isn't; an uncached call
            # is merely slow.
            return None
        try:
            loop_vars = self._current_loop_vars()
            code_positions = code_arg_positions(site, args, kwargs)
            by_content = (
                fn is not None
                and code_positions is not None
                and _keys_by_content(fn, site, args, kwargs, loop_vars, code_positions)
            )
            code_positions = code_positions or ()
            if attribute_or(site, "in_loop_unit", False) and not by_content:
                return None
            arg_digests = self._arg_digests(site, args, kwargs)
            code_names: frozenset[str] = frozenset()
            if by_content and code_positions:
                code_names = frozenset().union(*(site.arg_names[pos] for pos in code_positions))
            name_digests = self._name_digests(site, args, kwargs, code_names) if by_content else None
            if by_content and loop_vars:
                combined = (*args, *kwargs.values())
                loop_vars = _loop_vars_the_call_can_read(
                    fn, site, loop_vars, name_digests, [combined[pos] for pos in code_positions]
                )
            ctx = self._ctx_provider()
            key = call_cache_key(
                site,
                ctx=ctx,
                arg_digests=arg_digests,
                loop_vars=loop_vars,
                loop_var_digests=self._current_loop_var_digests(),
                global_digests=global_digests,
                by_content=by_content,
                name_digests=name_digests,
                code_names=code_names,
            )
            self._note_key_parts(site, key, ctx, arg_digests, global_digests)
            if _shadow.SHADOW is not None and key is not None:
                _shadow.SHADOW.note_call(
                    key,
                    site,
                    (arg_digests, name_digests, global_digests, self._current_loop_var_digests()),
                    by_content=set(name_digests or ()) | (set(site.content_names) if by_content else set()),
                )
            return key
        except Exception:  # noqa: BLE001 - never let keying break the call
            logger.debug("call unit: key build failed for %s", site.source)
            return None

    def _build_unpacked_key(self, site: CallSite, args: tuple, kwargs: dict, fn) -> str | None:
        """The key of a call with ``*``/``**`` unpacking, keyed on what it received.

        ``fit_series(g, **TUNED.get(dept, {}))`` in a comprehension ran uncached:
        positions written in the source say nothing about the values
        that arrive, so the site was refused (``compute(*pair())``
        had keyed the first of two values). What did arrive is in hand here:
        every positional value, and every keyword with its name, hashed in
        full. Only when the call may be keyed on content at all
        (:func:`_keys_by_content`); otherwise refused as before.
        """
        try:
            count = len(args) + len(kwargs)
            received = dataclasses.replace(
                site,
                computed_arg_positions=tuple(range(count)),
                local_arg_positions=tuple(range(count)),
                name_arg_positions=(),
                has_unpacking=False,
            )
            loop_vars = self._current_loop_vars()
            if not _keys_by_content(fn, received, args, kwargs, loop_vars):
                return None
            digests = [compute_hash(value) for value in args]
            digests.extend(f"{name}:{compute_hash(kwargs[name])}" for name in sorted(kwargs))
            if loop_vars:
                loop_vars = _loop_vars_the_call_can_read(fn, received, loop_vars, None)
            return call_cache_key(
                received,
                ctx=self._ctx_provider(),
                arg_digests=digests,
                loop_vars=loop_vars,
                loop_var_digests=self._current_loop_var_digests(),
                by_content=True,
            )
        except Exception:  # noqa: BLE001 - never let keying break the call
            logger.debug("call unit: key build failed for %s", site.source)
            return None

    def _current_loop_vars(self) -> dict[str, object]:
        """The live enclosing loop's non-dunder iteration vars, or ``{}``.

        Wired to ``CallRouting.current_loop_vars_for_call_key`` (see that class's
        ``_loop_vars`` stack, pushed/popped by
        ``ForLoopHandler._process_one_iteration`` around each iteration's body)
        via ``CallCache``'s ``loop_vars_provider``. Guarded independently of
        ``key``'s own try/except: a provider failure should degrade to
        "no loop discriminator" ``{}`` -- same as running outside a loop --
        not to refusing the key (and therefore the call's caching) entirely.
        """
        try:
            loop_vars = self._loop_vars_provider()
        except Exception:  # noqa: BLE001 - degrade, don't refuse the whole key
            logger.debug("call unit: loop_vars_provider failed for this call")
            return {}
        return loop_vars if isinstance(loop_vars, dict) else {}

    def _current_loop_var_digests(self) -> Mapping[str, str]:
        """The live enclosing loop's precomputed loop-var digests, or ``{}``.

        Wired to ``CallRouting.current_loop_var_digests_for_call_key`` (see that
        class's ``_loop_var_digests`` stack -- pushed/popped in
        lockstep with ``_loop_vars``, by the same
        ``loop_vars_scope`` call) via ``CallCache``'s
        ``loop_var_digests_provider``. Guarded independently of
        ``key``'s own try/except, same reasoning as
        ``_current_loop_vars``: a provider failure degrades to "no
        precomputed digest available" ``{}``, which ``_loop_var_digest``
        treats as "fall through to a fresh `compute_hash`" -- slower,
        never wrong -- not to refusing the key entirely.
        """
        try:
            digests = self._loop_var_digests_provider()
        except Exception:  # noqa: BLE001 - degrade, don't refuse the whole key
            logger.debug("call unit: loop_var_digests_provider failed for this call")
            return {}
        return digests if isinstance(digests, Mapping) else {}

    @staticmethod
    def _name_digests(
        site: CallSite, args: tuple, kwargs: dict, code_names: frozenset[str] = frozenset()
    ) -> dict[str, str]:
        """Full hashes of the small arguments passed as a bare name (see
        :func:`call_cache_key`'s *name_digests*). Past
        ``_NAME_CONTENT_MAX_BYTES`` a value keeps its lineage instead, and a
        function (one of *code_names*) is keyed by its name's code."""
        combined = (*args, *kwargs.values())
        digests = {}
        for name, pos in attribute_or(site, "name_arg_positions", ()):
            if name in code_names:
                continue
            if pos < len(combined) and _nbytes(combined[pos]) <= _NAME_CONTENT_MAX_BYTES:
                digests[name] = compute_hash(combined[pos])
        return digests

    def _arg_digests(self, site: CallSite, args: tuple, kwargs: dict) -> list[str]:
        """Content hashes of the live arguments at ``site.computed_arg_positions``.

        Positions are in ``(*args, *kwargs.values())`` order, matching how
        :func:`_computed_arg_positions` numbered them at rewrite time. A
        position beyond the live call's arity (the wrapped function called with
        a different shape than the site predicted) is simply not appended --
        the resulting length mismatch is caught by ``call_cache_key`` itself,
        which refuses rather than mint a key with a discriminator missing.
        """
        combined = (*args, *kwargs.values())
        return [compute_hash(combined[pos]) for pos in site.computed_arg_positions if pos < len(combined)]

    def _note_key_parts(self, site: CallSite, key, ctx, arg_digests, global_digests) -> None:
        """Remember what this call site was keyed on, and what moved since the
        last time it was keyed (read back by :meth:`why_missed`).

        In-memory and per site, like the statement guard's own components. A
        first run in a fresh kernel has nothing to compare against and says
        nothing -- the same deliberate silence a statement keeps, since "first
        time" is self-evident to someone running a cell for the first time.
        """
        if key is None:
            return
        try:
            site_id = self._site_id(site)
            if site_id in self._keyed_this_run:
                return
            self._keyed_this_run.add(site_id)
            lineages = attribute_or(ctx, "variable_lineage", None) or {}
            parts = {name: lineages.get(name) for name in site.free_names}
            for i, digest in enumerate(arg_digests or ()):
                parts[f"argument {i + 1}"] = digest
            for name, digest in (global_digests or {}).items():
                parts[name] = digest
            seen = self._site_parts.pop(site_id, None)
            self._site_parts[site_id] = (key, parts)
            while len(self._site_parts) > _SITE_PARTS_KEPT:
                oldest = next(iter(self._site_parts))
                del self._site_parts[oldest]
                self._site_reason.pop(oldest, None)
            if not seen or seen[0] == key:
                self._site_reason.pop(site_id, None)
                return
            moved = sorted(name for name in set(parts) | set(seen[1]) if parts.get(name) != seen[1].get(name))
            # The key moved with no named part of it moving: something else did
            # (a file the callee reads, the callee's own source). Naming
            # nothing beats naming the wrong thing.
            named = ", ".join(moved[:3]) + (", ..." if len(moved) > 3 else "")
            self._site_reason[site_id] = f"changed: {named}" if moved else None
        except Exception:  # noqa: BLE001 - attribution never breaks a call
            logger.debug("call unit: could not note key parts for %s", site.source)

    def _site_id(self, site: CallSite) -> tuple:
        """The call site, and the values of the loop variables around it.

        A loop's iterations call one site with other loop values by design:
        compared with the iteration before, every miss named the loop
        variable (``0/9 hit - changed: hfa`` for a grid whose ``hfa`` took
        the same three values as the run before). So a call is compared
        with the last call of the same site under the same loop values.
        """
        loop_vars = {name: value for name, value in self._current_loop_vars().items() if not _is_dunder_loop_var(name)}
        digests = self._current_loop_var_digests()
        values = tuple(sorted((name, _loop_var_digest(name, value, digests)) for name, value in loop_vars.items()))
        return (site.source, site.occurrence_index, attribute_or(site, "stmt_identity", ""), values)

    def why_missed(self, site: CallSite) -> str | None:
        """Which named part of this call's key moved since it was last keyed.

        A sweep re-ran and the badge said only "0/6 hit", so the user had to
        guess why -- and guessed wrong, then reported the re-run as a
        suspected bug.
        """
        try:
            return self._site_reason.get(self._site_id(site))
        except Exception:  # noqa: BLE001 - the reason is a hint; none is fine
            return None
