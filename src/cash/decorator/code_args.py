"""Functions and classes passed as arguments, or carried inside one: their code
is part of the key, not their pickled bytes."""

from __future__ import annotations

import ast
import contextvars
import functools
import hashlib
import inspect
import logging
import operator
import sys
import textwrap
import types
from typing import TYPE_CHECKING, Any

from .. import _plain_data, canonical_form
from .._active import EXPLAINING as _EXPLAINING
from .._memo import CODE_OBJECTS, LruMemo
from .._type_memo import class_dict, class_mro, class_qualname, mro_of
from .._user_attrs import attribute_or, module_file, named_attr, plain_getattr
from ..analysis.purity_analyzer import get_analyzer
from ..analysis.purity_report import ISSUE_AMBIENT_READ, ISSUE_UNTRACKABLE_DEP, UNREAD_MODULE, PurityIssue
from ..code_digest import unwrap_partials
from ..content_hashers import builtin_family_of, held_objects
from ..dependency_state import ledger_note
from ..diagnostics import log_diagnostic, warn_diagnostic
from ..effects import environment_component
from ..exceptions import CashImpurityWarning
from ..install_paths import is_user_code_module
from ..jit_functions import jit_python_function
from ..kept_state import cached_properties, derived_views
from ..loaded_code import class_functions
from ..value_types import BUILTIN_CONTAINERS, CODELESS_PRIMS, is_runtime_machinery
from . import class_memo, code_trace, walk_scope
from .arg_hashing import is_opaque, is_plain_data
from .call_state import CARRIER_LOOKUPS, KeyBuildFailed, held_by_name
from .class_data import class_surface_functions, implicit_access_functions
from .closure_fold import CLASS_BODY_CELLS
from .code_surface import codes_now
from .library_versions import held_library_versions
from .module_identity import namespace_module
from .user_code import cached_function_in, is_user_code_object

if TYPE_CHECKING:
    from .arg_hashing import ArgHasher
    from .class_data import ClassDataFold
    from .code_surface import CodeSurface
    from .frozen import FrozenResults
    from .global_values import GlobalValues
    from .globals_fold import GlobalsFold

logger = logging.getLogger(__name__)

#: How many containers deep one recursive stretch of the search for user code
#: goes. Not a limit on what is searched: what lies deeper is set aside and
#: searched from there once the stretch is done (`CodeArgs.iter_code_carriers`),
#: so the search reaches everything, however deep, without running out of stack.
CODE_SEARCH_DEPTH = 100


#: While a call's arguments are folded (`CodeArgs.fold_code_args`): the
#: classes and functions the carrier walk met that are not the user's code,
#: by ``id``. Their libraries' installed versions go into the key
#: (`held_library_versions`).
_LIBRARY_CODE_MET: contextvars.ContextVar[dict[int, Any] | None] = contextvars.ContextVar(
    "cash_library_code_met", default=None
)


class _Deeper:
    """A value the search reached past `CODE_SEARCH_DEPTH`, to search on from.

    *find* is True for values met while SEARCHING a library object
    (`CodeArgs._find_user_code`), False for values walked as an argument is.
    """

    __slots__ = ("find", "values")

    def __init__(self, values: Any, find: bool) -> None:
        self.values = values
        self.find = find


def carrier_name(carrier: Any) -> str:
    """A stable, address-free name for a code carrier.

    ``__qualname__`` for anything that has one -- a class, a function.
    Otherwise the carrier's TYPE, deliberately not ``repr()``: a
    ``functools.partial`` reprs as ``functools.partial(<function f at
    0x...>, 3)``, and that address is unique per object, so a
    ``repr()``-derived key would make ``_warned_unhashable_code`` dedup
    nothing (one warning per partial ever constructed, plus a global set
    that grows without bound) and would make a folded part label differ
    between two processes holding equal arguments.
    """
    name = plain_getattr(carrier, "__qualname__", None) or plain_getattr(carrier, "__name__", None)
    if isinstance(name, str) and name:
        return name
    t = type(carrier)
    return plain_getattr(t, "__qualname__", None) or plain_getattr(t, "__name__", None) or "?"


def _plain_record(value: Any) -> bool:
    """Is *value* a tuple (a ``NamedTuple``) or an object whose fields are
    all numbers, strings and the like: code only through its class?"""
    if type(value) in CODELESS_PRIMS:
        return False
    fields = value if isinstance(value, tuple) else None
    if fields is None:
        state = plain_getattr(value, "__dict__", None)
        if not isinstance(state, dict) or not state:
            return False
        fields = state.values()
    elif plain_getattr(value, "__dict__", None):
        return False
    return all(type(f) in CODELESS_PRIMS for f in fields)


def is_user_code_carrier(carrier: Any) -> bool:
    """``is_user_code_object`` for the ADVISORY rather than for hashing.

    ``is_user_code_object`` answers "could not confirm reachability ->
    treat as user code". That is the safe direction when deciding whether
    to HASH something and the wrong one when deciding whether to WARN about
    it: an object with no ``__qualname__`` of its own -- a
    ``functools.partial``, a ``weakref.ref`` -- can never be confirmed, and
    is not un-hashable user code for that.

    Judge such an object by what it WRAPS (``.func``, the same attribute
    ``CodeSurface.class_surface_parts`` already follows for ``singledispatchmethod``
    and ``cached_property``), else by its TYPE:
    ``functools.partial(json.dumps)`` and ``weakref.ref(x)`` do not warn,
    while ``functools.partial(<a user function>)`` does, because the
    wrapped body is absent from the key.
    """
    if plain_getattr(carrier, "__qualname__", None) or plain_getattr(carrier, "__name__", None):
        return is_user_code_object(carrier)
    wrapped = getattr(carrier, "func", None)
    if wrapped is not None:
        return is_user_code_object(wrapped)
    return is_user_code_object(type(carrier))


def defined_in_user_code(obj: Any) -> bool:
    """`is_user_code_carrier`, for a function or class found INSIDE a library
    object: judged by the module it names when that module has a file.

    `is_user_code_object` takes an object it cannot find again in its module
    for the user's (the safe side when keying): a function defined in another
    function (``WeakSet.__init__.<locals>._remove``), one a decorator replaced
    (traitlets' observers). Inside a library object that is the library's
    own code, and taking it for the user's walked on through its closure into
    the rest of the process. A module without a file (a notebook's
    ``__main__``, exec'd code) keeps the lenient verdict.
    """
    mod = sys.modules.get(plain_getattr(obj, "__module__", None) or "")
    if mod is not None and module_file(mod) is not None:
        return is_user_code_module(mod)
    return is_user_code_carrier(obj)


class CodeArgs:
    """The user code an argument carries -- a class, a function, an instance
    of the user's own class -- folded into the state segment."""

    def __init__(
        self,
        code: CodeSurface,
        globals_fold: GlobalsFold,
        values: GlobalValues,
        classes: ClassDataFold,
        frozen: FrozenResults,
        args: ArgHasher,
    ) -> None:
        self._code = code
        # A value a registered hasher keys (`ArgHasher.keys_by_registration`)
        # is not searched: the user has said what identifies it. The two
        # registries are held too, to skip the question per element while
        # they are empty; `ArgHasher.register_hasher` fills them in place.
        self._args = args
        self._registries = (args.override_hashers, args.type_hashers)
        self._globals = globals_fold
        self._values = values
        self._classes = classes
        self._frozen = frozen
        # A data global carries code the same way an argument does
        # (`GlobalsFold.fold_read_globals`), and folds it through this walk.
        globals_fold.code_args = self
        # ``(class, is user code)`` per class id, for `_iter_attribute_carriers`:
        # a list of 50k instances must not pay the verdict per element. The
        # class is kept so a recycled id is never trusted.
        self._attribute_walk_verdicts: LruMemo[tuple[str, int], tuple[type, bool]] = LruMemo(CODE_OBJECTS)
        #: What an argument class's code reads, per class and cached function
        #: (`_user_carrier_parts`).
        self._carrier_memo = class_memo.ClassMemo()
        self._surface_memo = class_memo.ClassMemo()
        # Code carriers already reported (`_warn_unhashable_code_once`,
        # `_warn_untrackable_in_carrier_once`): once per carrier and function.
        self._warned_unhashable_code: set[tuple] = set()
        self._warned_untrackable_carrier: set[tuple] = set()
        # id(report) -> (report, the attribute names its function and helpers
        # load); see `_attribute_names`.
        self._attribute_names_memo: LruMemo[int, tuple[Any, frozenset[str]]] = LruMemo(CODE_OBJECTS)
        # (id(class), names) -> (class, its MRO's dict sizes, (name, owner
        # class, attribute, user code it holds)...); see `_installed_code`.
        # id(names) -> (names, the accessor classes, their MROs' namespaces,
        # those namespaces' sizes, (namespace, name, attribute) per found
        # attribute, what was found); see `_family_installed_code`.
        self._family_memo: LruMemo[int, tuple] = LruMemo(CODE_OBJECTS)
        # class -> (its MRO namespaces, their sizes, its functions with
        # closure cells); see `_capturing_functions`.
        self._capturing_memo: LruMemo[type, tuple] = LruMemo(CODE_OBJECTS)
        self._installed_memo: LruMemo[tuple[int, frozenset[str]], tuple[type, tuple, tuple]] = LruMemo(CODE_OBJECTS)
        # carrier -> (the code objects of its functions, `carrier_lookups`,
        # the user modules not loaded yet that their walks found imported).
        self._lookups_memo: LruMemo[Any, tuple[tuple, tuple, frozenset[str]]] = LruMemo(CODE_OBJECTS)

    def carrier_lookups(self, carrier: Any) -> tuple[PurityIssue, ...]:
        """The run-time lookups by name (KEY-UNTRACKABLE-DEP findings) in the
        code *carrier* runs that its key part does not cover.

        A class's own and inherited methods and what they call are looked
        at (`class_surface_functions`). ``getattr(self, name)(...)`` in a
        method of the class (or ``m = getattr(self, name); m()``) is left
        out: it picks a method of the instance's class, and every one of
        those is keyed with the class (`CodeSurface.class_surface_parts`),
        as is a function the instance holds. Kept per carrier while its
        functions run the same code and no module their walks found
        imported but not loaded yet has been loaded since: once it is, the
        walk follows it (`bindings_changed`), and a finding about it
        (UNREAD_MODULE) may be gone or another found in its code.
        """
        functions = _carrier_functions(carrier, class_surface_functions)
        if not functions:
            return ()
        codes = tuple(fn.__code__ for fn in functions)
        try:
            entry = self._lookups_memo.get(carrier)
        except TypeError:
            entry = None
        if (
            entry is not None
            and len(entry[0]) == len(codes)
            and all(map(operator.is_, entry[0], codes))
            and not (entry[2] and any(name in sys.modules for name in entry[2]))
        ):
            return entry[1]
        own = _own_methods(carrier) if isinstance(carrier, type) else {}
        found: list[PurityIssue] = []
        marks: set = set()
        unloaded: set[str] = set()
        for fn in functions:
            try:
                report = get_analyzer().analyze_reached(fn)
            except Exception:  # noqa: BLE001 - fails open: a carrier's function that cannot be analysed adds no lookups
                continue
            unloaded.update(report.unloaded_modules)
            for issue in report.issues:
                if issue.kind != ISSUE_UNTRACKABLE_DEP:
                    continue
                mark = (issue.filename, issue.line, issue.where, issue.description)
                if mark in marks:
                    continue
                marks.add(mark)
                method = _named_method(own, issue)
                if method is not None and _dispatches_on_own_instance(method, issue.line):
                    continue
                found.append(issue)
        result = tuple(found)
        try:
            self._lookups_memo[carrier] = (codes, result, frozenset(unloaded))
        except TypeError:
            pass
        return result

    def _warn_untrackable_in_carrier_once(
        self, carrier: Any, issues: tuple[PurityIssue, ...], func_name: str = "?", param: str | None = None
    ) -> None:
        """Say once that code reached through an argument resolves a dependency
        at runtime (*issues*, `carrier_lookups`), which the key cannot name.

        The call is served only on a trace of what it ran (a lookup by
        name), or runs uncached, as the same line in the cached
        function's own body does (``untrackable_dep``): a method of an
        argument's class was never analysed, and ``getattr(MOD, name)()``
        there served a stale result. ``# @cash:assume-safe`` on the line, or
        a ``with cash.assume_safe():`` block around it, waives it, as in the
        function itself.
        """
        # A lazy import of a module not loaded yet: a call that loads it is
        # not stored (`CallRunner._loaded_unread`), nothing to say here.
        issues = tuple(i for i in issues if UNREAD_MODULE not in i.description)
        if _EXPLAINING.get() or not issues:
            return
        first = issues[0]
        mark = (first.filename, first.line, first.where, func_name)
        if mark in self._warned_untrackable_carrier:
            return
        self._warned_untrackable_carrier.add(mark)
        where = f"the argument `{param}` of {func_name}" if param else f"a call of {func_name}"
        if code_trace.covers(issues):
            outcome = "so the call is served only while a trace of what it ran still holds."
        else:
            outcome = "so the call runs uncached."
        what = (
            f"{first.where or carrier_name(carrier)}, reached through {where}, resolves a dependency "
            f"from a runtime value (line {first.line}: {first.description}), which the cache "
            f"key cannot name, {outcome}"
        )
        fix = (
            "call what it needs by name, or name it with "
            "@cash.cache(depends_on=[...]); put `# @cash:assume-safe` on that "
            "line, or `with cash.assume_safe():` around it, once you have "
            "checked a stale result cannot matter."
        )
        log_diagnostic(logger, "KEY-DYNAMIC-DEPENDENCY", what, fix)
        warn_diagnostic(CashImpurityWarning, "KEY-DYNAMIC-DEPENDENCY", what, fix)

    def _warn_unhashable_code_once(self, carrier: Any, func_name: str = "?", param: str | None = None) -> None:
        """Tell the user once that a reached type's code is NOT in the key.

        "reached", not "passed": the code channel keys off the BOUND arguments,
        so a carrier arriving as a parameter default the caller never typed
        gets here too.

        Names the parameter, the cached function and what the object wraps.
        With only the object's type named, an object the user had already
        covered with depends_on= and a new one nobody had covered printed the
        same line -- a new hole looked like a handled one.
        Once per (object, function, parameter) for the same reason.
        """
        if _EXPLAINING.get():
            return
        name = carrier_name(carrier)
        inner = getattr(carrier, "func", None) or plain_getattr(carrier, "__wrapped__", None)
        inner_name = (
            plain_getattr(inner, "__qualname__", None) or plain_getattr(inner, "__name__", None)
            if inner is not None
            else None
        )
        mark = (f"{name}:{inner_name}", func_name, param)
        if mark in self._warned_unhashable_code:
            return
        self._warned_unhashable_code.add(mark)
        where = f"the argument `{param}` of {func_name}" if param else f"a call of {func_name}"
        wrapping = f", wrapping {inner_name}," if inner_name else ""
        what = (
            f"{name}{wrapping} reached {where}, but its code could not be "
            f"hashed, so editing it will NOT invalidate the cache."
        )
        kind = carrier if isinstance(carrier, type) else type(carrier)
        kind_name = plain_getattr(kind, "__qualname__", None) or plain_getattr(kind, "__name__", "?")
        fix = (
            f"name what it runs with @cash.cache(depends_on=[...]) if the result "
            f"depends on its implementation, or pass it in a form cash can read "
            f"(a plain function and keyword arguments). cash.opaque({kind_name}) "
            f"records that the code does not matter -- for every {kind_name} in "
            f"the process, including ones added later."
        )
        # The log carries the same rendered text as the warning, code and all,
        # so a log-only reader is not the one person without a handle to search.
        log_diagnostic(logger, "KEY-OPAQUE-CALLABLE", what, fix)
        warn_diagnostic(
            CashImpurityWarning,
            "KEY-OPAQUE-CALLABLE",
            what,
            fix,
        )

    def code_found_in(self, value: Any) -> tuple:
        """The objects carrying user code that a key finds in *value*
        (`iter_code_carriers`), in the order the walk meets them, for the
        state memo to read again before each reuse: what a thread-local
        or a list inside it holds moves no watcher. Records no library
        met on the way into a key build around it."""
        token = _LIBRARY_CODE_MET.set(None)
        try:
            return tuple(self.iter_code_carriers(value))
        finally:
            _LIBRARY_CODE_MET.reset(token)

    def iter_code_carriers(self, value: Any, _seen: set | None = None):
        """Yield objects in *value* that carry user code, however deep.

        ``_seen`` guards self-referential containers, and doubles as a
        once-per-argument dedup for the classes yielded on behalf of
        instances: a list of 50k objects of one class must evaluate the
        user-code gate once, not 50k times. Dedup by identity is safe in both
        roles -- a class already yielded does not need yielding again, and
        the fold takes a ``set`` of the parts anyway.

        The walk recurses `CODE_SEARCH_DEPTH` containers at a time; what lies
        deeper is set aside and walked from there after, so code is found
        however deep it is held.
        """
        if _seen is None:
            _seen = set()
        pending = [_Deeper(value, False)]
        while pending:
            deeper = pending.pop()
            if deeper.find:
                walk = self._find_user_code(deeper.values, 0, _seen)
            else:
                walk = self._walk_carriers(deeper.values, 0, _seen)
            for carrier in walk:
                if type(carrier) is _Deeper:
                    pending.append(carrier)
                else:
                    yield carrier

    def _walk_carriers(self, value: Any, _depth: int, _seen: set):
        """`iter_code_carriers` for one stretch of `CODE_SEARCH_DEPTH` containers."""
        if _depth > CODE_SEARCH_DEPTH:
            if type(value) not in CODELESS_PRIMS:
                yield _Deeper(value, False)
            return
        # Primitives (and numpy numbers) carry no user code, and in a large argument they ARE the
        # argument. Returning before ``_seen`` is touched keeps a list of a
        # million numbers allocation-free; otherwise the id-set below would grow
        # to the container's length on every cached call. Mirrors
        # ``iter_contained``'s first line. See `CODELESS_PRIMS` for why this
        # is an exact-type test against a tuple rather than an isinstance.
        if type(value) in CODELESS_PRIMS or type(value) in _plain_data.numpy_scalar_set():
            return
        # A lock, a thread, a logger, a stream: no code a result depends on,
        # and the whole process is reachable through them (`is_runtime_machinery`).
        if is_runtime_machinery(value):
            return
        # A frozen function's list/tuple/dict result is keyed by the call that
        # produced it (`FrozenResults.remember_container`), code inside it included:
        # walking two million rows for functions was most of a hit's cost.
        # Checked BEFORE the plain-data census below, which is itself a walk:
        # in that order frozen=True on a list still cost a linear pass per call.
        if (
            self._frozen.containers
            and id(value) in self._frozen.containers
            and self._frozen.containers[id(value)][0] is value
        ):
            return
        # Plain and JSON-like data carries no code (`plain_census`); walking
        # two million rows to find that out was 14% of a warm hit.
        if _depth == 0 and type(value) in _plain_data.TREE_NODES and is_plain_data(value):
            return
        # Below the top, the same answer read a level at a time: an
        # object's ``self.data`` of 100,000 records was walked one dict at a
        # time on every call of its cached method.
        if (
            _depth
            and type(value) in _plain_data.TREE_NODES
            and len(value) >= canonical_form.RECORDS_FROM
            and _plain_data.is_tree(value)
        ):
            return
        # ``_seen`` is recorded on the paths that need it -- containers, for
        # cycle safety, and yielded carriers, to yield each once -- and NOT for
        # a leaf instance. A leaf cannot contain itself, and its class is
        # deduped by `_instance_class_carrier` anyway, so an entry per element
        # would buy nothing and make the set itself grow with the argument.
        if isinstance(value, type):
            if id(value) not in _seen:
                _seen.add(id(value))
                met = _LIBRARY_CODE_MET.get()
                if met is not None:
                    met[id(value)] = value
                yield value
            return
        if callable(value):
            compiled = jit_python_function(value)
            if compiled is not None:
                # numba's `@njit`: its code is the function it compiles; its
                # options are keyed with the argument (`ArgHasher`).
                if id(compiled) not in _seen:
                    _seen.add(id(compiled))
                    yield compiled
                return
            # Distinguish a callable INSTANCE (whose class defines ``__call__``
            # in Python) from a function/method/C-callable. An instance has no
            # ``__code__`` of its own -- its code lives on its class -- so
            # yielding the instance would fold NOTHING, while the identical
            # object WITHOUT ``__call__`` takes the instance branch below and
            # folds its class: adding ``__call__`` to a class must not remove
            # that class's code from the key. ``is_opaque`` returns the same verdict for a class as
            # for one of its instances, so routing the class here rather than
            # the instance leaves opacity unchanged.
            call = getattr(type(value), "__call__", None)
            if plain_getattr(call, "__code__", None) is not None:
                cls = self._instance_class_carrier(value, _seen)
                if cls is not None:
                    yield cls
                if not self._keyed_by_registration(value):
                    yield from self._iter_attribute_carriers(value, _depth, _seen)
                return
            if id(value) not in _seen:
                _seen.add(id(value))
                met = _LIBRARY_CODE_MET.get()
                if met is not None:
                    # ``np.mean`` handed over, or ``frame.describe``: the
                    # library whose code it runs.
                    code = unwrap_partials(value)
                    met[id(code)] = plain_getattr(code, "__func__", code)
                yield value
            return
        # The primitive test is repeated INLINE in each loop below rather than
        # left to the recursive call's own first line. It is the same test and
        # the same result, but it skips building a generator frame per element,
        # and a container of primitives is the overwhelmingly common argument.
        if isinstance(value, dict):
            if id(value) in _seen or namespace_module(value) is not None:
                # Walked, or a module's ``globals()``: the module, which
                # carries no code here, as one held by a name does not.
                return
            _seen.add(id(value))
            # A dict SUBCLASS is both a container to walk and a user object
            # whose class carries code. Handling only the first is the same
            # "invisible because of what it inherits from" hole that the
            # exact-type test above closes for str/int subclasses.
            if type(value) is not dict:
                cls = self._instance_class_carrier(value, _seen)
                if cls is not None:
                    yield cls
            for k, v in value.items():
                if type(k) not in CODELESS_PRIMS:
                    yield from self._walk_carriers(k, _depth + 1, _seen)
                if type(v) not in CODELESS_PRIMS:
                    yield from self._walk_carriers(v, _depth + 1, _seen)
        elif isinstance(value, (list, tuple, set, frozenset)):
            if id(value) in _seen:
                return
            _seen.add(id(value))
            if type(value) not in BUILTIN_CONTAINERS:
                cls = self._instance_class_carrier(value, _seen)
                if cls is not None:
                    yield cls
            records = self._record_class(value)
            if records is not None:
                # Records holding JSON-like data: their class is all the code
                # they carry, looked at once (`canonical_form.record_class`),
                # and every other item is a primitive.
                first = next(v for v in value if type(v) is records)
                if not is_runtime_machinery(first):
                    cls = self._instance_class_carrier(first, _seen)
                    if cls is not None:
                        yield cls
                return
            for v in value:
                if type(v) not in CODELESS_PRIMS and type(v) is not records:
                    yield from self._walk_carriers(v, _depth + 1, _seen)
        else:
            # An instance contributes its class's code. Deliberately NOT gated
            # on ``hasattr(value, "__dict__")``: a class using ``__slots__``
            # gives its instances no ``__dict__``, and that has nothing to do
            # with whether the user edits the class. Same family as the two
            # holes above -- a user class invisible because of how it is
            # declared rather than because of what it is.
            cls = self._instance_class_carrier(value, _seen)
            if cls is not None:
                yield cls
            # A value a registered hasher keys contributes its class's code
            # and nothing it holds. `register_hasher(logging.Logger, ...)`
            # still walked every logger, handler and stream in the process
            # (a logger holds its manager), and a handler holding a bound
            # builtin warned that its code was not in the key.
            # One its class's ``__cash_key__`` keys is the user's own object:
            # the key stands for its DATA, and the code it holds (a `self.db`
            # whose `query` the method calls) still counts.
            # Inline, not `_keyed_by_registration`: this runs per element.
            if not ((self._registries[0] or self._registries[1]) and self._args.keys_by_registration_only(value)):
                yield from self._iter_attribute_carriers(value, _depth, _seen)

    def _record_class(self, value: Any) -> type | None:
        """`canonical_form.record_class` for a list or tuple the carrier
        walk meets, or None. Not while a frozen result could be among the
        items (a namedtuple one is skipped, not walked), and not for a
        callable record, which the walk treats as code."""
        if not isinstance(value, (list, tuple)) or len(value) < canonical_form.RECORDS_FROM:
            return None
        if self._frozen.containers:
            return None
        records = canonical_form.record_class(value, builtin_family_of)
        if records is None or callable(next(v for v in value if type(v) is records)):
            return None
        return records

    def _keyed_by_registration(self, value: Any) -> bool:
        """`ArgHasher.keys_by_registration_only`, skipped while nothing is
        registered. Not ``__cash_key__``: it keys an object's data, not the
        code the object holds."""
        override, typed = self._registries
        return bool(override or typed) and self._args.keys_by_registration_only(value)

    def _iter_attribute_carriers(self, value: Any, _depth: int, _seen: set):
        """Code carried by what an instance of the user's own class HOLDS.

        ``f(A(1, B()))`` with ``A.f`` calling ``self.b.f()`` runs ``B``'s
        code, and everything it calls: that code is part of the key.
        Only an instance whose class is user code is looked into (a library
        object's attributes are its own business), each once per walk, bounded
        by the same depth; attributes that are plain values cost a type test.
        """
        if id(value) in _seen:
            return
        cls = type(value)
        key = ("user-class", id(cls))
        verdict = self._attribute_walk_verdicts.get(key)
        if verdict is None or verdict[0] is not cls:
            verdict = (cls, is_user_code_object(cls))
            self._attribute_walk_verdicts[key] = verdict
        if not verdict[1]:
            yield from self._iter_library_held(value, _depth, _seen)
            return
        attrs = plain_getattr(value, "__dict__", None)
        values: list[Any] = self._held_attributes(value, attrs) if isinstance(attrs, dict) else []
        for klass in mro_of(type(value)):
            slots = class_dict(klass).get("__slots__", ())
            for slot in (slots,) if isinstance(slots, str) else slots:
                if slot in ("__dict__", "__weakref__"):
                    continue
                try:
                    values.append(getattr(value, slot))
                except AttributeError:
                    continue
        held = [v for v in values if type(v) not in CODELESS_PRIMS]
        if not held:
            return
        _seen.add(id(value))
        for v in held:
            yield from self._walk_carriers(v, _depth + 1, _seen)

    def _held_attributes(self, value: Any, attrs: dict) -> list[Any]:
        """The values of *value*'s ``__dict__`` the carrier walk follows: all
        of them, but a view a ``functools.cached_property`` filled whose class
        *value*'s class's code reaches.

        networkx fills ``G.adj`` with an ``AdjacencyView`` the first time
        the body reads it, so the walk of ``G`` found one more class after
        the first call than before it, and an identical second call missed
        ("a function or class passed as an argument changed"). Such a view
        holds nothing but links to *value* and what *value* already holds
        (`kept_state.derived_views`, which the value channel leaves out
        too), and its class is folded with *value*'s class: the getter that
        makes it names it, and `CodeSurface.code_surface_hash` folds every
        class that code reaches. A view whose class the code does not reach
        (picked at run time) is still walked. So is a record of plain
        values a getter filled (`_plain_record`), on the same terms.
        """
        names = cached_properties(type(value))
        if not names:
            return list(attrs.values())
        derived = set(derived_views(value))
        # A record of plain values a getter built (an enum member's
        # ``cached_property`` returning ``HVGPreset(flavor="seurat")``)
        # brings no code but its class, which the getter's code reaches:
        # walked, the first read in a call added a part, and the call
        # read as changing the state its key read.
        derived.update(name for name in names if name in attrs and _plain_record(attrs[name]))
        if not derived or is_opaque(type(value)):
            return list(attrs.values())
        return [
            held
            for name, held in attrs.items()
            if name not in derived or not self._code.reaches(type(value), type(held))
        ]

    def _iter_library_held(self, value: Any, _depth: int, _seen: set):
        """User code a LIBRARY object holds: looked for, not keyed on the way.

        ``make_pipeline(Scale(), FunctionTransformer(double))`` is sklearn's,
        and runs ``Scale.transform`` and ``double``, as an argument and as a
        global. The library's own attributes are only searched: what is found and is
        user code (a function, a class, an instance of one) is walked like an
        argument, and nothing of the library's own reaches the key, so its
        caches and fitted state cannot churn it. Every value is looked at,
        however many a fitted step holds (a large vocabulary).
        """
        if id(value) in _seen:
            return
        # What an object array or column holds: every element is looked at,
        # as a list's are (`held_objects`).
        held = held_objects(value)
        if held:
            _seen.add(id(value))
            for v in held:
                yield from self._walk_carriers(v, _depth + 1, _seen)
        attrs = plain_getattr(value, "__dict__", None)
        if not isinstance(attrs, dict) or not attrs:
            return
        _seen.add(id(value))
        yield from self._find_user_code(attrs.values(), _depth + 1, _seen)

    def _find_user_code(self, values: Any, _depth: int, _seen: set):
        """The user code among *values*, searched through library objects."""
        if _depth > CODE_SEARCH_DEPTH:
            yield _Deeper(list(values), True)
            return
        met = _LIBRARY_CODE_MET.get()
        for v in values:
            if type(v) in CODELESS_PRIMS or id(v) in _seen or issubclass(type(v), types.ModuleType):
                continue
            if is_runtime_machinery(v):
                continue
            if type(v) in BUILTIN_CONTAINERS:
                _seen.add(id(v))
                if namespace_module(v) is not None:
                    continue  # a module's globals(): the module, skipped as one is
                yield from self._find_user_code(v.values() if isinstance(v, dict) else v, _depth + 1, _seen)
            elif issubclass(type(v), (types.FunctionType, type)):
                if defined_in_user_code(v):
                    yield from self._walk_carriers(v, _depth, _seen)
                elif met is not None:
                    met[id(v)] = v
            elif jit_python_function(v) is not None:
                if defined_in_user_code(jit_python_function(v)):
                    yield from self._walk_carriers(v, _depth, _seen)
            elif type(v) is types.MethodType:
                _seen.add(id(v))
                yield from self._find_user_code((v.__func__, v.__self__), _depth + 1, _seen)
            elif isinstance(v, functools.partial):
                _seen.add(id(v))
                yield from self._find_user_code((v.func, *v.args, *v.keywords.values()), _depth + 1, _seen)
            elif self._is_user_instance(v) and defined_in_user_code(type(v)):
                yield from self._walk_carriers(v, _depth, _seen)
            elif self._keyed_by_registration(v):
                continue
            else:
                if met is not None:
                    # What a library's object holds of another library's
                    # (a scikit-learn pipeline's xgboost step).
                    met[id(type(v))] = type(v)
                attrs = plain_getattr(v, "__dict__", None)
                if isinstance(attrs, dict) and attrs:
                    _seen.add(id(v))
                    yield from self._find_user_code(attrs.values(), _depth + 1, _seen)

    def _is_user_instance(self, value: Any) -> bool:
        """Is *value*'s class user code? Memoized per class, as for the attribute walk."""
        cls = type(value)
        key = ("user-class", id(cls))
        verdict = self._attribute_walk_verdicts.get(key)
        if verdict is None or verdict[0] is not cls:
            verdict = (cls, is_user_code_object(cls))
            self._attribute_walk_verdicts[key] = verdict
        return verdict[1]

    def _instance_class_carrier(self, value: Any, _seen: set) -> type | None:
        """``type(value)`` if it is user code and not already seen this walk.

        Split out because three branches need it, and because the dedup is the
        difference between one user-code gate evaluation per ARGUMENT and one
        per ELEMENT -- ``is_user_code_object`` is a ``sys.modules`` lookup plus
        a ``__qualname__`` walk, paid once per class rather than once per
        element of a list of instances.

        A plain function rather than a generator on purpose: the callers are in
        the per-element path, and `yield from` on a fresh generator costs more
        per element than the call plus the `is not None` test it replaces.
        """
        cls = type(value)
        if id(cls) in _seen:
            return None
        _seen.add(id(cls))
        if is_user_code_object(cls):
            return cls
        met = _LIBRARY_CODE_MET.get()
        if met is not None:
            met[id(cls)] = cls
        return None

    def fold_code_args(
        self,
        args: tuple,
        kwargs: dict,
        state_hash: str,
        func_name: str = "?",
        owner_code: Any = None,
        func: Any = None,
        report: Any = None,
        seen_carriers: set[int] | None = None,
    ) -> str:
        """Fold user code reached through the arguments into the key.

        ``args_hash`` is a digest of the PICKLED arguments, and pickle
        serializes a class or function by reference -- module plus qualname,
        never its code. So editing a passed class produced an identical key and
        a hit, and cash handed back the stale class object it had cached.

        Folded into ``state_hash`` rather than ``args_hash`` because this is
        code, and ``state_hash`` is already where code lives: function source,
        ``depends_on``, transitive helpers, module globals read.

        *seen_carriers*, shared by the folds of one key build, holds the
        carriers an earlier fold of the build put in the key already (see
        `carrier_parts`): a class a bound method's ``self`` holds that an
        argument carries too (NiMARE's ``Studyset``, handed to ``_fit`` and
        kept on the estimator) is folded once, by the first.
        """
        met: dict[int, Any] = {}
        met_token = _LIBRARY_CODE_MET.set(met)
        try:
            parts = self._code_arg_parts(args, kwargs, func_name, owner_code, func, report, seen_carriers)
        finally:
            _LIBRARY_CODE_MET.reset(met_token)
        if met:
            # The arguments' own libraries: ``def summarise(df): return
            # df.describe()`` names none, and runs pandas' code.
            for dist, version in held_library_versions(met.values()):
                ledger_note(("installed library", dist), version)
                parts.append(f"library:{dist}=={version}")
        if not parts:
            return state_hash
        payload = ":".join(sorted(set(parts)))
        return hashlib.sha256(f"{state_hash}:codeargs:{payload}".encode("utf-8")).hexdigest()

    def _code_arg_parts(
        self,
        args: tuple,
        kwargs: dict,
        func_name: str,
        owner_code: Any,
        func: Any,
        report: Any,
        seen_carriers: set[int] | None = None,
    ) -> list[str]:
        """`fold_code_args`'s parts for the user code the arguments carry."""
        parts: list[str] = []
        if seen_carriers is None:
            seen_carriers = set()
        # For a call whose body is recorded, a class of the user's an
        # argument carries is keyed by its surface and data, and the trace
        # checks the code of each of its methods that ran (`HELD_BY_NAME`).
        by_name = held_by_name()
        names: frozenset[str] | None = None
        for param, value in (*((None, a) for a in args), *kwargs.items()):
            parts.extend(
                self.carrier_parts(
                    value, func_name, param, seen_carriers, owner_code, by_name=by_name, accept_code=True
                )
            )
            if func is None or type(value) in CODELESS_PRIMS or issubclass(type(value), (type, types.ModuleType)):
                continue
            if names is None:
                names = self._attribute_names(func, report)
            if names:
                for cls in _accessor_classes(type(value)):
                    for name, carrier in self._installed_code(cls, names):
                        for part in self.carrier_parts(
                            carrier, func_name, param, seen_carriers, owner_code, by_name=by_name, accept_code=True
                        ):
                            parts.append(f"installed:{name}:{part}")
        if func is not None:
            # A frame need not be an argument to run what a project installs
            # on its class: one read in the body (``pd.read_csv(p).money``),
            # held in a list or an object, of a subclass, or keyed by
            # ``key=`` runs the same accessor. Each loaded accessor class is
            # asked for the names the code reads, whatever the arguments.
            family = loaded_accessor_classes()
            if family:
                if names is None:
                    names = self._attribute_names(func, report)
                if names:
                    for name, carrier in self._family_installed_code(family, names):
                        for part in self.carrier_parts(
                            carrier, func_name, None, seen_carriers, owner_code, by_name=by_name, accept_code=True
                        ):
                            parts.append(f"installed:{name}:{part}")
        return parts

    def _attribute_names(self, func: Any, report: Any) -> frozenset[str]:
        """The attribute names *func* and the helpers its purity *report*
        resolves load (``df.money``, ``df.report``): what `_installed_code`
        looks up on an argument's class. A superset (global names too) does
        no harm. Kept per report: a new analysis is a new report."""
        memo_key = id(report) if report is not None else id(plain_getattr(func, "__code__", func))
        entry = self._attribute_names_memo.get(memo_key)
        if entry is not None and entry[0] is (report if report is not None else plain_getattr(func, "__code__", func)):
            return entry[1]
        functions: list[Any] = [func]
        if report is not None:
            for module_name, chain in report.helper_resolution_paths.values():
                target: Any = sys.modules.get(module_name)
                for attr in chain:
                    target = named_attr(target, attr, None)
                if isinstance(target, type):
                    functions.extend(class_functions(target))
                elif target is not None:
                    functions.append(target)
            for ref in report.helper_objects.values():
                target = ref() if callable(ref) and type(ref) is not types.FunctionType else ref
                if target is not None:
                    functions.append(target)
        names: set[str] = set()
        for fn in functions:
            code = getattr(plain_getattr(fn, "__func__", fn), "__code__", None)
            if isinstance(code, types.CodeType):
                for scope in _code_scopes(code):
                    names.update(scope.co_names)
        result = frozenset(names)
        self._attribute_names_memo[memo_key] = (
            report if report is not None else plain_getattr(func, "__code__", func),
            result,
        )
        return result

    def _installed_code(self, cls: type, names: frozenset[str]) -> tuple[tuple[str, Any], ...]:
        """The user code installed on a LIBRARY class *cls* under one of
        *names*, as ``(name, carrier)``: an accessor the project registers
        (``@pd.api.extensions.register_dataframe_accessor("money")``), a
        function of the user's patched on (``pd.DataFrame.report = report``),
        a property. The value's own pickle names none of it, and the helper
        walk never reaches it, so editing it or a global it reads served the
        old result.

        Kept per class and *names* while the sizes of the class's MRO
        dicts and each found attribute stay the same: a rebinding replaces
        the attribute, an added one grows a dict.
        """
        memo_key = (id(cls), names)
        entry = self._installed_memo.get(memo_key)
        mro = class_mro(cls)
        if entry is not None and entry[0] is cls:
            sizes = entry[1]
            if len(sizes) == len(mro) and all(len(class_dict(k)) == n for k, n in zip(mro, sizes)):
                if all(class_dict(owner).get(name) is attr for name, owner, attr, _ in entry[2]):
                    return tuple((name, carrier) for name, _, _, carrier in entry[2])
        found: list[tuple[str, type, Any, Any]] = []
        # A user class's own code is walked as an argument's is; what the
        # library classes it derives from carry is looked up past it (a
        # project's DataFrame subclass still runs the accessor registered on
        # pandas' DataFrame).
        user = self._is_user_instance_class(cls)
        for name in sorted(names):
            for klass in mro:
                attr = class_dict(klass).get(name, _MISSING)
                if attr is _MISSING:
                    continue
                if not (user and self._is_user_instance_class(klass)):
                    for carrier in installed_user_code(attr):
                        found.append((name, klass, attr, carrier))
                break
        self._installed_memo[memo_key] = (cls, tuple(len(class_dict(k)) for k in mro), tuple(found))
        return tuple((name, carrier) for name, _, _, carrier in found)

    def _family_installed_code(self, family: tuple[type, ...], names: frozenset[str]) -> tuple[tuple[str, Any], ...]:
        """`_installed_code` of every class in *family*, as one answer.

        Asked on every call of every cached function once pandas or polars
        is loaded, so kept per *names* while the namespace of every class in
        the families' MROs has the same size (one C-level ``map(len, ...)``)
        and each found attribute is the same object."""
        entry = self._family_memo.get(id(names))
        if (
            entry is not None
            and entry[0] is names
            and entry[1] is family
            and list(map(len, entry[2])) == entry[3]
            and all(namespace.get(name) is attr for namespace, name, attr in entry[4])
        ):
            return entry[5]
        namespaces: dict[int, Any] = {}
        for cls in family:
            for klass in class_mro(cls):
                namespaces.setdefault(id(klass), class_dict(klass))
        found: list[tuple[str, Any]] = []
        watched: list[tuple[Any, str, Any]] = []
        for cls in family:
            for name, carrier in self._installed_code(cls, names):
                found.append((name, carrier))
                for klass in class_mro(cls):
                    attr = class_dict(klass).get(name, _MISSING)
                    if attr is not _MISSING:
                        watched.append((class_dict(klass), name, attr))
                        break
        dicts = tuple(namespaces.values())
        result = tuple(found)
        self._family_memo[id(names)] = (names, family, dicts, list(map(len, dicts)), tuple(watched), result)
        return result

    def _is_user_instance_class(self, cls: type) -> bool:
        """Is *cls* user code? Its own code is walked as an argument's is."""
        key = ("user-class", id(cls))
        verdict = self._attribute_walk_verdicts.get(key)
        if verdict is None or verdict[0] is not cls:
            verdict = (cls, is_user_code_object(cls))
            self._attribute_walk_verdicts[key] = verdict
        return verdict[1]

    def carrier_parts(
        self,
        value: Any,
        func_name: str = "?",
        param: str | None = None,
        seen_carriers: set[int] | None = None,
        owner_code: Any = None,
        env_entries: set | None = None,
        by_name: bool = False,
        accept_code: bool = False,
    ) -> list[str]:
        """Key parts for the user code *value* carries: each carrier's code and
        what that code reads. One walk for an argument and a data global.

        What that code reads from the environment (`PurityReport.environment_reads`)
        is added to *env_entries* when given, for the caller to fold at its
        current values; without it, it is one part of the list.

        *seen_carriers* dedups across several values of one call:
        `f(a, b, c)` with three instances of one class reaches `is_opaque` +
        `CodeSurface.code_surface_hash` once instead of three times. Safe by
        identity because every carrier stays reachable from the values for
        the whole key build, so no id can be recycled underneath us.
        *owner_code* is the cached function's code, for the drift guard.

        *by_name*: *value* is module data, keyed for a call whose trace
        checks the code of each method that ran and what it read
        (`HELD_BY_NAME`): a class of the user's is keyed by its surface and
        its data (`_held_class_carrier_parts`), not by all its code.
        *accept_code*: such a class reached through an argument has its
        code noted as folded (`cash.code_swaps.note_owner`) all the same:
        what a call reaches through its arguments it runs with or without
        a lookup by name, so the strict trace of a call that needs one
        judges it as the full key would have (`code_trace.build`'s
        *accepted*), and a method whose ``__code__`` is set while the call
        runs keeps the call from being stored, as before.
        """
        if seen_carriers is None:
            seen_carriers = set()
        parts: list[str] = []
        env: set = set() if env_entries is None else env_entries
        # A clock test double's date is the date, not code (`fake_clock`).
        fake_dates = _plain_data.fake_clock()[0]
        for carrier in self.iter_code_carriers(value):
            if fake_dates and (type(carrier) in fake_dates or carrier in fake_dates):
                continue
            if id(carrier) in seen_carriers:
                continue
            seen_carriers.add(id(carrier))
            cached = cached_function_in(carrier)
            if cached is not None:
                # A cached function (bare, or under a partial) is what it
                # computes: its whole state, as a call of it keys it. Its
                # wrapper is cash's code, and the globals that code reads are
                # cash's own -- a constant key part, and a false
                # KEY-UNHASHABLE-GLOBAL naming them.
                parts.append(f"cached:{carrier_name(cached)}:{self._values.data_callable_identity(cached)}")
                continue
            if is_opaque(carrier):
                continue
            if by_name and isinstance(carrier, type) and is_user_code_carrier(carrier):
                surface = self._code.held_class_surface(carrier)
                held = (
                    None
                    if surface is None
                    else self._held_class_carrier_parts(carrier, func_name, param, owner_code, env)
                )
                if held is not None:
                    parts.append(f"{carrier_name(carrier)}:{surface}")
                    parts.extend(held)
                    if accept_code:
                        self._note_accepted(carrier)
                    continue
            digest = self._carrier_surface_hash(carrier)
            if digest is not None:
                parts.append(f"{carrier_name(carrier)}:{digest}")
                # Its code is in the key, and so is what that code reads,
                # through the folds the cached function's own reads use.
                if is_user_code_carrier(carrier):
                    parts.extend(self._user_carrier_parts(carrier, func_name, param, owner_code, env))
            elif is_user_code_carrier(carrier):
                # User code we could not hash: a C-extension type, an
                # exotic descriptor. We fall back to today's key, which means
                # an edit will NOT invalidate -- so say so once. This is
                # the residue where cash genuinely cannot determine the
                # answer, and silence is the danger.
                self._warn_unhashable_code_once(carrier, func_name, param)
        if env_entries is None and env:
            component = environment_component(env, note=lambda label, digest: ledger_note(("env", label), digest))
            parts.append(f"argenv:{component}")
        return parts

    def _user_carrier_parts(
        self, carrier: Any, func_name: str, param: str | None, owner_code: Any, env: set
    ) -> list[str]:
        """Key parts for what the code of *carrier*, a user code carrier
        whose code is keyed, reads; the environment variables it reads join
        *env*.

        For a class (an argument's), remembered while its world stands
        still (`class_memo`): folded again, the same sampler class handed
        to every call cost 8-20 ms a call, hits included. Served only
        where the fold would ask the key build's records the same questions
        and hear "not folded yet" again, and outside any walk of code
        surfaces or callee states, so a reuse leaves the key and the
        records as folding would."""
        if (
            not class_memo.ENABLED
            or not isinstance(carrier, type)
            or walk_scope.stack()
            or not walk_scope.walk_is_idle()
        ):
            return self._user_carrier_parts_now(carrier, func_name, param, owner_code, env)
        proof = class_memo.proof_for(
            carrier, class_memo.WIDEST, lambda: self._carrier_reports(carrier), callees_ok=True
        )
        if proof is None:
            return self._user_carrier_parts_now(carrier, func_name, param, owner_code, env)
        # The classes of module data are folded by their surface or in full
        # (`HELD_BY_NAME`): a build of each kind keeps its own parts.
        key = (id(carrier), func_name, param, bool(_EXPLAINING.get()), walk_scope.building_now(), held_by_name())
        entry = self._carrier_memo.get(key, proof)
        if entry is not class_memo.MISS and entry[0] is owner_code and class_memo.replayable(entry[1]):
            if class_memo.VERIFY:
                self._verify_carrier(carrier, func_name, param, owner_code, entry)
            else:
                class_memo.replay(entry[1])
            env |= entry[3]
            return list(entry[2])
        own_env: set = set()
        cap, parts = class_memo.captured(
            lambda: self._user_carrier_parts_now(carrier, func_name, param, owner_code, own_env)
        )
        env |= own_env
        if cap is not None and proof.reaches_cached and cap.callee_states:
            # The fold keyed a cached function by its state, which the
            # class's watch does not cover.
            class_memo.give_up(proof)
        elif cap is not None:
            self._carrier_memo.put(
                key, proof, (owner_code, cap, tuple(parts), frozenset(own_env)), reads_registry=cap.reads_registry
            )
        return parts

    def _carrier_surface_hash(self, carrier: Any) -> str | None:
        """`CodeSurface.code_surface_hash` of *carrier*; for a class,
        remembered while its world stands still (`class_memo`), as
        `_user_carrier_parts` remembers what its code reads. The user code
        a class reaches is resolved by name, through every global its code
        names, and the watch covers each of those names: walked again,
        lmfit's model classes, reached from a class of the user's holding
        one, cost 5 ms a call, hits included. Not one whose digest folds a
        cached function's state, which the watch does not cover."""
        if (
            not class_memo.ENABLED
            or not isinstance(carrier, type)
            or walk_scope.stack()
            or not walk_scope.walk_is_idle()
        ):
            return self._code.code_surface_hash(carrier)
        # A user class's carrier parts are folded next under the wider watch
        # (`_user_carrier_parts`): one scan of the class serves both.
        widest = (lambda: self._carrier_reports(carrier)) if is_user_code_carrier(carrier) else None
        proof = class_memo.proof_for(carrier, "surface", callees_ok=True, widest_reports=widest)
        if proof is None:
            return self._code.code_surface_hash(carrier)
        key = (id(carrier), bool(_EXPLAINING.get()), walk_scope.building_now(), held_by_name())
        entry = self._surface_memo.get(key, proof)
        if entry is not class_memo.MISS and class_memo.replayable(entry[0]):
            if class_memo.VERIFY:
                cap, digest = class_memo.captured(lambda: self._code.code_surface_hash(carrier))
                class_memo.STATS["verified"] += 1
                if digest != entry[1] or cap is None or cap.ledger != entry[0].ledger:
                    raise class_memo.ClassMemoMismatch(
                        f"the remembered code surface of {attribute_or(carrier, '__qualname__')} differs from walking it again"
                    )
            else:
                class_memo.replay(entry[0])
            return entry[1]
        cap, digest = class_memo.captured(lambda: self._code.code_surface_hash(carrier))
        if cap is not None and proof.reaches_cached and cap.callee_states:
            class_memo.give_up(proof, "surface")
        elif cap is not None:
            self._surface_memo.put(key, proof, (cap, digest), reads_registry=cap.reads_registry)
        return digest

    def _held_class_carrier_parts(
        self, carrier: type, func_name: str, param: str | None, owner_code: Any, env: set
    ) -> list[str] | None:
        """`_user_carrier_parts` for a class an argument or module data
        holds, keyed by its surface: its data (`ClassDataFold.class_parts`),
        not the code of its methods, nor what they read, capture or call,
        which the trace checks for each that ran; the environment variables
        its code reads and its lookups by name, as for any carrier.

        Except the code an instance runs without a call naming it (a
        property, an operator, ``==``, ``len()``), which hashing the
        instance for the key may run before any trace starts
        (`_implicit_code_parts`): keyed in full. None when that code
        cannot be keyed: the class is then keyed by all its code."""
        implicit = self._implicit_code_parts(carrier, func_name, owner_code)
        if implicit is None:
            return None
        parts = [
            f"argclass:{label}:{h}"
            for label, h in self._classes.class_parts(carrier, func_name, owner_code=owner_code, by_name=True)
        ]
        parts.extend(implicit)
        met = _LIBRARY_CODE_MET.get()
        if met is not None:
            # Its bases of a library's run as the full fold's would: their
            # library's version is keyed.
            for base in class_mro(carrier):
                if base is not object and not self._is_user_instance_class(base):
                    met[id(base)] = base
        env |= self._carrier_environment_reads(carrier)
        lookups = self.carrier_lookups(carrier)
        if lookups:
            pending = CARRIER_LOOKUPS.get()
            if pending is not None:
                pending.extend(lookups)
            self._warn_untrackable_in_carrier_once(carrier, lookups, func_name, param)
        self._warn_ambient_in_carrier_once(carrier, func_name, param)
        return parts

    def _note_accepted(self, carrier: type) -> None:
        """Note *carrier*'s code as folded by the key being built
        (`carrier_parts`'s *accept_code*, `codes_now`), as its full fold
        notes it. What its code reads is folded on a miss, before the body
        (`CallRunner._watch_carried_reads`)."""
        codes_now([carrier])

    def _implicit_code_parts(self, carrier: type, func_name: str, owner_code: Any) -> list[str] | None:
        """Key parts for the functions an instance of *carrier* runs without
        a call naming them (`implicit_access_functions`: property getters,
        the dunder methods an operator or a builtin runs), each folded as a
        function an argument carries is -- its code and the user code it
        names, what it reads, what it captured -- and the helpers they
        reach: what `trace_items.keyed_without_its_code` leaves of the
        class's code that hashing an instance can run. None when one has
        no code surface."""
        functions = [fn for fn in implicit_access_functions(carrier) if is_user_code_object(fn)]
        parts: list[str] = []
        for fn in functions:
            digest = self._code.code_surface_hash(fn)
            if digest is None:
                return None
            parts.append(f"implicit:{carrier_name(fn)}:{digest}")
            parts.extend(self._carrier_read_global_parts(fn, func_name, owner_code))
            parts.extend(self._function_capture_parts(fn))
        if functions:
            digests = self._values.reached_helper_digests(functions)
            if digests:
                payload = ",".join(f"{q}={d}" for q, d in sorted(digests.items()))
                parts.append(f"implicit-helpers:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}")
        return parts

    def _verify_carrier(self, carrier: Any, func_name: str, param: str | None, owner_code: Any, entry: tuple) -> None:
        """Fold again behind a reuse, and say when it differs."""
        own_env: set = set()
        cap, parts = class_memo.captured(
            lambda: self._user_carrier_parts_now(carrier, func_name, param, owner_code, own_env)
        )
        class_memo.STATS["verified"] += 1
        if (
            tuple(parts) != entry[2]
            or frozenset(own_env) != entry[3]
            or cap is None
            or cap.ledger != entry[1].ledger
            or cap.watch.keys() != entry[1].watch.keys()
            or cap.lookups != entry[1].lookups
            or cap.classes != entry[1].classes
            or cap.reads.keys() != entry[1].reads.keys()
        ):
            raise class_memo.ClassMemoMismatch(
                f"the remembered fold of {attribute_or(carrier, '__qualname__')} for {func_name} differs from folding it again"
            )

    def _carrier_reports(self, carrier: type) -> list:
        """The analyses of *carrier*'s methods: the helpers they resolved are
        read by its fold, and watched with it."""
        reports = []
        for member in class_surface_functions(carrier):
            if is_user_code_object(member):
                reports.append(get_analyzer().analyze_reached(member))
        return reports

    def _user_carrier_parts_now(
        self, carrier: Any, func_name: str, param: str | None, owner_code: Any, env: set
    ) -> list[str]:
        """`_user_carrier_parts`, folded now."""
        parts = self._carrier_read_global_parts(carrier, func_name, owner_code)
        parts.extend(self._carrier_capture_parts(carrier))
        parts.extend(self._function_capture_parts(carrier))
        parts.extend(self._carrier_helper_parts(carrier, owner_code))
        env |= self._carrier_environment_reads(carrier)
        lookups = self.carrier_lookups(carrier)
        if lookups:
            pending = CARRIER_LOOKUPS.get()
            if pending is not None:
                pending.extend(lookups)
            self._warn_untrackable_in_carrier_once(carrier, lookups, func_name, param)
        self._warn_ambient_in_carrier_once(carrier, func_name, param)
        return parts

    def _carrier_helper_parts(self, carrier: Any, owner_code: Any) -> list[str]:
        """Key parts for the helpers the code *carrier* runs reaches, when
        no trace of the call will check them: with ``CASH_TRACE=0``, for a
        coroutine, and for a generator, whose body runs after the call
        (`HELD_BY_NAME`, off for those and for the check an entry stored
        without a trace carries).

        Its code is keyed by what it loads by name
        (`CodeSurface.code_surface_hash`), which misses a helper reached
        through a module (``H.helper(x)``) or another method of ``self``:
        an edit to it was served the old result unless the call's trace
        caught it. The purity walk of each of its functions finds them
        (`GlobalValues.reached_helper_digests`), as it does for the cached
        function's own helpers. With a trace this is left out: the trace
        names every function the call ran and checks its code on a lookup.
        """
        if held_by_name() and not (
            isinstance(owner_code, types.CodeType) and owner_code.co_flags & inspect.CO_COROUTINE
        ):
            return []
        functions = _carrier_functions(carrier, class_surface_functions)
        if not functions:
            return []
        digests = self._values.reached_helper_digests(functions)
        if not digests:
            return []
        payload = ",".join(f"{q}={d}" for q, d in sorted(digests.items()))
        return [f"helpers:{carrier_name(carrier)}:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"]

    def _carrier_capture_parts(self, carrier: Any) -> list[str]:
        """Key parts for what the functions of a class *carrier* captured: a
        class made inside a factory (``make_lookup(table)``) reads ``table``
        from a closure cell in ``__getitem__``, ``__len__`` or a property,
        which Python calls without the body naming them. Watched like a
        helper's captures (`HelperIdentity.identity`)."""
        if not isinstance(carrier, type):
            return []
        return [
            f"captures:{fn.__qualname__}:{self._values.helper_identity(fn)}"
            for fn in self._capturing_functions(carrier)
        ]

    def _function_capture_parts(self, carrier: Any) -> list[str]:
        """Key parts for what a callable *carrier* was built with besides
        what the value channel hashes: ``make(3)`` and ``make(4)`` return
        one code reading ``k`` from a cell, and key apart by it; so do two
        pipelines whose inner function was built with another value, a
        function with another attribute stored on it (``fn.k``), and two
        ``lru_cache`` wrappers over such functions
        (`HelperIdentity.callable_state`, one answer wherever a callable is
        held). The instance a bound method is bound to and what a partial
        binds are the value channel's (`ArgHasher`), so the function under
        them is what is asked about here."""
        if isinstance(carrier, type):
            return []
        target = unwrap_partials(carrier)
        target = plain_getattr(target, "__func__", target)
        only_defaults = False
        if type(target) is types.FunctionType:
            only_defaults = not target.__closure__ and not target.__dict__
            if only_defaults and not _callable_defaults(target):
                return []
        elif plain_getattr(target, "__wrapped__", None) is None:
            return []
        try:
            return [f"captures:{carrier_name(carrier)}:{self._values.callable_state(target)}"]
        except KeyBuildFailed as e:
            if only_defaults and e.code == "KEY-UNHASHABLE-DEFAULT":
                # Asked only for what a default was built with, and a
                # default has no hash: the code surface keys it by its
                # value-based repr, or refuses the key itself
                # (`CodeSurface._unpicklable_identity`).
                return []
            raise

    def _capturing_functions(self, cls: type) -> tuple:
        """The functions of *cls* (`class_surface_functions`) with a closure
        cell of their own, per class while its MRO namespaces keep their
        sizes: asked for every user class reached, on every call."""
        mro = class_mro(cls)
        entry = self._capturing_memo.get(cls)
        if entry is not None and list(map(len, entry[0])) == entry[1]:
            return entry[2]
        found = tuple(
            fn
            for fn in class_surface_functions(cls)
            if getattr(fn, "__closure__", None) and any(n not in CLASS_BODY_CELLS for n in fn.__code__.co_freevars)
        )
        namespaces = tuple(class_dict(k) for k in mro)
        self._capturing_memo[cls] = (namespaces, list(map(len, namespaces)), found)
        return found

    def _carrier_environment_reads(self, carrier: Any) -> set:
        """The environment reads (`cash.effects.environment_input`) of the
        code *carrier* runs: a function's and its helpers', every function
        of a class's (`class_surface_functions`). A value-reached function
        reading ``os.environ["MODE"]`` -- a handler in a dispatch table, a
        property of a settings object -- kept the first value's result."""
        found: set = set()
        for fn in _carrier_functions(carrier, class_surface_functions):
            try:
                found |= get_analyzer().analyze_reached(fn).environment_reads
            except Exception:  # noqa: BLE001 - fails closed: the reads fold raises for what cannot be walked
                continue
        return found

    def _warn_ambient_in_carrier_once(self, carrier: Any, func_name: str = "?", param: str | None = None) -> None:
        """KEY-AMBIENT-READ, once, for the clock or a fresh id read by code a
        call runs without naming it: a function reached as data (a handler
        in a table, a step in a list) or a property or dunder method of an
        object the call is given or reads (`implicit_access_functions`).

        Its result is frozen like the same read in the body, which warns;
        an ordinary method of a class is left out, which the call may never
        run."""
        if _EXPLAINING.get():
            return
        for fn in _carrier_functions(carrier, implicit_access_functions):
            mark = (id(fn.__code__), func_name, "ambient")
            if mark in self._warned_untrackable_carrier:
                continue
            self._warned_untrackable_carrier.add(mark)
            try:
                ambient = [i for i in get_analyzer().analyze_reached(fn).issues if i.kind == ISSUE_AMBIENT_READ]
            except Exception:  # noqa: BLE001 - fails closed: never break a call
                continue
            if not ambient:
                continue
            from .purity_checks import format_issues_summary

            where = f"the argument `{param}` of {func_name}" if param else f"a call of {func_name}"
            what = (
                f"{fn.__qualname__}, reached through {where}, reads ambient state (the clock, the "
                f"environment, a fresh UUID). That value is not part of the cache key, so the first "
                f"call's answer is what every later call gets back.\n{format_issues_summary(ambient)}"
            )
            fix = (
                "pass the value in as an argument so it reaches the cache key. If freezing it is "
                "what you want, say so with `# @cash:assume-safe` on that line, or `with "
                "cash.assume_safe():` around it."
            )
            log_diagnostic(logger, "KEY-AMBIENT-READ", what, fix)
            warn_diagnostic(CashImpurityWarning, "KEY-AMBIENT-READ", what, fix)

    def _carrier_read_global_parts(self, carrier: Any, func_name: str, owner_code: Any) -> list[str]:
        """Key parts for the data a code carrier's functions read: a
        function's or a bound method's through
        `GlobalsFold.fold_passed_function_reads`, a class's through
        `GlobalsFold.class_parts`. *owner_code* is the cached function's
        code, which the drift guard records under.
        """
        if isinstance(carrier, type):
            parts = [
                f"argclass:{label}:{h}"
                for label, h in self._classes.class_parts(carrier, func_name, owner_code=owner_code)
            ]
            seen: set = set()
            helpers = ""
            for member in class_surface_functions(carrier):
                if is_user_code_object(member):
                    helpers = self._globals.fold_passed_helper_reads(
                        member, func_name, helpers, owner_code=owner_code, seen=seen
                    )
            if helpers:
                parts.append(f"argclass:{class_qualname(carrier)}#helpers:{helpers}")
            return parts
        # Under a partial (`apply(partial(price, k=1), x)`), the function it
        # calls: its code was keyed (`CodeSurface._code_surface_own`), and
        # what that code reads was not.
        fn = unwrap_partials(carrier)
        fn = plain_getattr(fn, "__func__", fn)
        if type(fn) is not types.FunctionType:
            return []
        digest = self._globals.fold_passed_function_reads(fn, func_name, owner_code)
        return [f"argglobal:{getattr(fn, '__qualname__', '?')}:{digest}"] if digest else []


_MISSING = object()

#: The classes a library lets a project register accessors or namespaces on,
#: per top-level package: a frame argument reaches its columns
#: (``df["a"].money``) and expressions (``pl.col("a").money``) too.
_ACCESSOR_FAMILIES = {
    "pandas": ("DataFrame", "Series", "Index"),
    "polars": ("DataFrame", "LazyFrame", "Series", "Expr"),
}


def _accessor_classes(cls: type) -> list[type]:
    """*cls*, and the classes of its library's accessor family that are loaded."""
    top = (plain_getattr(cls, "__module__", None) or "").partition(".")[0]
    family = _ACCESSOR_FAMILIES.get(top)
    module = sys.modules.get(top) if family else None
    if module is None:
        return [cls]
    found = [cls]
    for name in family:
        sibling = getattr(module, name, None)
        if isinstance(sibling, type) and sibling not in found:
            found.append(sibling)
    return found


#: (the accessor libraries' modules as loaded, their classes); see
#: `loaded_accessor_classes`.
_LOADED_FAMILY: list = [(), ()]


def loaded_accessor_classes() -> tuple[type, ...]:
    """The classes of every accessor family whose library is loaded, the same
    tuple object while the same modules are loaded."""
    modules = tuple(sys.modules.get(top) for top in _ACCESSOR_FAMILIES)
    seen_modules, classes = _LOADED_FAMILY
    if len(seen_modules) == len(modules) and all(map(operator.is_, seen_modules, modules)):
        return classes
    found: list[type] = []
    for module, family in zip(modules, _ACCESSOR_FAMILIES.values()):
        if module is None:
            continue
        for name in family:
            cls = getattr(module, name, None)
            if isinstance(cls, type):
                found.append(cls)
    classes = tuple(found)
    _LOADED_FAMILY[:] = [modules, classes]
    return classes


def _code_scopes(code: types.CodeType):
    """*code* and the code objects nested in it (comprehensions, lambdas)."""
    yield code
    for const in code.co_consts or ():
        if isinstance(const, types.CodeType):
            yield from _code_scopes(const)


def installed_user_code(attr: Any) -> list[Any]:
    """The user code a class attribute *attr* stands for: a function or class
    of the user's itself, what a ``staticmethod``, ``classmethod`` or
    ``property`` wraps, or the functions and classes a library descriptor
    holds (pandas' accessor keeps the registered class in ``_accessor``)."""
    if isinstance(attr, (staticmethod, classmethod)):
        attr = attr.__func__
    if isinstance(attr, property):
        candidates = [attr.fget, attr.fset, attr.fdel]
    elif issubclass(type(attr), (types.FunctionType, type)):
        candidates = [attr]
    else:
        held = plain_getattr(attr, "__dict__", None)
        candidates = list(held.values()) if isinstance(held, dict) else []
    return [c for c in candidates if issubclass(type(c), (types.FunctionType, type)) and defined_in_user_code(c)]


def _callable_defaults(fn: types.FunctionType) -> bool:
    """Does *fn* have a parameter default that is a callable or may hold
    one (anything but a number, a string and the like)? Its code is keyed
    with its name; what such a default was built with is not."""
    defaults = fn.__defaults__
    if defaults and any(type(d) not in CODELESS_PRIMS for d in defaults):
        return True
    kwdefaults = fn.__kwdefaults__
    return bool(kwdefaults) and any(type(d) not in CODELESS_PRIMS for d in kwdefaults.values())


def _carrier_functions(carrier: Any, of_class: Any) -> list[types.FunctionType]:
    """The user functions *carrier* runs: itself (under a partial or bound,
    its function), or for a class those *of_class* lists."""
    if isinstance(carrier, type):
        return [fn for fn in of_class(carrier) if is_user_code_object(fn)]
    fn = unwrap_partials(carrier)
    fn = plain_getattr(fn, "__func__", fn)
    return [fn] if type(fn) is types.FunctionType and is_user_code_object(fn) else []


def _own_methods(cls: type) -> dict[str, types.FunctionType]:
    """``qualname -> function`` for the plain methods *cls* and its bases
    define, whose first parameter is an instance of *cls* when called on one."""
    found: dict[str, types.FunctionType] = {}
    for klass in class_mro(cls):
        for member in class_dict(klass).values():
            # The function a ``functools.wraps`` decorator wraps (sklearn's
            # ``_fit_context``) shares the wrapper's name and is the one
            # that holds the lookup: the innermost layer stands for the name.
            layers: dict[str, types.FunctionType] = {}
            depth = 0
            while type(member) is types.FunctionType and depth < 100:
                layers[member.__qualname__] = member
                member = plain_getattr(member, "__wrapped__", None)
                depth += 1
            for name, fn in layers.items():
                found.setdefault(name, fn)
    return found


def _named_method(own: dict[str, types.FunctionType], issue: PurityIssue) -> types.FunctionType | None:
    """The method of *own* the finding *issue* is in. A finding names it
    with its module in front (`PurityIssue.where`), spelled as the file is
    for a script's ``__main__``, and gives its file."""
    where = issue.where
    for qualname, fn in own.items():
        if (where == qualname or where.endswith("." + qualname)) and (
            not issue.filename or issue.filename == fn.__code__.co_filename
        ):
            return fn
    return None


#: code object -> {file line: does every run-time lookup on it dispatch on
#: the method's own instance}; see `_dispatches_on_own_instance`.
_SELF_DISPATCH: LruMemo[types.CodeType, dict[int, bool]] = LruMemo(CODE_OBJECTS)


def _dispatches_on_own_instance(method: types.FunctionType, line: int) -> bool:
    """Does every call on file *line* of *method* that picks code by a
    run-time name pick a method of the instance it was called on:
    ``getattr(self, name)(...)``, or a local only ever bound from
    ``getattr(self, name)``, with ``self`` never rebound?"""
    code = method.__code__
    lines = _SELF_DISPATCH.get(code)
    if lines is None:
        lines = _self_dispatch_lines(method)
        _SELF_DISPATCH[code] = lines
    return lines.get(line, False)


def _self_dispatch_lines(method: types.FunctionType) -> dict[int, bool]:
    code = method.__code__
    if not code.co_argcount:
        return {}
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
    except (OSError, TypeError, SyntaxError, IndentationError):
        return {}
    node = tree.body[0] if tree.body else None
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return {}
    params = [*node.args.posonlyargs, *node.args.args]
    if not params:
        return {}
    me = params[0].arg
    offset = code.co_firstlineno - 1

    def on_me(expr: ast.AST) -> bool:
        return (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == "getattr"
            and len(expr.args) >= 2
            and isinstance(expr.args[0], ast.Name)
            and expr.args[0].id == me
        )

    bound: dict[str, bool] = {}
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)) and sub.id == me:
            return {}
        if isinstance(sub, ast.arg) and sub.arg == me and sub is not params[0]:
            return {}
        if isinstance(sub, (ast.Global, ast.Nonlocal)) and me in sub.names:
            return {}
        if isinstance(sub, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
            value = sub.value
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        ok = isinstance(target, ast.Name) and value is not None and on_me(value)
                        bound[name.id] = bound.get(name.id, True) and ok
        elif isinstance(sub, (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith, ast.comprehension)):
            holders = (
                [sub.target]
                if not isinstance(sub, (ast.With, ast.AsyncWith))
                else [i.optional_vars for i in sub.items if i.optional_vars is not None]
            )
            for holder in holders:
                for name in ast.walk(holder):
                    if isinstance(name, ast.Name):
                        bound[name.id] = False
    verdicts: dict[int, bool] = {}
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        func = sub.func
        if isinstance(func, ast.Call) and isinstance(func.func, ast.Name) and func.func.id == "getattr":
            ok = on_me(func)
        elif isinstance(func, ast.Name) and func.id in bound:
            ok = bound[func.id]
        else:
            continue
        at = sub.lineno + offset
        verdicts[at] = verdicts.get(at, True) and ok
    return verdicts
