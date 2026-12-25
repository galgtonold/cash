"""The part of the statement analysis that reads the live namespace.

Resolving a path argument to its value, reading a user function's source with
``inspect``, recognising an estimator or a pyplot module: everything here needs
the objects the notebook holds, which the pure-AST modules
(:mod:`~cash.analysis.mutations`, :mod:`~cash.analysis.file_effects`,
:mod:`~cash.analysis.aliases`, :mod:`~cash.analysis.callee_effects`,
:mod:`~cash.analysis.object_protocol`) never touch.
"""

from __future__ import annotations

import ast
import builtins
import functools
import inspect
import itertools
import os
import pathlib
import textwrap
import types
from collections.abc import Callable, Container, Iterable, Iterator, Mapping
from typing import Any

from cash._user_attrs import attribute_or, instance_of, is_routine
from cash.builtin_calls import HAND_NOTHING_ON

from .. import source_reads
from .._annotation_refs import signature_of
from .._memo import STATEMENTS, USER_CALLEES, LruMemo
from .._type_memo import class_module
from .._user_attrs import plain_getattr, static_attr, unwrapped
from ..diagnostics import warn_diagnostic
from ..effects import is_open_write_mode
from ..exceptions import SOURCE_RETRIEVAL_ERRORS, CashCacheIneffectiveWarning
from ..install_paths import is_user_code_file
from ..loaded_modules import loaded_module
from ..purity import is_pure
from ..source_reading import own_source, wrapper_layers
from ..tracking.randomness.state import rng_carrier_kind
from .annotations import assume_safe_block_lines, audited_lines
from .ast_util import called_names, parse_cached, resolve_callee, walk_tree
from .callee_effects import (
    all_param_names,
    argument_roots,
    iterated_sources,
    params_mutated_in_function,
    positional_param_names,
    read_by_helpers,
    resolve_function_def,
    scope_locals,
    source_called_names,
    source_global_rebinds,
    statement_calls,
)
from .file_effects import (
    READ_TEXT_MARKERS,
    REPEATABILITY_ACCUMULATING,
    REPEATABILITY_REPLACING,
    WRITE_TEXT_MARKERS,
    call_changes_files,
    call_repeatability,
    get_base_name,
    locally_opened_handles,
)
from .handed_callables import handed_callable_values, iteration_bindings
from .mutations import MUTATING_METHODS, RECEIVER_READONLY_WRITE_METHODS, chain_is_pure
from .read_only_callees import (
    ESTIMATOR_READ_ARGUMENTS,
    ESTIMATOR_READING_METHODS,
    NOT_A_LITERAL,
    cross_validation_reads_its_arguments,
    estimator_reads_its_arguments,
    estimator_stand_in,
    reads_its_arguments_only,
    turns_on_a_write,
)
from .scope_model import bound_names

__all__ = [
    "bound_to_state",
    "statement_calls_user_writer",
    "statement_calls_through_ctypes",
    "statement_user_writer_call",
    "code_waived_lines",
    "statement_starting_workers",
    "user_callee_starting_workers",
    "user_callee_writing_files",
    "resolve_literal_path",
    "statement_written_paths",
    "statement_removed_paths",
    "statement_read_paths",
    "LISTING_TEXT_MARKERS",
    "resolve_path_list",
    "statement_saves_current_pyplot_figure",
    "statement_user_pyplot_call",
    "user_callee_using_pyplot",
    "capturable_globals",
    "notebook_global_rebinds",
    "bare_call_argument_names",
    "bare_call_arguments",
    "call_argument_names",
    "call_arguments",
    "is_estimator",
    "fits_its_receiver",
    "call_only_reads",
    "handed_through_items",
    "proven_unchanged",
    "users_method_call",
]


def statement_calls_user_writer(
    code: str,
    namespace: "Mapping[str, Any] | None",
    tree: "ast.Module | None" = None,
    *,
    appends: bool = True,
) -> str | None:
    """The user function that writes files when *code* runs, or None.

    :func:`statement_writes_files` reads the statement's own text, so
    ``save_png(kind, path)`` -- whose ``fig.savefig`` sits in the helper's
    body -- is not a writer to it. The same call judged by
    :func:`user_callee_writing_files` is.

    Both spellings of a call into user code are resolved: a bare
    ``save_png(...)``, and ``helpers.save_png(...)`` through a module. The
    second is how a function in the user's PROJECT is normally reached, and
    it used to be skipped -- only ``ast.Name`` callees were offered to the
    predicate, so four project-module exports were all cached and a
    deleted deliverable did not come back. The analysis was never the
    problem; it was simply never asked.

    Attribute chains are followed only through MODULES
    (``helpers.io.save(...)``), never through an arbitrary object. Resolving
    ``obj.method`` would mean ``getattr`` on a value, which runs a property's
    body if the attribute happens to be one -- executing user code to decide
    whether user code may be cached. A writer reached as a method on an
    instance is therefore still not seen; that is a narrower gap, and closing
    it needs a way to look up the attribute without evaluating it.

    Without *appends*, a function that only appends to files is not a
    writer (see :func:`user_callee_writing_files`).
    """
    found = statement_user_writer_call(code, namespace, tree, appends=appends)
    return found[1] if found else None


def statement_user_writer_call(
    code: str,
    namespace: "Mapping[str, Any] | None",
    tree: "ast.Module | None" = None,
    *,
    appends: bool = True,
) -> tuple[str, str] | None:
    """``(callee as spelled, writing function)`` for the first call in *code*
    into user code that writes files, or None.

    The spelling is what the statement says (``tl.export``), for a reason the
    user can find in their cell; the writing function is where the write is,
    which may be a helper that one calls. :func:`statement_calls_user_writer`
    is the same question without the spelling.
    """
    if not namespace or "(" not in code:
        return None
    calls = _calls(code) if tree is None else tuple(n for n in walk_tree(tree) if isinstance(n, ast.Call))
    bound = _bindings(code) if tree is None else iteration_bindings(tree)
    for node in calls:
        found = user_callee_writing_files(resolve_callee(node.func, namespace), appends=appends)
        if found:
            return ast.unparse(node.func), found
        if node.args or node.keywords or not isinstance(node.func, ast.Name) or node.func.id in bound:
            # ``map(save, xs)``, ``s.apply(save)``, ``s.apply(lambda v:
            # save(v))``: the callee calls what it is handed, as a call by
            # name does. ``[f() for f in fns]``, ``ops[key]()``,
            # ``bus.emit()``: what is called is read out of what it holds.
            for value, function in _handed_functions(node, namespace, bound):
                found = user_callee_writing_files(function, appends=appends)
                if found:
                    return plain_getattr(value, "__name__", None) or ast.unparse(node.func), found
    return None


#: A user function's file and code object -> the lines of its body waived by
#: ``# @cash:assume-safe`` or ``with cash.assume_safe():``, numbered as its
#: frames number them, and whether the waiver is on its ``def`` line.
_waived_lines_cache: LruMemo[tuple[str, types.CodeType], tuple[frozenset[int], bool]] = LruMemo(USER_CALLEES)


def code_waived_lines(code_obj: types.CodeType) -> tuple[frozenset[int], bool]:
    """``(waived lines, whole body)`` of the user function running *code_obj*:
    the lines a waiver covers, in the file's numbering (``frame.f_lineno``),
    and whether the waiver is on its ``def`` line. Empty for code cash does
    not read (no source, not the user's)."""
    memo_key = (code_obj.co_filename, code_obj)
    source_reads.note_object(code_obj)  # before the memo: a walk that finds it there read it all the same
    known = _waived_lines_cache.get(memo_key)
    if known is not None:
        return known
    verdict: tuple[frozenset[int], bool] = (frozenset(), False)
    if is_user_code_file(code_obj.co_filename):
        try:
            source = textwrap.dedent(own_source(code_obj))
            waived, whole = audited_lines(source) if "@cash:" in source else (frozenset(), False)
            if "with" in source:
                waived = waived | assume_safe_block_lines(ast.parse(source))
            first = code_obj.co_firstlineno - 1
            verdict = (frozenset(first + line for line in waived), whole)
        except (*SOURCE_RETRIEVAL_ERRORS, SyntaxError, ValueError):
            pass
    _waived_lines_cache[memo_key] = verdict
    return verdict


def statement_handed_callables(code: str, namespace: "Mapping[str, Any] | None") -> list[Any]:
    """The callables of the user's the calls in *code* run without naming
    them (`handed_callable_values`): ``s.apply(save)``, ``[f() for f in
    fns]``, ``bus.emit()`` running what ``bus`` holds."""
    if not namespace or "(" not in code:
        return []
    bound = _bindings(code)
    out: dict[int, Any] = {}
    for node in _calls(code):
        if node.args or node.keywords or not isinstance(node.func, ast.Name) or node.func.id in bound:
            for value in handed_callable_values(node, namespace, bound):
                out.setdefault(id(value), value)
    return list(out.values())


def _handed_functions(
    node: ast.Call, namespace: "Mapping[str, Any]", bound: "Mapping[str, tuple[ast.expr, ...]] | None"
) -> list[tuple[Any, Any]]:
    """``(callable, the function calling it runs first)`` for what *node* is
    handed (`handed_callable_values`), once per function: the same method
    of each of many objects (``r.value() for r in rows``) is read once."""
    out: dict[int, tuple[Any, Any]] = {}
    for value in handed_callable_values(node, namespace, bound):
        function = _function_called(value)
        out.setdefault(id(function), (value, function))
    return list(out.values())


def _function_called(value: Any) -> Any:
    """The function calling *value* runs first: a method's function, a
    class's ``__init__``, a callable object's ``__call__``; *value* itself
    for anything else."""
    if type(value) is types.MethodType:
        return value.__func__
    if type(value) is types.FunctionType or not callable(value):
        return value
    owner = value if isinstance(value, type) else type(value)
    try:
        return static_attr(owner, "__init__" if isinstance(value, type) else "__call__")
    except AttributeError:
        return value


@functools.lru_cache(maxsize=STATEMENTS)
def _bindings(code: str) -> dict[str, tuple[ast.expr, ...]]:
    """`iteration_bindings` of *code*; read them, never change them.
    Memoised by the text, as `_calls`."""
    try:
        return iteration_bindings(ast.parse(code))
    except SyntaxError:
        return {}


@functools.lru_cache(maxsize=STATEMENTS)
def _calls(code: str) -> tuple[ast.Call, ...]:
    """The calls in *code*, in walk order; read them, never change them.

    Memoised by the text: the upstream check asks about every statement
    above the cell on every run. The callees are still resolved on every
    question, since a name can be rebound.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ()
    return tuple(n for n in walk_tree(tree) if isinstance(n, ast.Call))


#: How many user functions one question may follow before cash gives up on
#: telling. Not a depth: every function a call reaches is followed, and a
#: seen set ends call cycles. This only stops a walk that is running away;
#: past it, the call is judged a writer, so its statement runs every time.
_CALLEE_LIMIT = 5_000

#: What a statement's writer is called when cash could not follow all of it.
_TOO_MANY_CALLEES = f"<more than {_CALLEE_LIMIT} functions to follow>"

#: A function's file and code object -> whether its body itself changes a
#: file other than by appending (replaces, deletes, moves, creates one),
#: whether it appends to one, whether it waives any of its lines
#: (``# @cash:assume-safe``, ``with cash.assume_safe():``) and the callee
#: expressions of its calls; None when cash does not look
#: into it (an installed package's code, no source, a body that does not
#: parse). Keyed by the code that RUNS, so a redefined function is read again,
#: and by its file, because code objects compare equal across files: the same
#: function in an installed package and in the user's project must not share
#: a verdict. Only what the
#: body says: the callees are resolved again on every question, because a
#: name the body calls can be rebound, and a verdict memoised with the
#: callee it had then answered for one that was no longer there.
_body_cache: LruMemo[tuple[str, types.CodeType], "tuple[bool, bool, bool, tuple[ast.expr, ...]] | None"] = LruMemo(
    USER_CALLEES
)
#: A miss in `_body_cache`, whose entries may be None.
_NOT_SEEN = object()


def _read_body(func: types.FunctionType) -> "tuple[bool, bool, bool, tuple[ast.expr, ...]] | None":
    """What *func*'s own source says: see :data:`_body_cache`."""
    code_obj = func.__code__
    if not is_user_code_file(code_obj.co_filename):
        return None
    try:
        source = textwrap.dedent(own_source(func))
    except (OSError, TypeError):
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    handles = frozenset(locally_opened_handles(tree))
    calls = [node for node in walk_tree(tree) if isinstance(node, ast.Call)]
    # ``# @cash:assume-safe`` on a write, or ``with cash.assume_safe():``
    # around it, is the user's word that skipping it on a hit is fine; on the
    # ``def`` line it covers the whole body. In a helper it covers every
    # caller, as it does for the analyzer's other findings.
    waived, whole_body = audited_lines(source) if "@cash:" in source else (frozenset(), False)
    if "with" in source:
        waived = waived | assume_safe_block_lines(tree, func)
    if whole_body:
        calls = []
    elif waived:
        # A waived call to another helper waives what that helper writes.
        calls = [node for node in calls if node.lineno not in waived]
    verdicts = {call_repeatability(node, handles) for node in calls}
    appends = REPEATABILITY_ACCUMULATING in verdicts
    # Not only a write that provably replaces its file: ``p.touch()``,
    # ``p.unlink()``, ``os.remove(p)``, ``shutil.move(a, b)`` change the
    # folder as much, and a hit that skipped them left a marker file missing
    # or a stale one in place. Only a provable append stays apart.
    replaces = REPEATABILITY_REPLACING in verdicts or any(
        call_changes_files(node) and call_repeatability(node, handles) != REPEATABILITY_ACCUMULATING for node in calls
    )
    # One of each spelling, and only the ones a name lookup can resolve
    # (``helper``, ``module.helper``): ``df.assign(...)`` ten times over is
    # one lookup, and ``make()(...)`` resolves to nothing at all.
    callees: dict[tuple[str, ...], ast.expr] = {}
    for node in calls:
        parts: list[str] = []
        expr = node.func
        while isinstance(expr, ast.Attribute):
            parts.append(expr.attr)
            expr = expr.value
        if isinstance(expr, ast.Name):
            callees.setdefault((expr.id, *reversed(parts)), node.func)
    return replaces, appends, bool(waived) or whole_body, tuple(callees.values())


def _examined_body(func: Any) -> "tuple[types.FunctionType, bool, bool, bool, tuple[ast.expr, ...]] | None":
    """``(function, changes a file itself, appends to one itself, waives
    some of its lines, callee expressions)`` for a user function cash can
    read, or None for anything
    else: not a Python function, ``@pure``, from an installed package, or
    without source."""
    if type(func) is not types.FunctionType:
        func = unwrapped(func) if callable(func) else func
        if type(func) is not types.FunctionType:
            return None
    if is_pure(func):
        return None
    code_obj = func.__code__
    memo_key = (code_obj.co_filename, code_obj)
    source_reads.note_object(func)  # before the memo, as above
    known = _body_cache.get(memo_key, _NOT_SEEN)
    if known is _NOT_SEEN:
        known = _read_body(func)
        _body_cache[memo_key] = known
    if known is None:
        return None
    return func, *known


def user_callee_writing_files(func: Any, *, appends: bool = True) -> str | None:
    """The user function that writes files when *func* is called, or None.

    ``save(fig, "chart.png")``, where ``save`` calls ``fig.savefig``, writes a
    file exactly as the inline ``fig.savefig(...)`` does -- which runs every
    time. Served from the cache instead, the call skipped the write, and a
    Restart & Run All left the deck without its chart. So a
    call into USER code whose body writes a file, directly or through another
    user function it calls, is judged like the write itself.

    A write that replaces a file counts (a chart, an export, a model file),
    and so does an append (``open(p, "a")``, ``to_csv(mode="a")``): an
    experiment log the notebook starts afresh and reads back below loses the
    rows a cache hit skips, in this kernel and in the next process that reads
    it. ``# @cash: assume-safe`` on the statement is the user's word that the
    write may be skipped. Without *appends* only a replacing write counts:
    the upstream replay asks that way, as re-firing an append would write
    its rows twice. Code from an installed package is not looked into: its
    source says nothing about what this call does with the user's files.
    ``@pure`` is the user's word that the function has no effect; it is
    taken.

    Every user function the call reaches is followed, however deep; a seen
    set ends call cycles. Calls were once followed three deep, and a write
    four calls down was cached and skipped on a hit. A walk past
    :data:`_CALLEE_LIMIT` functions is taken for a writer, with a warning:
    the statement runs every time rather than be served without a write.
    """
    return _first_user_callee(
        func,
        lambda current, replaces, appends_itself, waives, callees: replaces or (appends and appends_itself),
        "writes files",
    )


def user_callee_using_pyplot(func: Any) -> str | None:
    """The user function that calls a function of the pyplot module
    (``plt.gca()``, ``plt.gcf()``, ``plt.get_fignums()``, ...) when *func* is
    called, or None.

    ``plt.gca()`` written in a statement is display: it reads pyplot's
    current figure, which no key holds, and runs every time. A helper that
    does the same (``len(plt.gca().lines)``) changes no figure, so the check
    of pyplot's state before and after it sees nothing, and its result was
    served for the drawing of an earlier run. So a call into user code whose
    body calls pyplot, directly or through another user function, is judged
    like the call written in the statement. Followed as
    :func:`user_callee_writing_files` follows a call; ``@pure`` is taken.
    """
    if loaded_module("matplotlib.pyplot") is None:
        # No figure exists for a helper to read before pyplot is imported;
        # one it makes itself is seen by the before-and-after check.
        return None
    return _first_user_callee(func, _calls_pyplot, "uses pyplot")


def _calls_pyplot(
    func: types.FunctionType, replaces: bool, appends_itself: bool, waives: bool, callees: tuple[ast.expr, ...]
) -> bool:
    """Whether *func*'s body calls a function of the pyplot module: through
    the module (``plt.gca``) or a name bound to one of its functions, one it
    imports itself (``import matplotlib.pyplot as mp``), or one a default
    of its holds (``def f(get=plt.gca)``)."""
    names = func.__code__.co_names
    if "matplotlib.pyplot" in names or ("matplotlib" in names and "pyplot" in names):
        return True
    defaults = (*(func.__defaults__ or ()), *(func.__kwdefaults__ or {}).values())
    if any(_is_pyplot_object(value) for value in defaults):
        return True
    namespace = func.__globals__
    for expr in callees:
        if isinstance(expr, ast.Attribute):
            if _receiver_is_pyplot_module(expr.value, namespace):
                return True
        elif isinstance(expr, ast.Name):
            target = namespace.get(expr.id)
            if callable(target) and plain_getattr(target, "__module__", None) == "matplotlib.pyplot":
                return True
    return False


def statement_user_pyplot_call(
    code: str,
    namespace: "Mapping[str, Any] | None",
    tree: "ast.Module | None" = None,
) -> tuple[str, str] | None:
    """``(callee as spelled, function calling pyplot)`` for the first call in
    *code* into user code that calls pyplot (:func:`user_callee_using_pyplot`),
    or None."""
    if not namespace or "(" not in code or loaded_module("matplotlib.pyplot") is None:
        return None
    calls = _calls(code) if tree is None else tuple(n for n in walk_tree(tree) if isinstance(n, ast.Call))
    bound = _bindings(code) if tree is None else iteration_bindings(tree)
    for node in calls:
        # A method of the notebook's own class (``insp.nlines()``) as well.
        callee = resolve_callee(node.func, namespace, modules_only=False)
        if type(callee) is types.MethodType:
            callee = callee.__func__
        found = user_callee_using_pyplot(callee)
        if found:
            return ast.unparse(node.func), found
        # ``nlines(plt)``: user code handed pyplot reads it through a name
        # its body cannot resolve.
        if _hands_pyplot(node, namespace):
            body = _examined_body(callee)
            if body is not None:
                return ast.unparse(node.func), body[0].__name__
        if node.args or node.keywords or not isinstance(node.func, ast.Name) or node.func.id in bound:
            # ``map(nlines, xs)``, ``s.apply(nlines)``: run as a call by name is.
            for value, function in _handed_functions(node, namespace, bound):
                found = user_callee_using_pyplot(function)
                if found:
                    return plain_getattr(value, "__name__", None) or ast.unparse(node.func), found
    return None


def _is_pyplot_object(value: Any) -> bool:
    """Whether *value* is the pyplot module or one of its functions."""
    if issubclass(type(value), types.ModuleType):
        return value.__name__ == "matplotlib.pyplot"
    return callable(value) and plain_getattr(value, "__module__", None) == "matplotlib.pyplot"


def _hands_pyplot(call: ast.Call, namespace: "Mapping[str, Any]") -> bool:
    """Whether *call* passes the pyplot module or one of its functions."""
    args = [*call.args, *(keyword.value for keyword in call.keywords)]
    for arg in args:
        if isinstance(arg, ast.Starred):
            arg = arg.value
        if isinstance(arg, (ast.Name, ast.Attribute)) and _is_pyplot_object(resolve_callee(arg, namespace)):
            return True
    return False


def statement_calls_through_ctypes(
    code: str,
    namespace: "Mapping[str, Any] | None",
    tree: "ast.Module | None" = None,
) -> str | None:
    """The callee, as spelled, of the first call in *code* that reaches C code
    through ctypes -- itself (``libc.fwrite(...)``) or through a user function
    it calls -- or None.

    A foreign function call raises no audit event (only the first lookup of
    a name in a library does), and what C stdio writes no ``open`` event
    reports. A call made through a ctypes library, one of its functions, a
    ctypes library class or the ctypes module itself is taken for a write.
    """
    ctypes = loaded_module("ctypes")
    if ctypes is None or not namespace or "(" not in code:
        return None
    calls = _calls(code) if tree is None else tuple(n for n in walk_tree(tree) if isinstance(n, ast.Call))

    def reaches(exprs: "Iterable[ast.expr]", names: "Mapping[str, Any]") -> bool:
        for expr in exprs:
            while isinstance(expr, ast.Attribute):
                expr = expr.value
            if isinstance(expr, ast.Name) and _is_ctypes_object(names.get(expr.id), ctypes):
                return True
        return False

    for node in calls:
        if reaches((node.func,), namespace):
            return ast.unparse(node.func)
        found = _first_user_callee(
            resolve_callee(node.func, namespace),
            lambda current, replaces, appends_itself, waives, callees: reaches(callees, current.__globals__),
            "calls C code through ctypes",
        )
        if found:
            return ast.unparse(node.func)
    return None


def _is_ctypes_object(value: Any, ctypes: types.ModuleType) -> bool:
    """Whether *value* is the ctypes module, a library loaded through it, a
    foreign function, or a library class (``CDLL``, ``WinDLL``)."""
    if value is ctypes:
        return True
    if isinstance(value, type):
        return issubclass(value, ctypes.CDLL)
    return isinstance(value, (ctypes.CDLL, ctypes._CFuncPtr))


#: Calls that start worker processes, or threads that do not run in the
#: caller's context (``ThreadPoolExecutor`` does: cash copies it). What the
#: work sent there writes, the write observer of the statement does not see.
_WORKER_STARTERS: frozenset[str] = frozenset(
    {"ProcessPoolExecutor", "Pool", "Process", "Parallel", "ThreadPool", "Thread", "get_reusable_executor"}
)


def _worker_starter(expr: ast.expr) -> str | None:
    """The name *expr* calls when it starts workers (`_WORKER_STARTERS`)."""
    name = expr.attr if isinstance(expr, ast.Attribute) else expr.id if isinstance(expr, ast.Name) else None
    return name if name in _WORKER_STARTERS else None


def _starts_workers(
    func: types.FunctionType, replaces: bool, appends_itself: bool, waives: bool, callees: tuple[ast.expr, ...]
) -> bool:
    return any(_worker_starter(expr) for expr in callees)


def user_callee_starting_workers(func: Any) -> str | None:
    """The first user function calling *func* reaches that starts worker
    processes or threads (``ProcessPoolExecutor``, ``multiprocessing.Pool``,
    ``joblib.Parallel``, ``ThreadPool``, ``threading.Thread``), or None. A
    line waived with ``# @cash:assume-safe`` does not count."""
    return _first_user_callee(func, _starts_workers, "starts worker processes")


def statement_starting_workers(
    code: str,
    namespace: "Mapping[str, Any] | None",
    tree: "ast.Module | None" = None,
) -> str | None:
    """What in *code* starts worker processes or threads, itself or in a
    function of the user's it calls (:func:`user_callee_starting_workers`),
    or None. Whatever the work run there writes is invisible to the
    statement's write observer, so a hit could skip it."""
    if "(" not in code:
        return None
    calls = _calls(code) if tree is None else tuple(n for n in walk_tree(tree) if isinstance(n, ast.Call))
    for node in calls:
        started = _worker_starter(node.func)
        if started:
            return started
    if not namespace:
        return None
    for node in calls:
        found = user_callee_starting_workers(resolve_callee(node.func, namespace))
        if found:
            return found
        if node.args or node.keywords:
            for value in handed_callable_values(node, namespace):
                found = user_callee_starting_workers(_function_called(value))
                if found:
                    return found
    return None


def _first_user_callee(
    func: Any,
    test: "Callable[[types.FunctionType, bool, bool, bool, tuple[ast.expr, ...]], bool]",
    does: str,
) -> str | None:
    """The name of the first user function *func* reaches, itself included,
    for which *test* holds, depth first; `_TOO_MANY_CALLEES` past
    :data:`_CALLEE_LIMIT` functions, with a warning saying cash cannot tell
    whether it *does* what is asked."""
    # A ``functools.wraps`` wrapper's own body runs as well as the wrapped
    # function's: each layer is read by its own source.
    roots = [body for layer in wrapper_layers(func) if (body := _examined_body(layer)) is not None]
    if not roots:
        return None
    root = roots[0]
    seen: set[int] = {id(body[0]) for body in roots}
    held = [body[0] for body in roots]  # keeps every examined function alive, so no id is reused
    stack = list(reversed(roots))
    while stack:
        current, replaces, appends_itself, waives, callees = stack.pop()
        if test(current, replaces, appends_itself, waives, callees):
            return current.__name__
        found = []
        for expr in callees:
            # ``helper(...)`` and ``other_module.helper(...)`` alike: a
            # project module's export often hands the write to a sibling
            # module. Attributes are followed through modules only.
            body = _examined_body(resolve_callee(expr, current.__globals__))
            if body is None or id(body[0]) in seen:
                continue
            seen.add(id(body[0]))
            held.append(body[0])
            found.append(body)
        if len(seen) > _CALLEE_LIMIT:
            name = getattr(root[0], "__qualname__", root[0].__name__)
            warn_diagnostic(
                CashCacheIneffectiveWarning,
                "KEY-HELPERS-UNWALKABLE",
                f"cash cannot tell whether {name}() {does}: it reaches more than "
                f"{_CALLEE_LIMIT} functions. A statement calling it runs every time.",
                "If your code really calls this many functions, report it: cash should follow them all.",
            )
            return _TOO_MANY_CALLEES
        # Depth first, in the order the body makes its calls.
        stack.extend(reversed(found))
    return None


# Write-call method forms whose FIRST positional argument (or a common path
# keyword) names the output FILE. Deliberately excludes ``to_sql`` / ``to_gbq``
# / ``to_clipboard`` (no filesystem path), the file-handle methods
# ``write`` / ``writelines`` (the path lives on the ``open()`` that made the
# handle), and ``json``/``pickle`` ``dump`` (path on the nested ``open()``);
# those are recovered from the ``open()`` call in the same statement instead.
_PATH_ARG0_WRITE_METHODS: frozenset[str] = frozenset(
    {
        "to_csv",
        "to_parquet",
        "to_pickle",
        "to_json",
        "to_feather",
        "to_excel",
        "to_hdf",
        "to_stata",
        "savefig",
    }
)


# ``os.<f>(PATH)`` / ``shutil.<f>(PATH)`` calls that make or remove a folder.
_FOLDER_FUNCTIONS: frozenset[str] = frozenset(
    {
        "mkdir",
        "makedirs",
        "rmdir",
        "removedirs",
        "rmtree",
    }
)


# Keyword names that carry the output path across the recognised write calls.
_PATH_KWARG_NAMES: frozenset[str] = frozenset(
    {
        "path",
        "path_or_buf",
        "fname",
        "excel_writer",
        "file",
    }
)


def resolve_literal_path(node: ast.AST, namespace: dict[str, Any] | None) -> str | None:
    """Resolve a call argument to an output-path string, or ``None``.

    Only a string literal, or a simple ``Name`` bound to a ``str`` /
    ``os.PathLike`` in *namespace*, is resolvable. Anything computed — an
    f-string, a ``str.format``, an ``os.path.join``, an attribute — returns
    ``None`` so the caller stays conservative and never skips a writer whose
    target it cannot pin down. *namespace* is an injected argument (kept out of
    the module's global reach), so this function stays a pure function of its
    inputs.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and namespace is not None:
        val = namespace.get(node.id)
        if isinstance(val, str):
            return val
        if isinstance(val, os.PathLike):
            try:
                return os.fspath(val)
            except TypeError:
                return None
    # The spellings notebooks actually use: ``OUT / 'chart.png'``,
    # ``Path(OUT, 'chart.png')``, ``os.path.join(OUT, name)``,
    # ``f'{OUT}/chart.png'``. Once only a literal or a bare name
    # resolved, so ``fig.savefig(OUT / 'chart.png')`` was "unresolvable" and the
    # scope gate never suppressed it: a chart nothing reads was re-drawn for
    # every downstream cell. Each part must itself resolve, so anything
    # genuinely computed still returns None.
    # ``str(OUT / '*.png')``, ``os.fspath(p)``: the same path as text.
    if (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and not isinstance(node.args[0], ast.Starred)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "str")
            or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "fspath"
                and get_base_name(node.func.value) == "os"
            )
        )
    ):
        return resolve_literal_path(node.args[0], namespace)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = resolve_literal_path(node.left, namespace)
        right = resolve_literal_path(node.right, namespace)
        if left is not None and right is not None:
            return os.path.join(left, right)
        return None
    if (
        isinstance(node, ast.Call)
        and not node.keywords
        and node.args
        and (_is_path_constructor(node.func) or _is_os_path_join(node.func))
    ):
        parts = [resolve_literal_path(a, namespace) for a in node.args]
        if all(p is not None for p in parts):
            return os.path.join(*parts)
        return None
    if isinstance(node, ast.JoinedStr) and namespace is not None:
        pieces: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                pieces.append(value.value)
                continue
            if (
                isinstance(value, ast.FormattedValue)
                and value.conversion == -1
                and value.format_spec is None
                and isinstance(value.value, ast.Name)
            ):
                val = namespace.get(value.value.id, _UNBOUND)
                if isinstance(val, (str, int, os.PathLike)) and not isinstance(val, bool):
                    pieces.append(os.fspath(val) if isinstance(val, os.PathLike) else str(val))
                    continue
            return None
        return "".join(pieces)
    return None


_UNBOUND = object()


def _is_os_path_join(func: ast.AST) -> bool:
    """``os.path.join`` / ``path.join`` (``from os import path``)."""
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "join"
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "path"
    )


def _is_path_constructor(func: ast.AST) -> bool:
    """True for a ``Path(...)`` / ``pathlib.Path(...)`` constructor call func."""
    if isinstance(func, ast.Name):
        return func.id == "Path"
    if isinstance(func, ast.Attribute):
        return func.attr == "Path"
    return False


def _call_path_argument(
    call: ast.Call,
    index: int,
    namespace: dict[str, Any] | None,
    kwarg_names: frozenset[str] = frozenset(),
) -> str | None:
    """Resolve the path from *call*'s positional arg *index* or a path keyword."""
    if len(call.args) > index and not isinstance(call.args[index], ast.Starred):
        return resolve_literal_path(call.args[index], namespace)
    for kw in call.keywords:
        if kw.arg and kw.arg in kwarg_names:
            return resolve_literal_path(kw.value, namespace)
    return None


def _write_call_path(
    call: ast.Call,
    namespace: dict[str, Any] | None,
) -> tuple[str | None, bool]:
    """Return ``(resolved_path_or_None, is_path_bearing)`` for one call node.

    ``is_path_bearing`` marks the recognised writer forms whose own arguments
    name the output file. When it is True but the path is ``None`` the path was
    present but not statically resolvable — the caller treats that as "cannot
    verify" and stays conservative.
    """
    func = call.func
    # open(PATH, 'w'|'a'|...) — only a write mode counts.
    if isinstance(func, ast.Name) and func.id == "open":
        if is_open_write_mode(call):
            return _call_path_argument(call, 0, namespace, _PATH_KWARG_NAMES), True
        return None, False
    if isinstance(func, ast.Attribute):
        method = func.attr
        # A folder made or removed -- ``OUT.mkdir()``, ``os.makedirs(OUT)``,
        # ``shutil.rmtree(OUT)``: its effect is the folder. Unresolved, the
        # ``rmtree`` + ``mkdir`` a report cell starts with could never be ruled
        # out as unread, and a cell below it re-ran the whole report after a
        # restart.
        if method in ("mkdir", "rmdir") and not call.args:
            return resolve_literal_path(func.value, namespace), True
        if get_base_name(func.value) in ("os", "shutil") and method in _FOLDER_FUNCTIONS:
            return _call_path_argument(call, 0, namespace, _PATH_KWARG_NAMES), True
        # Path(PATH).write_text(...) / Path(PATH).write_bytes(...)
        if method in ("write_text", "write_bytes"):
            recv = func.value
            if isinstance(recv, ast.Call) and _is_path_constructor(recv.func):
                return _call_path_argument(recv, 0, namespace), True
            return None, True  # receiver path not inline -> unresolvable
        # np.save(PATH, arr) — the path is arg0, but ONLY for a numpy receiver;
        # torch.save(obj, PATH) puts the path second and PIL ``img.save(PATH)``
        # is ambiguous, so a non-numpy ``save`` stays conservative.
        if method == "save":
            base = get_base_name(func.value)
            if base in ("np", "numpy"):
                return _call_path_argument(call, 0, namespace), True
            return None, True
        if method in _PATH_ARG0_WRITE_METHODS:
            return _call_path_argument(call, 0, namespace, _PATH_KWARG_NAMES), True
    return None, False


def statement_written_paths(
    code: str,
    tree: "ast.Module | None" = None,
    namespace: dict[str, Any] | None = None,
) -> set[str] | None:
    """Resolvable output path(s) a file-writing statement writes, or ``None``.

    Extracts the literal / resolvable output path for the common write forms:
    ``df.to_csv(PATH)`` and its ``to_parquet`` / ``to_pickle`` / ``to_json`` /
    ``to_feather`` / ``to_excel`` / ``to_hdf`` siblings, ``savefig(PATH)``,
    ``np.save(PATH, ...)``, ``open(PATH, 'w'|'wb'|'a'|...)``,
    ``Path(PATH).write_text/write_bytes(...)``, and the nested-handle forms
    ``json.dump(obj, open(PATH, ...))`` / ``pickle.dump(obj, open(PATH, ...))``
    (the path comes from the ``open()``), the folder forms (``OUT.mkdir()``,
    ``shutil.rmtree(OUT)``) and file deletions (``PATH.unlink()``,
    ``os.remove(PATH)``; a loop variable over a folder's listing stands for
    that folder).

    Returns the set of resolved paths only when EVERY path-bearing write call in
    the statement resolves to a string literal (or a simple ``Name`` bound to a
    ``str`` / ``os.PathLike`` in *namespace*). Returns ``None`` the moment a path
    is not statically resolvable (f-string, computed expression, unknown name),
    or no path-bearing write call is recognised — so the caller falls through to
    its conservative re-fire behaviour rather than skip a writer whose effect it
    cannot verify. Failure-tolerant: any extraction ambiguity yields ``None``.
    """
    if not any(m in code for m in WRITE_TEXT_MARKERS):
        return None
    if tree is None:
        tree = parse_cached(textwrap.dedent(code))
        if tree is None:
            return None
    paths: set[str] = set()
    saw_path_bearing = False
    listed = _listed_entry_folders(tree, namespace)
    for node in walk_tree(tree):
        if not isinstance(node, ast.Call):
            continue
        resolved, is_path_bearing = _removal_call_path(node, namespace, listed)
        if not is_path_bearing:
            resolved, is_path_bearing = _write_call_path(node, namespace)
        if not is_path_bearing:
            continue
        saw_path_bearing = True
        if resolved is None:
            return None  # a write target we could not pin down -> conservative
        paths.add(resolved)
    if not saw_path_bearing or not paths:
        return None
    return paths


def statement_removed_paths(
    code: str,
    tree: "ast.Module | None" = None,
    namespace: dict[str, Any] | None = None,
) -> set[str] | None:
    """The paths *code* deletes: a file (``os.remove(p)``, ``p.unlink()``),
    the folder a loop over its listing deletes entries of (``for old in
    glob(OUT + '/*.csv'): os.remove(old)``), a folder ``shutil.rmtree`` or
    ``rmdir`` removes. Empty when it deletes nothing, None when a deletion
    does not resolve."""
    if not any(m in code for m in ("remove", "unlink", "rmtree", "rmdir")):
        return set()
    if tree is None:
        try:
            tree = ast.parse(textwrap.dedent(code))
        except (SyntaxError, ValueError):
            return None
    removed: set[str] = set()
    listed = _listed_entry_folders(tree, namespace)
    for node in walk_tree(tree):
        if not isinstance(node, ast.Call):
            continue
        resolved, is_removal = _removal_call_path(node, namespace, listed)
        func = node.func
        if not is_removal and isinstance(func, ast.Attribute) and func.attr in ("rmtree", "rmdir"):
            if get_base_name(func.value) in ("os", "shutil"):
                resolved, is_removal = _call_path_argument(node, 0, namespace, _PATH_KWARG_NAMES), True
            elif not node.args:  # ``Path(OUT).rmdir()``
                resolved, is_removal = resolve_literal_path(func.value, namespace), True
        if not is_removal:
            continue
        if resolved is None:
            return None
        removed.add(resolved)
    return removed


#: ``os.<f>(PATH)`` calls that delete one file.
_FILE_REMOVAL_FUNCTIONS: frozenset[str] = frozenset({"remove", "unlink"})

#: Characters that make a ``glob`` pattern component a wildcard.
_GLOB_MAGIC = ("*", "?", "[")


def _removal_call_path(
    call: ast.Call,
    namespace: dict[str, Any] | None,
    listed: "tuple[dict[str, str], dict[str, str]]",
) -> tuple[str | None, bool]:
    """``(path, is_path_bearing)`` for a call that deletes a file:
    ``PATH.unlink()``, ``os.remove(PATH)`` / ``os.unlink(PATH)``.

    A *PATH* that is an entry of a loop over a folder's listing (*listed*,
    see :func:`_listed_entry_folders`) resolves to that folder: whatever it
    deletes is inside it. ``for old in OUT.glob('*.png'): old.unlink()`` is
    how a chart cell clears its folder before drawing, and unresolved it
    could never be ruled out as unread.
    """
    func = call.func
    if not isinstance(func, ast.Attribute):
        return None, False
    if func.attr in _FILE_REMOVAL_FUNCTIONS and get_base_name(func.value) == "os":
        if not call.args or isinstance(call.args[0], ast.Starred):
            return None, True
        target = call.args[0]
    elif func.attr == "unlink" and not call.args:
        target = func.value
    else:
        return None, False
    folder = _listed_entry(target, namespace, *listed)
    if folder is not None:
        return folder, True
    return resolve_literal_path(target, namespace), True


def _listed_entry(
    node: ast.AST, namespace: dict[str, Any] | None, entries: dict[str, str], names: dict[str, str]
) -> str | None:
    """The folder *node* is an entry of, or ``None``.

    An entry is a loop variable over a listing that yields paths (``p`` in
    ``for p in OUT.glob(...)``; ``e`` or ``e.path`` over ``os.scandir``), or
    a bare name from ``os.listdir(OUT)`` joined back onto that same folder
    (``os.path.join(OUT, name)``, ``Path(OUT, name)``, ``OUT / name``).
    """
    if isinstance(node, ast.Name):
        return entries.get(node.id)
    if isinstance(node, ast.Attribute) and node.attr == "path" and isinstance(node.value, ast.Name):
        return entries.get(node.value.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        parts = [node.left, node.right]
    elif (
        isinstance(node, ast.Call)
        and not node.keywords
        and (_is_path_constructor(node.func) or _is_os_path_join(node.func))
    ):
        parts = list(node.args)
    else:
        return None
    if len(parts) != 2 or not isinstance(parts[1], ast.Name) or parts[1].id not in names:
        return None
    folder = names[parts[1].id]
    base = resolve_literal_path(parts[0], namespace)
    if base is None or os.path.normpath(base) != os.path.normpath(folder):
        return None
    return folder


def _listing_folder(node: ast.AST, namespace: dict[str, Any] | None) -> str | None:
    """The folder whose entries iterable *node* lists, or ``None``.

    ``FOLDER.glob(pattern)`` / ``.rglob(pattern)`` / ``.iterdir()`` with a
    resolvable *FOLDER*, and ``glob.glob(pattern)`` / ``glob.iglob(pattern)``
    with a resolvable pattern (its folder is the part before the first
    wildcard), each optionally inside ``sorted``/``list``/``tuple``. Every
    entry they yield lies inside that folder.
    """
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("sorted", "list", "tuple")
        and len(node.args) == 1
        and not node.keywords
    ):
        return _listing_folder(node.args[0], namespace)
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    method = node.func.attr
    if get_base_name(node.func.value) == "glob":
        if method not in ("glob", "iglob") or not node.args or isinstance(node.args[0], ast.Starred):
            return None
        pattern = resolve_literal_path(node.args[0], namespace)
        if pattern is None:
            return None
        if node.keywords and any(kw.arg in ("root_dir", "dir_fd") for kw in node.keywords):
            return None  # the pattern is relative to another folder
        parts = pattern.replace(os.sep, "/").split("/")
        fixed = []
        for part in parts:
            if any(c in part for c in _GLOB_MAGIC):
                break
            fixed.append(part)
        else:
            fixed = fixed[:-1]  # no wildcard: the pattern names one entry
        folder = "/".join(fixed)
        if not folder:
            return "/" if pattern.startswith("/") else os.curdir
        return folder
    if method in ("glob", "rglob", "iterdir", "walk"):
        return resolve_literal_path(node.func.value, namespace)
    return None


#: Methods that list a folder: ``os.listdir`` / ``os.scandir``,
#: ``glob.glob`` / ``glob.iglob``, ``Path.glob`` / ``rglob`` / ``iterdir``,
#: and ``os.walk`` / ``Path.walk`` (the folder and everything below it).
_LISTING_METHODS: frozenset[str] = frozenset({"listdir", "scandir", "glob", "iglob", "rglob", "iterdir", "walk"})

#: Text a statement that lists a folder contains (see ``_LISTING_METHODS``).
LISTING_TEXT_MARKERS: tuple[str, ...] = ("listdir", "scandir", "glob", "iterdir", "walk")


def _listing_read_folder(call: ast.Call, namespace: dict[str, Any] | None) -> str | None:
    """The folder a listing call (``_LISTING_METHODS``) reads, or ``None``
    when it does not resolve."""
    func = call.func
    if isinstance(func, ast.Attribute) and get_base_name(func.value) == "os":
        if not call.args and not call.keywords:
            return os.curdir
        return _call_path_argument(call, 0, namespace, frozenset({"path", "top"}))
    return _listing_folder(call, namespace)


def _listing_of(node: ast.AST, namespace: dict[str, Any] | None) -> tuple[str, bool] | None:
    """``(folder, yields bare names)`` for a loop's iterable that lists a
    folder, or ``None``: :func:`_listing_folder`, ``os.scandir(FOLDER)``
    (entries) and ``os.listdir(FOLDER)`` (names, relative to FOLDER)."""
    while (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("sorted", "list", "tuple")
        and len(node.args) == 1
        and not node.keywords
    ):
        node = node.args[0]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("listdir", "scandir")
        and get_base_name(node.func.value) == "os"
    ):
        if not node.args and not node.keywords:
            return os.curdir, False  # names relative to the current folder are paths in it
        folder = _call_path_argument(node, 0, namespace, frozenset({"path"}))
        return None if folder is None else (folder, node.func.attr == "listdir")
    folder = _listing_folder(node, namespace)
    return None if folder is None else (folder, False)


def _listed_entry_folders(tree: ast.AST, namespace: dict[str, Any] | None) -> tuple[dict[str, str], dict[str, str]]:
    """``({loop variable: folder}, {loop variable: folder})`` for loops and
    comprehensions over a folder's listing (:func:`_listing_of`): the first
    for listings that yield paths inside the folder, the second for
    ``os.listdir``, which yields names relative to it.

    A name bound anywhere else in the statement -- assigned, a second loop,
    ``with ... as``, a parameter -- is left out: it need not be an entry.
    """
    found: dict[str, tuple[str, bool]] = {}
    loop_targets: set[int] = set()
    unknown: set[str] = set()
    for node in walk_tree(tree):
        if not isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)) or not isinstance(node.target, ast.Name):
            continue
        listing = _listing_of(node.iter, namespace)
        name = node.target.id
        if listing is None or found.get(name, listing) != listing:
            unknown.add(name)
            continue
        found[name] = listing
        loop_targets.add(id(node.target))
    for node in walk_tree(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load) and id(node) not in loop_targets:
            unknown.add(node.id)
        elif isinstance(node, ast.arg):
            unknown.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            unknown.add(node.name)
        elif isinstance(node, ast.alias):
            unknown.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            unknown.add(node.name)
    known = {name: listing for name, listing in found.items() if name not in unknown}
    return (
        {name: folder for name, (folder, bare) in known.items() if not bare},
        {name: folder for name, (folder, bare) in known.items() if bare},
    )


def _read_call_path(
    call: ast.Call,
    namespace: dict[str, Any] | None,
) -> tuple[str | None, bool]:
    """Return ``(resolved_path_or_None, is_path_bearing)`` for one READ call node.

    Mirror of :func:`_write_call_path` for the recognised file-READ forms:
    ``open(PATH)`` in a non-write mode, ``*.read_csv(PATH)`` / any ``.read_<x>``
    reader, ``np.load(PATH)`` / ``joblib.load(PATH)``, the nested-handle
    ``pickle.load(open(PATH))`` / ``json.load(open(PATH))``, and
    ``Path(PATH).read_text/read_bytes()``, and a folder's listing
    (``os.listdir(DIR)``, ``DIR.glob(...)``: the folder). ``is_path_bearing`` marks a recognised
    reader whose args name an input file; a ``None`` path there means the target
    was present but not statically resolvable (caller stays conservative).
    """
    func = call.func
    # open(PATH) / open(PATH, 'r'|'rb'|...) -- only a NON-write mode counts.
    if isinstance(func, ast.Name) and func.id == "open":
        if is_open_write_mode(call):
            return None, False
        return _call_path_argument(call, 0, namespace, _PATH_KWARG_NAMES), True
    if isinstance(func, ast.Attribute):
        method = func.attr
        # A folder's listing reads the folder: what is written into it
        # changes what the next listing finds.
        if method in _LISTING_METHODS:
            folder = _listing_read_folder(call, namespace)
            if folder is None and method == "walk" and get_base_name(func.value) != "os":
                # `ast.walk(tree)`, `nx.walk(...)`: a walk of no folder.
                return None, False
            return folder, True
        # Path(PATH).read_text(...) / Path(PATH).read_bytes(...)
        if method in ("read_text", "read_bytes"):
            recv = func.value
            if isinstance(recv, ast.Call) and _is_path_constructor(recv.func):
                return _call_path_argument(recv, 0, namespace), True
            return None, True
        # np.load / numpy.load / joblib.load(PATH); pickle/json.load(open(PATH)).
        if method == "load":
            base = get_base_name(func.value)
            if call.args and isinstance(call.args[0], ast.Call):
                inner = call.args[0]
                if isinstance(inner.func, ast.Name) and inner.func.id == "open":
                    return _call_path_argument(inner, 0, namespace, _PATH_KWARG_NAMES), True
            if base in ("np", "numpy", "joblib"):
                return _call_path_argument(call, 0, namespace), True
            return None, False
        # pandas / polars readers: any ``.read_<fmt>(PATH)`` takes the path arg0.
        if method.startswith("read_"):
            return _call_path_argument(call, 0, namespace, _PATH_KWARG_NAMES), True
    return None, False


def statement_read_paths(
    code: str,
    tree: "ast.Module | None" = None,
    namespace: dict[str, Any] | None = None,
) -> set[str] | None:
    """Resolvable input path(s) a statement READS, or ``None`` when uncertain.

    Companion to :func:`statement_written_paths`, used by the re-execution
    planner to scope file-writer re-firing to writers whose output a downstream
    consumer actually reads. Returns the set of statically
    resolved read paths, an **empty set** when the statement has no path-bearing
    read at all, or ``None`` the moment a recognised reader's path is NOT
    statically resolvable (f-string / computed) -- so the caller treats the read
    set as unknown and never suppresses a writer it cannot prove is unread.
    """
    if not any(m in code for m in READ_TEXT_MARKERS + LISTING_TEXT_MARKERS):
        return set()
    if tree is None:
        tree = parse_cached(textwrap.dedent(code))
        if tree is None:
            return None
    loop_paths = _loop_variable_paths(tree, namespace)
    paths: set[str] = set()
    for node in walk_tree(tree):
        if not isinstance(node, ast.Call):
            continue
        resolved, is_path_bearing = _read_call_path(node, namespace)
        if not is_path_bearing:
            continue
        if resolved is None:
            # ``pd.read_csv(f) for f in FILES``: the elements of FILES.
            arg = node.args[0] if node.args else None
            if isinstance(arg, ast.Name) and arg.id in loop_paths:
                paths.update(loop_paths[arg.id])
                continue
            return None  # a read target we could not pin down -> unknown
        paths.add(resolved)
    return paths


#: A list of more paths than this is not worth listing: the gate stays off.
_PATH_LIST_MAX = 4096


def resolve_path_list(node: ast.AST, namespace: dict[str, Any] | None) -> list[str] | None:
    """The paths in a list, tuple or set of paths, or ``None``.

    A literal display whose every element resolves, a name bound to such a
    list in *namespace*, or either wrapped in ``sorted``/``list``/``tuple``.
    ``pd.concat([pd.read_csv(f) for f in TF])`` used to read as
    unknown, so a cell doing it re-drew an unrelated stale chart above.
    """
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        if len(node.elts) > _PATH_LIST_MAX:
            return None
        out = [resolve_literal_path(e, namespace) for e in node.elts]
        return None if any(p is None for p in out) else out
    if isinstance(node, ast.Name) and namespace is not None:
        val = namespace.get(node.id)
        if not isinstance(val, (list, tuple, set, frozenset)) or len(val) > _PATH_LIST_MAX:
            return None
        out = []
        for v in val:
            if isinstance(v, str):
                out.append(v)
            elif isinstance(v, os.PathLike):
                try:
                    out.append(os.fspath(v))
                except TypeError:
                    return None
            else:
                return None
        return out
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("sorted", "list", "tuple")
        and len(node.args) == 1
    ):
        return resolve_path_list(node.args[0], namespace)
    return None


def _loop_variable_paths(tree: ast.AST, namespace: dict[str, Any] | None) -> dict[str, list[str]]:
    """``{loop variable: the paths it takes}`` for ``for f in FILES`` loops and
    comprehensions whose iterable is a resolvable list of paths."""
    found: dict[str, list[str]] = {}
    unknown: set[str] = set()
    for node in walk_tree(tree):
        if isinstance(node, (ast.For, ast.comprehension)):
            if not isinstance(node.target, ast.Name):
                unknown.update(n.id for n in walk_tree(node.target) if isinstance(n, ast.Name))
                continue
            values = resolve_path_list(node.iter, namespace)
            if values is None:
                unknown.add(node.target.id)
            else:
                found.setdefault(node.target.id, []).extend(values)
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.NamedExpr)):
            # ``f = other`` inside the loop: f is no longer only the list's elements.
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                unknown.update(n.id for n in walk_tree(t) if isinstance(n, ast.Name))
    return {k: v for k, v in found.items() if k not in unknown}


def _receiver_is_pyplot_module(recv: ast.AST, namespace: dict[str, Any] | None) -> bool:
    """True when *recv* is the ``matplotlib.pyplot`` MODULE, not a Figure/Axes.

    ``plt.savefig(...)`` (receiver is the module) saves pyplot's process-global
    current figure; ``fig.savefig(...)`` (receiver is a Figure) is receiver-bound
    and defended elsewhere. The only reliable separator is what the receiver name
    resolves to at runtime, so *namespace* is consulted when available.
    """
    # ``matplotlib.pyplot.savefig(...)`` -- an attribute chain ending in .pyplot.
    if isinstance(recv, ast.Attribute):
        return recv.attr == "pyplot"
    if isinstance(recv, ast.Name):
        if namespace is not None and recv.id in namespace:
            mod = namespace[recv.id]
            # A Figure/Axes has no ``__name__``; the pyplot module's is exact.
            return plain_getattr(mod, "__name__", "") == "matplotlib.pyplot"
        # Namespace unavailable / name not bound: accept the conventional alias
        # as a conservative fallback (everyone imports pyplot as ``plt``).
        return recv.id in ("plt", "pyplot")
    return False


def statement_saves_current_pyplot_figure(
    code: str,
    namespace: dict[str, Any] | None = None,
) -> bool:
    """True when *code* saves pyplot's CURRENT figure via a module-level call.

    ``plt.savefig(path)`` writes whatever figure pyplot's process-global ``Gcf``
    registry holds. Its only variable input is the MODULE ``plt`` -- there is no
    value-level edge from the statement to the figure it saves. So when the
    re-execution planner schedules such a write while the ``plt.subplots()`` /
    ``plt.figure()`` that registered the current figure is NOT scheduled,
    re-running the write makes ``plt.gcf()`` invent a blank default figure and
    flush it over the user's chart -- a silent on-disk wrong answer.

    This isolates that undefended module-level form so the planner can refuse it.
    The receiver-bound ``fig.savefig(path)`` is NOT flagged: it is defended by the
    carrier-history pass (its input ``fig`` is a tracked carrier). Detection is
    namespace-aware where possible and falls back to the conventional ``plt`` /
    ``pyplot`` alias. Failure-tolerant: any parse/analysis error returns False.
    """
    if "savefig" not in code:
        return False
    try:
        tree = ast.parse(textwrap.dedent(code))
    except (SyntaxError, ValueError):
        return False
    for node in walk_tree(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "savefig":
            if _receiver_is_pyplot_module(func.value, namespace):
                return True
    return False


def capturable_globals(names, namespace: Mapping[str, Any], simulated: Container[str] = frozenset()) -> frozenset[str]:
    """The *names* that are real notebook variables in *namespace*.

    A name a callee's source mutates is only a variable of the caller's when it
    is bound there: otherwise it is the callee's own module global, or a
    closure cell that never appears in any namespace, and declaring it would
    invent a variable (reconstruction then tries to produce it and re-runs the
    statement). A module is never a value to capture either.

    *simulated* are the variables the upstream simulation has bound above
    the statement that the kernel may not hold (after a restart it holds
    none): bound there, a name is the notebook's variable as much as one the
    kernel holds.
    """
    return frozenset(
        n
        for n in names
        if (n in namespace and not instance_of(namespace[n], types.ModuleType))
        or (n in simulated and n not in namespace)
    )


def notebook_global_rebinds(
    tree: ast.AST | None, resolve_source, namespace: Mapping[str, Any], simulated: Container[str] = frozenset()
) -> frozenset[str]:
    """Names a function defined in the notebook binds under ``global`` when
    *tree* calls it, directly or through other notebook functions.

    Such a name is the notebook's variable whether or not it is bound yet:
    the function's globals are the namespace (*namespace* itself). The first
    run of ``def setw(): global w; w = ...`` + ``setw()`` is the one that
    creates ``w``, which :func:`capturable_globals` cannot see.

    A function the kernel does not hold that the upstream simulation bound
    above the statement (*simulated*) is the notebook's too: its ``def`` is
    one of the notebook's statements.
    """
    out: set[str] = set()
    seen: set[str] = set()
    pending = list(called_names(tree))
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in namespace:
            if plain_getattr(namespace[name], "__globals__", None) is not namespace:
                continue
        elif name not in simulated:
            continue
        try:
            source = resolve_source(name)
        except SOURCE_RETRIEVAL_ERRORS:
            continue
        if source:
            out |= source_global_rebinds(source)
            pending.extend(source_called_names(source))
    return frozenset(out)


#: Types a call cannot change in place.
_IMMUTABLE_ARGUMENT_TYPES = (int, float, complex, str, bytes, bool, type(None), frozenset, tuple, range)


def bare_call_argument_names(tree: ast.Module | None) -> frozenset[str]:
    """Every plain name a bare expression statement hands straight to its call,
    live or not: `bare_call_arguments` without the namespace filter."""
    if tree is None:
        return frozenset()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            names.update(
                arg.id for arg in [*call.args, *(kw.value for kw in call.keywords)] if isinstance(arg, ast.Name)
            )
    return frozenset(names)


def call_argument_names(tree: ast.Module | None) -> frozenset[str]:
    """Every variable a call in *tree* is handed, live or not:
    `call_arguments` without the namespace filter."""
    if tree is None:
        return frozenset()
    iterated = iterated_sources(tree)
    names: set[str] = set(bare_call_argument_names(tree))
    for call in statement_calls(tree, control_bodies=False):
        for arg in [*call.args, *(kw.value for kw in call.keywords)]:
            names |= argument_roots(arg, iterated)
    return frozenset(names | handed_through_items(tree, iterated))


#: Builtins that read what they are given and change none of it.
_READING_BUILTINS = frozenset({"len", "print", "repr", "str", "type", "id", "isinstance"})

#: Libraries whose objects are read by those builtins without side effects.
#: A class of a notebook's own can do anything in ``__len__`` or ``__repr__``.
_READ_SAFE_LIBRARIES = frozenset({"builtins", "pandas", "numpy"})


def _literal(node: ast.expr):
    """A constant's value, else `NOT_A_LITERAL` (anything at run time)."""
    return node.value if isinstance(node, ast.Constant) else NOT_A_LITERAL


def _reads_only_as_called(call: ast.Call, fn) -> bool:
    """`reads_its_arguments_only` for *fn* called as *call* is written:
    ``np.median(a, overwrite_input=True)`` asks for a write, and so may a
    ``*args`` or ``**kwargs`` whose content the text does not show."""
    open_ended = any(isinstance(arg, ast.Starred) for arg in call.args) or any(kw.arg is None for kw in call.keywords)
    return reads_its_arguments_only(
        fn,
        [_literal(arg) for arg in call.args if not isinstance(arg, ast.Starred)],
        {kw.arg: _literal(kw.value) for kw in call.keywords if kw.arg is not None},
        open_ended=open_ended,
    )


def _only_reads(call: ast.Call, arg_names: list[str], user_ns: dict, *, bound_by_now: bool = True) -> bool:
    """``len(df)``, ``print(arr)``, ``np.quantile(deltas, 0.95)``: the
    unshadowed builtin or a library function that only reads its arguments
    (`reads_its_arguments_only`), on pandas, numpy or builtin values only.

    Such a statement is no candidate for a change in place, so its arguments
    are not fingerprinted before and after: for a frame that is a hash of
    every value, twice, 14 s for ``len(df)`` over 1.7 million rows; for a
    list of 1.7 million values, 38.7 s for an ``np.quantile`` plain Python
    ran in 0.4 s.

    *bound_by_now* says *user_ns* holds every name the call can see when it
    runs. Read before a loop it does not: ``ax`` in ``for ax, col in
    zip(axes, cols): ax.plot(emb[col])`` is bound by the loop itself.
    """
    func = call.func
    root = func
    while isinstance(root, ast.Attribute):
        root = root.value
    if bound_by_now and isinstance(root, ast.Name) and root.id not in user_ns and not hasattr(builtins, root.id):
        # ``seaborn.countplot(data=df)`` with ``seaborn`` never imported:
        # the name fails before any argument is evaluated, let alone changed.
        return True
    if isinstance(func, ast.Name) and func.id in _READING_BUILTINS:
        if func.id in user_ns and user_ns[func.id] is not getattr(builtins, func.id):
            return False
    elif not _reads_only_as_called(call, resolve_callee(func, user_ns)):
        return False
    return all(
        type(user_ns[name]).__module__.partition(".")[0] in _READ_SAFE_LIBRARIES
        for name in arg_names
        if name in user_ns
    )


def bare_call_arguments(tree: ast.Module | None, user_ns: dict) -> frozenset[str]:
    """Names a bare expression statement hands straight to its call, which the
    call could change in place: ``im.add_qc(df)``, ``sc.tl.leiden(hv)``.

    Modules, classes, functions and immutable values are never candidates
    (:func:`call_arguments` is the engines' entry point).
    """
    if tree is None:
        return frozenset()
    names: set[str] = set()
    for node in tree.body:
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
            continue
        call = node.value
        arg_names = [arg.id for arg in [*call.args, *(kw.value for kw in call.keywords)] if isinstance(arg, ast.Name)]
        if _only_reads(call, arg_names, user_ns):
            continue
        names.update(arg_names)
    return _changeable(names, user_ns)


def call_arguments(
    tree: ast.Module | None,
    user_ns: dict,
    resolve_source: Callable[[str], str | None] | None = None,
) -> frozenset[str]:
    """Names a statement's calls could change in place, to watch around it.

    The arguments of a bare call (:func:`bare_call_arguments`), and the
    variables handed to a function of the user's anywhere else in the
    statement: ``summary = add_features(df)``, ``r = work(s.d)``, ``rs =
    [work(d) for d in ds]`` (a change to ``d`` is one to what ``ds``
    holds). A helper that changes its argument and returns a summary
    changes it as much as one that returns nothing, and a hit that
    restored only ``summary`` left ``df`` without its new column.

    Only a function of the user's (:func:`users_callee`) is followed past
    a bare call: a library function whose result is kept (``m =
    np.mean(arr)``, ``X = scaler.transform(df)``) returns its answer
    instead of changing its arguments, and watching it would hash each
    frame it reads twice. Not inside a loop's or a branch's body, which
    the control structure owns.

    The globals a function of the user's it calls hands to such code
    (:func:`callee_handed_globals`: ``def push(x): heapq.heappush(H, x)``)
    are watched too; *resolve_source* reads a function's source (default:
    the function the kernel holds under the name).

    One definition for the runtime (which observes them) and the simulation
    (which reproduces the runtime's verdict), so the two cannot disagree about
    which names are candidates. Modules, classes, functions and immutable
    values are never candidates.
    """
    if tree is None:
        return frozenset()
    names: set[str] = set(bare_call_arguments(tree, user_ns))
    iterated = iterated_sources(tree)
    named_users_calls: list[ast.Call] = []
    source = resolve_source or _live_user_function_source(user_ns)
    for call in statement_calls(tree, control_bodies=False):
        if users_callee(call.func, user_ns):
            if isinstance(call.func, ast.Name) or users_method_call(call, user_ns) is not None:
                named_users_calls.append(call)
        elif not _asks_for_a_write(call, user_ns):
            continue
        for arg in [*call.args, *(kw.value for kw in call.keywords)]:
            names |= argument_roots(arg, iterated) | read_by_helpers(arg, source)
    if named_users_calls:
        names |= _handed_globals(named_users_calls, user_ns, source)
    names |= getter_read_bases(tree, user_ns)
    return _changeable(names | handed_through_items(tree, iterated, source), user_ns)


def getter_read_bases(tree: ast.Module | None, user_ns: Mapping[str, Any]) -> frozenset[str]:
    """The variables whose attribute *tree* reads through a getter of the
    user's: a ``property``, a ``functools.cached_property`` or another
    descriptor whose ``__get__`` the user wrote (``print({lazy.total})``).

    Reading one runs code of the user's handed the object, as a call is:
    a getter that sets ``self._n``, or a ``cached_property`` that stores
    its answer on the object, changes it in place. A hit that skipped the
    read left the object without the change, and a read below computed
    the property again over what changed since (``[16]`` where a plain run
    keeps ``[10]``). Decided by the class alone, not by whether the
    property is filled yet, so the runtime and the simulation, which may
    meet the object in another state, name the same variables. Not inside
    a loop's or a branch's body, which the control structure owns.
    """
    if tree is None:
        return frozenset()
    found: set[str] = set()
    seen: set[tuple[str, str]] = set()

    def visit(node: ast.AST) -> None:
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and (node.value.id, node.attr) not in seen
        ):
            seen.add((node.value.id, node.attr))
            if node.value.id in user_ns and _read_through_users_getter(user_ns[node.value.id], node.attr):
                found.add(node.value.id)
        for field, value in ast.iter_fields(node):
            if isinstance(node, _CONTROL_STATEMENTS) and field in _CONTROL_FIELDS:
                continue
            for child in value if isinstance(value, list) else (value,):
                if isinstance(child, ast.AST) and not isinstance(child, _OWN_SCOPES):
                    visit(child)

    visit(tree)
    return frozenset(found)


_CONTROL_STATEMENTS = (ast.For, ast.AsyncFor, ast.While, ast.If, ast.With, ast.AsyncWith, ast.Try)
_CONTROL_FIELDS = frozenset({"body", "orelse", "finalbody", "handlers"})
_OWN_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _read_through_users_getter(value: Any, attr: str) -> bool:
    """Whether reading *attr* on *value*, an instance, runs a getter of
    the user's found on its class (`getter_read_bases`). Looked up without
    running anything."""
    kind = type(value)
    if issubclass(kind, (type, types.ModuleType)):
        return False
    try:
        held = inspect.getattr_static(kind, attr, _NO_ATTRIBUTE)
    except Exception:  # noqa: BLE001 - fails closed: a class whose lookup raises is watched around the statement
        return True
    if held is _NO_ATTRIBUTE or issubclass(type(held), (types.FunctionType, staticmethod, classmethod)):
        return False
    if issubclass(type(held), property):
        return held.fget is not None and _users_code(held.fget)
    if issubclass(type(held), functools.cached_property):
        return _users_code(held.func)
    getter = inspect.getattr_static(type(held), "__get__", None)
    return type(getter) is types.FunctionType and _users_code(getter)


_NO_ATTRIBUTE = object()


def _live_user_function_source(user_ns: Mapping[str, Any]) -> Callable[[str], str | None]:
    """``name -> source`` for a function of the user's the kernel holds
    under *name*, a dotted one read without running code (`_users_code`),
    else None: no scan of other modules."""

    def resolve(name: str) -> str | None:
        head, *attrs = name.split(".")
        fn = user_ns.get(head)
        for attr in attrs:
            try:
                fn = static_attr(fn, attr)
            except AttributeError:
                return None
        if type(fn) is not types.FunctionType:
            return None
        code = fn.__code__
        source_reads.note_object(fn)  # before the memo, as above
        if code in _USER_SOURCES:
            return _USER_SOURCES[code]
        source = None
        if _users_code(fn):
            try:
                source = own_source(fn)
            except SOURCE_RETRIEVAL_ERRORS:
                source = None
        if len(_USER_SOURCES) >= 8192:
            _USER_SOURCES.clear()
        _USER_SOURCES[code] = source
        return source

    return resolve


#: The source of a function of the user's, by its code object: one
#: ``def`` run once has one text, and a statement calling it asks for it on
#: every run.
_USER_SOURCES: dict[types.CodeType, str | None] = {}


#: Builtins that change nothing they are handed, hand back no part of it to
#: change it through, and hand it to no function (``map`` and ``filter`` are
#: read for theirs, `_maps_a_reading_lambda`), unshadowed.
ARGUMENT_READING_BUILTINS = HAND_NOTHING_ON


def function_handoffs(
    fdef: ast.FunctionDef | ast.AsyncFunctionDef,
    user_ns: Mapping[str, Any],
    resolve_source: Callable[[str], str | None] | None,
    seen: frozenset[str] = frozenset(),
) -> tuple[frozenset[str], frozenset[str]]:
    """``(params, globals)``: the parameters and the free names the body of
    *fdef* hands to code whose effect on them its text cannot decide.

    ``def push(h, x): heapq.heappush(h, x)`` hands ``h``,
    ``def mix(): random.Random(s).shuffle(DECK)`` hands ``DECK``: nothing
    in the text tells a library function that changes what it is handed
    from one that reads it, so a caller watches what it hands such a
    function (a fingerprint before and after), as it watches what it hands
    the library function itself. Handed means: to a library function or a
    method no rule knows to only read (``call_only_reads``, the unshadowed
    reading builtins), as the receiver of a method not known to be pure,
    or to a further function of the user's that hands that parameter on
    (*resolve_source*, followed once per name). What a ``def`` or a
    ``lambda`` in the body would do runs later, if ever, and is left out;
    a lambda handed to a call is followed (``map(lambda v: push(h, v), xs)``).
    """
    return _handoffs(fdef, user_ns, resolve_source, seen, [])


def _handoffs(
    fdef: ast.FunctionDef | ast.AsyncFunctionDef,
    user_ns: Mapping[str, Any],
    resolve_source: Callable[[str], str | None] | None,
    seen: frozenset[str],
    cuts: list[bool],
) -> tuple[frozenset[str], frozenset[str]]:
    """`function_handoffs`, appending to *cuts* when the answer depends on
    *seen*: a call it did not follow because its callee was in *seen*."""
    params, local, iterated, calls, reads, called = _function_shape(fdef)
    # The answer depends on the text and on what the names it reads are
    # bound to (which callee a call reaches, what a global holds), the
    # source of the functions it calls by name included.
    bindings = tuple((name, id(value), type(value)) for name in reads for value in (user_ns.get(name, _UNBOUND),))
    sources = {name: _source_or_none(resolve_source, name) for name in called}
    # And on how names are resolved: two resolvers find the same direct
    # callees and differ below them (one follows a module's imports, one
    # only its own namespace), and an answer kept for one was served to
    # the other in whichever order they asked.
    resolver = _resolver_key(resolve_source)
    # And on *seen* only where a call stopped at a name in it. An answer
    # where none did is the one for every *seen*: kept without it, so the
    # helpers of a chain ``f0 -> f1 -> ... -> fN``, asked for from each of
    # its functions in turn, are followed once and not once per caller.
    whole_key = (fdef, None, resolver, bindings, tuple(sources.values()))
    found = _HANDOFFS.get(whole_key)
    if found is not None:
        return found
    key = (fdef, seen, resolver, bindings, tuple(source for name, source in sources.items() if name not in seen))
    found = _HANDOFFS.get(key)
    if found is not None:
        cuts.append(True)
        return found
    roots: set[str] = set()
    free: set[str] = set()
    own_cuts: list[bool] = []
    for call in calls:
        _call_handoffs(call, local, iterated, user_ns, resolve_source, seen, roots, free, own_cuts)
    free |= {name for name in roots if name not in local}
    found = (frozenset(roots & params), frozenset(free))
    if len(_HANDOFFS) >= _HANDOFFS_KEPT:
        _HANDOFFS.clear()
    if own_cuts:
        cuts.append(True)
        _HANDOFFS[key] = found
    else:
        _HANDOFFS[whole_key] = found
    return found


#: `function_handoffs` answers, by text, resolver and bindings; cleared
#: past `_HANDOFFS_KEPT`, room for a few entries per function of a chain of
#: thousands, asked for from each of them.
_HANDOFFS: dict[tuple, tuple[frozenset[str], frozenset[str]]] = {}
_HANDOFFS_KEPT = 1 << 15
_UNBOUND = object()


def forget_handoffs() -> None:
    """Drop the kept `function_handoffs` answers: a function was bound anew
    or a module reloaded. An answer is kept by its text, its bindings and
    the text of the functions it calls by name; one two calls down, bound
    anew (``leaf`` turned from ``len(h)`` into ``heapq.heappush(h, 1)``),
    changed none of them, and the answer from before was served."""
    _HANDOFFS.clear()
    _CONDITIONAL_HANDOFFS.clear()


def _resolver_key(resolve_source: Callable[[str], str | None] | None) -> Any:
    """What decides the answers of *resolve_source*: its function and the
    namespaces it reads (``partial(_user_source, globals)``, a closure over
    ``user_ns``, a method of an object holding a resolver), not the object
    itself, made anew for each statement."""
    if resolve_source is None:
        return None
    if type(resolve_source) is functools.partial:
        return (resolve_source.func, tuple(map(id, resolve_source.args)))
    func = attribute_or(resolve_source, "__func__", None)
    if func is not None:
        owner = attribute_or(resolve_source, "__self__", None)
        inner = attribute_or(owner, "resolve_source", None)
        return (func, _resolver_key(inner) if inner is not None else id(owner))
    code = attribute_or(resolve_source, "__code__", None)
    if code is None:
        return resolve_source
    cells = attribute_or(resolve_source, "__closure__", None) or ()
    return (code, tuple(id(cell.cell_contents) for cell in cells if _filled_mapping(cell)))


def _filled_mapping(cell: Any) -> bool:
    try:
        return isinstance(cell.cell_contents, Mapping)
    except ValueError:  # an empty cell
        return False


def _source_or_none(resolve_source: Callable[[str], str | None] | None, name: str) -> str | None:
    if resolve_source is None:
        return None
    try:
        return resolve_source(name)
    except Exception:  # noqa: BLE001 - an unreadable callee is not one that is read
        return None


@functools.lru_cache(maxsize=8192)
def _function_shape(
    fdef: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[
    frozenset[str], frozenset[str], dict[str, frozenset[str]], tuple[ast.Call, ...], tuple[str, ...], tuple[str, ...]
]:
    """What :func:`function_handoffs` reads from the text of *fdef* alone:
    its parameters, its locals, what its loops iterate, its calls, the
    free names it reads and those it calls. Memoised per tree
    (`resolve_function_def` hands out one per source), which is only read."""
    local = scope_locals(fdef)
    iterated = dict(iterated_sources(fdef))
    for name, roots in _local_aliases(fdef).items():
        iterated[name] = iterated.get(name, frozenset()) | roots
    calls = tuple(calls_with_lambdas(fdef))
    reads = sorted({n.id for n in walk_tree(fdef) if isinstance(n, ast.Name) and n.id not in local})
    called = sorted({c.func.id for c in calls if isinstance(c.func, ast.Name) and c.func.id not in local})
    return frozenset(all_param_names(fdef)), local, iterated, calls, tuple(reads), tuple(called)


def calls_with_lambdas(tree: ast.AST, *, control_bodies: bool = True) -> list[ast.Call]:
    """The calls *tree* makes as it runs (`statement_calls`), and those in
    the body of a ``lambda`` it hands to one of them (``map(lambda v:
    push(h, v), xs)``) or calls at once (``(lambda: rng.shuffle(DECK))()``,
    whose ``DECK`` was left unwatched)."""
    calls = statement_calls(tree, control_bodies=control_bodies)
    pending = list(calls)
    while pending:
        call = pending.pop()
        for arg in [call.func, *call.args, *(kw.value for kw in call.keywords)]:
            # ``(lambda: rng.shuffle(DECK))()`` runs its body there and then.
            if isinstance(arg, ast.Lambda):
                inner = statement_calls(arg.body)
                calls.extend(inner)
                pending.extend(inner)
    return calls


def _call_handoffs(
    call: ast.Call,
    local: frozenset[str] | set[str],
    iterated: dict[str, frozenset[str]],
    user_ns: Mapping[str, Any],
    resolve_source: Callable[[str], str | None] | None,
    seen: frozenset[str],
    roots: set[str],
    free: set[str],
    cuts: list[bool] | None = None,
) -> None:
    """Add to *roots* the names the one *call* hands to code whose effect is
    unknown, and to *free* the free names a function of the user's it calls
    hands on (see :func:`function_handoffs`); to *cuts* when a callee was
    not followed for being in *seen*."""
    if cuts is None:
        cuts = []
    func = call.func
    while isinstance(func, ast.NamedExpr):
        # ``(p := HOOKS[0])(x)`` calls what ``HOOKS[0]`` holds.
        func = func.value
    if isinstance(func, ast.Name) and func.id in local:
        # ``for h in HOOKS: h(x)``, ``p = OPS['push']; p(x)``: a local bound
        # to what a global holds, a method of which changes what it is bound
        # to, watched as for ``OPS['push'](x)``.
        for source in iterated.get(func.id, frozenset()):
            if source not in local:
                held = user_ns.get(source)
                roots.update(_holders_of_bound(held, user_ns) or ({source} if _may_hold_bound(held) else set()))
    if isinstance(func, ast.Name) and func.id not in local:
        if func.id in seen:
            cuts.append(True)
            return
        if bound_to_state(user_ns.get(func.id)):
            # ``PUSH = LOG.append`` then ``PUSH(x)``: the call changes what
            # the method is bound to, which ``PUSH`` holds.
            roots.add(func.id)
        callee = _readable_function(func.id, resolve_source)
        if callee is not None:
            callee_params, callee_free = _handoffs(callee, user_ns, resolve_source, seen | {func.id}, cuts)
            roots.update(handed_to_params(call, callee, callee_params, iterated))
            free.update(callee_free)
            return
        # Not read (a lambda, an ``exec``'d ``def``): what its defaults
        # hold may be what it changes (``lambda x, L=LOG: L.append(x)``).
        free.update(_default_holders_of(user_ns.get(func.id), user_ns))
    args = [*call.args, *(kw.value for kw in call.keywords)]
    if isinstance(func, ast.Subscript):
        holder = func.value
        while isinstance(holder, (ast.Attribute, ast.Subscript)):
            holder = holder.value
        if isinstance(holder, ast.Name) and holder.id not in local:
            # ``OPS = {'push': LOG.append}`` then ``OPS['push'](x)``: what a
            # method it holds is bound to changes, watched by the names that
            # hold it; by the container itself when none does.
            roots.update(_holders_of_bound(user_ns.get(holder.id), user_ns) or {holder.id})
    method = users_method_call(call, user_ns, local)
    if method is not None:
        name, as_called = method
        if name in seen:
            cuts.append(True)
        else:
            callee = _readable_function(name, resolve_source)
            if callee is not None:
                callee_params, callee_free = _handoffs(callee, user_ns, resolve_source, seen | {name}, cuts)
                roots.update(handed_to_params(as_called, callee, callee_params, iterated))
                free.update(callee_free)
    if isinstance(func, ast.Attribute):
        if isinstance(func.value, ast.Name) and func.value.id not in local and func.value.id in user_ns:
            # ``H.push = functools.partial(list.append, LOG)`` then
            # ``H.push(x)``: what the method or partial an attribute holds
            # is bound to changes, watched by the names that hold it.
            try:
                held = static_attr(user_ns[func.value.id], func.attr)
            except Exception:  # noqa: BLE001 - not there, or not readable without running code
                held = None
            if held is not None:
                roots.update(_holders_of_bound([held], user_ns))
        base = func.value
        while isinstance(base, (ast.Attribute, ast.Subscript)):
            base = base.value
        while isinstance(base, ast.Call) and isinstance(base.func, ast.Attribute):
            base = base.func.value
            while isinstance(base, (ast.Attribute, ast.Subscript)):
                base = base.value
        if (
            isinstance(base, ast.Name)
            and not (base.id not in local and _followed_elsewhere(user_ns.get(base.id)))
            and func.attr not in RECEIVER_READONLY_WRITE_METHODS
            and not chain_is_pure(func.attr, frozenset())
        ):
            roots.update(iterated.get(base.id, frozenset({base.id})))
        if func.attr in MUTATING_METHODS:
            if call.args and _names_a_class(func.value, local, user_ns):
                # ``collections.deque.append(DQ, x)``: a class's method,
                # handed the object it changes first.
                roots.update(
                    name
                    for name in argument_roots(call.args[0], iterated)
                    if name in local or not _followed_elsewhere(user_ns.get(name))
                )
            return  # it keeps what it is handed, and changes none of it
    if (
        isinstance(func, ast.Name)
        and func.id in ARGUMENT_READING_BUILTINS
        and func.id not in local
        and user_ns.get(func.id, getattr(builtins, func.id)) is getattr(builtins, func.id)
    ):
        return
    if _maps_a_reading_lambda(call, local, user_ns):
        return
    arg_names = [arg.id for arg in args if isinstance(arg, ast.Name)]
    if not _called_through_a_local(func, local) and _only_reads(
        call, arg_names, user_ns if isinstance(user_ns, dict) else dict(user_ns)
    ):
        return
    for arg in args:
        roots.update(
            name
            for name in argument_roots(arg, iterated)
            if name in local or not _followed_elsewhere(user_ns.get(name))
        )


def _called_through_a_local(func: ast.expr, local: frozenset[str] | set[str]) -> bool:
    """Whether *func* is reached from a parameter or a local of the function
    (``r.shuffle`` in ``def shuf(r, xs): r.shuffle(xs)``, ``g.shuffle`` after
    ``g = random.Random(0)``): bound only when the function runs, so the
    notebook's namespace says nothing about it. Not "unbound, so it fails
    before it runs" (`_only_reads`): what it is handed counts as handed to
    code whose effect is unknown, mapped back to the caller's arguments for
    a parameter. ``xs`` was left out, and a hit on ``mix(rng)`` (``def
    mix(r): r.shuffle(DECK)``) left ``DECK`` unshuffled."""
    root = func
    while isinstance(root, (ast.Attribute, ast.Subscript)):
        root = root.value
    return isinstance(root, ast.Name) and root.id in local


#: Builtins that hand each item of what they iterate to the function they
#: are handed, and do nothing else with it.
_ITEM_MAPPING_BUILTINS = frozenset({"map", "filter"})


def _maps_a_reading_lambda(call: ast.Call, local: frozenset[str] | set[str], user_ns: Mapping[str, Any]) -> bool:
    """Whether *call* is ``map(lambda x: x[0], xs)`` or ``filter(lambda r:
    r[1] > 0, rows)``: the unshadowed builtin handed a ``lambda`` whose body
    calls nothing. It hands each item to the lambda alone, which reads it;
    the iterables are only iterated, as ``list(xs)`` iterates (a draw from
    an iterator is followed as a draw). A lambda that calls something is
    followed for what it hands on, and the iterables count as handed over,
    as before. A helper ``in_row(log)`` doing ``list(map(lambda x: x[0],
    log[1]))`` had its loop's list of 87,000 sessions pickled before and
    after every run of the loop (student_8)."""
    func = call.func
    if not isinstance(func, ast.Name) or func.id not in _ITEM_MAPPING_BUILTINS or func.id in local:
        return False
    builtin = getattr(builtins, func.id)
    if user_ns.get(func.id, builtin) is not builtin:
        return False
    if call.keywords or len(call.args) < 2 or not isinstance(call.args[0], ast.Lambda):
        return False
    if any(isinstance(arg, ast.Starred) for arg in call.args):
        return False
    return not any(
        isinstance(node, (ast.Call, ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await))
        for node in walk_tree(call.args[0])
    )


def _names_a_class(node: ast.expr, local: frozenset[str] | set[str], user_ns: Mapping[str, Any]) -> bool:
    """Whether *node*, a name or a dotted path from one (``list``,
    ``collections.deque``), is bound to a class now. Read without running
    anything: attributes of modules and classes only, as they are stored."""
    path: list[str] = []
    while isinstance(node, ast.Attribute):
        path.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id in local:
        return False
    value = user_ns.get(node.id, _ABSENT_NAME)
    if value is _ABSENT_NAME:
        value = getattr(builtins, node.id, None)
    for attr in reversed(path):
        if not instance_of(value, (types.ModuleType, type)):
            return False
        try:
            value = static_attr(value, attr)
        except AttributeError:
            return False
    return instance_of(value, type)


_ABSENT_NAME = object()


def bound_to_state(value: Any) -> bool:
    """A method bound to an object a call can change in place: ``LOG.append``,
    not a module's function or a class's; or a partial holding one, or
    handing one on (``functools.partial(list.append, LOG)``)."""
    return bool(state_bound(value))


def state_bound(value: Any, depth: int = 0) -> list[Any]:
    """The objects a call of *value* may change in place that *value*
    itself holds (`bound_to_state`): a bound method's ``__self__``, and
    what a ``functools.partial`` hands its function."""
    if instance_of(value, (types.MethodType, types.BuiltinMethodType, types.MethodWrapperType)):
        owner = attribute_or(value, "__self__", None)
        return [] if owner is None or _followed_elsewhere(owner) else [owner]
    if not instance_of(value, functools.partial) or depth > _PARTIAL_DEPTH:
        return []
    try:
        handed = [*value.args, *value.keywords.values()]
        inner = value.func
    except Exception:  # noqa: BLE001 - a partial subclass that cannot be read
        return []
    out = [item for item in handed if not _followed_elsewhere(item)]
    return out + state_bound(inner, depth + 1)


#: Partials of partials followed.
_PARTIAL_DEPTH = 3


def _default_holders_of(fn: Any, user_ns: Mapping[str, Any]) -> set[str]:
    """The names of *user_ns* bound to an object a default of the function
    *fn* is, a number or a string aside."""
    if type(fn) is not types.FunctionType:
        return set()
    held = {id(v) for v in (*(fn.__defaults__ or ()), *(fn.__kwdefaults__ or {}).values())}
    held -= {id(v) for v in (*(fn.__defaults__ or ()), *(fn.__kwdefaults__ or {}).values()) if _followed_elsewhere(v)}
    if not held:
        return set()
    return {name for name, value in list(user_ns.items()) if id(value) in held}


#: How many items of a container `_holders_of_bound` looks at.
_BOUND_SCAN = 1000


def _holders_of_bound(container: Any, user_ns: Mapping[str, Any]) -> set[str]:
    """The names of *user_ns* holding an object a method or a partial in
    *container* (a dict's values, a list's or a tuple's items, one level
    down) is bound to. Empty when it holds none, or too many to look at."""
    if instance_of(container, dict):
        items = list(dict.values(container))
    elif instance_of(container, (list, tuple)):
        items = list(container)
    elif type(container) is types.SimpleNamespace or issubclass(type(container), type):
        # ``NS = SimpleNamespace(push=LOG.append)``, ``H.push = partial(...)``:
        # what their own dict holds, read without running code of theirs.
        items = list(_own_dict(container).values())
    else:
        return set()
    if len(items) > _BOUND_SCAN:
        return set()
    owners = {id(owner) for item in items for owner in state_bound(item)}
    if not owners:
        return set()
    return {name for name, value in list(user_ns.items()) if id(value) in owners}


def _followed_elsewhere(value: Any) -> bool:
    """A global the handoff rules leave alone: one no call can change in
    place (a module, a class, a function, an immutable value, a path, whose
    methods act on the file system and not on the object), or a random
    generator, whose draws are followed as a carrier's are."""
    if issubclass(type(value), (types.ModuleType, type, pathlib.PurePath, _IMMUTABLE_ARGUMENT_TYPES)):
        return True
    return is_routine(value) or rng_carrier_kind(value) is not None


def _local_aliases(fdef: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, frozenset[str]]:
    """The locals *fdef* binds to what a variable holds, each with that
    variable: ``p = OPS['push']``, ``h = cfg.hook``, ``f = OPS.get('f')``
    lead to ``OPS`` and ``cfg``; ``q = p`` to what ``p`` leads to."""
    direct: dict[str, set[str]] = {}
    for node in walk_tree(fdef):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for target in targets:
            for name, part in _paired(target, value):
                for root in _held_roots(part):
                    if name != root:
                        direct.setdefault(name, set()).add(root)
    resolved: dict[str, frozenset[str]] = {}
    for name, roots in direct.items():
        found: set[str] = set()
        pending, seen = list(roots), {name}
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if current in direct:
                pending.extend(direct[current])
            else:
                found.add(current)
        resolved[name] = frozenset(found)
    return resolved


def _paired(target: ast.expr, value: ast.expr) -> Iterator[tuple[str, ast.expr]]:
    """The names *target* binds, each with the part of *value* it gets:
    ``p, q = OPS['push'], None`` pairs ``p`` with ``OPS['push']``. A
    starred or unequal unpacking pairs every name with the whole value."""
    if isinstance(target, ast.Name):
        yield target.id, value
    elif isinstance(target, (ast.Tuple, ast.List)):
        if (
            isinstance(value, (ast.Tuple, ast.List))
            and len(value.elts) == len(target.elts)
            and not any(isinstance(item, ast.Starred) for item in (*target.elts, *value.elts))
        ):
            for item, part in zip(target.elts, value.elts):
                yield from _paired(item, part)
        else:
            for item in target.elts:
                yield from _paired(item.value if isinstance(item, ast.Starred) else item, value)


def _held_roots(value: ast.expr) -> list[str]:
    """The variables *value* reads an item or attribute of, or is: ``OPS``
    for ``OPS['push']``, ``cfg.hook``, ``OPS.get('f')``, ``getattr(H,
    'push')``, ``(p := OPS['push'])`` or ``OPS``; both branches of ``a if c
    else b``."""
    if isinstance(value, ast.IfExp):
        return [*_held_roots(value.body), *_held_roots(value.orelse)]
    if isinstance(value, ast.NamedExpr):
        return _held_roots(value.value)
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "get":
        value = value.func.value
    elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "getattr" and value.args:
        value = value.args[0]
    while isinstance(value, (ast.Subscript, ast.Attribute)):
        value = value.value
    return [value.id] if isinstance(value, ast.Name) else []


def _own_dict(value: Any) -> Mapping[str, Any]:
    if issubclass(type(value), type):
        return type.__dict__["__dict__"].__get__(value)
    return object.__getattribute__(value, "__dict__")


def _may_hold_bound(value: Any) -> bool:
    """A container a method may be called out of, or a bound method."""
    return instance_of(value, (dict, list, tuple)) or bound_to_state(value)


def _readable_function(name: str, resolve_source: Callable[[str], str | None] | None):
    """The ``def`` of the function of the user's *name* calls, or None."""
    if resolve_source is None:
        return None
    try:
        return resolve_function_def(name, resolve_source)
    except Exception:  # noqa: BLE001 - an unreadable callee is not one that is read
        return None


def handed_to_params(
    call: ast.Call,
    fdef: ast.FunctionDef | ast.AsyncFunctionDef,
    params: frozenset[str],
    iterated: dict[str, frozenset[str]],
) -> set[str]:
    """The caller's variables *call* hands to the parameters *params* of
    *fdef*: by position, by keyword, and everything after a ``*args`` or
    into a ``**kwargs`` (whose slot cannot be told)."""
    if not params:
        return set()
    out: set[str] = set()
    positional = positional_param_names(fdef)
    vararg = fdef.args.vararg.arg if fdef.args.vararg else None
    kwarg = fdef.args.kwarg.arg if fdef.args.kwarg else None
    unknown_slots = False
    for i, arg in enumerate(call.args):
        if isinstance(arg, ast.Starred):
            unknown_slots = True
        if (
            unknown_slots
            or (i >= len(positional) and vararg in params)
            or (i < len(positional) and positional[i] in params)
        ):
            out |= argument_roots(arg, iterated)
    for kw in call.keywords:
        if kw.arg is None or kw.arg in params or (kwarg in params and kw.arg not in all_param_names(fdef)):
            out |= argument_roots(kw.value, iterated)
    return out


def conditional_param_handoffs(
    fdef: ast.FunctionDef | ast.AsyncFunctionDef,
    user_ns: Mapping[str, Any],
    resolve_source: Callable[[str], str | None] | None,
    seen: frozenset[str] = frozenset(),
) -> frozenset[str]:
    """The parameters *fdef* hands to code whose effect it cannot decide
    (:func:`function_handoffs`) only on some runs: in a loop's body, a
    branch, a comprehension, after an early ``return``, or through a
    further function of the user's that does so.

    ``def push_all(h, xs): for x in xs: heapq.heappush(h, x)`` changes
    ``h`` only when ``xs`` has items, so a run on no items that saw ``h``
    unchanged says nothing about the next one. A handoff on every run
    (``def run_backtest(series, n): return list(series.iterrows())``) was
    made by the run that first watched it."""
    params, local, iterated, calls, reads, called = _function_shape(fdef)
    key = (
        fdef,
        seen,
        _resolver_key(resolve_source),
        tuple((name, id(value), type(value)) for name in reads for value in (user_ns.get(name, _UNBOUND),)),
        tuple(_source_or_none(resolve_source, name) for name in called if name not in seen),
    )
    found = _CONDITIONAL_HANDOFFS.get(key)
    if found is not None:
        return found
    some_runs = _some_runs_only_memo(fdef)
    roots: set[str] = set()
    for call in calls:
        if id(call) in some_runs:
            _call_handoffs(call, local, iterated, user_ns, resolve_source, seen, roots, set())
            continue
        func = call.func
        if isinstance(func, ast.Name) and func.id not in local and func.id not in seen:
            callee = _readable_function(func.id, resolve_source)
            if callee is not None:
                inner = conditional_param_handoffs(callee, user_ns, resolve_source, seen | {func.id})
                roots.update(handed_to_params(call, callee, inner, iterated))
    found = frozenset(roots & params)
    if len(_CONDITIONAL_HANDOFFS) >= _HANDOFFS_KEPT:
        _CONDITIONAL_HANDOFFS.clear()
    _CONDITIONAL_HANDOFFS[key] = found
    return found


#: `conditional_param_handoffs` answers, by text, resolver and bindings.
_CONDITIONAL_HANDOFFS: dict[tuple, frozenset[str]] = {}


@functools.lru_cache(maxsize=8192)
def _some_runs_only_memo(fdef: ast.AST) -> frozenset[int]:
    """:func:`_some_runs_only`, memoised per function tree
    (`resolve_function_def` hands out one per source), which is only read."""
    return _some_runs_only(fdef)


def _some_runs_only(tree: ast.AST) -> frozenset[int]:
    """The ids of the nodes in *tree* that run on some runs only: a loop's
    body, a branch, an ``except``, a comprehension past its first
    iterable, the operands a ``and``/``or`` may skip, a ``lambda``, and
    what follows a statement that may ``return`` early. A loop's iterable,
    a test, a ``try`` body and a ``with`` body run each time the code
    around them does."""
    out: set[int] = set()

    def mark(node: ast.AST) -> None:
        out.update(id(n) for n in walk_tree(node))

    def block(stmts: list[ast.stmt], some: bool) -> None:
        for stmt in stmts:
            visit(stmt, some)
            if not some and not isinstance(stmt, ast.Return) and _may_return(stmt):
                some = True

    def visit(node: ast.AST, some: bool) -> None:
        if some:
            mark(node)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            visit(node.target, False)
            visit(node.iter, False)
            block(node.body, True)
            block(node.orelse, True)
        elif isinstance(node, (ast.While, ast.If, ast.IfExp)):
            visit(node.test, False)
            for part in (node.body, node.orelse):
                if isinstance(part, list):
                    block(part, True)
                else:
                    visit(part, True)
        elif isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            block(node.body, False)
            for handler in node.handlers:
                visit(handler, True)
            block(node.orelse, True)
            block(node.finalbody, False)
        elif isinstance(node, ast.Match):
            visit(node.subject, False)
            for case in node.cases:
                visit(case, True)
        elif isinstance(node, ast.BoolOp):
            visit(node.values[0], False)
            for value in node.values[1:]:
                visit(value, True)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            first = node.generators[0]
            runs_once = {id(n) for n in walk_tree(first.iter)}
            out.update(
                id(child)
                for child in walk_tree(node)
                if child is not node and child is not first and id(child) not in runs_once
            )
            visit(first.iter, False)
        elif isinstance(node, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not tree:
            mark(node)
        else:
            for _field, value in ast.iter_fields(node):
                if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                    block(value, False)
                    continue
                for child in value if isinstance(value, list) else (value,):
                    if isinstance(child, ast.AST):
                        visit(child, False)

    visit(tree, False)
    return frozenset(out)


def _may_return(stmt: ast.stmt) -> bool:
    """*stmt* holds a ``return`` that may leave the function before the
    statements after it run (a nested ``def`` or ``lambda`` aside)."""
    pending: list[ast.AST] = [stmt]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Return):
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        pending.extend(ast.iter_child_nodes(node))
    return False


def rewatch_exempt(
    tree: ast.Module | None,
    user_ns: Mapping[str, Any],
    resolve_source: Callable[[str], str | None] | None,
) -> frozenset[str]:
    """The names *tree* only hands, each time as a plain argument, to a
    function of the user's whose source is read (``bt =
    run_backtest(series, 3)``, or ``btlib.run_backtest(series, 3)`` off a
    module the namespace binds), or as data to a draw on a Figure/Axes
    (``ax.bar(names, totals)``).

    A verdict learned from earlier runs is learned again on new inputs
    (``MutationClassifier.start_rewatch``, ``LoopWatch``) for what a
    statement or a loop hands straight to a library call: an empty
    ``[heapq.heappush(h, x) for x in pending]`` changed nothing, and that
    says nothing about the next items. What a helper of the user's is
    handed keeps the verdict of the run that first watched it; counting it
    as changed whenever the inputs move would make every reader of
    ``series`` wait for the backtest that was handed it. Shared by both
    engines, which must not disagree on what such a run may change."""
    if tree is None:
        return frozenset()
    from .cacheability_decision import receiver_is_identity_coupled  # it imports this module

    parents = {id(child): node for node in walk_tree(tree) for child in ast.iter_child_nodes(node)}
    safe_nodes: set[int] = set()
    some_runs: frozenset[int] | None = None
    for call in calls_with_lambdas(tree):
        func = call.func
        if isinstance(func, ast.Attribute):
            # A draw on a Figure/Axes (`ax.bar(names, totals)`) reads the
            # data it is handed; a buffer or a file it writes into is no data.
            root = func.value
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            if isinstance(root, ast.Name) and receiver_is_identity_coupled(user_ns.get(root.id)):
                for arg in [*call.args, *(kw.value for kw in call.keywords if kw.arg is not None)]:
                    # `ax.plot(emb[col])`, `ax.bar(df.x, df.y)`: a read of the data.
                    while isinstance(arg, (ast.Subscript, ast.Attribute)) and isinstance(arg.ctx, ast.Load):
                        arg = arg.value
                    if isinstance(arg, ast.Name) and _plain_data(user_ns.get(arg.id, _UNBOUND)):
                        safe_nodes.add(id(arg))
                continue
        name = _helper_name(func, user_ns)
        if resolve_source is None or name is None or not users_callee(func, user_ns):
            continue
        callee = _readable_function(name, resolve_source)
        if callee is None or not _result_kept(call, parents, user_ns):
            continue
        # What the helper changes on some runs only (in a loop over its
        # input, a branch) is watched again: a run that did not take that
        # path says nothing about the next. So is all it hands such code
        # when the call itself runs on some runs only (in a loop's body).
        if some_runs is None:
            some_runs = _some_runs_only(tree)
        if id(call) in some_runs:
            handed, _free = function_handoffs(callee, user_ns, resolve_source, frozenset({name}))
        else:
            handed = conditional_param_handoffs(callee, user_ns, resolve_source, frozenset({name}))
        # And what its own body changes in place (``df.loc[0] = 0`` under an
        # ``if``): the statement's text analysis reads a helper off a module
        # by no name, so the watch is all that sees such a change.
        handed = frozenset(handed) | params_mutated_in_function(callee, resolve_source)
        watched = handed_to_params(call, callee, handed, {}) if handed else set()
        for arg in [*call.args, *(kw.value for kw in call.keywords if kw.arg is not None)]:
            if isinstance(arg, ast.Name) and arg.id not in watched:
                safe_nodes.add(id(arg))
    for node in walk_tree(tree):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and _array_like(user_ns.get(node.id, _UNBOUND))
            and _read_through_a_view(node, parents)
        ):
            safe_nodes.add(id(node))
    if not safe_nodes:
        return frozenset()
    safe: set[str] = set()
    other: set[str] = set()
    for node in walk_tree(tree):
        if isinstance(node, ast.Name):
            (safe if id(node) in safe_nodes else other).add(node.id)
    return frozenset(safe - other)


def _helper_name(func: ast.expr, user_ns: Mapping[str, Any]) -> str | None:
    """The name *func* calls a helper by: ``run_backtest`` for a bare name,
    ``btlib.run_backtest`` for a function read off a module the namespace
    binds (``import btlib``), as ``live_function_source`` reads a dotted
    name. None for anything else: a method of an object takes its receiver
    as a parameter the call does not show."""
    if isinstance(func, ast.Name):
        return func.id
    parts: list[str] = []
    node: ast.expr = func
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or not isinstance(user_ns.get(node.id), types.ModuleType):
        return None
    holder: Any = user_ns[node.id]
    for attr in reversed(parts[1:]):
        try:
            holder = static_attr(holder, attr)
        except AttributeError:
            return None
        if not isinstance(holder, types.ModuleType):
            return None
    return ".".join([node.id, *reversed(parts)])


def _array_like(value: Any) -> bool:
    module = plain_getattr(type(value), "__module__", "") or ""
    return module.split(".", 1)[0] in ("numpy", "pandas")


def _read_through_a_view(node: ast.Name, parents: dict[int, ast.AST]) -> bool:
    """*node* (a frame or an array) is read through an index or an
    attribute that is handed to a call (``pd.Categorical(obs[r])``,
    ``ax.scatter(emb[:, 0], emb[:, 1])``) or plotted
    (``df.loc[cc].plot(ax=ax)``), or whose method is known not to change
    it. Not a plain ``f(df)``, which hands the object itself."""
    top: ast.AST = node
    attrs: list[str] = []
    while True:
        parent = parents.get(id(top))
        if isinstance(parent, (ast.Subscript, ast.Attribute)) and parent.value is top:
            if not isinstance(parent.ctx, ast.Load):
                return False
            if isinstance(parent, ast.Attribute):
                attrs.append(parent.attr)
            top = parent
            continue
        break
    if top is node:
        return False
    if isinstance(parent, ast.keyword):
        return parent.arg is not None
    if isinstance(parent, ast.Call):
        if parent.func is not top:
            return top in parent.args
        method = attrs[-1] if attrs else ""
        return "plot" in attrs or chain_is_pure(method, frozenset())
    return False


#: Values a draw only reads: the builtin data types, and numpy's and pandas'.
_PLAIN_DATA_TYPES = (list, dict, set, frozenset, tuple, str, bytes, int, float, complex, bool, range)


def _plain_data(value: Any) -> bool:
    if isinstance(value, _PLAIN_DATA_TYPES):
        return True
    module = getattr(type(value), "__module__", "") or ""
    return module.split(".", 1)[0] in ("numpy", "pandas")


def _result_kept(node: ast.expr, parents: dict[int, ast.AST], user_ns: Mapping[str, Any]) -> bool:
    """Nothing in the statement changes what *node* answers: it is bound to
    a name, dropped, read by an operator, handed to a builtin that reads or
    copies it, or kept by a method that only stores it (``rows.append``),
    directly or as an item of a display. Not ``f(data)[0].append(1)`` nor
    ``np.copyto(f(data), x)``, which change an object *f* may hand back
    from what it was given."""
    while True:
        parent = parents.get(id(node))
        if isinstance(parent, (ast.List, ast.Tuple, ast.Set, ast.Dict)) or (
            isinstance(parent, ast.keyword) and parent.arg is not None
        ):
            node = parent
            continue
        if isinstance(parent, (ast.Assign, ast.AnnAssign)) and parent.value is node:
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            return all(isinstance(t, ast.Name) for t in targets)
        if isinstance(parent, (ast.Expr, ast.Compare, ast.BinOp, ast.UnaryOp)):
            return True
        if isinstance(parent, ast.Call) and parent.func is not node:
            func = parent.func
            if isinstance(func, ast.Name) and func.id in ARGUMENT_READING_BUILTINS:
                builtin = getattr(builtins, func.id)
                return user_ns.get(func.id, builtin) is builtin
            return isinstance(func, ast.Attribute) and func.attr in MUTATING_METHODS
        return False


def callee_handed_globals(
    tree: ast.Module | None,
    user_ns: Mapping[str, Any],
    resolve_source: Callable[[str], str | None] | None,
) -> frozenset[str]:
    """The globals the functions of the user's that *tree* calls by name
    (outside a loop's or a branch's body, which the structure owns) hand to
    code whose effect on them is unknown (:func:`function_handoffs`), live
    or not."""
    if tree is None or resolve_source is None:
        return frozenset()
    return _handed_globals(statement_calls(tree, control_bodies=False), user_ns, resolve_source)


def _handed_globals(
    calls: list[ast.Call],
    user_ns: Mapping[str, Any],
    resolve_source: Callable[[str], str | None] | None,
) -> frozenset[str]:
    out: set[str] = set()
    for call in calls:
        func = call.func
        method = users_method_call(call, user_ns)
        if method is not None:
            name, as_called = method
            fdef = _readable_function(name, resolve_source)
            if fdef is not None:
                params, free = function_handoffs(fdef, user_ns, resolve_source, frozenset({name}))
                out |= free | handed_to_params(as_called, fdef, params, {})
            continue
        if not isinstance(func, ast.Name):
            continue
        fdef = _readable_function(func.id, resolve_source)
        if fdef is None:
            continue
        out |= function_handoffs(fdef, user_ns, resolve_source, frozenset({func.id}))[1]
    return frozenset(out)


def users_method_call(
    call: ast.Call, user_ns: Mapping[str, Any], local: frozenset[str] | set[str] = frozenset()
) -> tuple[str, ast.Call] | None:
    """``(name, call)`` for a call of a method of a class of the user's:
    ``m.go(SEED)`` with ``m`` an object of one, ``Mixer().go(SEED)`` or
    ``Mixer.go(m, SEED)``. *name* is the dotted name its source resolves
    by (``m.go``, ``Mixer.go``), *call* the call as the method's own
    parameters see it, the receiver handed to ``self``. None for anything
    else, a library's object above all (``clf.fit(X)``), which costs a
    dictionary lookup and no source.

    Its body is followed as a helper's is (`function_handoffs`): a method
    that does ``random.Random(seed).shuffle(DECK)`` hands ``DECK`` on, and
    a hit on ``Mixer().go(SEED)`` left ``DECK`` unshuffled after a restart."""
    func = call.func
    if not isinstance(func, ast.Attribute):
        return None
    receiver = func.value
    constructed = isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Name)
    head = receiver.func if constructed else receiver
    if not isinstance(head, ast.Name) or head.id in local:
        return None
    value = user_ns.get(head.id, _ABSENT_NAME)
    if value is _ABSENT_NAME or instance_of(value, types.ModuleType):
        return None
    is_class = issubclass(type(value), type)
    if constructed and not is_class:
        return None
    cls = value if is_class else type(value)
    try:
        method = static_attr(cls, func.attr)
    except AttributeError:
        return None
    if not is_class and static_attr(value, func.attr, None) is not method:
        return None  # an instance's own attribute, not the class's method
    bound = constructed or not is_class
    if issubclass(type(method), staticmethod):
        method, bound = method.__func__, False
    elif issubclass(type(method), classmethod):
        method, bound = method.__func__, True
    if type(method) is not types.FunctionType or not is_user_code_file(method.__code__.co_filename):
        return None
    name = f"{head.id}.{func.attr}"
    if not bound:
        return name, call
    as_called = ast.Call(func=func, args=[receiver, *call.args], keywords=call.keywords)
    return name, as_called


def handed_through_items(
    tree: ast.Module | None,
    iterated: dict[str, frozenset[str]],
    function_source: Callable[[str], str | None] | None = None,
) -> frozenset[str]:
    """The variables a statement hands, item by item, to code that may
    change the items: a method no rule knows to be pure called on a
    comprehension's or a loop's target (``[r.update(tax=1) for r in
    records]``), and what a call is handed beside a ``lambda``
    (``list(map(lambda r: r.update(tax=1), records))``). Either changes
    what ``records`` holds, as handing ``r`` to a function of the user's
    would, so they are watched the same way, and so is a default the
    ``lambda`` binds (``lambda acc, r, d=p: ...``). With *function_source*, also
    the globals a function of the user's called in such an argument reads
    (`read_by_helpers`: ``reduce(f, [pick(7)], None)``)."""
    if tree is None:
        return frozenset()
    names: set[str] = set()
    for call in statement_calls(tree, control_bodies=False):
        func = call.func
        if isinstance(func, ast.Attribute):
            base = func.value
            while isinstance(base, (ast.Attribute, ast.Subscript)):
                base = base.value
            if (
                isinstance(base, ast.Name)
                and base.id in iterated
                and func.attr not in RECEIVER_READONLY_WRITE_METHODS
                and not chain_is_pure(func.attr, frozenset())
            ):
                names |= iterated[base.id]
        args = [*call.args, *(kw.value for kw in call.keywords)]
        if any(isinstance(arg, ast.Lambda) for arg in args):
            for arg in args:
                # A lambda's default (``lambda acc, r, d=p: setattr(d, ...)``)
                # is handed to its body as any other argument is.
                handed = lambda_defaults(arg) if isinstance(arg, ast.Lambda) else [arg]
                for value in handed:
                    names |= argument_roots(value, iterated)
                    if function_source is not None:
                        names |= read_by_helpers(value, function_source)
    return frozenset(names)


def lambda_defaults(node: ast.Lambda) -> list[ast.expr]:
    """The default values a ``lambda`` binds its parameters to."""
    return [*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)]


def _asks_for_a_write(call: ast.Call, user_ns: Mapping[str, Any]) -> bool:
    """A library call whose result is kept but which is asked to write into
    what it is handed: ``m = np.median(a, overwrite_input=True)`` sorts
    ``a`` in place, ``s = np.mean(a, 0, None, b)`` fills ``b``.

    The same rule `reads_its_arguments_only` applies to a bare call: an
    ``out=``, ``inplace=`` or ``overwrite_*=`` that is not the literal
    ``False`` or ``None``, by keyword for any callee, and by position for a
    function whose signature names one there.
    """
    if any(kw.arg is not None and turns_on_a_write(kw.arg, _literal(kw.value)) for kw in call.keywords):
        return True
    open_ended = any(kw.arg is None for kw in call.keywords) or any(isinstance(a, ast.Starred) for a in call.args)
    if len(call.args) < 2 and not open_ended:
        return False  # no read-only function takes a write parameter first
    fn = resolve_callee(call.func, user_ns)
    return reads_its_arguments_only(fn) and not _reads_only_as_called(call, fn)


def _changeable(names: set[str], user_ns: Mapping[str, Any]) -> frozenset[str]:
    """The live names among *names* whose value a call could change in place.

    A random generator is not one: a call that draws from it (``paths =
    simulate(n, rng)``) moves its stream, which is followed as a carrier's
    is (``carrier_advances``): the generator gets a new lineage, the entry
    stores where the call left it, and a hit puts it there. Watched as an
    argument instead, every draw read as a change in place, and the
    statement was never stored."""
    out: set[str] = set()
    for name in names:
        if name not in user_ns:
            continue
        value = user_ns[name]
        if instance_of(value, (types.ModuleType, type, _IMMUTABLE_ARGUMENT_TYPES)):
            continue
        if bound_to_state(value):
            # ``PUSH = LOG.append``: what changes is ``LOG``, watched by the
            # names that hold it; by ``PUSH`` itself when none does.
            owners = state_bound(value)
            holders = {other for other, held in user_ns.items() if any(held is owner for owner in owners)}
            out |= holders or {name}
            continue
        if is_routine(value) or rng_carrier_kind(value) is not None:
            continue
        out.add(name)
    return frozenset(out)


def users_callee(func: ast.expr, user_ns: Mapping[str, Any]) -> bool:
    """Whether the callee *func* names is code of the user's: a function or
    class defined in the notebook or a project module, or a method of an
    object of such a class. One cash cannot name without running something
    (``make()(x)``, ``steps[i](x)``) counts as one, to be safe; a builtin or
    a library's never does."""
    target = resolve_callee(func, user_ns, modules_only=False, builtins_fallback=True)
    if target is None:
        return not (isinstance(func, ast.Name) and hasattr(builtins, func.id))
    return _users_code(target)


def _users_code(target: Any) -> bool:
    """Whether calling *target* runs a function the user wrote.

    Asked of each step's real type, not ``isinstance``: an object whose
    ``__class__`` answers ``FunctionType``, ``type`` or a method has none of
    their parts, and calling it runs its type's ``__call__``."""
    if issubclass(type(target), functools.partial):
        target = target.func
    if type(target) is types.MethodType:
        target = target.__func__
    if issubclass(type(target), type):
        target = static_attr(target, "__init__", None)
    elif type(target) is not types.FunctionType:
        target = static_attr(type(target), "__call__", None)
    if issubclass(type(target), (staticmethod, classmethod)):
        target = target.__func__
    if type(target) is not types.FunctionType:
        return False
    try:
        target = unwrapped(target)
    except ValueError:
        return True
    code = plain_getattr(target, "__code__", None)
    return code is not None and is_user_code_file(code.co_filename)


def is_estimator(value: object) -> bool:
    """Whether *value* duck-types as an sklearn estimator: a callable ``fit``
    and a callable ``get_params``, and not a module.

    ``get_params`` is what keeps out ``list.append``-style mutators and any
    object that merely has a ``fit`` method, so rules keyed on estimators
    never loosen general mutation handling. One predicate for the runtime and
    the simulation.
    """
    if instance_of(value, types.ModuleType):
        return False
    return callable(attribute_or(value, "fit")) and callable(attribute_or(value, "get_params"))


#: Methods that fit their receiver in place, whatever they return.
FITTING_METHODS = frozenset({"fit", "partial_fit", "fit_transform", "fit_predict", "fit_resample"})


def fits_its_receiver(method: str, receiver: object) -> bool:
    """``vec.fit_transform(texts)`` / ``km.fit_predict(Z)`` on an estimator.

    Such a call returns a value AND fits the estimator it is called on. Cached
    as ``X = vec.fit_transform(texts)`` with ``X`` as the only output, a hit
    restored ``X`` and left ``vec`` unfitted -- silent in the same kernel,
    ``NotFittedError`` after a restart. Shared by the runtime and the
    simulation.
    """
    return method in FITTING_METHODS and is_estimator(receiver)


def call_only_reads(call: ast.Call, arg_names: list[str], user_ns: dict, *, bound_by_now: bool = True) -> bool:
    """Whether *call* only reads the arguments *arg_names* name: an
    unshadowed builtin or a library function known to (``len(xs)``,
    ``np.mean(a)``), on pandas, numpy or builtin values. *bound_by_now*:
    see `_only_reads`."""
    return _only_reads(call, arg_names, user_ns, bound_by_now=bound_by_now)


def proven_unchanged(
    tree: ast.Module | None,
    names: Iterable[str],
    user_ns: Mapping[str, Any],
    resolve_source: Callable[[str], str | None] | None,
) -> frozenset[str]:
    """Those of *names* no call in *tree* (a statement, or a loop as one
    unit) can change: every place the tree reads one is a plain argument
    of a call proven to leave it as it was.

    A verdict learned from earlier runs is learned again on new inputs: a
    call that left ``X`` alone on the data it had may change it on other
    data (dummy rows first, real ones later), so what a run did is no
    proof. Proven here means:

    * a function or method of the user's whose source is read, that
      neither changes the parameter it is handed in place
      (`params_mutated_in_function`) nor hands it to code whose effect is
      unknown (`function_handoffs`);
    * a scikit-learn estimator's ``fit``/``predict``/``transform``...
      (`estimator_reads_its_arguments`, the one assumption made about that
      library, voided by ``copy=False``);
    * one of ``sklearn.model_selection``'s cross-validation functions
      handed such an estimator (`cross_validation_reads_its_arguments`);
    * a function of the user's that hands it only to such calls, read on
      its body with its parameters bound to what the call hands them
      (``evaluate(model, X_train, y_train)``);
    * a library function known to only read (`call_only_reads`).

    The receiver is the object the namespace holds under its name; under a
    loop's target, each item of a list or tuple, or each value of a dict
    walked through ``.items()`` / ``.values()``; an estimator of
    scikit-learn's the tree builds (``GridSearchCV(model, grid)``,
    `_stand_ins`). A name read any other way (``Z = X``, ``X[0]``,
    ``f(X.T)``), or bound in the tree, is not proven.
    """
    if tree is None:
        return frozenset()
    parents = {id(child): node for node in walk_tree(tree) for child in ast.iter_child_nodes(node)}
    bound = bound_names(tree)
    proven: set[str] = set()
    for name in set(names) - bound:
        reads = [node for node in walk_tree(tree) if isinstance(node, ast.Name) and node.id == name]
        if reads and all(_read_by_a_proven_call(node, parents, tree, user_ns, resolve_source) for node in reads):
            proven.add(name)
    return frozenset(proven)


def _read_by_a_proven_call(
    node: ast.Name,
    parents: Mapping[int, ast.AST],
    tree: ast.Module,
    user_ns: Mapping[str, Any],
    resolve_source: Callable[[str], str | None] | None,
) -> bool:
    parent = parents.get(id(node))
    if isinstance(parent, ast.keyword):
        if parent.arg is None:
            return False
        parent = parents.get(id(parent))
    if not isinstance(parent, ast.Call) or node is parent.func or node not in _plain_arguments(parent):
        return False
    call = parent
    try:
        namespace = user_ns if isinstance(user_ns, dict) else dict(user_ns)
        if call_only_reads(call, [node.id], namespace, bound_by_now=False):
            return True
    except Exception:  # noqa: BLE001 - not proven
        return False
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, (ast.Name, ast.Call)):
        # A name, or an estimator built in the call's own text
        # (``GridSearchCV(model, grid).fit(X, y)``).
        if isinstance(func.value, ast.Name):
            receivers = _receiver_values(func.value.id, tree, user_ns)
        else:
            receivers = _stand_ins(func.value, tree, user_ns, parents, 0)
        if not receivers:
            return False
        # X, y and sample_weight only (`ESTIMATOR_READ_ARGUMENTS`).
        read_slot = node in call.args[:2] or any(
            kw.value is node and kw.arg in ESTIMATOR_READ_ARGUMENTS for kw in call.keywords
        )
        if read_slot and any(isinstance(arg, ast.Starred) for arg in call.args[:2]):
            read_slot = False
        return all(
            (read_slot and estimator_reads_its_arguments(obj, func.attr))
            or _method_leaves(obj, func.attr, call, node.id, user_ns)
            for obj in receivers
        )
    if _cross_validation_reads(call, node, tree, user_ns, parents):
        return True
    if isinstance(func, ast.Name) and func.id in user_ns:
        fdef = _readable_function(func.id, resolve_source)
        return fdef is not None and (
            _leaves_argument(fdef, call, node.id, user_ns, resolve_source)
            or _helper_hands_it_to_proven_calls(
                user_ns[func.id], fdef, call, node, tree, user_ns, parents, resolve_source
            )
        )
    return False


#: How many values a stand-in expression may take (`_stand_ins`), and how
#: deep a helper of the user's is followed (`_helper_hands_it_to_proven_calls`).
_STAND_INS_KEPT = 64
_HELPER_DEPTH_KEPT = 4
_helper_depth = [0]

#: Stands, in a helper's namespace, for a parameter whose value is not known.
_UNKNOWN_VALUE = object()

#: What may be done with a name bound to an estimator built in the text
#: (``search = GridSearchCV(model, grid)``): its reading methods called, or
#: a fitted attribute read into a value (``search.best_score_``).
_STAND_IN_METHODS = ESTIMATOR_READING_METHODS | {"predict_log_proba", "score_samples", "get_params"}


def _stand_ins(
    expr: ast.expr, tree: ast.Module, user_ns: Mapping[str, Any], parents: Mapping[int, ast.AST], depth: int
) -> list[Any] | None:
    """The values *expr* may take when the calls of *tree* run, found
    without running anything of the user's; None when that cannot be told.

    A literal; a name (`_receiver_values`); an item of a dict, list or tuple
    the namespace holds and *tree* only reads items of (``grids[name]``: any
    of them); a list, tuple or dict display of those; and an estimator of
    scikit-learn's built from those (``GridSearchCV(model, grids[name])``,
    ``make_pipeline(StandardScaler(), model)``, `estimator_stand_in`), or
    one ``.fit(...)`` returns, itself. Each combination is built, up to
    `_STAND_INS_KEPT` of them."""
    if depth > 8:
        return None
    if isinstance(expr, ast.Constant):
        return [expr.value]
    if isinstance(expr, ast.Name):
        return _receiver_values(expr.id, tree, user_ns, depth + 1)
    if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name):
        held = user_ns.get(expr.value.id)
        if type(held) not in (dict, list, tuple) or not _only_items_read(expr.value.id, tree, parents):
            return None
        values = list(held.values()) if type(held) is dict else list(held)
        return values if 0 < len(values) <= _STAND_INS_KEPT else None
    if isinstance(expr, (ast.List, ast.Tuple)):
        combos = _combinations([_stand_ins(e, tree, user_ns, parents, depth + 1) for e in expr.elts])
        return None if combos is None else [list(c) if isinstance(expr, ast.List) else tuple(c) for c in combos]
    if isinstance(expr, ast.Dict):
        if any(k is None or not isinstance(k, ast.Constant) for k in expr.keys):
            return None
        combos = _combinations([_stand_ins(v, tree, user_ns, parents, depth + 1) for v in expr.values])
        keys = [k.value for k in expr.keys if isinstance(k, ast.Constant)]
        return None if combos is None else [dict(zip(keys, c, strict=True)) for c in combos]
    if not isinstance(expr, ast.Call) or any(isinstance(a, ast.Starred) for a in expr.args):
        return None
    if any(kw.arg is None for kw in expr.keywords):
        return None
    func = expr.func
    if isinstance(func, ast.Attribute) and func.attr in ("fit", "partial_fit"):
        # scikit-learn's ``fit`` returns the estimator itself.
        fitted = _stand_ins(func.value, tree, user_ns, parents, depth + 1)
        if not fitted or not all(class_module(type(v)).partition(".")[0] == "sklearn" for v in fitted):
            return None
        return fitted
    callee = resolve_callee(func, user_ns)
    if callee is None:
        return None
    options = [_stand_ins(a, tree, user_ns, parents, depth + 1) for a in expr.args]
    options += [_stand_ins(kw.value, tree, user_ns, parents, depth + 1) for kw in expr.keywords]
    combos = _combinations(options)
    if combos is None:
        return None
    n = len(expr.args)
    built = []
    for combo in combos:
        value = estimator_stand_in(
            callee, combo[:n], {kw.arg: v for kw, v in zip(expr.keywords, combo[n:], strict=True) if kw.arg}
        )
        if value is None:
            return None
        built.append(value)
    return built


def _combinations(options: list[list[Any] | None]) -> list[tuple[Any, ...]] | None:
    if any(o is None for o in options):
        return None
    count = 1
    for o in options:
        count *= len(o or ())
    if count == 0 or count > _STAND_INS_KEPT:
        return None
    return list(itertools.product(*(o or () for o in options)))


def _only_items_read(name: str, tree: ast.Module, parents: Mapping[int, ast.AST]) -> bool:
    """Whether every place *tree* names *name* reads one item of it (``grids[k]``)."""
    for n in walk_tree(tree):
        if isinstance(n, ast.Name) and n.id == name:
            parent = parents.get(id(n))
            if not (isinstance(n.ctx, ast.Load) and isinstance(parent, ast.Subscript) and parent.value is n):
                return False
            if not isinstance(parent.ctx, ast.Load) or isinstance(
                parents.get(id(parent)), (ast.Attribute, ast.Subscript)
            ):
                return False
            grand = parents.get(id(parent))
            if isinstance(grand, ast.Call) and grand.func is parent:
                return False
    return True


def _only_used_as_estimator(name: str, tree: ast.Module, parents: Mapping[int, ast.AST]) -> bool:
    """Whether every read of *name* in *tree* calls one of its reading
    methods (``search.fit(X, y)``) or reads a fitted attribute into a value
    (``score = search.best_score_``): nothing changes the estimator built
    under it between its building and its use."""
    for n in walk_tree(tree):
        if not (isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)):
            continue
        parent = parents.get(id(n))
        if not (isinstance(parent, ast.Attribute) and isinstance(parent.ctx, ast.Load)):
            return False
        grand = parents.get(id(parent))
        if isinstance(grand, ast.Call) and grand.func is parent:
            if parent.attr not in _STAND_IN_METHODS:
                return False
        elif isinstance(grand, (ast.Call, ast.Attribute, ast.Subscript, ast.keyword, ast.Starred)):
            return False
    return True


def _cross_validation_reads(
    call: ast.Call, node: ast.Name, tree: ast.Module, user_ns: Mapping[str, Any], parents: Mapping[int, ast.AST]
) -> bool:
    """``cross_val_score(model, X, y, cv=5)``: *node* is ``X`` or ``y``, and
    the function leaves them as they were (`cross_validation_reads_its_arguments`)."""
    if not isinstance(call.func, (ast.Name, ast.Attribute)) or len(call.args) > 3:
        return False
    if any(isinstance(a, ast.Starred) for a in call.args) or any(kw.arg is None for kw in call.keywords):
        return False
    if not (node in call.args[1:3] or any(kw.value is node and kw.arg in ("X", "y") for kw in call.keywords)):
        return False
    fn = resolve_callee(call.func, user_ns)
    if fn is None:
        return False
    estimator = call.args[0] if call.args else next((kw.value for kw in call.keywords if kw.arg == "estimator"), None)
    if estimator is None:
        return False
    estimators = _stand_ins(estimator, tree, user_ns, parents, 0)
    others: list[Any] = []
    for kw in call.keywords:
        if kw.arg in ("estimator", "X", "y"):
            continue
        values = _stand_ins(kw.value, tree, user_ns, parents, 0)
        if values is None:
            return False
        others += values
    return estimators is not None and cross_validation_reads_its_arguments(fn, estimators, others)


def _helper_hands_it_to_proven_calls(
    fn: Any,
    fdef: ast.FunctionDef | ast.AsyncFunctionDef,
    call: ast.Call,
    node: ast.Name,
    tree: ast.Module,
    user_ns: Mapping[str, Any],
    parents: Mapping[int, ast.AST],
    resolve_source: Callable[[str], str | None] | None,
) -> bool:
    """``evaluate(model, X_train, y_train)`` with ``def evaluate(model, X,
    y): model.fit(X, y)``: the helper of the user's hands what it is given
    under *node* only to calls proven to leave it (`proven_unchanged`, read
    on its body with its parameters bound to what *call* hands them: each
    model the loop walks). Its parameters must all be given by name or
    position, or have a default; one whose value is not known stands as
    unknown, so nothing is proven through it."""
    if type(fn) is not types.FunctionType or fn.__code__.co_freevars or not isinstance(fn.__globals__, dict):
        return False
    if fdef.args.vararg or fdef.args.kwarg or node.id not in user_ns:
        return False
    if any(isinstance(a, ast.Starred) for a in call.args) or any(kw.arg is None for kw in call.keywords):
        return False
    positional = positional_param_names(fdef)
    names = all_param_names(fdef)
    if len(call.args) > len(positional):
        return False
    slots: dict[str, ast.expr] = dict(zip(positional, call.args, strict=False))
    for kw in call.keywords:
        if kw.arg not in names or kw.arg in slots:
            return False
        slots[kw.arg] = kw.value
    targets = {p for p, a in slots.items() if a is node}
    if not targets:
        return False
    try:
        signature = signature_of(fn)
    except (TypeError, ValueError):
        return False
    params: list[str] = []
    options: list[list[Any] | None] = []
    for p in names:
        arg = slots.get(p)
        if arg is node:
            values: list[Any] | None = [user_ns[node.id]]
        elif arg is None:
            default = signature.parameters[p].default if p in signature.parameters else inspect.Parameter.empty
            if default is inspect.Parameter.empty:
                return False
            values = [default]
        else:
            values = _stand_ins(arg, tree, user_ns, parents, 0) or [_UNKNOWN_VALUE]
        params.append(p)
        options.append(values)
    combos = _combinations(options)
    if combos is None or _helper_depth[0] >= _HELPER_DEPTH_KEPT:
        return False
    body = ast.Module(body=fdef.body, type_ignores=[])
    # A helper of the notebook's reads its source as the cell's calls do.
    resolver = resolve_source if fn.__globals__ is user_ns else None
    _helper_depth[0] += 1
    try:
        for combo in combos:
            namespace = dict(fn.__globals__)
            namespace.update(zip(params, combo, strict=True))
            if not targets <= proven_unchanged(body, targets, namespace, resolver):
                return False
    finally:
        _helper_depth[0] -= 1
    return True


def _plain_arguments(call: ast.Call) -> list[ast.expr]:
    return [*call.args, *(kw.value for kw in call.keywords if kw.arg is not None)]


def _receiver_values(name: str, tree: ast.Module, user_ns: Mapping[str, Any], depth: int = 0) -> list[Any] | None:
    """The objects *name* holds when the calls of *tree* run on it: the
    namespace's, or, for a loop target, the items its loop walks (those of
    a list or tuple display built as `_stand_ins` builds them); for a name
    *tree* binds once, to an estimator of scikit-learn's built in its text
    (``search = GridSearchCV(model, grid)``) and only used as one, those it
    may build, and what the namespace holds under it. None when that cannot
    be told without running anything."""
    loops = [
        loop
        for loop in walk_tree(tree)
        if isinstance(loop, ast.For) and any(isinstance(n, ast.Name) and n.id == name for n in walk_tree(loop.target))
    ]
    stores = [
        n
        for n in walk_tree(tree)
        if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, (ast.Store, ast.Del))
    ]
    if not loops:
        if not stores:
            return None if name not in user_ns else [user_ns[name]]
        return _built_in_text(name, stores, tree, user_ns, depth)
    if len(loops) != 1 or len(stores) != 1:
        return None
    target, header = loops[0].target, loops[0].iter
    if isinstance(target, ast.Name) and isinstance(header, ast.Name):
        items = user_ns.get(header.id)
        return list(items) if type(items) in (list, tuple) else None
    if isinstance(target, ast.Name) and isinstance(header, (ast.List, ast.Tuple)):
        parents = _parents(tree)
        found: list[Any] = []
        for item in header.elts:
            values = _stand_ins(item, tree, user_ns, parents, depth + 1)
            if values is None:
                return None
            found += values
        return found
    if not (
        isinstance(header, ast.Call)
        and not header.args
        and not header.keywords
        and isinstance(header.func, ast.Attribute)
        and isinstance(header.func.value, ast.Name)
        and type(user_ns.get(header.func.value.id)) is dict
    ):
        return None
    values = list(user_ns[header.func.value.id].values())
    if header.func.attr == "values" and isinstance(target, ast.Name):
        return values
    if (
        header.func.attr == "items"
        and isinstance(target, ast.Tuple)
        and len(target.elts) == 2
        and isinstance(target.elts[1], ast.Name)
        and target.elts[1].id == name
    ):
        return values
    return None


def _parents(tree: ast.AST) -> dict[int, ast.AST]:
    return {id(child): node for node in walk_tree(tree) for child in ast.iter_child_nodes(node)}


def _built_in_text(
    name: str, stores: list[ast.Name], tree: ast.Module, user_ns: Mapping[str, Any], depth: int
) -> list[Any] | None:
    """`_receiver_values` for a name *tree* binds once, by ``name = ...``,
    to an estimator of scikit-learn's it builds (`_stand_ins`), and uses
    only as one (`_only_used_as_estimator`). Before that binding runs (a
    call above it in a loop's first pass) it holds the namespace's value."""
    if len(stores) != 1:
        return None
    parents = _parents(tree)
    assign = parents.get(id(stores[0]))
    if not (isinstance(assign, ast.Assign) and assign.targets == [stores[0]]):
        return None
    if not _only_used_as_estimator(name, tree, parents):
        return None
    values = _stand_ins(assign.value, tree, user_ns, parents, depth + 1)
    if not values or not all(class_module(type(v)).partition(".")[0] == "sklearn" for v in values):
        return None
    return values + ([user_ns[name]] if name in user_ns else [])


def _method_leaves(obj: Any, method: str, call: ast.Call, name: str, user_ns: Mapping[str, Any]) -> bool:
    """Whether *obj*'s *method*, a function of the user's whose source is
    read, leaves what *call* hands it under *name* as it was."""
    try:
        fn = static_attr(type(obj), method)
    except AttributeError:
        return False
    if type(fn) is not types.FunctionType or not is_user_code_file(fn.__code__.co_filename):
        return False
    source_reads.note_object(fn)
    try:
        source = inspect.getsource(fn)
    except SOURCE_RETRIEVAL_ERRORS:
        return False
    try:
        fdef = resolve_function_def(method, lambda _name: source)
    except Exception:  # noqa: BLE001 - unreadable: not proven
        return False
    if fdef is None:
        return False
    # The bound call hands the object as the first parameter.
    bound = ast.Call(
        func=call.func, args=[ast.Name(id="__cash_self__", ctx=ast.Load()), *call.args], keywords=call.keywords
    )
    return _leaves_argument(fdef, bound, name, user_ns, None)


def _leaves_argument(
    fdef: ast.FunctionDef | ast.AsyncFunctionDef,
    call: ast.Call,
    name: str,
    user_ns: Mapping[str, Any],
    resolve_source: Callable[[str], str | None] | None,
) -> bool:
    """Whether *fdef*, called as *call*, can change nothing it is handed
    under *name*: the parameters taking it are neither changed in place by
    its body nor handed on to code whose effect is unknown."""
    try:
        handed, _free = function_handoffs(fdef, user_ns, resolve_source)
        changed = frozenset(handed) | params_mutated_in_function(fdef, resolve_source)
    except Exception:  # noqa: BLE001 - not analysed: not proven
        return False
    return name not in handed_to_params(call, fdef, changed, {})
