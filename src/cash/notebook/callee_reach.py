"""The user's own code a statement reaches when it runs: the functions it
calls, the local modules whose code and data those functions read, and that
data itself.

A statement's inputs name what it mentions. ``m = mylib.mode()`` mentions
``mylib``; what decides its value is ``mode``'s body, the environment that
body reads and the data ``mylib`` holds. Both engines call this with the same
statement text and the live namespace, so they reach the same answer.
"""

from __future__ import annotations

import ast
import dis
import functools
import importlib
import inspect
import operator
import os
import random
import sqlite3
import sys
import textwrap
import types
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from itertools import compress, islice, repeat
from typing import Any, NamedTuple

from cash._referents import get_referents
from cash._user_attrs import attribute_or, has_attribute, instance_of, is_routine

from .._memo import NOTEBOOK_STATEMENTS
from .._type_memo import class_dict, class_flags, class_mro, class_qualname, module_of_class
from .._user_attrs import static_attr, unwrapped
from ..analysis.analysis_budget import AnalysisBudgetExceeded
from ..analysis.ast_util import parse_cached, plain_statement, walk_tree
from ..analysis.bytecode import NAME_LOADS, argvals
from ..analysis.callee_effects import source_global_mutations
from ..analysis.handed_callables import handed_callable_values
from ..analysis.helper_code import own_code_is_user
from ..analysis.mutations import MUTATING_METHODS
from ..diagnostics import warn_diagnostic
from ..effects import ENVIRON_NAMES, dotted_name
from ..exceptions import SOURCE_RETRIEVAL_ERRORS, CashCacheIneffectiveWarning
from ..loaded_modules import loaded_module
from ..source_reading import getsource
from ..tracking.function_tracker import is_local_module
from ..tracking.randomness import get_drawing_rng_modules, get_seeding_rng_modules
from ..tracking.randomness.detect import get_value_seeding_rng_modules
from ..value_types import IMMUTABLE_PRIMS, INTERPRETER_MANAGED_GLOBALS, is_runtime_machinery

__all__ = [
    "CWD",
    "ENVIRON",
    "Reach",
    "class_data",
    "helper_seeded_modules",
    "seed_only_call_modules",
    "notebook_module",
    "module_globals",
    "module_holders",
    "module_state_names",
    "import_state_writes",
    "library_streams_read",
    "local_module_data_imported",
    "module_state_writes",
    "one_walk",
    "process_state_writes",
    "reached_user_code",
    "reads_a_builtin",
    "rebound_modules",
    "state_holders",
]


class Reach(NamedTuple):
    """What :func:`reached_user_code` found."""

    #: User functions the statement can call, in the order first met.
    functions: tuple[types.FunctionType, ...]
    #: Names of the local modules whose code or data those functions use.
    modules: frozenset[str]
    #: ``(label, value)`` of each piece of a local module's data the code
    #: reads, sorted by label: ``mylib.K`` read by ``mylib.from_k``,
    #: ``mylib.Settings.scale``. What the module's source says is not the
    #: whole story: ``mylib.K = 7`` in a cell, or ``mylib.set_k(7)``, changes
    #: what ``from_k`` returns and leaves the file as it was. A global one of
    #: the reached functions changes itself (``_counter += n``) is left out:
    #: keyed on its value before the call, the statement would key anew on
    #: every run, as a notebook global a called function changes is not.
    data: tuple[tuple[str, Any], ...] = ()
    #: ``(label, value)`` of each function, or other routine, found at a
    #: module's attribute (``m.get``), sorted by label, whoever writes it.
    #: Its code is followed (`functions`), not which one the attribute
    #: holds: a call keyed within one statement, where the module's lineage
    #: stays put, needs that (`held_code_component`).
    code_at: tuple[tuple[str, Any], ...] = ()


_EMPTY = Reach((), frozenset())

#: Inside `one_walk`: what each class was found to be (`_Found._class`),
#: keyed by the class and the namespace asked from. Empty outside it.
_WALKS: list[dict[tuple[str, type, int], bool]] = []


@contextmanager
def one_walk() -> Iterator[None]:
    """Decide each class a walk meets at most once inside the block.

    For a stretch where no code of the notebook runs -- the upstream
    simulation, which asks every cell above the one being checked what it
    reaches. A cell reading a pandas frame meets ``DataFrame``, whose 500
    members `_Found._users_class` reads for a function of the notebook's:
    in a 300-cell notebook of such cells that was 66-80 ms before every cell.
    Outside the block every walk decides again, as a cell may have given a
    class a method since (``pd.DataFrame.report = report``)."""
    _WALKS.append(_WALKS[-1] if _WALKS else {})
    try:
        yield
    finally:
        _WALKS.pop()


def reached_user_code(code: str, namespace: Mapping[str, Any] | None, *, close: bool = True) -> Reach:
    """The user functions *code* can call and the local modules it reaches.

    Followed: a name bound to a function, to a class (its ``__init__``), or
    to a local module; ``module.attr`` chains through local modules; the
    globals a notebook function reads when called, and ``module.attr`` in its
    body, transitively; and from each local module reached, the local modules
    its own names come from. A function belongs to the user when it was defined in *namespace*
    (a cell) or in their own code (`own_code_is_user`).

    Without *close*, the local modules the reached ones take their names
    from are left out: what calling the reached functions can change, not
    all the data they may lead to (`module_globals`).
    """
    if not code or not namespace:
        return _EMPTY
    steps = names_read(code)
    taken = _taken_from_libraries(code, namespace)
    if not taken and (not steps or all(_leads_nowhere(namespace, root, attrs) for root, attrs in steps)):
        return _EMPTY
    found = _Found(namespace)
    for module, attr in taken:
        found.value(vars(module).get(attr), f"{module.__name__}.{attr}")
    for root, attrs in steps:
        if attrs:
            found.chain(root, attrs)
        else:
            found.value(namespace.get(root))
    if close:
        found.close_modules()
    data = tuple(sorted(item for item in found.data.items() if item[0] not in found.written))
    return Reach(tuple(found.functions), frozenset(found.modules), data, tuple(sorted(found.code_at.items())))


def reads_a_builtin(code: str, namespace: Mapping[str, Any] | None, names: frozenset[str]) -> bool:
    """Whether *code*, or a user function it reaches (`reached_user_code`),
    loads one of *names* as a plain name: ``id`` in ``keys[3] = id(p)`` or
    in the body of ``make_keys(p)`` it calls. ``f"{x!r}"`` reads ``repr``.
    True for code that does not parse."""
    tree = parse_cached(code)
    if tree is None:
        return True
    repr_conversion = ord("r") if "repr" in names else None
    for node in walk_tree(tree):
        kind = type(node)
        if kind is ast.Name and node.id in names:
            return True
        if kind is ast.FormattedValue and node.conversion == repr_conversion:  # f"{x!r}"
            return True
    return any(
        not names.isdisjoint(_loaded_globals(co))
        for fn in reached_user_code(code, namespace).functions
        for co in _code_objects(fn.__code__)
    )


def class_data(classes: Iterable[type], namespace: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    """``(label, value)`` of the local modules' data the methods of *classes*
    read, as :attr:`Reach.data` gives it: their class attributes, the module
    globals their code loads, and what the helpers they call read in turn.

    For objects a statement reaches without naming their module
    (``orders = pickle.load(f)``, then ``o.total()``): ``mylib.K = 7`` in
    a cell changes what ``total`` returns, and no name the statement reads
    leads to ``K``."""
    found = _Found(namespace)
    for cls in classes:
        if type(cls) is types.FunctionType:
            # A function of the user's module held as it is (``[mylib.helper]``).
            found.value(cls)
        else:
            found._class(cls)
    return tuple(sorted(item for item in found.data.items() if item[0] not in found.written))


def _leads_nowhere(namespace: Mapping[str, Any], root: str, attrs: tuple[str, ...]) -> bool:
    """Whether `_Found` would take nothing from the step ``root.attrs``:
    every value it meets is ``None``, a library module, a C routine
    (``print``, ``np.arange``), a C type or an instance of one
    (`_FOREIGN_C_TYPES`). Asked before a walk is set up: the upstream scan
    asks for every cell above on every cell, and most steps are ``x1``,
    ``np.arange`` or ``print``. Decides each value as `_Found.value` and
    `_Found.chain` would, in their order; anything else is walked."""
    obj = namespace.get(root)
    if not attrs:
        return _inert(obj)
    for attr in reversed(attrs):
        if not instance_of(obj, types.ModuleType):
            return True  # `_Found.chain` stops here
        if _holds_notebook_data(obj) or _set_on_by_the_notebook(obj, attr):
            return False
        obj = vars(obj).get(attr)
        if not _inert(obj):
            return False
    return True


def _inert(value: Any) -> bool:
    """`_Found.value` of *value*, found with no label, adds nothing."""
    if instance_of(value, types.ModuleType):
        return not _is_local(value)
    if instance_of(value, (types.MethodType, types.FunctionType)):
        return False
    if instance_of(value, type):
        # A C type of no local module: its ``__init__`` is a slot, if any.
        return value in _FOREIGN_C_TYPES
    return value is None or type(value) in _FOREIGN_C_TYPES or is_routine(value)


@functools.lru_cache(maxsize=NOTEBOOK_STATEMENTS)
def names_read(code: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """What :func:`reached_user_code` looks up for *code*, in the order its
    walk meets it: ``(name, ())`` for a name read, ``(root, attrs)`` for
    each ``root.a.b`` chain (``attrs`` innermost first); empty when *code*
    does not parse.

    The text alone decides it, so it is found once per text. The upstream
    scan asks for every cell above on every cell: walking each cell's tree
    again was 0.14 s of a cell at the end of a 400-cell notebook.
    """
    tree = parse_cached(code)
    if tree is None:
        return ()
    steps: list[tuple[str, tuple[str, ...]]] = []
    for node in walk_tree(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            steps.append((node.id, ()))
        elif isinstance(node, ast.Attribute):
            attrs: list[str] = []
            root: ast.expr = node
            while isinstance(root, ast.Attribute):
                attrs.append(root.attr)
                root = root.value
            if isinstance(root, ast.Name):
                steps.append((root.id, tuple(attrs)))
    return tuple(steps)


def module_state_writes(code: str, namespace: Mapping[str, Any] | None) -> frozenset[str]:
    """The local modules whose state *code* sets, by name.

    ``mylib.K = 7``, ``mylib.CONFIG["k"] = 7``, ``mylib.K += 1``,
    ``del mylib.K``, ``setattr(mylib, "K", 7)``, ``mylib.REGISTRY.update(...)``
    and a call of a module function that changes the module's globals
    (``mylib.set_k(7)``, or ``set_k(7)`` imported from it), or of a notebook
    function whose body does any of these, and ``importlib.reload(mylib)``,
    which sets every global anew. The same through a name holding
    what the module holds (``CONFIG["k"] = 7`` after ``from mylib import
    CONFIG``, ``cfg["k"] = 7`` after ``cfg = mylib.CONFIG``), through a bare
    decorator (``@mylib.register``), and through a method of the module's
    class whose body stores on the class (``cls.k = k``, ``type(self).k =
    k``) or on an instance the module holds. A method of the user's is
    followed into its body; only a library's method (``dict.update``) is
    judged by its name. A reload runs the module's top level again and drops
    all of these; the notebook's cells that made them are what puts them
    back. A ``def`` sets nothing: its body runs when the function is called.
    """
    if not code or not namespace:
        return frozenset()
    tree = parse_cached(code)
    # A plain statement (`plain_statement`) stores on no attribute or item
    # and calls nothing: it binds names, which sets nothing on a module.
    if tree is None or plain_statement(tree):
        return frozenset()
    found: set[str] = set()
    _state_writes(tree.body, namespace, found, set(), aliases=_module_aliases(tree.body, namespace))
    return frozenset(found)


#: What a statement can change of the process the notebook runs in, which a
#: kernel restart puts back as the shell started it: its environment
#: variables, its working directory, and a registry the process keeps
#: outside any variable (`cash.tracking.process_registries`: the warnings
#: filters, a logger's level, ``np.seterr``, ``sys.setrecursionlimit``,
#: ``atexit.register``), seen changed as the statement ran.
ENVIRON = "environ"
CWD = "cwd"
REGISTRY = "registry"

#: Methods of ``os.environ`` that change it.
_ENVIRON_SETTING_METHODS = frozenset({"update", "pop", "popitem", "setdefault", "clear", "__setitem__", "__delitem__"})
#: The functions that change the environment or the working directory, and
#: how they are spelled where the namespace cannot say (after a restart).
_PROCESS_SETTERS: tuple[tuple[Any, str], ...] = (
    (os.chdir, CWD),
    (attribute_or(os, "fchdir", None), CWD),
    (os.putenv, ENVIRON),
    (attribute_or(os, "unsetenv", None), ENVIRON),
)
_PROCESS_SPELLINGS = {"os.chdir": CWD, "os.fchdir": CWD, "os.putenv": ENVIRON, "os.unsetenv": ENVIRON}

#: ``module -> functions`` that set a registry the process keeps outside any
#: variable (`cash.tracking.process_registries`). The run of a statement
#: sees such a write only when it changes what it finds: one finding the
#: setting already made (``setLevel(5)`` on a logger at 5, left so by an
#: earlier spelling of the cell) changes nothing, and was stored, so after
#: a restart the setting was not made again. Named here, the call is a
#: write of the process whatever it finds, as ``os.chdir`` is.
_REGISTRY_FUNCTIONS: dict[str, tuple[str, ...]] = {
    "atexit": ("register",),
    "calendar": ("setfirstweekday",),
    "codecs": ("register",),
    "copyreg": ("pickle",),
    "decimal": ("setcontext",),
    "logging": ("basicConfig", "captureWarnings", "disable"),
    "numpy": ("seterr", "seterrcall", "set_printoptions"),
    "signal": ("signal",),
    "sys": (
        "addaudithook",
        "set_int_max_str_digits",
        "setprofile",
        "setrecursionlimit",
        "setswitchinterval",
        "settrace",
    ),
    "threading": ("setprofile", "settrace"),
    "time": ("tzset",),
    "warnings": ("filterwarnings", "resetwarnings", "simplefilter"),
}
_REGISTRY_SPELLINGS = frozenset(
    f"{alias}.{name}"
    for module, names in _REGISTRY_FUNCTIONS.items()
    for alias in ((module, "np") if module == "numpy" else (module,))
    for name in names
)
#: The methods of ``logging.Logger`` that set its level, handlers or filters.
_LOGGER_SETTERS = frozenset({"setLevel", "addHandler", "removeHandler", "addFilter", "removeFilter"})
#: Blocks that put back, as they end, the registry set in them.
_RESTORING_BLOCKS = (("warnings", "catch_warnings"), ("numpy", "errstate"), ("numpy", "printoptions"))


def _registry_function(callee: Any) -> bool:
    """Whether *callee* is one of `_REGISTRY_FUNCTIONS`, of a module loaded."""
    name = attribute_or(callee, "__name__", None)
    if not isinstance(name, str):
        return False
    for module_name, names in _REGISTRY_FUNCTIONS.items():
        if name in names:
            module = loaded_module(module_name)
            if module is not None and vars(module).get(name) is callee:
                return True
    return False


def _sets_a_logger(func: ast.Attribute, callee: Any, receiver: Any, namespace: Mapping[str, Any]) -> bool:
    """Whether calling *func* sets a logger's level, handlers or filters:
    ``log.setLevel(5)`` on a logger the namespace holds, or
    ``logging.getLogger("app").setLevel(5)``."""
    if func.attr not in _LOGGER_SETTERS:
        return False
    logging = loaded_module("logging")
    if logging is None:
        return False
    if callee is not None:
        return isinstance(receiver, logging.Logger) and attribute_or(logging.Logger, func.attr, None) is callee
    made = func.value
    return isinstance(made, ast.Call) and _static_value(made.func, namespace)[0] is logging.getLogger


def _restores_the_registry(node: ast.With | ast.AsyncWith, namespace: Mapping[str, Any]) -> bool:
    """Whether *node* is a block that puts back the setting made in it
    (``with warnings.catch_warnings(): warnings.simplefilter("ignore")``)."""
    for item in node.items:
        made = item.context_expr
        if not isinstance(made, ast.Call):
            continue
        value = _static_value(made.func, namespace)[0]
        for module_name, name in _RESTORING_BLOCKS:
            module = loaded_module(module_name)
            if value is not None and module is not None and vars(module).get(name) is value:
                return True
            if value is None and dotted_name(made.func) in {f"{module_name}.{name}", f"np.{name}"}:
                return True
    return False


def process_state_writes(code: str, namespace: Mapping[str, Any] | None) -> frozenset[str]:
    """What of the process *code* changes: `ENVIRON` for ``os.environ["K"] =
    v``, ``del os.environ["K"]``, ``os.environ.update(...)``, ``os.putenv``;
    `CWD` for ``os.chdir(d)``; `REGISTRY` for a call that sets a registry
    the process keeps (`_REGISTRY_FUNCTIONS`, a logger's `_LOGGER_SETTERS`)
    outside a block that puts it back. Written in it, or in a function it calls: a
    notebook function is followed into its body (``setup()`` doing
    ``os.environ["MODE"] = "b"``), and so is the user's module function and
    the helpers it calls (``mylib.go(d)`` doing ``os.chdir(d)``), as for the
    state of a module (`module_state_writes`).

    A kernel restart puts both back as the shell started them; the
    statements that changed them are what puts the notebook's values back.
    """
    if not code:
        return frozenset()
    tree = parse_cached(code)
    if tree is None or plain_statement(tree):
        return frozenset()
    process: set[str] = set()
    _state_writes(tree.body, namespace or {}, None, set(), process)
    return frozenset(process)


def _is_environ(expr: ast.expr, namespace: Mapping[str, Any]) -> bool:
    """Whether *expr* is the process environment: ``os.environ``, an alias
    of it, or (with nothing in the namespace to say) one spelled so."""
    value, _ = _static_value(expr, namespace)
    if value is not None:
        return value is os.environ or value is attribute_or(os, "environb", None)
    return dotted_name(expr) in ENVIRON_NAMES


def _process_call(
    func: ast.expr, callee: Any, namespace: Mapping[str, Any], receiver: Any = None, restored: bool = False
) -> str | None:
    """`ENVIRON`, `CWD` or `REGISTRY` when calling *func* (resolved to
    *callee*, a method of *receiver*) changes that of the process. *restored*
    when the call is in a block that puts the registries back
    (`_restores_the_registry`)."""
    if callee is not None:
        for setter, kind in _PROCESS_SETTERS:
            if setter is not None and callee is setter:
                return kind
    if isinstance(func, ast.Attribute) and func.attr in _ENVIRON_SETTING_METHODS and _is_environ(func.value, namespace):
        return ENVIRON
    if not restored:
        if callee is not None and _registry_function(callee):
            return REGISTRY
        if isinstance(func, ast.Attribute) and _sets_a_logger(func, callee, receiver, namespace):
            return REGISTRY
    if callee is not None:
        return None
    spelled = dotted_name(func) or ""
    if not restored and spelled in _REGISTRY_SPELLINGS:
        return REGISTRY
    return _PROCESS_SPELLINGS.get(spelled)


def _state_writes(
    statements: Iterable[ast.AST],
    namespace: Mapping[str, Any],
    found: set[str] | None,
    followed: set[int],
    process: set[str] | None = None,
    *,
    follow: bool = True,
    in_function: bool = False,
    aliases: Mapping[str, types.ModuleType] | None = None,
) -> None:
    """Add to *found* (unless None) the local modules *statements* set state
    on, run with *namespace* as their globals; *followed* are the notebook
    functions already walked. With *process*, add to it what of the process
    they change (`process_state_writes`). Without *follow*, a call is judged by
    what it calls, not followed into a body. *in_function* when *statements*
    are a function's body: a function defined in it is read as run, since it
    is made to be called there (``def inner(): import cnt; cnt.k += 1``,
    then ``inner()``), and nothing names it to follow. *aliases*: the names
    *statements* themselves bind to a module (`_module_aliases`).

    This is the one walk that follows a statement into the notebook
    functions it calls: whatever else a statement's helpers can change is
    looked for here, so the bodies are read once, the same way."""

    def rooted(node: ast.expr) -> None:
        """Add the local module the store target *node* sets something on:
        through the module (``mylib.CONFIG["k"]``), or through a name holding
        what the module holds (``CONFIG["k"]`` after ``from mylib import
        CONFIG``, ``cfg["k"]`` after ``cfg = mylib.CONFIG``, ``Cfg.k``)."""
        if found is None or not isinstance(node, (ast.Attribute, ast.Subscript)):
            return
        if isinstance(node, ast.Attribute):
            home = _set_on_a_module(node.value, namespace, aliases)
            if home is not None:
                _note_set_on_a_library(home, node.attr)
                found.add(home)
                return
        else:
            # ``vars(textwrap)["rv"] = v``, ``textwrap.__dict__["rv"] = v``.
            owner = _module_dict_of(node.value)
            home = _set_on_a_module(owner, namespace, aliases) if owner is not None else None
            if home is not None:
                key = node.slice
                _note_set_on_a_library(home, key.value if isinstance(key, ast.Constant) else _ANY_NAME)
                found.add(home)
                return
        changed_in_place(node.value)

    statements = list(statements)
    # ``def bump(): import cnt; cnt.k += 1``: a module the statements
    # import binds a local, not one of *namespace*'s names.
    imported = _imported_modules(statements)
    taken_from = _taken_by_from_imports(statements)
    # ``sa = setattr; sa(cnt, 'k', 1)``.
    setters = {"setattr", "delattr"} | _bound_to_setters(statements)

    def changed_in_place(root: ast.expr) -> None:
        """Add the local module whose state changes when *root* is changed in place."""
        if found is None:
            return
        while isinstance(root, (ast.Attribute, ast.Subscript)):
            root = root.value
        if isinstance(root, ast.Name):
            value = namespace.get(root.id)
            if value is None:
                value = imported.get(root.id)
            if value is None and root.id in taken_from:
                # ``from cnt import d; d['k'] += 1``: what it took from the
                # module is the module's state.
                value = taken_from[root.id]
            home = _state_home(value, namespace)
            if home is not None:
                found.add(home)

    def called(func: ast.expr, node: ast.Call | None) -> None:
        """What calling *func* sets state on: the function it names, followed
        into its body -- a method or a class method of a local module's class
        too (``Cfg.tune(5)`` doing ``cls.k = k``) -- or, for a method no
        Python code of the user's runs (``CONFIG.update(...)``), the
        receiver when the method's name says it changes it."""
        callee, kind, receiver = _resolve_call(func, namespace)
        if process is not None:
            changed = _process_call(func, callee, namespace, receiver, node is not None and id(node) in restored)
            if changed is not None:
                process.add(changed)
        users = followed_into(callee, kind, receiver)
        if node is None or users or found is None:
            return
        if isinstance(func, ast.Name) and func.id in setters and node.args:
            target = None
            if isinstance(node.args[0], ast.Name):
                # ``import cnt; setattr(cnt, 'k', 1)``: the import binds a local.
                target = namespace.get(node.args[0].id, imported.get(node.args[0].id))
            home = _set_on_a_module(node.args[0], namespace, aliases)
            if home is not None:
                name = node.args[1] if len(node.args) > 1 else None
                _note_set_on_a_library(home, name.value if isinstance(name, ast.Constant) else _ANY_NAME)
            else:
                home = _state_home(target, namespace)
            if home is not None:
                found.add(home)
        elif isinstance(func, ast.Attribute) and func.attr in MUTATING_METHODS:
            # ``vars(textwrap).update(rv=v)``, ``textwrap.__dict__.setdefault("rv", v)``.
            owner = _module_dict_of(func.value)
            home = _set_on_a_module(owner, namespace, aliases) if owner is not None else None
            if home is None:
                changed_in_place(func.value)
                return
            names = [kw.arg for kw in node.keywords if kw.arg is not None]
            first = node.args[0] if node.args else None
            if func.attr in ("setdefault", "pop") and isinstance(first, ast.Constant):
                names.append(first.value)
            elif node.args or len(names) < len(node.keywords) or not names:
                names.append(_ANY_NAME)
            for name in names:
                _note_set_on_a_library(home, name)
            found.add(home)

    def followed_into(callee: Any, kind: str, receiver: Any) -> bool:
        """Follow the function *callee* into its body; whether it is the
        user's (its body, not its name, says what it changes)."""
        users = type(callee) is types.FunctionType and _is_users_function(callee, namespace)
        if type(callee) is types.FunctionType and follow:
            # A method handed over on each of many objects (``o.total`` for
            # each order) is one function: its body is read once.
            kept = modules_of.get(id(callee))
            if kept is None or kept[0] is not callee:
                kept = modules_of[id(callee)] = (callee, _modules_changed_by(callee, namespace, process))
            modules = kept[1]
            if found is not None:
                found.update(modules)
                if users:
                    found.update(_class_state_written(callee, kind, receiver, namespace))
            if callee.__globals__ is namespace and id(callee) not in followed:
                followed.add(id(callee))
                _state_writes(_function_body(callee), namespace, found, followed, process, in_function=True)
        return users

    #: ``id(function) -> (function, _modules_changed_by of it)``.
    modules_of: dict[int, tuple[types.FunctionType, set[str]]] = {}

    def handed(node: ast.Call) -> None:
        """Follow what the call is handed that the callee calls: a function
        of a local module handed to ``s.apply`` runs as much as one called by
        name (``s.apply(helpers.record)``, ``s.map(count)``)."""
        try:
            values = handed_callable_values(node, namespace)
        except AnalysisBudgetExceeded:
            # What it is handed could not be read within the statement's
            # analysis budget: any of it may set state on any local module.
            # What of the process it changes is seen as it runs instead
            # (``StatementProcessor``, for a statement past its budget).
            if found is not None:
                found.update(module.__name__ for module in _local_modules() if vars(module) is not namespace)
            return
        for value in values:
            followed_into(*_as_handed_callee(value))

    #: The ids of the calls in a block that puts the registries back.
    restored: set[int] = set()
    pending = list(statements)
    while pending:
        node = pending.pop()
        if (
            process is not None
            and isinstance(node, (ast.With, ast.AsyncWith))
            and _restores_the_registry(node, namespace)
        ):
            restored.update(id(sub) for part in node.body for sub in walk_tree(part) if isinstance(sub, ast.Call))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # A bare decorator (``@mylib.register``) is a call of what it
            # names, made when the definition runs.
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call):
                    called(decorator, None)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            # What runs at definition: the decorators and the defaults.
            pending.extend(attribute_or(node, "decorator_list", ()))
            pending.extend(d for d in (*node.args.defaults, *node.args.kw_defaults) if d is not None)
            if in_function:
                pending.extend(node.body if isinstance(node.body, list) else [node.body])
            continue
        pending.extend(ast.iter_child_nodes(node))
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for target in targets:
                for part in walk_tree(target):
                    if isinstance(part, ast.expr) and isinstance(attribute_or(part, "ctx", None), (ast.Store, ast.Del)):
                        rooted(part)
                        if (
                            process is not None
                            and isinstance(part, ast.Subscript)
                            and _is_environ(part.value, namespace)
                        ):
                            process.add(ENVIRON)
        elif isinstance(node, ast.Call):
            if found is not None and node.args and _static_value(node.func, namespace)[0] is importlib.reload:
                # A reload runs the module's top level again: every global it
                # has is set anew, whatever the cells above set on it.
                target = _static_value(node.args[0], namespace)[0]
                if issubclass(type(target), types.ModuleType) and _is_local(target):
                    found.add(target.__name__)
            called(node.func, node)
            if node.args or node.keywords:
                handed(node)


def made_as_it_ran(module: types.ModuleType) -> bool:
    """Is *module* one code made as it ran (``types.ModuleType('cnt')``,
    put in ``sys.modules``): no file, no import spec, no builtin? Its state
    is the notebook's as much as a local module's is."""
    return (
        attribute_or(module, "__file__", None) is None
        and attribute_or(module, "__spec__", None) is None
        and module.__name__ not in sys.builtin_module_names
        and module.__name__ != "__main__"
    )


def _taken_by_from_imports(statements: Iterable[ast.AST]) -> dict[str, types.ModuleType]:
    """The loaded module each ``from M import x`` among *statements* took
    a value other than a submodule from, by the name it binds."""
    taken: dict[str, types.ModuleType] = {}
    for statement in statements:
        for node in walk_tree(statement):
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                module = sys.modules.get(node.module)
                if module is None:
                    continue
                for alias in node.names:
                    if alias.name != "*" and f"{node.module}.{alias.name}" not in sys.modules:
                        taken[alias.asname or alias.name] = module
    return taken


def _bound_to_setters(statements: Iterable[ast.AST]) -> set[str]:
    """The names *statements* bind to ``setattr`` or ``delattr``."""
    return {
        target.id
        for statement in statements
        for node in walk_tree(statement)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in ("setattr", "delattr")
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def _imported_modules(statements: Iterable[ast.AST]) -> dict[str, types.ModuleType]:
    """The loaded modules an ``import`` among *statements* binds, by the
    name it binds: ``import cnt``, ``import a.b`` (``a``), ``import a as
    b``, ``from pkg import mod``."""
    bound: dict[str, types.ModuleType] = {}
    for statement in statements:
        for node in walk_tree(statement):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name if alias.asname else alias.name.partition(".")[0]
                    module = sys.modules.get(name)
                    if module is not None:
                        bound[alias.asname or name] = module
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for alias in node.names:
                    module = sys.modules.get(f"{node.module}.{alias.name}")
                    if module is not None:
                        bound[alias.asname or alias.name] = module
    return bound


def _as_handed_callee(value: Any) -> tuple[Any, str, Any]:
    """``(function, kind, receiver)`` calling the handed callable *value*
    runs, as `_resolve_call` names a call target."""
    if type(value) is types.MethodType:
        receiver = value.__self__
        return value.__func__, "classmethod" if isinstance(receiver, type) else "method", receiver
    if isinstance(value, type):
        try:
            return static_attr(value, "__init__"), "method", value
        except AttributeError:
            return None, "function", None
    if type(value) is types.FunctionType:
        return value, "function", None
    try:
        return static_attr(type(value), "__call__"), "method", value
    except AttributeError:
        return None, "function", None


def import_state_writes(code: str, namespace: Mapping[str, Any] | None) -> frozenset[str]:
    """The local modules, other than the ones it imports, whose state the
    import statements in *code* set by running the imported modules' top
    level: ``import plugin`` where ``plugin.py`` does ``@mylib.register``.

    Asked after the statement ran, when what it imported is loaded: a
    restart drops the registration with ``mylib``, and the import is one of
    the statements that put it there."""
    if not code or "import" not in code or not namespace:
        return frozenset()
    tree = parse_cached(code)
    if tree is None:
        return frozenset()
    names: list[str] = []
    for node in walk_tree(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.append(node.module)
            names.extend(f"{node.module}.{alias.name}" for alias in node.names if alias.name != "*")
    found: set[str] = set()
    imported: set[str] = set()
    for name in names:
        module = sys.modules.get(name)
        if not issubclass(type(module), types.ModuleType) or not _is_local(module):
            continue
        imported.add(module.__name__)
        try:
            body = parse_cached(inspect.getsource(module))
        except SOURCE_RETRIEVAL_ERRORS:
            continue
        if body is not None:
            _state_writes(body.body, vars(module), found, set())
    return frozenset(found - imported)


def _is_users_function(fn: types.FunctionType, namespace: Mapping[str, Any]) -> bool:
    """Defined in a cell (its globals are *namespace*) or in a local module:
    its body says what it changes, not its name."""
    if fn.__globals__ is namespace:
        return True
    home = _loaded(fn.__globals__.get("__name__"))
    return home is not None and _is_local(home)


def _set_on_a_module(
    owner: ast.expr, namespace: Mapping[str, Any], aliases: Mapping[str, types.ModuleType] | None = None
) -> str | None:
    """The module, a library's too, that *owner* names, when a name is set
    on it right there: ``textwrap.rv = v``, ``setattr(textwrap, "rv", v)``.
    Not one of the notebook's own globals. A library's module is state of
    the process as a local one is: with every statement stored, ``print(
    textwrap.rv)`` below such a statement was keyed on the import alone, and
    printed the value from before an edit."""
    module = _module_named(owner, namespace, aliases)
    if not instance_of(module, types.ModuleType) or vars(module) is namespace:
        return None
    name = attribute_or(module, "__name__", None)
    return name if isinstance(name, str) and sys.modules.get(name) is module else None


def _module_named(
    owner: ast.expr, namespace: Mapping[str, Any], aliases: Mapping[str, types.ModuleType] | None = None
) -> Any:
    """What *owner* names: a global, a name the code itself bound to a
    module (*aliases*), ``sys.modules["textwrap"]`` with ``sys`` the
    notebook's, or ``importlib.import_module("textwrap")`` and
    ``__import__("textwrap")`` of a module already loaded."""
    if isinstance(owner, ast.Name):
        if aliases and owner.id in aliases:
            return aliases[owner.id]
        return namespace.get(owner.id)
    if isinstance(owner, ast.Call) and len(owner.args) == 1 and not owner.keywords:
        name = owner.args[0]
        if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
            return None
        func = owner.func
        if isinstance(func, ast.Name) and func.id == "__import__" and "__import__" not in namespace:
            return sys.modules.get(name.value.partition(".")[0])
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "import_module"
            and isinstance(func.value, ast.Name)
            and namespace.get(func.value.id) is importlib
        ) or (isinstance(func, ast.Name) and namespace.get(func.id) is importlib.import_module):
            return sys.modules.get(name.value)
        return None
    if (
        isinstance(owner, ast.Subscript)
        and isinstance(owner.slice, ast.Constant)
        and isinstance(owner.slice.value, str)
        and isinstance(owner.value, ast.Attribute)
        and owner.value.attr == "modules"
        and isinstance(owner.value.value, ast.Name)
        and namespace.get(owner.value.value.id) is sys
    ):
        return sys.modules.get(owner.slice.value)
    return None


def _module_aliases(statements: Iterable[ast.stmt], namespace: Mapping[str, Any]) -> dict[str, types.ModuleType]:
    """The names *statements* bind to a module already loaded, for a store
    through one later in them: ``m = sys.modules["textwrap"]; m.k = v``,
    ``import textwrap as m; m.k = v`` in one statement's text."""
    aliases: dict[str, types.ModuleType] = {}
    for node in statements:
        if isinstance(node, ast.Import):
            for alias in node.names:
                module = sys.modules.get(alias.name if alias.asname else alias.name.partition(".")[0])
                if module is not None:
                    aliases[alias.asname or alias.name.partition(".")[0]] = module
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            module = _module_named(node.value, namespace, aliases)
            if instance_of(module, types.ModuleType):
                aliases[node.targets[0].id] = module
            else:
                aliases.pop(node.targets[0].id, None)
    return aliases


def _module_dict_of(node: ast.expr) -> ast.expr | None:
    """The module expression whose namespace *node* is: ``vars(textwrap)``,
    ``textwrap.__dict__``."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "vars"
        and len(node.args) == 1
    ):
        return node.args[0]
    if isinstance(node, ast.Attribute) and node.attr == "__dict__":
        return node.value
    return None


#: ``module -> names`` the notebook's statements set on a library's module
#: in this process (`_set_on_a_module`), `_ANY_NAME` for a name spelled at
#: run time. Read as the data of a local module is read (`_Found`): ``import
#: textwrap as tw; tw.rv = v`` moved ``tw`` only, and ``import textwrap;
#: print(textwrap.rv)`` below it, under a name bound afresh, was keyed on its
#: import alone. Its value is folded instead, whatever name it is read by.
#: Process-wide and never cleared, as the module is: the value set stays on
#: it after ``%cash_off`` or a new ``Cash``. A name folded that nothing set
#: any more costs a key input, never a wrong result.
_SET_ON_LIBRARIES: dict[str, set[str]] = {}
_ANY_NAME = "*"


def local_module_data_imported(code: str) -> list[tuple[str, str, Any]]:
    """``(name, label, value)`` of each piece of a local module's data a
    ``from mylib import CONFIG`` at the top of *code* binds: the name it
    binds, the module's label for the data (``mylib.CONFIG``, as
    :attr:`Reach.data` gives it) and what the module holds there now.

    Not a function, a class or a module, which other channels key, and
    only from a module already loaded: what an import of a module not
    loaded yet binds is known once it ran.
    """
    if "import" not in code:
        return []
    tree = parse_cached(code)
    if tree is None:
        return []
    found: list[tuple[str, str, Any]] = []
    for node in tree.body:
        if not (isinstance(node, ast.ImportFrom) and node.module and not node.level):
            continue
        module = sys.modules.get(node.module)
        if not (instance_of(module, types.ModuleType) and _is_local(module)):
            continue
        names = vars(module)
        for alias in node.names:
            if alias.name == "*" or alias.name not in names:
                continue
            value = names[alias.name]
            if _is_data(value):
                found.append((alias.asname or alias.name, f"{module.__name__}.{alias.name}", value))
    return found


def _taken_from_libraries(code: str, namespace: Mapping[str, Any]) -> list[tuple[types.ModuleType, str]]:
    """``(module, name)`` for each name *code* takes, not as ``module.name``,
    that the notebook set on a library's module: ``from textwrap import
    rv`` after ``tw.rv = v`` holds the value set, under a name bound
    afresh, as ``getattr(textwrap, "rv")`` reads it (every name set on the
    module, for a name spelled at run time), and as ``sys.modules["textwrap"].
    rv``, ``importlib.import_module("textwrap").rv``, ``vars(textwrap)["rv"]``
    and ``textwrap.__dict__["rv"]`` read it."""
    if not _SET_ON_LIBRARIES or not any(word in code for word in _TAKEN_BY):
        return []
    tree = parse_cached(code)
    if tree is None:
        return []
    taken = []
    for node in walk_tree(tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module in _SET_ON_LIBRARIES:
            module = sys.modules.get(node.module)
            taken.extend(
                (module, alias.name)
                for alias in node.names
                if module is not None and _set_on_by_the_notebook(module, alias.name)
            )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
        ):
            module = _module_named(node.args[0], namespace)
            names = _SET_ON_LIBRARIES.get(attribute_or(module, "__name__", None)) if module is not None else None
            if not names:
                continue
            key = node.args[1]
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                if _set_on_by_the_notebook(module, key.value):
                    taken.append((module, key.value))
            else:
                taken.extend((module, name) for name in sorted(names) if name != _ANY_NAME)
        elif isinstance(node, ast.Attribute) and not isinstance(node.value, ast.Name):
            module = _module_named(node.value, namespace)
            if instance_of(module, types.ModuleType) and _set_on_by_the_notebook(module, node.attr):
                taken.append((module, node.attr))
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            owner = _module_dict_of(node.value)
            module = _module_named(owner, namespace) if owner is not None else None
            if not instance_of(module, types.ModuleType):
                continue
            key = node.slice
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                if _set_on_by_the_notebook(module, key.value):
                    taken.append((module, key.value))
            else:
                names = _SET_ON_LIBRARIES.get(attribute_or(module, "__name__", None)) or ()
                taken.extend((module, name) for name in sorted(names) if name != _ANY_NAME)
    return taken


#: Words without one of which a statement takes nothing set on a library's
#: module but as ``module.name`` (`_taken_from_libraries`).
_TAKEN_BY = ("import", "getattr", "modules", "vars", "__dict__")


def library_streams_read(code: str, namespace: Mapping[str, Any] | None) -> list[str]:
    """``module.name`` for each name *code* reads, itself or through the
    user's functions it calls, that the notebook set on a library's module
    to something a read can move (`library_draw_source`): ``next(textwrap.
    cnt)`` after ``textwrap.cnt = itertools.count()``, ``textwrap.rng.
    random()``, ``next(textwrap.box.it)``, ``d()`` with ``d`` drawing. A hit
    would not move it, and its value, folded into the key, was the one the
    run before left: a draw restored without drawing left the next draw keyed
    as the first and drawing what plain Python had drawn already. Read as a
    draw, as one from a variable is (`drawn_stream_inputs`)."""
    if not _SET_ON_LIBRARIES or not code or not namespace:
        return []
    return sorted(
        label for label, value in reached_user_code(code, namespace).data if library_draw_source(label, value)
    )


def library_draw_source(label: str, value: Any) -> bool:
    """Whether *value*, at *label* (``module.name``), is a name the notebook
    set on a library's module (`_SET_ON_LIBRARIES`) that holds, anywhere
    inside, something a read moves: an iterator, generator or file
    (`is_stream`), or a random generator (``random.Random``, numpy's). Its
    state is not data a result is computed from but what the next draw
    takes, so it is keyed by which object it is (`module_data_digest`)."""
    module_name, _, attr = label.rpartition(".")
    module = sys.modules.get(module_name)
    if module is None or not _set_on_by_the_notebook(module, attr):
        return False
    held = _holds_a_draw(value, 0, set())
    if held is None:
        _warn_unchecked(label)
        return True
    return held


#: How far `_holds_a_draw` looks: containers and objects nested this deep,
#: this many of them in all (plain numbers and strings are not counted), and
#: this many items in one. Past any of them it cannot say "no draw".
_DRAW_DEPTH = 32
_DRAW_NODES = 5000
_DRAW_SCAN = 1_000_000
#: `IMMUTABLE_PRIMS` as a set: asked of each item's exact type in C.
_PRIM_SET = frozenset(IMMUTABLE_PRIMS)


def _holds_a_draw(value: Any, depth: int, seen: set[int]) -> bool | None:
    """Whether *value* holds something a read moves; None when the walk
    stopped at its bound, or met an object it cannot read, before it could
    tell. Taken as "no", the value was
    keyed by its state, and a read restored without drawing left the next
    one drawing what plain Python had drawn already."""
    from .consumables import is_stream

    kind = type(value)
    if kind in IMMUTABLE_PRIMS or id(value) in seen:
        return False
    if len(seen) >= _DRAW_NODES or depth > _DRAW_DEPTH:
        return None
    seen.add(id(value))
    if instance_of(value, random.Random) or attribute_or(kind, "__module__", "").startswith("numpy.random"):
        return True
    if is_stream(value):
        return True
    if issubclass(kind, (types.ModuleType, type)) or is_routine(value):
        return False
    if issubclass(kind, dict):
        parts: Iterable[Any] = dict.values(value)
    elif issubclass(kind, (list, tuple, set, frozenset)):
        parts = value
    else:
        parts = _parts_held(value, kind)
        if parts is None:
            return None
    scanned = parts if type(parts) is list else list(islice(parts, _DRAW_SCAN + 1))
    if len(scanned) > _DRAW_SCAN:
        return None
    # Plain items dropped by their exact type at C speed: a million strings
    # in a deque took a Python step each.
    if _PRIM_SET.issuperset(map(type, scanned)):
        return False
    unsure = False
    for item in compress(scanned, map(operator.not_, map(_PRIM_SET.__contains__, map(type, scanned)))):
        held = _holds_a_draw(item, depth + 1, seen)
        if held:
            return True
        unsure = unsure or held is None
    return None if unsure else False


def _parts_held(value: Any, kind: type) -> Iterable[Any] | None:
    """What `_holds_a_draw` looks into in *value*, an object that is not a
    plain container, read without running code of its: what the collector
    sees it hold (a deque's items, ``__slots__``, a ``partial``'s function,
    arguments and keywords, an object's ``__dict__``), and the items of a
    numpy array of objects (a masked one too), which the collector does
    not see. None when the collector cannot read it: what it holds is not
    known. An object of a type without the collector's support reads to it
    as holding nothing: known to, for the interpreter's own and numpy's
    (a ``datetime``, a ``range``, a dtype), whose types that hold objects
    all support it, and not known for another library's."""
    module = attribute_or(kind, "__module__", "")
    top = module.partition(".")[0] if isinstance(module, str) else ""
    dtype = attribute_or(value, "dtype", None) if top == "numpy" else None
    if dtype is not None:
        if not attribute_or(dtype, "hasobject", False):
            return ()
        masked = loaded_module("numpy.ma")
        if masked is not None and isinstance(value, masked.MaskedArray):
            # Its own ``ravel`` hands back ``masked`` for a masked item: the
            # item is there all the same, in its data.
            value = masked.getdata(value)
        return value.ravel(order="K")
    if not class_flags(kind) & _HAVE_GC:
        return () if top in _OWN_GC_MODULES or top in sys.stdlib_module_names else None
    try:
        held = get_referents(value)
    except Exception:  # noqa: BLE001 - fails open: an object the collector cannot read: what it holds is not followed
        return None
    # Its class, which the collector names first for a class of Python
    # code: found by identity in C, never by a comparison of the items.
    at = next(compress(range(len(held)), map(operator.is_, held, repeat(kind))), None)
    if at is not None:
        del held[at]
    return held


#: ``Py_TPFLAGS_HAVE_GC``: the type tells the collector what its objects hold.
_HAVE_GC = 1 << 14
#: Besides the standard library's: modules whose types without it hold no objects.
_OWN_GC_MODULES = frozenset({"builtins", "numpy"})


#: The values `_warn_unchecked` warned about, once each.
_UNCHECKED_WARNED: set[str] = set()


def _warn_unchecked(label: str) -> None:
    """Say once that *label*, set on a library's module, is read as a draw
    because `_holds_a_draw` could not look through all of it."""
    if label in _UNCHECKED_WARNED:
        return
    _UNCHECKED_WARNED.add(label)
    warn_diagnostic(
        CashCacheIneffectiveWarning,
        "KEY-LIBRARY-VALUE-UNREAD",
        f"{label} is too big or too deeply nested for cash to tell whether it holds an iterator or a "
        "random generator, so code reading it runs every time.",
        f"keep iterators and random generators out of {label}, or set a smaller value there.",
    )


def _note_set_on_a_library(module_name: str, name: Any) -> None:
    module = sys.modules.get(module_name)
    if module is None or _is_local(module) or not isinstance(name, str):
        return
    _SET_ON_LIBRARIES.setdefault(module_name, set()).add(name)


def _set_on_by_the_notebook(module: Any, attr: str) -> bool:
    """Whether a statement of the notebook set *attr* on the library
    *module* (`_SET_ON_LIBRARIES`)."""
    if not _SET_ON_LIBRARIES:
        return False
    names = _SET_ON_LIBRARIES.get(attribute_or(module, "__name__", None))
    return bool(names) and (attr in names or _ANY_NAME in names) and not attr.startswith("__")


def _state_home(value: Any, namespace: Mapping[str, Any]) -> str | None:
    """The local module whose state a store into *value* changes: *value*
    is the module, a class defined in it, or an object one of its globals
    holds (by identity: ``from mylib import CONFIG``, ``cfg =
    mylib.CONFIG``). None for anything else -- a value of the notebook's own,
    an instance it made of the module's class."""
    if value is None or instance_of(value, (*IMMUTABLE_PRIMS, tuple, frozenset)):
        return None
    if instance_of(value, types.ModuleType):
        return value.__name__ if _is_local(value) or made_as_it_ran(value) else None
    if is_routine(value):
        return None
    if instance_of(value, type):
        home = _loaded(attribute_or(value, "__module__", None))
        return home.__name__ if home is not None and vars(home) is not namespace and _is_local(home) else None
    # Every local module loaded but the one whose globals *namespace* is:
    # ``from mylib import CONFIG`` alone leaves no other trace of ``mylib``.
    for module in _local_modules():
        # By identity, at C speed: a module may hold hundreds of names.
        if vars(module) is not namespace and any(map(operator.is_, list(vars(module).values()), repeat(value))):
            return module.__name__
    return None


#: ``[stamp, entries, modules]``: the ``sys.modules`` stamp the local
#: modules were found at, the ``(key, module)`` entries they were found
#: under, and the modules (each once).
_LOCAL_MODULES: list[Any] = [None, (), ()]


def _local_modules() -> tuple[types.ModuleType, ...]:
    """The local modules loaded, found again only when ``sys.modules`` has
    another size or another last entry, or an entry they were found under
    holds another object now: asked for a store through any name that is
    not a module (``df["a"] = 1``), it must not walk the thousand library
    modules each time.

    Checked by the key each was found under, not by its ``__name__``: a
    module can sit under another key than its name, and the name's own
    entry then holds something else for good. ``multiprocessing`` keeps a
    script's ``__main__`` as ``__mp_main__``, and IPython puts its own
    ``__main__`` in its place, so a check by name found the cache stale on
    every call and walked every loaded module again, per statement."""
    modules = sys.modules
    try:
        last = next(reversed(modules.keys()))
    except (StopIteration, RuntimeError):
        last = None
    stamp = (len(modules), last)
    if _LOCAL_MODULES[0] != stamp or any(modules.get(key) is not module for key, module in _LOCAL_MODULES[1]):
        entries = tuple(
            (key, module)
            for key, module in list(modules.items())
            if issubclass(type(module), types.ModuleType) and _is_local(module)
        )
        _LOCAL_MODULES[1] = entries
        _LOCAL_MODULES[2] = tuple({id(module): module for _key, module in entries}.values())
        _LOCAL_MODULES[0] = stamp
    return _LOCAL_MODULES[2]


def _resolve_call(func: ast.expr, namespace: Mapping[str, Any]) -> tuple[Any, str, Any]:
    """``(callee, kind, receiver)`` of the call target *func*: the function
    it runs, ``"function"``, ``"classmethod"`` (*receiver* the class) or
    ``"method"`` (*receiver* the instance, or the class when only the class
    is known: ``mylib.Cfg().setk(5)``). Attributes are looked up statically:
    no property or ``__getattr__`` runs."""
    if isinstance(func, ast.Name):
        return _as_callee(namespace.get(func.id), None, False)
    if not isinstance(func, ast.Attribute):
        return None, "function", None
    owner, instance_of = _static_value(func.value, namespace)
    if instance_of is not None:
        try:
            member = static_attr(instance_of, func.attr)
        except AttributeError:
            return None, "function", None
        return _as_callee(member, instance_of, True)
    if owner is None:
        return None, "function", None
    if issubclass(type(owner), types.ModuleType):
        return _as_callee(vars(owner).get(func.attr), None, False)
    try:
        member = static_attr(owner, func.attr)
    except Exception:  # noqa: BLE001 - fails open: an attribute lookup that raises: the callee is not followed
        return None, "function", None
    if isinstance(owner, type):
        return _as_callee(member, owner, False)
    return _as_callee(member, owner, True)


def _as_callee(member: Any, owner: Any, on_instance: bool) -> tuple[Any, str, Any]:
    if instance_of(member, classmethod):
        cls = owner if isinstance(owner, type) else type(owner)
        return member.__func__, "classmethod", cls
    if instance_of(member, staticmethod):
        return member.__func__, "function", None
    if type(member) is types.MethodType:
        receiver = member.__self__
        kind = "classmethod" if isinstance(receiver, type) else "method"
        return member.__func__, kind, receiver
    if type(member) is types.FunctionType and on_instance:
        return member, "method", owner
    return member, "function", None


def _static_value(expr: ast.expr, namespace: Mapping[str, Any]) -> tuple[Any, type | None]:
    """``(value, None)`` of *expr* (a name or a chain of attributes from
    one), or ``(None, cls)`` when it is a call of the class *cls* -- an
    instance of it, not made here -- or ``(None, None)`` when unknown."""
    if isinstance(expr, ast.Call):
        value, _ = _static_value(expr.func, namespace)
        return (None, value) if isinstance(value, type) else (None, None)
    attrs: list[str] = []
    while isinstance(expr, ast.Attribute):
        attrs.append(expr.attr)
        expr = expr.value
    if not isinstance(expr, ast.Name):
        return None, None
    value = namespace.get(expr.id)
    for attr in reversed(attrs):
        if issubclass(type(value), types.ModuleType):
            value = vars(value).get(attr)
            continue
        if not isinstance(value, type) and not _of_a_local_class(value):
            return None, None
        try:
            value = static_attr(value, attr)
        except Exception:  # noqa: BLE001 - fails open: an attribute lookup that raises: the callee is not followed
            return None, None
        if isinstance(value, (classmethod, staticmethod, property)) or not _plain_attribute(value):
            return None, None
    return value, None


def _of_a_local_class(value: Any) -> bool:
    """An instance whose class a local module defines: its attributes are
    followed (``mylib.CFG.sub.setk``)."""
    home = _loaded(attribute_or(type(value), "__module__", None))
    return home is not None and _is_local(home)


def _plain_attribute(value: Any) -> bool:
    """A value held in a ``__dict__``, not a descriptor that computes one."""
    return not has_attribute(type(value), "__get__") or issubclass(type(value), (types.FunctionType, type))


def _class_state_written(fn: types.FunctionType, kind: str, receiver: Any, namespace: Mapping[str, Any]) -> set[str]:
    """The local module whose state calling the method *fn* sets: a class
    method storing on ``cls``, a method storing on ``type(self)`` or
    ``self.__class__``, of a class a local module defines; or a method
    storing on ``self`` when the instance is one a local module holds
    (``mylib.CFG.setk(5)``)."""
    if kind not in ("classmethod", "method") or receiver is None:
        return set()
    cls = receiver if isinstance(receiver, type) else type(receiver)
    stores = _receiver_stores(fn.__code__)
    if not stores:
        return set()
    found: set[str] = set()
    on_class = "class" in stores if kind == "method" else ("self" in stores or "class" in stores)
    if on_class:
        home = _state_home(cls, namespace)
        if home is not None:
            found.add(home)
    if kind == "method" and "self" in stores and not isinstance(receiver, type):
        home = _state_home(receiver, namespace)
        if home is not None:
            found.add(home)
    return found


@functools.lru_cache(maxsize=4096)
def _receiver_stores(code: types.CodeType) -> frozenset[str]:
    """What the method whose code is *code* stores attributes or items on
    through its first parameter: ``"self"`` for ``self.k = v`` (``cls.k =
    v`` in a class method), ``"class"`` for ``type(self).k = v`` and
    ``self.__class__.k = v``."""
    if not code.co_varnames or code.co_argcount < 1:
        return frozenset()
    first = code.co_varnames[0]
    try:
        tree = parse_cached(textwrap.dedent(getsource(code)))
    except SOURCE_RETRIEVAL_ERRORS:
        return frozenset()
    if tree is None:
        return frozenset()
    found: set[str] = set()

    def target_root(node: ast.expr) -> None:
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            inner = node.value
            if isinstance(inner, ast.Name) and inner.id == first:
                if isinstance(node, ast.Attribute) and node.attr == "__class__":
                    found.add("class")
                else:
                    found.add("self")
                return
            if (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Name)
                and inner.func.id == "type"
                and len(inner.args) == 1
                and isinstance(inner.args[0], ast.Name)
                and inner.args[0].id == first
            ):
                found.add("class")
                return
            node = inner

    for node in walk_tree(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for target in targets:
                for part in walk_tree(target):
                    if isinstance(part, (ast.Attribute, ast.Subscript)) and isinstance(part.ctx, (ast.Store, ast.Del)):
                        target_root(part)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("setattr", "delattr")
            and node.args
        ):
            target_root(ast.Attribute(value=node.args[0], attr="_", ctx=ast.Store()))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATING_METHODS:
            target_root(node.func)
    return frozenset(found)


def helper_seeded_modules(
    code: str,
    namespace: Mapping[str, Any] | None,
    def_source: Callable[[str], str | None] | None = None,
) -> frozenset[str]:
    """The RNG modules *code* seeds through a notebook function it calls.

    ``set_seed(42)``, with ``def set_seed(s): random.seed(s);
    np.random.seed(s)`` in a cell, seeds ``random`` and ``numpy.random`` as
    surely as the two calls written out, so it writes their RNG variables as
    they would. Followed: a call of a function defined in a cell (its globals
    are *namespace*), and the notebook functions its body calls in turn. A
    name not bound yet (the simulation after a restart reaches the call before
    the kernel ran the ``def``) is looked up with *def_source*, which gives
    the source of the ``def`` the simulation saw. A ``def`` seeds nothing: its
    body runs when the function is called. Both engines call this with the
    same statement text and the live namespace.
    """
    if not code or (not namespace and def_source is None):
        return frozenset()
    names = _called_outside_definitions(code)
    if not names:
        return frozenset()
    namespace = namespace or {}
    found: set[str] = set()
    followed: set[str] = set()
    pending = list(names)
    while pending:
        name = pending.pop()
        if name in followed:
            continue
        followed.add(name)
        source = _notebook_function_source(name, namespace, def_source)
        if source is None:
            continue
        seeded, calls = _seeds_and_calls(source)
        found |= seeded
        pending.extend(calls)
    return frozenset(found)


def seed_only_call_modules(
    code: str,
    namespace: Mapping[str, Any] | None,
    def_source: Callable[[str], str | None] | None = None,
    is_module: Callable[[str], bool] | None = None,
) -> frozenset[str]:
    """The RNG modules *code* seeds when it is one call of a notebook function
    that does nothing but seed: ``set_seed(5)``, with ``def set_seed(s):
    random.seed(s); np.random.seed(s)`` in a cell. Empty for anything else.

    Running such a statement again changes the streams and nothing a
    variable holds, as a bare ``np.random.seed(5)`` does, so the upstream
    check may run it again to put a stream back. The function qualifies
    when its body holds only (`_only_seeds`): seed calls with a value,
    calls of notebook functions that qualify in turn, imports, settings
    written onto a module (``os.environ["PYTHONHASHSEED"] = str(s)``,
    ``torch.backends.cudnn.deterministic = True``), and ``if`` over these
    whose test only reads. It has no decorator: one that keeps results
    (``functools.cache``) would not seed again. *is_module* says whether a
    name not bound in *namespace* names a module (imported above).
    """
    tree = parse_cached(code) if code else None
    if tree is None or len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        return frozenset()
    call = tree.body[0].value
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
        return frozenset()
    if not all(_reads_only(arg) for arg in (*call.args, *(kw.value for kw in call.keywords))):
        return frozenset()
    namespace = namespace or {}

    def names_module(name: str) -> bool:
        if name in namespace:
            return isinstance(namespace[name], types.ModuleType)
        return bool(is_module is not None and is_module(name))

    if not _only_seeds(call.func.id, namespace, def_source, names_module, set()):
        return frozenset()
    return helper_seeded_modules(code, namespace, def_source)


def _reads_only(node: ast.AST) -> bool:
    """Whether the expression *node* is a constant, a name or an attribute
    of one, with a sign, or ``int``/``str``/``float``/``bool`` of one."""
    if isinstance(node, (ast.Constant, ast.Name)):
        return True
    if isinstance(node, ast.Attribute):
        return _reads_only(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
        return _reads_only(node.operand)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("int", "str", "float", "bool")
    ):
        return not node.keywords and all(_reads_only(arg) for arg in node.args)
    return False


def _only_seeds(
    name: str,
    namespace: Mapping[str, Any],
    def_source: Callable[[str], str | None] | None,
    names_module: Callable[[str], bool],
    seen: set[str],
) -> bool:
    """Whether the notebook function *name* does nothing but seed
    (`seed_only_call_modules`)."""
    if name in seen:
        return False  # it calls itself
    source = _notebook_function_source(name, namespace, def_source)
    tree = parse_cached(source) if source is not None else None
    if tree is None or len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False
    fn = tree.body[0]
    if fn.decorator_list:
        return False
    params = {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
    imported = {
        (alias.asname or alias.name).partition(".")[0]
        for node in walk_tree(fn)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }

    def module_rooted(node: ast.AST) -> bool:
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            if isinstance(node, ast.Subscript) and not _reads_only(node.slice):
                return False
            node = node.value
        return isinstance(node, ast.Name) and (node.id in imported or (node.id not in params and names_module(node.id)))

    def test_reads_only(node: ast.AST) -> bool:
        if isinstance(node, ast.BoolOp):
            return all(test_reads_only(v) for v in node.values)
        if isinstance(node, ast.Compare):
            return all(test_reads_only(v) for v in (node.left, *node.comparators))
        if isinstance(node, ast.UnaryOp):
            return test_reads_only(node.operand)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            # ``torch.cuda.is_available()``: asked of a module, drawing nothing.
            return (
                module_rooted(node.func)
                and not get_seeding_rng_modules(ast.unparse(node))
                and all(_reads_only(arg) for arg in (*node.args, *(kw.value for kw in node.keywords)))
                and not _draws(ast.unparse(node))
            )
        return _reads_only(node)

    def allowed(stmt: ast.stmt) -> bool:
        if isinstance(stmt, (ast.Pass, ast.Import, ast.ImportFrom)):
            return True
        if isinstance(stmt, ast.Return):
            return stmt.value is None or _reads_only(stmt.value)
        if isinstance(stmt, ast.If):
            return test_reads_only(stmt.test) and all(allowed(inner) for inner in (*stmt.body, *stmt.orelse))
        if isinstance(stmt, ast.Assign):
            return _reads_only(stmt.value) and all(
                isinstance(target, (ast.Attribute, ast.Subscript)) and module_rooted(target) for target in stmt.targets
            )
        if not isinstance(stmt, ast.Expr):
            return False
        value = stmt.value
        if isinstance(value, ast.Constant):
            return True  # a docstring
        if not isinstance(value, ast.Call):
            return False
        if not all(_reads_only(arg) for arg in (*value.args, *(kw.value for kw in value.keywords))):
            return False
        if isinstance(value.func, ast.Name):
            return value.func.id not in params | imported and _only_seeds(
                value.func.id, namespace, def_source, names_module, seen | {name}
            )
        text = ast.unparse(value)
        seeded = get_seeding_rng_modules(text)
        return bool(seeded) and get_value_seeding_rng_modules(text) == seeded and not _draws(text)

    return all(allowed(stmt) for stmt in fn.body)


def _draws(text: str) -> bool:
    try:
        return bool(get_drawing_rng_modules(text))
    except (SyntaxError, ValueError, AttributeError, RecursionError):
        return True


@functools.lru_cache(maxsize=NOTEBOOK_STATEMENTS)
def _called_outside_definitions(code: str) -> tuple[str, ...]:
    """The plain names *code* calls outside a ``def``, ``lambda`` or class
    body (whose calls run only when it is called); none when it does not
    parse.

    Memoised by the text: before each cell, every cell above it is asked
    what it seeds through a notebook function, and walking each one's tree
    again made that grow with the square of the notebook.
    """
    tree = parse_cached(code)
    if tree is None:
        return ()
    names: set[str] = set()
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        pending.extend(ast.iter_child_nodes(node))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            names.add(node.func.id)
    return tuple(sorted(names))


def _notebook_function_source(
    name: str, namespace: Mapping[str, Any], def_source: Callable[[str], str | None] | None
) -> str | None:
    """The source of the notebook function *name*, or None when it is not one."""
    fn = namespace.get(name)
    if fn is None:
        return def_source(name) if def_source is not None else None
    if type(fn) is not types.FunctionType or fn.__globals__ is not namespace:
        return None
    return _code_source(fn.__code__)


@functools.lru_cache(maxsize=1024)
def _code_source(code: types.CodeType) -> str | None:
    """The source of the function whose code is *code*: a def run again
    makes a new code object, so an edited one is read again."""
    try:
        return textwrap.dedent(getsource(code))
    except SOURCE_RETRIEVAL_ERRORS:
        return None


@functools.lru_cache(maxsize=1024)
def _seeds_and_calls(source: str) -> tuple[frozenset[str], tuple[str, ...]]:
    """What the function defined by *source* seeds itself, and the plain
    names it calls (the notebook functions among them are followed)."""
    try:
        seeded = frozenset(get_seeding_rng_modules(source))
        tree = ast.parse(source)
    except (SyntaxError, ValueError, AttributeError, RecursionError):
        return frozenset(), ()
    calls = sorted(
        {node.func.id for node in walk_tree(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    )
    return seeded, tuple(calls)


def _function_body(fn: types.FunctionType) -> list[ast.stmt]:
    """The statements of *fn*'s body, from its source; none when it has none.

    Read once per code object (`_code_body`): every statement that calls a
    notebook function walks its body, for the module state and again for
    the process state it sets, and reading the source is what costs."""
    try:
        target = unwrapped(fn)
    except ValueError:  # a __wrapped__ cycle
        target = fn
    code = attribute_or(target, "__code__", None)
    if not isinstance(code, types.CodeType):
        return []
    return list(_code_body(code))


@functools.lru_cache(maxsize=1024)
def _code_body(code: types.CodeType) -> tuple[ast.stmt, ...]:
    """The body statements of the function whose code is *code*: a def run
    again makes a new code object, so an edited one is read again."""
    source = _code_source(code)
    tree = parse_cached(source) if source is not None else None
    if tree is None:
        return ()
    if code.co_name == "<lambda>":
        return _lambda_bodies(tree, code)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return tuple(node.body)
    return ()


def _lambda_bodies(tree: ast.Module, code: types.CodeType) -> tuple[ast.stmt, ...]:
    """The body of the lambda whose code is *code*, as a statement, read
    from the source of the line that makes it (``f = lambda v:
    setattr(lib, "FACTOR", v)``): of every lambda there taking the same
    parameters, since the line alone cannot tell two such apart."""
    params = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
    bodies: list[ast.stmt] = []
    for node in walk_tree(tree):
        if isinstance(node, ast.Lambda):
            args = node.args
            names = tuple(a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs))
            if names == params:
                bodies.append(ast.copy_location(ast.Expr(node.body), node.body))
    return tuple(bodies)


def module_state_names(code: str, namespace: Mapping[str, Any] | None, *, structure: bool = False) -> frozenset[str]:
    """The names that see the state of a local module *code* sets state on
    (`module_state_writes`, `module_holders`): ``mylib`` for ``mylib.K =
    k``, ``mylib.cfg["a"] = v``, ``mylib.CACHE.append(x)`` or
    ``mylib.set_k(k)``, under every name the namespace holds it by, and
    ``from_k`` taken from it by ``from mylib import from_k``.

    The module is a value of the notebook that ``import mylib`` made and
    these statements change in place, so each of them is one of its
    producers: its lineage moves with them, as a list's moves with
    ``items.append(x)``. A reload of the edited module puts back the
    import's state only, and the upstream check rebuilds the rest from these
    producers, the way it rebuilds any variable.

    A loop or branch is answered for as a whole only with *structure*: it
    changes the module as it changes a list it appends to, through the
    names its body changes (``control_structure_mutations``), so both
    engines ask from there, never as of a plain statement.
    """
    if not code or not namespace:
        return frozenset()
    if not structure:
        from .control_structures.common import is_control_structure

        tree = parse_cached(code)
        if tree is not None and len(tree.body) == 1 and is_control_structure(tree.body[0]):
            return frozenset()
    mentioned = {root for root, _ in names_read(code)}
    # Only a module, a function that may call into one, or what a module
    # holds (``CONFIG`` after ``from mylib import CONFIG``) can lead there.
    if not any(_may_lead_to_module_state(namespace.get(root), namespace) for root in mentioned):
        return frozenset()
    modules = module_state_writes(code, namespace)
    if not modules:
        return frozenset()
    return state_holders(modules, code, namespace)


def _may_lead_to_module_state(value: Any, namespace: Mapping[str, Any]) -> bool:
    if instance_of(value, (types.ModuleType, types.FunctionType, types.MethodType, type)):
        return True
    return (
        _state_home(value, namespace) is not None or _of_a_local_class(value) or _of_a_notebook_class(value, namespace)
    )


def _of_a_notebook_class(value: Any, namespace: Mapping[str, Any]) -> bool:
    """An instance of a class the notebook defines: its methods may call
    into a module (``n.add(8)``, ``add`` calling ``lib.note``)."""
    cls = type(value)
    if value is None or issubclass(cls, type):
        return False
    home = attribute_or(cls, "__module__", None)
    return isinstance(home, str) and home == namespace.get("__name__", "__main__")


def state_holders(modules: Iterable[str], code: str, namespace: Mapping[str, Any]) -> frozenset[str]:
    """The names of *namespace* through which a statement *code* that sets
    state on the local *modules* changes what the notebook sees
    (`module_holders`). *code* is kept for the callers' symmetry."""
    del code
    names: set[str] = set()
    for module in modules:
        value = sys.modules.get(module)
        if issubclass(type(value), types.ModuleType):
            names |= module_holders(value, namespace)
    return frozenset(names)


def module_holders(module: types.ModuleType, namespace: Mapping[str, Any]) -> frozenset[str]:
    """The names of *namespace* that see the state of *module*: the module
    itself under any name, and what ``from mylib import ...`` took from it
    that reads or is that state -- a function or class defined in it
    (``from_k`` reads ``K``) and a mutable object it holds (``CFG``).

    A statement that sets state on the module changes each of them, as
    ``items.append(x)`` changes every name holding ``items``: a cell reading
    ``from_k(2)`` depends on ``set_k(5)`` above it as surely as one reading
    ``mylib.from_k(2)``. ``from mylib import K`` took a copy: setting
    ``mylib.K`` later leaves it as it was, so it is none of them.
    """
    own = vars(module)
    data_ids = {
        id(value)
        for value in list(own.values())
        if not issubclass(type(value), (types.ModuleType, type, *IMMUTABLE_PRIMS, tuple, frozenset))
        and not is_routine(value)
    }
    names: set[str] = set()
    for name, held in list(namespace.items()):
        if held is module:
            if name == module.__name__ or not name.startswith("_"):
                names.add(name)
        elif name.startswith("_"):
            continue
        elif type(held) is types.FunctionType:
            if held.__globals__ is own:
                names.add(name)
        elif isinstance(held, type):
            if attribute_or(held, "__module__", None) == module.__name__:
                names.add(name)
        elif id(held) in data_ids:
            names.add(name)
    return frozenset(names)


def module_globals(code: str, namespace: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """What the globals of each local module *code* reaches hold before it
    runs, to tell after it which of them it rebound (`rebound_modules`).

    ``module_state_writes`` reads a write in the text: ``global K`` in a
    function, ``CFG["k"] = v``. One it cannot read -- ``globals()[name] =
    v``, ``setattr(sys.modules[__name__], ...)``, ``global K`` in a method
    of an instance's class -- is seen by running it. Empty for an import or
    a reload, which put the module's own top level in place, and for a
    statement that reaches no local module.
    """
    if not code or not namespace:
        return {}
    tree = parse_cached(code)
    if tree is None or "get_ipython()" in code:
        return {}
    for node in walk_tree(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return {}
        if isinstance(node, ast.Call) and _call_name(node.func) == "reload":
            return {}
    # Not guarded: an analysis that raises is the caller's to refuse the
    # statement's entry over (`StatementProcessor._executing`). Answered
    # with "no modules", a write to one of them would go unseen.
    modules = reached_user_code(code, namespace, close=False).modules
    found: dict[str, dict[str, Any]] = {}
    for name in modules:
        module = sys.modules.get(name)
        if issubclass(type(module), types.ModuleType) and vars(module) is not namespace:
            found[name] = dict(vars(module))
    return found


_ABSENT = object()


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def rebound_modules(before: Mapping[str, Mapping[str, Any]]) -> frozenset[str]:
    """The modules of *before* (`module_globals`) whose globals now hold
    another object than they did, or one more or fewer.

    A package's submodule the import system bound on it is not one: ``from
    .helper import scale`` in a function of ``pkg/__init__.py`` sets
    ``pkg.helper`` as it imports it. Taken for state the call set, it made
    the call's statement the writer of the function's module, and a Run
    All after a restart ran it again below a reload of the helper."""
    changed = set()
    for name, held in before.items():
        module = sys.modules.get(name)
        if not issubclass(type(module), types.ModuleType):
            continue
        now = vars(module)
        # By identity, at C speed: *held* keeps every object it saw alive,
        # so an id cannot be reused for another one meanwhile.
        if (now.keys() != held.keys() or not all(map(operator.is_, now.values(), held.values()))) and any(
            key not in INTERPRETER_MANAGED_GLOBALS
            and now.get(key, _ABSENT) is not held.get(key, _ABSENT)
            and not _bound_submodule(name, key, now.get(key, _ABSENT))
            for key in now.keys() | held.keys()
        ):
            changed.add(name)
    return frozenset(changed)


def _bound_submodule(package: str, key: str, value: Any) -> bool:
    """Is *value*, under *key* of *package*, the submodule the import system
    binds there (``sys.modules["pkg.helper"]`` as ``pkg.helper``)?"""
    return value is not _ABSENT and value is sys.modules.get(f"{package}.{key}")


def _modules_changed_by(
    fn: types.FunctionType, namespace: Mapping[str, Any], process: set[str] | None = None
) -> set[str]:
    """The local modules whose globals calling *fn* changes: its own, or
    those of the helpers it calls, at any depth. ``mylib.add(5)`` calling
    ``_bump(5)``, which does ``global COUNT; COUNT += n``, changes ``mylib``
    as surely as a body that does it itself. A notebook function is followed
    to the module functions it calls; its own writes are the notebook's.
    With *process*, add to it what of the process each module function
    reached changes (`process_state_writes`)."""
    found: set[str] = set()
    seen: set[int] = set()
    pending = [fn]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        home_ns = current.__globals__
        if home_ns is not namespace:
            home = _loaded(home_ns.get("__name__"))
            if home is None or not _is_local(home):
                continue
            if _changed_globals(current.__code__):
                found.add(home.__name__)
            # ``def bump(): import cnt; cnt.k += 1`` in a file: the module it
            # sets state on is a local of its own, not a global.
            found.update(_module_function_state_writes(current))
            if process is not None:
                process.update(_module_function_process_writes(current))
        for co in _code_objects(current.__code__):
            for name in _loaded_globals(co):
                value = home_ns.get(name)
                if type(value) is types.FunctionType:
                    pending.append(value)
                elif issubclass(type(value), types.ModuleType) and _is_local(value):
                    attrs = vars(value)
                    pending.extend(attrs[a] for a in co.co_names if (type(attrs.get(a)) is types.FunctionType))
    return found


@functools.lru_cache(maxsize=4096)
def _module_function_process_writes(fn: types.FunctionType) -> frozenset[str]:
    """What of the process the body of the module function *fn* itself
    changes (`process_state_writes`), its calls judged by what they call:
    `_modules_changed_by` reaches its helpers. Once per function: asked for
    every statement that calls it."""
    process: set[str] = set()
    _state_writes(_function_body(fn), fn.__globals__, None, set(), process, follow=False)
    return frozenset(process)


@functools.lru_cache(maxsize=4096)
def _module_function_state_writes(fn: types.FunctionType) -> frozenset[str]:
    """The local modules, other than its own, the body of the module function
    *fn* sets state on through a module it imports itself (`_state_writes`,
    its calls judged by what they call: `_modules_changed_by` reaches its
    helpers). Once per function, as `_module_function_process_writes`."""
    if "IMPORT_NAME" not in {op.opname for co in _code_objects(fn.__code__) for op in dis.get_instructions(co)}:
        return frozenset()
    found: set[str] = set()
    _state_writes(_function_body(fn), fn.__globals__, found, set(), follow=False, in_function=True)
    return frozenset(found)


class _Found:
    """What the walk has found so far, deduplicated."""

    def __init__(self, namespace: Mapping[str, Any]) -> None:
        self.namespace = namespace
        self.functions: list[types.FunctionType] = []
        self._function_ids: set[int] = set()
        self.modules: set[str] = set()
        self.data: dict[str, Any] = {}
        #: ``module.name`` of each global a reached module function changes.
        self.written: set[str] = set()
        #: ``label -> routine`` found at a module's attribute (`Reach.code_at`).
        self.code_at: dict[str, Any] = {}

    def value(self, value: Any, label: str | None = None) -> None:
        """Take in *value*, found at *label* (``module.name``) when it is a
        name of a local module."""
        if label is not None and is_routine(value):
            self.code_at.setdefault(label, value)
        if instance_of(value, types.ModuleType):
            if _is_local(value):
                self.modules.add(value.__name__)
        elif instance_of(value, types.MethodType):
            self.value(value.__func__)
        elif instance_of(value, type):
            self._class(value)
        elif instance_of(value, types.FunctionType) and self._is_user(value):
            if id(value) in self._function_ids:
                return
            self._function_ids.add(id(value))
            self.functions.append(value)
            self._owner(value.__globals__.get("__name__"))
            if value.__globals__ is self.namespace:
                self._body_reads(value.__code__)
            else:
                self._module_body_reads(value)
            # A decorator's wrapper reaches the function it wraps through
            # its closure (``def w(*a): return f(*a)``).
            for cell in value.__closure__ or ():
                try:
                    self.value(cell.cell_contents)
                except ValueError:  # an empty cell
                    pass
            self._wrapped(value)
        elif instance_of(value, types.FunctionType):
            # A wrapper that is not the user's code (``@cash.cache``'s): what
            # calling it runs is the function it wraps.
            self._wrapped(value)
        else:
            if label is not None and _is_data(value):
                self.data.setdefault(label, value)
            cls = type(value)
            if value is None or cls in _FOREIGN_C_TYPES or self._known_to_lead_nowhere(cls):
                return
            if not is_routine(value):
                # An instance: its methods run when the statement calls them.
                self._class(cls)

    def _wrapped(self, value: Any) -> None:
        """The function *value* wraps (``functools.wraps``' ``__wrapped__``)."""
        try:
            wrapped = static_attr(value, "__wrapped__", None)
        except Exception:  # noqa: BLE001 - fails open: an attribute lookup that raises: the callee is not followed
            return
        if type(wrapped) is types.FunctionType:
            self.value(wrapped)

    def _class(self, cls: type) -> None:
        """A class: its ``__init__``; when it is the user's, its methods and
        those it inherits from the user's classes (``model.predict(2)`` runs
        ``Model.predict``, and what that reads), and when it is a local
        module's, the data it holds (``Settings.scale``), which its methods
        read through ``self``."""
        memo = _WALKS[-1] if _WALKS else None
        if memo is not None:
            # Whether the class leads anywhere, told by a walk of its own: one
            # that finds nothing finds nothing in this walk either, which
            # only holds more already.
            key = ("leads", cls, id(self.namespace))
            leads = memo.get(key)
            if leads is None:
                # Taken to lead somewhere while it is told, so that a class
                # met again inside its own walk is walked, not told again.
                memo[key] = True
                alone = _Found(self.namespace)
                alone._walk_class(cls)
                leads = memo[key] = bool(alone.functions or alone.modules or alone.data or alone.written)
            if not leads:
                return
        self._walk_class(cls)

    def _known_to_lead_nowhere(self, cls: type) -> bool:
        """Inside `one_walk`: *cls* is known to add nothing to a walk."""
        return bool(_WALKS) and _WALKS[-1].get(("leads", cls, id(self.namespace))) is False

    def _walk_class(self, cls: type) -> None:
        if not self._users_class(cls):
            self.value(class_dict(cls).get("__init__"))
            return
        if id(cls) in self._function_ids:
            return
        self._function_ids.add(id(cls))
        home = _loaded(attribute_or(cls, "__module__", None))
        if home is not None and _is_local(home):
            self.modules.add(home.__name__)
            for attr, attr_value in list(class_dict(cls).items()):
                if not attr.startswith("__") and _is_data(attr_value):
                    self.data.setdefault(f"{home.__name__}.{class_qualname(cls)}.{attr}", attr_value)
        for klass in class_mro(cls):
            if not self._users_class(klass):
                continue
            for attr_value in list(class_dict(klass).values()):
                for fn in _class_member_functions(attr_value):
                    self.value(fn)

    def _users_class(self, cls: type) -> bool:
        """Defined in a local module, or in a cell: its methods' globals are
        the namespace. Once per class inside `one_walk`."""
        memo = _WALKS[-1] if _WALKS else None
        if memo is None:
            return self._decide_users_class(cls)
        key = ("users", cls, id(self.namespace))
        known = memo.get(key)
        if known is None:
            known = memo[key] = self._decide_users_class(cls)
        return known

    def _decide_users_class(self, cls: type) -> bool:
        home = _loaded(attribute_or(cls, "__module__", None))
        if home is not None and _is_local(home):
            return True
        if _is_c_type(cls):
            # No ``class`` statement made it, so no cell's function is its
            # member. Asked of every instance a statement reads (an int, an
            # array): walking ``vars(np.ndarray)`` for each, for every cell
            # above, grew a cell at the end of a 400-cell notebook by 60 ms.
            _FOREIGN_C_TYPES.add(cls)
            return False
        # A plain function first, by its type: asked of every library class
        # an instance of which a statement reads, each with hundreds of
        # members (``pd.DataFrame``), for every statement -- the generator
        # per member was a fifth of a short cell's analysis.
        namespace = self.namespace
        function = types.FunctionType
        for member in list(class_dict(cls).values()):
            if type(member) is function:
                if member.__globals__ is namespace:
                    return True
            elif isinstance(member, (staticmethod, classmethod, property)) and any(
                isinstance(fn, function) and fn.__globals__ is namespace for fn in _class_member_functions(member)
            ):
                return True
        return False

    def chain(self, root: str, attrs: tuple[str, ...]) -> None:
        """``mod.sub.attr`` (*root* ``mod``, *attrs* innermost first): each
        local module on the way, and what it ends at."""
        obj = self.namespace.get(root)
        path = root
        for attr in reversed(attrs):
            if not instance_of(obj, types.ModuleType):
                return
            label = _data_label(obj, path, attr, self.namespace)
            if label is None and _set_on_by_the_notebook(obj, attr):
                label = f"{obj.__name__}.{attr}"
            path = f"{path}.{attr}"
            obj = vars(obj).get(attr)
            self.value(obj, label)

    def _body_reads(self, code: types.CodeType) -> None:
        """What a notebook function reads when it is called: the globals its
        body names, and ``mod.f`` for a local module it names. Its globals
        are resolved when it runs, so a function defined below the caller
        counts as well."""
        stack = [code]
        while stack:
            co = stack.pop()
            stack.extend(c for c in co.co_consts if isinstance(c, types.CodeType))
            for name in co.co_names:
                value = self.namespace.get(name)
                self.value(value)
                if issubclass(type(value), types.ModuleType):
                    self._module_attributes(value, co.co_names, name)

    def _module_body_reads(self, fn: types.FunctionType) -> None:
        """What a function of a local module reads when it is called: the
        module's globals its code loads, and ``mod.attr`` of a local module it
        names. Its helpers are followed through :meth:`value`."""
        home = fn.__globals__
        home_name = home.get("__name__")
        self.written.update(f"{home_name}.{name}" for name in _changed_globals(fn.__code__))
        for co in _code_objects(fn.__code__):
            for name in _loaded_globals(co):
                if name.startswith("__") or name not in home:
                    continue
                value = home[name]
                self.value(value, f"{home_name}.{name}")
                if issubclass(type(value), types.ModuleType):
                    self._module_attributes(value, co.co_names)

    def _module_attributes(self, module: types.ModuleType, names: Iterable[str], path: str | None = None) -> None:
        """``module.attr`` for each of *names* the local *module* has, or
        that the notebook set on a library's *module*; for one made as the
        notebook ran, each it has, by the notebook's name *path* for it
        (`_data_label`), as a statement naming ``m.v`` itself is read
        (`chain`): ``def g(): return m.v``."""
        namespace = vars(module)
        if path is not None and made_as_it_ran(module):
            for attr in names:
                if attr in namespace and not attr.startswith("__"):
                    self.value(namespace[attr], _data_label(module, path, attr, self.namespace))
            return
        local = _is_local(module)
        if not local and not _SET_ON_LIBRARIES:
            return
        for attr in names:
            if attr in namespace and not attr.startswith("__") and (local or _set_on_by_the_notebook(module, attr)):
                self.value(namespace[attr], f"{module.__name__}.{attr}")

    def close_modules(self) -> None:
        """Add the local modules the reached ones take their names from."""
        pending = list(self.modules)
        while pending:
            module = _loaded(pending.pop())
            if module is None:
                continue
            for value in list(vars(module).values()):
                for name in _local_homes(value):
                    if name not in self.modules:
                        self.modules.add(name)
                        pending.append(name)

    def _owner(self, module_name: Any) -> None:
        module = _loaded(module_name)
        if module is not None and _is_local(module):
            self.modules.add(module.__name__)

    def _is_user(self, fn: types.FunctionType) -> bool:
        # No root package: a library function is never the user's because
        # of the package it is in, only because it lives in their files.
        return fn.__globals__ is self.namespace or own_code_is_user(fn, None)


#: C types of no local module: an instance of one leads nowhere (`_Found._class`
#: takes only its ``__init__``, a slot wrapper), so it is not asked again.
_FOREIGN_C_TYPES: set[type] = set()

_HEAPTYPE = 1 << 9
_IMMUTABLETYPE = 1 << 8


def _is_c_type(cls: type) -> bool:
    """Was *cls* made by C code rather than a ``class`` statement? A static
    type, or a heap type an extension created immutable; Python cannot make
    either, nor give one a method."""
    flags = attribute_or(cls, "__flags__", 0)
    return not flags & _HEAPTYPE or bool(flags & _IMMUTABLETYPE)


def _class_member_functions(member: Any) -> Iterable[Any]:
    """The functions a class attribute runs: a method, a static or class
    method, a property's accessors."""
    if isinstance(member, (staticmethod, classmethod)):
        yield member.__func__
    elif isinstance(member, property):
        yield from (f for f in (member.fget, member.fset, member.fdel) if f is not None)
    elif type(member) is types.FunctionType:
        yield member


def _is_data(value: Any) -> bool:
    """Whether *value* is data a function reads, rather than code or a
    module, which other channels key, or a handle no result is computed
    from: a lock, a logger, a stream (`is_runtime_machinery`) or a database
    connection, whose answers are read through it, not held in it. Hashed
    by identity, such a handle gave the statement a new key in every
    process."""
    return not (
        value is None
        or issubclass(type(value), (types.ModuleType, type, sqlite3.Connection, sqlite3.Cursor))
        or is_routine(value)
        or is_runtime_machinery(value)
        or attribute_or(value, "_is_file_tracker_patch", False) is True
    )


def _code_objects(code: types.CodeType) -> Iterable[types.CodeType]:
    """*code* and the code nested in it: comprehensions, inner functions."""
    stack = [code]
    while stack:
        co = stack.pop()
        yield co
        stack.extend(c for c in co.co_consts if isinstance(c, types.CodeType))


@functools.lru_cache(maxsize=4096)
def _loaded_globals(code: types.CodeType) -> frozenset[str]:
    """The global names *code* loads (not its attribute names)."""
    try:
        return frozenset(name for name in argvals(code, NAME_LOADS) if isinstance(name, str))
    except (TypeError, ValueError):
        return frozenset(code.co_names)


@functools.lru_cache(maxsize=4096)
def _changed_globals(code: types.CodeType) -> frozenset[str]:
    """The module globals the function whose code is *code* changes:
    ``global K; K = v``, ``CONFIG["k"] = v``."""
    try:
        return source_global_mutations(getsource(code))
    except SOURCE_RETRIEVAL_ERRORS:
        return frozenset()


def _loaded(name: Any) -> types.ModuleType | None:
    return sys.modules.get(name) if isinstance(name, str) else None


def _is_local(module: types.ModuleType) -> bool:
    try:
        return is_local_module(module)
    except (TypeError, AttributeError):
        return False


def _holds_notebook_data(module: types.ModuleType) -> bool:
    """Is what *module* holds the notebook's data: a local module, or one
    made as the notebook ran (``m = types.ModuleType('m')``; ``m.v = ...``),
    whose names only the notebook sets."""
    return _is_local(module) or made_as_it_ran(module)


def _data_label(module: types.ModuleType, path: str, attr: str, namespace: Mapping[str, Any]) -> str | None:
    """The label of *module*'s ``attr``, reached as ``path.attr`` from
    *namespace*: ``mylib.K`` for a local module, by its name; ``@m.v`` for
    one made as the notebook ran, by the notebook's name for it.

    Not by a made module's own name, which tells nothing apart: ``m =
    fresh()`` twice, two ``ModuleType('m')``, one named ``textwrap`` or like
    another in ``sys.modules``. Each read another module's ``v`` when the
    label was looked up. Through a namespace other than the notebook's,
    none: it is not followed (`notebook_module`)."""
    if _is_local(module):
        return f"{module.__name__}.{attr}"
    if not made_as_it_ran(module) or namespace.get("__name__") != "__main__":
        return None
    _NOTEBOOK[0] = namespace
    return f"@{path}.{attr}"


#: The notebook's namespace, once a reach labelled a made module's data
#: from it (`_data_label`).
_NOTEBOOK: list[Mapping[str, Any] | None] = [None]


def notebook_module(path: str) -> types.ModuleType | None:
    """The module made as the notebook ran that the notebook's name *path*
    (``m``, ``cfg.sub``) is bound to now, read without running code: what
    a ``@m.v`` label (`_data_label`) is looked up in."""
    namespace = _NOTEBOOK[0]
    if namespace is None:
        return None
    root, *attrs = path.split(".")
    obj = namespace.get(root)
    for attr in attrs:
        if not instance_of(obj, types.ModuleType):
            return None
        obj = vars(obj).get(attr)
    return obj if instance_of(obj, types.ModuleType) and made_as_it_ran(obj) else None


def _local_homes(value: Any) -> Iterable[str]:
    """The local module *value* is, or was defined in."""
    if issubclass(type(value), types.ModuleType):
        if _is_local(value):
            yield value.__name__
        return
    if issubclass(type(value), (types.FunctionType, type)):
        home = value.__globals__.get("__name__") if type(value) is types.FunctionType else module_of_class(value)
        module = _loaded(home)
        if module is not None and _is_local(module):
            yield module.__name__
