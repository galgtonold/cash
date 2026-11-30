"""Which code a callable runs, and whether that code is the user's.

The helper walk keys every user function a cached function reaches. These
answer, for one callable: is its code the user's (`is_user_code`), what other
functions it runs besides its own code (`callable_layers`: the wrapped
function under a decorator, a partial's function, a singledispatch registry),
whether it is a test double with no code to key (`is_mock`), and the name its
part of the key is stored under (`qualname_of`).
"""

from __future__ import annotations

import dis
import functools
import inspect
import linecache
import sys
import types
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from cash._user_attrs import instance_of
from cash.builtin_calls import FOLLOW_FROM_ARGUMENTS

from .._paths import MAIN_MODULE_NAMES, is_pseudo_filename, resolve_main_module
from .._type_memo import class_dict, class_name, class_qualname, module_of_class
from .._user_attrs import attribute_or, hooked_class, plain_getattr, plain_hasattr
from ..install_paths import in_own_package, top_package
from ..jit_functions import jit_python_function
from ..loaded_modules import loaded_module
from ..source_reading import code_has_no_module
from ..tracking.function_tracker import is_local_module


def _defining_module(obj: Any) -> Any:
    """The module *obj*'s code was written in.

    For a function, its ``__globals__`` say so. ``__module__`` does not
    always: ``functools.wraps`` copies the WRAPPED function's ``__module__``
    onto the wrapper, so a library's wrapper (tenacity's, torch's) claimed to
    be user code and a user's wrapper claimed to be the helper's module. A
    JIT-compiled function's code is the function it compiles.
    """
    obj = jit_python_function(obj) or obj
    if type(obj) is types.FunctionType:
        name = obj.__globals__.get("__name__")
        module = sys.modules.get(name) if isinstance(name, str) else None
        if module is not None:
            return module
    if hooked_class(obj):
        # ``inspect.getmodule`` asks a class for its ``__module__``.
        return sys.modules.get(module_of_class(obj) or "")
    if type(obj) is types.CodeType and code_has_no_module(obj):
        return None  # what ``getmodule`` answers, without its walk over every module
    return inspect.getmodule(obj)


def is_exec_built(obj: Any) -> bool:
    """Was *obj*'s code compiled from a string by ``exec()`` / ``eval()``
    into a fresh namespace, one with no ``__name__``?

    ``ns = {}; exec(open("rules.txt").read(), ns)`` or ``eval(cfg["score"],
    {"__builtins__": {}})``: the function has no source file (its file is a
    pseudo-name such as ``<string>``) and no module to judge it by, so it read
    as library code and was never keyed. Its text lives in a string the
    program read from somewhere cash cannot follow. A namespace that names a
    module (``globals()``, a module built in memory) makes its functions user
    code, keyed by their bytecode. Code IPython compiled is not this either:
    it registers each cell's text in `linecache`.
    """
    if isinstance(obj, type):
        # A class built so (``exec(rule_text, ns); Rule = ns["Rule"]``): its
        # methods are such functions, and the class, named after no module
        # (``__module__`` falls back to "builtins"), read as library code.
        return _class_is_exec_built(obj)
    return _function_is_exec_built(obj)


def _class_is_exec_built(cls: type) -> bool:
    """`is_exec_built` for a class: a method of it, or of a class nested in
    it, is. Nested classes are followed with a seen set, as class attributes
    can form a cycle: ``ctypes.c_int.__ctype_be__`` is the byte-swapped type,
    whose ``__ctype_le__`` is ``c_int`` again. Followed without one, any call
    to ``ctypes.c_int(...)`` ended the helper walk in a RecursionError, and
    the cached function ran uncached (KEY-HELPERS-UNWALKABLE)."""
    seen: set[int] = set()
    pending: list[type] = [cls]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        for member in list(class_dict(current).values()):
            member = _unwrapped_member(member)
            if isinstance(member, type):
                pending.append(member)
            elif _function_is_exec_built(member):
                return True
    return False


def _function_is_exec_built(obj: Any) -> bool:
    fn = plain_getattr(obj, "__func__", obj)
    if type(fn) is not types.FunctionType or "__name__" in fn.__globals__:
        return False
    filename = fn.__code__.co_filename
    if not (is_pseudo_filename(filename) and filename.endswith(">")) or linecache.getlines(filename):
        return False
    return _defining_module(fn) is None


def library_made(code: types.CodeType, globals_: Mapping[str, Any]) -> bool:
    """Is *code* a method a library wrote for a class of the user's, from
    text of its own: what ``@dataclass`` (``__create_fn__``), attrs
    (``<attrs generated ...>``) or ``namedtuple`` (its ``__new__``) make.
    They set the object's own fields and change nothing outside it; what
    they call of the user's (a ``default_factory``, ``__post_init__``) ran
    as code of its own and is read in turn. Their text has no file, so read
    as any other function's they would count as changing what their
    unreadable text changes: every statement making such an object of a
    class in a module of the user's was refused."""
    filename = code.co_filename
    if filename.startswith("<attrs generated"):
        return True
    if filename != "<string>":
        return False
    if attribute_or(code, "co_qualname", "").startswith("__create_fn__.<locals>."):
        return True
    name = globals_.get("__name__") if isinstance(globals_, Mapping) else None
    return code.co_name == "<lambda>" and isinstance(name, str) and name.startswith("namedtuple_")


#: Opcodes that load a name of the function's globals or closure.
_NAME_LOADS = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_DEREF", "LOAD_CLASSDEREF", "LOAD_FROM_DICT_OR_DEREF"})
#: What calls or draws: a call, or an iteration.
_CALLS_OR_DRAWS = ("CALL", "GET_ITER", "FOR_ITER", "GET_AITER", "SEND", "YIELD_FROM")


def unseen_reads(func: types.FunctionType, followed: Callable[[Any], bool]) -> bool:
    """May *func*, a function compiled from text cash cannot read (``exec``
    of a string), read the clock, the environment, a fresh id or a file?

    The analysis finds those reads in a function's source, and this one has
    none: its report was empty, and a helper built so that returned
    ``time.time()`` or read ``os.environ["MODE"]`` had its first value served
    on every later run with no warning. Its bytecode cannot name the read,
    but it can rule one out: code that reads no attribute, imports nothing,
    and calls or iterates nothing but its arguments, the builtins whose
    answer follows from their arguments, and functions the walk follows
    itself (*followed*) reads only what it is handed and the data its
    globals and closure hold, which the key folds. Library-made methods (a
    dataclass's ``__init__``) are not the user's text and are left out.
    """
    if library_made(func.__code__, func.__globals__):
        return False
    names: set[str] = set()
    calls = False
    pending = [func.__code__]
    seen: set[types.CodeType] = set()
    while pending:
        code = pending.pop()
        if code in seen:
            continue
        seen.add(code)
        for ins in dis.get_instructions(code):
            op = ins.opname
            if op.startswith("IMPORT_") or op in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR"):
                return True
            if op in _NAME_LOADS:
                names.add(ins.argval)
            elif op.startswith(_CALLS_OR_DRAWS):
                calls = True
        pending.extend(k for k in code.co_consts if isinstance(k, types.CodeType))
    if not calls:
        return False
    closure = dict(zip(func.__code__.co_freevars, func.__closure__ or ()))
    for name in names - FOLLOW_FROM_ARGUMENTS:
        if name in closure:
            try:
                value = closure[name].cell_contents
            except ValueError:  # an empty cell
                return True
        elif name in func.__globals__:
            value = func.__globals__[name]
        else:
            return True
        if not (followed(value) or _plain_data(value)):
            return True
    return False


def _plain_data(value: Any) -> bool:
    """A value that does nothing when code reads it: not a callable, which
    may read anything when called, and not an iterator, which a ``for``
    draws from. Its content is keyed as any global's."""
    return not (callable(value) or any("__next__" in vars(k) for k in type(value).__mro__))


def _unwrapped_member(member: Any) -> Any:
    """The function behind a class attribute: a staticmethod's or
    classmethod's, a property's getter, or the attribute itself."""
    if isinstance(member, (staticmethod, classmethod)):
        return member.__func__
    if isinstance(member, property):
        return member.fget
    return member


def own_code_is_user(obj: Any, root_module: str | None) -> bool:
    """`is_user_code`, for callables that may be wrappers."""
    try:
        return is_user_code(obj, root_module)
    except Exception:  # noqa: BLE001 - a probe of arbitrary objects
        return False


#: How many objects `callable_layers` may visit for one callable. Not a depth
#: or a count real code meets: every layer is followed, however deep, and the
#: seen set ends cycles. What can pass it is an object that hands out a NEW
#: wrapper on every read, where the walk would never end; then it raises
#: `UnwalkableLayers` rather than leave the rest out of the key.
_LAYER_LIMIT = 5_000


_NO_LAYER = object()


class UnwalkableLayers(Exception):
    """`callable_layers` could not find every function a callable runs; the
    message says why. The helper walk turns it into ``PurityReport.unwalkable``,
    so the call runs uncached instead of keyed without them."""


def _function_like(value: Any) -> bool:
    return issubclass(type(value), (types.FunctionType, types.MethodType, functools.partial)) or (
        callable(value)
        and not issubclass(type(value), (type, types.ModuleType, types.BuiltinFunctionType))
        and plain_hasattr(value, "__wrapped__")
    )


def _layer_candidates(value: Any) -> Iterator[Any]:
    """The objects *value* holds that it may run, in the order it holds them."""
    if type(value) is types.MethodType:
        yield value.__func__
        return
    if instance_of(value, functools.partial):
        yield value.func
        return
    wrapped = plain_getattr(value, "__wrapped__", None) if not isinstance(value, type) else None
    if wrapped is not None:
        yield wrapped
    # wrapt's proxies forward `__class__`, so one passes for a plain
    # function below; the user's wrapper function sits here.
    wrapper = getattr(value, "_self_wrapper", None) if not isinstance(value, type) else None
    if wrapper is not None:
        yield wrapper
    if type(value) is types.FunctionType:
        for cell in value.__closure__ or ():
            try:
                inner = cell.cell_contents
            except ValueError:
                continue
            if _function_like(inner):
                yield inner
        attrs = plain_getattr(value, "__dict__", None) or {}
    else:
        if callable(value) and not issubclass(type(value), (type, types.ModuleType)):
            call = getattr(type(value), "__call__", None)
            if type(call) is types.FunctionType:
                yield call
        try:
            # A class's namespace as ``type`` reads it: ``vars`` asks it
            # for ``__dict__``, which a metaclass's hook answers.
            attrs = dict(class_dict(value) if isinstance(value, type) else vars(value))
        except TypeError:
            attrs = {}
    for key, attr in list(attrs.items()):
        if key == "__wrapped__":
            continue
        if _function_like(attr):
            yield attr
        elif isinstance(attr, (dict, types.MappingProxyType)):
            for item in list(attr.values()):
                if _function_like(item):
                    yield item


def _expand(value: Any, obj: Any) -> Iterator[Any]:
    """`_layer_candidates` of *value*, a layer of *obj*, read in full now."""
    try:
        return iter(list(_layer_candidates(value)))
    except Exception as e:
        raise UnwalkableLayers(
            f"cash could not look inside {class_qualname(type(value))}, which {qualname_of(obj)} "
            f"runs ({class_name(type(e))}: {e})"
        ) from e


def callable_layers(obj: Any) -> list[Any]:
    """The functions *obj* will run besides its own code, outermost first.

    A decorated helper is two or more functions, and the key has to see all of
    them: with ``functools.wraps`` only the wrapped function was followed, so
    an edit to the wrapper's body was served stale; without it, only the
    wrapper was, so an edit to the wrapped function was. Followed:

    * ``__wrapped__`` (``functools.wraps``, ``update_wrapper``, ``lru_cache``);
    * function-valued closure cells (a wrapper written without ``wraps``, and
      the ``decorator`` package, which keeps the caller in a closure);
    * a bound method's ``__func__``, a ``functools.partial``'s ``func``;
    * a callable instance's class ``__call__`` and its function-valued
      attributes (``np.vectorize.pyfunc``, a class-based decorator's
      ``self.fn``, ``toolz.curry``'s partial, wrapt's ``_self_wrapper``);
    * a function's own ``__dict__`` values and mappings of functions
      (``functools.singledispatch``'s ``registry``).

    Returns FUNCTION objects only, deduplicated, never *obj* itself; whether
    each is user code is the caller's decision. Every layer is followed,
    however deep and however many (a singledispatch registry of 40
    implementations, eight stacked decorators): one left out was not keyed,
    and editing it served the old result. Raises `UnwalkableLayers` when
    the layers do not end, or an object cannot be looked into.

    A JIT-compiled function (`cash.jit_functions`) is returned as itself,
    the one non-function among them, and the compiler's state it holds is
    not looked into; *obj* itself being one has no other layers.
    """
    if jit_python_function(obj) is not None:
        return []
    found: list[Any] = []
    seen: set[int] = {id(obj)}
    # Every object visited stays alive until the walk ends, so an id in
    # ``seen`` cannot be handed to a new object.
    keep: list[Any] = [obj]

    # Depth first, each object's layers in the order it holds them: the walk
    # order names helpers that share a name (``PurityAnalyzer``), so it must
    # not depend on anything but the objects.
    stack = [_expand(obj, obj)]
    while stack:
        value = next(stack[-1], _NO_LAYER)
        if value is _NO_LAYER:
            stack.pop()
            continue
        if id(value) in seen:
            continue
        seen.add(id(value))
        keep.append(value)
        if is_mock(value):
            # A mock makes a new attribute on every read, so its layers never
            # end; it has no code to key (the walk says so where it meets one).
            continue
        if len(keep) > _LAYER_LIMIT:
            raise UnwalkableLayers(
                f"the functions {qualname_of(obj)} runs do not end (over {_LAYER_LIMIT} wrappers; "
                "an object that makes a new wrapper on every read can cause this)"
            )
        if type(value) is types.FunctionType:
            found.append(value)
        elif jit_python_function(value) is not None:
            # Code, keyed as the function it compiles and its options; what
            # the compiler holds beside it is not.
            found.append(value)
            continue
        stack.append(_expand(value, obj))
    return found


def is_user_code(callee: Any, root_module: str | None) -> bool:
    """Decide whether to recurse into *callee* during purity analysis.

    The boundary rule from the design discussion: user code is
    anything that (a) shares the cached function's top-level package
    OR (b) lives outside stdlib/site-packages.

    Args:
        callee: Resolved callable from the cached function's globals.
        root_module: ``__module__`` of the cached function. Used for
            the same-top-level-package shortcut.

    Returns:
        True when the analyzer should attempt to read source and
        recurse into *callee*. False for library code we trust
        unless explicitly marked stateful.
    """
    module = _defining_module(callee)
    if module is None:
        return False
    if in_own_package(plain_getattr(module, "__name__", None), top_package(root_module)):
        return True
    try:
        return is_local_module(module)
    except (TypeError, AttributeError):
        return False


def is_mock(obj: Any) -> bool:
    """A ``unittest.mock`` object (``pytest-mock`` uses the same classes).

    Checked before anything reads an attribute from a callee: a mock answers
    every attribute truthily, so ``_cash_cached`` or a purity marker would
    read as set. Never imports ``unittest.mock`` itself.
    """
    module = loaded_module("unittest.mock")
    if module is None:
        return False
    if instance_of(obj, module.NonCallableMock):
        return True
    # `create_autospec` / `patch(..., autospec=True)` on a function makes a
    # real function that carries its mock. Walked as code, it led into the
    # TEST's side_effect, analysed as production code -- an `__import__` in a
    # fake raised CashImpureFunctionError out of the test.
    return type(obj) is types.FunctionType and isinstance(obj.__dict__.get("mock"), module.NonCallableMock)


def renamed(obj: Any) -> str:
    """``|name=...`` when *obj*'s ``__name__`` is not the last part of its
    ``__qualname__``, else ``""``. Setting ``__name__`` alone leaves the
    qualname as it was, and the code, the source and the dict are unchanged
    too, so a key naming a class or function by its qualname kept serving
    what it computed under the old name. Empty for every class and function
    not renamed so: their keys are unchanged."""
    name = plain_getattr(obj, "__name__", None)
    qualname = plain_getattr(obj, "__qualname__", None)
    if not isinstance(name, str) or not isinstance(qualname, str) or qualname.rpartition(".")[2] == name:
        return ""
    return f"|name={name}"


def qualname_of(func: Callable[..., Any]) -> str:
    """Name a callable for ``helper_source_hashes``.

    ``__main__`` is resolved the same way ``Cash.get_func_key`` resolves it.
    These keys are folded into the state hash as ``helper:{qual}:{digest}``, so
    leaving this one alone made a direct run and an import disagree on the KEY
    while agreeing on the digest -- the function name matched, the state hash
    did not, and the entry still missed. Deliberately NOT applied to
    ``helper_paths``, whose module string is looked up in ``sys.modules`` at
    runtime and has to stay ``__main__`` to resolve.
    """
    module = plain_getattr(func, "__module__", None) or "<unknown>"
    qualname = plain_getattr(func, "__qualname__", None) or plain_getattr(func, "__name__", "<callable>")
    if type(func) is types.FunctionType and plain_hasattr(func, "__wrapped__"):
        # `functools.wraps` copied the wrapped function's names onto this one,
        # so both halves of a decorated helper answered to the same name and
        # the walk, which visits each name once, followed only one of them.
        # Name the wrapper by where its code was written. Only for wrappers:
        # every other function's name is unchanged, and so are their keys.
        module = func.__globals__.get("__name__") or module
        code = func.__code__
        qualname = getattr(code, "co_qualname", None) or f"{code.co_name}@wrapper"
    if module in MAIN_MODULE_NAMES:
        module = resolve_main_module(func)
    return f"{module}.{qualname}{renamed(func)}"
