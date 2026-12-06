"""What the decorator does with the purity analyzer's findings and with the
effects it observes while a body runs."""

from __future__ import annotations

import ast
import collections
import dataclasses
import enum
import hashlib
import inspect
import itertools
import logging
import re
import sys
import textwrap
import types
from collections.abc import Callable, Collection
from typing import TYPE_CHECKING, Any

from .. import _pandas_compat, _plain_data, identity_refs, value_watch
from .._annotation_refs import signature_of
from .._clock import perf_counter as _perf_counter
from .._paths import MAIN_MODULE_NAMES, resolve_main_module
from .._type_memo import class_dict, class_dictoffset, class_module, class_mro, class_name, module_of_class, mro_of
from .._user_attrs import (
    dataclass_fields,
    from_family,
    instance_of,
    is_routine,
    named_attr,
    plain_getattr,
    plain_hasattr,
    static_attr,
)
from ..analysis.bytecode import GLOBAL_WRITES, argvals
from ..analysis.cacheability_decision import identity_coupled_reason
from ..analysis.helper_bindings import resolve_binding
from ..analysis.purity_report import (
    ANSWERED_AT_RUN_TIME,
    ISSUE_AMBIENT_READ,
    ISSUE_IMPURE_CALL,
    ISSUE_MUTABLE_GLOBAL,
    ISSUE_NETWORK_READ,
    ISSUE_UNTRACKABLE_DEP,
    UNREAD_MODULE,
    PurityIssue,
    PurityReport,
    describe_untrackable,
)
from ..analysis.purity_visitor import ARGUMENT_MUTATION_NOT_STORED
from ..diagnostics import list_gist, shown_filename
from ..effect_observer import EffectObserver, observed_label
from ..effects import EffectKind
from ..exceptions import (
    SOURCE_RETRIEVAL_ERRORS,
    CashCacheIneffectiveWarning,
    CashCacheStoreFailedWarning,
    CashImpureFunctionError,
    CashImpurityWarning,
    CashWarning,
)
from ..install_paths import is_user_code_module, is_user_module
from ..kept_state import reduce_counted
from ..lineage_tag import own_tag, tags_trusted
from ..rewrite_in_place import WRITTEN_BACK
from ..source_reading import getsource, getsourcelines
from ..tracking.randomness import capture_argument_carrier_states, moved_carriers, rng_carrier_kind
from ..value_types import IMMUTABLE_VALUE_TYPES, writable_types
from . import code_trace
from .arg_hashing import (
    CONTENT_KEYED,
    LINEAGE_SRC_STATEMENT,
    ContentKeyed,
    WatchedSince,
    content_only,
    is_cow_pandas,
)
from .arg_key import keyed_arguments
from .call_state import kept_value_part
from .cash_key import cash_key_method_of_type
from .closure_fold import BOUND_SELF_HOOKED, bound_values, capture_digest, iter_code_scopes, unsafe_uses_of
from .function_identity import func_key
from .key_values import is_immutable_capture, plain_data_kind
from .scope_writes import SCOPE_WRITE_FIX, inplace_message, reads_name
from .user_code import own_package

if TYPE_CHECKING:
    from ..config.schema import CashConfig
    from .arg_hashing import ArgHasher
    from .class_data import ClassDataFold
    from .frozen import FrozenResults
    from .global_reads import GlobalReads
    from .global_values import GlobalValues
    from .registry import FunctionRegistry
    from .reporting import Notices

#: A class's attributes that are its code, not its data: compared by identity.
_DESCRIPTORS = (classmethod, staticmethod, property, type)

logger = logging.getLogger(__name__)


#: By exact type, the results `PurityChecks._shared_with` need not look
#: at: no caller can write through one, and it holds no other object.
_ATOMS = frozenset({int, float, complex, bool, str, bytes, type(None)})


def is_mutable(value) -> bool:
    """Whether a caller can write through *value*, so a copy would differ.

    Only what can actually be written into: a container, an array or a frame,
    or an object whose attributes can be rebound (it has a ``__dict__``). A
    `date`, a `Path`, a `Decimal`, a string or a number cannot be changed
    through the name at all, so handing back a copy of one is the same value --
    warning about those made `return sum(rows), as_of` a finding.
    """
    if issubclass(type(value), type):
        return True  # a class takes attributes; asked, its metaclass's hook would answer
    if isinstance(value, writable_types()):
        return True
    return class_dictoffset(type(value)) != 0 and plain_hasattr(value, "__dict__")


def compared_by_identity(value) -> bool:
    """Whether *value* is only ever equal to itself (its type keeps ``object.__eq__``).

    A copy of such a value is a different value, so a hit that IS a module
    global or closure variable of the function hands back that variable's
    own object (`ResultStore.restore_identity`): ``MISSING = object()``. A
    class, function or module pickles by reference and needs none of this.
    """
    if value is None or issubclass(type(value), (type, types.ModuleType)) or is_routine(value):
        return False
    return type(value).__eq__ is object.__eq__


def sentinel_ref(func, result) -> list | None:
    """``["global" | "closure", name]`` when *func* returns that variable's own object.

    Only for a *result* compared by identity (`compared_by_identity`) that the
    body names itself: ``return d.get(k, MISSING)``. A global the result merely
    happens to be -- ``max(candidates)`` picking a module-level object passed in
    as an argument -- is not the function's sentinel: a hit handing back that
    variable would hand back whatever it holds then, an object the call never saw.
    """
    if not compared_by_identity(result):
        return None
    try:
        code = func.__code__
        for name, cell in zip(code.co_freevars, func.__closure__ or ()):
            if cell.cell_contents is result:
                return ["closure", name]
        named = {name for scope in iter_code_scopes(code) for name in scope.co_names}
        globals_ = func.__globals__
        for name in named:
            if globals_.get(name, _MISSING_GLOBAL) is result:
                return ["global", name]
    except (AttributeError, ValueError, RuntimeError):
        return None
    return None


_MISSING_GLOBAL = object()


#: Values nothing can be written through, told apart by type alone so the
#: thousands of items a function may reach cost a set lookup each.
_PLAIN_IMMUTABLE = frozenset({int, float, complex, bool, str, bytes, type(None), range, slice})


def _by_reference(value) -> bool:
    """A class, function or module: pickled by reference, so a hit's is itself."""
    return isinstance(value, (type, types.ModuleType)) or is_routine(value)


def _comes_back_as_itself(value) -> bool:
    """*value* is rebuilt by pickle as the very same object, with nothing
    applied to it: a ``logging.Logger`` (``getLogger('app')``), an object
    pickled by its name. A hit hands back what the run did. Read from the
    shape of its reduce, never by pickling it: rebuilt by a call on plain
    immutable arguments with no state, items or setter, and that call
    gives back *value* itself. A state a reduce carries would be applied to
    the live object by a hit, so it is not itself (a singleton whose reduce
    returns its ``__dict__``). Not asked of a plain container, an array or a
    frame, whose reduce would copy what they hold."""
    kind = type(value)
    if (
        class_name(kind) in _BUFFER_TYPES
        or isinstance(value, (dict, list, tuple, set, frozenset, collections.deque, bytearray))
        or (
            getattr(kind, "__reduce__", None) is object.__reduce__
            and getattr(kind, "__reduce_ex__", None) is object.__reduce_ex__
        )
    ):
        return False
    if isinstance(value, logging.Logger):
        # Its own reduce calls `getLogger(name)`, which makes and registers
        # a logger for a name none has: looked up instead.
        return _known_logger((value.name,)) is value
    try:
        rv = reduce_counted(value, 5)
        if isinstance(rv, str):
            import pickle

            module = sys.modules.get(pickle.whichmodule(value, rv))
            found: Any = module
            for part in rv.split("."):
                found = named_attr(found, part)
            return found is value
        if not isinstance(rv, tuple) or len(rv) < 2 or not callable(rv[0]):
            return False
        if any(part is not None for part in rv[2:]) or not _plain_arguments(rv[1]):
            return False
        return _rebuilt_by(rv[0], rv[1]) is value
    except Exception:  # noqa: BLE001 - not rebuilt as itself, as far as is known
        return False


#: What `_rebuilt_by` answers for a call it will not make.
_NOT_CALLED = object()


def _rebuilt_by(maker, args):
    """What a hit's ``maker(*args)`` gives back, found without running any
    code: ``logging.getLogger(name)`` is looked up among the loggers already
    made, and a function is only read, and only when its body is a bare
    ``return NAME`` of a module global. Nothing is called. A class
    would run its ``__init__`` here on each store (opening what it opens),
    and again on each hit; a ``functools.partial`` or another library
    wrapper reports a library module whatever it wraps (``partial(Client,
    timeout=9)``); and a library function can do anything (``open(path,
    'w')`` empties the file). Anything else: `_NOT_CALLED`."""
    if maker is logging.getLogger:
        return _known_logger(args)
    if isinstance(maker, types.FunctionType) and not args:
        name = _bare_global_return(maker.__code__)
        if name is not None and name in maker.__globals__:
            return maker.__globals__[name]
    return _NOT_CALLED


def _known_logger(args):
    """The logger ``logging.getLogger(*args)`` would hand back, when it is
    already made; looked up rather than called, which would make and
    register a new one for a name no logger has yet."""
    if not args or args[0] is None or args[0] == logging.root.name:
        return logging.root
    if len(args) != 1:
        return _NOT_CALLED
    found = logging.Logger.manager.loggerDict.get(args[0])
    return found if isinstance(found, logging.Logger) else _NOT_CALLED


def _bare_global_return(code) -> str | None:
    """``NAME`` for a function whose whole body is ``return NAME``, NAME
    a global; otherwise None."""
    import dis

    if code.co_argcount or code.co_kwonlyargcount or code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS):
        return None
    steps = [i for i in dis.get_instructions(code) if i.opname not in ("RESUME", "NOP", "CACHE")]
    if len(steps) == 2 and steps[0].opname == "LOAD_GLOBAL" and steps[1].opname == "RETURN_VALUE":
        return steps[0].argval
    return None


def _plain_arguments(args) -> bool:
    """*args* is a tuple of plain immutable values (tuples of them included)."""
    if not isinstance(args, tuple):
        return False
    return all(type(a) in _PLAIN_IMMUTABLE or (type(a) is tuple and _plain_arguments(a)) for a in args)


#: How many items of a container the function names are looked for in its
#: result (``return CONFIG["sub"]``), and how many members of an object ndarray
#: the result is walked into.
SHARED_ITEMS = 256


#: pandas' immutable scalars, whose ``__dict__`` `is_mutable` counts.
_PANDAS_SCALARS = frozenset({"Timestamp", "Timedelta", "Period", "NaTType"})


def _unwritable(value) -> bool:
    """Nothing can be written through *value* itself: an enum member, a
    frozen dataclass, or a value `is_mutable` finds no way into."""
    if isinstance(value, enum.Enum):
        return True
    kind = type(value)
    if class_name(kind) in _PANDAS_SCALARS and from_family(kind, "pandas"):
        return True  # a ``__dict__`` only for attributes set by hand
    if any(k.__name__ == "ExtensionDtype" and from_family(k, "pandas") for k in class_mro(kind)):
        return True  # a dtype (``Int64Dtype()``, ``CategoricalDtype([...])``): immutable
    params = getattr(kind, "__dataclass_params__", None)
    if params is not None and getattr(params, "frozen", False):
        return True
    return not is_mutable(value)


def _items_of(value):
    """``(key, item)`` for the first `SHARED_ITEMS` items of a container (a
    dataclass's fields included), or None. *key* is ``(False, k)`` for an
    item, ``(True, name)`` for a field: `_label` builds the text only when
    warning."""
    if isinstance(value, dict):
        items = value.items() if len(value) <= SHARED_ITEMS else itertools.islice(value.items(), SHARED_ITEMS)
        return (((False, k), v) for k, v in items)
    if isinstance(value, (list, tuple, set, frozenset, collections.deque)):
        return (((False, i), v) for i, v in enumerate(itertools.islice(value, SHARED_ITEMS)))
    fields = None if issubclass(type(value), type) else dataclass_fields(type(value))
    if fields is not None:
        fields = fields[:SHARED_ITEMS]
        return (((True, f.name), getattr(value, f.name, None)) for f in fields)
    return None


def _label(name) -> str:
    """The text of a name `_outside_objects` gave: a string, or ``(base, key)``
    for an item (``CONFIG['sub']``) or a field (``SETTINGS.rows``)."""
    if isinstance(name, str):
        return name
    base, (field, key) = name
    return f"{base}.{key}" if field else f"{base}[{key!r}]"


def _outside_objects(func):
    """``(what, name, keeper, value)`` for each object outside a call that the
    function reaches by name, so its result may hold it: each closure
    variable, module global the body names, default argument and attribute
    of the function itself; the attributes of a class or module of the
    user's it names (``Holder.ROWS``); and the first `SHARED_ITEMS` items of
    each container among all of them (``CONFIG["sub"]``, ``NESTED[0]``,
    ``Holder.CFG["sub"]``). *keeper* is what keeps the object, for the
    warning; *name* is for `_label`."""
    named: list[tuple[str, str, str, Any]] = []
    try:
        code = func.__code__
        for name, cell in zip(code.co_freevars, func.__closure__ or ()):
            try:
                named.append(("the closure variable", name, "the closure", cell.cell_contents))
            except ValueError:  # an empty cell
                continue
        globals_ = func.__globals__
        names = {name for scope in iter_code_scopes(code) for name in scope.co_names}
    except (AttributeError, ValueError, RuntimeError):
        return
    for name in sorted(names):
        value = globals_.get(name, _MISSING_GLOBAL)
        if value is not _MISSING_GLOBAL:
            named.append(("the module global", name, "the module", value))
    params = list(signature_of(func).parameters) if callable(func) else []
    defaults = getattr(func, "__defaults__", None) or ()
    positional = [p for p in params if p not in (getattr(func, "__kwdefaults__", None) or {})]
    for name, value in zip(positional[len(positional) - len(defaults) :], defaults):
        named.append(("the default argument", name, "the function", value))
    for name, value in (getattr(func, "__kwdefaults__", None) or {}).items():
        named.append(("the default argument", name, "the function", value))
    for name, value in list((plain_getattr(func, "__dict__", None) or {}).items()):
        if not name.startswith("__"):
            named.append(("the function attribute", f"{func.__name__}.{name}", "the function", value))
    reached: list[tuple[str, Any, str, Any]] = []
    for what, name, keeper, value in named:
        if isinstance(value, (type, types.ModuleType)):
            module = sys.modules.get(module_of_class(value)) if isinstance(value, type) else value
            if not (is_user_code_module(module) or plain_getattr(module, "__name__", None) in MAIN_MODULE_NAMES):
                continue
            if issubclass(type(value), enum.EnumMeta):
                continue  # its members come back as themselves (pickled by name)
            kind = "the class attribute" if isinstance(value, type) else "the module global"
            owner = "the class" if isinstance(value, type) else "its module"
            for attr, held in list((class_dict(value) if isinstance(value, type) else vars(value)).items()):
                if not attr.startswith("__"):
                    reached.append((kind, f"{name}.{attr}", owner, held))
            continue
        reached.append((what, name, keeper, value))
    for entry in reached:
        yield entry
        if type(entry[3]) in _PLAIN_IMMUTABLE:
            continue
        items = _items_of(entry[3])
        what, name, keeper, _ = entry
        if items is not None:
            item_of = f"an item of {what}"
            for key, item in items:
                if type(item) not in _PLAIN_IMMUTABLE:
                    yield item_of, (name, key), keeper, item
        elif not isinstance(entry[3], (type, types.ModuleType)):
            # An object of the user's class (``REGISTRY.entries``).
            for attr, held in _own_attributes(entry[3]):
                yield f"an attribute of {what}", (name, (True, attr)), keeper, held


def held_sentinels(func) -> dict[int, list]:
    """``id(object) -> ["global" | "closure", name]`` for each sentinel-like
    object *func*'s body names: a bare ``object()``, or an instance of the
    user's own class compared by identity (`compared_by_identity`).

    What a result may hold inside it and a hit must hand back as that same
    object (`cash.identity_refs`). Not a library's object (a logger, a
    lock): naming one is common, holding one in a result is not, and every
    store of the function would walk its result for it.
    """
    return identity_refs.named_objects(func, _sentinel_like)


def _sentinel_like(value) -> bool:
    if type(value) is object:
        return True
    if instance_of(value, enum.Enum) or not compared_by_identity(value):
        return False
    return is_user_code_module(sys.modules.get(class_module(type(value))))


def shares_memory(result, value) -> bool:
    """Whether *result* and *value* may sit on the same buffer, cheaply: an
    ndarray, or a pandas frame or column without copy-on-write (``DF["a"]``
    is a view of the frame there; under copy-on-write a write through it
    copies first, so nothing is shared that a write could reach).

    ``may_share_memory`` is a bounds check, not the exact analysis, so it costs
    nothing and errs toward saying yes -- which for a warning is the right
    direction.
    """
    mine, theirs = _buffers(result), _buffers(value)
    if not mine or not theirs:
        return False
    import numpy as _np

    return any(_np.may_share_memory(a, b) for a in mine for b in theirs)


def _buffers(value) -> list:
    """The numpy arrays *value* writes into: itself for an ndarray; for a
    pandas column or frame without copy-on-write, the arrays of its blocks
    (a frame keeps each dtype's columns in one block, so this is every
    column), an extension array's own ndarray included (``Int64``'s values
    and mask, a datetime's)."""
    kind = type(value)
    if class_name(kind) == "ndarray" and from_family(kind, "numpy"):
        return [value]
    if class_name(kind) not in ("Series", "DataFrame") or not from_family(kind, "pandas"):
        return []
    if is_cow_pandas(value):
        return []
    try:
        found = []
        for block in _pandas_compat.blocks(value):
            data = block.values
            if class_name(type(data)) == "ndarray":
                found.append(data)
                continue
            for part in _pandas_compat.ARRAY_SLOTS[:3]:
                found.extend(_array_slot(data, part))
        return found
    except Exception:  # noqa: BLE001 - a frame that cannot be read: nothing said
        return []


def _extension_values(value) -> list:
    """The extension arrays (not ndarrays) the blocks of a pandas column or
    frame without copy-on-write hold: a column taken from a frame holds the
    very object its frame's block does."""
    kind = type(value)
    if class_name(kind) not in ("Series", "DataFrame") or not from_family(kind, "pandas"):
        return []
    if is_cow_pandas(value):
        return []
    try:
        return [block.values for block in _pandas_compat.blocks(value) if class_name(type(block.values)) != "ndarray"]
    except Exception:  # noqa: BLE001 - a frame that cannot be read: nothing said
        return []


def _block_arrays(value) -> list:
    """The arrays a pandas frame's or column's blocks hold, ndarrays and
    extension arrays, with copy-on-write or without: ``DF['c'].array`` and
    ``.values`` of an extension column hand back that very object, and
    ``.array`` of a numpy column one over the block's own writable ndarray.
    A write through either reaches the frame."""
    kind = type(value)
    if class_name(kind) not in ("Series", "DataFrame") or not from_family(kind, "pandas"):
        return []
    try:
        return [block.values for block in _pandas_compat.blocks(value)]
    except Exception:  # noqa: BLE001 - a frame that cannot be read: nothing said
        return []


_EXTENSION_PARTS = _pandas_compat.ARRAY_SLOTS


def _exposed_in(held_arrays: list) -> tuple[set[int], list]:
    """The extension arrays among *held_arrays* (``DF['c'].array``), and the
    ndarrays they keep: what `_exposes` compares a frame's blocks with."""
    exposed = [value for value in held_arrays if _is_extension_array(value)]
    parts = [array for value in exposed for part in _EXTENSION_PARTS for array in _array_slot(value, part)]
    return {id(value) for value in exposed}, parts


def _exposes(frame, exposed: set[int], exposed_parts: list) -> bool:
    """An extension array of the result is *frame*'s own, or one over its
    memory, copy-on-write or not: a write through it reaches *frame*."""
    blocks = _block_arrays(frame)
    if any(id(values) in exposed for values in blocks):
        return True
    if not exposed_parts or _read_only(exposed_parts):
        return False
    theirs = [
        array
        for values in blocks
        for array in (
            [values]
            if class_name(type(values)) == "ndarray"
            else [a for part in _EXTENSION_PARTS for a in _array_slot(values, part)]
        )
    ]
    if not theirs:
        return False
    import numpy as _np

    return any(_np.may_share_memory(a, b) for a in exposed_parts for b in theirs)


def _is_extension_array(value) -> bool:
    """A pandas ExtensionArray itself (``DF['c'].array``), not a column."""
    return any(k.__name__ == "ExtensionArray" and from_family(k, "pandas") for k in mro_of(type(value)))


def _held_arrays(result, depth: int | None = None) -> list:
    """*result* and what it holds within *depth* levels that holds memory:
    ndarrays, pandas columns and frames, extension arrays. The same walk as
    `_found_in`, the first `SHARED_ITEMS` of each container
    (``{"train": X[:8]}``)."""
    found: list = []
    pending = [(result, SHARED_RESULT_DEPTH if depth is None else depth)]
    while pending:
        value, left = pending.pop()
        name = class_name(type(value))
        if name in _BUFFER_TYPES or _is_extension_array(value):
            found.append(value)
            continue
        if left <= 0 or isinstance(value, enum.Enum) or type(value) in _PLAIN_IMMUTABLE:
            continue
        if isinstance(value, dict):
            members = value.values()
        elif isinstance(value, (list, tuple, set, frozenset, collections.deque)):
            members = value
        else:
            state = plain_getattr(value, "__dict__", None)
            if not isinstance(state, dict):
                continue
            members = state.values()
        pending.extend((member, left - 1) for member in itertools.islice(members, SHARED_ITEMS))
    return found


def _quiet(value, cheap: bool = False) -> bool:
    """A hit hands back *value* as it is, or nothing can be written through
    it: nothing to say for a result holding it. *cheap* leaves out the
    question to its reduce (`_comes_back_as_itself`)."""
    if _by_reference(value) or _sentinel_like(value) or _unwritable(value):
        return True
    return not cheap and _comes_back_as_itself(value)


def _own_attributes(value):
    """``(name, attribute)`` of the first `SHARED_ITEMS` attributes of an
    object of the user's class that something could be written through."""
    module = sys.modules.get(class_module(type(value)))
    if not (is_user_code_module(module) or plain_getattr(module, "__name__", None) in MAIN_MODULE_NAMES):
        return []
    state = plain_getattr(value, "__dict__", None)
    if not isinstance(state, dict):
        return []
    return [
        (attr, held)
        for attr, held in itertools.islice(list(state.items()), SHARED_ITEMS)
        if type(held) not in _PLAIN_IMMUTABLE
    ]


#: The types `_buffers` finds arrays in.
_BUFFER_TYPES = frozenset({"ndarray", "Series", "DataFrame"})


def _root(array):
    """What *array* views in the end: the array that owns the memory, or the
    object (a ``bytearray``, an ``mmap``) it was built over. Two arrays that
    share memory share it, so comparing roots first spares a bounds check
    per array a function names."""
    while class_name(type(array)) == "ndarray" and array.base is not None:
        array = array.base
    return array


def _array_slot(data: Any, part: str) -> list:
    """The ndarray an extension array keeps in *part*, as a plain attribute
    or a slot of its own; never through a property (``_data`` of
    ``ArrowStringArray`` is a deprecated one that warns)."""
    held = static_attr(data, part, None)
    if class_name(type(held)) == "ndarray":
        return [held]
    if isinstance(held, (types.GetSetDescriptorType, types.MemberDescriptorType)):
        held = getattr(data, part, None)
        return [held] if class_name(type(held)) == "ndarray" else []
    return []


def _read_only(arrays: list) -> bool:
    """Every one of *arrays*, and every ndarray it views, is read-only: no
    write can reach the memory through any of them or what they came from."""
    for array in arrays:
        while class_name(type(array)) == "ndarray":
            if array.flags.writeable:
                return False
            array = array.base
        if array is not None and not isinstance(array, bytes):
            return False
    return True


def make_opaque_issue(func_name: str, opaque_list: str) -> Any:
    """Build a synthetic `PurityIssue` for opaque callees
    encountered in ``strict`` mode. Defined at module scope so the
    ``PurityChecks.surface_purity`` import stays local."""

    return PurityIssue(
        kind=ISSUE_IMPURE_CALL,
        description=f"opaque callees (strict): {opaque_list}",
        where=func_name,
        line=0,
    )


def format_issues_summary(issues: list[Any]) -> str:
    """Pretty-print a list of `PurityIssue` records, grouped
    by their ``where`` field. Used by both the warning body and the
    strict-mode exception body so users get the same diagnostic.
    """
    by_where: dict[str, list[Any]] = {}
    for i in issues:
        by_where.setdefault(i.where, []).append(i)
    lines = []
    for where in sorted(by_where):
        # The defining file, so a finding in a helper names the helper's
        # module -- the warning's own header names the CALL site's file.
        filename = next((getattr(i, "filename", "") for i in by_where[where] if getattr(i, "filename", "")), "")
        lines.append(f"  in {where} ({filename}):" if filename else f"  in {where}:")
        for issue in by_where[where]:
            line_part = f"line {issue.line}: " if issue.line else ""
            lines.append(f"    {line_part}[{issue.kind}] {issue.description}")
    return "\n".join(lines)


def static_effect_kinds(report: Any) -> set[str]:
    """The observed-effect kinds (``EffectObserver``) a static report names.

    So an effect the static warning already listed is not repeated by
    IMPURE-OBSERVED-EFFECTS, while one of another kind still is. Errs toward
    NOT covering: a finding with no effect kind covers nothing.
    """
    kinds: set[str] = set()
    for issue in getattr(report, "issues", ()) or ():
        if "changes the argument" in getattr(issue, "description", ""):
            kinds.add("argument mutation")
        if getattr(issue, "kind", None) not in (ISSUE_IMPURE_CALL, ISSUE_NETWORK_READ):
            continue
        label = observed_label(getattr(issue, "effect_kind", None))
        if label is not None:
            kinds.add(label)
    return kinds


#: What the observer calls an outbound connection.
_NETWORK_LABEL = observed_label(EffectKind.NETWORK)


#: How deep into a returned container an argument or an object the
#: function names is looked for.
SHARED_RESULT_DEPTH = 2


def _found_in(value, targets: dict[int, Any], depth: int) -> int | None:
    """The id of the first of *targets* that *value* is or holds within
    *depth* levels: a dict's values (``OrderedDict``, ``defaultdict``), a
    list's, tuple's, set's or deque's items, an object's attributes, or an
    object ndarray's members -- the first `SHARED_ITEMS` of each, so a
    result of a million rows costs what one of 256 does."""
    key = id(value)
    if key in targets and targets[key] is value:
        return key
    if depth <= 0 or isinstance(value, enum.Enum):
        # A member comes back as itself, with all it holds.
        return None
    if isinstance(value, dict):
        members = value.values()
    elif isinstance(value, (list, tuple, set, frozenset, collections.deque)):
        members = value
    elif class_name(type(value)) == "ndarray" and getattr(getattr(value, "dtype", None), "kind", None) == "O":
        members = value.flat
    else:
        state = plain_getattr(value, "__dict__", None)
        if not isinstance(state, dict):
            return None
        members = state.values()
    for member in itertools.islice(members, SHARED_ITEMS):
        found = _found_in(member, targets, depth - 1)
        if found is not None:
            return found
    return None


def _supplied(func, args, kwargs) -> list[tuple[str, Any]]:
    """``(parameter name, value)`` of what a call was handed."""
    try:
        names = list(signature_of(func).parameters)
    except (TypeError, ValueError):
        names = []
    supplied = [(names[i] if i < len(names) else f"arg{i}", value) for i, value in enumerate(args)]
    supplied += list(kwargs.items())
    return supplied


#: How many items of the arguments' containers, all levels together, are
#: looked through for an object the result holds and something else holds
#: too. Past it the search stops and the warning says the result may hold
#: an item of the argument: about a quarter of a second of looking.
SHARED_ARGUMENT_ITEMS = 500_000

_ITEM_BOXES = (dict, list, tuple, set, frozenset, collections.deque)


def _references_as_counted(holder: dict, key: int) -> int:
    return sys.getrefcount(holder[key])


def _counted_alone() -> int:
    holder = {0: object()}
    return _references_as_counted(holder, 0)


#: `_references_as_counted` of an object only *holder* holds. Measured, not
#: assumed: it depends on the interpreter.
_COUNTED_ALONE = _counted_alone()

#: Reference counts say who holds an object only under the GIL.
_COUNTS_HOLD = getattr(sys, "_is_gil_enabled", lambda: True)()


def _held_elsewhere(result, held: bool | None) -> dict[int, Any]:
    """The objects in *result* that something outside it holds too: the
    result itself (when *held* is not False) and what it holds within
    `SHARED_RESULT_DEPTH` levels, the first `SHARED_ITEMS` of each
    container as `_found_in` walks them, whose reference count is above
    the references the walk saw. An object the body made is held by the
    result alone and is left out, which is what keeps a result of new
    objects from costing a search of the arguments. Read while nothing
    else in this function holds a member: the walk's own references are
    gone when the counts are taken."""
    members: dict[int, Any] = {}
    seen_in: dict[int, int] = {}
    _note_members(result, SHARED_RESULT_DEPTH, members, seen_in)
    members.pop(id(result), None)
    if _COUNTS_HOLD:
        for key, count in seen_in.items():
            if key in members and _references_as_counted(members, key) <= count + _COUNTED_ALONE:
                del members[key]
    # Nothing can be written through these, whoever else holds them (a
    # date or a tuple of numbers passed through from an argument).
    for key in [key for key, member in members.items() if _quiet(member, cheap=True)]:
        del members[key]
    if held is not False and type(result) not in _PLAIN_IMMUTABLE:
        members[id(result)] = result
    return members


def _a(value, kinds) -> bool:
    """``isinstance(value, kinds)`` by the type alone: ``isinstance`` asks
    a value that is not one for its ``__class__``, which on a class of the
    user's runs its metaclass's ``__getattribute__``."""
    return issubclass(type(value), kinds)


def _note_members(value, depth: int, members: dict[int, Any], seen_in: dict[int, int]) -> None:
    """Add to *members* what *value* holds within *depth* levels that is
    not a plain immutable value, and to *seen_in* how many references to
    each the walk passed."""
    if depth <= 0 or _a(value, enum.Enum) or _a(value, type):
        return
    if _a(value, dict):
        held = value.values()
    elif _a(value, (list, tuple, set, frozenset, collections.deque)):
        held = value
    elif class_name(type(value)) == "ndarray" and getattr(getattr(value, "dtype", None), "kind", None) == "O":
        held = value.flat
    else:
        state = plain_getattr(value, "__dict__", None)
        if not isinstance(state, dict):
            return
        held = state.values()
    for member in itertools.islice(held, SHARED_ITEMS):
        if type(member) in _PLAIN_IMMUTABLE:
            continue
        key = id(member)
        first = key not in members
        members[key] = member
        seen_in[key] = seen_in.get(key, 0) + 1
        if first:
            _note_members(member, depth - 1, members, seen_in)


def _item_label(name: str, path: tuple) -> str:
    return name + "".join("[...]" if key is _UNKEYED else f"[{key!r}]" for key in path)


_UNKEYED = object()


def _keyed(box) -> Any:
    if isinstance(box, dict):
        return box.items()
    if isinstance(box, (set, frozenset)):
        return ((_UNKEYED, item) for item in box)
    return enumerate(box)


def _shared_argument_item(result, supplied, held: bool | None) -> tuple[str, str, str] | None:
    """``(what, label, keeper)`` when *result* is, or holds, an item of a
    list, tuple, dict, set or deque the call was handed, at any depth of
    such containers (``[r for r in records if ...]``, ``cfg["section"]``,
    ``rows[0]``, ``c["a"]["b"]``): a run hands back the caller's own
    object, a hit a copy. None when it shares none.

    Only objects something outside the result holds are looked for
    (`_held_elsewhere`), so a result built of new objects costs a walk of
    its first items and no look at the arguments. For the others every
    item of the arguments' containers is compared by identity, up to
    `SHARED_ARGUMENT_ITEMS` in all; past that nothing is proved either
    way, and the answer says the result may hold an item of the argument
    that was not searched to its end."""
    boxes = [(name, value) for name, value in supplied if _a(value, _ITEM_BOXES) and value]
    if not boxes:
        return None
    wanted = _held_elsewhere(result, held)
    for _name, value in supplied:
        wanted.pop(id(value), None)  # the argument itself: looked for by name
    if not wanted:
        return None
    left = SHARED_ARGUMENT_ITEMS
    caller = "the caller"
    ids = wanted.keys()
    boxed = _ITEM_BOXES
    plain: set[type] = set(_PLAIN_IMMUTABLE)
    for name, top in boxes:
        # Each container reached, with the index of the one it was found
        # in: a label is built from these only for an item found.
        reached: list[tuple[Any, int]] = [(top, -1)]
        visited = {id(top)}
        at = 0
        while at < len(reached):
            box = reached[at][0]
            left -= len(box)
            if left < 0:
                return "holds an object something else holds too, possibly an item of the argument", name, caller
            held_here = box.values() if isinstance(box, dict) else box
            # One pass in C: most containers hold none of them.
            if not ids.isdisjoint(map(id, held_here)):
                for key, item in _keyed(box):
                    if wanted.get(id(item), _UNKEYED) is not item:
                        continue
                    if not _quiet(item):
                        what = "is an item of the argument" if item is result else "holds an item of the argument"
                        return what, _item_label(name, (*_path_to(reached, at), key)), caller
                    del wanted[id(item)]
                if not wanted:
                    return None
            # The types first, in C: a container of plain values (most
            # records) is not walked a second time for containers in it.
            kinds = set(map(type, held_here))
            if not kinds <= plain:
                for kind in kinds - plain:
                    if not issubclass(kind, boxed):
                        plain.add(kind)
                if not kinds <= plain:
                    for item in held_here:
                        if _a(item, boxed) and item and id(item) not in visited:
                            visited.add(id(item))
                            reached.append((item, at))
            at += 1
    return None


def _path_to(reached: list[tuple[Any, int]], at: int) -> tuple:
    """The keys leading from the first container of *reached* to the one
    at index *at* (`_shared_argument_item`)."""
    path: list = []
    while at > 0:
        box, parent = reached[at]
        path.append(next((key for key, item in _keyed(reached[parent][0]) if item is box), _UNKEYED))
        at = parent
    return tuple(reversed(path))


def describe_scope_use(reader: Any, name: str, cached: Any) -> str:
    """`` -- through `X.f()` in mod.helper (file:line)`` for the warning, or ``""``.

    *reader* is the function whose read of *name* was watched: the cached
    function, or a helper several calls below it. The move itself may be
    deeper still (a method of the object), but this is the line in code the
    user wrote that reaches it -- the first use that may mutate, the same
    rule that made the name provisional. Only runs when warning.
    """
    if reader is None:
        return ""
    try:
        lines, first = getsourcelines(reader)
        filename = inspect.getsourcefile(reader) or inspect.getfile(reader)
        source = textwrap.dedent("".join(lines))
        tree = ast.parse(source)
    except (*SOURCE_RETRIEVAL_ERRORS, SyntaxError):
        return ""
    best = None
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Call, ast.Assign, ast.AugAssign, ast.Delete)):
            continue
        if name not in unsafe_uses_of(node, {name}):
            continue
        if best is None or (node.lineno, node.col_offset) < (best.lineno, best.col_offset):
            best = node
    if best is None:
        return ""
    lineno = max(first, 1) - 1 + best.lineno
    text = " ".join((ast.get_source_segment(source, best) or "").split())
    if len(text) > 80:
        text = text[:77] + "..."
    inside = "" if reader is cached else f" in {func_key(reader)}"
    return f" -- through `{text}`{inside} ({shown_filename(filename)}:{lineno})"


#: Past this, the per-argument hashes that NAME a changed argument are no
#: longer taken for the function (~7.4 ms for a 16 MB ndarray, so roughly a
#: 100 MB argument): the message then says "an argument". Whether the call
#: changed its arguments is still checked on every miss, whatever it costs --
#: a check retired for a big argument stored a library's in-place write, and
#: the warm run skipped it.
MUTATION_CHECK_BUDGET_S = 0.05


def helper_mutates_global(fn: Any, name: str) -> bool:
    """Does *fn*'s own body rebind *name* or change it in place?"""
    code = plain_getattr(fn, "__code__", None)
    if code is None:
        return False

    for scope in iter_code_scopes(code):
        if name in argvals(scope, GLOBAL_WRITES):
            return True
    try:
        tree = ast.parse(textwrap.dedent(getsource(fn)))
    except SOURCE_RETRIEVAL_ERRORS + (SyntaxError,):
        return False
    return name in unsafe_uses_of(tree, frozenset({name}), bare_args=False, mutating_methods_only=True)


def _reads_it(func: Callable, reader: Any, name: str, scope: str, owner: Any) -> bool:
    """Does the code that read the watched *name* (*reader*, a helper, or
    else *func*) use it other than to change it (`scope_writes.reads_name`):
    ``len(LOG)``, ``h(LOG)``? A dict only ever filled (``D.setdefault(k,
    v)`` as a statement) changes no result a hit returns."""
    if scope == "helper":
        return reads_name(owner[0], "nonlocal", owner[1])
    return reads_name(reader if reader is not None else func, "global" if scope == "global" else "nonlocal", name)


def _plain_container(value: Any) -> bool:
    """Is *value* a list, dict, set, deque, bytearray or NumPy array: data
    a call changes in place by writing it, not an object that may fill a
    cache of its own?"""
    if issubclass(type(value), (list, dict, set, bytearray, collections.deque)):
        return True
    t = type(value)
    return t.__name__ == "ndarray" and t.__module__ == "numpy"


class LearnedMutations:
    """Names a call was OBSERVED to mutate, per ``(code object, scope)``.

    Learned once, on the miss that saw it; from then on the closure and
    globals folds stop folding those names, which would otherwise move the
    key on every call.
    """

    def __init__(self) -> None:
        self._by_code: dict[tuple[Any, str], set[str]] = {}
        #: ``code -> what a call of it was seen to change in place`` among
        #: the containers it reads (`PurityChecks.learn_mutating_captures`):
        #: its calls run uncached from then on (`KeyBuilder._rebinds_its_scope`).
        self._moves_read: dict[Any, str] = {}

    def moves_read(self, code: Any) -> str | None:
        """What a call of *code* was seen to change in place that it reads,
        or None."""
        return self._moves_read.get(code) if self._moves_read else None

    def learn_moves_read(self, code: Any, what: str) -> None:
        """Record that a call of *code* changed *what*, a container it
        reads, in place."""
        self._moves_read.setdefault(code, what)

    def of(self, code: Any, scope: str) -> frozenset[str] | set[str]:
        """The names learned for *code* in *scope* ("closure" or "global")."""
        return self._by_code.get((code, scope), frozenset())

    def learn(self, code: Any, scope: str, name: str) -> None:
        """Record that a call of *code* mutated *name* in *scope*."""
        names = self._by_code.setdefault((code, scope), set())
        if name not in names:
            from . import state_memo

            names.add(name)
            state_memo.moved()


#: Exact types whose instances cannot change once built (no subclass: one
#: can carry attributes).
_UNCHANGEABLE_TYPES = (str, int, float, bool, type(None), bytes, complex)


class _Watched:
    """An argument's identity snapshot when the watchers watch it instead:
    the token its key build gave it (`value_watch.tag`), current while they
    prove it unchanged."""

    __slots__ = ("token",)

    def __init__(self, token: Any) -> None:
        self.token = token


def _cannot_change(value: Any) -> bool:
    """Whether *value* can never change in place: an exact immutable
    primitive, or an exact tuple or frozenset of such values."""
    t = type(value)
    if t in _UNCHANGEABLE_TYPES:
        return True
    if t is tuple or t is frozenset:
        try:
            return all(map(_cannot_change, value))
        except RecursionError:
            return False
    return False


class PurityChecks:
    """What a cached function does besides returning its result: the static
    purity findings, the effects and argument mutations a first call is seen to
    make, and results that share state with the caller."""

    def __init__(
        self,
        config: CashConfig,
        registry: FunctionRegistry,
        args: ArgHasher,
        frozen: FrozenResults,
        reads: GlobalReads,
        values: GlobalValues,
        classes: ClassDataFold,
        mutations: LearnedMutations,
        notices: Notices,
    ) -> None:
        self._config = config
        self._registry = registry
        self._args = args
        self._frozen = frozen
        self._reads = reads
        self._values = values
        self._classes = classes
        self._mutations = mutations
        self._notices = notices
        # Functions the STATIC pass already reported on. The runtime effect
        # observer stays quiet for these: it would be a second warning about
        # the same function, and the user has already been told.
        self._static_flagged: set[str] = set()
        #: ``{function: (issues, per_report)}``: the static findings that the
        #: body changes one of its arguments in place, held back from the
        #: first call's warning until its body has run
        #: (`PurityChecks._hold_argument_mutations`).
        self._held_mutations: dict[str, tuple[list, bool]] = {}
        #: Per cached function's code, the module globals a call was seen to
        #: rebind an attribute of to an equal new object: ``{name: globals}``.
        #: The drift guard stops watching a global it learned is moved, and
        #: the value digest of one rebound to an equal object never moves, so
        #: these are snapshotted on every later call (`watched_identities`).
        self._identity_written: dict[Any, dict[str, dict]] = {}
        #: The parameters reading a function's source found its body
        #: changing in place (`_hold_argument_mutations`), kept after the
        #: findings are said or dropped (`reads_as_changing`).
        self._changed_in_source: dict[str, frozenset[str]] = {}

    def warn_shared_result(self, func, func_name: str, result, args, kwargs, held: bool | None = None) -> str | None:
        """Say so when the result shares state with something the caller holds.

        A hit hands back a value rebuilt from the stored bytes, so what the
        computing run shares, a later run does not: ``return base[lo:hi]``
        stops sharing memory with ``base``, ``return Wrapper(rows)`` stops
        holding the caller's list, and ``return CONFIG`` stops carrying the
        caller's writes back to the module (correct on the computing run,
        silently different on every later one).

        Cash cannot tell whether the caller relies on that sharing, so this
        names what will differ rather than refusing to cache; ``assume_safe``
        waives it. Detection is cheap and evidence-only (`_shared_with`): the
        result being, holding or sharing memory with an argument, a module
        global, or an object the function reaches by name. The words are
        returned for the entry to keep, so a hit in another process says
        them too. Every store is looked at (the walks are capped), so each
        entry carries the words of what it shares, or none; the warning is
        said once per function. *held*: whether anything but the call held
        the result as the body returned it (`call_state.result_held`), None
        when that is not known.
        """
        if self._registry.purity_mode(func_name) == "silent":
            return None
        try:
            shared = self._shared_with(result, args, kwargs, func, held)
        except Exception:  # noqa: BLE001 - a diagnostic must never break a call
            return None
        if shared is None:
            return None
        what, name, keeper = shared
        said = f"the result {what} '{name}', which {keeper} still holds"
        self.warn_shared_on_hit(func_name, said)
        return said

    def shared_outside(self, value, func, args, kwargs) -> str | None:
        """What *value*, an object a call bound as an attribute, is, holds or
        shares memory with that the caller or a module still holds, in the
        words of `warn_shared_result` (``holds the argument 'X', which the
        caller still holds``), or None. Never warns: a hit cannot replay such
        a value, so the call keeps its refusal."""
        try:
            shared = self._shared_with(value, args, kwargs, func)
        except Exception:  # noqa: BLE001 - not looked at: taken as shared
            return "could not be checked for what it shares"
        if shared is None:
            return None
        what, name, keeper = shared
        return f"{what} '{name}', which {keeper} still holds"

    def held_outside(self, obj, func, reads=()) -> str | None:
        """What outside the call's arguments also holds *obj*, an object
        the call bound attributes on, as the words say it (``the module
        global 'REG'``), or None: an object the function names (a global, a
        closure variable, a default, an attribute of a class or module of
        the user's, `_outside_objects`) or that the code the call ran read
        (*reads*, ``(what, value)`` of `argument_sharing.read_values`), being
        or holding it within a few levels. The body may have reached it that
        way (``REG.e.x = 1`` with ``REG.e`` the argument), and a hit, which
        binds on the argument handed in, would then bind on the wrong
        object."""
        targets = {id(obj): obj}
        try:
            for what, name, _keeper, value in _outside_objects(func):
                if value is obj or _found_in(value, targets, SHARED_RESULT_DEPTH + 1) is not None:
                    return f"{what} '{_label(name)}'"
            for what, value in reads:
                if value is obj or _found_in(value, targets, SHARED_RESULT_DEPTH + 1) is not None:
                    return what
        except Exception:  # noqa: BLE001 - not looked at: taken as held
            return "something cash could not look into"
        return None

    def warn_shared_on_hit(self, func_name: str, said: str) -> None:
        """The warning for a result found shared (`warn_shared_result`), said
        again by the first hit of a process that never ran the call: there
        the hit is the first value the caller gets, already separate."""
        if self._registry.purity_mode(func_name) == "silent":
            return
        self._notices.warn_once(
            CashImpurityWarning,
            func_name,
            "shared-result",
            f"@cash.cache on {func_name}: {said}. A cache HIT hands back a value rebuilt from "
            f"the stored bytes, so from the next run on they are separate "
            f"objects: writes through one will not be seen in the other.",
            code="CACHE-RESULT-SHARED",
            fix=(
                "return something of its own (`.copy()`, `dict(...)`, "
                "`list(...)`) if the caller reads it independently; pass "
                "assume_safe=True once you have checked that nothing relies "
                "on the sharing."
            ),
        )

    def _shared_with(self, result, args, kwargs, func, held: bool | None = None) -> tuple[str, str, str] | None:
        """``(what, name, keeper)`` for the first sharing found in *result*,
        or None. *keeper* is who still holds the shared object. *held*:
        whether something outside the call held *result* itself when the
        body returned it (None: not known, taken as held)."""
        if type(result) in _ATOMS:
            # A number, a text, None: nothing can be written through it and
            # it holds nothing, so no part of it is shared in a way a copy
            # would not be. Every search below ends the same, after
            # binding the arguments and reading the function's globals.
            return None
        supplied = _supplied(func, args, kwargs)
        found = self._shared_by_name(result, supplied, func)
        if found is not None:
            return found
        # Last: an object found above (the argument itself, a global) is
        # named as that, and a result that comes back as itself was let
        # through there.
        return _shared_argument_item(result, supplied, held)

    def _shared_by_name(self, result, supplied, func) -> tuple[str, str, str] | None:
        """`_shared_with` for what has a name: an argument, an attribute
        of one, and what the function reaches by name."""
        caller = "the caller"

        held_arrays: list | None = None
        attributes: dict[int, tuple[str, Any]] = {}
        for name, value in supplied:
            if not is_mutable(value):
                # Nothing can be written through it, so nothing can differ.
                continue
            if value is result:
                return "is the argument", name, caller
            if _found_in(result, {id(value): value}, SHARED_RESULT_DEPTH) is not None:
                return "holds the argument", name, caller
            if class_name(type(value)) in _BUFFER_TYPES:
                if held_arrays is None:
                    held_arrays = _held_arrays(result)
                if any(shares_memory(array, value) for array in held_arrays):
                    return "shares memory with the argument", name, caller
                exposed, exposed_parts = _exposed_in(held_arrays)
                if exposed and _exposes(value, exposed, exposed_parts):
                    return "shares memory with the argument", name, caller
            for attr, held in _own_attributes(value):
                attributes.setdefault(id(held), (f"{name}.{attr}", held))
        if attributes:
            # An attribute of an argument (``return self.rows``,
            # ``obj.rows``): a run hands back the argument's own object.
            targets = {key: held for key, (_, held) in attributes.items()}
            for _ in range(len(targets)):
                hit = _found_in(result, targets, SHARED_RESULT_DEPTH)
                if hit is None:
                    break
                label, held = attributes[hit]
                if not _quiet(held):
                    return ("is " if held is result else "holds ") + "an attribute of the argument", label, caller
                del targets[hit]
        globals_ = plain_getattr(func, "__globals__", None)
        if isinstance(globals_, dict):
            # A sentinel the body returns is handed back as itself on a hit.
            if sentinel_ref(func, result) is not None:
                return None
            for name, value in list(globals_.items()):
                if value is result and is_mutable(value) and not _unwritable(value):
                    if _comes_back_as_itself(value):
                        return None
                    return "is the module global", name, "the module"
        # An object outside the call the body reaches by name, the result
        # or held INSIDE it (``{'rows': ROWS}``, ``CONFIG["sub"]``,
        # ``ARR[1:4]``): plain Python hands back that object, a hit a copy.
        # Not one a hit puts back as itself (`held_sentinels`). Collected
        # first so the result is walked once whatever the function names;
        # whether one found can be written is settled only for that one.
        outside: dict[int, tuple[str, Any, str, Any]] = {}
        arrays: list[tuple[str, Any, str, Any]] = []
        # What each item or attribute is of: an object a hit hands back as
        # itself hands back what it holds with it (``{"reg": REGISTRY}``).
        named_ids: dict[str, int] = {}
        held_by: dict[int, list[int]] = {}
        for entry in _outside_objects(func):
            value = entry[3]
            if type(value) in _PLAIN_IMMUTABLE:
                continue
            if isinstance(entry[1], str):
                named_ids.setdefault(entry[1], id(value))
            elif entry[1][0] in named_ids:
                held_by.setdefault(named_ids[entry[1][0]], []).append(id(value))
            outside.setdefault(id(value), entry)
            if class_name(type(value)) in _BUFFER_TYPES:
                arrays.append(entry)

        targets = {key: entry[3] for key, entry in outside.items()}
        for attempt in range(len(targets)):
            hit = _found_in(result, targets, SHARED_RESULT_DEPTH)
            if hit is None:
                break
            what, name, keeper, value = outside[hit]
            if not _quiet(value):
                return ("is " if value is result else "holds ") + what, _label(name), keeper
            del targets[hit]
            if not _unwritable(value):
                for inner in held_by.get(hit, ()):
                    targets.pop(inner, None)
            if attempt == 2:
                # A result holding many such objects: settle them all once,
                # by the tests that cost a type check (`_quiet`'s reduce is
                # asked only of an object found in the result).
                targets = {key: value for key, value in targets.items() if not _quiet(value, cheap=True)}
        if not arrays:
            return None
        if held_arrays is None:
            held_arrays = _held_arrays(result)
        if not held_arrays:
            return None
        mine = [array for value in held_arrays for array in _buffers(value)]
        roots = {id(_root(array)) for array in mine}
        held = {id(values) for value in held_arrays for values in _extension_values(value)}
        held |= {id(value) for value in held_arrays if _is_extension_array(value)}
        exposed, exposed_parts = _exposed_in(held_arrays)
        for what, name, keeper, value in arrays:
            if held and any(id(values) in held for values in _extension_values(value)):
                # The very extension array (interval, Arrow-backed): a
                # write through either reaches the other.
                return f"shares memory with {what}", _label(name), keeper
            if exposed and _exposes(value, exposed, exposed_parts):
                # ``DF['c'].array`` / ``.values``: the frame's own array, or
                # one over its memory, copy-on-write or not.
                return f"shares memory with {what}", _label(name), keeper
            theirs = _buffers(value)
            if not any(id(_root(array)) in roots for array in theirs) or _unwritable(value):
                continue
            if any(shares_memory(array, value) for array in held_arrays) and not _read_only(mine + theirs):
                return f"shares memory with {what}", _label(name), keeper
        return None

    def watched_identities(self, func: Callable, watched: dict | None) -> dict[str, tuple]:
        """``{name: (object, its bound members, its module globals, its
        digest)}`` for each watched module
        global (`CAPTURE_WATCH`) that holds an object with attributes or a
        dict, and each one an earlier call rebound an attribute of, taken
        just before the body runs. The members are held, so an id cannot be
        reused while the call runs (`identity_moved`)."""
        own_globals = plain_getattr(func, "__globals__", None)
        sources: dict[str, tuple[Any, str | None]] = {
            name: (g, None) for name, g in self._identity_written.get(plain_getattr(func, "__code__", None), {}).items()
        }
        for name, entry in (watched or {}).items():
            try:
                before, scope, owner = entry[0], entry[1], entry[2]
            except (TypeError, IndexError):
                continue
            if scope == "global":
                sources[name] = (owner if isinstance(owner, dict) else own_globals, before)
            elif scope == "chains" and isinstance(owner, dict):
                sources[name] = (owner, None)
        found: dict[str, tuple] = {}
        for name, (g, before) in sources.items():
            if not isinstance(g, dict) or name not in g:
                continue
            value = g[name]
            members = _bound_members(value)
            if members is None:
                continue
            if before is None:
                try:
                    before = self._values.global_value_digest(value, plain_data_kind(value))
                except Exception:  # noqa: BLE001 - unhashable: its value cannot be compared
                    continue
            found[name] = (value, members, g, before)
        return found

    def rebound_globals(self, func: Callable, identities: dict[str, tuple] | None) -> list[str]:
        """The globals of *identities* (`watched_identities`) whose
        attributes or entries the call bound to an equal new object, by name:
        a change no value digest sees. Each is snapshotted on every later call, as the
        drift guard no longer watches a global it learned the call moves.

        Plain Python leaves ``HELD.last = [n]`` holding a new list; a hit
        leaves the old one, so a call that does this is not stored."""
        found: list[str] = []
        code = plain_getattr(func, "__code__", None)
        for name, snapshot in (identities or {}).items():
            g = snapshot[2]
            if name not in g or not identity_moved(snapshot, g[name]):
                continue
            try:
                same = self._values.global_value_digest(g[name], plain_data_kind(g[name])) == snapshot[3]
            except Exception:  # noqa: BLE001 - unhashable now: the drift guard's to judge
                continue
            if not same:
                continue  # a change of value: the drift guard's (`learn_mutating_captures`)
            found.append(name)
            if code is not None:
                self._identity_written.setdefault(code, {})[name] = g
        return sorted(found)

    def learn_mutating_captures(
        self,
        func: Callable,
        func_name: str,
        watched: dict[str, tuple[str, str]],
        rebound: Collection[str] = (),
        alone: bool = True,
    ) -> bool:
        """Demote any provisional global this call was OBSERVED to mutate.

        A global merely *passed to a call* (`sum(G)`, `model.predict(G)`) might
        be mutated by the callee, but dropping it from the key would serve
        stale values forever. Such names are folded, and confirmed here: hash
        them again once the body has run and compare against the hash the key
        already needed.

        Changed across the call => calling this function is what moves the value,
        so folding it would key the entry on the function's own output and miss
        forever. Stop folding that ONE name; the function keeps caching on
        everything else.

        Two things worth knowing:

        * The entry just written stays valid -- it is keyed on the PRE-call
          state, which is what produced it. The next call keys without this
          name, misses once, and thereafter keys like any watched global.
        * A change *between* calls (`G = [...]` anywhere) is invisible to this
          window by construction, which is correct: that is precisely what
          folding is for, and it needs no detection.
        * A rebinding to an EQUAL new object is a change too: plain Python
          leaves ``HELD.last = [n]`` a new list, a hit leaves the old one.
          *rebound* names the globals `rebound_globals` saw that happen to.
        * A list, dict, set, deque, bytearray or NumPy array the function
          reads (it was folded) that changed in place while the call ran:
          ``add(LOG, x); return len(LOG)``. Plain Python reads the change on
          the next call, which a hit would not make, so from now on its
          calls run uncached (`LearnedMutations.learn_moves_read`,
          `KeyBuilder._rebinds_its_scope`) and this result is not stored
          (`moves_what_it_reads`). Not *alone* (another thread runs, or
          the function is a coroutine), another thread may have made the
          change: the name is not demoted but stays keyed, and the result
          is not stored (STORE-STATE-CHANGED), so a call that moves it
          itself misses every time while a change made elsewhere is keyed
          on the next call. Demoting it served a stale result from the
          call after. Other objects keep the demotion: a library object
          may fill a cache of its own when first used.

        Only runs on a miss -- the body has to execute for there to be anything
        to observe -- so the cost is one hash on the path that just paid for a
        real computation.

        Returns whether a watched value of plain data moved (a global, a
        captured variable, class data): not a random generator or what a
        callable carries, which calling it moves.
        """
        if not watched:
            return False
        code = plain_getattr(func, "__code__", None)
        if code is None:
            return False
        moved = False
        own_globals = plain_getattr(func, "__globals__", None)
        cells = dict(zip(getattr(code, "co_freevars", ()) or (), getattr(func, "__closure__", ()) or ()))
        for name, (before, scope, owner, reader) in watched.items():
            value = None
            try:
                if scope == "closure":
                    cell = cells.get(name)
                    if cell is None:
                        continue
                    after = capture_digest(self._args, cell.cell_contents)
                elif scope == "helper":
                    # A factory helper's capture (`HelperIdentity._captures_of`):
                    # the cell is the helper's, read under its own name.
                    helper, cell_name = owner
                    helper_cells = dict(zip(helper.__code__.co_freevars, helper.__closure__ or ()))
                    if cell_name not in helper_cells:
                        continue
                    after = capture_digest(self._args, helper_cells[cell_name].cell_contents)
                elif scope == "carrier":
                    mapping, key = owner
                    if key not in mapping:
                        continue
                    value = mapping[key]
                    after = self._values.carried_global_hash(value, plain_getattr(func, "__module__", None))
                elif scope == "binding":
                    after = self._values.carried_state_digest(resolve_binding(*owner))
                elif scope == "library":
                    # A library's list or dict read through its module
                    # (`ModuleAttrFold`): keyed by value, as data.
                    mapping, key = owner
                    if key not in mapping:
                        continue
                    after = self._values.data_digest(mapping[key])
                elif scope == "classdata":
                    after = self._classes.class_data_digest(*owner)[0]
                elif scope == "chains":
                    # A global keyed by the attribute chains its readers
                    # read (`GlobalsFold._fold_chains`): the same chains.
                    if name not in owner:
                        continue
                    value = owner[name]
                    after = self._values.chain_digests(value, tuple(before))
                    scope = "global"
                else:
                    # The mapping the BEFORE hash came from -- a helper's
                    # module, when this entry was folded on a helper's behalf.
                    g = owner if isinstance(owner, dict) else own_globals
                    if not isinstance(g, dict) or name not in g:
                        continue
                    value = g[name]
                    after = self._values.global_value_digest(value, plain_data_kind(value))
            except Exception:  # noqa: BLE001 - unhashable NOW; treat as unchanged
                continue
            if after == before and not (scope == "global" and name in rebound):
                continue
            if scope in ("carrier", "global") and rng_carrier_kind(value) is not None:
                # A random generator the body drew from: a hit moves it on
                # to where the body left it (`replay_rng_state`), so its
                # state stays a true input and the next call keys on it.
                continue
            # Plain data the call read moved: by the call itself, or -- with
            # other threads running -- maybe by another thread.
            moved = moved or scope in ("global", "closure", "helper", "classdata")
            if scope in ("carrier", "binding", "instance", "classdata", "library"):
                # What a callable carries, moved by calling it: a library's
                # own state (a generator advanced, a cache filled, a list of
                # a library's the call appends to) or a memo a callable
                # instance keeps in `self`. Not a result input the user
                # rebinds: stop folding it.
                self._mutations.learn(code, "global", name)
                logger.debug("[CORE] %s: stopped keying what %s carries; calling it changes it", func_name, name)
                continue
            # A list, dict, set or array the code reads, changed in place:
            # its calls run uncached (alone), or it stays keyed (beside
            # another thread, which may have changed it); never demoted.
            read_container = (
                scope in ("global", "closure", "helper")
                and self._registry.purity_mode(func_name) != "silent"
                and _reads_it(func, reader, name, scope, owner)
                and _plain_container(self._watched_value(name, scope, owner, value, cells))
            )
            if read_container and not alone:
                continue
            if scope == "helper":
                helper, name = owner
                if not read_container:
                    self._mutations.learn(helper.__code__, "closure", name)
            elif not read_container:
                self._mutations.learn(code, scope, name)
            if scope == "helper":
                where = f"variable '{name}' its helper {getattr(helper, '__qualname__', helper)} captures"
            elif scope == "closure":
                where = f"variable it captures '{name}'"
            else:
                module = owner.get("__name__") if isinstance(owner, dict) else None
                if module in MAIN_MODULE_NAMES and reader is not None:
                    module = resolve_main_module(reader)
                where = f"module global '{module}.{name}'" if module else f"module global '{name}'"
            site = describe_scope_use(reader, name, func)
            if read_container:
                what = f"the {where}{site}"
                self._mutations.learn_moves_read(code, what)
                self._notices.warn_once(
                    CashImpurityWarning,
                    func_name,
                    "scope_inplace",
                    inplace_message(func_name, what),
                    code="IMPURE-SCOPE-MUTATION",
                    fix=SCOPE_WRITE_FIX,
                )
                continue
            self._notices.warn_once(
                CashImpurityWarning,
                func_name,
                name,
                f"@cash.cache on {func_name}: calling it modifies the {where}"
                f"{site}, so '{name}' can no longer be tracked for "
                f"invalidation and a cache hit will not repeat that change.",
                code="IMPURE-SCOPE-MUTATION",
                fix="pass the value in as an argument and return the new one, "
                "instead of reaching out and rewriting it; or, if a cache hit "
                "may skip the change (a bill, a log), put "
                "`# @cash:assume-safe` on the line named, or "
                "`with cash.assume_safe():` around it.",
            )
        return moved

    @staticmethod
    def _watched_value(name: str, scope: str, owner: Any, value: Any, cells: dict) -> Any:
        """The value a watched *name* of *scope* holds now; None when its
        cell is empty."""
        try:
            if scope == "closure":
                cell = cells.get(name)
                return cell.cell_contents if cell is not None else None
            if scope == "helper":
                helper, cell_name = owner
                helper_cells = dict(zip(helper.__code__.co_freevars, helper.__closure__ or ()))
                return helper_cells[cell_name].cell_contents if cell_name in helper_cells else None
        except ValueError:  # an empty cell
            return None
        return value

    def moves_what_it_reads(self, func: Callable) -> str | None:
        """What a call of *func* was seen to change in place that it reads
        (`learn_mutating_captures`), or None."""
        return self._mutations.moves_read(plain_getattr(func, "__code__", None))

    def refuses_identity_coupled(self, func_name: str, result: Any) -> bool:
        """True when *result* must never be stored, because storing it would
        detach a library's global registry from the object the caller holds.

        The statement path (``statement/processor.py``) and call interception
        (``call_unit.py``) have gated on ``identity_coupled_reason`` for a
        while; the decorator did not.  So ``@cash.cache`` on a function
        returning a ``Figure`` hijacked ``plt.gcf()`` -- on the FIRST call,
        during the *store*, because the RAM tier deep-copies and
        ``Figure.__setstate__`` re-registers the copy as pyplot's current
        figure.  The user then draws on their figure while ``plt.savefig()``
        writes the cache's private snapshot.

        Checked here rather than inside ``ResultStore.store`` so the refusal
        lands beside ``cache_if``, BEFORE ``ResultStore.attach_lineage``: a value that is
        not stored must not carry a lineage hash pointing at an entry that was
        never written.

        KNOWN BOUNDARY: called at all four store sites (sync/async x
        non-iterator/single-chunk), which is every site where the value is in
        hand before anything is written.  A *multi*-chunk iterator is not
        covered -- ``ResultStore.stream_and_store`` has already written earlier chunks by the
        time any item could be inspected, so gating there would mean aborting
        mid-write and reclaiming them.  Reaching it needs a generator yielding
        enough Figures to cross ``chunk_max_bytes`` (or a million of them),
        which no reported case comes near.  Widen this if one ever does.
        """

        # ``func_name`` is already in the message prefix, so name the slot
        # rather than repeating the qualified path inside the reason.
        reason = identity_coupled_reason("the returned value", result)
        if reason is None:
            return False
        self._notices.warn_once(
            CashCacheIneffectiveWarning,
            func_name,
            "",
            f"@cash.cache on {func_name}: result not cached. {reason}",
            code="CACHE-IDENTITY-COUPLED",
            fix="split the function: cache the part that computes the numbers, "
            "and draw the figure from them in an uncached function.",
        )
        return True

    def refuses_identity_held(
        self, func: Callable | None, func_name: str, result: Any, call_args: tuple[tuple, dict] | None, seconds: float
    ) -> bool:
        """True when *result* must never be stored because it finds an
        object by its identity: it holds the ``id()`` of an object that the
        result, the call's arguments (*call_args*), or the closure, defaults
        and module globals of *func* hold, as a number or spelled in text
        (``'k' + str(id(x))``, ``f"run-{id(x)}"``, a default ``repr``
        ``<Q object at 0x7f...>``), or a weak reference to an object outside
        it (``STORE-IDENTITY-HELD``). The notebook's detector decides
        (`returned_identity_reason`), as it does for a statement's value
        (``NOTEBOOK-IDENTITY-HELD``).

        A hit in another process would hand back the old process's address
        where a plain run gives the current one, and a hit in this one an
        address whose object may be gone. Not stored, so every call runs.

        When the look cannot finish -- the result is too big to look through
        within *seconds*, holds an object cash does not look inside next to
        such a number, or the detector cannot be imported (the notebook
        package left out) -- the result is stored as before, and
        ``CACHE-IDENTITY-UNCHECKED`` says once that it was not checked."""
        # What holds an object the result may name is put together only if
        # the detector asks: plain data that spells no address is cleared
        # without it, and a copy of the module's globals per miss was a
        # tenth of a quick function's whole miss.
        reason = _identity_reason(result, lambda: _identity_holders(func, call_args), seconds)
        if reason is None:
            return False
        if type(reason) is str:  # not an IdentityHeld, itself a str: the check was not run
            self._warn_identity_unchecked(func_name, reason)
            return False
        if reason.kind == "an id()" and reason.what is None:
            what = (
                f"@cash.cache on {func_name}: the result holds the id() of a live object, as a number "
                "or inside text (str(id(x)), f\"run-{id(x)}\", a default repr '<Q object at 0x...>'). "
                "A cache hit would hand back that old address, where running the function gives the "
                "object's current one, so the result was returned but not cached."
            )
        elif reason.kind == "a weak reference":
            what = (
                f"@cash.cache on {func_name}: the result holds a weak reference to an object outside it, "
                "or an object a weak reference elsewhere finds. A cache hit hands back a copy the "
                "reference does not find, so the result was returned but not cached."
            )
        else:
            # The notebook's words, up to where they say what the notebook
            # does about it: "'the result' holds more objects than cash looks
            # through".
            why = str(reason).split("; it could")[0].split(", so the statement")[0].split(", and the notebook")[0]
            self._warn_identity_unchecked(func_name, why.replace("'the result'", "the result"))
            return False
        self._notices.warn_once(
            CashCacheStoreFailedWarning,
            func_name,
            "identity_held",
            what,
            code="STORE-IDENTITY-HELD",
            fix="return the object itself, or a name or key of your own for it, rather than its id() "
            "or its default repr; if the id is the point, do not cache the function.",
        )
        return True

    def _warn_identity_unchecked(self, func_name: str, why: str) -> None:
        """Say once that *func_name*'s result was stored without knowing
        whether it holds a live object's ``id()`` (*why*)."""
        self._notices.warn_once(
            CashWarning,
            func_name,
            "identity_unchecked",
            f"@cash.cache on {func_name}: the result was stored without being checked for the id() of a "
            f"live object or a weak reference ({why}). If it holds one, a cache hit hands back the old "
            "address where running the function gives the current one.",
            code="CACHE-IDENTITY-UNCHECKED",
            fix="nothing, if the result holds no id() or default repr of an object; otherwise return a "
            "name or key of your own for the object, or do not cache the function.",
        )

    def _checked_arguments(self, func_name: str, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        """The arguments the in-place-change check looks at, canonicalised
        (`ArgHasher.normalize_call_args`): every one, except the parameters
        left out with ``ignore=`` or ``cash.Ignore[T]``.

        Ignoring a parameter is the user's statement that it does not matter
        to the call, as ``assume_safe=True`` is for an effect: hashing a
        200 MB scratch buffer twice on every miss to check it was the cost
        ``ignore=`` was meant to remove. ``key=`` still has every argument
        checked: it says how to tell calls apart, not that an argument does
        not matter.
        """
        cf = self._registry.cached.get(func_name)
        arg_key = getattr(cf, "arg_key", None)
        if arg_key is None or arg_key.key_fn is not None:
            return self._args.normalize_call_args(func_name, args, kwargs)
        normalized = self._args.normalize_call_args(func_name, args, kwargs, signature=cf.signature)
        return keyed_arguments(arg_key, cf.signature, func_name, args, kwargs, normalized)

    def named_checked_arguments(self, func_name: str, args: tuple, kwargs: dict) -> dict[str, Any]:
        """``{name: value}`` of `PurityChecks._checked_arguments`, named as
        the in-place-change check names them (``*args[i]`` or the parameter)."""
        canon_args, canon_kwargs = self._checked_arguments(func_name, args, kwargs)
        return {**{f"*args[{i}]": v for i, v in enumerate(canon_args)}, **canon_kwargs}

    def checked_arguments_hash(self, func_name: str, args: tuple, kwargs: dict) -> str | None:
        """The hash the in-place-change check compares across the body: that
        of `PurityChecks._checked_arguments`, made as the key makes it
        (`ArgHasher.serialize_args`, or `ArgHasher.hash_payload` of what
        ``ignore=`` leaves), so that with ``ignore=`` the key's own argument
        hash is the one taken before the body. Raises what hashing raised."""
        cf = self._registry.cached.get(func_name)
        arg_key = getattr(cf, "arg_key", None)
        if arg_key is None or arg_key.key_fn is not None:
            return self._args.serialize_args(func_name, args, kwargs)
        return self._args.hash_call_payload(*self._checked_arguments(func_name, args, kwargs))

    def argument_snapshot(
        self, func_name: str, args: tuple, kwargs: dict, content: ContentKeyed | None = None
    ) -> dict[str, str] | None:
        """``{parameter: hash}`` of the arguments that CAN change, before the body.

        An int, a str, a tuple of them: rebinding one inside the body (``n -=
        1``) is invisible to the caller, so they are left out, and most calls
        snapshot nothing. What remains lets `PurityChecks.check_argument_mutation` name the
        argument that moved. The only one that can change is named by
        elimination, at no cost. None when naming more than one has been
        retired as too costly for this function (the check itself still
        runs), or nothing could be hashed.
        """
        cf = self._registry.cached.get(func_name)
        if cf is None:
            return None
        started = _perf_counter()
        try:
            canon_args, canon_kwargs = self._checked_arguments(func_name, args, kwargs)
        except Exception:  # noqa: BLE001 - best effort, like the check itself
            return None
        named = [(f"*args[{i}]", v) for i, v in enumerate(canon_args)] + list(canon_kwargs.items())
        snapshot: dict[str, str] = {}
        immutable = IMMUTABLE_VALUE_TYPES
        candidates = [
            (name, value)
            for name, value in named
            if not (is_immutable_capture(value) or (not issubclass(type(value), type) and isinstance(value, immutable)))
        ]
        if len(candidates) == 1:
            # The only argument that can change is the one that did: named by
            # elimination, with no hash of its own, so no budget retires it.
            # Retired by a slow key, it was "an argument", and a call that
            # changes its one argument was never stored with the state it
            # left it in: one key build of a small frame past the budget (a
            # collection of a big heap, a loaded machine) decided that for
            # every later call of the function.
            return {candidates[0][0]: ""}
        if cf.argument_naming_retired:
            return None
        # The key was hashed a moment ago, on this thread: if that already cost
        # more than naming may, naming is retired before it pays -- a miss on
        # two million rows hashed them three times, once for the key, once
        # here and once after the body. Read from what
        # `ArgHasher.note_arg_cost` kept: it has already taken `ARG_COST.last`.
        cost = cf.arg_cost
        if cost is not None and cost[2] > MUTATION_CHECK_BUDGET_S:
            cf.argument_naming_retired = True
            return None
        for name, value in candidates:
            try:
                # Before the body, *content* holds what the key just read.
                snapshot[name] = self._args.argument_digest(value, content)
            except Exception:  # noqa: BLE001 - unhashable: the whole-args check still runs
                continue
        if _perf_counter() - started > MUTATION_CHECK_BUDGET_S:
            cf.argument_naming_retired = True
        return snapshot

    def held_generators(self, func_name: str, args: tuple, kwargs: dict) -> list:
        """The random generators held as attributes by arguments whose key is
        not their content -- a ``__cash_key__`` or a registered hasher -- each
        with its state before the body (`capture_argument_carrier_states`).

        ``Sim(seed).run()`` keyed by ``__cash_key__`` returning the seed draws
        from ``self.rng``: the key does not move with the generator, and the
        in-place-change check hashes ``self`` by that same key, so the first
        draw was stored and served for every later call.
        """
        try:
            canon_args, canon_kwargs = self._checked_arguments(func_name, args, kwargs)
        except Exception:  # noqa: BLE001 - best effort, like the check itself
            canon_args, canon_kwargs = args, kwargs
        named = [(f"*args[{i}]", v) for i, v in enumerate(canon_args)] + list(canon_kwargs.items())
        held: list[tuple[str, Any]] = []
        for name, value in named:
            attrs = plain_getattr(value, "__dict__", None)
            if not isinstance(attrs, dict) or not attrs:
                continue
            if cash_key_method_of_type(type(value)) is None and not self._args.keys_by_registration_only(value):
                continue
            held.extend((f"{name}.{attr}", v) for attr, v in attrs.items() if rng_carrier_kind(v) is not None)
        return capture_argument_carrier_states(held) if held else []

    def argument_identities(
        self, func_name: str, args: tuple, kwargs: dict, keyed: dict | None = None
    ) -> tuple[dict[str, tuple[Any, list]], bool]:
        """``({parameter: (value, identity snapshot)}, covers_all)`` for the
        plain lists and tuples a call receives, before the body runs.

        The hash snapshot below is retired for a big argument and never covers
        a frozen one, which is exactly where ``rows.sort()`` on a million
        parsed rows, or a field rewritten in every row of a frozen result, got
        stored. Identities cost a fraction of a hash, so they are
        taken whatever the size (`_plain_data.identity_snapshot`).

        *covers_all* is True when every argument the check looks at is either
        such a list or tuple or a value that cannot change at all
        (`_cannot_change`). A plain list's leaves cannot change in place, so
        when no identity at any level moved, nothing in it did, and
        `PurityChecks.check_argument_mutation` needs no hash after the body:
        on a list of ten million ints that hash was a second of a 3.5 s miss.
        A list of records, which has no identity snapshot, counts as covered
        while the watchers prove it unchanged since its key was built (its
        `value_watch.tag` token); the hash runs when they saw any write.

        Both stand for the content the key was built from only when nothing
        changed it in between, and another thread can, between the key build
        and here. *keyed* is what the key build saw (`arg_hashing.KEYED_PARTS`):
        a list of plain values counts with the snapshot taken before its key
        walk, so a write since shows as a moved identity, whichever threads
        are alive now; a list of records with the token taken there, while
        the watchers still give it. Any other is hashed again after the body.
        """
        try:
            canon_args, canon_kwargs = self._checked_arguments(func_name, args, kwargs)
        except Exception:  # noqa: BLE001 - best effort, like the check itself
            return {}, False
        found: dict[str, tuple[Any, list]] = {}
        covers_all = True
        named = [(f"*args[{i}]", v) for i, v in enumerate(canon_args)] + list(canon_kwargs.items())
        for name, value in named:
            if type(value) is list or type(value) is tuple:
                held = keyed.get(id(value)) if keyed else None
                if held is not None and held[0] is not value:
                    held = None
                taken_before = held is not None and held[1] == value_watch.KIND_PLAIN_KEY and held[3] is not None
                if taken_before and type(held[3]) is WatchedSince:
                    # Taken now, it is the content the key holds when the
                    # watchers saw no write since the arm before the walk.
                    snapshot = _plain_data.identity_snapshot(value)
                    taken_before = (
                        snapshot is not None
                        and value_watch.gen(value) == held[3].gen
                        and value_watch.peek(value, value_watch.KIND_PLAIN_KEY) == held[2]
                    )
                else:
                    snapshot = held[3] if taken_before else _plain_data.identity_snapshot(value)
                if snapshot is None:
                    if (
                        held is None
                        or held[1] != value_watch.KIND_WALKED
                        or value_watch.peek(value, value_watch.KIND_WALKED) != held[2]
                    ):
                        covers_all = False
                    else:
                        found[name] = (value, _Watched(held[2]))
                elif any(level is not None for level in snapshot):
                    found[name] = (value, snapshot)
                    if not taken_before:
                        covers_all = False
            elif not _cannot_change(value):
                covers_all = False
        return found, covers_all

    def check_argument_mutation(
        self,
        func_name: str,
        args: tuple,
        kwargs: dict,
        args_hash: str | None,
        observer: EffectObserver | None,
        explained: list[str] | None = None,
    ) -> None:
        """Did the body change the arguments it was handed?

        *explained* names the arguments whose attributes the body bound or
        deleted, when that is all it changed in them (put back, the
        arguments hash as the key's: `attribute_replay.AttrVerdict`): they
        are the arguments it changed, and nothing is hashed again.

        The static analyzer sees `rows.append(x)` written in the function, but
        not `vendor.normalize(rows)` sorting the list inside a library it does
        not walk into. Such a mutation usually leaves an observable change in
        the arguments, so the cheapest way to find it is to look.

        The argument hash is already computed to build the cache key, so this
        re-runs exactly that and compares. `ArgHasher.serialize_args` canonicalises
        (kwargs order included) and is deterministic on unchanged input, which
        is what makes a difference mean *mutation* rather than noise.

        Runs on every miss, whatever the arguments' size: one more hash of
        them after the body. An argument that cannot be hashed again cannot
        be shown unchanged, so the result is not stored. A parameter left
        out with ``ignore=`` is not looked at (`PurityChecks._checked_arguments`).
        """
        if observer is None:
            return
        moved = moved_carriers(observer.held_generators) if observer.held_generators else []
        if moved:
            names = [where[1] for where, _pre, _post in moved]
            observer.mutated_args = names
            observer.record(
                "argument mutation",
                f"the call drew from the random generator {', '.join(repr(n) for n in names)}, which the "
                f"argument's __cash_key__ or registered hasher leaves out of the key -- the result was not "
                f"stored, so this call runs every time",
            )
            return
        if args_hash is None:
            return
        identities = observer.arg_identities
        watched_moved = False
        if identities:
            moved = []
            for name, (value, snapshot) in identities.items():
                if type(snapshot) is _Watched:
                    # The watchers saw a write, which may have put back what
                    # was there: the hash below tells.
                    watched_moved = (
                        watched_moved or value_watch.peek(value, value_watch.KIND_WALKED) is not snapshot.token
                    )
                elif _plain_data.identity_changed(value, snapshot):
                    moved.append(name)
            if moved:
                for name in moved:
                    self._frozen.forget_container(identities[name][0])
                if not observer.arg_identities_cover_all or watched_moved:
                    # The identities speak for the plain lists alone: what
                    # else changed is named as the hash names it, and an
                    # argument it cannot name stands as "an argument", so a
                    # hit never writes back only part of what the call did.
                    others = self._mutated_argument_names(func_name, args, kwargs, observer)
                    moved = list(dict.fromkeys([*moved, *others]))
                    if self._unnamed_may_change(func_name, args, kwargs, identities, observer.arg_snapshot):
                        moved.append("an argument")
                observer.mutated_args = moved
                observer.record(
                    "argument mutation",
                    f"the call changed {', '.join(repr(n) for n in moved)} in place -- "
                    f"the result was not stored, so this call runs every time",
                )
                return
        if observer.arg_identities_cover_all and not watched_moved:
            # Every argument is plain data whose identities did not move, a
            # list the watchers prove unchanged since its key was built, or
            # a value that cannot change at all: nothing in them changed.
            return
        if explained:
            observer.mutated_args = list(explained)
            observer.record(
                "argument mutation",
                f"the call changed {', '.join(repr(n) for n in explained)} in place -- "
                f"the result was not stored, so this call runs every time",
            )
            return
        try:
            after = self.checked_arguments_hash(func_name, args, kwargs)
        except Exception:
            # Hashed for the key, not after the body: nothing says the body
            # left them as they were, and a hit would skip whatever it did.
            logger.debug("[PURITY] %s: arguments could not be hashed again", func_name, exc_info=True)
            observer.mutated_args = ["an argument"]
            observer.record(
                "argument mutation",
                "its arguments could not be hashed again after the call, so cash cannot tell "
                "whether it changed them -- the result was not stored, so this call runs every time",
            )
            return
        if after is None or after == args_hash:
            return
        names = self._mutated_argument_names(func_name, args, kwargs, observer)
        observer.mutated_args = names or ["an argument"]
        shown = ", ".join(repr(n) for n in names) if names else "an argument"
        observer.record(
            "argument mutation",
            f"the call changed {shown} in place -- the result was not stored, so this call runs every time",
        )

    def bound_state(self, func: Callable) -> list[tuple[str, Any, Any]]:
        """``[(name, value, state)]`` of what *func* binds into every call
        (`closure_fold.bound_values`), before the body: the instance of
        ``cash.cache(est.fit)``, the class of a classmethod, a partial's
        arguments. None of them is an argument of the call, so the
        in-place-change check over the arguments never looked at them, and
        ``est.fit`` setting ``self.result_`` was stored; a second estimator
        got the hit and no ``result_``."""
        return [(name, value, self._bound_digest(value)) for name, value in bound_values(func)]

    def bound_by_content(self, func: Callable) -> list[tuple[str, Any]]:
        """``[(name, instance)]`` of the instances *func* is bound to that
        its key holds by all they hold (`ClosureFold.fold_bound_self` hashes
        them as an argument is hashed): no ``__cash_key__``, registered
        hasher or lineage tag stands for one, nor for anything in it. A
        notebook statement's tag counts as its content, as for an argument
        (`ContentKeyed.holds`): the check across the body hashes it by
        content (`_bound_digest`)."""
        found = []
        for name, value in bound_values(func):
            if name != "self" or isinstance(value, type):
                continue
            if cash_key_method_of_type(type(value)) is not None or self._args.keys_by_registration_only(value):
                continue
            if own_tag(value) is not None and not (
                own_tag(value, "_cash_lineage_src") == LINEAGE_SRC_STATEMENT and tags_trusted()
            ):
                continue
            # Hashed by this call's key build already, which noted whether a
            # hook stood for anything in it (`ClosureFold._bound_self_hash`).
            hooked = kept_value_part(BOUND_SELF_HOOKED, value)
            if hooked is None:
                content = ContentKeyed()
                content.armed = True
                token = CONTENT_KEYED.set(content)
                try:
                    self._args.hash_payload((value,), {})
                except Exception:  # noqa: BLE001 - not hashed: not held by its content
                    continue
                finally:
                    CONTENT_KEYED.reset(token)
                hooked = content.hooked
            if not hooked:
                found.append((name, value))
        return found

    def bound_moved(self, observer: EffectObserver | None) -> bool:
        """Whether what the callable binds hashes otherwise than before the
        body (`bound_state`)."""
        if observer is None or not observer.bound_before:
            return False
        return any(before is None or self._bound_digest(value) != before for _, value, before in observer.bound_before)

    def _bound_digest(self, value: Any) -> Any:
        """What `PurityChecks.bound_state` compares across the body: the
        value's hash as an argument's is taken, or for a class, its
        attributes (a class hashes by name, which does not move when a
        classmethod sets ``cls.x``). An instance that cannot be hashed is
        compared by the identities of its attributes, which an assignment
        moves. None when nothing can be taken. Hashed by content, never by a
        notebook statement's tag, which the body's changes do not move
        (`content_only`)."""
        if isinstance(value, type):
            parts = []
            for attr, held in sorted(vars(value).items()):
                if attr in ("__dict__", "__weakref__", "__doc__") or is_routine(held) or isinstance(held, _DESCRIPTORS):
                    parts.append((attr, id(held)))
                    continue
                try:
                    parts.append((attr, self._args.hash_payload((held,), {})))
                except Exception:  # noqa: BLE001 - its identity still shows a rebinding
                    parts.append((attr, id(held)))
            return tuple(parts)
        try:
            with content_only():
                return self._args.hash_payload((value,), {})
        except Exception:  # noqa: BLE001 - fall back to the attributes' identities
            pass
        attrs = plain_getattr(value, "__dict__", None)
        held = dict(attrs) if isinstance(attrs, dict) else {}
        for klass in mro_of(type(value)):
            for slot in plain_getattr(klass, "__slots__", ()) or ():
                if isinstance(slot, str) and slot not in ("__dict__", "__weakref__"):
                    held.setdefault(slot, getattr(value, slot, None))
        if not held and not isinstance(attrs, dict):
            return None
        return ("ids", tuple(sorted((k, id(v)) for k, v in held.items())))

    def check_bound_mutation(self, func_name: str, observer: EffectObserver | None) -> None:
        """Did the body change what the callable binds (`bound_state`)?
        Named among the arguments the call changed in place: a hit would not
        make the change, so the result is not stored, as for an argument.
        Never written back by a hit: ``self`` is no argument a hit is handed."""
        if observer is None or not observer.bound_before:
            return
        moved = []
        for name, value, before in observer.bound_before:
            if before is None or self._bound_digest(value) != before:
                moved.append(name)
        if not moved:
            return
        observer.mutated_args = list(dict.fromkeys([*(observer.mutated_args or ()), *moved]))
        observer.record(
            "argument mutation",
            f"the call changed {', '.join(repr(n) for n in moved)}, which the cached callable is bound to, in "
            f"place -- the result was not stored, so this call runs every time",
        )

    def _unnamed_may_change(
        self, func_name: str, args: tuple, kwargs: dict, identities: dict, snapshot: dict | None
    ) -> bool:
        """Whether an argument besides the plain lists in *identities* may
        have changed with nothing to say so: one that can change, with no
        hash of its own taken before the body (*snapshot*,
        `argument_snapshot`)."""
        try:
            canon_args, canon_kwargs = self._checked_arguments(func_name, args, kwargs)
        except Exception:  # noqa: BLE001 - unbindable: assume the worst
            return True
        named = [(f"*args[{i}]", v) for i, v in enumerate(canon_args)] + list(canon_kwargs.items())
        hashed = {name for name, digest in (snapshot or {}).items() if digest}
        return any(name not in identities and name not in hashed and not _cannot_change(value) for name, value in named)

    def _mutated_argument_names(self, func_name: str, args: tuple, kwargs: dict, observer: EffectObserver) -> list[str]:
        """The parameters whose value moved across the call, by name."""
        before = observer.arg_snapshot
        if not before:
            return []
        if len(before) == 1:
            return list(before)
        now = self.argument_snapshot(func_name, args, kwargs) or {}
        return [name for name, digest in before.items() if now.get(name) != digest]

    def make_effect_observer(self) -> EffectObserver:
        """An :class:`EffectObserver` scoped to this instance's cache dir.

        Excluding the cache directory is load-bearing: cash writes the entry
        it is computing, and without the exclusion every cached function would
        be observed writing a file and every one of them would warn.
        """

        cache_dir = getattr(self._config, "cache_dir", None)
        return EffectObserver(exclude_under=cache_dir)

    def report_observed_effects(self, func_name: str, observer: EffectObserver | None) -> None:
        """Warn once when the first call did something a hit will not do.

        Silent when:

        * ``assume_safe=True`` -- the user audited this function and said so;
          ``# @cash:assume-safe`` on a line that led to an effect waives that
          effect alone, and an effect performed while a ``with
          cash.assume_safe():`` block is open is waived too (see
          ``EffectObserver.record_effect``).
        * the static findings already name that KIND of effect -- a write the
          analyzer listed is not news when the observer sees it too. Only the
          kinds they cover are dropped, so a static finding about a log line
          does not hide a network read in the same function.
        * nothing was observed -- which is *not* proof of purity. Only the
          path this call took was watched, so an effect behind a branch that
          did not run is unobserved. That is why this supplements the static
          pass rather than replacing it.
        """
        deferred_seen = False
        if func_name in self._held_mutations and observer is not None:
            written = [d for k, d in observer.effects if k == WRITTEN_BACK] + observer.replayed_args
            deferred = observer.stored_from_next
            changed = [name for name in observer.mutated_args or () if name not in deferred]
            changed += [name for name in observer.unwritable_args if name not in changed]
            self.surface_held_mutations(func_name, written, changed, observer.unreplayable)
            # Reading the source saw the change this call was the first to
            # make, and the next such call is stored: the line saying so
            # once it is (`_report_written_back`) is all there is to say.
            still = self._held_mutations.get(func_name, ((), False))[0]
            seen = {m.group(1) for m in (_MUTATED_PARAMETER.search(getattr(i, "description", "")) for i in still) if m}
            deferred_seen = bool(deferred) and set(deferred) <= seen
        if observer is None or not observer.effects:
            return
        if self._registry.purity_mode(func_name) == "silent":
            return
        covered: set[str] = set()
        if func_name in self._static_flagged:
            covered = static_effect_kinds(self._registry.purity_reports.get(func_name))
        if deferred_seen:
            covered.add("argument mutation")
        effects = [(kind, detail) for kind, detail in observer.effects if kind not in covered]
        written = [detail for kind, detail in effects if kind == WRITTEN_BACK]
        if written:
            effects = [(kind, detail) for kind, detail in effects if kind != WRITTEN_BACK]
            self._report_written_back(func_name, written)
        network = [detail for kind, detail in effects if kind == _NETWORK_LABEL]
        if network:
            effects = [(kind, detail) for kind, detail in effects if kind != _NETWORK_LABEL]
            self._report_observed_network(func_name, network)
        if not effects:
            return
        lines = list(dict.fromkeys(f"{kind}: {detail}" for kind, detail in effects))
        summary = "\n".join(f"  {line}" for line in lines)
        self._notices.warn_once(
            CashImpurityWarning,
            func_name,
            "observed_effect",
            f"@cash.cache on {func_name}: the first call had effects that "
            f"static analysis did not see -- they happen inside library code "
            f"cash does not walk into. Every cache HIT from here on returns "
            f"the stored value WITHOUT repeating them.\n{summary}",
            code="IMPURE-OBSERVED-EFFECTS",
            fix="split the function if an effect is part of the result -- an "
            "'argument mutation' line means an object the CALLER still "
            "holds stops being changed. If it is incidental, put "
            "`# @cash:assume-safe` on the line named (any line of yours on "
            "the way to it counts) or run it inside `with "
            "cash.assume_safe():`; @cash.cache(assume_safe=True) waives "
            "the whole function instead, including effects added later.",
            short=f"@cash.cache on {func_name}: the first call had effects static analysis did not see, "
            f"which a cache hit will not repeat: {list_gist(lines, 'effect')}",
        )

    def _hold_argument_mutations(self, func_name: str, issues: list, per_report: bool) -> list:
        """*issues* without the findings that the function's own body changes
        one of its arguments in place, which are held back
        (`_held_mutations`) and returned to once
        the first call's body has run (`surface_held_mutations`).

        Whether such a call runs every time depends on the argument handed
        in: a hit writes the state an array, a frame or a plain container
        was left in back into it (`CallRunner.arguments_left`). Said before
        the body ran, "a call that makes it is not stored and runs every
        time" was wrong for exactly those, beside the line that says the
        hit writes the state back."""
        cf = self._registry.cached.get(func_name)
        own = {func_name, getattr(getattr(cf, "func", None), "__qualname__", None)}
        held = [
            issue
            for issue in issues
            if getattr(issue, "where", None) in own
            and _MUTATED_PARAMETER.search(getattr(issue, "description", "")) is not None
        ]
        if not held:
            return issues
        self._held_mutations[func_name] = (held, per_report)
        self._changed_in_source[func_name] = frozenset(
            found.group(1)
            for found in (_MUTATED_PARAMETER.search(getattr(issue, "description", "")) for issue in held)
            if found is not None
        )
        return [issue for issue in issues if not any(issue is h for h in held)]

    def reads_as_changing(self, func_name: str, parameter: str) -> bool:
        """Whether reading *func_name*'s source found its body changing
        *parameter* in place."""
        return parameter in self._changed_in_source.get(func_name, ())

    def holds_mutations(self, func_name: str) -> bool:
        """Whether findings on *func_name*'s arguments are held back
        (`_hold_argument_mutations`)."""
        return func_name in self._held_mutations

    def surface_held_mutations(
        self,
        func_name: str,
        written: list[str] | None = None,
        changed: list[str] | None = None,
        unreplayable: str | None = None,
    ) -> None:
        """Warn about the held-back findings (`_hold_argument_mutations`) on
        an argument the call just made changed in place (*changed*, every
        finding when None: a call with nothing watched) and did not leave
        in a state its entry stores and a hit writes back (*written*); those
        are said by the one line of `_report_written_back` and are dropped.
        A finding on an argument the call left alone stays held: an
        ``if flag: a.sort()`` that did not sort has shown nothing yet, and
        warning that the call runs every time would be wrong once a later
        call sorts and is stored. *unreplayable* is why a hit cannot replay
        the attributes the call bound (`attribute_replay.AttrVerdict.why`),
        said under the findings: the line that blocked it may not be one
        of them."""
        found = self._held_mutations.get(func_name)
        if found is None:
            return
        held, per_report = found
        written = written or []
        unnamed = changed is None or any(name not in self._parameter_names(func_name) for name in changed)
        rest, kept = [], []
        for issue in held:
            match = _MUTATED_PARAMETER.search(getattr(issue, "description", ""))
            name = match.group(1) if match is not None else None
            if name is not None and name in written:
                continue
            if unnamed or name is None or name in changed:
                rest.append(issue)
            else:
                kept.append(issue)
        if kept:
            self._held_mutations[func_name] = (kept, per_report)
        else:
            self._held_mutations.pop(func_name, None)
        if not rest or self._registry.purity_mode(func_name) == "silent":
            return
        self._static_flagged.add(func_name)
        summary = format_issues_summary(rest)
        if unreplayable:
            summary += f"\n  a hit cannot replay the attributes the call bound: {unreplayable}"
        self._warn_side_effects(func_name, summary, per_report, slot="purity-arguments")

    def _parameter_names(self, func_name: str) -> set[str]:
        """The parameters of *func_name* by name; empty when unreadable."""
        cf = self._registry.cached.get(func_name)
        try:
            return set(signature_of(cf.func).parameters)
        except Exception:  # noqa: BLE001 - no signature: no name is known
            return set()

    def _report_written_back(self, func_name: str, names: list[str]) -> None:
        """The call changed arguments in place that its entry stores the
        state of, and a hit writes back (`CallRunner.arguments_left`): what
        a hit does, said once, in place of a hazard it no longer is."""
        shown = list(dict.fromkeys(repr(name) for name in names))
        changed = shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]
        them = shown[0] if len(shown) == 1 else "them"
        self._notices.warn_once(
            CashImpurityWarning,
            func_name,
            "argument_written_back",
            f"{func_name.rpartition('.')[2]} changed {changed} in place; cash stores the state it leaves {them} in, "
            f"and a hit writes it back.",
            # Its own code: under the one that also says "this call is never
            # stored", a later function's refusal would be shortened to
            # "Same fix as for f", and this note has no fix.
            code="CACHE-ARG-WRITTEN-BACK",
            fix="",
        )

    def _report_observed_network(self, func_name: str, connections: list[str]) -> None:
        """A connection the static pass did not name: a network read.

        ``requests.Session().get``, ``from requests import get``, a client
        library -- the analyzer names only module-qualified calls, so these
        were seen only as a connection and filed as an effect a hit does not
        repeat. The hazard is the one KEY-NETWORK-READ names -- the answer is
        an input the key cannot see -- and so is the fix: ``ttl=`` silences
        it, and ``strict=True`` raises unless one is set. (A remote file a
        reader opened by URL is tracked and does not get here: its fetch is
        not observed, see ``reader_patches``.)
        """
        cf = self._registry.cached.get(func_name)
        if self._registry.effective_ttl(func_name, cf.ttl if cf is not None else None) is not None:
            return
        summary = "\n".join(dict.fromkeys(f"  {detail}" for detail in connections))
        if self._registry.purity_mode(func_name) == "strict":
            raise CashImpureFunctionError(
                f"@cash.cache(strict=True) on {func_name}: the first call "
                f"connected to a server, so its result depends on an answer "
                f"the cache key cannot see. Set ttl= to say how old a served "
                f"answer may be, or put `# @cash:assume-safe` on the line of "
                f"yours that led to it (or `with cash.assume_safe():` around "
                f"it).\n{summary}"
            )
        self._notices.warn_once(
            CashImpurityWarning,
            func_name,
            "observed_network_read",
            f"@cash.cache on {func_name}: the first call connected to a "
            f"server, so the result depends on what it returned, and that "
            f"answer is not part of the cache key. The first call's answer is "
            f"what every later call gets back -- in this process and in every "
            f"process after it -- until something changes the key.\n{summary}",
            code="KEY-NETWORK-READ",
            fix="bound how old a served answer may be with ttl= -- "
            "`@cash.cache(ttl=3600)` -- or pass what makes the answer new "
            "(a date, a version) as an argument, so it reaches the key. If "
            "the answer never changes, say so with `# @cash:assume-safe` on "
            "the line of yours that led to the connection, or `with "
            "cash.assume_safe():` around it.",
            once_per_version=True,
        )

    def _mutable_global_is_keyed(self, func_name: str, report: PurityReport, issue: Any) -> bool:
        """Is this ``mutable_global`` finding about a global the key already
        folds by value on every call?

        Then "cached results won't reflect changes to it" is false: a setter
        rebinding it, or a test patching it, makes the next call a new entry
        (a `configure()`-set module flag re-runs the function each time it
        changes). Kept for what the fold leaves out: callables, modules,
        classes (tracked their own way, or not at all), and a global the
        function itself writes.
        """

        name = getattr(issue, "subject", "")
        if getattr(issue, "kind", None) != ISSUE_MUTABLE_GLOBAL or not name:
            return False
        func = self._registry.functions.get(func_name)
        reader: Any = func
        where = getattr(issue, "where", "")
        if where in report.helper_resolution_paths:
            reader = resolve_binding(*report.helper_resolution_paths[where])
        elif where in report.helper_objects:
            reader = report.helper_objects[where]()
        module_ns = plain_getattr(reader, "__globals__", None)
        if not isinstance(module_ns, dict) or name not in module_ns:
            return False
        if reader is not func and helper_mutates_global(reader, name):
            # The loader of a lazily filled settings dict (`_CFG.clear();
            # _CFG.update(...)`) "reads" it only to fill it: its writes are
            # findings of their own, and the dict is not its input. Reported
            # as a stale-result risk, it was one more false alarm on the most
            # common settings pattern there is.
            return True
        try:
            if name not in self._reads.read_global_data_names(reader):
                return False
        except Exception:  # noqa: BLE001 - user source; a heuristic must not break a call
            return False
        value = module_ns[name]
        if issubclass(type(value), types.ModuleType):
            # `conf.RATE` reads of a module of the user's are folded by value
            # (`ModuleAttrFold.module_attr_parts`); "mutated elsewhere" is `conf.RATE = ...`.
            return is_user_module(value, own_package(reader))
        if isinstance(value, type):
            return False
        return not (callable(value) and not isinstance(value, (dict, list, tuple, set)))

    def surface_purity(
        self,
        func_name: str,
        report: PurityReport,
        mode: str,
        *,
        per_report: bool = False,
    ) -> None:
        """Turn a `PurityReport` into warnings or an exception.

        Called once per function on first call (after first
        ``CallRunner._analyze_dependencies``).

        * ``warn`` (default): one-shot `CashImpurityWarning`
          summarising issues; also recorded in
          ``cache_info()['warnings']``.
        * ``silent`` (``assume_safe=True``): the user has audited
          this; suppress the warning. The report is still stored
          so helper source hashes invalidate correctly.
        * ``strict``: raise `CashImpureFunctionError`. Opaque
          callees count as issues in this mode (paranoid).

        ``per_report``: *func_name* is a closure, which shares its name with
        every other closure its factory makes but not its helpers. A warning
        is then shown once per distinct finding rather than once per name, so
        a second closure reaching an impure helper is told.
        """
        issues = self._reported_issues(func_name, report, mode)
        if not issues or mode == "silent":
            return
        if mode != "strict":
            # strict=True keeps every issue in the one exception it raises:
            # there, every issue is a hard stop and splitting the report
            # would hide half of it.
            issues = self._warn_untrackable(func_name, issues, per_report)
            issues = self._warn_ambient_reads(func_name, issues, per_report)
            issues = self._warn_network_reads(func_name, issues, per_report)
            issues = self._hold_argument_mutations(func_name, issues, per_report)
        if not issues:
            return
        self._static_flagged.add(func_name)
        summary = format_issues_summary(issues)
        if mode == "strict":
            raise CashImpureFunctionError(
                f"@cash.cache(strict=True) on {func_name}: purity issues "
                f"detected. Fix the function, mark callees with "
                f"@pure / @stateful, put `# @cash:assume-safe` on the lines you "
                f"have audited (or `with cash.assume_safe():` around them), or "
                f"relax to assume_safe=True.\n{summary}"
            )
        self._warn_side_effects(func_name, summary, per_report)

    def _reported_issues(self, func_name: str, report: PurityReport, mode: str) -> list:
        """The issues of *report* to surface under *mode*: without those the
        key already covers, without network reads a ``ttl=`` answers, and
        with the opaque callees under ``strict``."""
        issues = [i for i in report.issues if not self._mutable_global_is_keyed(func_name, report, i)]
        if any(getattr(i, "kind", None) == ISSUE_NETWORK_READ for i in issues):
            # Named statically, so the observer does not report the same read
            # as a connection -- whether or not `_warn_network_reads` warns.
            self._static_flagged.add(func_name)
            cf = self._registry.cached.get(func_name)
            if self._registry.effective_ttl(func_name, cf.ttl if cf is not None else None) is not None:
                # `ttl=` is the answer to "how old may a fetched answer be":
                # once one is set, the question has been answered.
                issues = [i for i in issues if getattr(i, "kind", None) != ISSUE_NETWORK_READ]
        if mode == "strict" and report.opaque_callees:
            opaque_list = ", ".join(report.opaque_callees[:5])
            if len(report.opaque_callees) > 5:
                opaque_list += f", ... +{len(report.opaque_callees) - 5} more"
            issues.append(make_opaque_issue(func_name, opaque_list))
        return self._ignored_mutations_unchecked(func_name, issues)

    def _ignored_mutations_unchecked(self, func_name: str, issues: list) -> list:
        """*issues*, with a finding that the function changes an ignored
        parameter in place saying what cash does about it: nothing
        (`PurityChecks._checked_arguments`). The analyzer's wording -- "a call
        that makes it is not stored" -- holds only for an argument the
        in-place-change check looks at."""
        cf = self._registry.cached.get(func_name)
        arg_key = getattr(cf, "arg_key", None)
        if arg_key is None or arg_key.key_fn is not None:
            return issues
        own = {func_name, plain_getattr(cf.func, "__qualname__", None)}
        rewritten = []
        for issue in issues:
            text = getattr(issue, "description", "")
            if getattr(issue, "where", None) in own and ARGUMENT_MUTATION_NOT_STORED in text:
                for name in arg_key.ignored:
                    if f"the argument '{name}' in place" in text:
                        text = text.replace(
                            ARGUMENT_MUTATION_NOT_STORED,
                            f"'{name}' is ignored, so cash does not check it: the call is stored, and a "
                            f"cache hit does not make that change",
                        )
                        issue = dataclasses.replace(issue, description=text)
                        break
            rewritten.append(issue)
        return rewritten

    def _warn_untrackable(self, func_name: str, issues: list, per_report: bool) -> list:
        """Warn about the run-time lookups among *issues*; return the rest.

        ``getattr(module, name)()``, ``importlib.import_module(name)``,
        ``eval``: the code it lands on is named by a run-time value, so the
        key cannot capture it and an edit to it would serve a stale result.
        The function runs uncached (`FunctionRegistry.refresh_helper_bindings`
        says so per call); this is the one warning that tells the user why.
        """
        untrackable = [i for i in issues if getattr(i, "kind", None) == ISSUE_UNTRACKABLE_DEP]
        if untrackable:
            issues = [i for i in issues if getattr(i, "kind", None) != ISSUE_UNTRACKABLE_DEP]
            self._static_flagged.add(func_name)
            if code_trace.covers(untrackable) or all(UNREAD_MODULE in i.description for i in untrackable):
                # Lookups by name only: cached on a trace of what the call
                # ran, which says itself when it cannot be (`code_trace`).
                # Imports of a module not loaded yet only: keyed, and not
                # stored by a call that loads one (`CallRunner._loaded_unread`).
                return issues
            if all(ANSWERED_AT_RUN_TIME in i.description for i in untrackable):
                # `isinstance(x, Kind)` answered by Kind's own metaclass
                # (`HelperWalk._note_decided_at_run_time`).
                what = f"it runs a check the class's own metaclass answers ({describe_untrackable(untrackable)})"
                fix = (
                    "with tracing on (unset CASH_TRACE) cash checks what the call ran instead; "
                    "`# @cash:assume-safe` on that line caches anyway."
                )
            else:
                what = f"it picks code by a run-time name ({describe_untrackable(untrackable)})"
                fix = "call the function by name, or pass it in as an argument; `# @cash:assume-safe` on that line caches anyway."
            self._notices.warn_once(
                CashCacheIneffectiveWarning,
                func_name,
                _warning_slot("untrackable", format_issues_summary(untrackable), per_report),
                f"{func_name} runs uncached: {what}, which the cache key cannot capture.",
                code="KEY-UNTRACKABLE-DEP",
                fix=fix,
            )
        return issues

    def _warn_ambient_reads(self, func_name: str, issues: list, per_report: bool) -> list:
        """Warn about the ambient reads among *issues*; return the rest.

        Ambient reads get their own warning, not the side-effects one. The
        hazard is the opposite shape -- nothing is skipped, a hidden INPUT is
        frozen -- and so is the fix: pass the value in as an argument, where
        it reaches the key. Filing them under "likely side effects" told the
        user to audit for writes that are not there, and left the actual
        failure (a nightly job whose `date.today()` is the night it first
        ran) unnamed.
        """
        ambient = [i for i in issues if getattr(i, "kind", None) == ISSUE_AMBIENT_READ]
        if ambient:
            issues = [i for i in issues if getattr(i, "kind", None) != ISSUE_AMBIENT_READ]
            self._static_flagged.add(func_name)
            self._notices.warn_once(
                CashImpurityWarning,
                func_name,
                _warning_slot("ambient", format_issues_summary(ambient), per_report),
                f"@cash.cache on {func_name}: the body reads ambient state "
                f"(the clock, the environment, a fresh UUID). That value is "
                f"not part of the cache key, so the first call's answer is "
                f"what every later call gets back -- in this process and in "
                f"every process after it.\n{format_issues_summary(ambient)}",
                code="KEY-AMBIENT-READ",
                fix="pass the value in as an argument -- `f(now=datetime.now())` "
                "-- so it reaches the cache key and a new value means a new "
                "entry. If freezing it is what you want, say so with "
                "`# @cash:assume-safe` on that line, or `with "
                "cash.assume_safe():` around it.",
                once_per_version=True,
            )
        return issues

    def _warn_network_reads(self, func_name: str, issues: list, per_report: bool) -> list:
        """Warn about the network and database reads among *issues*; return the rest.

        Its own advisory, for the same reason as an ambient read: nothing is
        skipped, an input the key cannot see is frozen. Unlike the clock it
        has a knob made for it, `ttl=`, which silences it
        (`_reported_issues`). Under strict=True it raises with the other
        issues unless a ttl= is set.
        """
        remote = [i for i in issues if getattr(i, "kind", None) == ISSUE_NETWORK_READ]
        if remote:
            issues = [i for i in issues if getattr(i, "kind", None) != ISSUE_NETWORK_READ]
            self._notices.warn_once(
                CashImpurityWarning,
                func_name,
                _warning_slot("network_read", format_issues_summary(remote), per_report),
                f"@cash.cache on {func_name}: the result depends on what a "
                f"server or a database returned, and that answer is not part "
                f"of the cache key. The first call's answer is what every later call gets "
                f"back -- in this process and in every process after it -- "
                f"until something changes the key.\n{format_issues_summary(remote)}",
                code="KEY-NETWORK-READ",
                fix="bound how old a served answer may be with ttl= -- "
                "`@cash.cache(ttl=3600)` -- or pass what makes the answer new "
                "(a date, a version) as an argument, so it reaches the key. If "
                "the answer never changes, say so with `# @cash:assume-safe` "
                "on that line, or `with cash.assume_safe():` around it.",
                once_per_version=True,
            )
        return issues

    def _warn_side_effects(self, func_name: str, summary: str, per_report: bool, slot: str = "purity") -> None:
        """The ``warn``-mode warning for the side effects in *summary*, in
        the dedup *slot* (`_warning_slot`)."""
        self._notices.warn_once(
            CashImpurityWarning,
            func_name,
            _warning_slot(slot, summary, per_report),
            f"@cash.cache on {func_name}: reading the source found likely "
            f"side effects or scope mutations, so cached results may not "
            f"reflect what the body does.\n{summary}",
            code="IMPURE-SIDE-EFFECTS",
            fix=(
                (
                    "for a line that changes an argument in place, return a "
                    "modified copy instead -- the caller keeps its object "
                    "whether the call hits or misses. "
                    if "changes the argument" in summary or "element of the argument" in summary
                    else ""
                )
                + "go down the list and put `# @cash:assume-safe` on each line "
                "you have audited, or `with cash.assume_safe():` around "
                "several, or refactor; @cash.cache(assume_safe=True) waives "
                "the whole function instead, including anything added to it "
                "later. No waiver changes the function's cache key."
            ),
            once_per_version=True,
        )


#: A static finding that a body changes its own parameter in place, and the
#: parameter's name (`PurityVisitor._mutation_kind`).
_MUTATED_PARAMETER = re.compile(r"changes the argument '([^']+)' in place; " + re.escape(ARGUMENT_MUTATION_NOT_STORED))


def _warning_slot(kind: str, findings: str, per_report: bool) -> str:
    """The dedup slot of a purity warning of *kind*: one per function, or with
    *per_report* one per distinct *findings* (`PurityChecks.surface_purity`)."""
    if not per_report:
        return kind
    return f"{kind}:{hashlib.sha256(findings.encode('utf-8')).hexdigest()[:16]}"


#: Past this many attributes or entries, a watched object's bindings are
#: not snapshotted: its value digest alone says whether the call moved it.
_IDENTITY_MEMBERS_MAX = 4096


def _bound_members(value: Any) -> tuple | None:
    """What *value*'s attributes (or a dict's keys) are bound to, as
    ``(name, object)`` pairs holding each object, or None for a value whose
    bindings are not looked at: plain data, a module, class or function."""
    if value is None or isinstance(value, (type, types.ModuleType, *IMMUTABLE_VALUE_TYPES)) or is_routine(value):
        return None
    if type(value) is dict:
        state = value
    else:
        try:
            state = object.__getattribute__(value, "__dict__")
        except Exception:  # noqa: BLE001 - no instance dict: nothing to snapshot
            return None
        if type(state) is not dict:
            return None
    if len(state) > _IDENTITY_MEMBERS_MAX:
        return None
    try:
        return tuple(state.items())
    except RuntimeError:  # changed size while read (another thread)
        return None


def identity_moved(snapshot: tuple | None, value: Any) -> bool:
    """Did the call rebind an attribute (or a dict entry) of a watched
    global to another object, an equal one included? *snapshot* is
    `watched_identities`'s for that global, *value* what it holds now."""
    if snapshot is None:
        return False
    before_value, before = snapshot[0], snapshot[1]
    if value is not before_value:
        return True
    now = _bound_members(value)
    if now is None or len(now) != len(before):
        return now is not None or bool(before)
    return any(k1 != k2 or v1 is not v2 for (k1, v1), (k2, v2) in zip(before, now))


def _identity_reason(result: Any, holders: Callable[[], dict[str, Any]], seconds: float) -> Any:
    """`returned_identity_reason` for *result*, or a text saying why it could
    not be asked: its module is in the notebook package, which an install
    may leave out (``test_decorator_without_notebook``)."""
    global _RETURNED_IDENTITY_REASON
    if _RETURNED_IDENTITY_REASON is None:
        try:
            from ..notebook.statement.identity_holders import returned_identity_reason
        except ImportError as error:
            _RETURNED_IDENTITY_REASON = f"cash's identity check could not be imported: {error}"
        else:
            _RETURNED_IDENTITY_REASON = returned_identity_reason
    if isinstance(_RETURNED_IDENTITY_REASON, str):
        return _RETURNED_IDENTITY_REASON
    return _RETURNED_IDENTITY_REASON(result, holders, seconds)


#: The detector `_identity_reason` asks, imported on first use, or why it
#: could not be.
_RETURNED_IDENTITY_REASON: Any = None


def _identity_holders(func: Callable | None, call_args: tuple[tuple, dict] | None) -> dict[str, Any]:
    """What a cached call's result may hold the ``id()`` of besides itself,
    as `returned_identity_reason` takes it: the call's arguments, the
    function's closure and defaults, and the globals of its module."""
    holders: dict[str, Any] = {}
    target = getattr(func, "__func__", func)
    try:
        target = inspect.unwrap(target) if target is not None else None
    except ValueError:  # a cycle of __wrapped__
        pass
    if isinstance(target, types.FunctionType):
        holders.update(target.__globals__)
        cells = []
        for cell in target.__closure__ or ():
            try:
                cells.append(cell.cell_contents)
            except ValueError:  # an empty cell
                continue
        holders["<closure>"] = cells
        holders["<defaults>"] = (target.__defaults__, target.__kwdefaults__)
    if call_args is not None:
        holders["<arguments>"] = call_args
    return holders
