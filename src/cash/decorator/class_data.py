"""The data a user class brings to a key: what it holds at class level, and
what the functions an instance can run read from their modules."""

from __future__ import annotations

import abc
import contextvars
import enum
import functools
import hashlib
import operator
import pickle
import threading
import types
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .. import _weak
from .._memo import CODE_OBJECTS, LruMemo
from .._type_memo import class_dict, class_module, class_mro, class_name, class_qualname
from .._user_attrs import class_attr, hooked_class, plain_getattr
from ..analysis.helper_code import is_mock
from ..exceptions import CashImpurityWarning
from .arg_hashing import is_opaque
from .call_state import CAPTURE_WATCH, KeyBuildFailed
from .closure_fold import iter_code_scopes
from .global_reads import DOCSTRING_READS, MACHINERY_DUNDERS, bytecode_written_attrs
from .global_values import UNHASHABLE_GLOBAL_FIX
from .key_values import SYNC_TYPES, is_immutable_capture, plain_data_kind, stabilize_for_global_hash
from .loop_leftovers import leftover_value, set_loop_leftovers
from .user_code import is_cash_wrapper, is_user_class, is_user_code_object, own_package, wraps_code

if TYPE_CHECKING:
    from .arg_hashing import ArgHasher
    from .global_reads import GlobalReads
    from .global_values import GlobalValues
    from .purity_checks import LearnedMutations
    from .registry import FunctionRegistry
    from .reporting import Notices


#: The classes `GlobalsFold.class_parts` has folded during one key build, by
#: id. A class's methods can read a global instance of that same class, and
#: the instance leads back to the class: without this the walk never ended.
CLASSES_FOLDED: contextvars.ContextVar[set[int] | None] = contextvars.ContextVar("_cash_classes_folded", default=None)


def _user_bases(cls: type) -> list[type]:
    """*cls*'s own user classes in method-resolution order, and its metaclass's."""
    found = [b for b in class_mro(cls) if b is not object and not is_opaque(b) and is_user_code_object(b)]
    meta = type(cls)
    if meta is not type:
        found += [b for b in class_mro(meta) if b not in (type, object) and not is_opaque(b) and is_user_code_object(b)]
    return found


def _function_layers(fn: Any) -> list[types.FunctionType]:
    """*fn* and the functions it wraps (``__wrapped__``), each a plain function.

    sklearn wraps every ``transform`` a ``TransformerMixin`` subclass defines,
    and cash wraps a cached method: the class attribute is the wrapper, whose
    globals are the library's, and the user's function is inside it.
    """
    layers: list[types.FunctionType] = []
    walked: set[int] = set()
    while fn is not None and id(fn) not in walked:  # every layer; a cycle ends
        walked.add(id(fn))
        if type(fn) is types.FunctionType and not is_cash_wrapper(fn):
            layers.append(fn)
        fn = plain_getattr(fn, "__wrapped__", None)
    return layers


def _member_functions(member: Any) -> list[types.FunctionType]:
    """The functions a class attribute runs: a method, the function inside a
    staticmethod, classmethod, property, cached_property or partialmethod."""
    if isinstance(member, (staticmethod, classmethod)):
        member = member.__func__
    if isinstance(member, property):
        candidates = [member.fget, member.fset, member.fdel]
    elif type(member) is types.FunctionType:
        candidates = [member]
    else:
        candidates = [getattr(member, attr, None) for attr in ("__func__", "fget", "func")]
    return [layer for c in candidates for layer in _function_layers(c)]


def class_surface_functions(cls: type) -> list[types.FunctionType]:
    """Every function an instance of *cls* can run: its own methods and every
    user base's, inherited ``__init__`` and ``__init_subclass__`` included,
    property and ``cached_property`` accessors, its metaclass's methods, and
    the methods of user objects it holds as class attributes (a descriptor's
    ``__get__``, a callable instance's ``__call__``) -- and of the user
    objects THEIR classes hold, however deep."""
    found: list[types.FunctionType] = []
    classes = [cls]
    walked: set[type] = {cls}
    while classes:
        current = classes.pop(0)
        for base in _user_bases(current):
            for member in list(class_dict(base).values()):
                functions = _member_functions(member)
                found.extend(functions)
                if (
                    not functions
                    and not issubclass(type(member), (type, types.ModuleType))
                    and not wraps_code(member)
                    and type(member) not in walked
                    and is_user_code_object(type(member))
                ):
                    walked.add(type(member))
                    classes.append(type(member))
    seen: set[int] = set()
    return [f for f in found if not (id(f) in seen or seen.add(id(f)))]


def class_state_names(cls: type) -> frozenset[str]:
    """The attributes the code of *cls* stores or mutates in place
    (`bytecode_written_attrs` over `class_surface_functions`): a class-level
    counter or registry, state and not an input, left out of its class data
    (`ClassDataFold._class_code`) and of its surface
    (`trace_items.class_surface_digest`) alike."""
    written: set[str] = set()
    for fn in class_surface_functions(cls):
        code = plain_getattr(fn, "__code__", None)
        if isinstance(code, types.CodeType):
            for scope in iter_code_scopes(code):
                written |= bytecode_written_attrs(scope)
    return frozenset(written)


#: Dunder methods that build, copy, pickle or change an instance: what an
#: instance runs when it is USED -- an operator, ``[]``, ``in``, ``with``,
#: ``format`` -- is every other one (`implicit_access_functions`).
_NOT_USE_DUNDERS = frozenset(
    {
        "__init__",
        "__new__",
        "__init_subclass__",
        "__set_name__",
        "__class_getitem__",
        "__post_init__",
        "__setattr__",
        "__delattr__",
        "__setitem__",
        "__delitem__",
        "__del__",
        "__getstate__",
        "__setstate__",
        "__getnewargs__",
        "__getnewargs_ex__",
        "__reduce__",
        "__reduce_ex__",
        "__copy__",
        "__deepcopy__",
    }
)


def implicit_access_functions(cls: type) -> list[types.FunctionType]:
    """The functions an instance of *cls* runs without a call the code spells
    out: property and ``cached_property`` getters, and the dunder methods
    an operator, a subscript, ``in``, ``with``, ``str()`` or ``format()``
    runs. Its own and every user base's."""
    found: list[types.FunctionType] = []
    for base in _user_bases(cls):
        for name, member in class_dict(base).items():
            if isinstance(member, property):
                found.extend(_function_layers(member.fget))
            elif hasattr(member, "attrname") and (type(getattr(member, "func", None)) is types.FunctionType):
                found.extend(_function_layers(member.func))  # functools.cached_property
            elif name.startswith("__") and name.endswith("__") and name not in _NOT_USE_DUNDERS:
                if isinstance(member, (staticmethod, classmethod)):
                    member = member.__func__
                if type(member) is types.FunctionType:
                    found.extend(_function_layers(member))
    seen: set[int] = set()
    return [f for f in found if not (id(f) in seen or seen.add(id(f)))]


def _is_class_machinery(name: str) -> bool:
    """A class-body name the class machinery owns (``__module__``,
    ``__slots__``, ``_abc_impl``...), never data the user reads."""
    return (name.startswith("__") and name.endswith("__")) or name.startswith("_abc_")


def class_data_items(
    cls: type, skip: frozenset[str] = frozenset(), *, bases: list[type] | None = None
) -> list[tuple[str, Any]]:
    """``(label, value)`` for the class-level DATA of *cls* and its user bases.

    A constant (``RATE = 1``), a table, a callable instance held as a class
    attribute, a namedtuple's ``_fields`` and ``_field_defaults``: what its
    methods read through ``self`` or the class. Code (functions and the
    descriptors around them), classes and modules are left to the code
    channels. An Enum is its members' names and values: a member pickles by
    name, so ``RED = 1`` -> ``RED = 5`` changed nothing a pickle sees.
    Names in *skip* -- what the class's own code writes -- are left out.
    *bases* limits the walk to those classes.
    """
    items: list[tuple[str, Any]] = []
    for base in _user_bases(cls) if bases is None else bases:
        prefix = class_qualname(base)
        if issubclass(type(base), enum.EnumMeta):
            items.append((f"{prefix}.__members__", enum_members(base)))
            continue
        for name, value in list(class_dict(base).items()):
            if _is_class_machinery(name) or name in skip:
                continue
            if issubclass(type(value), types.ModuleType) or is_cash_wrapper(value):
                continue
            if issubclass(type(value), (types.FunctionType, type)) or wraps_code(value):
                # The user's own code is keyed by the class's code channels.
                # Library code is not: ``dtype = np.float32`` or
                # ``rounder = staticmethod(math.floor)``, rebound at run time
                # or picked from the environment, is data to the class.
                if _library_code(value) is None:
                    continue
            items.append((f"{prefix}.{name}", value))
    return items


#: What every Enum member holds for the enum machinery.
_ENUM_MEMBER_MACHINERY = frozenset({"_value_", "_name_", "__objclass__", "_sort_order_"})


#: What each ``cached_property`` getter stored on an Enum member while a
#: call ran: ``(member, name) -> value``. A slot holding exactly that object
#: is keyed as the getter's (its code stands for it); any other value there
#: -- written by hand, or filled outside a call -- is keyed as data.
_GETTER_FILLS: dict[tuple[Any, str], Any] = {}
#: The ``cached_property`` slots of Enum members a key found empty, with the
#: `getter_fill_mark` it was read at.
_EMPTY_SLOTS: dict[tuple[Any, str], int] = {}
_FILL_MARK = [0]


def getter_fill_mark() -> int:
    """A mark taken as a call starts: slots its key finds empty carry it
    (or a later one), for `note_getter_fills` after the body."""
    _FILL_MARK[0] += 1
    return _FILL_MARK[0]


def note_getter_fills(mark: int) -> None:
    """After a body ran: a ``cached_property`` slot on an Enum member that a
    key read since *mark* found empty and that holds a value now was filled
    by its getter during the call -- a fill, not a write. Remembered, so the
    key reads it as it read the empty slot, and the call's store is not
    refused as a change of the state its key read."""
    if not _EMPTY_SLOTS:
        return
    for slot, seen in list(_EMPTY_SLOTS.items()):
        if seen < mark:
            continue
        held = getattr(slot[0], "__dict__", None)
        if type(held) is dict and slot[1] in held:
            _GETTER_FILLS[slot] = held[slot[1]]
            del _EMPTY_SLOTS[slot]


def enum_members(cls: type) -> list[tuple[str, Any, list[tuple[str, Any]]]]:
    """Each member of the Enum *cls*: its name, value and the attributes
    it holds besides (``Planet.EARTH.mass`` set by its ``__init__``, or
    ``Color.RED.extra = 1`` set later). A member pickles by name, so
    neither its value nor what it holds is seen otherwise. What a
    ``cached_property`` getter of the class stored on it during a call is
    left out (`note_getter_fills`): its getter's code stands for it. A
    value written into that slot by hand is kept."""
    filled = {k for base in class_mro(cls) for k, v in class_dict(base).items() if type(v) is functools.cached_property}
    out = []
    for name, member in cls.__members__.items():
        held = plain_getattr(member, "__dict__", None)
        extra: list[tuple[str, Any]] = []
        if type(held) is dict:
            for k, v in held.items():
                if k in _ENUM_MEMBER_MACHINERY:
                    continue
                if k in filled:
                    slot = (member, k)
                    _EMPTY_SLOTS.pop(slot, None)
                    if _GETTER_FILLS.get(slot, _NO_FILL) is v:
                        continue
                extra.append((k, v))
            extra.sort(key=lambda kv: kv[0])
            for k in filled:
                if k not in held:
                    slot = (member, k)
                    _GETTER_FILLS.pop(slot, None)
                    _EMPTY_SLOTS[slot] = _FILL_MARK[0]
        out.append((name, member._value_, extra))
    return out


_NO_FILL = object()


#: The name a class's code reads to list its subclasses.
SUBCLASSES = "__subclasses__"

#: Names a class gains without anyone changing what it is: copyreg's cache,
#: set the first time an instance is pickled, the annotations dict reading
#: ``__annotations__`` makes, and what ``abc`` and ``typing`` keep.
_LAZY_NAMES = frozenset(
    {
        "__slotnames__",
        "__annotations__",
        "__annotations_cache__",
        "__annotate__",
        "__annotate_func__",
        "__abstractmethods__",
        "__protocol_attrs__",
        "__non_callable_proto_members__",
        "__callable_proto_members_only__",
        "_abc_impl",
    }
)


def class_family(cls: type, subclasses: bool) -> list[tuple[str, Any]]:
    """``(label, value)`` for what ``isinstance`` and ``issubclass`` against
    *cls*, or ``cls.__subclasses__()``, answer that no namespace of the
    call's holds:

    * ``registered_with``: the ABCs that registered *cls* or a class it
      derives from (``collections.abc.Mapping.register(Box)``), library
      ABCs included: the registration is the user's;
    * ``register``: for an ABC, the classes it and the classes below it
      registered (``Shape.register(Circle)``; an ABC asks each subclass);
    * ``__subclasses__``, when *subclasses* (its code or the code reaching
      it reads that name): every class below it, a user class by what it
      holds (`class_digest`), so a subclass defined again under the same
      name, edited, is a new key.

    Named by module and qualified name, so a key stays the same across
    processes. None of these writes a dict a watcher or a key reads.
    """
    family: list[tuple[str, Any]] = []
    registered = registered_with(cls)
    if registered:
        family.append(("registered_with", registered))
    family.extend(abc_registries(cls))
    if subclasses:
        family.append((SUBCLASSES, tuple(sorted(_class_print(k) for k in classes_below(cls)))))
    return family


def abc_registries(cls: type) -> list[tuple[str, tuple[str, ...]]]:
    """``(label, registered names)`` for *cls* and the classes below it
    when *cls* is an ABC: what ``isinstance(x, cls)`` asks besides the
    MRO."""
    if not issubclass(type(cls), abc.ABCMeta):
        return []
    found: list[tuple[str, tuple[str, ...]]] = []
    for k in (cls, *classes_below(cls)):
        if issubclass(type(k), abc.ABCMeta):
            names = tuple(sorted(_class_name(c) for c in _abc_registered(k)))
            if names:
                found.append((f"{class_qualname(k)}.register", names))
    return found


def class_names(cls: type) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The names each user class of *cls*'s MRO binds: a method set on the
    class after it was made (``Bag.size = ...``) changes what a
    ``runtime_checkable`` protocol, ``hasattr`` or ``dir`` answers, and no
    source or data digest sees it."""
    return tuple(
        (
            class_qualname(base),
            tuple(sorted(n for n in class_dict(base) if n not in _LAZY_NAMES and isinstance(n, str))),
        )
        for base in _user_bases(cls)
    )


#: Names code reads a class's annotations through.
ANNOTATION_READS = frozenset({"__annotations__", "__annotate__", "get_type_hints", "get_annotations"})


def class_annotations(cls: type, digest: Callable[[Any], str]) -> str:
    """A digest of the annotations each user class of *cls*'s MRO holds,
    by value: reassigned or changed in place, the digest moves.

    Not by ``repr``: a marker of the user's own class in
    ``Annotated[float, Positive()]`` has the default one, which carries its
    address, so the key moved in every new process and the call never hit
    after a restart. A type is keyed by its qualified name, a string as it
    is, anything else by *digest* (the key's own value digest), so a
    marker's class and state count. What *digest* cannot hash raises.
    """
    found = []
    for base in _user_bases(cls):
        own = _own_annotations(base)
        if isinstance(own, list):
            own = [(name, _annotation_print(value, digest)) for name, value in own]
        if own is not None:
            found.append((class_qualname(base), own))
    return hashlib.sha256(repr(found).encode("utf-8")).hexdigest()


#: What the value digest raises for a value it cannot hash.
_UNHASHABLE_ANNOTATION = (TypeError, pickle.PicklingError, AttributeError, OverflowError, ValueError)


def _unhashable_annotation(cls: type, func_name: str, error: Exception) -> KeyBuildFailed:
    """KEY-UNHASHABLE-CAPTURE for an annotation of *cls* the key needs and
    cannot hash: left out, a change to it would not reach the key, so the
    call runs uncached."""
    name = class_qualname(cls)
    return KeyBuildFailed(
        "KEY-UNHASHABLE-CAPTURE",
        f"@cash.cache: {func_name} reads the annotations of {name}, and one of them could not be "
        f"hashed ({class_name(type(error))}: {error}), so the call ran uncached rather than risk "
        f"serving a result computed under annotations that changed.",
        f"annotate {name} with plain types and values, or register a hasher for the marker's type "
        f"with cash.register_hasher(...).",
    )


def _annotation_print(value: Any, digest: Callable[[Any], str]) -> str:
    if isinstance(value, type):
        return f"type:{class_module(value)}.{class_qualname(value)}"
    if isinstance(value, str):
        return f"str:{value}"
    return f"value:{digest(value)}"


def _own_annotations(base: type) -> list[tuple[str, Any]] | str | None:
    """*base*'s own annotations as ``(name, value)`` pairs; None for none.

    Before 3.14 they are the ``__annotations__`` its namespace holds. On
    3.14 a class keeps a function that makes them (``__annotate__``) and,
    once they were read or assigned, the dict made
    (``__annotations_cache__``); a class not read yet is asked for them
    without evaluating a name it does not define (``FORWARDREF``), and
    without keeping the result, which reading ``__annotations__`` would.
    """
    ns = class_dict(base)
    value = ns.get("__annotations__", ns.get("__annotations_cache__"))
    if value is None and ("__annotate_func__" in ns or "__annotate__" in ns):
        try:
            import annotationlib

            value = annotationlib.call_annotate_function(
                annotationlib.get_annotate_from_class_namespace(ns), annotationlib.Format.FORWARDREF
            )
        except Exception:  # noqa: BLE001 - fails closed: an annotation that cannot be evaluated: keyed by its code alone
            return "unevaluated"
    if not isinstance(value, dict):
        return None
    return sorted(((str(k), v) for k, v in value.items()), key=lambda item: item[0])


def _code_names(func: Any) -> frozenset[str]:
    """The names *func*'s code, and the scopes inside it, look up."""
    code = plain_getattr(func, "__code__", None)
    if not isinstance(code, types.CodeType):
        return frozenset()
    return frozenset(n for scope in iter_code_scopes(code) for n in scope.co_names or ())


def classes_below(cls: type) -> list[type]:
    """Every class below *cls*, each once."""
    found: list[type] = []
    seen = {id(cls)}
    stack = [cls]
    while stack:
        for sub in type.__subclasses__(stack.pop()):
            if id(sub) not in seen:
                seen.add(id(sub))
                found.append(sub)
                stack.append(sub)
    return found


#: A class's ``__module__`` and ``__qualname__`` as ``type`` reads them: a
#: metaclass's ``__getattribute__`` of the user's does not run.
_TYPE_MODULE = type.__dict__["__module__"].__get__
_TYPE_QUALNAME = type.__dict__["__qualname__"].__get__


def _class_name(k: type) -> str:
    try:
        return f"{_TYPE_MODULE(k)}.{_TYPE_QUALNAME(k)}"
    except Exception:  # noqa: BLE001 - fails closed: a class with no ``__module__``
        return f"?.{_TYPE_QUALNAME(k)}"


def _class_print(k: type) -> str:
    """*k* by name, and a user class also by what it holds."""
    name = _class_name(k)
    if not is_user_code_object(k):
        return name
    from ..tracking.trace_items import class_digest

    return f"{name}={class_digest(k)}"


try:
    from _abc import _get_dump  # the one way to read an ABC's registry
except ImportError:  # pragma: no cover - _py_abc
    _get_dump = None


def _abc_registered(k: type) -> list[type]:
    """The live classes the ABC *k* registered (C ``_abc`` or ``_py_abc``)."""
    if _get_dump is None:  # pragma: no cover - _py_abc
        return list(getattr(k, "_abc_registry", ()))
    try:
        if hooked_class(k):
            # ``_get_dump`` asks the class for its ``_abc_impl``, which its
            # metaclass's hook would answer: handed it as ``type`` finds it.
            registry = _get_dump(types.SimpleNamespace(_abc_impl=class_attr(k, "_abc_impl")))[0]
        else:
            registry = _get_dump(k)[0]
    except TypeError:
        return []
    return [c for c in (ref() for ref in registry) if c is not None]


#: ``(abc.get_cache_token(), {id(registered class): (weakref to it, ABC names)})``:
#: every ABC's registry read once per token, which moves on every
#: ``register()`` anywhere (`registered_with`).
_REGISTRATIONS: list = [None, {}]
_REGISTRATIONS_LOCK = threading.Lock()


def _registrations() -> dict[int, tuple[Any, list[str]]]:
    token = abc.get_cache_token()
    if _REGISTRATIONS[0] == token:
        return _REGISTRATIONS[1]
    with _REGISTRATIONS_LOCK:
        index: dict[int, tuple[Any, list[str]]] = {}
        for k in classes_below(object):
            # By its real metaclass: ``isinstance`` would ask each class in
            # the process for its ``__class__``, and a metaclass of the
            # user's with a ``__getattribute__`` ran -- in the middle of a
            # statement, which then was taken to make that hook's writes.
            if issubclass(type(k), abc.ABCMeta):
                for c in _abc_registered(k):
                    entry = index.get(id(c))
                    if entry is None:
                        entry = index[id(c)] = (_weak.ref(c), [])
                    entry[1].append(_class_name(k))
        _REGISTRATIONS[:] = [token, index]
    return index


def _in_an_abc_set(k: type) -> bool:
    """Does an ABC's registry or cache hold *k*? Each holds it by a
    weakref whose callback is ``_abc``'s; a class none holds is
    registered nowhere, and costs no registry walk."""
    try:
        refs = weakref.getweakrefs(k)
    except TypeError:
        return False
    if _get_dump is None:  # pragma: no cover - _py_abc: no way to tell
        return bool(refs)
    return any(getattr(getattr(r, "__callback__", None), "__name__", None) == "_destroy" for r in refs)


def registered_with(cls: type) -> tuple[str, ...]:
    """The ABCs that registered *cls* or a class of its MRO, by name."""
    mro = [k for k in class_mro(cls) if k is not object]
    if not any(_in_an_abc_set(k) for k in mro):
        return ()
    index = _registrations()
    names: set[str] = set()
    for k in mro:
        entry = index.get(id(k))
        if entry is not None and entry[0]() is k:
            names.update(entry[1])
    return tuple(sorted(names))


def reads_subclasses(code: Any) -> bool:
    """Does *code*, or a scope inside it, read ``__subclasses__``?"""
    if not isinstance(code, types.CodeType):
        return False
    for scope in iter_code_scopes(code):
        if SUBCLASSES in (scope.co_names or ()) or SUBCLASSES in (scope.co_consts or ()):
            return True
    return False


def _library_code(value: Any) -> Any:
    """The class or function a class attribute names when it is code that is
    not the user's (`class_data_items`): *value* itself, or what a
    staticmethod, classmethod or property wraps. None for the user's own
    code, a mock, cash's wrapper, or a descriptor around nothing callable."""
    inner = value
    if not issubclass(type(value), (types.FunctionType, type)):
        for attr in ("__func__", "fget", "func"):
            candidate = getattr(value, attr, None)
            if callable(candidate):
                inner = candidate
                break
        else:
            return None
    if is_mock(inner) or is_cash_wrapper(inner):
        return None
    try:
        if is_user_code_object(inner):
            return None
    except Exception:  # noqa: BLE001 - fails closed: undecidable: the class channels key it as code
        return None
    return inner


def _data_value(value: Any) -> Any:
    """What the class data fold hashes for a class attribute: a staticmethod,
    classmethod or property is the function it wraps (``math.floor`` for
    ``staticmethod(math.floor)``), the same object on every read. Only names
    `class_data_items` kept as data get here, so no user code is unwrapped."""
    kind = type(value)
    if kind is staticmethod or kind is classmethod:
        return value.__func__
    if kind is property:
        return value.fget
    return value


def _kept_by_identity(value: Any) -> bool:
    """Is *value*'s digest fixed while it is the same object: immutable data,
    or a library class or function (named by its ``module:qualname``)?"""
    return is_immutable_capture(value) or (
        issubclass(type(value), (type, types.FunctionType, types.BuiltinFunctionType))
        and not is_user_code_object(value)
    )


class ClassDataFold:
    """Key parts for the data user classes bring: their class-level data,
    hashed and watched, and the globals their functions read."""

    def __init__(
        self,
        args: ArgHasher,
        reads: GlobalReads,
        values: GlobalValues,
        registry: FunctionRegistry,
        mutations: LearnedMutations,
        notices: Notices,
    ) -> None:
        self._args = args
        self._reads = reads
        self._values = values
        self._registry = registry
        self._mutations = mutations
        self._notices = notices
        #: The fold of the globals one function reads
        #: (`GlobalsFold.fold_read_globals`), which a class's functions go
        #: through; bound by `GlobalsFold`, which is built after this.
        self._fold_reads: Callable[..., str] | None = None
        #: `GlobalsFold.held_value_code_parts`, bound by `GlobalsFold`.
        self._held_code: Callable[..., list[tuple[str, str]]] | None = None
        # class -> (its surface functions, the names their code reads); see
        # `class_parts`. A redefined class is a new key; a rebound method a
        # new read (`_class_code`).
        self._class_code_cache: LruMemo[type, tuple[tuple, frozenset]] = LruMemo(CODE_OBJECTS)
        # class -> (the immutable data values last hashed, their digest); see
        # `class_data_digest`.
        self._class_data_memo: LruMemo[type, tuple[tuple, str]] = LruMemo(CODE_OBJECTS)
        # class -> its user bases and their data names; see `_class_layout`.
        self._class_layout_cache: LruMemo[type, tuple] = LruMemo(CODE_OBJECTS)

    def bind_reads_fold(self, fold: Callable[..., str]) -> None:
        """Set the fold the globals a class's functions read go through."""
        self._fold_reads = fold

    def bind_held_code(self, held: Callable[..., list[tuple[str, str]]]) -> None:
        """Set the fold of the code a data value holds (`GlobalsFold.held_value_code_parts`)."""
        self._held_code = held

    def class_parts(
        self,
        cls: type,
        func_name: str,
        *,
        owner_code: Any = None,
        seen: set | None = None,
        reader: Any = None,
        by_name: bool = False,
    ) -> list[tuple[str, str]]:
        """Key parts for the DATA a user class brings: what it holds, and what
        its code reads.

        A class's code reaches the key through its source and its bases';
        the data behind it is folded here:

        * a module global read by an inherited method, a property, a mixin,
          ``__init__`` or ``cached_property`` (``x * RATE`` in ``Base.scale``,
          called as ``Model().scale(x)``);
        * a class attribute set at run time (``Settings.RATE =
          int(sys.argv[1])``) and read through ``self``;
        * ``cfg.Cfg.RATE`` and ``cfg.Color.RED.value`` through ``import cfg``;
        * a class with no source to read: ``namedtuple(...)`` (its fields and
          defaults), ``make_dataclass``, ``type(...)``;
        * a callable instance held as a class attribute.

        Once per class per key build (`CLASSES_FOLDED`). The class data is one
        hash, re-read on every call and watched: a class attribute the call
        itself moves (a counter, a registry) is dropped from the key after the
        first miss that moves it, member by member. The globals the class's
        functions read go through `GlobalsFold.fold_read_globals`, with the
        same drift guard (*owner_code*, the cached function's code) and the
        same dedup (*seen*); a global any of them writes is state, not input,
        and is left out. *reader* is the function that reached the class, for
        naming a member that cannot be hashed.

        *by_name*: the class is one module data holds, keyed by its surface
        for a call whose trace checks the code of each method that ran and
        the globals it read (`HELD_BY_NAME`): what its functions read is
        left to that trace, so an edit to what a method no call runs reads
        keeps the key. Folded so, it is folded again in full when the same
        key reaches it another way.
        """
        folded = CLASSES_FOLDED.get()
        token = None
        if folded is None:
            folded = set()
            token = CLASSES_FOLDED.set(folded)
        try:
            if id(cls) in folded or (by_name and ("by_name", id(cls)) in folded):
                return []
            folded.add(("by_name", id(cls)) if by_name else id(cls))
            return self._class_parts(cls, func_name, owner_code, seen, reader, by_name)
        finally:
            if token is not None:
                CLASSES_FOLDED.reset(token)

    def _class_parts(
        self, cls: type, func_name: str, owner_code: Any, seen: set | None, reader: Any, by_name: bool = False
    ) -> list[tuple[str, str]]:
        if owner_code is None:
            owner = self._registry.functions.get(func_name)
            owner_code = plain_getattr(owner, "__code__", None)
        learned = self._mutations.of(owner_code, "global") if owner_code is not None else frozenset()
        label = f"class:{class_module(cls)}.{class_qualname(cls)}"
        parts, unhashable = self._held_data_parts(cls, label, learned)
        functions, excluded, read_names, _ = self._class_code(cls)
        subclasses = SUBCLASSES in read_names or reads_subclasses(plain_getattr(reader, "__code__", None))
        for member, value in (*class_family(cls, subclasses), ("names", class_names(cls))):
            parts.append((f"{label}:{member}", hashlib.sha256(repr(value).encode("utf-8")).hexdigest()))
        if DOCSTRING_READS & read_names:
            # `self.__doc__` / `inspect.getdoc(type(self))` in its own code.
            parts.extend(self._docstring_parts(cls, label))
        if ANNOTATION_READS & read_names or ANNOTATION_READS & _code_names(reader):
            # `typing.get_type_hints(Cfg)`, `Cfg.__annotations__`: a config or
            # schema class read for its fields.
            try:
                parts.append((f"{label}:__annotations__", class_annotations(cls, self._annotation_digest)))
            except _UNHASHABLE_ANNOTATION as e:
                raise _unhashable_annotation(cls, func_name, e) from e
        if unhashable:
            self._warn_unhashable_class_data(func_name, unhashable, read_names, reader)
        if not by_name:
            parts.extend(self._function_read_parts(functions, excluded, label, func_name, owner_code, seen))
        parts.extend(self._held_code_parts(cls, label, func_name, owner_code, learned))
        return parts

    def _annotation_digest(self, value: Any) -> str:
        return self._args.hash_payload((stabilize_for_global_hash(value, self._values.data_callable_identity),), {})

    def _held_code_parts(
        self, cls: type, label: str, func_name: str, owner_code: Any, learned: frozenset
    ) -> list[tuple[str, str]]:
        """Key parts for the code a class attribute holds as data: a list of
        step functions (``DEFAULT_STEPS = [scale]``), a registry of
        classes. Their pickle names them, so what they read -- ``x * RATE``
        -- is folded here (`GlobalsFold.held_value_code_parts`)."""
        if self._held_code is None:
            return []
        parts: list[tuple[str, str]] = []
        own_pkg = own_package(cls)
        for item_label, value in self._class_data_items(cls):
            member = f"{label}:{item_label}"
            if member in learned or plain_data_kind(value) is not None:
                continue
            if issubclass(type(value), (type, types.ModuleType)) or (
                callable(value) and not isinstance(value, (dict, list, tuple, set, frozenset))
            ):
                continue  # code itself: its class surface keys it
            parts.extend(self._held_code(member, value, func_name, owner_code, own_pkg))
        return parts

    def _held_data_parts(self, cls: type, label: str, learned: frozenset) -> tuple[list[tuple[str, str]], list[str]]:
        """``(parts, unhashable labels)`` for what *cls* holds at class level,
        each part watched by the drift guard (`CAPTURE_WATCH`).

        One digest for all of it, unless a call was seen to move it
        (*learned*): then each member is keyed alone, so the one that moves
        is found and left out, and the rest stay keyed.
        """
        parts: list[tuple[str, str]] = []
        watch: dict[str, tuple] = {}
        if label not in learned:
            digest, unhashable = self.class_data_digest(cls)
            if digest is not None:
                parts.append((label, digest))
                watch[label] = (digest, "classdata", (cls, None), None)
        else:
            unhashable = []
            for item_label, _ in self._class_data_items(cls):
                member_label = f"{label}:{item_label}"
                if member_label in learned:
                    continue
                digest, bad = self.class_data_digest(cls, item_label)
                unhashable.extend(bad)
                if digest is not None:
                    parts.append((member_label, digest))
                    watch[member_label] = (digest, "classdata", (cls, item_label), None)
        pending = CAPTURE_WATCH.get()
        if pending is not None and watch:
            pending.update(watch)
        return parts, unhashable

    def _docstring_parts(self, cls: type, label: str) -> list[tuple[str, str]]:
        """Key parts for the docstrings of *cls* and its user bases."""
        parts: list[tuple[str, str]] = []
        for base, _, _, _ in self._class_layout(cls):
            doc = class_dict(base).get("__doc__")
            if isinstance(doc, str):
                parts.append(
                    (f"{label}:{class_qualname(base)}.__doc__", hashlib.sha256(doc.encode("utf-8")).hexdigest())
                )
        return parts

    def _function_read_parts(
        self,
        functions: tuple,
        excluded: frozenset,
        label: str,
        func_name: str,
        owner_code: Any,
        seen: set | None,
    ) -> list[tuple[str, str]]:
        """Key parts for the globals the class's *functions* read, folded by
        the function fold (`bind_reads_fold`) with the globals they write
        (*excluded*) left out; what they fold joins *seen*."""
        parts: list[tuple[str, str]] = []
        class_seen = set(seen) if seen is not None else set()
        class_seen |= excluded
        for fn in functions:
            if not self._reads.may_read_data(fn):
                continue
            h = self._fold_reads(fn, func_name, "", owner_code=owner_code, seen=class_seen)
            if h:
                parts.append((f"{label}#reads:{fn.__qualname__}", h))
        if seen is not None:
            seen |= class_seen - excluded
        return parts

    def _class_code(self, cls: type) -> tuple[tuple, frozenset, frozenset, frozenset]:
        """``(functions, written globals, names read, attributes written)``
        for *cls*, per class.

        The functions are `class_surface_functions`. The written globals are
        ``(id(module globals), name)`` for every global one of them assigns or
        mutates in place -- state the class keeps, excluded for all of them.
        The names are what their code looks up, for naming a class attribute
        that is read but cannot be hashed. The attributes written are those
        its code stores or mutates in place (`bytecode_written_attrs`): a
        class-level counter or registry is state, not an input.

        Read again when the functions are not the ones it was read from: a
        method rebound on the class (``Vec.__add__ = _add``) kept what the
        old one read, and a global only the new one reads was left out of
        the key.
        """
        functions = tuple(class_surface_functions(cls))
        cached = self._class_code_cache.get(cls)
        if cached is not None and len(cached[0]) == len(functions) and all(map(operator.is_, cached[0], functions)):
            return cached
        excluded: set[tuple[int, str]] = set()
        names: set[str] = set()
        written: set[str] = set()
        for fn in functions:
            g = plain_getattr(fn, "__globals__", None)
            if not isinstance(g, dict):
                continue
            data = set(self._reads.read_global_data_names(fn))
            for scope in iter_code_scopes(fn.__code__):
                written |= bytecode_written_attrs(scope)
                names.update(scope.co_names or ())
                names.update(c for c in scope.co_consts or () if isinstance(c, str) and c.isidentifier())
                for n in scope.co_names or ():
                    if n in g and n not in data and n not in MACHINERY_DUNDERS:
                        excluded.add((id(g), n))
        result = (functions, frozenset(excluded), frozenset(names), frozenset(written))
        self._class_code_cache[cls] = result
        return result

    def _class_layout(self, cls: type) -> tuple[tuple[type, int, tuple[str, ...] | None, dict[str, str]], ...]:
        """``(base, size of its namespace, its data names, its set-loop
        leftovers)`` per user base of *cls* (`class_data_items`; None for an
        Enum; `set_loop_leftovers`), per class.

        Finding the bases and telling data from code costs far more than
        reading the values, and changes only when a name is added to or
        removed from a class, which the namespace sizes stand guard for.
        """
        cached = self._class_layout_cache.get(cls)
        if cached is not None and all(len(class_dict(base)) == size for base, size, _, _ in cached):
            return cached
        skip = self._class_code(cls)[3]
        layout = []
        for base in _user_bases(cls):
            if issubclass(type(base), enum.EnumMeta):
                layout.append((base, len(class_dict(base)), None, {}))
                continue
            names = tuple(label.split(".")[-1] for label, _ in class_data_items(base, skip, bases=[base]))
            layout.append((base, len(class_dict(base)), names, set_loop_leftovers(base, names)))
        result = tuple(layout)
        self._class_layout_cache[cls] = result
        return result

    def _class_data_items(self, cls: type) -> list[tuple[str, Any]]:
        """`class_data_items` of *cls*, read through its memoized layout."""
        items: list[tuple[str, Any]] = []
        for base, _, names, leftovers in self._class_layout(cls):
            prefix = class_qualname(base)
            if names is None:
                items.append((f"{prefix}.__members__", enum_members(base)))
                continue
            namespace = class_dict(base)
            for name in names:
                if name in namespace:
                    value = leftover_value(namespace, name, leftovers)
                    items.append((f"{prefix}.{name}", _data_value(value)))
        return items

    def class_data_digest(self, cls: type, only: str | None = None) -> tuple[str | None, list[str]]:
        """``(digest, unhashable labels)`` of *cls*'s class-level data
        (`class_data_items`), or of the one member *only*.

        A digest of immutable values is reused while every value is the same
        object, so an unchanged class of constants costs a scan, not a hash.
        A member that cannot be hashed is left out and named.
        """
        items = self._class_data_items(cls)
        if only is not None:
            items = [(label, value) for label, value in items if label == only]
        if not items:
            return None, []
        if only is None:
            entry = self._class_data_memo.get(cls)
            if (
                entry is not None
                and len(entry[0]) == len(items)
                and all(a[0] == b[0] and a[1] is b[1] for a, b in zip(entry[0], items))
            ):
                return entry[1], []
        unhashable: list[str] = []
        try:
            stabilized = {
                label: stabilize_for_global_hash(value, self._values.data_callable_identity) for label, value in items
            }
            digest = self._args.hash_payload((stabilized,), {})
        except (TypeError, pickle.PicklingError, AttributeError, OverflowError, ValueError):
            kept: dict[str, str] = {}
            for label, value in items:
                try:
                    kept[label] = self._args.hash_payload(
                        (stabilize_for_global_hash(value, self._values.data_callable_identity),), {}
                    )
                except (TypeError, pickle.PicklingError, AttributeError, OverflowError, ValueError):
                    if not isinstance(value, SYNC_TYPES):
                        unhashable.append(label)
            if not kept:
                return None, unhashable
            digest = hashlib.sha256(repr(sorted(kept.items())).encode("utf-8")).hexdigest()
        if only is None and not unhashable and all(_kept_by_identity(value) for _, value in items):
            self._class_data_memo[cls] = (tuple(items), digest)
        return digest, unhashable

    def _warn_unhashable_class_data(
        self, func_name: str, labels: list[str], read_names: frozenset, reader: Any
    ) -> None:
        """Warn once per member that a class attribute the code reads could not be hashed."""
        reader_code = plain_getattr(reader, "__code__", None)
        if reader_code is not None:
            read_names = read_names | {n for scope in iter_code_scopes(reader_code) for n in scope.co_names or ()}
        for label in labels:
            if label.rsplit(".", 1)[-1] not in read_names:
                continue
            self._notices.warn_once(
                CashImpurityWarning,
                func_name,
                label,
                f"@cash.cache on {func_name}: reads the class attribute '{label}' whose "
                f"value could not be hashed, so changes to it will NOT invalidate the cache.",
                code="KEY-UNHASHABLE-GLOBAL",
                fix=UNHASHABLE_GLOBAL_FIX,
            )

    def fold_class_parts(
        self, cls: type, func: Callable, func_name: str, state_hash: str, owner_code: Any, seen: set
    ) -> str:
        """`ClassDataFold.class_parts` for a class the helper walk reached, into *state_hash*."""
        if not is_user_class(cls, own_package(func)):
            return state_hash
        parts = self.class_parts(cls, func_name, owner_code=owner_code, seen=seen)
        if not parts:
            return state_hash
        payload = ":".join(f"{n}={h}" for n, h in sorted(parts))
        return hashlib.sha256(f"{state_hash}:classes:{payload}".encode("utf-8")).hexdigest()
