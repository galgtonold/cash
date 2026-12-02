"""The classes and functions a class's or function's type annotations name.

An annotation is not always inert. Pydantic validates a field ``b: B`` by
running ``B``'s validators; anything built on ``typing.get_type_hints``
(cattrs, dacite, FastAPI, a builder of your own) constructs ``B`` from ``A``'s
hints. ``B`` is then named nowhere in the code that runs, and editing it served
a result from before the edit.

So what an annotation names is followed like code a body loads: a hint that
never runs costs a recompute when its class is edited, never a stale value.
A string annotation is resolved by name in the owner's module, generics are
walked through ``typing.get_args``, and a name that resolves to nothing is
skipped. A broken ``__annotations__`` or ``__annotate__`` counts as none; any
other error propagates, so the call that asked runs uncached.
"""

from __future__ import annotations

import inspect
import re
import sys
import types
import typing
from typing import Any

from ._type_memo import class_dict, class_mro
from ._user_attrs import hooked_class, named_attr, plain_getattr

_DOTTED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


try:  # Python 3.14+; resolved once, a failed import costs ~40us per try
    import annotationlib as _annotationlib
except ImportError:
    _annotationlib = None


def signature_of(obj: Any, *, follow_wrapped: bool = True) -> inspect.Signature:
    """``inspect.signature(obj)``, its annotations not evaluated past what
    resolves. From Python 3.14 a function's annotations are evaluated when
    asked for (PEP 649), and ``inspect.signature`` asks: one naming a class
    imported only under ``TYPE_CHECKING`` raised `NameError` from caching
    the function. There a name that resolves to nothing stands as an
    ``annotationlib.ForwardRef``; what resolves is what it was. Before 3.14
    the annotations were evaluated, or kept as strings, when the function
    was made, and this is ``inspect.signature``."""
    if _annotationlib is None:
        return inspect.signature(obj, follow_wrapped=follow_wrapped)
    return inspect.signature(obj, follow_wrapped=follow_wrapped, annotation_format=_annotationlib.Format.FORWARDREF)


def string_annotations(obj: Any) -> dict[str, str]:
    """From Python 3.14, *obj*'s annotations as the source writes them
    (``annotationlib.Format.STRING``), as ``from __future__ import
    annotations`` keeps them; before it, or when they cannot be had, none."""
    if _annotationlib is None:
        return {}
    try:
        found = _annotationlib.get_annotations(obj, format=_annotationlib.Format.STRING)
    except Exception:  # noqa: BLE001 - a broken __annotate__ is not ours to raise
        return {}
    return {name: text for name, text in found.items() if isinstance(text, str)}


def _raw_annotations(owner: Any) -> dict:
    """*owner*'s own annotations, unevaluated where the runtime allows it."""
    if _annotationlib is not None:
        try:
            if hooked_class(owner):
                return _class_annotations(owner)
            return dict(_annotationlib.get_annotations(owner, format=_annotationlib.Format.FORWARDREF))
        except Exception:  # noqa: BLE001 - a broken __annotate__ is not ours to raise
            return {}
    try:
        if isinstance(owner, type):
            found = class_dict(owner).get("__annotations__", {})
        else:
            found = plain_getattr(owner, "__annotations__", {})
        return dict(found) if isinstance(found, dict) else {}
    except Exception:  # noqa: BLE001 - a broken __annotations__ is not ours to raise
        return {}


def _class_annotations(owner: type) -> dict:
    """What ``annotationlib.get_annotations(owner, format=FORWARDREF)``
    gives for a class whose metaclass hooks its lookups, read through
    ``type``'s own descriptors: ``get_annotations`` asks the class for its
    ``__annotate__`` with ``getattr``, which runs the hook, and so does
    ``type``'s own ``__annotations__`` the first time it is read."""
    namespace = class_dict(owner)
    for name in ("__annotations__", "__annotations_cache__"):
        found = namespace.get(name)
        if isinstance(found, dict):
            return dict(found)
    annotate = _TYPE_ANNOTATE(owner)
    if annotate is None:
        return {}
    found = _annotationlib.call_annotate_function(annotate, _annotationlib.Format.FORWARDREF, owner=owner)
    return dict(found) if isinstance(found, dict) else {}


_TYPE_ANNOTATE = type.__dict__["__annotate__"].__get__ if "__annotate__" in type.__dict__ else None


def _module_namespace(owner: Any) -> dict:
    module = sys.modules.get(plain_getattr(owner, "__module__", None) or "")
    return vars(module) if module is not None else (plain_getattr(owner, "__globals__", None) or {})


def _resolve_string(text: str, namespace: dict) -> list[Any]:
    found = []
    for dotted in _DOTTED.findall(text):
        head, *rest = dotted.split(".")
        value = namespace.get(head)
        for attr in rest:
            if value is None:
                break
            value = named_attr(value, attr, None)
        if value is not None:
            found.append(value)
    return found


def _walk(value: Any, namespace: dict, out: list, seen: dict) -> None:
    """Add what *value* names to *out*. *seen* (key -> the object, held so its
    id is not reused) ends a cycle of string aliases (``A = "B"``, ``B = "A"``);
    everything else is a finite tree, walked whole, however deeply nested."""
    if value is None:
        return
    # Per namespace: the same text in another module can name another class,
    # and so can one alias (``typing`` caches ``List["B"]``) holding it.
    mark = (value if isinstance(value, str) else id(value), id(namespace))
    if mark in seen:
        return
    seen[mark] = value
    if isinstance(value, str):
        for resolved in _resolve_string(value, namespace):
            _walk(resolved, namespace, out, seen)
        return
    forward = getattr(value, "__forward_arg__", None)
    if isinstance(forward, str):
        _walk(forward, namespace, out, seen)
        return
    if issubclass(type(value), (type, types.FunctionType)):
        out.append(value)
        # A generic alias of a user class (`Box[int]`) is not a type; its
        # origin is. Plain classes have no args to walk.
        return
    try:
        origin = typing.get_origin(value)
        args = typing.get_args(value)
    except Exception:  # noqa: BLE001 - an alias typing cannot take apart has nothing to walk
        return
    if origin is not None:
        _walk(origin, namespace, out, seen)
    for arg in args:
        _walk(arg, namespace, out, seen)
    # `Annotated[int, AfterValidator(check)]`: the validator's function runs.
    func = getattr(value, "func", None)
    if type(func) is types.FunctionType:
        out.append(func)


def annotation_referents(obj: Any, is_user: Any = None) -> list[Any]:
    """Classes and functions named by *obj*'s annotations (see module doc).

    For a class: every class in its MRO, the parameter and return
    annotations of the methods they define, and a pydantic model's field
    annotations. For a function: its parameter and return annotations.
    *is_user*, when given, limits the classes walked to user code: a library
    base (pydantic's ``BaseModel``) annotates hundreds of its own methods. What
    is returned is unfiltered; the caller decides what is user code.
    """
    out: list[Any] = []
    seen: dict = {}
    # No blanket guard: what raises here is an object the key cannot see
    # through, and a key without what it names would serve an edit to it
    # stale. The caller's key build or helper walk runs the call uncached.
    if isinstance(obj, type):
        owners = []
        for base in class_mro(obj):
            if base is object or (is_user is not None and not is_user(base)):
                continue
            owners.append(base)
            for member in class_dict(base).values():
                if isinstance(member, property):
                    owners.extend(a for a in (member.fget, member.fset) if a is not None)
                    continue
                member = plain_getattr(member, "__func__", member)
                if type(member) is types.FunctionType:
                    owners.append(plain_getattr(member, "__wrapped__", member))
    else:
        obj = plain_getattr(obj, "__func__", obj)
        owners = [plain_getattr(obj, "__wrapped__", obj)]
    for owner in owners:
        namespace = _module_namespace(owner)
        for value in _raw_annotations(owner).values():
            _walk(value, namespace, out, seen)
    if isinstance(obj, type):
        fields = plain_getattr(obj, "model_fields", None)
        if isinstance(fields, dict):
            namespace = _module_namespace(obj)
            for info in fields.values():
                _walk(getattr(info, "annotation", None), namespace, out, seen)
                for meta in getattr(info, "metadata", ()) or ():
                    _walk(meta, namespace, out, seen)
    return out
