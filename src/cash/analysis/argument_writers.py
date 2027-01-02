"""Library functions that change an argument in place.

``heapq.heappush(heap, 3)`` pushes onto ``heap``; ``x = heapq.heappop(heap)``
pops from it, though its result is kept. The statement's text names no
method of ``heap``, so the method rules (`MUTATING_METHODS`) do not see the
change, and a cell run alone in a fresh kernel, with no run of the call to
go by, left it out: ``out = sorted(heap)`` gave ``[5]`` where Run All gives
``[3, 5]``.

Each function below is documented as changing the argument named, and
nothing else here is guessed:

* ``heapq``'s ``heappush``, ``heappop``, ``heapify``, ``heapreplace``,
  ``heappushpop`` and their ``_max`` forms change ``heap`` (the Python
  documentation of :mod:`heapq`: "Push the value item onto the heap",
  "Pop and return the smallest item from the heap", "Transform list x into
  a heap, in-place").
* ``bisect.insort``, ``insort_left`` and ``insort_right`` insert into ``a``
  ("Insert x in a in sorted order").
* ``random.shuffle`` shuffles ``x`` ("Shuffle the sequence x in place").
* numpy's ``copyto`` writes ``dst``, ``put``, ``putmask`` and
  ``fill_diagonal`` write ``a``, ``place`` writes ``arr`` (their numpy
  docstrings: "Copies values from one array to another", "Replaces
  specified elements of an array", "Changes elements of an array", "This
  function modifies the input array in-place"), and ``numpy.random.shuffle``
  shuffles ``x`` ("Modify an array or sequence in-place").
* A method of ``list``, ``dict``, ``set`` or ``bytearray`` called through
  its class (``list.sort(xs)``, ``dict.update(d, e)``) changes its first
  argument as ``xs.sort()`` changes ``xs`` (`MUTATING_METHODS`).

A call is matched by how it is spelt: the module a name stands for is the
one the namespace holds under it, else the one an ``import`` of the
notebook binds to it (*imported*), so the runtime and the simulation, which
holds no module after a restart, decide the same call alike.
"""

from __future__ import annotations

import ast
import builtins
import sys
import types
from collections.abc import Mapping
from typing import Any

from .callee_effects import argument_roots, iterated_sources, statement_calls
from .mutations import MUTATING_METHODS

__all__ = ["import_aliases", "written_arguments"]

#: ``{module: {function: (position, keyword)}}``: the argument each changes.
_HEAP = ("heap", 0)
_ARGUMENT_WRITERS: dict[str, dict[str, tuple[str, int]]] = {
    "heapq": {
        name: _HEAP
        for name in (
            "heappush",
            "heappop",
            "heapify",
            "heapreplace",
            "heappushpop",
            "heappush_max",
            "heappop_max",
            "heapify_max",
            "heapreplace_max",
            "heappushpop_max",
            "_heappush_max",
            "_heappop_max",
            "_heapify_max",
            "_heapreplace_max",
            "_heappushpop_max",
        )  # fmt: skip
    },
    "bisect": {name: ("a", 0) for name in ("insort", "insort_left", "insort_right")},
    "random": {"shuffle": ("x", 0)},
    "numpy": {
        "copyto": ("dst", 0),
        "put": ("a", 0),
        "putmask": ("a", 0),
        "place": ("arr", 0),
        "fill_diagonal": ("a", 0),
    },
    "numpy.random": {"shuffle": ("x", 0)},
}

#: The builtin classes whose mutating methods, called through the class,
#: change their first argument.
_CONTAINER_CLASSES = frozenset({"list", "dict", "set", "bytearray"})


def import_aliases(tree: ast.AST | None) -> dict[str, str]:
    """``{name: dotted}`` for each top-level ``import`` of *tree*:
    ``np`` -> ``numpy`` for ``import numpy as np``, ``heappush`` ->
    ``heapq.heappush`` for ``from heapq import heappush``. Relative imports
    and ``*`` bind nothing here."""
    found: dict[str, str] = {}
    for node in tree.body if isinstance(tree, ast.Module) else ():
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname is not None:
                    found[alias.asname] = alias.name
                else:
                    top = alias.name.partition(".")[0]
                    found[top] = top
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                if alias.name != "*":
                    found[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return found


def written_arguments(
    tree: ast.AST | None,
    namespace: Mapping[str, Any],
    imported: Mapping[str, str] | None = None,
) -> frozenset[str]:
    """The variables *tree*'s calls hand, as the argument they change, to a
    library function of `_ARGUMENT_WRITERS` or to a container's mutating
    method called through its class: ``heap`` of ``heapq.heappush(heap,
    3)``, of ``x = hq.heappop(heap)`` below ``import heapq as hq`` and of
    ``list.sort(heap)``; ``state`` of ``heapq.heappush(state['h'], 3)``.
    Not the calls in a loop's or a branch's body, which the structure owns,
    nor in a ``def`` or a lambda, which run when called."""
    if tree is None:
        return frozenset()
    calls = statement_calls(tree, control_bodies=False)
    if not calls:
        return frozenset()
    found: set[str] = set()
    iterated: dict[str, frozenset[str]] | None = None
    for call in calls:
        spot = _written_spot(call.func, namespace, imported or {})
        if spot is None:
            continue
        keyword, position = spot
        arg: ast.expr | None = None
        if position < len(call.args) and not any(isinstance(a, ast.Starred) for a in call.args[: position + 1]):
            arg = call.args[position]
        else:
            arg = next((kw.value for kw in call.keywords if kw.arg == keyword), None)
        if arg is None:
            continue
        root = arg
        while isinstance(root, (ast.Attribute, ast.Subscript)):
            root = root.value
        if not isinstance(root, ast.Name):
            continue  # a new object (``sorted(h)``), which no name holds
        if iterated is None:
            iterated = iterated_sources(tree)
        found |= argument_roots(arg, iterated)
    return frozenset(found)


def _written_spot(func: ast.expr, namespace: Mapping[str, Any], imported: Mapping[str, str]) -> tuple[str, int] | None:
    """The argument the callee *func* changes, as ``(keyword, position)``,
    or None when it is not one of `_ARGUMENT_WRITERS`."""
    dotted = _dotted(func)
    if dotted is None:
        return None
    head, _, rest = dotted.partition(".")
    if rest and head in _CONTAINER_CLASSES and "." not in rest and _is_builtin(head, namespace, imported):
        return ("", 0) if rest in MUTATING_METHODS else None
    module = _module_of(head, namespace, imported, attribute=bool(rest))
    if module is None:
        return None
    full = f"{module}.{rest}" if rest else module
    owner, _, name = full.rpartition(".")
    return _ARGUMENT_WRITERS.get(owner, {}).get(name)


def _dotted(func: ast.expr) -> str | None:
    """``heapq.heappush`` for the callee ``heapq.heappush``; None for one
    that is not a name or attributes of a name."""
    parts: list[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name):
        return None
    parts.append(func.id)
    return ".".join(reversed(parts))


def _module_of(head: str, namespace: Mapping[str, Any], imported: Mapping[str, str], *, attribute: bool) -> str | None:
    """What the name *head* stands for, dotted: the module the namespace
    holds under it (``numpy`` for ``np``), a function it holds as its module
    does (``heapq.heappush`` for ``heappush``), else what an import of the
    notebook binds to it, else *head* when it names a module of the table
    itself (``heapq``) and the namespace holds nothing else under it. With
    *attribute*, *head* is called through an attribute, which only a module
    can stand for here."""
    value = namespace.get(head, _MISSING)
    if value is not _MISSING:
        if type(value) is types.ModuleType:
            name = vars(value).get("__name__")
            return name if isinstance(name, str) else None
        return None if attribute else _writer_held(value)
    dotted = imported.get(head)
    if dotted is not None:
        return dotted
    return head if head in _ARGUMENT_WRITERS else None


def _writer_held(value: Any) -> str | None:
    """``heapq.heappush`` when *value* is the very function a module of
    `_ARGUMENT_WRITERS` holds under one of its names; else None."""
    for module_name, names in _ARGUMENT_WRITERS.items():
        module = sys.modules.get(module_name)
        if module is None:
            continue
        held = vars(module)
        for name in names:
            found = held.get(name, _MISSING)
            if found is value or (found is not _MISSING and _same_bound_method(found, value)):
                return f"{module_name}.{name}"
    return None


def _same_bound_method(a: Any, b: Any) -> bool:
    """Bound methods made apart from one another (``random.shuffle``, a
    method of the module's hidden ``Random``) are equal, not one object."""
    if type(a) is not types.MethodType or type(b) is not types.MethodType:
        return False
    return a.__func__ is b.__func__ and a.__self__ is b.__self__


def _is_builtin(head: str, namespace: Mapping[str, Any], imported: Mapping[str, str]) -> bool:
    """Whether *head* is the builtin class of that name, unshadowed."""
    value = namespace.get(head, _MISSING)
    if value is not _MISSING:
        return value is vars(builtins).get(head)
    return head not in imported


_MISSING = object()
