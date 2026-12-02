"""Module globals a function loads lazily, and when a call cannot load one.

``global WORDS; if WORDS is None: WORDS = load(); return WORDS`` rebinds a
global it reads, which runs a cached call uncached (`scope_writes`): a hit
would skip the load and leave ``WORDS`` unset for every later reader. Here
that is the common way to load data once, and it is safe to cache in one
case: when the global already holds a value the guard does not reload.

A *lazy load* is a function whose every write of a global ``G`` is one
plain assignment (``G = ...`` or ``G = G or ...``) that
the code reaches only when a test of ``G`` on the way says it is unset:
inside ``if <test>:`` (or the ``else`` of the negated test), or after an
``if <negated test>:`` whose branch always returns or raises. A test is
``G is None``, ``G is SENTINEL`` (a global), ``not G``, ``G == c`` for an
atom or an empty literal ``c``, their negations, and ``and`` / ``or`` of
them; any other part of an ``and`` is left out (it can only make the
write rarer), and any other part of an ``or`` makes the write unknowable.

Every write of ``G`` the call runs is reached only through such a test,
read on ``G`` before the write. So when the value ``G`` holds before the
call fails the test of every write (`may_load` is False), no write of ``G``
can run: the first one would need a test to pass on that same value. The
call then only reads ``G``, which its key holds by value
(`GlobalReads.read_global_data_names` keys a lazily loaded global), and a
hit leaves ``G`` exactly as plain Python does. When ``G`` is unset, or the
test cannot be read without running code of the user's (``not G`` on an
instance of a class of theirs), the call runs uncached, so the load runs
as it does in plain Python. After a stored run cash checks that ``G`` is
still the object it was (`CallRunner._refuse_lazy_loads`), as a second line
against code it does not read.

Only module globals: a captured variable loaded the same way still runs
uncached. A call that may reach a global by a string (``globals()``,
``setattr``) treats a lazy load as any other write.
"""

from __future__ import annotations

import ast
import dis
import textwrap
import types
from typing import Any

from ..source_reading import getsourcelines

__all__ = ["Gate", "lazy_gates", "may_load"]

#: A test on a global, read off the code: ``("none", neg)``, ``("is",
#: neg, sentinel)``, ``("falsy", neg)``, ``("eq", neg, const)``, ``("any",
#: gates...)``, ``("all", gates...)``. ``neg`` flips the atom.
Gate = tuple

#: Types whose truth and ``==`` against an atom or an empty literal run no
#: code of the user's (exact types, never a subclass).
_PLAIN_TYPES = frozenset(
    {type(None), bool, int, float, complex, str, bytes, tuple, frozenset, list, dict, set, bytearray, range}
)
#: Constants ``G == c`` may compare with.
_ATOMS = (type(None), bool, int, float, complex, str, bytes)


def lazy_gates(code: types.CodeType) -> dict[str, Gate] | None:
    """``{name: gate}`` for each global *code*'s own body writes only as a
    lazy load, where *gate* is a test that holds of the global's value
    whenever one of those writes is reached; None when the source cannot be
    read. Nested functions and lambdas are not looked into: their writes
    live in their own code."""
    try:
        lines, _first = getsourcelines(code)
    except (OSError, TypeError, IndentationError, SyntaxError):
        return None
    try:
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except SyntaxError:
        return None
    node = next(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == code.co_name
        ),
        None,
    )
    if node is None:
        return None
    offset = code.co_firstlineno - min([node.lineno, *(d.lineno for d in node.decorator_list)])
    written = _store_lines(code)
    found: dict[str, list[Gate]] = {}
    refused: set[str] = set()
    for stmt, gates in _walk(node.body, ()):
        for name, lazy in _stores(stmt):
            if name not in written:
                continue
            if lazy is None:
                refused.add(name)
                continue
            gate = _conjoin([g for g in (*(_implied(t, pos, name, code) for t, pos in gates), lazy) if g])
            if gate is None:
                refused.add(name)
                continue
            found.setdefault(name, []).append(gate)
            # Every write the bytecode holds must be one of these: a line
            # with a store this walk did not see refuses the name.
            for line in range(stmt.lineno + offset, (stmt.end_lineno or stmt.lineno) + offset + 1):
                written[name].discard(line)
    out: dict[str, Gate] = {}
    for name, gates in found.items():
        if name in refused or written[name]:
            continue
        out[name] = gates[0] if len(gates) == 1 else ("any", *gates)
    return out


def _store_lines(code: types.CodeType) -> dict[str, set[int]]:
    """``{name: lines}`` of the ``STORE_GLOBAL`` / ``DELETE_GLOBAL`` in
    *code*'s own instructions."""
    out: dict[str, set[int]] = {}
    line = code.co_firstlineno
    for ins in dis.get_instructions(code):
        if ins.positions is not None and ins.positions.lineno:
            line = ins.positions.lineno
        if ins.opname in ("STORE_GLOBAL", "DELETE_GLOBAL"):
            out.setdefault(ins.argval, set()).add(line)
    return out


def _walk(body: list[ast.stmt], gates: tuple):
    """``(statement, gates)`` for each simple statement under *body*, with
    the tests ``(test, holds)`` known to have been read on the way to it."""
    known = gates
    for stmt in body:
        if isinstance(stmt, ast.If):
            yield stmt, known  # its test may store (a walrus): checked as a statement
            yield from _walk(stmt.body, (*known, (stmt.test, True)))
            yield from _walk(stmt.orelse, (*known, (stmt.test, False)))
            # Past an ``if`` one branch of which cannot end normally, the
            # other branch's test held.
            if _never_falls_through(stmt.body):
                known = (*known, (stmt.test, False))
            if stmt.orelse and _never_falls_through(stmt.orelse):
                known = (*known, (stmt.test, True))
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield stmt, known  # its name is bound here; its body is its own code
            continue
        children = [getattr(stmt, f, None) for f in ("body", "orelse", "finalbody")]
        handlers = getattr(stmt, "handlers", None) or []
        cases = getattr(stmt, "cases", None) or []
        if any(isinstance(c, list) for c in children) or handlers or cases:
            yield stmt, known  # the header (a ``for`` target, ``with ... as``)
            for child in children:
                if isinstance(child, list):
                    yield from _walk(child, known)
            for handler in handlers:
                yield handler, known
                yield from _walk(handler.body, known)
            for case in cases:
                yield case, known
                yield from _walk(case.body, known)
            continue
        yield stmt, known


def _never_falls_through(body: list[ast.stmt]) -> bool:
    return bool(body) and isinstance(body[-1], (ast.Return, ast.Raise))


def _stores(stmt: ast.AST):
    """``(name, gate or None)`` for each name *stmt* itself binds or
    deletes, not counting nested statements: a plain ``G = ...`` yields an empty gate ``()``; ``G = G or ...`` the gate
    that ``G`` is falsy; any other binding of a name, None."""
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        name = stmt.targets[0].id
        value = stmt.value
        if (
            isinstance(value, ast.BoolOp)
            and isinstance(value.op, ast.Or)
            and isinstance(value.values[0], ast.Name)
            and value.values[0].id == name
        ):
            yield name, ("falsy", False)
        else:
            yield name, ()
        yield from _bound_in(value)
        return
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        yield stmt.name, None
        # The header runs here: decorators, defaults, annotations, a
        # class's bases and keywords (a walrus in any of them binds in this
        # scope). The body is its own code, scanned as a nested scope.
        for field, value in ast.iter_fields(stmt):
            if field == "body":
                continue
            for part in value if isinstance(value, list) else [value]:
                if isinstance(part, ast.AST):
                    yield from _bound_in(part)
        return
    if isinstance(stmt, ast.If):
        yield from _bound_in(stmt.test)
        return
    # Everything else: every name it binds or deletes refuses the lazy load
    # (``G += 1``, ``del G``, ``for G in``, ``with x as G``, ``import m as G``,
    # ``except E as G``, a walrus), its nested statements left to `_walk`.
    for field, value in ast.iter_fields(stmt):
        if field in ("body", "orelse", "finalbody", "handlers", "cases"):
            continue
        for part in value if isinstance(value, list) else [value]:
            if isinstance(part, ast.AST):
                yield from _bound_in(part)
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        for alias in stmt.names:
            yield (alias.asname or alias.name).split(".")[0], None
    if isinstance(stmt, ast.ExceptHandler) and stmt.name:
        yield stmt.name, None


def _bound_in(node: ast.AST):
    """Every name *node* binds or deletes, each refusing a lazy load."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            yield sub.id, None
        elif isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name:
            yield sub.name, None
        elif isinstance(sub, ast.MatchMapping) and sub.rest:
            yield sub.rest, None


def _is_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Name) and node.id == name


def _const(node: ast.AST) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant) and type(node.value) in _ATOMS:
        return True, node.value
    if isinstance(node, ast.Tuple) and not node.elts:
        return True, ()
    if isinstance(node, ast.List) and not node.elts:
        return True, []
    if isinstance(node, ast.Dict) and not node.keys:
        return True, {}
    return False, None


def _implied(test: ast.AST, holds: bool, name: str, code: types.CodeType) -> Gate | None:
    """A gate on *name* that holds whenever *test* evaluated to *holds*,
    or None when *test* says nothing about it."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _implied(test.operand, not holds, name, code)
    if isinstance(test, ast.BoolOp):
        parts = [_implied(v, holds, name, code) for v in test.values]
        if isinstance(test.op, ast.And) == holds:
            # ``a and b`` held (or ``a or b`` did not): each part did.
            return _conjoin([p for p in parts if p is not None])
        # ``a or b`` held (or ``a and b`` did not): one of them did, and a
        # part that says nothing of the name leaves it unknowable.
        if any(p is None or p == ("unknown",) for p in parts):
            return ("unknown",)
        return ("any", *parts)
    if _is_name(test, name):
        return ("falsy", holds)
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        left, op, right = test.left, test.ops[0], test.comparators[0]
        if _is_name(right, name) and not _is_name(left, name):
            left, right = right, left
        if not _is_name(left, name):
            return None
        if isinstance(op, (ast.Is, ast.IsNot)):
            neg = isinstance(op, ast.IsNot) == holds
            if isinstance(right, ast.Constant) and right.value is None:
                return ("none", neg)
            if isinstance(right, ast.Name) and _global_name(right.id, code):
                return ("is", neg, right.id)
            return ("unknown",)
        if isinstance(op, (ast.Eq, ast.NotEq)):
            ok, value = _const(right)
            if ok:
                return ("eq", isinstance(op, ast.NotEq) == holds, value)
        return ("unknown",)
    return None


def _global_name(name: str, code: types.CodeType) -> bool:
    return name not in code.co_varnames and name not in code.co_cellvars and name not in code.co_freevars


def _conjoin(gates: list) -> Gate | None:
    gates = [g for g in gates if g and g != ("unknown",)]
    if not gates:
        return None
    return gates[0] if len(gates) == 1 else ("all", *gates)


def may_load(gate: Gate, value: Any, namespace: dict) -> bool | None:
    """Can a write behind *gate* run while the global holds *value*?
    False when the gate's test fails on it; True when it holds; None when
    reading it would run code of the user's, or a sentinel is not there."""
    kind = gate[0]
    if kind == "any":
        found = [may_load(g, value, namespace) for g in gate[1:]]
        return True if True in found else (None if None in found else False)
    if kind == "all":
        found = [may_load(g, value, namespace) for g in gate[1:]]
        return False if False in found else (None if None in found else True)
    if kind == "none":
        return (value is None) != gate[1]
    if kind == "is":
        if gate[2] not in namespace:
            return None
        return (value is namespace[gate[2]]) != gate[1]
    if type(value) not in _PLAIN_TYPES:
        return None
    if kind == "falsy":
        return (not value) != gate[1]
    if kind == "eq":
        const = gate[2]
        if not _plain_compare(value, const):
            return None
        return bool(value == const) != gate[1]
    return None


def _plain_compare(value: Any, const: Any) -> bool:
    """Does ``value == const`` compare without an element's ``__eq__``: an
    atom on either side, or an empty container on the right."""
    if type(value) in _ATOMS or type(const) in _ATOMS:
        return True
    return not const
