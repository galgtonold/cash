"""The module globals and captured variables a cached call rebinds.

``global N; N = N + 1`` or ``nonlocal n; n += 1`` in a cached function, or
in a helper or cached function it runs: plain Python reads the value the
last call left and returns another result every time, but the key leaves
a name the code writes out (it would move on every call,
`GlobalReads.read_global_data_names`, `CaptureAnalysis.written_freevars`),
so the first result was served for every later call and the counter
stopped. Keying the value alone would not do either: a hit skips the write,
so the next call, in this process or a new one, finds the value the
plain run would have moved on. Such a call runs uncached
(`KeyBuilder.resolve`), as plain Python does.

A pure counter is the exception: a name nothing the call runs reads except
as the left operand of an arithmetic rebinding of itself (``N += k``,
``N = N + k``, ``N = N - 1``; `_counter_loads`) cannot reach what the call
returns, so plain Python returns the same values whether the write runs or
not, and a hit skips only the write, as for any other warned side effect
(IMPURE-SCOPE-MUTATION from the purity report). Any other read of the name
by anything the call runs -- in the return, a condition, ``k`` of another
counter, an argument, a helper, a nested function -- or a way to reach it
by name at run time (``globals()``, ``vars``, ``getattr``, a frame's or a
function's globals, a cell's contents; `_DYNAMIC_NAMES`, `_DYNAMIC_ATTRS`)
runs the call uncached.

A lazy load is the other exception: a global every write of which sits
behind a test that it is unset (``if W is None: W = load()``; `lazy_init`).
Such a call is keyed by the global's value and cached while that value fails
every such test, since then no write can run, and runs uncached while the
global is unset (`KeyBuilder._lazy_loads`), so the load runs as in plain
Python. Code that may reach a global by a string, or ``setattr`` it, keeps
it an ordinary write.

A captured variable the function binds is one of the cells it closes over
(its ``co_freevars``), not one a function defined inside it shares with it,
which lives for one call only. A write ``# @cash:assume-safe`` waives (on its
line, alone above it, on its ``global`` / ``nonlocal`` line, or on the
``def`` line) is the user's word that a hit may skip it, as for a file
write: such a function is cached as before, and ``assume_safe=True`` on the
decorator waives them all.

A call that changes in place a module global or a captured object that the
code it runs also reads (``LOG.append(x); return len(LOG)``,
``M[k] = M.get(k, 0) + 1``, ``if x in SEEN: ...; SEEN.add(x)``) is the
same wrong result: the key leaves out a global the body changes in place
(`GlobalReads.read_global_data_names`), and a hit skips the change, so the
first result was served for good. `inplace_changes_read` finds those, by
exact bytecode shapes (`_use`): a container method that changes it
(`MUTATING_METHODS`), an item or attribute stored or deleted, an augmented
assignment to one (a call counter, ``RUNS["n"] += 1``, whose read feeds
only the change). Every other load of the name is a read, a hand-off to a
call included, since cash cannot see what the callee does with it. A name
the code only changes and never reads (a list it logs to) stays cached: a
hit returns what plain Python returns, and skips the change, as
IMPURE-SIDE-EFFECTS says. A memo dict the function reads and fills is
treated as read: cash cannot tell it from a set of the values already seen
(``if x in SEEN: return False``), whose result does depend on it. The same
waivers keep it cached. Globals holding a module or a class are left to
their own checks (`class_writes`), and only the user's code is read.
"""

from __future__ import annotations

import dis
import linecache
import re
import sys
import types
from dataclasses import dataclass
from typing import Any

from .._user_attrs import plain_getattr
from ..analysis.bytecode import DEREF_WRITES, GLOBAL_WRITES, instructions
from ..analysis.mutations import MUTATING_METHODS
from ..diagnostics import shown_filename
from ..effect_observer import code_waivers, line_waived
from ..install_paths import is_user_code_file
from ..loaded_code import loaded_code_matches_disk
from .closure_fold import iter_code_scopes
from .lazy_init import lazy_gates

__all__ = [
    "SCOPE_WRITE_FIX",
    "inplace_changes_read",
    "inplace_message",
    "lazy_loads",
    "reads_name",
    "unwaived_writes",
]

#: Loads that read a name: a module global or builtin, a cell, an attribute.
_NAME_READS = frozenset(
    {
        "LOAD_GLOBAL",
        "LOAD_NAME",
        "LOAD_DEREF",
        "LOAD_CLASSDEREF",
        "LOAD_FROM_DICT_OR_DEREF",
        "LOAD_FROM_DICT_OR_GLOBALS",
        "LOAD_ATTR",
        "LOAD_METHOD",
        "LOAD_SUPER_ATTR",
        "IMPORT_FROM",
    }
)
#: Names that reach a global or a cell by a string at run time: a call
#: that reads one of them reads every name it rebinds.
_DYNAMIC_NAMES = frozenset({"globals", "vars", "locals", "eval", "exec", "getattr", "__import__"})
_DYNAMIC_ATTRS = frozenset(
    {"__dict__", "__globals__", "__closure__", "cell_contents", "f_globals", "f_locals", "_getframe", "modules"}
)
#: What may stand for ``k`` in ``N = N <op> k``: one plain load, pushing one
#: value and running no code of the user's.
_OPERAND_LOADS = frozenset(
    {
        "LOAD_CONST",
        "LOAD_SMALL_INT",
        "LOAD_FAST",
        "LOAD_FAST_BORROW",
        "LOAD_FAST_CHECK",
        "LOAD_GLOBAL",
        "LOAD_NAME",
        "LOAD_DEREF",
    }
)
#: ``BINARY_OP`` arithmetic, plain and augmented (not 3.14's subscript).
_ARITHMETIC = frozenset({"+", "-", "*", "/", "//", "%", "**", "<<", ">>", "&", "|", "^", "@"})
_ARITHMETIC |= frozenset(op + "=" for op in _ARITHMETIC)
#: ``LOAD_GLOBAL``'s low bit pushes a NULL for a call from 3.11 on.
_GLOBAL_NULL_BIT = sys.version_info >= (3, 11)


@dataclass(frozen=True, slots=True)
class _Scan:
    """What one code object (and the codes nested in it) writes and reads."""

    #: ``(name, "global N (line 7 of f.py)")`` for each unwaived write.
    writes: tuple[tuple[str, str], ...]
    #: Names it reads other than as the left operand of their own counter.
    reads: frozenset[str]
    #: It can reach a name by a string at run time (`_DYNAMIC_NAMES`).
    dynamic: bool
    #: ``(name, gate, "global N (line 7 of f.py)")`` for each global its own
    #: body writes, unwaived, only as a lazy load (`lazy_init`).
    lazy: tuple[tuple[str, Any, str], ...] = ()
    #: It may rebind a global other than by its name: ``setattr``,
    #: ``delattr``, or an attribute store or delete named as one of `lazy`.
    rebinds_by_name: bool = False


#: ``code -> _Scan`` (`_scan`): the bytecode and the comments on its lines
#: are read once per code object.
_MEMO: dict[types.CodeType, _Scan] = {}
_MAX_MEMO = 4096
#: The opcode bytes of a write to a global or a cell. A scope whose
#: ``co_code`` holds none of them at an instruction's place (every other
#: byte; ``co_code`` holds no specialised opcode, and a cache entry's byte
#: that matches one only sends the scope the long way) writes neither.
_WRITE_BYTES = frozenset(dis.opmap[name] for name in GLOBAL_WRITES | DEREF_WRITES)
#: Calls that rebind an attribute, a module's global included, by a string.
_SETTERS = frozenset({"setattr", "delattr"})


def _scans(functions: list[Any]) -> list[tuple[Any, _Scan]]:
    out: list[tuple[Any, _Scan]] = []
    for fn in functions:
        target = plain_getattr(fn, "__func__", fn)
        code = plain_getattr(target, "__code__", None)
        if type(code) is not types.CodeType:
            continue
        found = _MEMO.get(code)
        if found is None:
            found = _scan(code)
            if len(_MEMO) >= _MAX_MEMO:
                _MEMO.clear()
            _MEMO[code] = found
        out.append((target, found))
    return out


def _lazy_allowed(scans: list[tuple[Any, _Scan]]) -> bool:
    """May a lazy load in *scans* stand apart from other writes: no code
    the call runs reaches a global by a string or rebinds one by
    attribute (`lazy_init`)."""
    return not any(scan.dynamic or scan.rebinds_by_name for _target, scan in scans)


def unwaived_writes(functions: list[Any]) -> list[str]:
    """``"global N (line 7 of f.py)"`` for each module global or captured
    variable one of *functions* (what a call runs,
    `FunctionRegistry.code_functions`) rebinds or deletes, sorted, leaving
    out what ``# @cash:assume-safe`` waives, a pure counter (a name none
    of them reads except to move it on: the module docstring) and a lazy
    load (`lazy_loads`)."""
    scans = _scans(functions)
    dynamic = any(scan.dynamic for _target, scan in scans)
    read: set[str] = set()
    for _target, scan in scans:
        read.update(scan.reads)
    found = {what for _target, scan in scans for name, what in scan.writes if dynamic or name in read}
    if not _lazy_allowed(scans) or any(not _matches_disk(target) for target, scan in scans if scan.lazy):
        found.update(what for _target, scan in scans for _name, _gate, what in scan.lazy)
    return sorted(found)


def lazy_loads(functions: list[Any]) -> list[tuple[dict, str, Any, str]]:
    """``(module globals, name, gate, "global N (line 7 of f.py)")`` for
    each global one of *functions* loads lazily (`lazy_init`), when
    `unwaived_writes` leaves those writes out: the call is keyed by the
    global's value and runs uncached while a load may run
    (`lazy_init.may_load`)."""
    scans = _scans(functions)
    if not _lazy_allowed(scans):
        return []
    out = []
    for target, scan in scans:
        if not scan.lazy:
            continue
        g = plain_getattr(target, "__globals__", None)
        if not isinstance(g, dict):
            continue
        out.extend((g, name, gate, what) for name, gate, what in scan.lazy)
    return out


#: Codes whose text on disk was found to be what runs (`_matches_disk`).
_ON_DISK: dict[types.CodeType, bool] = {}


def _matches_disk(target: Any) -> bool:
    """Is the text a lazy load was read from what *target* runs? Once
    true for a code object it stays true: its analysis was made then."""
    code = plain_getattr(target, "__code__", None)
    if code in _ON_DISK:
        return True
    try:
        ok = loaded_code_matches_disk(target)
    except Exception:  # noqa: BLE001 - fails closed: unread, the lazy load counts as a write
        return False
    if ok:
        if len(_ON_DISK) >= _MAX_MEMO:
            _ON_DISK.clear()
        _ON_DISK[code] = True
    return ok


def _scan(code: types.CodeType) -> _Scan:
    whole = code_waivers(code)
    waived_all = whole is not None and whole[1]
    shared = frozenset(code.co_freevars) - frozenset(code.co_cellvars)
    writes: list[tuple[str, str]] = []
    lazy: list[tuple[str, Any, str]] = []
    gates: dict[str, Any] | None = None
    attr_writes: set[str] = set()
    reads: set[str] = set()
    dynamic = setters = False
    for scope in iter_code_scopes(code):
        if _WRITE_BYTES.isdisjoint(scope.co_code[::2]):
            # No global or cell is written here, so no counter, no write and
            # no lazy load either: only what it reads and how, which the
            # opcode and argument alone say (`bytecode.instructions`, the
            # same instructions as `dis` builds, a tenth of the cost). Most
            # of what a call runs is such code.
            for opname, argval in instructions(scope):
                if opname in _NAME_READS and isinstance(argval, str):
                    reads.add(argval)
                    if argval in (_DYNAMIC_ATTRS if "ATTR" in opname or opname == "LOAD_METHOD" else _DYNAMIC_NAMES):
                        dynamic = True
                    if argval in _SETTERS and "ATTR" not in opname and opname != "LOAD_METHOD":
                        setters = True
                elif opname in ("STORE_ATTR", "DELETE_ATTR") and isinstance(argval, str):
                    attr_writes.add(argval)
            continue
        decoded = list(dis.get_instructions(scope))
        counters = _counter_loads(decoded)
        line = scope.co_firstlineno
        for index, ins in enumerate(decoded):
            if ins.positions is not None and ins.positions.lineno:
                line = ins.positions.lineno
            if ins.opname in _NAME_READS and isinstance(ins.argval, str):
                if index not in counters:
                    reads.add(ins.argval)
                if ins.argval in (
                    _DYNAMIC_ATTRS if "ATTR" in ins.opname or ins.opname == "LOAD_METHOD" else _DYNAMIC_NAMES
                ):
                    dynamic = True
                if ins.argval in _SETTERS and "ATTR" not in ins.opname and ins.opname != "LOAD_METHOD":
                    setters = True
                continue
            if ins.opname in ("STORE_ATTR", "DELETE_ATTR") and isinstance(ins.argval, str):
                attr_writes.add(ins.argval)
            if waived_all:
                continue
            if ins.opname in GLOBAL_WRITES:
                kind = "global"
            elif ins.opname in DEREF_WRITES and ins.argval in shared and ins.argval in scope.co_freevars:
                kind = "nonlocal"
            else:
                continue
            if _waived(scope, code, kind, ins.argval, line):
                continue
            what = f"{kind} {ins.argval} (line {line} of {shown_filename(scope.co_filename)})"
            if kind == "global" and scope is code:
                if gates is None:
                    gates = lazy_gates(code) or {}
                if ins.argval in gates:
                    lazy.append((ins.argval, gates[ins.argval], what))
                    continue
            writes.append((ins.argval, what))
    lazy_names = {name for name, _gate, _what in lazy}
    return _Scan(
        tuple(dict.fromkeys(writes)),
        frozenset(reads),
        dynamic,
        tuple(dict.fromkeys(lazy)),
        setters or bool(attr_writes & lazy_names),
    )


def _counter_loads(instructions: list[dis.Instruction]) -> frozenset[int]:
    """The indices of the loads of ``N`` in ``N = N <op> k`` / ``N <op>= k``:
    ``LOAD N; k; BINARY_OP <arithmetic>; STORE N`` with nothing between
    them that can jump or run code but one plain load for ``k``, so the
    value loaded goes nowhere but into ``N`` again. Any other shape, ``k
    <op> N`` included, is an ordinary read."""
    found: set[int] = set()
    for index, ins in enumerate(instructions):
        if ins.opname == "STORE_GLOBAL":
            loads: tuple[str, ...] = ("LOAD_GLOBAL", "LOAD_NAME")
        elif ins.opname == "STORE_DEREF":
            loads = ("LOAD_DEREF",)
        else:
            continue
        start = index - 1
        while start >= 0 and instructions[start].opname in ("NOP", "CACHE"):
            start -= 1
        if start < 1 or instructions[start].opname != "BINARY_OP" or instructions[start].argrepr not in _ARITHMETIC:
            continue
        before = [
            back
            for back in range(start - 1, max(start - 6, -1), -1)
            if instructions[back].opname not in ("NOP", "CACHE")
        ][:2]
        if len(before) != 2:
            continue
        operand, load = (instructions[back] for back in before)
        if not _plain_load(operand) or load.opname not in loads or load.argval != ins.argval:
            continue
        if not _plain_load(load) or any(instructions[i].is_jump_target for i in range(before[1] + 1, index + 1)):
            continue
        found.add(before[1])
    return frozenset(found)


def _plain_load(ins: dis.Instruction) -> bool:
    """One value pushed, no NULL beside it (a ``LOAD_GLOBAL`` set up for a call)."""
    if ins.opname not in _OPERAND_LOADS:
        return False
    return not (ins.opname == "LOAD_GLOBAL" and _GLOBAL_NULL_BIT and (ins.arg or 0) & 1)


def _waived(scope: types.CodeType, code: types.CodeType, kind: str, name: str, line: int) -> bool:
    """Does ``# @cash:assume-safe`` waive the write of *name* on *line*: on
    that line, on the ``def`` line of the code it is in, or on the line
    that declares *name* ``global`` / ``nonlocal``?"""
    found = code_waivers(scope)
    if found is not None and (found[1] or line in found[0]):
        return True
    filename = scope.co_filename
    if line_waived(filename, line):
        return True
    declared = re.compile(rf"^\s*{kind}\s+(?:\w+\s*,\s*)*{re.escape(name)}\b")
    first = code.co_firstlineno
    last = max((ln for _start, _end, ln in code.co_lines() if ln), default=first)
    for lineno in range(first, last + 1):
        if declared.match(linecache.getline(filename, lineno)) and line_waived(filename, lineno):
            return True
    return False


#: How to fix IMPURE-SCOPE-MUTATION for a call that runs uncached.
SCOPE_WRITE_FIX = (
    "pass the value in as an argument and return the new one; or, if a cache hit may skip "
    "the change and return what the first call returned, put `# @cash:assume-safe` on the line "
    "that makes it; @cash.cache(assume_safe=True) waives the whole function."
)


def inplace_message(func_name: str, what: str) -> str:
    """The IMPURE-SCOPE-MUTATION message for a call of *func_name* that
    changes *what* in place and reads it."""
    return (
        f"@cash.cache on {func_name}: it changes in place {what}, and also reads it. Plain Python "
        f"sees the change on the next call, which the cache key does not hold and a cache hit would "
        f"not make, so calls run uncached."
    )


#: Methods in `MUTATING_METHODS` whose result, or whether they raise,
#: depends on what the object holds: a call of one reads it too.
_READING_MUTATORS = frozenset({"pop", "popitem", "setdefault", "popleft", "remove"})
#: Loads that may make up a subscript's key (``M[k]``, ``M[a, b]``).
_KEY_LOADS = frozenset(
    {"LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_BORROW", "LOAD_CONST", "LOAD_SMALL_INT", "LOAD_DEREF", "LOAD_GLOBAL"}
)
_KEY_PAIR_LOADS = frozenset({"LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW"})
_SKIPPED_OPS = frozenset({"CACHE", "EXTENDED_ARG", "NOP"})
#: What a global or captured variable may hold whose changes other checks
#: judge: a module's attributes, a class's (`class_writes`), code.
_JUDGED_ELSEWHERE = (types.ModuleType, type, types.FunctionType, types.BuiltinFunctionType, types.MethodType)

#: ``code -> (its unwaived in-place changes as (kind, name, where), the
#: (kind, name) it reads)`` (`_inplace_of`).
_INPLACE_MEMO: dict[types.CodeType, tuple[tuple[tuple[str, str, str], ...], frozenset[tuple[str, str]]]] = {}


def inplace_changes_read(functions: list[Any]) -> list[str]:
    """``"global LOG (line 7 of f.py)"`` for each module global or captured
    object one of *functions* (what a call runs) changes in place, unwaived,
    when one of them also reads it; sorted. A global is told apart by the
    module it lives in, a captured variable by its cell."""
    found: list[tuple[Any, types.CodeType, tuple]] = []
    written: set[tuple[str, str]] = set()
    for fn in functions:
        target = plain_getattr(fn, "__func__", fn)
        code = plain_getattr(target, "__code__", None)
        if type(code) is not types.CodeType:
            continue
        uses = _INPLACE_MEMO.get(code)
        if uses is None:
            uses = _inplace_of(code) if is_user_code_file(code.co_filename) else ((), frozenset())
            if len(_INPLACE_MEMO) >= _MAX_MEMO:
                _INPLACE_MEMO.clear()
            _INPLACE_MEMO[code] = uses
        if uses[0] or uses[1]:
            found.append((target, code, uses))
            written.update((kind, name) for kind, name, _where in uses[0])
    if not written:
        return []
    changed: dict[tuple, str] = {}
    read: set[tuple] = set()
    for target, code, (writes, reads) in found:
        g = plain_getattr(target, "__globals__", None)
        cells = dict(zip(code.co_freevars, plain_getattr(target, "__closure__", None) or ()))
        for kind, name, where in writes:
            key = _target(kind, name, g, cells)
            if key is not None:
                changed.setdefault(key, where)
        for kind, name in reads & written:
            key = _target(kind, name, g, cells)
            if key is not None:
                read.add(key)
    return sorted(where for key, where in changed.items() if key in read)


def reads_name(fn: Any, kind: str, name: str) -> bool:
    """Does *fn*'s code read the global (*kind* ``"global"``) or captured
    variable (``"nonlocal"``) *name* other than to change it (`_use`)? False
    for code that is not the user's."""
    target = plain_getattr(fn, "__func__", fn)
    code = plain_getattr(target, "__code__", None)
    if type(code) is not types.CodeType:
        return False
    uses = _INPLACE_MEMO.get(code)
    if uses is None:
        uses = _inplace_of(code) if is_user_code_file(code.co_filename) else ((), frozenset())
        if len(_INPLACE_MEMO) >= _MAX_MEMO:
            _INPLACE_MEMO.clear()
        _INPLACE_MEMO[code] = uses
    return (kind, name) in uses[1]


def _target(kind: str, name: str, g: Any, cells: dict) -> tuple | None:
    """What *name* stands for in a function with globals *g* and closure
    *cells*: ``("global", id(module dict), name)`` or ``("cell", id(cell))``;
    None when it holds nothing, or a module, class or function, whose
    changes other checks judge."""
    if kind == "global":
        if not isinstance(g, dict) or name not in g:
            return None
        value = g[name]
        key: tuple = ("global", id(g), name)
    else:
        cell = cells.get(name)
        if cell is None:
            return None
        try:
            value = cell.cell_contents
        except ValueError:
            return None
        key = ("cell", id(cell))
    if issubclass(type(value), _JUDGED_ELSEWHERE):  # never `isinstance`: it may ask a metaclass
        return None
    return key


def _inplace_of(code: types.CodeType) -> tuple[tuple[tuple[str, str, str], ...], frozenset[tuple[str, str]]]:
    whole = code_waivers(code)
    if whole is not None and whole[1]:
        return (), frozenset()
    shared = frozenset(code.co_freevars) - frozenset(code.co_cellvars)
    writes: list[tuple[str, str, str]] = []
    reads: set[tuple[str, str]] = set()
    for scope in iter_code_scopes(code):
        ins = [i for i in dis.get_instructions(scope) if i.opname not in _SKIPPED_OPS]
        line = scope.co_firstlineno
        for k, op in enumerate(ins):
            if op.positions is not None and op.positions.lineno:
                line = op.positions.lineno
            if op.opname == "LOAD_GLOBAL":
                kind = "global"
            elif op.opname == "LOAD_DEREF" and op.argval in shared and op.argval in scope.co_freevars:
                kind = "nonlocal"
            else:
                continue
            name = op.argval
            changes, reads_it = _use(ins, k)
            if reads_it and not changes and _feeds_its_own_store(ins, k):
                reads_it = False
            if reads_it:
                reads.add((kind, name))
            if changes and not _waived(scope, code, kind, name, line):
                what = "global" if kind == "global" else "captured variable"
                writes.append((kind, name, f"{what} {name} (line {line} of {shown_filename(scope.co_filename)})"))
    return tuple(dict.fromkeys(writes)), frozenset(reads)


def _method_load(ins: dis.Instruction) -> bool:
    if ins.opname == "LOAD_METHOD":
        return True
    return ins.opname == "LOAD_ATTR" and bool((ins.arg or 0) & 1)


def _use(ins: list[dis.Instruction], k: int) -> tuple[bool, bool]:
    """``(changes it, reads it)`` for the value the load at *k* pushes.

    Changes: ``G.append(x)`` (`MUTATING_METHODS`; ``G.pop()`` reads too),
    ``G.a = v``, ``del G.a``, ``G[k] = v``, ``del G[k]`` with a key of plain
    loads, and ``G[k] += v`` / ``G.a += v``, whose read only feeds the
    change (a call counter ``RUNS["n"] += 1``). Anything
    else -- ``len(G)``, ``G[k]``, ``x in G``, ``G.get(k)``, ``h(G)``, ``G``
    stored as a value -- reads it."""
    if k + 1 >= len(ins):
        return False, True
    nxt = ins[k + 1]
    if nxt.opname in ("STORE_ATTR", "DELETE_ATTR"):
        return True, False
    if _method_load(nxt) and nxt.argval in MUTATING_METHODS:
        return True, nxt.argval in _READING_MUTATORS and not _result_dropped(ins, k + 1)
    if nxt.opname == "COPY" and nxt.arg == 1 and k + 2 < len(ins) and ins[k + 2].opname == "LOAD_ATTR":
        return True, False  # G.a += v: what it reads goes only into the change
    depth = 0
    j = k + 1
    while j < len(ins) and j <= k + 8:
        o = ins[j]
        if o.opname in _KEY_PAIR_LOADS:
            depth += 2
        elif o.opname in _KEY_LOADS and not (o.opname == "LOAD_GLOBAL" and (o.arg or 0) & 1):
            depth += 1
        elif o.opname == "BUILD_TUPLE" and 0 < (o.arg or 0) <= depth:
            depth -= (o.arg or 0) - 1
        else:
            break
        j += 1
    if depth == 1 and j < len(ins):
        if ins[j].opname in ("STORE_SUBSCR", "DELETE_SUBSCR"):
            return True, False
        if ins[j].opname == "COPY" and ins[j].arg == 2:
            return True, False  # G[k] += v: what it reads goes only into the change
    return False, True


#: What may lie between a read of a name and the store into it that its
#: value feeds, all in one expression (`_feeds_its_own_store`).
_EXPRESSION_OPS = frozenset(
    {
        "LOAD_ATTR",
        "LOAD_METHOD",
        "LOAD_CONST",
        "LOAD_SMALL_INT",
        "LOAD_FAST",
        "LOAD_FAST_CHECK",
        "LOAD_FAST_BORROW",
        "LOAD_FAST_LOAD_FAST",
        "LOAD_FAST_BORROW_LOAD_FAST_BORROW",
        "LOAD_DEREF",
        "LOAD_GLOBAL",
        "PUSH_NULL",
        "CALL",
        "CALL_KW",
        "KW_NAMES",
        "PRECALL",
        "BINARY_OP",
        "BINARY_SUBSCR",
        "UNARY_NEGATIVE",
        "UNARY_INVERT",
        "BUILD_TUPLE",
        "BUILD_LIST",
        "COPY",
        "SWAP",
    }
)


def _feeds_its_own_store(ins: list[dis.Instruction], k: int) -> bool:
    """Does the value the load at *k* reads go only into a store into the
    same name, within one expression: ``M[x] = M.get(x, 0) + 1``, a count
    whose read feeds only the change, as ``M[x] += 1`` does? Nothing
    between the read and the store may keep it (a local, a return, a
    branch): every instruction up to the store is a load, a call or an
    operator."""
    op = ins[k]
    for j in range(k + 1, min(len(ins), k + 40)):
        o = ins[j]
        if o.opname == op.opname and o.argval == op.argval:
            changes, reads_it = _use(ins, j)
            if not changes or reads_it or _method_load(ins[j + 1]):
                return False
            # the store that consumes it must come before anything else
            for m in range(j + 1, min(len(ins), j + 12)):
                if ins[m].opname in ("STORE_SUBSCR", "DELETE_SUBSCR", "STORE_ATTR", "DELETE_ATTR"):
                    return True
                if ins[m].opname not in _EXPRESSION_OPS:
                    return False
            return False
        if o.opname not in _EXPRESSION_OPS:
            return False
    return False


def _result_dropped(ins: list[dis.Instruction], m: int) -> bool:
    """Is the result of the method loaded at *m* (``G.setdefault(k, v)``)
    thrown away at once, its call a statement of its own?"""
    depth = 0
    for j in range(m + 1, min(len(ins), m + 40)):
        o = ins[j]
        try:
            depth += (
                dis.stack_effect(o.opcode, o.arg, jump=False)
                if o.opcode >= dis.HAVE_ARGUMENT
                else dis.stack_effect(o.opcode)
            )
        except ValueError:
            return False
        if o.opname.startswith("CALL") and depth < 0:
            return depth == -1 and j + 1 < len(ins) and ins[j + 1].opname == "POP_TOP"
        if depth < 0:
            return False
    return False
