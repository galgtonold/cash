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

A captured variable the function binds is one of the cells it closes over
(its ``co_freevars``), not one a function defined inside it shares with it,
which lives for one call only. A write ``# @cash:assume-safe`` waives (on its
line, alone above it, on its ``global`` / ``nonlocal`` line, or on the
``def`` line) is the user's word that a hit may skip it, as for a file
write: such a function is cached as before, and ``assume_safe=True`` on the
decorator waives them all.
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
from ..analysis.bytecode import DEREF_WRITES, GLOBAL_WRITES
from ..effect_observer import code_waivers, line_waived
from .closure_fold import iter_code_scopes

__all__ = ["unwaived_writes"]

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


#: ``code -> _Scan`` (`_scan`): the bytecode and the comments on its lines
#: are read once per code object.
_MEMO: dict[types.CodeType, _Scan] = {}
_MAX_MEMO = 4096


def unwaived_writes(functions: list[Any]) -> list[str]:
    """``"global N (line 7 of f.py)"`` for each module global or captured
    variable one of *functions* (what a call runs,
    `FunctionRegistry.code_functions`) rebinds or deletes, sorted, leaving
    out what ``# @cash:assume-safe`` waives and a pure counter (a name none
    of them reads except to move it on: the module docstring)."""
    scans: list[_Scan] = []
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
        scans.append(found)
    dynamic = any(scan.dynamic for scan in scans)
    read: set[str] = set()
    for scan in scans:
        read.update(scan.reads)
    return sorted({what for scan in scans for name, what in scan.writes if dynamic or name in read})


def _scan(code: types.CodeType) -> _Scan:
    whole = code_waivers(code)
    waived_all = whole is not None and whole[1]
    shared = frozenset(code.co_freevars) - frozenset(code.co_cellvars)
    writes: list[tuple[str, str]] = []
    reads: set[str] = set()
    dynamic = False
    for scope in iter_code_scopes(code):
        instructions = list(dis.get_instructions(scope))
        counters = _counter_loads(instructions)
        line = scope.co_firstlineno
        for index, ins in enumerate(instructions):
            if ins.positions is not None and ins.positions.lineno:
                line = ins.positions.lineno
            if ins.opname in _NAME_READS and isinstance(ins.argval, str):
                if index not in counters:
                    reads.add(ins.argval)
                if ins.argval in (
                    _DYNAMIC_ATTRS if "ATTR" in ins.opname or ins.opname == "LOAD_METHOD" else _DYNAMIC_NAMES
                ):
                    dynamic = True
                continue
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
            writes.append((ins.argval, f"{kind} {ins.argval} (line {line} of {scope.co_filename})"))
    return _Scan(tuple(dict.fromkeys(writes)), frozenset(reads), dynamic)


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
