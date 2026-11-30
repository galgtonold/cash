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
import types
from typing import Any

from .._user_attrs import plain_getattr
from ..analysis.bytecode import DEREF_WRITES, GLOBAL_WRITES
from ..effect_observer import code_waivers, line_waived
from .closure_fold import iter_code_scopes

__all__ = ["unwaived_writes"]

#: ``code -> its unwaived writes`` (`_writes_of`): the bytecode and the
#: comments on its lines are read once per code object.
_MEMO: dict[types.CodeType, tuple[str, ...]] = {}
_MAX_MEMO = 4096


def unwaived_writes(functions: list[Any]) -> list[str]:
    """``"global N (line 7 of f.py)"`` for each module global or captured
    variable one of *functions* (what a call runs,
    `FunctionRegistry.code_functions`) rebinds or deletes, sorted, leaving
    out what ``# @cash:assume-safe`` waives."""
    found: set[str] = set()
    for fn in functions:
        target = plain_getattr(fn, "__func__", fn)
        code = plain_getattr(target, "__code__", None)
        if type(code) is not types.CodeType:
            continue
        writes = _MEMO.get(code)
        if writes is None:
            writes = _writes_of(code)
            if len(_MEMO) >= _MAX_MEMO:
                _MEMO.clear()
            _MEMO[code] = writes
        found.update(writes)
    return sorted(found)


def _writes_of(code: types.CodeType) -> tuple[str, ...]:
    whole = code_waivers(code)
    if whole is not None and whole[1]:
        return ()
    shared = frozenset(code.co_freevars) - frozenset(code.co_cellvars)
    out: list[str] = []
    for scope in iter_code_scopes(code):
        line = scope.co_firstlineno
        for ins in dis.get_instructions(scope):
            if ins.positions is not None and ins.positions.lineno:
                line = ins.positions.lineno
            if ins.opname in GLOBAL_WRITES:
                kind = "global"
            elif ins.opname in DEREF_WRITES and ins.argval in shared and ins.argval in scope.co_freevars:
                kind = "nonlocal"
            else:
                continue
            if _waived(scope, code, kind, ins.argval, line):
                continue
            out.append(f"{kind} {ins.argval} (line {line} of {scope.co_filename})")
    return tuple(dict.fromkeys(out))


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
