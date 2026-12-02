"""A code object's instructions, read straight from ``co_code``.

``dis.get_instructions`` builds an ``Instruction`` per instruction, with a
label map, line numbers, positions and a printable ``argrepr`` nobody here
reads: about 2.5 us an instruction, and cash scans the code of every
statement it runs and of every function a call reaches. `instructions`
reads the same bytes in one loop, about a tenth of that, and gives each
instruction's ``(opname, argval)`` as ``dis`` does: the same instructions
in the same order (``EXTENDED_ARG`` included, inline ``CACHE`` entries
skipped), every ``EXTENDED_ARG`` prefix folded into the argument after
it, and the same ``argval`` -- the constant, the name (``LOAD_GLOBAL``'s
and ``LOAD_ATTR``'s index shifted past its flag bit), the
variable or pair of variables, the comparison, the jump target.

The decoding is built once from ``dis``'s own tables (which opcodes take an
argument, how many cache entries each has, which table the argument
indexes), so it follows the running Python. A test compares it with
``dis.get_instructions`` over the code of the standard library.
"""

from __future__ import annotations

import dis
import opcode
import sys
import types
from typing import Any

from .. import _weak
from .._memo import PARSED_SOURCES, LruMemo

_V = sys.version_info[:2]

#: Instructions callers ask `argvals` for.
NAME_LOADS = frozenset({"LOAD_GLOBAL", "LOAD_NAME"})
GLOBAL_WRITES = frozenset({"STORE_GLOBAL", "DELETE_GLOBAL"})
DEREF_WRITES = frozenset({"STORE_DEREF", "DELETE_DEREF"})

#: How an argument is resolved into ``argval`` (`_KIND`).
_RAW, _CONST, _NAME, _JREL, _JABS, _LOCAL, _PAIR, _COMPARE, _FORMAT, _CONVERT = range(10)

_ALL_OPNAME: list[str] = list(getattr(dis, "_all_opname", dis.opname))
_ALL_OPMAP: dict[str, int] = dict(getattr(dis, "_all_opmap", dis.opmap))
_DEOPTMAP: dict[str, str] = dict(getattr(dis, "deoptmap", {}) or {})
_EXTENDED_ARG = dis.EXTENDED_ARG
_INT_OVERFLOW = getattr(dis, "_INT_OVERFLOW", 2**32)


def _deop(op: int) -> int:
    name = _ALL_OPNAME[op]
    return _ALL_OPMAP[_DEOPTMAP[name]] if name in _DEOPTMAP else op


def _cache_entries(op: int) -> int:
    size = getattr(dis, "_get_cache_size", None)
    if size is not None:
        return size(_ALL_OPNAME[op])
    return dis._inline_cache_entries[op]  # type: ignore[attr-defined]


def _has_arg(op: int) -> bool:
    return op in opcode.hasarg


def _kind(op: int) -> tuple[int, int]:
    """``(kind, shift)`` of *op*'s argument, in the order ``dis`` asks."""
    name = _ALL_OPNAME[op]
    if op in dis.hasconst:
        return _CONST, 0
    if op in dis.hasname:
        if name in ("LOAD_GLOBAL", "LOAD_ATTR"):
            return _NAME, 1
        if name == "LOAD_SUPER_ATTR":
            return _NAME, 2
        return _NAME, 0
    if _V >= (3, 13):
        if op in dis.hasjump or op in dis.hasexc:
            return (_JABS, 0) if op in dis.hasjabs else (_JREL, 0) if op in dis.hasjrel else (_RAW, 0)
        if name in (
            "LOAD_FAST_LOAD_FAST",
            "LOAD_FAST_BORROW_LOAD_FAST_BORROW",
            "STORE_FAST_LOAD_FAST",
            "STORE_FAST_STORE_FAST",
        ):
            return _PAIR, 0
        if op in dis.haslocal or op in dis.hasfree:
            return _LOCAL, 0
        if op in dis.hascompare:
            return _COMPARE, 5
        if name == "CONVERT_VALUE":
            return _CONVERT, 0
        return _RAW, 0
    if op in dis.hasjabs:
        return _JABS, 0
    if op in dis.hasjrel:
        return _JREL, 0
    if op in dis.haslocal or op in dis.hasfree:
        return _LOCAL, 0
    if op in dis.hascompare:
        return _COMPARE, 4
    if name == "FORMAT_VALUE":
        return _FORMAT, 0
    return _RAW, 0


def _backward(op: int) -> bool:
    is_backward = getattr(dis, "_is_backward_jump", None)
    return bool(is_backward(op)) if is_backward is not None else False


# Per byte value: what ``co_code`` can hold. Opcodes above 255 are pseudo
# instructions the compiler removes before the bytes are written.
_OPNAME = [_ALL_OPNAME[op] for op in range(256)]
_DEOP = [_deop(op) for op in range(256)]
_CACHES = [_cache_entries(_DEOP[op]) for op in range(256)]
_HASARG = [_has_arg(_DEOP[op]) for op in range(256)]
_KINDS = [_kind(_DEOP[op]) for op in range(256)]
_BACKWARD = [_backward(_DEOP[op]) for op in range(256)]
#: Bytes a relative jump counts from past its own unit: the cache entries
#: after it.
_JUMP_CACHES = [2 * _CACHES[op] for op in range(256)]
_CMP_OP = tuple(dis.cmp_op)
_FORMAT_CONVERTERS = getattr(dis, "FORMAT_VALUE_CONVERTERS", ())
_CONVERTED = (None, str, repr, ascii)


def instructions(code: types.CodeType) -> list[tuple[str, Any]]:
    """``[(ins.opname, ins.argval) for ins in dis.get_instructions(code)]``,
    read from ``co_code`` in one loop. *code* only, not its nested code."""
    return list(_scanned(code))


#: ``id(code) -> (weak reference to the code, its instructions)``: a code
#: object cannot change, so neither can what `_scan` reads from it. A fresh
#: process's first calls read each helper's code three times or more (the
#: globals it reads, writes and reaches by name, the modules it reads and
#: imports): 772 scans of 138 code objects for nilearn's ``resample_img``.
_SCANS: LruMemo[int, tuple[Any, tuple[tuple[str, Any], ...]]] = LruMemo(PARSED_SOURCES)


def _scanned(code: types.CodeType) -> tuple[tuple[str, Any], ...]:
    """Every instruction of *code* (`_scan`), read once per code object (`_SCANS`)."""
    held = _SCANS.get(id(code))
    if held is not None and held[0]() is code:
        return held[1]
    found = tuple(_scan(code))
    try:
        _SCANS[id(code)] = (_weak.ref(code), found)
    except TypeError:  # an object passing for code that takes no weak reference: not kept
        pass
    return found


def _scan(code: types.CodeType) -> list[tuple[str, Any]]:
    """`instructions`, read from ``co_code``."""
    raw = code.co_code
    consts = code.co_consts
    names = code.co_names
    varname = code._varname_from_oparg  # type: ignore[attr-defined]
    opnames, deops, caches_of, hasarg, kinds = _OPNAME, _DEOP, _CACHES, _HASARG, _KINDS
    out: list[tuple[str, Any]] = []
    append = out.append
    extended = 0
    caches = 0
    for i in range(0, len(raw), 2):
        if caches:
            caches -= 1
            continue
        op = raw[i]
        deop = deops[op]
        caches = caches_of[deop]
        if not hasarg[deop]:
            extended = 0
            append((opnames[op], None))
            continue
        arg = raw[i + 1] | extended
        if deop == _EXTENDED_ARG:
            extended = arg << 8
            if extended >= _INT_OVERFLOW:
                extended -= 2 * _INT_OVERFLOW
        else:
            extended = 0
        kind, shift = kinds[deop]
        if kind == _NAME:
            argval: Any = names[arg >> shift]
        elif kind == _RAW:
            argval = arg
        elif kind == _LOCAL:
            argval = varname(arg)
        elif kind == _CONST:
            argval = consts[arg]
        elif kind == _JREL:
            argval = i + 2 + (-arg if _BACKWARD[deop] else arg) * 2 + _JUMP_CACHES[deop]
        elif kind == _PAIR:
            argval = (varname(arg >> 4), varname(arg & 15))
        elif kind == _COMPARE:
            argval = _CMP_OP[arg >> shift]
        elif kind == _JABS:
            argval = arg * 2
        elif kind == _FORMAT:
            argval = (_FORMAT_CONVERTERS[arg & 0x3][0], bool(arg & 0x4))
        else:  # _CONVERT
            argval = _CONVERTED[arg]
        append((opnames[op], argval))
    return out


#: The ``IMPORT_NAME`` opcode, as a byte string to look for.
_IMPORT_NAME = bytes([dis.opmap["IMPORT_NAME"]])
_CONSTANT_LOADS = ("LOAD_CONST", "LOAD_SMALL_INT")


def imports_of(code: types.CodeType) -> list[tuple[int, str, tuple[str, ...]]]:
    """``(level, module, from-list)`` for each import *code* makes, in
    order: ``(0, "sklearn", ("linear_model",))`` for ``from sklearn import
    linear_model``, ``(1, "helper", ("scale",))`` for ``from .helper import
    scale``, ``(0, "os.path", ())`` for ``import os.path``. *code* only, not
    its nested code. The one reading of an import for the decorator's key
    and the notebook's.

    ``IMPORT_NAME`` takes its level and from-list from the two constants
    loaded just before it. Past 255 names or constants an ``EXTENDED_ARG``
    prefix stands between them, its argument already folded into the
    instruction after it: left in, the level and the from-list went unread,
    a relative import read as absolute and its from-list was lost.
    """
    # Most code imports nothing: a scan of the opcode bytes (every other
    # byte of ``co_code``, which holds no specialised or instrumented
    # opcode) rules it out before the instructions are decoded.
    if not code.co_names or _IMPORT_NAME not in code.co_code[::2]:
        return []
    ins = [i for i in instructions(code) if i[0] != "EXTENDED_ARG"]
    found: list[tuple[int, str, tuple[str, ...]]] = []
    for k, (opname, module) in enumerate(ins):
        if opname != "IMPORT_NAME" or not isinstance(module, str):
            continue
        level: Any = 0
        fromlist: Any = None
        if k >= 2 and ins[k - 2][0].startswith(_CONSTANT_LOADS) and ins[k - 1][0].startswith(_CONSTANT_LOADS):
            level, fromlist = ins[k - 2][1], ins[k - 1][1]
        names = tuple(item for item in fromlist if isinstance(item, str)) if isinstance(fromlist, tuple) else ()
        found.append((level if isinstance(level, int) else 0, module, names))
    return found


def opnames(code: types.CodeType) -> set[str]:
    """The names of the instructions *code* holds (not its nested code)."""
    raw = code.co_code
    found: set[int] = set()
    caches = 0
    deops, caches_of = _DEOP, _CACHES
    for i in range(0, len(raw), 2):
        if caches:
            caches -= 1
            continue
        op = raw[i]
        found.add(op)
        caches = caches_of[deops[op]]
    return {_OPNAME[op] for op in found}


def argvals(code: types.CodeType, wanted: frozenset[str]) -> list[Any]:
    """The ``argval`` of each instruction of *code* whose opname is in
    *wanted*, in order: ``[ins.argval for ins in dis.get_instructions(code)
    if ins.opname in wanted]``."""
    # From the code's instructions, read once (`_scanned`): an opname is
    # what each instruction is kept or left by, as ``dis`` names it.
    return [argval for name, argval in _scanned(code) if name in wanted]
