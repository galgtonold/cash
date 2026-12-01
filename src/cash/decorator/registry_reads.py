"""Which folds read cash's registry of cached functions, so that a new
registration leaves the others standing.

A registration (``cash.cache(f)``), the analysis of a cached function and
a pin of its own source change only the registry (`FunctionRegistry`, its
`GenerationDict` tables, its dependency graph, the pins of
`FunctionIdentity`). They move `state_memo.GEN`, which every remembered
state segment checks, as before; they do not move the generation a fold
that never read the registry checks (`state_memo.UNSCOPED`).

A fold run under `reading` notes each read of the registry. A fold that
read none of it gives what it gave before a registration, which changed
nothing else, so a class watch and the folds kept under it
(`class_memo`) hold across one. A fold that read the registry, or a
cached function's state (`class_memo.CALLEE_STATES_BUILT`), is kept only
while `state_memo.GEN` stands, as every fold was before.

NiMARE's first fit registered its kernel's ``_transform`` after the key
build had watched about ten classes of its ``Dataset``, and every one of
them was watched and folded again on the next call.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable
from typing import Any

__all__ = ["note", "reading"]

#: Set while a fold whose registry reads count runs: ``[read]``.
_READ: contextvars.ContextVar[list[bool] | None] = contextvars.ContextVar("_cash_registry_read", default=None)


def note() -> None:
    """The registry was read: the fold running now depends on it."""
    read = _READ.get()
    if read is not None:
        read[0] = True


def reading(compute: Callable[[], Any]) -> tuple[Any, bool]:
    """Run *compute*; return what it gave and whether it, or anything it
    ran, read the registry. A read inside a nested `reading` counts for
    this one too."""
    outer = _READ.get()
    read = [False]
    token = _READ.set(read)
    try:
        result = compute()
    finally:
        _READ.reset(token)
        if outer is not None and read[0]:
            outer[0] = True
    return result, read[0]
