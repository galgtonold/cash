"""Makes a failing program smaller while it still fails the same way."""

from __future__ import annotations

import re
import time
from collections.abc import Callable

from tools.random_programs.program import Program

__all__ = ["shrink"]


def _without(items: list, start: int, size: int) -> list:
    return items[:start] + items[start + size :]


def _steps(program: Program, start: int, size: int) -> Program | None:
    if start >= len(program.steps):
        return None
    return Program(program.cells, program.files, _without(program.steps, start, size), program.seed)


def _cells(program: Program, start: int, size: int) -> Program | None:
    if start >= len(program.cells):
        return None
    kept = _without(program.cells, start, size)
    known = {c for c, _ in kept} | {s[2] for s in program.steps if s[0] == "insert"}
    steps = [s for s in program.steps if s[0] not in ("run", "edit") or s[1] in known]
    return Program(kept, program.files, steps, program.seed)


def _lines(program: Program, start: int, size: int) -> Program | None:
    """Without *size* lines from the *start*-th on, counted over all cells;
    an edit of the cell loses the same lines."""
    for index, (cell_id, source) in enumerate(program.cells):
        lines = source.split("\n")
        if start >= len(lines):
            start -= len(lines)
            continue
        if len(lines) <= size:
            return program  # the whole cell: `_cells` tries that
        cells = [*program.cells]
        cells[index] = (cell_id, "\n".join(_without(lines, start, size)))
        steps = [
            ["edit", cell_id, "\n".join(_without(s[2].split("\n"), start, size))] if s[:2] == ["edit", cell_id] else s
            for s in program.steps
        ]
        return Program(cells, program.files, steps, program.seed)
    return None


_CALL = re.compile(r"\w+(?:\.\w+)*\([^()]*\)|\([^()]*\)|\[[^\[\]]*\]")


def _expressions(program: Program, start: int, _size: int) -> Program | None:
    """With the *start*-th call or bracket, over all cells, made a constant."""
    edited = {s[1] for s in program.steps if s[0] == "edit"}
    for index, (cell_id, source) in enumerate(program.cells):
        if cell_id in edited:
            continue
        found = [
            (m, simple)
            for m in _CALL.finditer(source)
            for simple in ("1", "[1]")
            if m.group() not in ("1", "[1]", "()", "[]")
        ]
        if start >= len(found):
            start -= len(found)
            continue
        match, simple = found[start]
        cells = [*program.cells]
        cells[index] = (cell_id, source[: match.start()] + simple + source[match.end() :])
        return Program(cells, program.files, program.steps, program.seed)
    return None


#: Each way to cut, and the sizes to try it in, the cheapest gains first.
_PASSES = [(_steps, (4, 2, 1)), (_cells, (4, 2, 1)), (_lines, (4, 2, 1)), (_steps, (1,)), (_expressions, (1,))]


def shrink(program: Program, still_fails: Callable[[Program], bool], failing_step: int, seconds: float = 60) -> Program:
    """The smallest program found in *seconds* for which *still_fails*.
    *failing_step* is where it failed: nothing after it is needed."""
    deadline = time.monotonic() + seconds
    tried: set[str] = set()

    def better(candidate: Program | None) -> bool:
        if candidate is None or not candidate.steps or not candidate.cells:
            return False
        key = repr((candidate.cells, candidate.files, candidate.steps))
        if key in tried:
            return False
        tried.add(key)
        return still_fails(candidate)

    cut = Program(program.cells, program.files, program.steps[: failing_step + 1], program.seed)
    if better(cut):
        program = cut
    smaller = True
    while smaller:
        smaller = False
        for cut_with, sizes in _PASSES:
            for size in sizes:
                start = 0
                while (candidate := cut_with(program, start, size)) is not None:
                    if time.monotonic() > deadline:
                        return program
                    if better(candidate):
                        program, smaller = candidate, True
                    else:
                        start += size if cut_with is not _lines else 1
        for name in list(program.files):
            fewer = {n: c for n, c in program.files.items() if n != name}
            candidate = Program(program.cells, fewer, program.steps, program.seed)
            if better(candidate):
                program, smaller = candidate, True
    return program
