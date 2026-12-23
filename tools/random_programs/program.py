"""What a random program is: a notebook's cells and files, and what the user
does with them (runs, edits, restarts)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["Program", "Version", "to_text"]

#: A cell: its id, which stays when it is edited, and its source.
Cell = tuple[str, str]


@dataclass(frozen=True)
class Version:
    """The notebook as it stands at one moment: what a run from the top runs."""

    cells: tuple[Cell, ...]
    files: tuple[tuple[str, str], ...]


@dataclass
class Program:
    cells: list[Cell]
    files: dict[str, str] = field(default_factory=dict)
    #: ``["all"]`` Run All, ``["run", id]`` one cell, ``["restart"]``,
    #: ``["edit", id, source]``, ``["insert", index, id, source]``,
    #: ``["file", name, content]`` a file replaced from outside.
    steps: list[list[Any]] = field(default_factory=list)
    seed: int | None = None

    def as_json(self) -> dict:
        return {"seed": self.seed, "cells": self.cells, "files": self.files, "steps": self.steps}

    @classmethod
    def from_json(cls, data: dict) -> Program:
        return cls(
            [(i, s) for i, s in data["cells"]], dict(data["files"]), [list(s) for s in data["steps"]], data["seed"]
        )

    def versions(self) -> list[Version]:
        """The notebook as it stands before each step."""
        cells, files = list(self.cells), dict(self.files)
        found = []
        for step in self.steps:
            found.append(Version(tuple(cells), tuple(sorted(files.items()))))
            apply(step, cells, files)
        return found


def apply(step: list[Any], cells: list[Cell], files: dict[str, str]) -> None:
    """Change *cells* and *files* as an edit *step* does; a run changes nothing."""
    if step[0] == "edit":
        for index, (cell_id, _source) in enumerate(cells):
            if cell_id == step[1]:
                cells[index] = (cell_id, step[2])
    elif step[0] == "insert":
        cells.insert(min(step[1], len(cells)), (step[2], step[3]))
    elif step[0] == "file":
        files[step[1]] = step[2]


def to_text(program: Program) -> str:
    """The program as a person reads it."""
    lines = []
    for name, content in program.files.items():
        lines += [f"--- file {name}", content.rstrip("\n")]
    for cell_id, source in program.cells:
        lines += [f"--- cell {cell_id}", source]
    lines.append("--- steps")
    for number, step in enumerate(program.steps):
        lines.append(
            f"{number}: {step[0]} {' '.join(map(str, step[1:3] if step[0] == 'insert' else step[1:2]))}".rstrip()
        )
        if step[0] in ("edit", "insert", "file"):
            lines += ["    " + line for line in str(step[-1]).splitlines()]
    return "\n".join(lines)
