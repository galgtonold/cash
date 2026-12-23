"""Plays a program under cash and in plain Python, and says where they differ.

Two answers can be right for a run in a notebook:

* **from the top**: what a fresh plain kernel shows that runs the notebook,
  as it stands, from the first cell. This is what cash promises.
* **same clicks**: what a plain kernel shows that was clicked the same way.
  Cash gives this one where it documents that it steps aside.

What cash showed that is neither is ``WRONG``, or ``WARNED`` when the cell
itself came with a warning that says its values may be off (`ADMITS`). What
is only the second is ``AS-CLICKED``: right for Jupyter, but short of cash's
promise, so worth a look. With a restart and a Run All both answers are the same one.
"""

from __future__ import annotations

import ast
import contextlib
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from tools.random_programs.kernel import Kernel, KernelDied, write_notebook
from tools.random_programs.program import Program, Version, apply

__all__ = ["BrokenProgram", "Difference", "Judge", "folder", "write_file"]


#: The warnings by which cash says a cell ran on a value that a run from the
#: top would not have given it.
ADMITS = {
    "NOTEBOOK-CLASS-KEPT",
    "NOTEBOOK-INPUT-UNBUILT",
    "NOTEBOOK-MAGIC-STALE",
    "NOTEBOOK-SHARED-KEPT",
    "RANDOM-HELD-GENERATOR",
    "RANDOM-STREAM-UNRESTORED",
}


class BrokenProgram(Exception):
    """The program fails in plain Python, so it says nothing about cash."""


@dataclass(frozen=True)
class Difference:
    verdict: str  # WRONG, WARNED, AS-CLICKED, DIED
    step: int
    cell: str
    where: str  # "output", or a variable's name
    cash: str
    top: str
    clicked: str
    warned: tuple[str, ...]  # the codes cash warned with, up to here

    def line(self) -> str:
        warned = f"  warned {','.join(self.warned)}" if self.warned else ""
        return (
            f"{self.verdict} step {self.step} cell {self.cell} {self.where}: "
            f"cash {self.cash!r}, from the top {self.top!r}, same clicks {self.clicked!r}{warned}"
        )


@contextlib.contextmanager
def folder(root: str, files: dict[str, str]) -> Iterator[str]:
    work = tempfile.mkdtemp(prefix="rp-", dir=root)
    try:
        for name, content in files.items():
            write_file(work, name, content)
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def write_file(work: str, name: str, content: str) -> None:
    path = os.path.join(work, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)


def _assigned(source: str) -> set[str]:
    return {
        node.id
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }


class Judge:
    """Plays programs in folders under *root*. Remembers the runs from the
    top it made, which shrinking asks for again and again."""

    def __init__(self, root: str, config: str = "eager", kernel: Callable[..., Any] = Kernel) -> None:
        self.root, self.config, self.kernel = root, config, kernel
        self._tops: dict[Version, list[dict]] = {}

    def top(self, version: Version) -> list[dict]:
        """Each cell's answer in a run from the top in a fresh plain kernel."""
        known = self._tops.get(version)
        if known is None:
            known = []
            with folder(self.root, dict(version.files)) as work:
                kernel = self.kernel(work, os.path.join(work, "nb.ipynb"), None)
                try:
                    for cell_id, source in version.cells:
                        answer = kernel.run(cell_id, source)
                        known.append(answer)
                        if answer["error"]:
                            break
                except KernelDied as exc:
                    raise BrokenProgram(str(exc)) from exc
                finally:
                    kernel.close()
            self._tops[version] = known
        if known[-1]["error"]:
            raise BrokenProgram(known[-1]["out"])
        return known

    def play(self, program: Program, config: str | None) -> list[list[tuple[str, dict]]]:
        """Each step's ``(cell id, answer)`` pairs, clicked in one session."""
        shown: list[list[tuple[str, dict]]] = []
        cells, files = list(program.cells), dict(program.files)
        with folder(self.root, files) as work:
            notebook = os.path.join(work, "nb.ipynb")
            write_notebook(notebook, cells)
            kernel = self.kernel(work, notebook, config)
            try:
                for step in program.steps:
                    answers: list[tuple[str, dict]] = []
                    shown.append(answers)
                    if step[0] == "restart":
                        kernel.close()
                        kernel = self.kernel(work, notebook, config)
                    elif step[0] in ("all", "run"):
                        for cell_id, source in cells:
                            if step[0] == "all" or cell_id == step[1]:
                                try:
                                    answers.append((cell_id, kernel.run(cell_id, source)))
                                except KernelDied as exc:
                                    answers.append((cell_id, {"died": str(exc)}))
                                    return shown
                                if answers[-1][1]["error"]:
                                    break  # as Jupyter's Run All does
                    else:
                        apply(step, cells, files)
                        write_notebook(notebook, cells)
                        if step[0] == "file":
                            write_file(work, step[1], step[2])
            finally:
                kernel.close()
        return shown

    def check(self, program: Program) -> list[Difference]:
        """Every place cash's session differs from the run from the top."""
        versions = program.versions()
        ran = [step[0] in ("all", "run") for step in program.steps]
        for version, runs in zip(versions, ran):
            if runs:
                self.top(version)
        cash = self.play(program, self.config)
        found: list[Difference] = []
        clicked: list[list[tuple[str, dict]]] | None = None
        warned: list[str] = []
        for number, answers in enumerate(cash):
            if not ran[number]:
                continue
            order = [cell_id for cell_id, _ in versions[number].cells]
            sources = dict(versions[number].cells)
            tops = self.top(versions[number])
            for position, (cell_id, got) in enumerate(answers):
                if "died" in got:
                    found.append(
                        Difference("DIED", number, cell_id, "kernel", got["died"][-600:], "", "", tuple(warned))
                    )
                    return found
                warned += [code for code in got["warned"] if code not in warned]
                want = tops[order.index(cell_id)]
                last_of_all = program.steps[number][0] == "all" and position == len(order) - 1
                names = set(want["names"]) if last_of_all else _assigned(sources[cell_id]) & set(want["names"])
                places = [("output", got["out"], want["out"])]
                places += [(n, got["names"].get(n, "<unbound>"), want["names"][n]) for n in sorted(names)]
                for where, mine, right in places:
                    if mine == right:
                        continue
                    if clicked is None:
                        clicked = self.play(program, None)
                    other = _same_place(clicked, number, position, where)
                    verdict = "AS-CLICKED" if mine == other else "WARNED" if ADMITS & set(got["warned"]) else "WRONG"
                    found.append(Difference(verdict, number, cell_id, where, mine, right, other, tuple(warned)))
        return found


def _same_place(shown: list, step: int, position: int, where: str) -> str:
    try:
        answer = shown[step][position][1]
    except IndexError:
        return "<not run>"
    if "died" in answer:
        return "<died>"
    return answer["out"] if where == "output" else answer["names"].get(where, "<unbound>")
