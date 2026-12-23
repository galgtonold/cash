"""The random programs (tools/random_programs): a seed draws one program,
the judge reports a difference and none where there is none, and a finding
is made smaller while it still fails."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.random_programs.grammar import draw
from tools.random_programs.program import Program
from tools.random_programs.scripts import ScriptJudge, draw_script
from tools.random_programs.shrink import shrink

ROOT = Path(__file__).resolve().parents[2]

CACHED = "import cash\n@cash.cache\ndef f(x):\n    return x + 1"


@pytest.mark.parametrize("drawn", [draw, draw_script])
def test_a_seed_draws_the_same_program_and_it_compiles(drawn):
    for seed in range(40):
        program = drawn(seed)
        assert program.as_json() == drawn(seed).as_json()
        assert program.cells and program.steps
        for version in program.versions():
            for _cell, source in version.cells:
                ast.parse(source)


def test_a_script_that_prints_the_same_has_no_difference(tmp_path):
    program = Program([("a", CACHED), ("b", 'print("f", f(1), f(1))')], {}, [["all"], ["all"]], 0)
    assert ScriptJudge(str(tmp_path), real=True).check(program) == []


def test_a_script_that_prints_something_else_is_reported_with_its_line(tmp_path):
    source = 'print("first")\nprint("f", hasattr(f, "cache_clear"))'
    program = Program([("a", CACHED), ("b", source)], {}, [["all"], ["edit", "b", source + "\n"], ["all"]], 0)
    found = ScriptJudge(str(tmp_path), real=True).check(program)
    assert [(d.verdict, d.step, d.where, d.cash, d.top) for d in found] == [
        ("WRONG", 0, "line 2", "f True", "f False"),
        ("WRONG", 2, "line 2", "f True", "f False"),
    ]


# In a process of its own: the forks must not come from one with threads.
JUDGED = """
from tools.random_programs.judge import Judge
from tools.random_programs.kernel import preload
from tools.random_programs.program import Program

preload(with_cash=True)
steps = [["all"], ["run", "b"]]
print(Judge(".").check(Program([("a", "x = [1]"), ("b", "y = x + [2]\\nprint(y)")], {}, steps, 0)))
on = "on = get_ipython().find_line_magic('cash_on') is not None"
found = Judge(".").check(Program([("a", "x = 1"), ("b", on)], {}, [["all"]], 0))[0]
print(found.verdict, found.cell, found.where, found.cash, found.top)
"""


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "linux", reason="the tool forks its kernels")
def test_a_notebook_difference_is_told_from_a_match(tmp_path):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src")])}
    done = subprocess.run(
        [sys.executable, "-c", JUDGED], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
    )
    assert done.stdout.splitlines() == ["[]", "WRONG b on True False"], done.stderr[-2000:]


def test_a_finding_is_made_smaller_while_it_fails():
    cells = [(f"c{i}", f"x{i} = {i}") for i in range(12)]
    program = Program(cells, {}, [["all"], ["restart"], ["all"], ["run", "c3"]], 0)

    def fails(candidate: Program) -> bool:
        return any(c == "c7" for c, _ in candidate.cells) and ["all"] in candidate.steps

    small = shrink(program, fails, 2, seconds=10)
    assert [c for c, _ in small.cells] == ["c7"] and small.steps == [["all"]]


def test_a_newer_answer_than_a_memo_gives_is_kept_apart(tmp_path):
    """In the second process a hit skips the call that fills the memo, so
    the call after the change of BASE sees the new value: NEWER, not WRONG."""
    source = (
        "import cash, functools\nBASE = 1\n@functools.lru_cache\ndef memo(x):\n    return x + BASE\n"
        "@cash.cache\ndef f(x):\n    return memo(x)"
    )
    changed = 'BASE = 5\nprint("f", f(1))'
    steps = [["all"], ["edit", "c", changed], ["all"]]
    program = Program([("a", source), ("b", 'print("f", f(1))'), ("c", "")], {}, steps, 0)
    found = ScriptJudge(str(tmp_path), real=True).check(program)
    assert [(d.verdict, d.step, d.where, d.cash, d.top) for d in found] == [("NEWER", 2, "line 2", "f 6", "f 2")]
