"""Re-running a cell after a statement cash takes as changing every variable
does not run an effect above it a second time.

``make(7).append(i)`` writes into what ``make(7)`` returns, which may be an
object a variable holds (NOTEBOOK-UNSEEN-WRITES), so each variable was taken
as changed by it. Three things followed that plain Python never does:

- ``i``, an int no write into an object can change, moved on. Re-running
  the cell, which reads ``i`` before that statement, took it for changed
  by a statement below and ran ``i = keep(7)`` above again: ``keep``
  recorded its call twice.
- Re-run on the way to another name, the statement was taken to make every
  variable afresh, so each statement below it changing one in place ran
  again on the live value: ``push(l2, 5)`` appended its 5 twice.
- Left out of that plan, the statement below still made the version the
  cell reads, but the re-run's lineage said otherwise, and the plan was
  refused, or the checks after took the name for changed.
"""

from __future__ import annotations

import ast

import pytest

from cash.analysis.mutation_effects import statement_effects
from tests._cell_driver import run_cash_cell


@pytest.fixture
def magics(cash_magics):
    cash_magics.cash_on("")
    cash_magics.badges.mode = "off"
    return cash_magics


def _run(m, cells, *idx):
    for i in idx:
        run_cash_cell(m, cells[i], cells=cells)


KEEP = "KEPT = []\ndef keep(x):\n    KEPT.append(x)\n    return len(KEPT)"
MAKE = "def make(n):\n    return [n]"


def test_a_cell_read_before_its_unseen_write_does_not_run_the_call_above_again(magics):
    ns = magics.shell.user_ns
    cells = [KEEP, MAKE, "i = keep(7)", "r = [i]\nmake(7).append(i)"]
    _run(magics, cells, 0, 1, 2, 3, 3, 3)
    assert ns["KEPT"] == [7]
    assert ns["r"] == [1]


def test_a_string_a_cell_reads_is_not_rebuilt_either(magics):
    ns = magics.shell.user_ns
    cells = [KEEP, MAKE, "s = str(keep(7))", "r = s + '!'\nmake(7).append(s)"]
    _run(magics, cells, 0, 1, 2, 3, 3)
    assert ns["KEPT"] == [7]
    assert ns["r"] == "1!"


PUSH_CELLS = [
    "l1 = []\nl2 = [9, 4, 8]",
    "def memo_list(n):\n    return [1]",
    "def push(items, x):\n    items.append(x)",
    "memo_list(9).append(4)",
    "push(l2, 5)",
    "push(l1, 9)\nl4 = l2",
    "l5 = list(l2)",
]


@pytest.mark.parametrize(
    "clicks",
    [[5], [5, 5], [5, 6], [6, 6], [5, 3, 6], [3, 5, 6]],
    ids=lambda clicks: "-".join(str(c + 1) for c in clicks),
)
def test_a_change_in_place_below_the_unseen_write_is_made_once(magics, clicks):
    ns = magics.shell.user_ns
    _run(magics, PUSH_CELLS, *range(len(PUSH_CELLS)), *clicks)
    assert ns["l2"] == [9, 4, 8, 5]
    assert ns["l5"] == [9, 4, 8, 5]
    assert ns["l4"] == [9, 4, 8, 5]


def test_a_loop_after_the_unseen_write_in_its_cell_runs_once_per_run_all(magics):
    ns = magics.shell.user_ns
    cells = [
        "import functools",
        "r1 = [dict(r) for r in [{'v': 6}, {'v': 7}]]\ni2 = sum(map(sum, [[1], [1]]))",
        "@functools.cache\ndef memo_list(n):\n    return [n, n + 1]",
        "memo_list(4).append(i2)\nfor r in r1:\n    r['v'] += 4",
        "@functools.lru_cache(maxsize=4)\n"
        "def parsed(name):\n"
        "    return tuple(int(line) for line in open(name) if line.strip())\n"
        "    return sum(parsed('data.txt')) + k",
    ]
    for _ in range(3):
        _run(magics, cells, *range(len(cells)))
    assert ns["r1"] == [{"v": 10}, {"v": 11}]


def _taken(code: str, namespace: dict) -> tuple[frozenset[str], frozenset[str]]:
    exec(MAKE, namespace)
    effects = statement_effects(code, ast.parse(code), namespace=namespace, resolve_source=lambda _name: MAKE)
    return effects.outputs, effects.taken_as_changed


def test_an_unseen_write_is_taken_to_change_what_a_write_can_change():
    namespace = {"i": 1, "s": "x", "f": 1.5, "n": None, "L": [1], "d": {}, "t": (1, [2])}
    outputs, taken = _taken("make(7).append(i)", namespace)
    assert {"L", "d", "t", "make"} <= taken
    assert not taken & {"i", "s", "f", "n"}
    assert taken <= outputs


def test_an_int_subclass_may_carry_attributes_and_is_taken_as_changed():
    class Tagged(int):
        pass

    _outputs, taken = _taken("make(7).append(0)", {"k": Tagged(3)})
    assert "k" in taken


def test_a_statement_writing_by_name_takes_nothing_as_changed():
    _outputs, taken = _taken("L.append(1)", {"L": [1], "i": 2})
    assert taken == frozenset()
