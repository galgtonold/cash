"""A cell run alone runs first the calls above it of a lambda or a closure
that change a notebook object, as Restart and Run All does.

``bag = [1]``, ``put = lambda x: bag.append(x)``, ``put(3)``, then
``out = list(bag)`` run alone: Run All gives ``[1, 3]``, cash gave ``[1]``.
The text ``put(3)`` names only ``put``, and the upstream check took the
call for one that changes nothing, so ``bag`` was made again by
``bag = [1]`` alone. The same with the list handed to the lambda, reached through a closure cell
(``put = mk(bag)`` of a factory returning a lambda or a nested def), in a
fresh kernel, after a restart, and in a Run All with every statement
stored, where the stored ``put(3)`` must still change ``bag``.

A lambda that only reads (``get = lambda: len(bag)``) is still left out.

The expected value of each case is what plain Python gives running every
cell from the top.
"""

from __future__ import annotations

import pytest

from cash.analysis.ast_util import parse_cached
from cash.analysis.callee_effects import closure_call_changes
from cash.analysis.mutation_effects import cell_closure_factories, cell_lambdas
from cash.backends.file_backend import FileBackend
from cash.notebook.statement.mutation_routing import closure_held_changes
from tests._cell_driver import run_cash_cell

READER = "out = list(bag)"

#: Calls of a lambda or a closure changing ``bag``, each above ``READER``.
CHANGED = {
    "a lambda reading the global": ["bag = [1]", "put = lambda x: bag.append(x)", "put(3)"],
    "a lambda bound in the cell making the list": ["bag = [1]\nput = lambda x: bag.append(x)", "put(3)"],
    "a lambda a factory returned": [
        "bag = [1]",
        "def mk(b):\n    return lambda x: b.append(x)",
        "put = mk(bag)",
        "put(3)",
    ],
    "a nested def a factory returned": [
        "bag = [1]",
        "def mk(b):\n    def inner(x):\n        b.append(x)\n    return inner",
        "put = mk(bag)",
        "put(3)",
    ],
    "a closure writing an item": [
        "bag = [1]",
        "def mk(b):\n    def inner(x):\n        b[0] = x\n    return inner",
        "put = mk(bag)",
        "put(3)",
    ],
    "a lambda a factory returned, called with its value kept": [
        "bag = [1]",
        "def mk(b):\n    return lambda x: b.append(x)",
        "put = mk(bag)",
        "r = put(3)",
    ],
    "a lambda changing what it is handed": ["bag = [1]", "put = lambda b, x: b.append(x)", "put(bag, 3)"],
    "a closure writing the global": [
        "bag = [1]",
        "def mk():\n    def inner(x):\n        bag.append(x)\n    return inner",
        "put = mk()",
        "put(3)",
    ],
    "a closure handing its cell to a helper": [
        "bag = [1]",
        "def grow(b, x):\n    b.append(x)\ndef mk(b):\n    return lambda x: grow(b, x)",
        "put = mk(b=bag)",
        "put(3)",
    ],
    "a lambda changing a global through a helper": [
        "bag = [1]\ndef grow(x):\n    bag.append(x)",
        "put = lambda x: grow(x)",
        "put(3)",
    ],
}

#: Lambdas and closures that only read: the call above stays out.
READ_ONLY = {
    "a lambda reading the global": ["bag = [1]", "get = lambda: len(bag)", "v = get()"],
    "a lambda reading what it is handed": ["bag = [1]", "get = lambda b: len(b)", "v = get(bag)"],
    "a closure reading its cell": [
        "bag = [1]",
        "def mk(b):\n    return lambda: len(b)",
        "get = mk(bag)",
        "v = get()",
    ],
}


def _run_all_plain(cells: list[str]):
    """What ``out`` holds after every cell runs from the top in plain Python."""
    namespace: dict = {}
    for cell in cells:
        exec(compile(cell, "<cell>", "exec"), namespace)
    return namespace["out"]


def _restart(magics) -> None:
    """What a kernel restart leaves: no session state, none of the notebook's names."""
    magics.tracking_state.reset_session_state()
    magics._upstream_checker.simulator.cache.reset()
    magics._upstream_checker.simulator.probe.reset()
    user_ns = magics.shell.user_ns
    for name in [n for n in user_ns if not n.startswith("_") and n not in ("In", "Out", "get_ipython", "exit", "quit")]:
        del user_ns[name]


def _fresh_kernel(magics, cells: list[str]) -> None:
    run_cash_cell(magics, cells[-1], cells=cells)


def _after_a_restart(magics, cells: list[str]) -> None:
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)
    assert magics.shell.user_ns["out"] == _run_all_plain(cells), "control: the top-to-bottom run"
    _restart(magics)
    run_cash_cell(magics, cells[-1], cells=cells)


def _run_all_after_a_restart(magics, cells: list[str]) -> None:
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)
    _restart(magics)
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)


def _run_all_twice(magics, cells: list[str]) -> None:
    for _ in range(2):
        for cell in cells:
            run_cash_cell(magics, cell, cells=cells)


STARTS = pytest.mark.parametrize(
    "start",
    [_fresh_kernel, _after_a_restart, _run_all_after_a_restart, _run_all_twice],
    ids=["fresh kernel", "after a restart", "run all after a restart", "run all twice"],
)
#: Quick statements are run again, not stored; stored ones must still change ``bag``.
STORED = pytest.mark.parametrize("stored", [False, True], ids=["quick", "stored"])


@pytest.fixture
def clean_backend(tmp_path):
    """A file backend: what a later kernel reads of a statement's effects is
    metadata alone, which only a file tier keeps."""
    backend = FileBackend(cache_dir=str(tmp_path / "cache"))
    yield backend
    backend.clear()


@pytest.fixture
def magics(monkeypatch, request, stored):
    if stored:
        monkeypatch.setenv("CASH_MIN_EXECUTION_TIME_TO_CACHE_SECONDS", "0")
    return request.getfixturevalue("cash_magics")


@STORED
@STARTS
@pytest.mark.parametrize("case", sorted(CHANGED))
def test_a_lambda_or_closure_called_above_changes_the_object_for_the_cell(magics, case, start):
    cells = [*CHANGED[case], READER]
    expected = _run_all_plain(cells)

    start(magics, cells)

    assert magics.shell.user_ns["out"] == expected


@STORED
@pytest.mark.parametrize("case", sorted(READ_ONLY))
def test_a_lambda_or_closure_that_only_reads_is_not_run_again(magics, case):
    cells = [*READ_ONLY[case], READER]
    expected = _run_all_plain(cells)

    _fresh_kernel(magics, cells)

    assert magics.shell.user_ns["out"] == expected
    assert "v" not in magics.shell.user_ns


@pytest.mark.parametrize(
    ("call", "changed"),
    [
        ("mk(bag)", {"bag"}),
        ("mk(b=bag)", {"bag"}),
        ("mk(t.xs)", {"t"}),
        ("writes_global()", {"log"}),
        ("hands_on(bag)", {"bag"}),
        ("reads(bag)", set()),
        ("len(bag)", set()),
    ],
)
def test_a_factory_call_says_what_the_function_it_makes_changes(call, changed):
    sources = {
        "mk": "def mk(b):\n    return lambda x: b.append(x)",
        "writes_global": "def writes_global():\n    def inner(x):\n        log.append(x)\n    return inner",
        "grow": "def grow(b, x):\n    b.append(x)",
        "hands_on": "def hands_on(b):\n    return lambda x: grow(b, x)",
        "reads": "def reads(b):\n    return lambda: len(b)",
    }

    assert closure_call_changes(call, sources.get) == changed


def test_a_cell_binding_a_lambda_or_a_factory_call_is_read_for_it():
    code = "bag = [1]\nput = lambda x: bag.append(x)\nq = mk(bag)\nr = bag.append\nn = bag"

    assert cell_lambdas(code) == (("put", "put = lambda x: bag.append(x)"),)
    assert cell_closure_factories(code) == (("q", "mk(bag)"),)


def test_the_runtime_reads_what_a_called_closure_changes_of_what_it_holds(cash_magics):
    cells = [
        "bag = [1]\nother = [2]",
        "def grow(b, x):\n    b.append(x)\ndef mk(b):\n    return lambda x: grow(b, x)\ndef ro(b):\n    return lambda: len(b)",
        "put = mk(bag)\nget = ro(other)",
    ]
    for cell in cells:
        run_cash_cell(cash_magics, cell, cells=cells)
    user_ns = cash_magics.shell.user_ns

    assert closure_held_changes(parse_cached("put(3)"), user_ns) == {"bag"}
    assert closure_held_changes(parse_cached("v = get()"), user_ns) == set()
