"""A cell run alone first runs the calls above it of a method that changes
its own object, however the call reaches the method, as Restart and Run All
does.

``f = s.take``, ``a = f()``, ``b = f()`` with ``take`` popping from
``self.xs``: ``b = f()`` run alone gave ``b`` the value Run All gives ``a``.
The same for a ``functools.partial`` of a function changing what it is
handed (``put = partial(push, bag)``, ``put(3)``), a method of an item
(``r = rs[0].up()``), one that changes its object through ``super()``, and
a bound method of an item kept under a name (``f = rs[0].up``). Each runs
in a fresh kernel, and after a restart with the cache holding the cells
above: the method quick, slow enough to be stored, and with the object's
constructor slow enough that the object comes back from the cache.

A bound method or a partial that only reads is not run again.

The expected value of each case is what plain Python gives running every
cell from the top, and Run All gives that too.
"""

from __future__ import annotations

import ast

import pytest

from cash.analysis.ast_util import parse_cached
from cash.analysis.mutation_effects import (
    calls_through_bound_methods,
    captured_call_receivers,
    cell_bound_methods,
)
from cash.notebook.consumables import watched_call_receivers
from tests._cell_driver import run_cash_cell
from tests.conftest import ABOVE_PERSISTENCE_FLOOR_S

#: ``class S``: ``take`` pops from, ``up`` appends to, ``self.xs``. Its
#: ``{init}`` and ``{call}`` lines make the constructor or the methods slow.
_CLASS = (
    "import time\n"
    "class S:\n"
    "    def __init__(self):\n"
    "        {init}\n"
    "        self.xs = [1, 2, 3]\n"
    "    def take(self):\n"
    "        {call}\n"
    "        return self.xs.pop(0)\n"
    "    def up(self):\n"
    "        {call}\n"
    "        self.xs.append(4)\n"
    "        return 0\n"
)
_SUPER = (
    "import time\n"
    "class B:\n"
    "    def __init__(self):\n"
    "        {init}\n"
    "        self.xs = [1, 2, 3]\n"
    "    def up(self):\n"
    "        {call}\n"
    "        self.xs.append(4)\n"
    "class C(B):\n"
    "    def up(self):\n"
    "        super().up()\n"
    "        return 0\n"
)
_PUSH = "import functools\nimport time\ndef push(l, x):\n    {call}\n    l.append(x)\n    return 0\nbag = [1]"

#: The cells above the one run alone, and that cell.
CHANGED = {
    "a bound method kept under a name, its value kept": (
        [_CLASS + "s = S()", "f = s.take", "a = f()"],
        "b = f()",
    ),
    "a bound method kept under a name, read below": (
        [_CLASS + "s = S()", "f = s.up", "r = f()"],
        "out = list(s.xs)",
    ),
    "a bound method of an item kept under a name": (
        [_CLASS + "s = S()", "rs = [s]\nf = rs[0].up", "r = f()"],
        "out = list(s.xs)",
    ),
    "a method of an item, its value kept": (
        [_CLASS + "s = S()", "rs = [s]", "r = rs[0].up()"],
        "out = list(rs[0].xs)",
    ),
    "a method changing its object through super()": (
        [_SUPER + "s = C()", "r = s.up()"],
        "out = list(s.xs)",
    ),
    "a partial": ([_PUSH, "put = functools.partial(push, bag)", "put(3)"], "out = list(bag)"),
    "a partial, its value kept": ([_PUSH, "put = functools.partial(push, bag)", "r = put(3)"], "out = list(bag)"),
    "a partial imported by name": (
        [_PUSH + "\nfrom functools import partial", "put = partial(push, bag)", "put(3)"],
        "out = list(bag)",
    ),
    "a partial of a list's method": (
        ["import functools\nbag = [1]", "put = functools.partial(bag.append)", "put(3)"],
        "out = list(bag)",
    ),
}

#: Bound methods and partials that only read: the call above stays out.
READ_ONLY = {
    "a bound method that reads": (
        [_CLASS + "    def peek(self):\n        return self.xs[0]\ns = S()", "g = s.peek", "v = g()"],
        "out = list(s.xs)",
    ),
    "a partial of a function that reads": (
        [
            "import functools\ndef first(l):\n    return l[0]\nbag = [1]",
            "get = functools.partial(first, bag)",
            "v = get()",
        ],
        "out = list(bag)",
    ),
}

SLOW = f"time.sleep({ABOVE_PERSISTENCE_FLOOR_S})"
#: How slow each part is: the method (``call``) slow enough to be stored, or
#: the constructor (``init``), so that the object comes back from the cache.
TIMINGS = {
    "quick": {"init": "pass", "call": "pass"},
    "a stored call": {"init": "pass", "call": SLOW},
    "a stored object": {"init": SLOW, "call": "pass"},
}


def _cells(case: tuple[list[str], str], timing: str) -> list[str]:
    above, reader = case
    return [cell.format(**TIMINGS[timing]) if "{" in cell else cell for cell in [*above, reader]]


def _run_all_plain(cells: list[str]) -> dict:
    """The notebook's names after every cell runs from the top in plain Python."""
    namespace: dict = {}
    for cell in cells:
        exec(compile(cell, "<cell>", "exec"), namespace)
    return namespace


def _restart(magics) -> None:
    """What a kernel restart leaves: no session state, none of the notebook's names."""
    magics.tracking_state.reset_session_state()
    magics._upstream_checker.simulator.cache.reset()
    user_ns = magics.shell.user_ns
    for name in [n for n in user_ns if not n.startswith("_") and n not in ("In", "Out", "get_ipython", "exit", "quit")]:
        del user_ns[name]


def _fresh_kernel(magics, cells: list[str]) -> None:
    run_cash_cell(magics, cells[-1], cells=cells)


def _after_a_restart(magics, cells: list[str]) -> None:
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)
    _restart(magics)
    run_cash_cell(magics, cells[-1], cells=cells)


def _run_all(magics, cells: list[str]) -> None:
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)


def _bound_by(cell: str) -> list[str]:
    return sorted(
        {
            node.id
            for node in ast.walk(ast.parse(cell))
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
    )


STARTS = pytest.mark.parametrize(
    "start", [_fresh_kernel, _after_a_restart, _run_all], ids=["fresh kernel", "after a restart", "run all"]
)


@pytest.mark.timeout(120)  # a run and a restart, each sleeping twice past the floor
@STARTS
@pytest.mark.parametrize("timing", sorted(TIMINGS))
@pytest.mark.parametrize("case", sorted(CHANGED))
def test_the_cell_run_alone_sees_the_change_the_call_above_makes(cash_magics, case, timing, start):
    cells = _cells(CHANGED[case], timing)
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    user_ns = cash_magics.shell.user_ns
    for name in _bound_by(cells[-1]):
        assert user_ns[name] == expected[name], name


@pytest.mark.parametrize("case", sorted(READ_ONLY))
def test_a_call_that_only_reads_is_not_run_again(cash_magics, case):
    cells = _cells(READ_ONLY[case], "quick")
    expected = _run_all_plain(cells)

    _fresh_kernel(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected["out"]
    assert "v" not in cash_magics.shell.user_ns


def test_a_cell_binding_a_partial_under_a_name_is_read_for_it():
    code = "put = functools.partial(push, bag)\nq = partial(bag.append)\nr = partial(*fs)\nn = partial(lambda: 1)"

    assert cell_bound_methods(code) == (("put", "functools.partial(push, bag)"), ("q", "partial(bag.append)"))


@pytest.mark.parametrize(
    ("code", "spelt"),
    [
        ("put(3)", "push(bag, 3)"),
        ("r = put(3, at=1)", "r = push(bag, 3, at=1)"),
        ("put = other\nput(3)", None),
    ],
)
def test_a_call_of_a_partial_is_spelt_as_the_call_it_makes(code, spelt):
    tree = calls_through_bound_methods(parse_cached(code), {"put": "functools.partial(push, bag)"})

    assert (ast.unparse(tree) if tree is not None else None) == spelt


class _S:
    def up(self):
        return 0


def test_the_runtime_spells_a_call_by_what_the_name_still_holds():
    import functools

    from cash.analysis.mutation_effects import live_bound_calls

    s, other = _S(), _S()
    bag: list = []
    namespace = {"s": s, "f": s.up, "g": other.up, "bag": bag, "put": functools.partial(bag.append)}
    binding = {"f": "f = s.up", "g": "g = s.up", "put": "put = functools.partial(bag.append)"}.get

    found = live_bound_calls(parse_cached("f()\ng()\nput(3)"), namespace, binding)

    # ``g`` was bound to another object's method since: its text says no more.
    assert found == {"f": "s.up", "put": "functools.partial(bag.append)"}


def test_a_method_of_an_item_called_with_its_value_kept_is_watched():
    namespace = {"rs": [_S()], "xs": [[1]]}

    assert captured_call_receivers(parse_cached("r = rs[0].up()"), namespace) == {"rs"}
    # A method of the list's own is known: not watched.
    assert captured_call_receivers(parse_cached("n = xs.count(1)"), namespace) == frozenset()


def test_a_method_of_an_item_ipythons_history_holds_leaves_the_history_unwatched():
    # ``Out`` is IPython's own dict (``_oh``): what its item's method changes
    # is that item, never the history, which is no output of the notebook.
    history = {2: _S()}
    own = {2: _S()}
    namespace = {"Out": history, "_oh": history, "mine": own}

    assert watched_call_receivers(parse_cached("t = Out[2].up()"), namespace) == frozenset()
    # A user's dict that is not IPython's history is watched as before.
    assert watched_call_receivers(parse_cached("t = mine[2].up()"), namespace) == {"mine"}
