"""A cell run alone runs first the calls above it of a bound method kept
under a name, which change the method's receiver, as Restart and Run All
does.

``bag = [1]`` and ``put = bag.append``, then ``put(3)`` in another cell,
then ``print(bag)`` run alone: Run All prints ``[1, 3]``, cash printed
``[1]``. The text ``put(3)`` names only ``put``, so the upstream check took
it for a statement that changes nothing and left it out; ``bag`` was made
again by ``bag = [1]`` alone. The call is the method call ``bag.append(3)``
spelt another way, and it is now read as that one is. The same for a dict
method, a method of the notebook's own class (``f = s.up``), a method
reached through an attribute or an item (``put = t.xs.append``, ``put =
rs[0].append``), a call kept in a name or nested in another call, and,
after a restart, with the cache holding the cells above.

A name rebound since to another object's method changes that one, and a
bound method that only reads (``g = d.get``) is still left out.

The expected value of each case is what plain Python gives running every
cell from the top.
"""

from __future__ import annotations

import ast

import pytest

from cash.analysis.ast_util import parse_cached
from cash.analysis.mutation_effects import attribute_root, calls_through_bound_methods, cell_bound_methods
from tests._cell_driver import run_cash_cell

#: Calls of a bound method changing its receiver, each above the cell ``out = ...``.
CHANGED = {
    "list append, bound in the cell making the list": (
        ["bag = [1]\nput = bag.append", "put(3)"],
        "out = list(bag)",
    ),
    "list append, bound in a cell of its own": (["bag = [1]", "put = bag.append", "put(3)"], "out = list(bag)"),
    "list append, its value kept": (["bag = [1]\nput = bag.append", "r = put(3)"], "out = list(bag)"),
    "list append, nested in another call": (["bag = [1]\nput = bag.append", "print(put(3))"], "out = list(bag)"),
    "dict setdefault": (["d = {}\nset_ = d.setdefault", "set_('a', 1)"], "out = dict(d)"),
    "a method of the notebook's class": (
        [
            "class S:\n    def __init__(self):\n        self.xs = [1]\n"
            "    def up(self):\n        self.xs.append(3)\ns = S()\nf = s.up",
            "f()",
        ],
        "out = list(s.xs)",
    ),
    "a method of a list an attribute holds": (
        ["class T:\n    pass\nt = T()\nt.xs = [1]\nput = t.xs.append", "put(3)"],
        "out = list(t.xs)",
    ),
    "a method of a list an item holds": (["rs = [[1]]\nput = rs[0].append", "put(3)"], "out = list(rs[0])"),
    "the name rebound to another list's method": (
        ["bag = [1]\nother = [9]\nput = bag.append", "put(3)", "put = other.append", "put(5)"],
        "out = (list(bag), list(other))",
    ),
}

#: Bound methods that only read: the call above stays out.
READ_ONLY = {
    "dict get": (["d = {'a': 1}\ng = d.get", "v = g('a')"], "out = dict(d)"),
    "a module's function": (["import math\nf = math.sqrt", "v = f(4)"], "out = 1"),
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
    user_ns = magics.shell.user_ns
    for name in [n for n in user_ns if not n.startswith("_") and n not in ("In", "Out", "get_ipython", "exit", "quit")]:
        del user_ns[name]


def _fresh_kernel(magics, cells: list[str]) -> None:
    run_cash_cell(magics, cells[-1], cells=cells)


def _after_a_restart(magics, cells: list[str]) -> None:
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)
    expected = magics.shell.user_ns["out"]
    _restart(magics)
    assert expected == _run_all_plain(cells), "control: the top-to-bottom run"
    run_cash_cell(magics, cells[-1], cells=cells)


STARTS = pytest.mark.parametrize("start", [_fresh_kernel, _after_a_restart], ids=["fresh kernel", "after a restart"])


@STARTS
@pytest.mark.parametrize("case", sorted(CHANGED))
def test_a_bound_method_called_above_changes_its_receiver_for_the_cell(cash_magics, case, start):
    above, reader = CHANGED[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


@pytest.mark.parametrize("case", sorted(READ_ONLY))
def test_a_bound_method_that_only_reads_is_not_run_again(cash_magics, case):
    above, reader = READ_ONLY[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    _fresh_kernel(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected
    assert "v" not in cash_magics.shell.user_ns


def test_a_cell_binding_a_method_under_a_name_is_read_for_it():
    code = "bag = [1]\nput = bag.append\nf = s.inner.up\ng = rs[0].up\nh = make().up\nn = bag"

    assert cell_bound_methods(code) == (("put", "bag.append"), ("f", "s.inner.up"), ("g", "rs[0].up"))


def test_the_root_of_an_attribute_is_the_variable_it_is_reached_from():
    assert attribute_root(parse_cached("s.inner.up").body[0].value) == "s"
    assert attribute_root(parse_cached("rs[0].up").body[0].value) == "rs"
    assert attribute_root(parse_cached("make().up").body[0].value) is None


@pytest.mark.parametrize(
    ("code", "spelt"),
    [
        ("put(3)", "bag.append(3)"),
        ("r = put(3)", "r = bag.append(3)"),
        ("print(put(3))", "print(bag.append(3))"),
        ("print(3)", None),
        ("put = other.append\nput(3)", None),
        ("[put(x) for put in fs]", None),
    ],
)
def test_a_call_of_a_bound_method_is_spelt_as_the_method_call(code, spelt):
    tree = calls_through_bound_methods(parse_cached(code), {"put": "bag.append"})

    assert (ast.unparse(tree) if tree is not None else None) == spelt
