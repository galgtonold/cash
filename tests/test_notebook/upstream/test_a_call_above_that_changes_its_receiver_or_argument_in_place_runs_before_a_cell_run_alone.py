"""A cell run alone runs first the statements above it that call a method
or a function of the notebook's whose body changes its receiver or its
argument in place, as Restart and Run All does.

``class S`` keeping ``self.xs = [1, 2, 3]`` with ``take`` returning
``self.xs.pop(0)``, ``s = S()``, then ``a = s.take()`` and ``b =
s.take()``: Run All gives ``b`` 2. Run alone in a fresh kernel, ``print(b)``
had cash make ``s`` and run ``b = s.take()`` only: ``a = s.take()`` was
planned to run if ``s`` turned out to move as it is read, and an object
holding a list was not taken for one, so ``b`` came out 1. Nothing in the
statement's text changes ``s``; the method's body does. The same for a
method appending to a list on ``self``, updating a dict on it, storing an
item or an attribute on it, a method calling another one of ``self`` that
pops, a method of an object ``s`` holds, and a function popping from a list
on its argument, handed by position or by keyword. And an object the
cache gave back after a restart stands where it was made, as one made
again does: the calls above the cell that change it run again.

A call above whose method or function only reads what it is handed is
still left out.

The expected value of each case is what plain Python gives running every
cell from the top.
"""

from __future__ import annotations

import pytest

from tests._cell_driver import run_cash_cell

POPPER = (
    "class S:\n    def __init__(self):\n        self.xs = [1, 2, 3]\n    def take(self):\n        return self.xs.pop(0)"
)

#: Calls changing what they are handed, each above the cell ``out = b``.
CHANGED = {
    "a method popping from a list on self": ([f"{POPPER}\ns = S()", "a = s.take()", "b = s.take()"], "out = b"),
    "a method popping from a list on self, defined in its own cell": (
        [POPPER, "s = S()", "a = s.take()", "b = s.take()"],
        "out = b",
    ),
    "a method appending to a list on self": (
        [
            "class S:\n    def __init__(self):\n        self.xs = []\n"
            "    def push(self, v):\n        self.xs.append(v)\n        return len(self.xs)\ns = S()",
            "a = s.push(7)",
            "b = s.push(8)",
        ],
        "out = b",
    ),
    "a method updating a dict on self": (
        [
            "class S:\n    def __init__(self):\n        self.d = {}\n"
            "    def put(self, k):\n        self.d.update({k: len(self.d)})\n        return len(self.d)\ns = S()",
            "a = s.put('x')",
            "b = s.put('y')",
        ],
        "out = b",
    ),
    "a method storing an item on a dict on self": (
        [
            "class S:\n    def __init__(self):\n        self.d = {}\n"
            "    def put(self, k):\n        self.d[k] = len(self.d)\n        return len(self.d)\ns = S()",
            "a = s.put('x')",
            "b = s.put('y')",
        ],
        "out = b",
    ),
    "a method adding to an attribute of self": (
        [
            "class S:\n    def __init__(self):\n        self.n = 0\n"
            "    def bump(self):\n        self.n += 1\n        return self.n\ns = S()",
            "a = s.bump()",
            "b = s.bump()",
        ],
        "out = b",
    ),
    "a method calling a method of self that pops": (
        [
            "class S:\n    def __init__(self):\n        self.xs = [1, 2, 3]\n"
            "    def _drop(self):\n        return self.xs.pop(0)\n"
            "    def take(self):\n        return self._drop()\ns = S()",
            "a = s.take()",
            "b = s.take()",
        ],
        "out = b",
    ),
    "a method of an object the name holds": (
        [
            f"{POPPER}\nclass T:\n    def __init__(self):\n        self.inner = S()\nt = T()",
            "a = t.inner.take()",
            "b = t.inner.take()",
        ],
        "out = b",
    ),
    "a function popping from a list on its argument": (
        [
            "class S:\n    def __init__(self):\n        self.xs = [1, 2, 3]\ndef take(o):\n    return o.xs.pop(0)\ns = S()",
            "a = take(s)",
            "b = take(s)",
        ],
        "out = b",
    ),
    "a function popping from a list on an argument handed by keyword": (
        [
            "class S:\n    def __init__(self):\n        self.xs = [1, 2, 3]\ndef take(o):\n    return o.xs.pop(0)\ns = S()",
            "a = take(o=s)",
            "b = take(o=s)",
        ],
        "out = b",
    ),
    "a function popping from a list on an object it reads as a global": (
        [
            "class S:\n    def __init__(self):\n        self.xs = [1, 2, 3]\ns = S()\ndef take():\n    return s.xs.pop(0)",
            "a = take()",
            "b = take()",
        ],
        "out = b",
    ),
    "a method popping from a list on self, read after": (
        [f"{POPPER}\ns = S()", "a = s.take()", "b = s.xs[0]"],
        "out = b",
    ),
}

PUTTER = (
    "import time\nclass S:\n    def __init__(self):\n        self.d = {}\n"
    "    def put(self, k):\n        self.d.update({k: len(self.d)})\n        return len(self.d)"
)

#: Calls changing an object the cache gives back after a restart, made
#: slow enough to be stored.
STORED = {
    "an object the cache gave back": (
        [f"{PUTTER}\ns = (time.sleep(0.6), S())[1]", "a = s.put('x')", "b = s.put('y')"],
        "out = b",
    ),
    "an object and the call changing it, both given back": (
        [f"{PUTTER}\ns = (time.sleep(0.6), S())[1]", "a = (time.sleep(0.6), s.put('x'))[1]", "b = s.put('y')"],
        "out = b",
    ),
    "a call changing the object, given back": (
        [f"{PUTTER}\ns = S()", "a = (time.sleep(0.6), s.put('x'))[1]", "b = s.put('y')"],
        "out = b",
    ),
}

#: Calls only reading what they are handed: the statement above stays out.
READ_ONLY = {
    "a method reading a list on self": (
        [
            "class S:\n    def __init__(self):\n        self.xs = [1, 2, 3]\n"
            "    def first(self):\n        return self.xs[0]\ns = S()",
            "a = s.first()",
            "b = s.first()",
        ],
        "out = b",
    ),
    "a method reading a list on self, of an object slow to make": (
        [
            "import time\nclass S:\n    def __init__(self):\n        self.xs = [1, 2, 3]\n"
            "    def first(self):\n        return self.xs[0]\ns = (time.sleep(0.6), S())[1]",
            "a = s.first()",
            "b = s.first()",
        ],
        "out = b",
    ),
    "a function reading a list on its argument": (
        [
            "class S:\n    def __init__(self):\n        self.xs = [1, 2, 3]\ndef first(o):\n    return o.xs[0]\ns = S()",
            "a = first(s)",
            "b = first(s)",
        ],
        "out = b",
    ),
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
def test_a_call_above_that_changes_what_it_is_handed_runs_before_the_cell(cash_magics, case, start):
    above, reader = CHANGED[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


@pytest.mark.parametrize("case", sorted(STORED))
def test_a_call_above_changing_an_object_the_cache_gives_back_runs_again(cash_magics, case):
    above, reader = STORED[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    _after_a_restart(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


@STARTS
@pytest.mark.parametrize("case", sorted(READ_ONLY))
def test_a_call_above_that_only_reads_what_it_is_handed_is_not_run_again(cash_magics, case, start):
    above, reader = READ_ONLY[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected
    assert "a" not in cash_magics.shell.user_ns
