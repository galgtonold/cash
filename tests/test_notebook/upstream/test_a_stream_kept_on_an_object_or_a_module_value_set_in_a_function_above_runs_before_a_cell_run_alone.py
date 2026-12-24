"""A cell run alone runs first the statements above it that draw from a
stream an object keeps, or that set a value on a module inside a function
or method the notebook defines, as Restart and Run All does.

``class S`` keeping ``self.it = iter(range(5, 40))`` with ``take``
returning ``next(self.it)``, ``s = S()``, then ``a = s.take()`` and ``b =
s.take()``: Run All gives ``b`` 6. Run alone in a fresh kernel, ``print(b)``
had cash make ``s`` and run ``b = s.take()`` only: ``a = s.take()`` was
planned to run if ``s`` turned out a stream, and an object holding one was
not taken for one, so ``b`` came out 5. The same for a generator kept on an
object, a stream in a dict, a stream kept by an object of a class of the
user's module, and a draw through a class whose ``__init__`` calls a
generator function of the notebook's. And an object the cache gave back
after a restart, or the statement that set its stream, stands where it
was made, as one made again does: the draws above the cell run again.

``import lib`` and ``def f(v): lib.FACTOR = v``, then ``a = lib.scale(3)``,
``f(5)``, ``b = lib.scale(3)``: Run All gives ``b`` 15. Run alone, ``f(5)``
was left out, since a store on ``lib`` inside ``f`` was not taken for a
change of it, and ``b`` came out 6. The same through a method, a static
method, ``setattr(lib, ...)`` in a function, a method or a lambda, ``lib.FACTOR
+= v``, and a function calling the one that sets it.

The expected value of each case is what plain Python gives running every
cell from the top.
"""

from __future__ import annotations

import sys

import pytest

from tests._cell_driver import run_cash_cell

MODULE = "lib_scale_set"
LIB = (
    "FACTOR = 2\n"
    "def scale(x):\n"
    "    return FACTOR * x\n"
    "class Stream:\n"
    "    def __init__(self):\n"
    "        self.it = iter(range(5, 40))\n"
    "    def take(self):\n"
    "        return next(self.it)\n"
)
IMPORT = f"import {MODULE} as lib"

TAKER = "class S:\n    def __init__(self):\n        self.it = iter(range(5, 40))\n    def take(self):\n        return next(self.it)"

#: Draws from a stream an object, a dict or a class's instance keeps.
KEPT = {
    "an iterator kept on an object, drawn through a method": (
        [f"{TAKER}\ns = S()", "a = s.take()", "b = s.take()"],
        "out = b",
    ),
    "an iterator kept on an object made in its own cell": (
        [TAKER, "s = S()", "a = s.take()", "b = s.take()"],
        "out = b",
    ),
    "an iterator kept on an object, drawn through the method then read": (
        [f"{TAKER}\ns = S()", "a = s.take()", "b = next(s.it)"],
        "out = b",
    ),
    "an iterator kept on an object, drawn by name": (
        [
            "class S:\n    def __init__(self):\n        self.it = iter(range(5, 40))\ns = S()",
            "a = next(s.it)",
            "b = next(s.it)",
        ],
        "out = b",
    ),
    "an iterator set on an object after it is made": (
        ["class Box:\n    pass\nbox = Box()\nbox.it = iter(range(5, 40))", "a = next(box.it)", "b = next(box.it)"],
        "out = b",
    ),
    "a generator expression kept on an object": (
        [
            "class S:\n    def __init__(self):\n        self.g = (x for x in range(5, 40))\n"
            "    def take(self):\n        return next(self.g)\ns = S()",
            "a = s.take()",
            "b = s.take()",
        ],
        "out = b",
    ),
    "a generator of a notebook function kept on an object": (
        [
            "def gen():\n    yield from range(5, 40)\nclass S:\n    def __init__(self):\n        self.g = gen()\n"
            "    def take(self):\n        return next(self.g)\ns = S()",
            "a = s.take()",
            "b = s.take()",
        ],
        "out = b",
    ),
    "an object kept on an object that keeps an iterator": (
        [
            "class S:\n    def __init__(self):\n        self.it = iter(range(5, 40))\n"
            "class T:\n    def __init__(self):\n        self.s = S()\n    def take(self):\n        return next(self.s.it)\n"
            "t = T()",
            "a = t.take()",
            "b = t.take()",
        ],
        "out = b",
    ),
    "an object keeping an iterator drawn through a notebook function": (
        [
            "class S:\n    def __init__(self):\n        self.it = iter(range(5, 40))\ns = S()\n"
            "def take():\n    return next(s.it)",
            "a = take()",
            "b = take()",
        ],
        "out = b",
    ),
    "an iterator kept in a dict": (
        ["d = {'it': iter(range(5, 40))}", "a = next(d['it'])", "b = next(d['it'])"],
        "out = b",
    ),
    "an iterator kept on an object of a class of the user's module": (
        [IMPORT, "s = lib.Stream()", "a = s.take()", "b = s.take()"],
        "out = b",
    ),
}

#: An object keeping a stream made or set by a statement slow enough to be
#: stored, so that after a restart with the cache still holding it (the
#: in-memory tier this process keeps) it comes back from the cache rather
#: than run again: what made the iterator set on an object fail on a
#: loaded machine.
STORED = {
    "an iterator set on an object by a stored statement": (
        [
            "import time\nclass Box:\n    pass\nbox = Box()\nbox.it = (time.sleep(0.6), iter(range(5, 40)))[1]",
            "a = next(box.it)",
            "b = next(box.it)",
        ],
        "out = b",
    ),
    "an iterator set on an object a stored statement made": (
        [
            "import time\nclass Box:\n    pass\nbox = (time.sleep(0.6), Box())[1]\nbox.it = iter(range(5, 40))",
            "a = next(box.it)",
            "b = next(box.it)",
        ],
        "out = b",
    ),
    "an iterator kept by an object a stored statement made": (
        [
            "import time\nclass S:\n    def __init__(self):\n        time.sleep(0.6)\n"
            "        self.it = iter(range(5, 40))\n    def take(self):\n        return next(self.it)\ns = S()",
            "a = s.take()",
            "b = s.take()",
        ],
        "out = b",
    ),
    "an iterator kept in a dict a stored statement made": (
        ["import time\nd = (time.sleep(0.6), {'it': iter(range(5, 40))})[1]", "a = next(d['it'])", "b = next(d['it'])"],
        "out = b",
    ),
}

#: A value set on the module inside a function, method or lambda above.
SET = {
    "a module value set in a notebook function": (
        [f"{IMPORT}\ndef f(v):\n    lib.FACTOR = v", "a = lib.scale(3)", "f(5)", "b = lib.scale(3)"],
        "out = (a, b)",
    ),
    "a module value set in a notebook function defined in its own cell": (
        [IMPORT, "def f(v):\n    lib.FACTOR = v", "a = lib.scale(3)", "f(5)", "b = lib.scale(3)"],
        "out = (a, b)",
    ),
    "a module value set in a notebook function whose result is kept": (
        [f"{IMPORT}\ndef f(v):\n    lib.FACTOR = v\n    return v", "a = lib.scale(3)", "r = f(5)", "b = lib.scale(3)"],
        "out = (a, b)",
    ),
    "a module value set in a notebook function, the module read only below": (
        [f"{IMPORT}\ndef f(v):\n    lib.FACTOR = v", "f(5)", "b = lib.scale(3)"],
        "out = b",
    ),
    "a module value added to in a notebook function": (
        [f"{IMPORT}\ndef f(v):\n    lib.FACTOR += v", "a = lib.scale(3)", "f(3)", "b = lib.scale(3)"],
        "out = (a, b)",
    ),
    "a module value set in a notebook function another one calls": (
        [
            f"{IMPORT}\ndef g(v):\n    lib.FACTOR = v\ndef f(v):\n    g(v)",
            "a = lib.scale(3)",
            "f(5)",
            "b = lib.scale(3)",
        ],
        "out = (a, b)",
    ),
    "a module value set through setattr in a notebook function": (
        [f"{IMPORT}\ndef f(v):\n    setattr(lib, 'FACTOR', v)", "a = lib.scale(3)", "f(5)", "b = lib.scale(3)"],
        "out = (a, b)",
    ),
    "a module value set through setattr in a lambda": (
        [f"{IMPORT}\nf = lambda v: setattr(lib, 'FACTOR', v)", "a = lib.scale(3)", "f(5)", "b = lib.scale(3)"],
        "out = (a, b)",
    ),
    "a module value set in a method of a notebook class": (
        [
            f"{IMPORT}\nclass C:\n    def set(self, v):\n        lib.FACTOR = v\nc = C()",
            "a = lib.scale(3)",
            "c.set(5)",
            "b = lib.scale(3)",
        ],
        "out = (a, b)",
    ),
    "a module value set through setattr in a method of a notebook class": (
        [
            f"{IMPORT}\nclass C:\n    def set(self, v):\n        setattr(lib, 'FACTOR', v)",
            "c = C()",
            "a = lib.scale(3)",
            "c.set(5)",
            "b = lib.scale(3)",
        ],
        "out = (a, b)",
    ),
    "a module value set in a static method of a notebook class": (
        [
            f"{IMPORT}\nclass C:\n    @staticmethod\n    def set(v):\n        lib.FACTOR = v",
            "a = lib.scale(3)",
            "C.set(5)",
            "b = lib.scale(3)",
        ],
        "out = (a, b)",
    ),
}

#: Positive controls, right before the fix too: the same set at the top
#: level of a cell.
CONTROLS = {
    "a module value set at the top level": (
        [IMPORT, "a = lib.scale(3)", "lib.FACTOR = 5", "b = lib.scale(3)"],
        "out = (a, b)",
    ),
    "a module value set through setattr at the top level": (
        [IMPORT, "a = lib.scale(3)", "setattr(lib, 'FACTOR', 5)", "b = lib.scale(3)"],
        "out = (a, b)",
    ),
}


@pytest.fixture
def lib_module(tmp_path, monkeypatch):
    (tmp_path / f"{MODULE}.py").write_text(LIB, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(MODULE, None)
    yield
    sys.modules.pop(MODULE, None)


def _run_all_plain(cells: list[str]):
    """What ``out`` holds after every cell runs from the top in plain Python,
    on the module as a fresh import of it starts."""
    sys.modules.pop(MODULE, None)
    namespace: dict = {}
    for cell in cells:
        exec(compile(cell, "<cell>", "exec"), namespace)
    sys.modules.pop(MODULE, None)
    return namespace["out"]


def _restart(magics) -> None:
    """What a kernel restart leaves: no session state, none of the notebook's
    names, no module the notebook imported."""
    magics.tracking_state.reset_session_state()
    magics._upstream_checker.simulator.cache.reset()
    user_ns = magics.shell.user_ns
    for name in [n for n in user_ns if not n.startswith("_") and n not in ("In", "Out", "get_ipython", "exit", "quit")]:
        del user_ns[name]
    sys.modules.pop(MODULE, None)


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
@pytest.mark.parametrize("case", sorted(KEPT))
def test_a_draw_above_from_a_stream_an_object_keeps_runs_before_the_cell(cash_magics, lib_module, case, start):
    above, reader = KEPT[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


@pytest.mark.parametrize("case", sorted(STORED))
def test_a_draw_above_from_a_stream_an_object_the_cache_gives_back_keeps_runs_again(cash_magics, case):
    above, reader = STORED[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    _after_a_restart(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


@STARTS
@pytest.mark.parametrize("case", sorted(SET))
def test_a_module_value_set_inside_a_function_above_is_set_before_the_cell(cash_magics, lib_module, case, start):
    above, reader = SET[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


@STARTS
@pytest.mark.parametrize("case", sorted(CONTROLS))
def test_a_module_value_set_at_the_top_level_still_gives_what_run_all_gives(cash_magics, lib_module, case, start):
    above, reader = CONTROLS[case]
    cells = [*above, reader]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


def test_a_call_above_on_an_object_holding_no_stream_is_not_run_again(cash_magics):
    cells = [
        "class S:\n    def __init__(self):\n        self.xs = [5, 6, 7]\n    def first(self):\n        return self.xs[0]\ns = S()",
        "a = s.first()",
        "b = s.first()",
        "out = b",
    ]
    expected = _run_all_plain(cells)

    _fresh_kernel(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected
    assert "a" not in cash_magics.shell.user_ns


def test_a_function_above_that_only_reads_the_module_is_not_run_again(cash_magics, lib_module):
    cells = [f"{IMPORT}\ndef f(v):\n    return lib.FACTOR + v", "r = f(5)", "b = lib.scale(3)", "out = b"]
    expected = _run_all_plain(cells)

    _fresh_kernel(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected
    assert "r" not in cash_magics.shell.user_ns
