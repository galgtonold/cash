"""A statement stored with a variable it reads and whose object its output
holds is restored after that variable, never before it.

``put = functools.partial(push, bag)`` is stored with ``bag``, which the
partial holds. After a restart, running ``out = list(bag)`` alone brings
back the cells above from the bottom up: restored first, ``put`` dropped
``bag`` (not bound yet) and kept a copy of its own, then ``bag = [1]`` was
restored as another object, and ``put(3)``, run again, appended to the
copy: ``out`` was ``[1]`` where plain Python gives ``[1, 3]``. It showed
only when ``put = ...`` took long enough to be stored (past the 10 ms
floor: a loaded machine), so the entry's floor is 0 here.

Nothing need change ``bag`` for it to show: restored first, ``put`` held
a list other than ``bag``, and whatever it did later missed ``bag``.

The statement is now restored at its place, once ``bag`` is bound, with
``bag`` kept as the object the partial holds.
"""

from __future__ import annotations

import pytest

from tests._cell_driver import run_cash_cell

_PUSH = "import functools\ndef push(l, x):\n    l.append(x)\n    return 0\nbag = [1]"

CASES = {
    "a partial": [_PUSH, "put = functools.partial(push, bag)", "put(3)", "out = (list(bag), put.args[0] is bag)"],
    "a partial, its value kept": [
        _PUSH,
        "put = functools.partial(push, bag)",
        "r = put(3)",
        "out = (list(bag), put.args[0] is bag)",
    ],
    # Nothing changes the list: restored first, ``put`` held a copy all the same.
    "a partial read with the list": [
        _PUSH,
        "put = functools.partial(push, bag)",
        "out = (list(bag), put.args[0] is bag)",
    ],
    # A positive control: a list holding the variable came back as one object before.
    "a list": ["bag = [1]", "h = [bag]", "h[0].append(3)", "out = (list(bag), h[0] is bag)"],
}


def _run_all_plain(cells: list[str]) -> dict:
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


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_cell_run_alone_after_a_restart_gives_what_plain_python_gives(cash_magics, cash_instance, case):
    # Every statement stored, however quick: what a loaded machine does to
    # ``put = functools.partial(push, bag)``.
    cash_instance.config.min_execution_time_to_cache_seconds = 0.0
    cells = CASES[case]
    expected = _run_all_plain(cells)["out"]
    for cell in cells:
        run_cash_cell(cash_magics, cell, cells=cells)
    assert cash_magics.shell.user_ns["out"] == expected

    _restart(cash_magics)
    run_cash_cell(cash_magics, cells[-1], cells=cells)

    user_ns = cash_magics.shell.user_ns
    assert user_ns["out"] == expected
    # Read off the kernel's objects too: ``out`` may be served from the cache.
    holder = user_ns["put"].args[0] if "put" in user_ns else user_ns["h"][0]
    assert holder is user_ns["bag"]
    assert list(user_ns["bag"]) == expected[0]
