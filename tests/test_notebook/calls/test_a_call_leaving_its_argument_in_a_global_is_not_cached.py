"""An intercepted call that leaves one of its arguments, or an object inside
one, in a global it writes is not served from the call cache.

A hit puts back a copy of each global the callee writes, and that copy
holds a copy of the argument: ``keep(l)`` doing ``KEPT.append(l)`` left
``KEPT[0]`` a list of its own, so a later ``l[0] += 1`` did not show
through ``KEPT``. Plain Python keeps the very object, so the call runs
every time instead. A call that writes only values made from its argument
is still served.
"""

from __future__ import annotations

from tests._cell_driver import run_cash_cell
from tests.conftest import ABOVE_PERSISTENCE_FLOOR_S


def _cells(appended: str, log: str) -> list[str]:
    return [
        "import os, time\n"
        "def keep(x):\n"
        f"    KEPT.append({appended})\n"
        f"    fd = os.open({log!r}, os.O_WRONLY | os.O_APPEND | os.O_CREAT)  # @cash:assume-safe\n"
        "    os.write(fd, b'x')\n"
        "    os.close(fd)\n"
        f"    time.sleep({ABOVE_PERSISTENCE_FLOOR_S})\n"
        "    return len(KEPT)",
        "l = [1]",
        "KEPT = []",
        "t = [keep(l)]",
    ]


def _run_twice(cash_magics, cells, log) -> int:
    """Run the cells, then the last two again: the second ``keep(l)`` has
    the key of the first. The number of times ``keep`` ran."""
    for cell in cells:
        run_cash_cell(cash_magics, cell, cells=cells)
    for cell in cells[2:]:
        run_cash_cell(cash_magics, cell, cells=cells)
    return len(log.read_bytes()) if log.exists() else 0


def test_a_call_appending_its_argument_to_a_global_keeps_the_argument_there(cash_magics, mock_shell, tmp_path):
    log = tmp_path / "runs"
    assert _run_twice(cash_magics, _cells("x", str(log)), log) == 2
    ns = mock_shell.user_ns
    assert ns["KEPT"][0] is ns["l"], "a global holding the argument was put back as a copy"


def test_a_call_appending_a_value_made_from_its_argument_is_still_cached(cash_magics, mock_shell, tmp_path):
    """Control: ``KEPT.append(len(x))`` holds nothing of the argument, and
    the second call is served."""
    log = tmp_path / "runs"
    assert _run_twice(cash_magics, _cells("len(x)", str(log)), log) == 1
    assert mock_shell.user_ns["KEPT"] == [1]
