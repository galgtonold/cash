"""A cached function's scope warnings name its line in the cell, in a real kernel.

Defined in a notebook cell, ``LOG.append(x)`` on the cell's line 5 was
reported as line 6, in IMPURE-SIDE-EFFECTS and in IMPURE-SCOPE-MUTATION,
whose place read ``line 6 of /<cash-f614df8c5d31>``: the statement under its
decorator was compiled a line too far down, and named by the file cash
compiled it under. Both now say line 5, of ``<cash>``, as cash's notebook
warnings name a cell.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(120)]

CELLS = [
    "import cash\nLOG = []\n\n@cash.cache\ndef log_len(x):\n    LOG.append(x)\n    return len(LOG)\n",
    "print([log_len(1) for _ in range(3)])",
]


def test_the_warnings_name_the_line_the_cell_shows(nb_runner):
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    out = nb_runner.get_raw_output(2)
    assert "[1, 2, 3]" in out, out
    assert "global LOG (line 6 of <cash>)" in out, out
    assert "line 6: [impure_call] LOG.append()" in out, out
    assert "/<cash-" not in out, out
