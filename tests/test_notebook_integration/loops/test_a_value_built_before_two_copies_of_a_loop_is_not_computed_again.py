"""A value built before two cells running the same loop is not computed again.

``i = rated(sum(map(sum, n)))`` reads ``n`` before two cells each run
``for row in n: row.append(len(row))``, and a cell below sets the
``CFG['rate']`` that ``rated`` reads. The second loop's run replaced the
record of the first one's, the check of ``print(i)`` took ``n`` for stale
and ran ``i = ...`` again with the new rate: Run All printed 36 where plain
Python prints 12.
"""

import pytest

pytestmark = [pytest.mark.loops, pytest.mark.upstream, pytest.mark.timeout(120)]

LOOP = "for row in n:\n    row.append(len(row))"
CELLS = [
    "CFG = {'rate': 4}\ndef rated(x):\n    return x * CFG['rate']",
    "n = [[1], [2]]",
    "i = rated(sum(map(sum, n)))",
    LOOP,
    LOOP + "\n# the same loop again (the runner sends no cell ids)",
    "CFG['rate'] = i",
    "print(i)",
]


def _plain() -> dict:
    ns: dict = {}
    for cell in CELLS:
        exec(cell, ns)
    return ns


def test_run_all_prints_what_plain_python_prints(nb_runner):
    plain = _plain()
    nb_runner.create_notebook(CELLS)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert nb_runner.get_output(7).strip().splitlines()[-1] == str(plain["i"]) == "12"
    assert nb_runner.peek("i") == "12"
    assert nb_runner.peek("CFG") == repr(plain["CFG"])
    assert nb_runner.peek("n") == repr(plain["n"])
