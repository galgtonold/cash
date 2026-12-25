"""A cell run alone, for which cash runs a statement above it that changes
one of the user's modules, says so (NOTEBOOK-REPAIR-MODULE).

``import lib`` | ``a = lib.note(8)`` | ``print(a)``, where ``note`` appends
to a list the module holds and returns its length. Run only the last cell,
then Run All: cash prints 2, plain Python 1 (plain Jupyter prints 2 after a
second Run All). The module keeps what the repair did. cash keeps the
repair and warns on the cell it ran it for; a plain Run All is quiet.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(180), pytest.mark.fresh_kernel]

LIB = "SEEN = []\nFACTOR = 2\ndef note(x):\n    SEEN.append(x)\n    return len(SEEN)\ndef scale(x):\n    return x * FACTOR\n"
CODE = "NOTEBOOK-REPAIR-MODULE"


def _notebook(nb_runner, cells):
    (nb_runner.work_dir / "lib_repair_note.py").write_text(LIB, encoding="utf-8")
    nb_runner.create_notebook(["import cash\n%cash_on", "import lib_repair_note as lib", *cells])
    nb_runner.start_kernel()


@pytest.mark.parametrize(
    ("cells", "names", "printed"),
    [
        (["a = lib.note(8)", "print('A', a)"], "'a = lib.note(8)'", "A 2"),
        (["a = lib.scale(8)", "lib.FACTOR = 7", "print('A', a)"], "'lib.FACTOR = 7'", "A 56"),
    ],
)
def test_the_last_cell_alone_then_run_all_warns_once(nb_runner, cells, names, printed):
    _notebook(nb_runner, cells)
    last = len(cells) + 2
    nb_runner.run_cell(last)
    alone = nb_runner.get_raw_output(last)
    assert CODE in alone and names in alone, alone
    nb_runner.run_all()
    outputs = [nb_runner.get_raw_output(n) for n in range(1, last + 1)]
    # The behaviour is kept, and the Run All itself is quiet.
    assert printed in outputs[-1], outputs[-1]
    assert not any(CODE in text for text in outputs), outputs


def test_a_plain_run_all_is_quiet(nb_runner):
    _notebook(nb_runner, ["a = lib.note(8)", "lib.FACTOR = 7", "print('A', a)"])
    nb_runner.run_all()
    outputs = [nb_runner.get_raw_output(n) for n in range(1, 6)]
    assert "A 1" in outputs[-1], outputs[-1]
    assert not any(CODE in text for text in outputs), outputs
