"""An environment variable set in a cell below a reader does not reach the reader.

``os.environ['MODE'] = 'a'``, ``t = os.environ['MODE'] + slow()``,
``os.environ['MODE'] = 'b'``, ``u = t + '!'``: running the last cell keyed
``t`` on the value the environment holds after the whole notebook, ``'b'``,
and ran it again with it. ``u`` was ``'bNone!'`` where a plain kernel and a
top-to-bottom run give ``'aNone!'``. The values a statement read are now the
ones it saw when it ran, as for the data of a local module.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(240)]

SLOW = "import os, time\ndef slow():\n    time.sleep(0.3)\n    return str(None)\n"


def _cells(var, reader):
    return [
        SLOW + f"os.environ['{var}'] = 'a'",
        reader,
        f"os.environ['{var}'] = 'b'",
        "u = t + '!'\nprint('U', u)",
    ]


@pytest.fixture
def var(tmp_path):
    """A name of its own: the warm kernel keeps its environment between tests."""
    return f"CASH_TEST_MODE_{abs(hash(str(tmp_path))) % 10**8}"


def test_a_setting_below_the_reader(nb_runner, var):
    nb_runner.create_notebook(_cells(var, f"t = os.environ['{var}'] + slow()"))
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "U aNone!" in nb_runner.get_output(4), nb_runner.get_raw_output(4)

    nb_runner.run_cell(4)
    assert nb_runner.peek("u") == "'aNone!'", nb_runner.get_raw_output(4)

    # An edit of the setting above still reaches the reader.
    nb_runner.set_cell_source(1, SLOW + f"os.environ['{var}'] = 'c'")
    nb_runner.run_all()
    assert nb_runner.peek("u") == "'cNone!'", nb_runner.get_raw_output(4)


def test_a_setting_below_a_module_function_reading_it(nb_runner, tmp_path, var):
    (tmp_path / "envlib.py").write_text(f"import os\ndef mode():\n    return os.environ['{var}']\n", encoding="utf-8")
    cells = _cells(var, "import envlib\nt = envlib.mode() + slow()")
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "U aNone!" in nb_runner.get_output(4), nb_runner.get_raw_output(4)

    nb_runner.run_cell(4)
    assert nb_runner.peek("u") == "'aNone!'", nb_runner.get_raw_output(4)


def test_after_a_restart(nb_runner, var):
    nb_runner.create_notebook(_cells(var, f"t = os.environ['{var}'] + slow()"))
    nb_runner.start_kernel()
    nb_runner.run_all()

    nb_runner.restart()
    nb_runner._init_cash()
    nb_runner.run_all()
    assert nb_runner.peek("u") == "'aNone!'", nb_runner.get_raw_output(4)
    nb_runner.run_cell(4)
    assert nb_runner.peek("u") == "'aNone!'", nb_runner.get_raw_output(4)


def test_a_change_from_outside_is_seen(nb_runner, var):
    """Set outside the notebook's cells, as a shell or a launcher would: the
    reader follows it, though a cell below sets the variable too."""
    nb_runner.create_notebook(_cells(var, f"t = os.environ['{var}'] + slow()"))
    nb_runner.start_kernel()
    nb_runner.run_all()
    nb_runner.run_cell(4)
    assert nb_runner.peek("u") == "'aNone!'", nb_runner.get_raw_output(4)

    nb_runner.peek(f"__import__('os').environ.__setitem__('{var}', 'z')")
    nb_runner.run_cell(4)
    assert nb_runner.peek("u") == "'zNone!'", nb_runner.get_raw_output(4)


def test_a_setting_below_a_notebook_function_reading_it(nb_runner, var):
    """The read inside a function of the notebook, defined with the first
    setting: the function's identity, in every key that names it, read the
    environment live, so the check before the last cell ran the reader
    again with ``6`` on the first Run All."""
    cells = [
        f"import os\nos.environ['{var}'] = '2'\ndef mode():\n    return int(os.environ['{var}'])",
        "t = [mode()]",
        f"os.environ['{var}'] = str(6)",
        "print('T', t)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "T [2]" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    nb_runner.run_all()
    assert "T [2]" in nb_runner.get_output(4), nb_runner.get_raw_output(4)
    assert nb_runner.peek("t") == "[2]"


def test_a_setting_below_a_reader_whose_helper_reads_a_global_changed_below(nb_runner, var):
    """The reader also calls a function reading a dict a cell below changes
    in place: the check before the last cell keyed that global as the
    kernel holds it now, found no record of what the reader read, keyed it
    with the environment the whole notebook left, and ran it again with
    ``2``: 47 where a plain run prints 50."""
    cells = [
        "import os",
        f"os.environ['{var}'] = '5'\ndef mode():\n    return int(os.environ['{var}'])",
        "C = {'r': 9, 't': [1]}\ndef rated(x):\n    return x * C['r']",
        "a = mode() + rated(5)",
        f"C['t'].append(1)\nos.environ['{var}'] = '2'",
        "print('A', a)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "A 50" in nb_runner.get_output(6), nb_runner.get_raw_output(6)
    nb_runner.run_all()
    assert "A 50" in nb_runner.get_output(6), nb_runner.get_raw_output(6)
    assert nb_runner.peek("a") == "50"


def test_a_setting_below_a_reader_whose_helper_changes_its_own_global(nb_runner, var):
    """The same with a helper that appends to a list of its own: the
    reader ran twice, ``K`` held two entries and ``s`` the later setting."""
    cells = [
        "import os",
        f"os.environ['{var}'] = '2'",
        "K = []\ndef keep(x):\n    K.append(x)\n    return 1",
        f"s = [keep(5), int(os.environ['{var}'])]",
        f"os.environ['{var}'] = '5'",
        "print('K', K)",
        "print('S', s)",
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert "K [5]" in nb_runner.get_output(6), nb_runner.get_raw_output(6)
    assert "S [1, 2]" in nb_runner.get_output(7), nb_runner.get_raw_output(7)


@pytest.mark.parametrize(
    ("reader", "last", "first", "again"),
    [
        ("i = mode() + 1", "l = push(list(push([1], i)), 5)\nprint('L', l)", "L [1, 10, 5]", "L [1, 10, 5]"),
        ("x = [mode()]", "x.append(5)\nprint('L', x)", "L [9, 5]", "L [9, 5, 5]"),
    ],
)
def test_the_last_cell_run_alone_after_run_all(nb_runner, var, reader, last, first, again):
    """Its check rebuilt the value the last cell changes (or that cash
    takes it to change: a function appending to its first argument) by
    running the reader again, which read the ``'1'`` set below it: the cell
    printed ``[1, 2, 5]``. The reader is not run again, and the cell runs as
    written, on the values in memory, as a plain kernel runs it."""
    cells = [
        f"import os\nos.environ['{var}'] = '9'\ndef mode():\n    return int(os.environ['{var}'])",
        reader,
        "def push(items, x):\n    items.append(x)\n    return items",
        f"os.environ['{var}'] = '1'",
        last,
    ]
    nb_runner.create_notebook(cells)
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert first in nb_runner.get_output(5), nb_runner.get_raw_output(5)
    nb_runner.run_cell(5)
    assert again in nb_runner.get_output(5), nb_runner.get_raw_output(5)
    assert "NOTEBOOK-REPAIR-GAP" in nb_runner.get_raw_output(5), nb_runner.get_raw_output(5)[-600:]
