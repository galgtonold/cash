"""A name imported from a module holds what the module holds now, which a cell may have changed.

``from mylib import CONFIG``, ``i = CONFIG['k'] + 1``, ``f = slow(i)``,
``CONFIG['k'] = i``: the second Run All of a plain kernel imports the same
dict, which the first run left at ``k = 8``, and prints ``[9] 9``. cash
printed ``[8] 9``, silently: the import gave ``CONFIG`` the lineage of the
file's value whatever the module held, so ``i`` was keyed as on the first
run and ``f`` was served the entry it stored, though ``i`` itself was
recomputed to 9. The name the import binds to the data now carries what
the data holds in its lineage, as a read of ``mylib.CONFIG`` keys on it.
"""

from __future__ import annotations

import os
import sys

import pytest

from cash.backends.file_backend import FileBackend
from tests._cell_driver import run_cash_cell
from tests.conftest import ABOVE_PERSISTENCE_FLOOR_S

LIB = "CONFIG = {'k': 7}\nK = 7\nL = [7]\ndef helper():\n    return 1\n"

SLOW = f"import time\ndef slow(v):\n    time.sleep({ABOVE_PERSISTENCE_FLOOR_S})\n    return [v]"

#: Each notebook: what it reads from the module, and how a cell below changes it.
NOTEBOOKS = {
    "a_dict_changed_by_item": ["from {m} import CONFIG", SLOW, "i = CONFIG['k'] + 1", "f = slow(i)", "CONFIG['k'] = i"],
    "a_dict_imported_under_another_name": [
        "from {m} import CONFIG as cfg",
        SLOW,
        "i = cfg['k'] + 1",
        "f = slow(i)",
        "cfg['k'] = i",
    ],
    "a_list_appended_to": ["from {m} import L", SLOW, "i = L[-1] + 1", "f = slow(i)", "L.append(i)"],
    "a_number_set_on_the_module": [
        "import {m}\nfrom {m} import K",
        SLOW,
        "i = K + 1",
        "f = slow(i)",
        "{m}.K = i",
    ],
    "read_and_changed_in_one_cell": [
        "from {m} import CONFIG",
        SLOW,
        "i = CONFIG['k'] + 1\nf = slow(i)\nCONFIG['k'] = i",
    ],
}


@pytest.fixture
def clean_backend(tmp_path):
    """A file backend in place of the in-memory one: what a later kernel
    reads must outlive the session."""
    backend = FileBackend(cache_dir=str(tmp_path / "cache"))
    yield backend
    backend.clear()


@pytest.fixture
def lib(tmp_path, monkeypatch):
    name = f"_imported_data_{os.getpid()}_{id(tmp_path)}"
    (tmp_path / f"{name}.py").write_text(LIB, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield name
    sys.modules.pop(name, None)


@pytest.fixture
def stores_everything(cash_instance):
    """Every statement stored however quick, as on a slow machine: ``i =
    CONFIG['k'] + 1`` is served too when its key says nothing changed, so
    the outcome does not hang on how long a statement took."""
    cash_instance.config.min_execution_time_to_cache_seconds = 0.0
    cash_instance.config.call_cost_floor_seconds = 0.0


def _run_all(magics, cells, statuses: dict[str, str] | None = None) -> tuple[list[int], int]:
    """Run every cell in order; fill *statuses* with each statement's outcome."""
    for cell in cells:
        run_cash_cell(magics, cell, cells=cells)
        if statuses is not None:
            for row in magics.cash_status("dict")["last_cell"]["statements"]:
                if row.get("code"):
                    statuses[row["code"]] = str(row.get("status"))
    user_ns = magics.shell.user_ns
    return user_ns["f"], user_ns["i"]


@pytest.mark.parametrize("notebook", list(NOTEBOOKS))
def test_each_run_all_reads_what_the_run_before_left(cash_magics, stores_everything, lib, notebook):
    cells = [cell.format(m=lib) for cell in NOTEBOOKS[notebook]]

    runs = [_run_all(cash_magics, cells) for _ in range(3)]

    # What a plain kernel gives for three Run Alls.
    assert runs == [([8], 8), ([9], 9), ([10], 10)]


def test_the_slow_statement_runs_again_on_the_second_run_all(cash_magics, lib):
    """Default settings, as found: ``f = slow(i)`` alone is stored."""
    cells = [cell.format(m=lib) for cell in NOTEBOOKS["a_dict_changed_by_item"]]
    assert _run_all(cash_magics, cells) == ([8], 8)

    assert _run_all(cash_magics, cells) == ([9], 9)


def test_an_unchanged_module_keeps_its_readers_served(cash_magics, stores_everything, lib):
    """Positive control: nothing changes ``CONFIG``, and the second Run All
    serves ``f`` from the entry the first one stored."""
    cells = [f"from {lib} import CONFIG", SLOW, "i = CONFIG['k'] + 1", "f = slow(i)"]
    _run_all(cash_magics, cells)

    statuses: dict[str, str] = {}
    assert _run_all(cash_magics, cells, statuses) == ([8], 8)

    assert "RESTORED" in statuses["f = slow(i)"], statuses


def test_what_a_from_import_binds_is_module_data(lib):
    """The data the import binds, by the name it binds and the module's
    label for it; never a function, an import inside a function, or one
    from a module not loaded yet."""
    from cash.notebook.callee_reach import local_module_data_imported

    assert local_module_data_imported(f"from {lib} import CONFIG") == []  # not loaded yet
    module = __import__(lib)

    assert local_module_data_imported(f"from {lib} import CONFIG as cfg, helper, K") == [
        ("cfg", f"{lib}.CONFIG", module.CONFIG),
        ("K", f"{lib}.K", 7),
    ]
    assert local_module_data_imported("from json import JSONDecoder") == []
    assert local_module_data_imported(f"def f():\n    from {lib} import CONFIG") == []


@pytest.mark.parametrize("changed", [True, False], ids=["changed", "unchanged"])
def test_the_import_run_again_gives_the_name_the_lineage_of_what_it_holds(cash_magics, lib, changed):
    """The import run again after ``CONFIG['k'] = 9`` binds another value
    than the first time, and ``CONFIG`` gets another lineage; with nothing
    changed, the same one."""
    imports = f"from {lib} import CONFIG"
    cells = [imports, "CONFIG['k'] = 9" if changed else "x = CONFIG['k']"]
    run_cash_cell(cash_magics, imports, cells=cells)
    first = cash_magics.tracking_state.variable_lineage["CONFIG"]
    run_cash_cell(cash_magics, cells[1], cells=cells)

    run_cash_cell(cash_magics, imports, cells=cells)

    again = cash_magics.tracking_state.variable_lineage["CONFIG"]
    assert (again != first) is changed


def test_a_restart_serves_the_run_from_the_file_again(cash_magics, lib):
    """After a restart the module is read from its file again: ``CONFIG``
    holds what the first run's import bound, and its reader is served."""
    cells = [cell.format(m=lib) for cell in NOTEBOOKS["a_dict_changed_by_item"]]
    assert _run_all(cash_magics, cells) == ([8], 8)

    cash_magics.tracking_state.reset_session_state()
    cash_magics._upstream_checker.simulator.cache.reset()
    cash_magics._upstream_checker.simulator.probe.reset()
    for name in [n for n in cash_magics.shell.user_ns if n in ("CONFIG", "i", "f", "slow", "time")]:
        cash_magics.shell.user_ns.pop(name)
    sys.modules.pop(lib, None)

    statuses: dict[str, str] = {}
    assert _run_all(cash_magics, cells, statuses) == ([8], 8)
    assert "RESTORED" in statuses["f = slow(i)"], statuses
