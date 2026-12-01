"""A decorated function a cell calls that looks a logger up reads its level now.

``@cash.cache def decorated_level(n): return logging.getLogger(n).level``,
called by a cell below one setting the level: the cell's watch of what its
calls find by a lookup (`lookups_seen`) collects for the decorated call
too, and the call's entry keeps the logger with its state. Editing the
level above served the decorated call the level of the run before.
"""

from __future__ import annotations

import logging

import pytest

from tests._cell_driver import run_cash_cell

NAME = "cash_ut_cell_found_by_lookup"


@pytest.fixture
def levels():
    logger = logging.getLogger(NAME)
    saved = logger.level
    yield logger
    logger.setLevel(saved)


@pytest.fixture
def stores_everything(cash_instance):
    """Statements and calls stored however cheap, as on a slow machine."""
    cash_instance.config.min_execution_time_to_cache_seconds = 0.0
    cash_instance.config.call_cost_floor_seconds = 0.0


DEFS = "import logging, cash\n@cash.cache\ndef decorated_level(n):\n    return logging.getLogger(n).level\n"


@pytest.mark.parametrize("reader", ["x = decorated_level(NAME)", "x = [decorated_level(NAME)][0] + 0"])
def test_the_level_set_above_is_read(cash_magics, stores_everything, levels, reader):
    """A cell calling a decorated function that looks the logger up, below
    a cell setting its level: the cell's own watch collects for the call,
    and editing the level above runs it again."""
    cash_magics.shell.user_ns["NAME"] = NAME
    cells = [DEFS, f"logging.getLogger({NAME!r}).setLevel(3)", reader]
    for cell in cells:
        run_cash_cell(cash_magics, cell, cells=cells)
    assert cash_magics.shell.user_ns["x"] == 3

    cells[1] = f"logging.getLogger({NAME!r}).setLevel(7)"
    run_cash_cell(cash_magics, cells[1], cells=cells)
    run_cash_cell(cash_magics, cells[2], cells=cells)

    assert cash_magics.shell.user_ns["x"] == 7
