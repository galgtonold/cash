"""A call inside a statement that sets state on a module is not stored, so
no hit of it skips the set.

``import lib`` and ``def f(v): lib.FACTOR = v; return v``, then ``a =
lib.scale(3)``, ``r = f(5)``, ``b = lib.scale(3)``: Run All gives ``(6,
15)``. The statement ``r = f(5)`` runs every time so the module has
``FACTOR`` (``Sets state on module``), but the call ``f(5)`` inside it was
stored once it took longer than the call floor (3 ms: a loaded machine,
or a slow ``f``). After a restart, the cell run alone ran the cells above
and the call was served: ``FACTOR`` stayed 2 and ``b`` came out 6.
"""

from __future__ import annotations

import ast
import types

import pytest

from cash.notebook.call_unit import call_site_is_cacheable
from tests._cell_driver import run_cash_cell
from tests.conftest import ABOVE_PERSISTENCE_FLOOR_S as F
from tests.test_notebook.upstream.test_a_stream_kept_on_an_object_or_a_module_value_set_in_a_function_above_runs_before_a_cell_run_alone import (
    IMPORT,
    _after_a_restart,
    _fresh_kernel,
    _run_all_plain,
    lib_module,  # noqa: F401 - a fixture
)

SLOW = f"\nimport time\ndef f(v):\n    time.sleep({F})\n    lib.FACTOR = v"
CASES = {
    "its result kept": [f"{IMPORT}{SLOW}\n    return v", "a = lib.scale(3)", "r = f(5)", "b = lib.scale(3)"],
    "its result used": [f"{IMPORT}{SLOW}\n    return v", "a = lib.scale(3)", "r = f(5) + 1", "b = lib.scale(3)"],
    "a bare call": [f"{IMPORT}{SLOW}", "a = lib.scale(3)", "f(5)", "b = lib.scale(3)"],
}
STARTS = pytest.mark.parametrize("start", [_fresh_kernel, _after_a_restart], ids=["fresh kernel", "after a restart"])


@STARTS
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_module_value_is_set_before_the_cell(cash_magics, lib_module, case, start):  # noqa: F811 - lib_module is the fixture imported above
    cells = [*CASES[case], "out = (a, b)"]
    expected = _run_all_plain(cells)

    start(cash_magics, cells)

    assert cash_magics.shell.user_ns["out"] == expected


def _gate(source: str, user_ns: dict) -> tuple[bool, list[str]]:
    return call_site_is_cacheable(
        ast.parse(source).body[0].value,
        user_ns=user_ns,
        annotation=None,
        is_stateful_call=lambda name: False,
        scan_forbidden=lambda code, ns, tree: [],
    )


def test_the_gate_refuses_a_call_that_sets_state_on_a_module(cash_magics, lib_module):  # noqa: F811 - lib_module is the fixture imported above
    run_cash_cell(
        cash_magics, f"{IMPORT}\ndef f(v):\n    lib.FACTOR = v\n    return v\ndef g(v):\n    return lib.FACTOR + v"
    )
    ns = cash_magics.shell.user_ns
    ok, reasons = _gate("f(5)", ns)
    assert not ok
    assert any("Sets state on module: lib_scale_set" in r for r in reasons), reasons
    # The positive control: a call that only reads the module.
    ok, reasons = _gate("g(5)", ns)
    assert ok, reasons


def test_a_call_that_sets_nothing_on_a_module_is_still_cacheable():
    ns = {"np": types.ModuleType("numpy"), "h": lambda v: v}
    ok, reasons = _gate("h(5)", ns)
    assert ok, reasons
