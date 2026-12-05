"""A share check with no variable it could take as an anchor walks once.

When the variables holding a statement's outputs refuse it, the check walks
again with anchors: variables left as they were, bound again on a restore.
``for p in points: total += p.x`` over 200,000 records was walked twice,
0.06 s each, though no variable it met could be an anchor: the second walk
asked the same variables, took none, and refused the same. On the PC that
put the loop past its 0.1 s budget, and it was refused as out of time
instead of for the holder it had found. The first walk now notes the
variables it would ask, and the second runs only when one of them can be
an anchor.
"""

from __future__ import annotations

import pytest

from cash.notebook.statement import output_refusals
from cash.notebook.statement import processor as processor_module
from tests._cell_driver import run_cash_cell

SETUP = "class P:\n    def __init__(s, i):\n        s.x = i\npoints = [P(i) for i in range(50)]"
LOOP = "total = 0\nfor p in points:\n    total += p.x"


@pytest.fixture
def walks(monkeypatch):
    """The output names of each share walk, the variables asked as anchors,
    and whether any may be one (``seen["may"]``, or as cash answers)."""
    seen: dict[str, list] = {"walks": [], "asked": [], "may": []}
    group, anchorable = output_refusals.share_group, processor_module.StatementProcessor._anchorable

    def share(names, *args, **kwargs):
        seen["walks"].append(sorted(names))
        return group(names, *args, **kwargs)

    def asking(self, run):
        answer = anchorable(self, run)

        def ask(name):
            seen["asked"].append(name)
            return answer(name) and not seen["may"]

        return ask

    monkeypatch.setattr(output_refusals, "share_group", share)
    monkeypatch.setattr(processor_module.StatementProcessor, "_anchorable", asking)
    return seen


def _run(cash_magics, cash_instance, walks, setup):
    cash_instance.config.min_execution_time_to_cache_seconds = 0.0
    run_cash_cell(cash_magics, setup)
    walks["walks"].clear()
    walks["asked"].clear()
    run_cash_cell(cash_magics, LOOP)
    assert cash_magics.shell.user_ns["total"] == sum(range(50))
    return [names for names in walks["walks"] if "p" in names]


def test_with_no_anchor_to_take_the_loop_is_walked_once(cash_magics, cash_instance, walks):
    """``points`` cannot be an anchor (in a kernel its digest was not the one
    its lineage recorded): one walk."""
    walks["may"].append(False)
    loop_walks = _run(cash_magics, cash_instance, walks, SETUP)

    assert len(loop_walks) == 1, (loop_walks, walks["asked"])
    # Asked once each, for the retry it did not take.
    assert walks["asked"] and len(walks["asked"]) == len(set(walks["asked"])), walks["asked"]


def test_with_an_anchor_to_take_the_retry_runs(cash_magics, cash_instance, walks):
    """In process, ``points`` can be an anchor: the retry walks again."""
    loop_walks = _run(cash_magics, cash_instance, walks, SETUP)

    assert len(loop_walks) == 2, loop_walks
    assert "points" in walks["asked"], walks["asked"]
