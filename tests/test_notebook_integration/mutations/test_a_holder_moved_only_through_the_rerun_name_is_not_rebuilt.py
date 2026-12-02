"""A cell run again that changes ``train`` in place, then the cell under it.

``train = data['train']``: ``data``'s dict holds the frame ``train`` names,
so each ``train[...] = ...`` moves ``data`` on too. After a Run All, the
cells below had moved both past what the cells above give them; a run again
of ``train['g'] = ...`` took ``train`` back to the cells above, as a cell that
writes what it reads does, but left ``data`` ahead. The next cell then found
``data`` ahead of the cells above and rebuilt ``data`` and ``train`` from the
top before it ran: ``train = data['train']``, ``train['f'] = slow(...)`` and
``train['g'] = ...`` again, on every such cell (0.1 s next to a list of three
million records, which every one of those statements reads past).

``data`` is taken back with ``train`` only when every change that moved it
went through that frame. One made through another of its objects still
rebuilds it, and what the cell is given is what its live state holds.
"""

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.upstream, pytest.mark.timeout(300)]

SETUP = "import pandas as pd\ndef slow(x):\n    return x"


def _scheduled(trace):
    return [r["stmt"] for r in trace.rerun if r.get("event") == "schedule_reexec"]


def test_the_cell_under_a_rerun_holder_change_rebuilds_nothing(upstream_trace, nb_runner):
    cells = [
        SETUP,
        "data = {'train': pd.DataFrame({'x': [1.0, 2.0]}), 'test': pd.DataFrame({'x': [5.0]})}",
        "train = data['train']",
        "train['f'] = slow(train.x * 2)",
        "train['g'] = train.x * 3",
        "train['h'] = train.x * 4",
        "train['k'] = train.x * 5",
        "r = (list(data['train'].columns), data['train'] is train)",
    ]

    def rerun(runner):
        runner.run_cell(5)
        runner.run_cell(6)
        runner.run_cell(7)
        runner.run_cell(8)

    trace = upstream_trace(cells, rerun)
    assert _scheduled(trace) == []
    # As plain Python leaves them: every column, the one frame under both names.
    assert nb_runner.peek("r") == "(['x', 'f', 'g', 'h', 'k'], True)"


def test_a_holder_also_changed_through_another_object_is_still_rebuilt(upstream_trace, nb_runner):
    cells = [
        SETUP,
        "data = {'train': pd.DataFrame({'x': [1.0, 2.0]}), 'test': pd.DataFrame({'x': [5.0]})}",
        "train = data['train']",
        "test = data['test']",
        "train['g'] = train.x * 3",
        "s = list(data['test'].columns)",
        "test['z'] = test.x + 1",
    ]

    def rerun(runner):
        runner.run_cell(5)
        runner.run_cell(6)

    trace = upstream_trace(cells, rerun)
    # ``data`` moved through ``test``'s frame too: not taken back with
    # ``train``, so the cell reading it is not served from the cells above
    # while the live frame says otherwise.
    assert "test = data['test']" in _scheduled(trace)
    assert nb_runner.peek("s == list(data['test'].columns)") == "True"
    assert nb_runner.peek("data['test'] is test and data['train'] is train") == "True"
