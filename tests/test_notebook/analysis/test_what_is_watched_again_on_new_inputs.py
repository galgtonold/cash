"""What a verdict learned from earlier runs is learned again for, on new inputs.

An empty ``[heapq.heappush(h, x) for x in pending]`` changed nothing, which
says nothing about the next items, so what a statement or a loop hands
straight to library code is watched again. What only a helper of the user's
is handed (``bt = run_backtest(series, 3)``), or what a draw on an Axes is
handed as data (``ax.bar(names, totals)``), keeps the verdict of its first
run: counting it as changed whenever the inputs move made every reader of
``series`` wait for the backtest, and re-drew a chart nothing reads.

The helper's own handoffs leave alone the globals no call changes in place
(a ``Path``) and a random generator, whose draws are followed as a carrier's
are: ``def slow_col(n): return rng.random(n)`` must not make ``rng`` a
changed global of every statement calling it.

A loop's trust is dropped when a data input changed since it last ran, also
when the loop lists that input among what it may change.
"""

from __future__ import annotations

import ast
import heapq
import io
import pathlib
import random
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from cash.analysis.namespace_effects import callee_handed_globals, rewatch_exempt
from cash.notebook.tracking_state import TrackingState
from cash.notebook.upstream._types import TraceEntry
from cash.notebook.upstream.loop_rules import LoopRules
from cash.source_norm import exact_source_digest

SOURCES = {
    "score": "def score(feats, thr):\n    return [f for f in feats if f > thr]\n",
    "run_backtest": "def run_backtest(series, n):\n    return list(series.iterrows())\n",
    "slow_col": "def slow_col(n):\n    return rng.random(n)\n",
    "seeded": "def seeded(n):\n    return random.random() * n\n",
    "log": "def log(msg):\n    with LOG.open('a') as fh:\n        fh.write(msg)\n",
    "push_global": "def push_global(x):\n    heapq.heappush(H, x)\n",
    "push": "def push(h, x):\n    heapq.heappush(h, x)\n",
    "push_all": "def push_all(h, xs):\n    for x in xs:\n        heapq.heappush(h, x)\n",
    "push_max": "def push_max(h, xs):\n    if xs:\n        heapq.heappush(h, max(xs))\n",
    "push_late": "def push_late(h, xs):\n    if not xs:\n        return 0\n    heapq.heappush(h, xs[0])\n",
    "push_each": "def push_each(h, xs):\n    for x in xs:\n        push(h, x)\n",
    "push_via": "def push_via(h, xs):\n    push_all(h, xs)\n",
    "push_in_comp": "def push_in_comp(h, xs):\n    return [heapq.heappush(h, x) for x in xs]\n",
}


def _namespace() -> dict:
    ns: dict = {"heapq": heapq, "random": random, "np": np}
    for source in SOURCES.values():
        exec(source, ns)  # the helpers under test
    ns.update(
        data=[3, 1],
        n=2,
        h=[],
        H=[],
        pending=[5],
        rows=[],
        rng=np.random.default_rng(0),
        LOG=pathlib.Path("unused.log"),
        buf=io.BytesIO(),
    )
    return ns


def _exempt(stmt: str, ns: dict | None = None) -> set[str]:
    return set(rewatch_exempt(ast.parse(stmt), ns if ns is not None else _namespace(), SOURCES.get))


@pytest.mark.parametrize(
    ("stmt", "exempt"),
    [
        ("bt = run_backtest(data, 3)", {"data"}),
        ("out = score(data, n)", {"data", "n"}),
        ("print(score(data, n))", {"data", "n"}),
        ("rows.append(dict(k=n, err=score(data, n)))", {"data"}),
        ("for k in pending:\n    rows.append(score(data, k))", {"data"}),
    ],
)
def test_what_only_a_helper_is_handed_keeps_its_verdict(stmt, exempt):
    assert _exempt(stmt) == exempt


@pytest.mark.parametrize(
    "stmt",
    [
        "_ = [heapq.heappush(h, x) for x in pending]",
        "np.copyto(data, h)",
        # What the helper hands back is changed in the statement itself.
        "score(data, n)[0].append(1)",
        "np.copyto(score(data, n), h)",
        "a, b = score(data, n)",
    ],
)
def test_what_reaches_library_code_is_watched_again(stmt):
    assert "data" not in _exempt(stmt)
    assert "h" not in _exempt(stmt)


@pytest.mark.parametrize(
    "stmt",
    [
        "push_all(h, data)",
        "n = push_all(h, data)",
        "n = push_max(h, data)",
        "n = push_late(h, data)",
        "n = push_each(h, data)",
        "n = push_via(h, data)",
        "n = push_in_comp(h, data)",
        # A helper that always changes `h`, called on some runs only.
        "for x in data:\n    n = push(h, x)",
        "out = [push(h, x) for x in data]",
    ],
)
def test_what_a_helper_changes_on_some_runs_only_is_watched_again(stmt):
    assert "h" not in _exempt(stmt)


def test_what_a_helper_changes_on_every_run_keeps_its_verdict():
    assert "h" in _exempt("n = push(h, 3)")


def test_a_frame_read_through_a_view_keeps_its_verdict():
    import pandas as pd

    ns = _namespace()
    ns.update(pd=pd, obs=pd.DataFrame({"g": [1, 2]}), arr=np.zeros(3), r="g", d={"h": []})
    assert _exempt("for r in ['g']:\n    codes = pd.Categorical(obs[r]).codes", ns) == {"obs"}
    assert _exempt("obs.loc['g'].plot()", ns) == {"obs"}
    # The object itself, or a container that is not data, is watched again.
    assert "obs" not in _exempt("np.copyto(arr, obs)", ns)
    assert "arr" not in _exempt("np.copyto(arr, obs.values)", ns)
    assert "d" not in _exempt("heapq.heappush(d['h'], 1)", ns)


def test_a_name_also_handed_elsewhere_is_watched_again():
    assert _exempt("out = score(data, n); data.sort()") == {"n"}


def test_a_draw_reads_its_data_but_not_a_buffer():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        ns = _namespace()
        ns.update(fig=fig, ax=ax, names=["a", "b"], totals=[1, 2])
        assert _exempt("ax.bar(names, totals)", ns) == {"names", "totals"}
        ns["emb"] = {"a": [1, 2]}
        assert _exempt("for col in ['a']:\n    ax.plot(emb[col])", ns) == {"emb"}
        assert _exempt("fig.savefig(buf)", ns) == set()
    finally:
        plt.close(fig)


@pytest.mark.parametrize("stmt", ["c = slow_col(n)", "s = seeded(n)", "log('x')"])
def test_a_helper_hands_on_no_generator_module_or_path(stmt):
    assert callee_handed_globals(ast.parse(stmt), _namespace(), SOURCES.get) == frozenset()


def test_a_helper_still_hands_on_a_global_list():
    assert callee_handed_globals(ast.parse("push_global(1)"), _namespace(), SOURCES.get) == frozenset({"H"})


LOOP = "for k in (2, 5, 20):\n    rows.append(score(raw, k))"


def _rules(entry_lineages: dict[str, str]) -> LoopRules:
    tracking = TrackingState()
    tracking.control_outcomes[exact_source_digest(LOOP)] = (entry_lineages, {}, (), "")
    return LoopRules(SimpleNamespace(user_ns={}), tracking)


def _trace(raw_now: str) -> list[TraceEntry]:
    return [
        TraceEntry("raw = load()", {"raw"}, set(), {}, {"raw": raw_now}, False),
        TraceEntry("rows = []", {"rows"}, set(), {}, {"rows": "r0"}, False),
        # The loop lists `raw` among what it may change (it is handed to a
        # helper), so `raw` is an output of the loop and loop-derived too.
        TraceEntry(LOOP, {"rows", "k", "raw"}, {"rows", "raw", "score"}, {"rows": "r0", "raw": raw_now}, {}, False),
    ]


def test_a_loop_whose_data_changed_loses_its_trust_when_it_lists_the_data():
    rules = _rules({"rows": "r0", "raw": "old"})
    changed = rules.loops_reading_changed_data({"rows"}, _trace("new"), {"k"}, {"rows", "k", "raw"})
    assert changed == {"rows"}


def test_a_loop_on_the_same_data_keeps_its_trust():
    rules = _rules({"rows": "r0", "raw": "same"})
    assert rules.loops_reading_changed_data({"rows"}, _trace("same"), {"k"}, {"rows", "k", "raw"}) == set()


def test_a_loop_whose_copy_in_another_cell_ran_since_on_other_data_keeps_its_trust():
    """The same loop text in a cell below ran last, on another ``raw``: the
    record of this copy's own run is the one compared."""
    tracking = TrackingState()
    key = exact_source_digest(LOOP)
    tracking.note_control_outcome(key, ({"rows": "r0", "raw": "same"}, {}, (), ""))
    tracking.note_control_outcome(key, ({"rows": "r1", "raw": "other"}, {}, (), ""))
    rules = LoopRules(SimpleNamespace(user_ns={}), tracking)
    assert rules.loops_reading_changed_data({"rows"}, _trace("same"), {"k"}, {"rows", "k", "raw"}) == set()
    assert rules.loops_reading_changed_data({"rows"}, _trace("new"), {"k"}, {"rows", "k", "raw"}) == {"rows"}


# A helper read off a project module (``import btlib``; ``btlib.run_backtest``)
# is a helper of the user's as much as one imported by name: what only it is
# handed keeps its verdict too. Its source is read by the dotted name.
MODULE_SOURCES = {
    "lib.run_backtest": SOURCES["run_backtest"],
    "lib.push": SOURCES["push"],
    "lib.sub.score": SOURCES["score"],
    "lib.trim": "def trim(df, limit):\n    if max(df) > limit:\n        df[0] = 0\n    return len(df)\n",
}


def _module_namespace() -> dict:
    ns = _namespace()
    lib = ModuleType("lib")
    lib.sub = ModuleType("lib.sub")
    for dotted, source in MODULE_SOURCES.items():
        holder = lib
        *path, fname = dotted.split(".")[1:]
        for part in path:
            holder = getattr(holder, part)
        scope: dict = {"heapq": heapq}
        exec(source, scope)  # the helpers under test
        setattr(holder, fname, scope[fname])
    ns["lib"] = lib
    ns["obj"] = SimpleNamespace(run_backtest=lib.run_backtest)
    return ns


def _module_exempt(stmt: str) -> set[str]:
    return set(rewatch_exempt(ast.parse(stmt), _module_namespace(), MODULE_SOURCES.get))


@pytest.mark.parametrize(
    ("stmt", "exempt"),
    [
        ("bt = lib.run_backtest(data, 3)", {"data"}),
        ("out = lib.sub.score(data, n)", {"data", "n"}),
        ("for k in pending:\n    rows.append(lib.sub.score(data, k))", {"data"}),
    ],
)
def test_what_only_a_module_helper_is_handed_keeps_its_verdict(stmt, exempt):
    assert _module_exempt(stmt) == exempt


def test_what_a_module_helper_changes_on_some_runs_only_is_watched_again():
    assert "h" not in _module_exempt("for x in data:\n    n = lib.push(h, x)")
    assert "h" in _module_exempt("n = lib.push(h, 3)")


def test_what_a_module_helper_changes_itself_is_watched_again():
    # The statement's text analysis reads no helper off a module, so the
    # watch is all that sees ``df[0] = 0`` on the inputs that take the branch.
    assert _module_exempt("out = lib.trim(data, n)") == {"n"}


def test_a_helper_read_off_an_object_is_watched_again():
    # A method's receiver is a parameter the call does not show.
    assert _module_exempt("bt = obj.run_backtest(data, 3)") == set()
