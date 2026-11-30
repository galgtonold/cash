"""A cached bound method whose body binds attributes on its instance is
served from the second call on an equal instance, with those attributes
bound again by the hit.

NiMARE caches ``self._fit`` (nilearn's ``CacheMixin._cache``), which gives
the estimator four new attributes. Its body is recorded, but the record could
not be built (it ran code no name holds), so its entry was stored with a
check of the function's state in full, built after the body: with the four
attributes in it. Every later call builds that state before its body, so it
never matched and every call ran. The check is built before the body, as
the key is.

Nothing is served that plain Python would compute differently: a change to
the instance, a global or a captured value between calls still runs the
call, and a body that changes what it reads behaves as with the trace off.
"""

from __future__ import annotations

import sys

import pytest

from cash import Cash

#: Code no name holds: a call that runs it has no record to be checked on.
UNNAMED = {"post": lambda v: v}
SCALE = 2
STATE = {"n": 0}
N = [1]


def _identity(v):
    return v


#: The same, with code a name holds: the call is checked on its record.
NAMED = {"post": _identity}

#: Which table the code below runs through, per test (`_through`).
TABLES = {"untraced": UNNAMED, "traced": NAMED}
POST = {"post": None}


class Estimator:
    def __init__(self, k=2):
        self.k = k
        self.memory = None

    def _fit(self, x):
        self.memory_ = {"location": self.memory}
        self.coef_ = POST["post"](x * self.k) * SCALE
        self.n_features_ = 3
        self.fitted_ = True
        return self.coef_ + 1


@pytest.fixture(params=["untraced", "traced"])
def record(request, monkeypatch):
    """Run with the trace on, the body's record missing or present."""
    monkeypatch.setenv("CASH_TRACE", "1")
    monkeypatch.setitem(POST, "post", TABLES[request.param]["post"])
    return request.param


def _fit_on_fresh(cache, k=2, x=5):
    est = Estimator(k)
    fit = cache.cache(est._fit)
    result = fit(x)
    return result, list(vars(est).items()), fit.cache_info()["hits"]


def _plain(k=2, x=5):
    est = Estimator(k)
    return est._fit(x), list(vars(est).items())


def test_the_second_call_on_an_equal_instance_is_served_with_its_attributes(disk_cash, record):
    runs = [_fit_on_fresh(disk_cash) for _ in range(3)]
    plain = _plain()
    assert [(r, attrs) for r, attrs, _ in runs] == [plain] * 3
    assert [hits for *_, hits in runs] == [0, 1, 1], f"{record}: the fit ran again on an equal instance"


def test_a_second_process_serves_the_first_ones_entry(tmp_path, record):
    first = _fit_on_fresh(Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False))
    second = _fit_on_fresh(Cash(cache_dir=str(tmp_path / ".cash"), register_magic=False))
    assert first[:2] == second[:2] == _plain()
    assert (first[2], second[2]) == (0, 1)


def test_a_changed_instance_runs_again(disk_cash, record):
    _fit_on_fresh(disk_cash)
    result, attrs, hits = _fit_on_fresh(disk_cash, k=3)
    assert (result, attrs) == _plain(k=3)
    assert hits == 0


def test_a_changed_global_runs_again(disk_cash, record, monkeypatch):
    _fit_on_fresh(disk_cash)
    monkeypatch.setattr(sys.modules[__name__], "SCALE", 7)
    result, attrs, hits = _fit_on_fresh(disk_cash)
    assert (result, attrs) == _plain()
    assert hits == 0


def _scaled_by(factor):
    def scaled(x):
        return POST["post"](x) * factor[0]

    return scaled


def test_a_changed_captured_value_runs_again(disk_cash, record):
    factor = [2]
    scaled = disk_cash.cache(_scaled_by(factor))
    assert [scaled(5), scaled(5)] == [10, 10]
    factor[0] = 3
    assert scaled(5) == 15
    assert scaled.cache_info()["hits"] == 1


# -- bodies that change what they read ------------------------------------


def _bump():
    STATE["n"] += 1


def bumps_through_a_helper(x):
    _bump()
    return POST["post"](x) + STATE["n"]


def rebinds_a_global(x):
    global N
    N = [N[0] + 1]
    return POST["post"](x) + N[0]


def _counting():
    box = [0]

    def counts_in_a_cell(x):
        box[0] += 1
        return POST["post"](x) + box[0]

    return counts_in_a_cell


BODIES = {
    "a global a helper changes": lambda: bumps_through_a_helper,
    "a global it rebinds": lambda: rebinds_a_global,
    "a cell it changes": _counting,
}


def _runs(tmp_path, monkeypatch, trace, make, calls=4):
    monkeypatch.setenv("CASH_TRACE", trace)
    monkeypatch.setitem(STATE, "n", 0)
    monkeypatch.setattr(sys.modules[__name__], "N", [1])
    cache = Cash(cache_dir=str(tmp_path / trace / ".cash"), register_magic=False)
    cached = cache.cache(make())
    with pytest.warns(Warning):  # what the body writes is named, either way
        out = [(cached(1), cached.cache_info()["hits"]) for _ in range(calls)]
    return out, STATE["n"], N[0]


@pytest.mark.parametrize("body", list(BODIES))
def test_a_body_that_changes_what_it_reads_behaves_as_with_the_trace_off(tmp_path, monkeypatch, body):
    monkeypatch.setitem(POST, "post", UNNAMED["post"])
    on = _runs(tmp_path, monkeypatch, "1", BODIES[body])
    off = _runs(tmp_path, monkeypatch, "0", BODIES[body])
    assert on == off


def test_a_global_a_helper_changes_runs_every_call_as_plain_python_does(tmp_path, monkeypatch):
    monkeypatch.setitem(POST, "post", UNNAMED["post"])
    (out, _, _) = _runs(tmp_path, monkeypatch, "1", BODIES["a global a helper changes"])
    monkeypatch.setitem(STATE, "n", 0)
    assert [result for result, _ in out] == [bumps_through_a_helper(1) for _ in range(4)]
    assert [hits for _, hits in out] == [0, 0, 0, 0]
