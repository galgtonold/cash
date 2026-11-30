"""A hit of a cached bound method whose entry is checked on its state in
full (its body's record could not be built) hashes the instance once: the
key build's digest of what it holds serves the check of the same call,
which ran nothing of the user's in between. The next call hashes it anew.
"""

from __future__ import annotations

import pytest

#: Code no name holds: the call has no record to be checked on.
UNNAMED = {"post": lambda v: v}
HASHED: list[int] = []


class Estimator:
    def __init__(self, k=2):
        self.k = k

    def _fit(self, x):
        self.coef_ = UNNAMED["post"](x * self.k)
        return self.coef_ + 1


def _by_k(est):
    HASHED.append(1)
    return f"k={est.k}"


@pytest.fixture
def cache(disk_cash, monkeypatch):
    monkeypatch.setenv("CASH_TRACE", "1")
    disk_cash.register_hasher(Estimator, _by_k)
    HASHED.clear()
    return disk_cash


def _hashes_of_one_call(cache, est):
    fit = cache.cache(est._fit)
    before = len(HASHED)
    result = fit(5)
    return result, len(HASHED) - before, fit.cache_info()["hits"]


def test_a_hit_hashes_the_bound_instance_once(cache):
    _hashes_of_one_call(cache, Estimator())
    result, hashed, hits = _hashes_of_one_call(cache, Estimator())
    assert (result, hits) == (11, 1)
    assert hashed == 1


def test_the_next_call_hashes_the_instance_as_it_is_then(cache):
    est = Estimator()
    _hashes_of_one_call(cache, est)
    est.k = 3
    del est.coef_
    result, hashed, hits = _hashes_of_one_call(cache, est)
    assert (result, hits) == (16, 0)
    assert hashed >= 1
