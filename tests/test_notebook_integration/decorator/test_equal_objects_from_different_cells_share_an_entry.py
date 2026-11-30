"""Two equal objects a notebook made in different statements share the
entry of a cached call, as they do in plain Python.

The notebook tags the value a statement binds (``e1 = Est()``) with the
statement's lineage. ``@cash.cache`` keyed an argument with no content
hasher by that tag, which names the statement that made it, not what it
holds: ``e2 = Est()`` in another cell, or the next turn of a loop, got
another tag and missed with ``new arguments`` every time, so a fit that
sets attributes on an object the estimator holds was never replayed. The
argument is keyed by what it holds; objects that differ still key apart.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(240)]

_DEFS = (
    "import cash, threading, numpy as np\n"
    "class Kernel:\n"
    "    def __init__(self):\n"
    "        self.k = 2\n"
    "class Est:\n"
    "    def __init__(self):\n"
    "        self.kernel = Kernel()\n"
    "@cash.cache\n"
    "def fit_est(est, X):\n"
    "    est.kernel.memory_ = {'location': None}\n"
    "    est.coef_ = float(X.sum()) * est.kernel.k\n"
    "    return est\n"
    "X = np.arange(3.0)\n"
)


def _info(runner) -> str:
    return runner.peek("(fit_est.cache_info()['hits'], fit_est.cache_info()['miss_reasons'])")


def test_an_equal_object_from_another_cell_hits_and_gets_the_attributes(nb_runner):
    nb_runner.create_notebook([_DEFS, "e1 = Est()", "r1 = fit_est(e1, X)", "e2 = Est()", "r2 = fit_est(e2, X)"])
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert _info(nb_runner) == "(1, {'no entry yet': 1})"
    # The hit binds what the call bound, on e2 and on the kernel e2 holds.
    assert (
        nb_runner.peek("(vars(e2.kernel), e2.coef_, r2 is e2)")
        == "({'k': 2, 'memory_': {'location': None}}, 6.0, True)"
    )


def test_a_fresh_object_on_each_turn_of_a_loop_hits(nb_runner):
    loop = "for _ in range(3):\n    e = Est()\n    res = fit_est(e, X)\n"
    nb_runner.create_notebook([_DEFS, loop])
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert _info(nb_runner) == "(2, {'no entry yet': 1})"
    assert (
        nb_runner.peek("(vars(e.kernel), e.coef_, res is e)") == "({'k': 2, 'memory_': {'location': None}}, 6.0, True)"
    )


def test_an_object_that_holds_another_value_keys_apart(nb_runner):
    nb_runner.create_notebook(
        [_DEFS, "e1 = Est()", "r1 = fit_est(e1, X)", "e2 = Est()\ne2.kernel.k = 5", "r2 = fit_est(e2, X)"]
    )
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert _info(nb_runner) == "(0, {'no entry yet': 1, 'new arguments': 1})"
    assert nb_runner.peek("(e1.coef_, e2.coef_)") == "(6.0, 15.0)"


def test_an_object_whose_content_cannot_be_keyed_still_hits_by_its_statement(nb_runner):
    """A lock cannot be pickled: the object stands by the statement that
    made it, so calling again with the same object still hits."""
    holder = "class Holder:\n    def __init__(self):\n        self.lock = threading.Lock()\n        self.n = 3\n"
    count = "@cash.cache\ndef count(h):\n    return h.n * 2\n"
    nb_runner.create_notebook([_DEFS, holder + count, "h = Holder()", "a = count(h)", "b = count(h)"])
    nb_runner.start_kernel()
    nb_runner.run_all()
    assert nb_runner.peek("(a, b, count.cache_info()['hits'])") == "(6, 6, 1)"
