"""A bound method a cached function reads (``Metric.get`` of a
classmethod) is one state in a key build, however often it is read.

``Class.method`` makes a new bound method at every access. Kept in a key
build's digests by the bound method's own id, each read was hashed again,
and a state segment the state memo kept named another object than the
same segment built again, so ``CASH_STATE_MEMO_VERIFY`` reported a
mismatch on every reuse (hdbscan's ``DistanceMetric.get_metric``) while
the states were equal. What a bound method folds is its function and the
object it is bound to; the digest is kept under those. What must hold:
the memo is reused and verifies, and rebinding the method still moves
the key.
"""

from __future__ import annotations

import textwrap

from tests._scripts import run_python

MODULE = textwrap.dedent(
    """
    class Metric:
        @classmethod
        def get(cls, name):
            return len(name)


    def run(x, name):
        return x + Metric.get(name) + Metric.get(name)
    """
)

SCRIPT = textwrap.dedent(
    """
    import cash
    import kmod
    from cash.decorator import state_memo

    run = cash.cache(kmod.run)
    print("RESULTS", [run(1, "abc") for _ in range(4)])
    print("MEMO", state_memo.STATS["reused"] > 0, state_memo.STATS["verified"] > 0)


    def other(cls, name):
        return 100


    kmod.Metric.get = classmethod(other)
    print("REBOUND", run(1, "abc"))
    """
)


def test_the_state_memo_reuses_and_verifies_a_segment_reading_a_bound_method(tmp_path):
    (tmp_path / "kmod.py").write_text(MODULE, encoding="utf-8")
    (tmp_path / "walk.py").write_text(SCRIPT, encoding="utf-8")
    out = run_python("walk.py", cwd=tmp_path, env={"CASH_STATE_MEMO_VERIFY": "1"}).stdout
    assert "RESULTS [7, 7, 7, 7]" in out, out
    assert "MEMO True True" in out, out
    assert "REBOUND 201" in out, "rebinding the method did not move the key: " + out
