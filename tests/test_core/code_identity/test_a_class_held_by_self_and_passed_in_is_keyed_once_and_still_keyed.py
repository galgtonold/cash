"""A class whose instance a bound method's ``self`` holds and the call is
handed too is folded into the key once, and an edit to what its code reaches
still recomputes.

``cash.cache(est.fit)(data)``, with ``est.data_`` holding ``data`` (NiMARE's
``Studyset``, kept on the estimator and handed to ``_fit``): the argument's
fold puts the class in the key, and the fold of ``self`` skips it. With the
argument left out of the key (``ignore=``), the fold of ``self`` is the one
that keys it.

Fresh interpreters on one cache, with no trace (``CASH_TRACE=0``), so the
key alone must see the edit: a run, a run that hits, an edit to a helper the
class's method calls that must recompute.
"""

from __future__ import annotations

import textwrap

import pytest

from tests._scripts import run_python

pytestmark = [pytest.mark.timeout(300)]

HELPERS = "def scale(x):\n    return x * {K}\n"

MODEL = textwrap.dedent("""
    import helpers as H


    class Data:
        def __init__(self, n):
            self.n = n

        def total(self):
            return H.scale(self.n)


    class Est:
        def __init__(self, data):
            self.data_ = data

        def fit(self, data):
            print("[RUN]", file=sys.stderr)  # @cash:assume-safe
            return self.data_.total() + data.n
""")

MAIN = """
import sys
import cash
import model

model.sys = sys
data = model.Data(3)
print(cash.cache(model.Est(data).fit{IGNORE})(data))
"""


@pytest.mark.parametrize("ignore", [False, True])
def test_an_edit_to_a_helper_the_held_class_reaches_recomputes(tmp_path, ignore):
    main = MAIN.replace("{IGNORE}", ', ignore=["data"]' if ignore else "")
    (tmp_path / "main.py").write_text(main, encoding="utf-8")
    (tmp_path / "model.py").write_text(MODEL, encoding="utf-8")
    env = {"CASH_TRACE": "0"}

    def run(k):
        (tmp_path / "helpers.py").write_text(HELPERS.format(K=k), encoding="utf-8")
        proc = run_python("main.py", cwd=tmp_path, env=env)
        return proc.stdout.strip(), "[RUN]" in proc.stderr

    assert run(2) == ("9", True)
    assert run(2) == ("9", False), "an unedited run must hit"
    out, ran = run(10)
    assert out == "33", f"served the result from before the edit to the helper: {out}"
    assert ran
