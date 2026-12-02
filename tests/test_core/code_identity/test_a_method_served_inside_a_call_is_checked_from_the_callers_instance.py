"""A cached method served inside a traced call is checked, in a new process,
from the instance the caller is bound to.

nilearn's ``CacheMixin._cache`` caches ``self._fit`` of an estimator, whose
body caches ``self.kernel._transform`` of the kernel the estimator holds.
The caller's entry kept the kernel method's state (a ``cached`` trace item),
checked by name; but a new process has not decorated the kernel method yet
when the caller is looked up, its body does that, so the check found
nothing and every first fit of a process ran again (NiMARE).

The item is now kept as a ``cached_at`` item: the method's state without
its instance, and where that instance is, an attribute of the caller's own
instance that held it from the start of the call. The caller's key holds
that instance by its content; the lookup decorates the method of the
object at that attribute, as the body would, and checks its code, its
helpers and the globals they read. Whatever the check cannot prove the
same runs again: an edit to the method or a global it reads, another
kernel, a caller keyed by ``__cash_key__``, a body that puts another
kernel in place, and a call around the caller.
"""

from __future__ import annotations

import pytest

from tests._scripts import run_python

pytestmark = pytest.mark.core

KERNEL = """
import sys
import cash

SCALE = {scale}


class Kernel:
    def __init__(self, scale):
        self.scale = scale
        self.memory_ = None

    def _transform(self, x):
        print("[TRANSFORM]", file=sys.stderr)
        return [v * self.scale * SCALE{extra} for v in x]

    def transform(self, x):
        # Set on the kernel before the cached call, as CacheMixin sets
        # ``memory_``: the instance is not what it was before the caller.
        if self.memory_ is None:
            self.memory_ = "ready"
        return cash.cache(self._transform)(x)


class Wide(Kernel):
    pass
"""

ESTIMATOR = """
import sys
import cash


class Est:
    def __init__(self, kernel):
        self.kernel = kernel
        self.step = "transform"
{cash_key}
    def _fit(self, data):
        print("[FIT]", file=sys.stderr)
        self.dataset = data
{rebind}        # A method looked up by a name the instance holds: the call
        # picks code by name, and its kernel is not a class its key names.
        return sum(getattr(type(self.kernel), self.step)(self.kernel, data))

    def fit(self, data):
        return cash.cache(self._fit)(data)
"""

MAIN = """
import sys
import warnings
warnings.simplefilter("ignore")
import cash
import est, kern

kind = kern.Wide if "Wide" in sys.argv else kern.Kernel
scale = int(sys.argv[1])
if "warm" in sys.argv:
    # The kernel's entry first, so the caller's is stored with it served.
    kind(scale).transform([1, 2, 3])
if "explain" in sys.argv:
    e = est.Est(kind(scale))
    print("EXPLAIN", cash.cache(e._fit).explain([1, 2, 3]).would_hit)
if "again" in sys.argv:
    from cash.decorator import state_memo

    for _ in range(4):
        before = state_memo.GEN[0]
        print("RESULT", est.Est(kind(scale)).fit([1, 2, 3]))
        print("MOVED", state_memo.GEN[0] - before)
elif "around" in sys.argv:
    @cash.cache
    def around(n):
        return est.Est(kind(n)).fit([1, 2, 3]) + 1
    for _ in range(2):
        print("RESULT", around(scale))
else:
    for _ in range(2):
        print("RESULT", est.Est(kind(scale)).fit([1, 2, 3]))
"""


def _write(tmp_path, *, scale=2, extra="", cash_key="", rebind=""):
    (tmp_path / "kern.py").write_text(KERNEL.format(scale=scale, extra=extra), encoding="utf-8")
    (tmp_path / "est.py").write_text(ESTIMATOR.format(cash_key=cash_key, rebind=rebind), encoding="utf-8")
    (tmp_path / "main.py").write_text(MAIN, encoding="utf-8")


def _run(tmp_path, *argv, env=None):
    done = run_python("main.py", *map(str, argv), cwd=tmp_path, env=env)
    results = [int(line.split()[1]) for line in done.stdout.splitlines() if line.startswith("RESULT")]
    explained = [line.split()[1] for line in done.stdout.splitlines() if line.startswith("EXPLAIN")]
    return results, done.stderr.count("[FIT]"), explained


def _warm(tmp_path, *argv):
    results, _, _ = _run(tmp_path, *argv, "warm")
    # The second fit of the warming process is served: the entry exists.
    assert results[0] == results[1]
    return results[0]


@pytest.mark.parametrize("verify", [False, True], ids=["plain", "self_checks"])
def test_a_new_process_serves_the_caller(tmp_path, verify):
    _write(tmp_path)
    assert _warm(tmp_path, 3) == 36
    env = {"CASH_VERIFY": "1"} if verify else None
    results, fits, explained = _run(tmp_path, 3, "explain", env=env)
    assert results == [36, 36]
    assert explained == ["True"]
    assert fits == 0, "the caller ran again in a new process"


def test_each_new_estimator_of_a_process_is_served_and_moves_nothing(tmp_path):
    # Each lookup decorates the method of a new kernel: in the place of the
    # last one, which no remembered state segment reads (`_rebind_instance`).
    _write(tmp_path)
    assert _warm(tmp_path, 3) == 36
    done = run_python("main.py", "3", "again", cwd=tmp_path)
    assert done.stderr.count("[FIT]") == 0
    assert [line for line in done.stdout.splitlines() if line.startswith("RESULT")] == ["RESULT 36"] * 4
    moved = [int(line.split()[1]) for line in done.stdout.splitlines() if line.startswith("MOVED")]
    assert moved[1:] == [0, 0, 0], moved


def test_an_edit_to_the_methods_code_runs_the_caller_again(tmp_path):
    _write(tmp_path)
    assert _warm(tmp_path, 3) == 36
    _write(tmp_path, extra=" * 10")
    results, fits, _ = _run(tmp_path, 3)
    assert results == [360, 360]
    assert fits >= 1


def test_a_global_the_method_reads_changed_runs_the_caller_again(tmp_path):
    _write(tmp_path)
    assert _warm(tmp_path, 3) == 36
    _write(tmp_path, scale=5)
    results, fits, _ = _run(tmp_path, 3)
    assert results == [90, 90]
    assert fits >= 1


@pytest.mark.parametrize(("argv", "expected"), [((4,), 48), ((3, "Wide"), 36)], ids=["state", "subclass"])
def test_another_kernel_is_not_served(tmp_path, argv, expected):
    _write(tmp_path)
    assert _warm(tmp_path, 3) == 36
    results, fits, _ = _run(tmp_path, *argv)
    assert results == [expected, expected]
    assert fits >= 1


def test_a_caller_keyed_by_cash_key_keeps_the_whole_state(tmp_path):
    # The key does not hold the kernel: its scale is checked by the
    # method's whole state, which a new process cannot build before the
    # body decorates the method, so it runs again rather than serve 36.
    _write(tmp_path, cash_key="\n    def __cash_key__(self):\n        return 'one estimator'\n")
    assert _warm(tmp_path, 3) == 36
    results, fits, _ = _run(tmp_path, 4)
    assert results == [48, 48]
    assert fits >= 1


def test_a_body_that_puts_another_kernel_in_place_keeps_the_whole_state(tmp_path):
    # The kernel served is not the one the attribute held at the start:
    # nothing is checked from that attribute, and the caller runs again.
    _write(tmp_path, rebind="        self.kernel = type(self.kernel)(self.kernel.scale + 1)\n")
    assert _warm(tmp_path, 3) == 48
    results, fits, _ = _run(tmp_path, 3)
    assert results == [48, 48]
    assert fits >= 1


def test_a_call_around_the_caller_is_checked_again(tmp_path):
    _write(tmp_path)
    results, _, _ = _run(tmp_path, 3, "warm", "around")
    assert results == [37, 37]
    _write(tmp_path, extra=" * 10")
    results, fits, _ = _run(tmp_path, 3, "around")
    assert results == [361, 361]
    assert fits >= 1
