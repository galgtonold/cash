"""A call that binds attributes on an instance it was handed is stored with
them only when nothing outside its arguments also holds that instance: a
body that reached it through a global binds on whatever the global holds,
where a hit binds on the argument it is handed (`PurityChecks.held_outside`).

What the call read is part of that check (`argument_sharing.reads_of`). When
it cannot be known -- the body looks a name up by a string -- the call may
have read anything, so the change is not replayed and the call runs every
time, with the refusal saying why. A ``getattr`` by a computed name on an
instance reads an attribute of what the code already held, as ``obj.attr``
does, so it does not make the reads unknown; on a module it reads that
module's global. A closure made outside the call (a decorator's wrapper)
adds what every function of its code holds now.

The instance a bound method is bound to is an argument of the call, as an
instance handed in is: it holding the instance the call changed (one level
down, ``self.kernel``) is where a hit finds it, not a holder outside.
"""

from __future__ import annotations

import sys
import types
import warnings

import pytest

from cash import argument_sharing
from tests._scripts import run_python


class Thing:
    def __init__(self):
        self.x = 0


REG = types.SimpleNamespace(thing=None)


def _held_by_the_global():
    return REG.thing


_SCRIPT = """
import sys, types, warnings
import cash

warnings.simplefilter("ignore")
c = cash.Cash(cache_dir=sys.argv[1], register_magic=False)
REG = types.SimpleNamespace(thing=None)

class Thing:
    def __init__(self):
        self.x = 0

def held_by_the_global():
    return REG.thing

def made_outside(box):
    def bumper():
        box.thing.x += 1
    return bumper

bump_through_a_closure = made_outside(REG)

@c.cache
def bump(thing, attr="x"):
    BODY
    return 1

REG.thing = first = Thing()
bump(first)
second = Thing()
bump(second)
print(first.x, second.x)
"""


@pytest.mark.timeout(180)
@pytest.mark.parametrize(
    "body",
    [
        # Looks names up by a string: what the call read is not known.
        "vars(thing); held_by_the_global().x += 1",
        # A getattr by a computed name on an instance: the global the
        # helper reads is checked as without it.
        'getattr(thing, "".join(["", attr])); held_by_the_global().x += 1',
        # A closure made outside the call, whose cell holds ``REG``: what
        # it holds is looked at as the function's own closure is.
        "bump_through_a_closure()",
    ],
)
def test_a_change_a_global_reached_is_not_replayed_on_the_argument(tmp_path, body):
    """The body reaches the argument through ``REG``. A second process
    that served the stored call would replay ``x`` on the object it hands
    in and leave the one ``REG`` holds as the first process left it,
    where a plain run bumps that one again."""
    script = tmp_path / "bump.py"
    script.write_text(_SCRIPT.replace("BODY", body), encoding="utf-8")
    for _ in range(3):
        out = run_python(script, tmp_path / ".cash", cwd=tmp_path)
        assert out.stdout.split() == ["2", "0"], out.stdout + out.stderr


def test_the_refusal_says_the_reads_are_unknown(disk_cash):
    def bump(thing):
        vars(thing)
        _held_by_the_global().x += 1
        return 1

    cached = disk_cash.cache(bump)
    REG.thing = thing = Thing()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cached(thing)
        cached(thing)
    said = [str(w.message) for w in caught]
    assert any("cash cannot tell what else the call read" in s for s in said), said


RUNS: list[int] = []


class Kernel:
    def __init__(self):
        self.k = 2


class Est:
    def __init__(self):
        self.kernel = Kernel()

    def fit(self, n, attr="k"):
        RUNS.append(n)  # @cash:assume-safe
        k = getattr(self.kernel, "".join(["", attr]))
        self.kernel.seen_ = n * k
        return n


def test_a_bound_method_replays_a_change_on_what_its_instance_holds(disk_cash):
    """NiMARE's ``_fit``: bound to the estimator, binding attributes on
    ``self.kernel_transformer``, with a ``getattr`` by a computed name in
    what it runs. The instance holding the kernel is where a hit finds it:
    later estimators are served, each with its own kernel changed."""
    RUNS.clear()
    for _ in range(4):
        est = Est()
        held = est.kernel
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert disk_cash.cache(est.fit)(3) == 3
        assert est.kernel is held
        assert vars(held) == {"k": 2, "seen_": 6}
    assert len(RUNS) < 4, RUNS


_BOUND_SCRIPT = """
import sys, types, warnings
import cash

warnings.simplefilter("ignore")
c = cash.Cash(cache_dir=sys.argv[1], register_magic=False)
HELD = None

class Kernel:
    def __init__(self):
        self.k = 2

class Est:
    def __init__(self):
        self.kernel = Kernel()

    def fit(self, n):
        TARGET = n
        return n

def held_est():
    return HELD

HELD = first = Est()
for est in (first, first, Est(), Est()):
    c.cache(est.fit)(3)
print([getattr(e, "seen_", None) for e in (first, first.kernel, est, est.kernel)])
"""


@pytest.mark.timeout(180)
@pytest.mark.parametrize("target", ["held_est().kernel.seen_", "held_est().seen_"])
def test_a_bound_instance_a_global_also_holds_is_not_replayed_on(tmp_path, target):
    """The instance is bound to the method and is also the global ``HELD``,
    which a helper reads: the body binds on what the global holds, so a hit
    on another instance must not bind on that one."""
    script = tmp_path / "fit.py"
    script.write_text(_BOUND_SCRIPT.replace("TARGET", target), encoding="utf-8")
    on_kernel = target.endswith("kernel.seen_")
    want = str([None, 3, None, None] if on_kernel else [3, None, None, None])
    for _ in range(3):
        out = run_python(script, tmp_path / ".cash", cwd=tmp_path)
        assert out.stdout.strip() == want, out.stdout + out.stderr


def test_reads_of_a_lookup_by_a_string():
    """``getattr`` on an instance or a class adds no read; on a module it
    reads that module's global; an import by name, or a name the trace could
    not read, leaves what the call read unknown."""
    module = sys.modules[__name__]

    def func():
        return None

    def reads(*lookups):
        unit = types.SimpleNamespace(
            markers=(),
            codes={},
            lookups={(kind, id(target), name): (kind, target, name) for kind, target, name in lookups},
        )
        return argument_sharing.reads_of(unit, func)

    alone = reads()
    assert reads(("getattr", Thing, "x"), ("getattr", types.MethodType, None)) == alone
    assert ("global", __name__, "REG") in reads(("getattr", module, "REG"))
    for unknown in (("getattr", module, None), ("import", None, "json"), ("import", None, None)):
        with pytest.raises(argument_sharing.Unknown):
            reads(unknown)
    stray = types.ModuleType("not_imported_anywhere")
    with pytest.raises(argument_sharing.Unknown):
        reads(("getattr", stray, "REG"))
