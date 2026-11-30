"""A hit hands back one kept object or a copy by the function's ``frozen=``
as it is decorated now, not as it was when its entry was stored.

``frozen=`` is not part of the key, so entries stored before the setting
changed keep hitting. Taken from the stored entry, adding ``frozen=True``
to a function with stored results made each hit slower until the entries
were stored again (a copy, and the frozen watch armed on every copy), and
taking it off kept handing every caller the one shared object, which a
caller that now changes its result would change for all the others.
"""

from __future__ import annotations

import random
import textwrap
import warnings

import numpy as np
import pytest

from cash import value_watch
from tests._scripts import run_python

watched = pytest.mark.skipif(
    not value_watch.enabled(),
    reason="an object graph is proved unchanged by the C extension's watchers",
)


def make_dict():
    rnd = random.Random(4)
    return {f"k{i}": [i, rnd.random()] for i in range(6000)}


def make_array():
    return np.arange(100_000, dtype=np.float64)


KINDS = [
    pytest.param(make_dict, marks=watched, id="dict"),
    pytest.param(make_array, id="numpy"),
]


def equal(a, b):
    return np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b


@pytest.mark.parametrize("make", KINDS)
def test_declared_frozen_after_its_entry_was_stored_hands_back_one_object(cash_instance, make):
    def produce():
        return make()

    cash_instance.cache(produce)()  # stored by a function not declared frozen
    frozen = cash_instance.cache(frozen=True)(produce)
    hits = [frozen() for _ in range(5)]  # each kept by the caller
    assert frozen.cache_info()["misses"] == 0, "the setting moved the key"
    assert len({id(h) for h in hits}) == 1, "a hit copied the result, as the entry was stored unfrozen"
    assert equal(hits[0], make())


@pytest.mark.parametrize("make", KINDS)
def test_frozen_taken_off_hands_every_hit_its_own_copy(cash_instance, make):
    def produce():
        return make()

    frozen = cash_instance.cache(frozen=True)(produce)
    frozen()
    shared = frozen()
    assert frozen() is shared

    plain = cash_instance.cache(produce)
    first = plain()
    assert plain.cache_info()["misses"] == 0, "the setting moved the key"
    assert first is not shared, "a caller that may now change its result got the object others hold"
    if isinstance(first, np.ndarray):
        first = first.copy()  # a read-only array the frozen store recorded; the copy is the caller's
    else:
        first["k1"].append("changed")
    second = plain()
    assert second is not shared and second is not first
    assert equal(second, make()), "a change to one caller's result reached the next hit"
    assert equal(shared, make())


@watched
def test_the_setting_is_read_from_the_decorator_in_each_new_process(tmp_path):
    script = tmp_path / "walk.py"
    script.write_text(
        textwrap.dedent(
            """
            import os

            import cash


            @cash.cache(frozen=os.environ["FROZEN"] == "1")
            def table():
                return {f"k{i}": [i] for i in range(6000)}


            got = [table() for _ in range(3)]
            shared = got[1] is got[2]
            got[2]["k1"].append("changed")
            after = table()
            print("RUN", table.cache_info()["misses"], shared, after["k1"] == [1])
            """
        ),
        encoding="utf-8",
    )
    cache_dir = tmp_path / ".cash"
    stored = run_python(script, cwd=tmp_path, cache_dir=cache_dir, env={"FROZEN": "0"})
    assert "RUN 1 False True" in stored.stdout, stored.stdout + stored.stderr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frozen = run_python(script, cwd=tmp_path, cache_dir=cache_dir, env={"FROZEN": "1"})
    # Declared frozen: the hits hand back one object. The change the script
    # makes breaks the promise and is noticed (KEY-FROZEN-MUTATED).
    assert "RUN 0 True True" in frozen.stdout, frozen.stdout + frozen.stderr
    assert "KEY-FROZEN-MUTATED" in frozen.stderr, frozen.stderr

    plain = run_python(script, cwd=tmp_path, cache_dir=cache_dir, env={"FROZEN": "0"})
    assert "RUN 0 False True" in plain.stdout, plain.stdout + plain.stderr
