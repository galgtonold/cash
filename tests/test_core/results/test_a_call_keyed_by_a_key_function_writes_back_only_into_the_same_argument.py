"""Under ``key=``, a call that changes its argument in place is stored with
the state it left the argument in, and a hit writes that state back only
into an argument that holds what the one the entry was stored from held.

The key function says which calls share an entry, not what state their
arguments are in, so the key's match cannot show that. The hash of every
argument can, as the key's own argument hash does for a function without
``key=``: it is taken before the body of the call that stores, and again
by a hit before it writes anything back. An argument the key function
matches that holds something else runs the body, and ends as a plain call
leaves it.

nilearn's image functions do ``img._data_cache = img._dataobj`` the first
time they read an image. Under ``key=`` that refused the store: a fresh
process missed on every first call, and a function only ever called with
fresh images (``smooth_img``) ran every time.
"""

from __future__ import annotations

import textwrap

import numpy as np
import pytest

from tests._scripts import run_python


class Img:
    """The shape of a nibabel image: an array and a lazily filled cache."""

    def __init__(self, data=None):
        self._dataobj = np.arange(6.0) if data is None else data
        self._data_cache = None


def get_data(img):
    if img._data_cache is None:
        img._data_cache = np.asanyarray(img._dataobj)
    img.peak_ = float(img._data_cache.max())
    return float(img._data_cache.sum())


def _same_key(img):
    """A key function that matches every image: the hash of the argument,
    not the key, must decide what is written back."""
    return "one"


def _cached(c, key):
    runs = []

    def body(img):
        runs.append(1)
        return get_data(img)

    body.__qualname__ = body.__name__ = "get_data"
    return c.cache(body, key=key), runs


@pytest.mark.parametrize("key", [_same_key, lambda img: img._dataobj.tobytes()], ids=["constant", "content"])
def test_an_attribute_bound_on_an_equal_argument_is_replayed(disk_cash, key):
    cached, runs = _cached(disk_cash, key)
    for _ in range(3):
        img = Img()
        held = img._dataobj
        assert cached(img) == 15.0
        assert img._data_cache is held and img._dataobj is held
        assert img.peak_ == 5.0
    assert len(runs) == 1


def test_an_argument_the_key_matches_that_holds_something_else_runs(disk_cash):
    cached, runs = _cached(disk_cash, _same_key)
    cached(Img())
    other = Img(np.ones(6))
    held = other._dataobj
    # The key matches the stored entry: what it returns is the user's
    # declaration. What the call does to the image is not written back.
    cached(other)
    assert other._data_cache is held
    assert other.peak_ == 1.0
    assert len(runs) == 2


def test_a_hit_handed_an_iterator_does_not_read_it_to_check_the_state(disk_cash):
    """Hashing every argument would read an iterator before the body: the
    hit writes nothing back and the call runs, with every item."""
    runs = []

    @disk_cash.cache(key=lambda rows, img: "one")
    def total(rows, img):
        runs.append(1)
        return sum(rows) + get_data(img)

    assert total([1, 2], Img()) == 18.0
    img = Img()
    assert total(iter([1, 2]), img) == 18.0
    assert img._data_cache is img._dataobj
    assert len(runs) == 2


@pytest.mark.timeout(120)
def test_a_second_process_hits_and_binds_the_attribute(tmp_path):
    script = tmp_path / "get_data.py"
    script.write_text(
        textwrap.dedent(
            """
            import os
            import sys
            import numpy as np
            import cash

            c = cash.Cash(cache_dir=sys.argv[1], register_magic=False)
            LOG = sys.argv[2]

            class Img:
                def __init__(self):
                    self._dataobj = np.arange(6.0)
                    self._data_cache = None

            def by_content(img):
                return img._dataobj.tobytes()

            @c.cache(key=by_content)
            def get_data(img):
                fd = os.open(LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT)  # @cash:assume-safe
                os.write(fd, b"ran\\n")
                os.close(fd)
                if img._data_cache is None:
                    img._data_cache = np.asanyarray(img._dataobj)
                return float(img._data_cache.sum())

            img = Img()
            held = img._dataobj
            assert get_data(img) == 15.0
            assert img._data_cache is held, vars(img)
            print("ok")
            """
        ),
        encoding="utf-8",
    )
    log = tmp_path / "runs.log"
    for _ in range(2):
        out = run_python(script, tmp_path / ".cash", log, cwd=tmp_path)
        assert out.stdout.strip() == "ok", out.stderr
    assert log.read_text(encoding="utf-8").count("ran") == 1
