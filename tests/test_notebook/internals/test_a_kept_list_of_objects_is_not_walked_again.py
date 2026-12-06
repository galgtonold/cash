"""A list of the user's objects kept as holding no stream is not walked
again on each call (`call_key.holds_a_stream`), only the class its objects
reach. Pinned with a spy on the walk, so it lives here: the nightly
self-check (``CASH_VERIFY=1``) walks the list again behind every kept
verdict on purpose, and leaves this folder out for that reason.
"""

from __future__ import annotations

import pytest

from cash.notebook.call_key import holds_a_stream
from tests._cell_driver import run_cash_cell


def test_a_kept_list_of_objects_is_not_walked_again(cash_magics, monkeypatch):
    """Kept as holding no stream, a list of 100,000 objects of one class
    is not read again on each call, only their class is: each call walked
    the whole list for it, 70-100 ms where a kept verdict takes 2."""
    from cash import value_watch
    from cash.notebook import call_key

    if not value_watch.WATCHING:
        pytest.skip("the watchers are off in this build")
    run_cash_cell(
        cash_magics,
        "class P:\n    def __init__(self, i):\n        self.i = i\n"
        "points = [P(i) for i in range(20_000)]\n"
        "def look(i, points=points):\n    return points[i].i",
    )
    ns = cash_magics.shell.user_ns
    for _ in range(3):
        assert not holds_a_stream(ns["look"])
    walked = []
    part = call_key._StreamWalk.part

    def counted(self, value, seen=None):
        walked.append(type(value))
        return part(self, value, seen)

    monkeypatch.setattr(call_key._StreamWalk, "part", counted)
    assert not holds_a_stream(ns["look"])
    assert list not in walked, walked
    assert type in walked, walked
