"""A copy of parsed records a hit served is handed back to the next hit
only while nothing in it changed: an edit anywhere inside it, however deep,
is seen, and the next hit gets a copy equal to what was stored.

Arming the watchers on such a copy walks every container in it. Records
read from bytes are containers each held once, by the record or the list
holding it, and the walk visits those without remembering their addresses
(`cash._cwatch`): a container held twice is still remembered, and visited
once. Both kinds must stay watched.
"""

from __future__ import annotations

import pytest

from cash import _plain_data, value_watch
from cash.backends import memory_backend
from cash.backends.memory_backend import InMemoryBackend

pytestmark = pytest.mark.skipif(
    not value_watch.enabled(),
    reason="a copy is handed back only where the C extension's watchers prove it unchanged",
)

N = 5000


def records():
    shared = ["x", "y"]
    rows = [{"id": i, "tags": ["a", "b"], "meta": {"k": i, "deep": {"seen": [i]}}} for i in range(N)]
    # one list held by two records: marshal keeps it one object
    rows[10]["also"] = shared
    rows[20]["also"] = shared
    return rows


STORED = records()


@pytest.fixture
def loads(monkeypatch):
    """Copies read out of marshal bytes."""
    counted: list = []
    real = _plain_data.marshal_loads

    def counting(data):
        counted.append(1)
        return real(data)

    monkeypatch.setattr(_plain_data, "marshal_loads", counting)
    return counted


@pytest.fixture
def backend():
    backend = InMemoryBackend()
    backend.set("k", {"records": records()}, {"size": 1_000_000})
    assert type(backend._store["k"][1]) is memory_backend._Marshalled, "kept as marshal bytes"
    _meta, first = backend.get("k")  # read out, and kept for the next hit
    assert first == {"records": STORED}
    assert first["records"][10]["also"] is first["records"][20]["also"]
    del first
    return backend


def test_an_unchanged_copy_is_handed_back(backend, loads):
    _meta, second = backend.get("k")
    second_id = id(second)
    del second
    _meta, third = backend.get("k")
    assert loads == [], "the watchers took the copy, and the hit handed it back"
    assert id(third) == second_id
    assert third == {"records": STORED}


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda r: r[N - 1]["meta"]["deep"]["seen"].append(-1), id="a-list-three-deep-grown"),
        pytest.param(lambda r: r[N // 2]["meta"]["deep"]["seen"].__setitem__(0, -1), id="a-list-item-replaced"),
        pytest.param(lambda r: r[0]["meta"]["deep"].__setitem__("seen", [0]), id="a-list-swapped-for-an-equal-one"),
        pytest.param(lambda r: r[3]["meta"].__setitem__("k", -1), id="a-nested-dict-value-set"),
        pytest.param(lambda r: r[4]["tags"].append("c"), id="a-records-list-grown"),
        pytest.param(lambda r: r[5]["meta"].clear(), id="a-nested-dict-cleared"),
        pytest.param(lambda r: r[20]["also"].append("z"), id="a-list-two-records-share-grown"),
        pytest.param(lambda r: r.append(dict(r[0])), id="the-outer-list-grown"),
    ],
)
def test_an_edit_deep_inside_is_seen(backend, loads, change):
    _meta, served = backend.get("k")
    assert loads == [], "the copy handed back is the one the watchers took"
    change(served["records"])
    # nothing holds the edited copy: only the watchers can tell it changed
    del served
    _meta, again = backend.get("k")
    assert loads == [1], "a new copy was read"
    assert again == {"records": STORED}
