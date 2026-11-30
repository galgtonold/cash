"""The decorator arg-hash must key a content-bearing argument on its
CONTENT, not on the notebook's in-memory ``_cash_lineage_hash``.

Under ``%cash_on`` a notebook variable (e.g. ``X_train``) carries a
``_cash_lineage_hash`` attribute. That lineage hash is recomputed every kernel
session and is NOT reproducible across a restart -- three separate wheel-venv
sessions produced three different lineage hashes for a byte-identical
``X_train`` while its content hash was identical every time. The decorator's
``ArgHasher.hash_payload`` used to read ``arg._cash_lineage_hash`` before any content
hash, so after a kernel restart ``train_model(X_train, ...)`` computed a
DIFFERENT cache key than the one it had stored (which DID persist to disk),
missed with ``no_entry``, and re-trained the model the docs promise survives a
restart.

The fix: content-authoritative builtin hashers (pandas / numpy / polars / ...)
win over ``_cash_lineage_hash``. These tests pin both directions -- a volatile
lineage attr must NOT move the key, and a real content change MUST move it --
and fail without the fix.
"""

from __future__ import annotations

import threading

import pytest

from cash import Cash, InMemoryBackend
from cash.lineage_tag import set_tags


def _cash() -> Cash:
    return Cash(backend=InMemoryBackend())


def _set_lineage(obj, value: str) -> None:
    """Attach a notebook-style lineage hash without pandas' set-attr warning.

    As the notebook's statement layer does: the tag plus who wrote it. A tag
    the decorator wrote is not trusted for the content."""
    object.__setattr__(obj, "_cash_lineage_hash", value)
    object.__setattr__(obj, "_cash_lineage_src", "statement")


# ---------------------------------------------------------------------------
# pandas DataFrame (the reported ML case)
# ---------------------------------------------------------------------------


def test_dataframe_arg_hash_ignores_volatile_lineage():
    """A byte-identical DataFrame keys the same even when its lineage attr
    changes (== a kernel restart re-deriving the lineage)."""
    pd = pytest.importorskip("pandas")
    c = _cash()

    df_session1 = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    df_session2 = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})  # identical content
    _set_lineage(df_session1, "lineage_from_cold_session")
    _set_lineage(df_session2, "lineage_from_warm_session_totally_different")

    h1 = c._args.hash_payload((df_session1, 120), {})
    h2 = c._args.hash_payload((df_session2, 120), {})
    assert h1 == h2, "content-identical DataFrame must key stably across restart"


def test_dataframe_arg_hash_still_tracks_content_change():
    """Guard against over-fixing: different content MUST change the key, even
    when the (stale) lineage attr is identical."""
    pd = pytest.importorskip("pandas")
    c = _cash()

    df_a = pd.DataFrame({"a": [1, 2, 3]})
    df_b = pd.DataFrame({"a": [1, 2, 99]})  # different content
    _set_lineage(df_a, "same_lineage")
    _set_lineage(df_b, "same_lineage")

    assert c._args.hash_payload((df_a,), {}) != c._args.hash_payload((df_b,), {})


# ---------------------------------------------------------------------------
# pandas Series (the pipeline's y_train arg)
# ---------------------------------------------------------------------------


def test_series_arg_hash_ignores_volatile_lineage():
    pd = pytest.importorskip("pandas")
    c = _cash()

    s1 = pd.Series([0, 1, 1, 0], name="churned")
    s2 = pd.Series([0, 1, 1, 0], name="churned")
    _set_lineage(s1, "cold")
    _set_lineage(s2, "warm-different")

    assert c._args.hash_payload((s1,), {}) == c._args.hash_payload((s2,), {})


def test_series_arg_hash_still_tracks_content_change():
    pd = pytest.importorskip("pandas")
    c = _cash()

    s1 = pd.Series([0, 1, 1, 0], name="churned")
    s2 = pd.Series([0, 1, 1, 1], name="churned")
    _set_lineage(s1, "x")
    _set_lineage(s2, "x")

    assert c._args.hash_payload((s1,), {}) != c._args.hash_payload((s2,), {})


# ---------------------------------------------------------------------------
# end-to-end: a persisted entry restores under a fresh Cash after the arg's
# lineage attr is re-derived (simulating a kernel restart).
# ---------------------------------------------------------------------------


def test_decorator_restart_survives_relineaged_dataframe(tmp_path):
    pd = pytest.importorskip("pandas")
    from cash import FileBackend

    cache_dir = str(tmp_path / "cache")
    calls = {"n": 0}

    def build_cash():
        c = Cash(backend=FileBackend(cache_dir=cache_dir))

        @c.cache
        def train(df, k):
            calls["n"] += 1
            return int(df["a"].sum()) + k

        return c, train

    # cold "session": DataFrame with one lineage hash
    df_cold = pd.DataFrame({"a": [1, 2, 3]})
    _set_lineage(df_cold, "cold_lineage_hash")
    _c1, train1 = build_cash()
    assert train1(df_cold, 10) == 16
    assert calls["n"] == 1

    # warm "session": fresh Cash (== restart), identical content, DIFFERENT
    # lineage hash. Must restore from disk rather than recompute.
    df_warm = pd.DataFrame({"a": [1, 2, 3]})
    _set_lineage(df_warm, "warm_lineage_hash_completely_different")
    _c2, train2 = build_cash()
    assert train2(df_warm, 10) == 16
    assert calls["n"] == 1, "restart re-ran the body: arg-hash was not restart-stable"


# ---------------------------------------------------------------------------
# A custom object (no content hasher) is keyed by what it holds too: its tag
# names the statement that made it, and stands in only when the content
# cannot be keyed.
# ---------------------------------------------------------------------------


class Blob:
    def __init__(self, payload):
        self.payload = payload


class Held:
    def __init__(self):
        self.lock = threading.Lock()


def _tag(obj, value: str) -> None:
    """Tag *obj* as the notebook's statement layer does: in the side table,
    not in the object's ``__dict__``."""
    set_tags(obj, _cash_lineage_hash=value, _cash_lineage_src="statement")


def test_custom_object_without_content_hasher_keys_by_content_not_lineage():
    c = _cash()
    b1 = Blob([1, 2, 3])
    b2 = Blob([1, 2, 3])  # equal, made by another statement
    b3 = Blob([9, 9, 9])  # different, with b1's tag
    _tag(b1, "cell-1")
    _tag(b2, "cell-2")
    _tag(b3, "cell-1")

    assert c._args.hash_payload((b1,), {}) == c._args.hash_payload((b2,), {})
    assert c._args.hash_payload((b1,), {}) != c._args.hash_payload((b3,), {})
    assert c._args.hash_payload((b1,), {}) == c._args.hash_payload((Blob([1, 2, 3]),), {})


def test_custom_object_whose_content_cannot_be_keyed_stands_by_its_lineage():
    c = _cash()
    h1, h2, h3 = Held(), Held(), Held()
    _tag(h1, "cell-1")
    _tag(h2, "cell-1")
    _tag(h3, "cell-2")

    assert c._args.hash_payload((h1, 1), {}) == c._args.hash_payload((h2, 1), {})
    assert c._args.hash_payload((h1, 1), {}) != c._args.hash_payload((h3, 1), {})
    assert c._args.hash_payload((h1, 1), {}) != c._args.hash_payload((h1, 2), {})
    with pytest.raises(TypeError):
        c._args.hash_payload((Held(),), {})  # no tag: nothing keys it
