"""Tests for LineageStore — the single seam for reading/writing variable lineage."""

from __future__ import annotations

import hashlib

import pytest

from cash.lineage_tag import own_tag
from cash.notebook.lineage_store import LineageStore


class _Box:
    """A trivial container so we can attach ``_cash_lineage_hash`` to it."""


class TestGet:
    def test_returns_none_for_unknown_variable(self):
        store = LineageStore()
        assert store.get("x") is None

    def test_returns_recorded_hash(self):
        store = LineageStore()
        store.record("x", "abc123")
        assert store.get("x") == "abc123"

    def test_contains_protocol(self):
        store = LineageStore()
        store.record("x", "abc")
        assert "x" in store
        assert "y" not in store

    def test_iter_yields_recorded_names(self):
        store = LineageStore()
        store.record("x", "h1")
        store.record("y", "h2")
        assert set(iter(store)) == {"x", "y"}


class TestRecordCoordinatesAttribute:
    """``record(var, hash, value=val)`` must set both the dict entry and the value's tag.

    This is the core invariant: today the dict and the attribute are written separately
    in 6 places inside notebook/ and they drift if one is forgotten.
    """

    def test_record_without_value_only_updates_dict(self):
        store = LineageStore()
        store.record("x", "abc")
        assert store.get("x") == "abc"

    def test_record_with_value_tags_it_beside_the_object(self):
        store = LineageStore()
        box = _Box()
        store.record("x", "deadbeef", value=box)
        assert own_tag(box) == "deadbeef"
        assert store.get("x") == "deadbeef"
        # Never written into the user's object: vars(), ==, json and pickle
        # of it must look as they do without cash.
        assert vars(box) == {}

    def test_record_with_value_that_cannot_take_attributes_does_not_raise(self):
        """Builtins like int / str can't hold attributes — must not crash."""
        store = LineageStore()
        store.record("x", "abc", value=42)
        assert store.get("x") == "abc"  # dict still updated


class TestResetTo:
    """``reset_to`` is the *resynchronisation* writer — distinct from ``record``.

    Used when downstream advancement leaves the actual lineage 'ahead' of where
    simulation says it should be (upstream.py l.572, l.1597). The name is the
    documentation: searching the codebase for ``reset_to`` finds every resync site.
    """

    def test_overwrites_existing_lineage(self):
        store = LineageStore()
        store.record("x", "advanced")
        store.reset_to("x", "virtual")
        assert store.get("x") == "virtual"

    def test_does_not_touch_value_attribute(self):
        """reset_to is a state-machine correction; the value's _cash_lineage_hash
        belongs to the value's actual computation, not to the simulator's view.

        The value isn't passed to reset_to (by design) — but we verify here that
        a pre-existing attribute on a value in user_ns is not invalidated, since
        reset_to has no access to it.
        """
        store = LineageStore()
        box = _Box()
        box._cash_lineage_hash = "value_hash"
        store.record("x", "advanced")  # no value: attribute untouched
        store.reset_to("x", "virtual")
        assert box._cash_lineage_hash == "value_hash"
        assert store.get("x") == "virtual"


class TestResolvePriorityLadder:
    """The priority ladder pulled out of ``cache_key._resolve_input_lineage``.

    Order: virtual → store → value._cash_lineage_hash → compute_hash_fn → str(val).
    """

    def test_virtual_lineage_wins_over_store(self):
        store = LineageStore()
        store.record("x", "store_hash")
        result = store.resolve("x", value=None, virtual={"x": "virtual_hash"})
        assert result == "virtual_hash"

    def test_store_wins_when_no_virtual(self):
        store = LineageStore()
        store.record("x", "store_hash")
        result = store.resolve("x", value=None, virtual={})
        assert result == "store_hash"

    def test_falls_back_to_value_attribute(self):
        store = LineageStore()
        box = _Box()
        box._cash_lineage_hash = "value_hash"
        result = store.resolve("x", value=box, virtual={})
        assert result == "value_hash"

    def test_falls_back_to_compute_hash_fn(self):
        store = LineageStore()
        result = store.resolve(
            "x",
            value=42,
            virtual={},
            compute_hash_fn=lambda v: f"computed:{v}",
        )
        assert result == "computed:42"

    def test_falls_back_to_str_hash_when_no_compute_fn(self):
        store = LineageStore()
        expected = hashlib.sha256(b"42").hexdigest()
        result = store.resolve("x", value=42, virtual={})
        assert result == expected

    def test_returns_none_when_value_is_none_and_not_in_store(self):
        store = LineageStore()
        result = store.resolve("x", value=None, virtual={})
        assert result is None

    def test_recursionerror_during_compute_is_swallowed(self):
        """Mirrors the existing ``except (AttributeError, TypeError, RecursionError)``
        behaviour in cache_key._compute_val_lineage."""
        store = LineageStore()

        def boom(_):
            raise RecursionError

        result = store.resolve("x", value=object(), virtual={}, compute_hash_fn=boom)
        assert result is None


class TestTrackingStateWiring:
    """``TrackingState.lineage`` is the store; ``TrackingState.variable_lineage``
    is a read-only live view of it, so every write has to go through the store."""

    def test_state_exposes_lineage_store(self):
        from cash.notebook.tracking_state import TrackingState

        state = TrackingState()
        assert isinstance(state.lineage, LineageStore)

    def test_store_writes_visible_through_the_view(self):
        from cash.notebook.tracking_state import TrackingState

        state = TrackingState()
        view = state.variable_lineage
        state.lineage.record("x", "h1")
        assert view["x"] == "h1"
        assert state.variable_lineage is view

    def test_the_view_refuses_writes(self):
        from cash.notebook.tracking_state import TrackingState

        state = TrackingState()
        with pytest.raises(TypeError):
            state.variable_lineage["x"] = "h1"  # type: ignore[index]
        assert "x" not in state.lineage


class TestForgetting:
    def test_discard_drops_one_name(self):
        store = LineageStore()
        store.record("x", "h1")
        store.record("y", "h2")
        store.discard("x")
        store.discard("never-recorded")
        assert dict(store) == {"y": "h2"}

    def test_clear_drops_every_name_and_keeps_the_view_live(self):
        store = LineageStore()
        view = store.view
        store.record("x", "h1")
        store.clear()
        assert len(store) == 0
        store.record("y", "h2")
        assert dict(view) == {"y": "h2"}


class TestMovedOnlyThrough:
    """`record_move` notes how a name was moved on; `moved_only_through`
    answers yes only when every move since a lineage went through the
    objects asked about, and nothing else wrote the name."""

    TRAIN = frozenset({("train", 1)})

    def _moved(self) -> LineageStore:
        store = LineageStore()
        store.record("data", "d0")
        store.record_move("data", "d1", through=self.TRAIN)
        store.record_move("data", "d2", through=self.TRAIN)
        return store

    def test_moves_through_the_one_object_count(self):
        store = self._moved()
        assert store.moved_only_through("data", "d0", self.TRAIN)
        assert store.moved_only_through("data", "d1", self.TRAIN)

    def test_a_lineage_it_never_had_is_no(self):
        assert not self._moved().moved_only_through("data", "elsewhere", self.TRAIN)

    def test_a_move_through_another_object_is_no(self):
        store = self._moved()
        store.record_move("data", "d3", through=frozenset({("test", 2)}))
        assert not store.moved_only_through("data", "d0", self.TRAIN)
        # The same name bound to another object is another object.
        store = self._moved()
        store.record_move("data", "d3", through=frozenset({("train", 3)}))
        assert not store.moved_only_through("data", "d0", self.TRAIN)

    def test_a_move_through_more_than_the_object_is_no(self):
        store = self._moved()
        store.record_move("data", "d3", through=self.TRAIN | {("test", 2)})
        assert not store.moved_only_through("data", "d0", self.TRAIN)

    @pytest.mark.parametrize("write", ["record", "reset_to", "discard"])
    def test_any_other_write_forgets_the_moves(self, write):
        store = self._moved()
        if write == "discard":
            store.discard("data")
            store.record_move("data", "d9", through=self.TRAIN)
        else:
            getattr(store, write)("data", "d0")
        assert not store.moved_only_through("data", "d0", self.TRAIN)
        assert not store.moved_only_through("data", "d1", self.TRAIN)

    def test_only_the_latest_moves_are_kept(self):
        store = LineageStore()
        store.record("data", "start")
        for i in range(100):
            store.record_move("data", f"m{i}", through=self.TRAIN)
        assert not store.moved_only_through("data", "start", self.TRAIN)
        assert store.moved_only_through("data", "m90", self.TRAIN)
