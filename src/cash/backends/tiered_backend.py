"""Tiered (multi-level) cache backend for Cash."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Callable
from typing import Any, NamedTuple

from .. import _pandas_compat
from .._type_memo import class_name
from ..loaded_modules import loaded_module
from ..sizing import memory_footprint, pickled_size_estimate
from . import chunk_store, frozen_handback, memory_backend, set_order, write_cost
from ._base import MEASURED_ROUND_TRIP, CacheBackend, MetadataDict, entry_expired, store_seconds
from ._writes import PendingWrites
from .clear_watch import ClearWatcher
from .entry_format import SplitPayload
from .no_file_writes import would_write_a_file
from .persistence_policy import SERIALIZED_ESTIMATE, PersistencePolicy, disk_bytes, write_seconds
from .sampled_cost import sampled_cost
from .serialization import PickleSerializer, Serializer
from .store_notices import DECORATED_CALLS_FIELD, StoreNotices
from .value_policy import WORTH_FLOOR_BYTES

logger = logging.getLogger(__name__)

#: On an entry kept on disk alone (`TieredBackend.set`): never promoted to
#: the RAM tier.
DISK_ALONE = "kept_on_disk_alone"

__all__ = ["TieredBackend"]


def _named(metadata: MetadataDict) -> str | None:
    """What a notice names an entry by: its code, or the function whose call
    it holds."""
    function = metadata.get("function")
    return metadata.get("code") or (f"{function}(...)" if function else None)


#: `TieredBackend._private_copy` when the first tier has no copy to give.
_NO_COPY: Any = object()


class _TierWrites(NamedTuple):
    """What one pass over the persistent tiers did (`_write_persistent_tiers`)."""

    stored: list[str]  #: the tiers that took the entry
    size_refused: bool  #: a tier skipped the entry as too big for its cap
    refused_size: int  #: the size those caps were compared with
    refusing_caps: list[int]  #: the caps that refused it
    errors: list[str]  #: the tiers whose write raised, and what it raised


class TieredBackend(CacheBackend):
    """Tiers ordered fastest first (e.g. RAM -> disk -> S3).

    Every value goes to the first tier; `policy` decides which also go past
    it. A read from a slower tier is copied into the faster ones.
    """

    def __init__(
        self,
        backends: list[CacheBackend],
        promotion_policy: Callable[[float, int], bool] | None = None,
        *,
        policy: PersistencePolicy | None = None,
    ) -> None:
        """
        Args:
            backends: The tiers, fastest first.
            promotion_policy: ``(execution_time, size_bytes) -> bool``, to
                decide instead of the cost model for an entry that carries no
                cost-model family. Explicit requests to keep an entry and the
                bytes-per-second ceiling still apply.
            policy: The persistence rule; `PersistencePolicy` defaults if omitted.
        """
        self.backends = backends
        self.promotion_policy = promotion_policy
        self.policy = policy if policy is not None else PersistencePolicy()
        self.notices = StoreNotices()
        #: Entries `persist_from_memory` did not write: their RAM copy may
        #: share a part with the caller's value (`may_share_with_caller`).
        self.late_writes_refused = 0
        self._clear_watch = ClearWatcher()
        #: Keys read from a slower tier once and not kept by a faster one
        #: (`InMemoryBackend.promote`), oldest first: the next read keeps them.
        self._read_once: dict[str, None] = {}

    def get_metadata(self, key: str) -> dict | None:
        """Get only metadata for a cache key from the first backend that has it.

        Checks backends in order (fast → slow), returning the first hit.
        Supports metadata-only entries written by `set_metadata_only`.
        """
        for backend in self.backends:
            meta = backend.get_metadata(key)
            if meta is not None:
                return meta
        return None

    def set_metadata_only(self, key: str, metadata: dict) -> None:
        """Persist metadata without data payload to every tier that keeps it."""
        for backend in self.backends:
            backend.set_metadata_only(key, metadata)

    @property
    def default_ttl(self) -> float | None:
        """The first tier's ``default_ttl`` that is set: it belongs to the
        entry, so every tier's copy expires together (see ``set``)."""
        return next((t for t in (b.default_ttl for b in self.backends) if t is not None), None)

    @property
    def local_dir(self) -> str | None:
        """The directory of the first tier that keeps entries on local disk."""
        return next((d for d in (b.local_dir for b in self.backends) if d is not None), None)

    def generation_token(self) -> tuple | None:
        disk = self._disk_tier()
        return disk.generation_token() if disk is not None else None

    def bump_generation(self) -> None:
        """Tell other processes (and other instances in this one) that entries
        were removed from the disk tier, so they drop their RAM tiers.

        This instance removed its own copies already: it keeps its RAM tier,
        unless something else moved the token since it last looked."""
        disk = self._disk_tier()
        if disk is None:
            return
        before = disk.generation_token()
        disk.bump_generation()
        self._clear_watch.moved_by_us(before, disk.generation_token())

    def _disk_tier(self) -> CacheBackend | None:
        """The tier whose directory can be cleared under this process."""
        return next((b for b in self.backends if b.local_dir is not None), None)

    def delete(self, key: str) -> None:
        for backend in self.backends:
            backend.delete(key)

    def clear(self) -> None:
        for backend in self.backends:
            backend.clear()

    def list_entries(self) -> list[dict[str, Any]]:
        seen_keys = set()
        entries = []
        for backend in self.backends:
            for entry in backend.list_entries():
                key = entry.get("key")
                if key not in seen_keys:
                    seen_keys.add(key)
                    entries.append(entry)
        return entries

    def entry_count(self) -> int:
        """The largest tier's count.

        The tiers overlap, and only `list_entries` can tell by how much: it
        reads every entry's key. The notebook writes a metadata record to the
        persistent tier for every statement it stores, RAM-only values
        included, so there the largest tier holds them all; a RAM-only entry
        from a decorated function is the one thing this can miss.
        """
        return max((b.entry_count() for b in self.backends), default=0)

    def tier_labels(self) -> list[str]:
        """Flatten child tier labels in configured order.

        Nested composite backends are expanded transitively, so a
        ``TieredBackend([TieredBackend([RAM, DISK]), S3])`` reports
        ``['RAM', 'DISK', 'S3']`` — one dot per leaf storage tier.
        """
        labels: list[str] = []
        for b in self.backends:
            labels.extend(b.tier_labels())
        return labels

    def shutdown(self) -> None:
        """Propagate shutdown to every child backend.

        This is what lets ``atexit`` drain pending async writes in
        Python scripts: ``Cash.shutdown()`` → ``TieredBackend.shutdown()``
        → each tier's own ``shutdown()`` → each tier's PendingWrites
        executor finishes its queue before the process exits. Errors
        from one tier do not block shutdown of the others — we still
        owe every backend its cleanup call.
        """
        for backend in self.backends:
            try:
                backend.shutdown()
            except Exception as e:  # noqa: BLE001 — best-effort cleanup
                logger.warning(
                    "Shutdown failed for backend %s: %s",
                    class_name(type(backend)),
                    e,
                )

    def cleanup_expired(self, is_expired: Callable[[dict[str, Any]], bool]) -> int:
        total = 0
        seen_keys = set()
        for backend in self.backends:
            for entry in list(backend.list_entries()):
                key = entry.get("key")
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                if is_expired(entry):
                    for b in self.backends:
                        b.delete(key)
                    total += 1
        return total

    def _persisted(self, storage: list[str] | None) -> bool:
        """Did a write reach a tier that outlives the process? Decided by
        what each tier is (`CacheBackend.cost_kind`), not by its label: the
        first tier need not be the RAM tier."""
        volatile = {b.source_label for b in self.backends if b.cost_kind == "ram"}
        return any(label not in volatile for label in storage or ())

    def _promotion_backend_kind(self) -> str:
        """The cost-model kind of the first tier past RAM, which a persisted
        value is restored from."""
        return self.backends[1].cost_kind if len(self.backends) > 1 else "disk"

    @staticmethod
    def _serialized_size(value: Any, serializer: Serializer | None) -> int | None:
        """Bytes this value takes once serialized, or None if it cannot be.

        The number a disk cap is about, and the one ``cash inspect`` reports,
        unlike the in-memory footprint the RAM tier measures.

        Called only on the refusal path (see the caller), so the cost lands on
        values that were about to be thrown away. Returns None when the value
        cannot be serialized at all: the write would fail anyway, and the
        caller then falls back to the memory estimate rather than guessing.
        """
        try:
            ser = serializer if serializer is not None else PickleSerializer()
            return len(ser.serialize(value))
        except Exception:  # a sizing probe must never raise
            logger.debug("Could not measure the serialized size", exc_info=True)
            return None

    @staticmethod
    def _split_payload(value: Any, serializer: Serializer | None, *, copy: bool) -> Any:
        """*value* as a file tier writes it under `PickleSerializer` (its
        stream, and its large buffers apart, copied when *copy*), or None for
        another serializer or a value that does not pickle."""
        if serializer is not None and type(serializer) is not PickleSerializer:
            return None
        try:
            stream, buffers = PickleSerializer().serialize_split(value, copy=copy)
        except Exception:  # a sizing probe must never raise
            logger.debug("Could not measure the serialized size", exc_info=True)
            return None
        return SplitPayload(stream, buffers) if buffers else stream

    def _drop_persisted_call_refs(self, refs) -> None:
        """Take the persisted call results that a refused statement held.

        A cached call's result is stored once, in a ``call:`` entry, and the
        statement that produced it holds a ``CallRef``. Those entries are never
        judged on their own -- refusing one leaves the statement pointing at
        something that is not there -- so the decision belongs to the
        statement, and when the statement is refused for its bytes the call
        results go with it. Without this the refusal reclaims nothing: the
        large values are in the call entries, and the statements' own entries
        are a few KB each.

        Only the PERSISTENT tiers. The RAM copy is what makes the rest of this
        session fast and is not what the cache is spending disk on.

        Best effort, and a wrong guess is cheap: if another statement also
        refers to one of these, that statement becomes a miss and recomputes.
        It never restores something else.
        """
        for ref in refs or ():
            for backend in self.backends[1:]:
                try:
                    backend.delete(ref)
                except Exception:  # reclaiming disk never fails a write
                    logger.debug("Could not drop call ref %r", ref, exc_info=True)

    def disk_budget(self) -> Any:
        """The first tier's that has one."""
        return next((b for b in (t.disk_budget() for t in self.backends) if b is not None), None)

    def eviction_note(self, key: str) -> Any:
        """The first tier's note that has one."""
        return next((n for n in (t.eviction_note(key) for t in self.backends) if n is not None), None)

    def previous_version(self, slot: str, besides: str) -> str | None:
        """The first tier's answer that has one."""
        return next((k for k in (t.previous_version(slot, besides) for t in self.backends) if k is not None), None)

    def take_storage_notices(self) -> list[str]:
        return [n for t in self.backends for n in t.take_storage_notices()]

    def hold_notices(self) -> None:
        self.notices.hold()

    def release_notices(self) -> None:
        self.notices.release()

    def peek_metadata(self, key: str) -> MetadataDict | None:
        """The fastest tier's metadata for *key*, without counting an access
        or promoting anything. See `BaseBackend.peek_metadata`."""
        for backend in self.backends:
            metadata = backend.peek_metadata(key)
            if metadata is not None:
                metadata = dict(metadata)
                metadata["source"] = backend.source_label
                return metadata
        return None

    def _drop_ram_if_cleared(self) -> None:
        """Empty the tiers in front of the disk tier when it was cleared from
        outside this process (`ClearWatcher`)."""
        disk = self._disk_tier()
        if disk is None or not self._clear_watch.cleared(disk):
            return
        for faster in self.backends[: self.backends.index(disk)]:
            try:
                faster.clear()
            except Exception:  # a read must not fail over a stale RAM tier
                logger.debug("could not drop %s after a clear", class_name(type(faster)), exc_info=True)

    def get(self, key: str) -> tuple[MetadataDict | None, Any | None]:
        self._drop_ram_if_cleared()
        tier_default = self.default_ttl
        for i, backend in enumerate(self.backends):
            started = time.perf_counter()
            modules = len(sys.modules)
            # The second read of a key the RAM tier did not keep on its
            # first: the bytes it is read out of are kept, for that tier to
            # keep as they are (`InMemoryBackend.keep_read`).
            want_stream = getattr(backend, "want_read_stream", None) if i > 0 and key in self._read_once else None
            if want_stream is not None:
                want_stream()
            try:
                metadata, value = backend.get(key)
            except Exception as e:  # noqa: BLE001 - a tier that cannot read is a miss there
                # As with a write: one tier down (a server unreachable, a
                # broken entry) must not fail the caller's program while the
                # value can still come from another tier or be recomputed.
                logger.warning("Failed to read key '%s' from tier %d (%s): %s", key, i, class_name(type(backend)), e)
                continue
            # Key-presence test: metadata is None when the child backend
            # reports "key absent" (per its API contract). A non-None
            # metadata dict with a None value means the user genuinely
            # cached None — still a hit.
            if metadata is not None and entry_expired(metadata, tier_default):
                # Checked here, for every tier: the RAM and S3 tiers do not
                # check a ttl themselves. A slower tier may hold a newer copy
                # (another process rewrote it), so drop this one and look on.
                try:
                    backend.delete(key)
                except Exception:  # an expired copy is not served either way
                    logger.debug("Could not drop expired %r from %s", key, class_name(type(backend)), exc_info=True)
                continue
            # A ``frozen=True`` entry is kept by the RAM tier on its first
            # read, as the object every later hit hands back
            # (`frozen_handback`): read once per process.
            frozen = i > 0 and metadata is not None and frozen_handback.entry_frozen(key, metadata)
            take_stream = getattr(backend, "take_read_stream", None) if frozen else None
            if want_stream is not None:
                stream = backend.take_read_stream(key, value)
            elif take_stream is not None:
                stream = take_stream(key, value)
            else:
                stream = None
            if metadata is not None and i > 0:
                restore_s = time.perf_counter() - started
                # A read during which modules were imported is not what the
                # next restore takes: the first statsmodels result after a
                # restart imports statsmodels, and an import on another
                # thread counts too, since sys.modules is the process's.
                imported = len(sys.modules) != modules
                if memory_backend.restore_too_slow(value, metadata, restore_s):
                    # One stalled read is not enough: read again, the faster
                    # kept; after one that imported, the second alone, and
                    # a second that failed or found the entry gone is no
                    # reading: the restore is left unjudged.
                    modules = len(sys.modules)
                    again = self._read_seconds(backend, key)
                    if imported:
                        restore_s, imported = again, again == float("inf") or len(sys.modules) != modules
                    else:
                        restore_s = min(restore_s, again)
                        imported = again == float("inf") or len(sys.modules) != modules
                if not imported and memory_backend.restored_no_faster(value, metadata, restore_s):
                    # It proved no faster than computing it again: not
                    # restored from here again. Handed out this once.
                    try:
                        backend.delete(key)
                    except Exception:  # the next read judges it again
                        logger.debug("Could not drop slow %r from %s", key, class_name(type(backend)), exc_info=True)
            if metadata is not None:
                # Read-Repair / Promotion to faster tiers
                # If found in Tier 2 (File), promote to Tier 1 (Memory)
                read_before = self._read_once.pop(key, False) is None
                laid_out = False
                # One kept on disk alone stays there: each hit reads it again.
                for j in range(0 if metadata.get(DISK_ALONE) else i):
                    # Always offered: a faster tier should hold what is being
                    # read. One it can never hold -- over the RAM tier's
                    # eviction target -- that tier refuses itself
                    # (`InMemoryBackend.set`), which is what keeps a restore of
                    # a big entry from emptying it. A tier that would have to
                    # copy the value takes it on its second read
                    # (`InMemoryBackend.promote`): the value just read is the
                    # caller's own, and most are read once per process.
                    promote = getattr(self.backends[j], "promote", None)
                    keep_read = getattr(self.backends[j], "keep_read", None) if stream is not None or frozen else None
                    try:
                        if promote is not None and not read_before and not frozen:
                            if not promote(key, value, metadata):
                                self._remember_read(key)
                            continue
                        if keep_read is not None and j == 0:
                            # Handed the value as its only reference: the
                            # tier may keep it as the copy handed out.
                            holder, value = [value], None
                            try:
                                value = keep_read(key, holder, metadata, stream, restore_s)
                            except BaseException:
                                # Not kept: the holder is still this read's.
                                value = holder[0]
                                raise
                            laid_out = True
                            continue
                        self.backends[j].set(key, value, metadata)
                    except Exception as e:  # noqa: BLE001 - backend errors must not propagate
                        logger.warning(
                            "Failed to promote key '%s' to tier %d (%s): %s",
                            key,
                            j,
                            type(self.backends[j]).__name__,
                            e,
                        )

                # Inject source information
                metadata["source"] = backend.source_label
                if i > 0 and not laid_out:
                    # The RAM tier lays out its own copies.
                    set_order.restore(value, metadata)

                return metadata, value
        return None, None

    @staticmethod
    def _goes_to_disk_alone(value: Any) -> bool:
        try:
            return memory_backend.bytes_a_store_copies(value) >= memory_backend.DISK_ALONE_MIN_BYTES
        except Exception:  # the RAM tier takes it, as before
            logger.debug("could not size a value for the disk tier alone", exc_info=True)
            return False

    @staticmethod
    def _waits_for_a_hit(value: Any) -> bool:
        """Does *value* hold as many bytes of arrays as a chunk the disk tier
        maps rather than reads (`chunk_store.MAP_MIN_BYTES`), so that it can
        wait on disk for its first hit? That hit maps them back and keeps
        the value in RAM for the hits after. Records and other objects,
        which a read unpickles one by one, go to the RAM tier as before."""
        try:
            return _array_bytes(value) >= chunk_store.MAP_MIN_BYTES
        except Exception:  # the RAM tier takes it, as before
            logger.debug("could not size a value for the disk tier first", exc_info=True)
            return False

    def _drop_from_first_tier(self, key: str) -> None:
        """An older RAM copy of *key* is not served over the one on disk."""
        try:
            self.backends[0].delete(key)
        except Exception:  # the RAM tier holds nothing under a new key
            logger.debug("could not drop %r from the RAM tier", key, exc_info=True)

    def _private_copy(self, key: str, metadata: MetadataDict) -> Any:
        """The first tier's own copy of *key*'s value for a persistent tier
        that `takes_private_values`, or `_NO_COPY`."""
        if not any(getattr(b, "takes_private_values", False) for b in self.backends[1:]):
            return _NO_COPY
        private_copy = getattr(self.backends[0], "private_copy", None)
        if private_copy is None:
            return _NO_COPY
        try:
            return private_copy(key, _NO_COPY, metadata)
        except Exception:
            logger.debug("no private copy of %r", key, exc_info=True)
            return _NO_COPY

    def _write_copy(self, key: str, value: Any, metadata: MetadataDict) -> Any:
        """A copy of *value* the first tier makes, cash's own, for a
        persistent tier that `takes_private_values` when that tier keeps no
        copy of its own (`InMemoryBackend.write_copy`); else `_NO_COPY`."""
        if not any(getattr(b, "takes_private_values", False) for b in self.backends[1:]):
            return _NO_COPY
        write_copy = getattr(self.backends[0], "write_copy", None)
        if write_copy is None:
            return _NO_COPY
        started = time.perf_counter()
        try:
            return write_copy(key, value, metadata, _NO_COPY)
        except Exception:
            logger.debug("no copy of %r to write", key, exc_info=True)
            return _NO_COPY
        finally:
            # Made on the cell's thread for the write alone: part of its cost.
            write_cost.on_this_thread(time.perf_counter() - started)

    def _write_rates(self) -> list[write_cost.WriteRates]:
        """What each tier past RAM measured its writes to cost (`write_cost`)."""
        rates = []
        for backend in self.backends[1:]:
            writes = getattr(backend, "_writes", None)
            if isinstance(writes, PendingWrites):
                rates.append(writes.rates)
        return rates

    def _priced(self, metadata: MetadataDict, size: int) -> tuple[str, int]:
        """The kind and bytes an entry's writes are timed as (`write_cost.sampling`),
        the same the decision priced it by (`write_seconds`)."""
        return write_cost.write_kind(metadata), disk_bytes(metadata, size)

    @staticmethod
    def _read_seconds(backend: CacheBackend, key: str) -> float:
        """Seconds another read of *key* from *backend* takes, the value
        thrown away; infinite when it fails."""
        started = time.perf_counter()
        try:
            metadata, _value = backend.get(key)
        except Exception:  # noqa: BLE001 - a read that fails is not a fast one
            return float("inf")
        return time.perf_counter() - started if metadata is not None else float("inf")

    def _stored_payload(self, key: str, metadata: MetadataDict) -> Any:
        """The bytes the first tier keeps *key*'s value in, stored with
        *metadata*, for a persistent tier to write as they are; else None."""
        stored_payload = getattr(self.backends[0], "stored_payload", None)
        if stored_payload is None:
            return None
        try:
            return stored_payload(key, metadata)
        except Exception:  # the value is serialized as usual
            logger.debug("no stored payload for %r", key, exc_info=True)
            return None

    #: How many keys `_read_once` remembers.
    _READ_ONCE_KEYS = 4096

    def _remember_read(self, key: str) -> None:
        self._read_once[key] = None
        while len(self._read_once) > self._READ_ONCE_KEYS:
            try:
                del self._read_once[next(iter(self._read_once))]
            except (StopIteration, KeyError, RuntimeError):  # another thread got there
                break

    def _write_persistent_tiers(
        self,
        key: str,
        value: Any,
        metadata: MetadataDict,
        serializer: Serializer | None,
        cap_size: int,
        *,
        private: bool = False,
        copied: bool = False,
        serialized: Any = None,
    ) -> _TierWrites:
        """Write to every tier past RAM that takes an entry this size.

        *private*: *value* is the RAM tier's own copy, which nothing changes;
        a tier that `takes_private_values` serializes it in the background
        instead of copying it first (``FileBackend.set``). *copied*: with
        *private*, a copy made for these writes alone (`_write_copy`), which
        the tier's queue holds until written. *serialized*: the
        bytes the RAM tier keeps *value* in (`InMemoryBackend.stored_payload`),
        which such a tier writes as they are."""
        stored_destinations: list[str] = []
        errors: list[str] = []
        size_refused = False  # a tier skipped this object because it's too big
        refusing_caps: list[int] = []  # the caps it was measured against
        refused_size = cap_size  # the size that was actually compared
        serialized_copied = False  # *serialized* made by the size probe, held by no tier
        probe_copied = False
        for i in range(1, len(self.backends)):
            backend = self.backends[i]
            cap = backend.promotion_size_cap()
            if cap is not None and cap_size and cap_size > cap:
                # About to refuse. `cap_size` is the value's IN-MEMORY
                # footprint (the RAM tier measures it on the way past), and
                # what this tier stores is the SERIALIZED form -- for a
                # frame of strings, two or more times smaller, and the
                # serialized size is the one `cash inspect` shows. So
                # measure properly before refusing. Serializing is
                # expensive, which is why it happens HERE and not on every
                # write: this branch is reached only when the value was
                # about to be dropped, and the alternative to the cost is a
                # wrong answer to "will this fit".
                probed = serialized
                if probed is None and _writes_bytes_as_they_are(backend):
                    # Measured by the very bytes the tier then writes, so the
                    # value is pickled once, not once here and again by the
                    # writer; out-of-band buffers stay views of a private
                    # value's memory, as the writer would take them.
                    started = time.perf_counter()
                    probed = self._split_payload(value, serializer, copy=not private)
                    write_cost.on_this_thread(time.perf_counter() - started)
                    probe_copied = probed is not None and not private  # bytes made for this write
                true_size = _payload_bytes(probed) if probed is not None else self._serialized_size(value, serializer)
                if true_size is not None and true_size <= cap:
                    cap_size = true_size
                    if serialized is None and probed is not None:
                        serialized, serialized_copied = probed, probe_copied
                else:
                    logger.debug(
                        "[TIERED] Skipping %s for key %r: size %d > cap %d",
                        class_name(type(backend)),
                        key,
                        true_size or cap_size,
                        cap,
                    )
                    size_refused = True
                    refused_size = true_size or cap_size
                    refusing_caps.append(int(cap))
                    continue
            try:
                if serialized is not None and getattr(backend, "takes_private_values", False):
                    if serialized_copied:
                        backend.set(key, value, metadata, serializer, serialized=serialized, copied=True)
                    else:
                        backend.set(key, value, metadata, serializer, serialized=serialized)
                elif private and getattr(backend, "takes_private_values", False):
                    if copied:
                        backend.set(key, value, metadata, serializer, private=True, copied=True)
                    else:
                        backend.set(key, value, metadata, serializer, private=True)
                else:
                    backend.set(key, value, metadata, serializer)
                stored_destinations.append(backend.source_label)
            except Exception as e:  # noqa: BLE001 - backend errors must not propagate
                logger.warning("[TIERED] Failed to write to backend %s: %s", class_name(type(backend)), e)
                # And on the entry's metadata, which is how the caller hears
                # about it (STORE-FAILED, cache_info()['warnings']), as it
                # would from a bare FileBackend.
                errors.append(f"{class_name(type(backend))}: {class_name(type(e))}: {e}")
        return _TierWrites(stored_destinations, size_refused, refused_size, refusing_caps, errors)

    def persist_from_memory(self, key: str, rebuild_seconds: float) -> bool:
        """Write an entry only the RAM tier holds to the persistent tiers, when
        restoring it would beat rebuilding it.

        ``set`` decides by the statement's own compute time, and a statement is
        often cheap only because its inputs are there: ``latest =
        sales['week'].max()`` takes 0.06 s, but after a restart ``sales`` is
        gone too, and so is everything back to the folder it was read from.
        *rebuild_seconds* is that whole cost, and the
        same cost-model rule decides with it. Only a notebook value (it carries
        a cost-model family) is considered. Returns True when it was written.
        """
        if len(self.backends) < 2:
            return False
        # The value only once it is to be written: the RAM tier may have to
        # read it out of the bytes it keeps (`InMemoryBackend.peek_entry`).
        entry = self.backends[0].peek_entry(key, value=False)
        if entry is None:
            return False
        stored_metadata = entry[0]
        if self._persisted(stored_metadata.get("storage")):
            return False  # on disk already
        rebuild_size = stored_metadata.get("size") or stored_metadata.get("cost_model_size_bytes", 0)
        decision = self.policy.decide_rebuild(
            stored_metadata,
            rebuild_seconds,
            backend_kind=self._promotion_backend_kind(),
            write_s=write_seconds(stored_metadata, rebuild_size, self._write_rates()),
        )
        if decision.skipped == "bytes":
            self.notices.not_worth_bytes(
                key,
                decision.weight,
                rebuild_seconds,
                code=_named(stored_metadata),
                decorated=stored_metadata.get(DECORATED_CALLS_FIELD),
            )
            self._drop_persisted_call_refs(stored_metadata.get("call_refs"))
            stored_metadata["persist_skipped"] = "bytes"
        if not decision.persist:
            return False
        self._persist_call_refs(stored_metadata.get("call_refs"))
        return self._write_from_memory(key, stored_metadata, rebuild_seconds)

    def _persist_call_refs(self, refs, *, settled: bool = False) -> None:
        """Write to the persistent tiers the call entries an entry about to be
        written there refers to (``call_refs``), where only the RAM tier
        holds them. *settled*: the statement storing that entry has just
        checked each call's result is still what the call returned
        (`with_call_refs`), so a RAM copy sharing parts with it is that
        result now (`_write_from_memory`).

        A statement's entry holds a ``CallRef`` in place of a call's result,
        and restoring it reads the call entry. Written without them, the
        statement's entry on disk pointed at entries a restart had dropped:
        ``raw = pd.concat(parts)``, whose concat took long enough to get an
        entry of its own but not one on disk, was written at the end of its
        cell, and after a restart missed and rebuilt the folder it came from.
        The call entries are never judged on their own (`_drop_persisted_call_refs`):
        the statement's decision is theirs.
        """
        for ref in refs or ():
            try:
                entry = self.backends[0].peek_entry(ref, value=False)
                if entry is not None and not self._persisted(entry[0].get("storage")):
                    self._write_from_memory(ref, entry[0], entry[0].get("rebuild_time"), settled=settled)
            except Exception:  # the statement then misses after a restart, never more
                logger.debug("Could not persist call ref %r", ref, exc_info=True)

    def _write_from_memory(
        self, key: str, stored_metadata: dict, rebuild_seconds: float | None, *, settled: bool = False
    ) -> bool:
        """Write the entry under *key*, whose metadata the RAM tier holds as
        *stored_metadata*, to the persistent tiers. True when written.

        *settled*: the caller knows the value, should the RAM tier's copy
        share parts with the caller's, is still the value stored, so it is
        written as it is now, serialized before this returns."""
        size = stored_metadata.get("cost_model_size_bytes", stored_metadata.get("size", 0))
        metadata = {
            k: v
            for k, v in stored_metadata.items()
            if k not in ("persist_skipped", "source", "storage", "defer_persist")
        }
        if rebuild_seconds is not None:
            metadata["rebuild_time"] = rebuild_seconds
        serialized = self._stored_payload(key, stored_metadata)
        may_share = getattr(self.backends[0], "may_share_with_caller", None)
        shared = serialized is None and may_share is not None and may_share(key)
        if shared and not settled:
            # Written now, it would be what the caller has done to the shared
            # parts since: `h, peek = make_helper()` stored with the
            # generator its helpers draw from two draws on, so after a
            # restart the next draw was not the one plain Python gives.
            stored_metadata["persist_skipped"] = "shared"
            self.late_writes_refused += 1
            return False
        # Kept as pickle bytes: written as they are, never read out first --
        # unless a tier would serialize the value itself.
        read_out = serialized is None or not all(_writes_bytes_as_they_are(b) for b in self.backends[1:])
        entry = self.backends[0].peek_entry(key, value=read_out)
        if entry is None or entry[0] is not stored_metadata:
            return False  # gone or replaced meanwhile
        # The RAM tier's own copy, which nothing changes -- unless a part of
        # it may still be the caller's (kept by reference, or a deep pandas
        # copy's object cells): the caller may change that while a
        # background write serializes it, so it is serialized now.
        holds_own_copy = getattr(self.backends[0], "holds_own_copy", None)
        private = not stored_metadata.get("by_reference") and holds_own_copy is not None and bool(holds_own_copy(key))
        value, copied = entry[1], False
        if shared:
            # Serialized on this thread (a tier given neither *private* nor
            # bytes does so before it returns): the shared parts are as
            # stored now, and nothing the caller does next reaches the bytes.
            private = False
        with write_cost.sampling(*self._priced(metadata, stored_metadata.get("size") or size)):
            if not shared and not private and serialized is None:
                # A full copy of it, when one costs about its memory (`_write_copy`).
                made = self._write_copy(key, value, metadata)
                copied = made is not _NO_COPY
                if made is not _NO_COPY:
                    value, private = made, True
            writes = self._write_persistent_tiers(
                key,
                value,
                metadata,
                None,
                stored_metadata.get("size") or size,
                private=private,
                copied=copied,
                serialized=serialized,
            )
        if not writes.stored:
            if writes.size_refused:
                self.notices.too_big(key, writes.refused_size, writes.refusing_caps)
            return False
        stored_metadata["storage"] = [self.backends[0].source_label, *writes.stored]
        stored_metadata.pop("persist_skipped", None)
        return True

    def _release_handoff(self) -> None:
        """Let the RAM tier drop the copy of an entry its own store evicted
        (`InMemoryBackend.release_handoff`): the disk writes have taken it."""
        release = getattr(self.backends[0], "release_handoff", None)
        if release is not None:
            release()

    def set(
        self, key: str, value: Any, metadata: MetadataDict | None = None, serializer: Serializer | None = None
    ) -> None:
        if not self.backends:
            return

        # Keep a reference to the original dict so we can propagate storage info back
        original_metadata = metadata
        #: What a tier refused to write this call, for the caller to report.
        store_errors: list[str] = []
        metadata = dict(metadata) if metadata is not None else {}
        # Where its sets keep their elements, so a hit iterates them in this
        # order (`set_order`). In the metadata only: the key is not touched.
        set_order.record(value, metadata)
        stored_destinations = []
        # A tier's `default_ttl` belongs to the entry, not to that tier: stamped
        # once, here, so every tier's copy carries it. `get` is what expires
        # them together -- the RAM and S3 tiers never check a ttl themselves.
        if metadata.get("ttl") is None and self.default_ttl is not None:
            metadata["ttl"] = self.default_ttl

        #: The RAM tier's copy was refused: rebuilding the value changes a file.
        writes_a_file: list[bool] = []

        def write_first_tier() -> None:
            # The RAM tier may refuse a value its cap could never hold
            # (`InMemoryBackend.set` returns False); then it is not a
            # destination, and the badge and the miss explanation must not say so.
            try:
                if self.backends[0].set(key, value, metadata, serializer) is not False:
                    stored_destinations.append(self.backends[0].source_label)
            except Exception as e:  # noqa: BLE001 - backend errors must not propagate
                logger.warning(
                    "Failed to write key '%s' to tier 0 (%s): %s",
                    key,
                    type(self.backends[0]).__name__,
                    e,
                )
                # And on the entry's metadata, so the caller hears it: the RAM tier
                # refuses a value it cannot copy, and nothing else would say why the
                # call recomputes every time.
                store_errors.append(f"{type(self.backends[0]).__name__}: {class_name(type(e))}: {e}")
                if would_write_a_file(e):
                    writes_a_file.append(True)

        # A value the RAM tier would copy 64 MB or more of goes to disk alone
        # when a disk tier writes it: the copy doubled the memory the value
        # took (a retail pipeline peaked at 2.9 GB, plain Python at 1.2 GB),
        # and fresh memory cost seconds of system time a cell. It is written
        # from the value itself, its bytes made before this returns, and
        # every hit reads it from disk (`DISK_ALONE`). Otherwise, or when no
        # disk tier takes it, the RAM tier is written first, as always.
        disk_alone = len(self.backends) > 1 and self._goes_to_disk_alone(value)
        # A big result of a decorated function goes to disk first as well,
        # and into the RAM tier at its first hit (`get`, which takes it as
        # read once already, `_remember_read`): most are never asked for
        # again in the process that made them, and the RAM tier kept a copy
        # of each up to its cap -- 3 GB over a solar model's one-year runs,
        # against 0.35 GB plain. Unlike a value kept on disk alone, it is
        # not marked so (`DISK_ALONE`).
        disk_first = disk_alone or (
            len(self.backends) > 1 and bool(metadata.get("decorator_entry")) and self._waits_for_a_hit(value)
        )
        if not disk_first:
            write_first_tier()
        elif not metadata.get("size"):
            # What the RAM tier would have put there: the bytes ceiling below
            # judges the value by it.
            metadata["size"] = memory_footprint(value)

        decision = None
        if len(self.backends) == 1 or writes_a_file:
            # Nor stored on disk: every hit would rebuild it the same way,
            # and change the file again (`no_file_writes`).
            self._release_handoff()
        else:
            _note_serialized_size(metadata, value, serializer)
            deferred = bool(metadata.pop("defer_persist", False))
            if original_metadata is not None:
                original_metadata.pop("defer_persist", None)
            chosen = _chosen_by_caller(metadata)
            sampled = None if deferred or chosen else sampled_cost(value)
            size = metadata.get("size", 0) or 0
            cap_size = size or metadata.get("cost_model_size_bytes", 0)
            if sampled is not None:
                # Many Python objects: written at their own rate, now and by
                # a later `persist_from_memory` (the same dict as the RAM tier's).
                metadata[write_cost.WRITE_KIND] = write_cost.OBJECTS_KIND
            decision = self.policy.decide(
                key,
                metadata,
                backend_kind=self._promotion_backend_kind(),
                deferred=deferred,
                override=self.promotion_policy,
                sampled=sampled,
                write_s=0.0 if deferred or chosen else write_seconds(metadata, cap_size, self._write_rates(), sampled),
            )
            if decision.skipped == "bytes":
                exec_time = store_seconds(metadata)
                if decision.report:
                    self.notices.not_worth_bytes(
                        key,
                        decision.weight,
                        exec_time,
                        code=_named(metadata),
                        decorated=metadata.get(DECORATED_CALLS_FIELD),
                    )
                self._drop_persisted_call_refs(metadata.get("call_refs"))
            if decision.persist:
                # Right after the statement, which has just checked each
                # call's result against what it refers to.
                self._persist_call_refs(metadata.get("call_refs"), settled=True)
            try:
                with write_cost.sampling(*self._priced(metadata, cap_size)):
                    if decision.persist and disk_first:
                        if disk_alone:
                            metadata[DISK_ALONE] = True
                        self._drop_from_first_tier(key)
                        writes = self._write_persistent_tiers(key, value, metadata, serializer, cap_size)
                        if not self._persisted(writes.stored):
                            metadata.pop(DISK_ALONE, None)
                            disk_alone = disk_first = False
                            write_first_tier()
                        elif not disk_alone:
                            # Counted as read once: the first hit keeps it in RAM.
                            self._remember_read(key)
                    elif decision.persist:
                        # The RAM tier's own copy, when it has one nothing changes: a
                        # tier that takes it serializes it in the background, and the
                        # caller pays one copy (or none, for a table) instead of two.
                        private = self._private_copy(key, metadata)
                        serialized = self._stored_payload(key, metadata)
                        copied = False
                        if private is _NO_COPY and serialized is None:
                            # None kept, or none of its own (refused, dropped,
                            # copied by pandas, kept uncopied): one made now, on this thread,
                            # at the cost of its arrays, so the pickling,
                            # checksum and write still run in the background,
                            # and nothing done to *value* after this call
                            # reaches them.
                            private = self._write_copy(key, value, metadata)
                            copied = private is not _NO_COPY
                        writes = self._write_persistent_tiers(
                            key,
                            value if private is _NO_COPY else private,
                            metadata,
                            serializer,
                            cap_size,
                            private=private is not _NO_COPY,
                            copied=copied,
                            serialized=serialized,
                        )
                    else:
                        writes = _TierWrites([], False, cap_size, [], [])
                        if disk_first:
                            disk_alone = disk_first = False
                            write_first_tier()
            finally:
                self._release_handoff()
            stored_destinations.extend(writes.stored)
            store_errors.extend(writes.errors)
            size_refused = writes.size_refused
            # Worth persisting, but too big for every persistent tier's cap: it
            # lives in RAM only, and the user should know why and what to do.
            if size_refused and not self._persisted(stored_destinations):
                self.notices.too_big(key, writes.refused_size, writes.refusing_caps)

        # Update metadata with storage info so UI can see it immediately
        if metadata is not None:
            metadata["storage"] = stored_destinations

        # Propagate storage info back to the caller's original metadata dict
        if original_metadata is not None:
            original_metadata["storage"] = stored_destinations
            if MEASURED_ROUND_TRIP in metadata:
                # What the RAM tier's copy took, for the caller to learn from.
                original_metadata[MEASURED_ROUND_TRIP] = metadata[MEASURED_ROUND_TRIP]
            if store_errors:
                original_metadata["store_errors"] = store_errors
            # And why it went no further, so "why did the next process miss?"
            # has an answer: the compute floor / cost model, or a size cap.
            if decision is not None and not self._persisted(stored_destinations):
                if decision.skipped == "bytes":
                    original_metadata["persist_skipped"] = "bytes"
                elif size_refused:
                    original_metadata["persist_skipped"] = "size"
                elif decision.skipped is not None:
                    original_metadata["persist_skipped"] = decision.skipped

        # Log visibility
        if stored_destinations:
            logger.debug("[STORAGE] Stored in: %s", ", ".join(stored_destinations))


#: The items of a dict, list or tuple `_array_bytes` looks into: a result's
#: few parts (``frame, summary, n = build()``), not a list of records.
_ARRAY_PARTS_MAX = 64


def _array_bytes(value: Any, depth: int = 0) -> int:
    """The bytes *value* keeps in numpy arrays of numbers, dates and the
    like: its own, a pandas table's blocks and labels, or those of the few
    parts of a dict, list or tuple around them. Object arrays count
    nothing. Reads sizes only."""
    kind = type(value)
    if kind is dict or kind is list or kind is tuple:
        if depth >= 4 or len(value) > _ARRAY_PARTS_MAX:
            return 0
        items = value.values() if kind is dict else value
        return sum(_array_bytes(item, depth + 1) for item in items)
    numpy = loaded_module("numpy")
    if numpy is not None and kind is numpy.ndarray:
        return 0 if value.dtype.hasobject else int(value.nbytes)
    pandas = loaded_module("pandas")
    if pandas is None or kind not in (pandas.DataFrame, pandas.Series):
        return 0
    arrays = [_pandas_compat.inner_ndarray(block.values, block.values) for block in _pandas_compat.blocks(value)]
    index = value.index
    if not isinstance(index, (pandas.RangeIndex, pandas.MultiIndex)):
        # A range's labels are built when read; a MultiIndex's are levels.
        arrays.append(_pandas_compat.index_data(index, None))
    arrays = [_pandas_compat.inner_ndarray(array, array) for array in arrays]
    return sum(int(array.nbytes) for array in arrays if type(array) is numpy.ndarray and not array.dtype.hasobject)


def _writes_bytes_as_they_are(backend: CacheBackend) -> bool:
    """Does *backend* write a value's pickle bytes as they are, given them
    (``FileBackend.set`` *serialized*), without the value itself?"""
    return bool(getattr(backend, "takes_private_values", False)) and not getattr(backend, "compress", False)


def _payload_bytes(serialized: Any) -> int:
    """The bytes in a serialized value: a stream, or a stream and its buffers."""
    if isinstance(serialized, (bytes, bytearray, memoryview)):
        return len(serialized)
    return len(serialized.stream) + sum(memoryview(b).nbytes for b in serialized.buffers)


def _chosen_by_caller(metadata: MetadataDict) -> bool:
    """Whether the persistence of the entry *metadata* describes is decided
    already, so its write cost is not sampled (`sampled_cost`)."""
    return bool(metadata.get("force_persist") or metadata.get("decorator_entry") or metadata.get("process_local"))


def _note_serialized_size(metadata: MetadataDict, value: Any, serializer: Serializer | None) -> None:
    """Put on *metadata* about what *value* pickles to, when it is big enough
    in RAM for the bytes ceiling to judge it (`persistence_policy.disk_bytes`).

    On the RAM tier's own metadata too (the same dict), so a later
    `persist_from_memory` weighs the entry the same way. Read off the arrays
    and a sample of each object column: half a millisecond for a 2-million-row
    frame. Nothing for a value only a serializer of the caller's writes.
    """
    if serializer is not None and type(serializer) is not PickleSerializer:
        return
    if (metadata.get("size") or 0) <= WORTH_FLOOR_BYTES:
        return
    estimate = pickled_size_estimate(value)
    if estimate:
        metadata[SERIALIZED_ESTIMATE] = estimate
