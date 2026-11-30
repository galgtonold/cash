"""The backend a `Cash` stores in, built from its config on first use."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

from ..backends import frozen_handback
from ..backends._base import effective_ttl
from ..backends.factory import build_backend_from_config
from ..exceptions import CacheBackendError
from ..tracking.digest_table import use_digest_table
from ..tracking.file_versions import use_file_versions
from ..tracking.written_in_place import use_written_in_place

if TYPE_CHECKING:
    from ..backends import CacheBackend
    from ..config.schema import CashConfig

logger = logging.getLogger(__name__)


class BackendSlot:
    """Holds the one backend of a `Cash`: the one it was given, or one built
    from its config the first time the cache is used.

    Building lazily keeps ``Cash()`` free of filesystem I/O, threads and
    directory scans; a script that decorates functions and never calls them
    pays for none of it.
    """

    def __init__(self, config: CashConfig, given: CacheBackend | None = None) -> None:
        self._config = config
        self._backend = given
        self._lock = threading.Lock()

    @property
    def backend(self) -> CacheBackend:
        """The backend, built from the config on first access."""
        backend = self._backend
        if backend is not None and self._table_dir_set:
            return backend
        with self._lock:
            if self._backend is None:
                self._backend = build_backend_from_config(self._config)
            self._use_digest_table()
            return self._backend

    @backend.setter
    def backend(self, value: CacheBackend) -> None:
        self._backend = value
        self._table_dir_set = False

    _table_dir_set = False

    def _use_digest_table(self) -> None:
        """Keep the file digests this process takes in the backend's
        directory, if it has one (`digest_table`)."""
        if self._table_dir_set:
            return
        self._table_dir_set = True
        try:
            local_dir = self._backend.local_dir if self._backend is not None else None
            use_digest_table(local_dir)
            use_file_versions(local_dir)
            use_written_in_place(local_dir)
        except Exception:
            logger.debug("No file digest table for this backend", exc_info=True)

    def read(self, key: str, frozen: bool) -> tuple[Any, Any]:
        """``backend.get(key)``, with a backend that cannot read (a server
        down, a disk gone) answering as a miss: like a failed store, a failed
        lookup must not fail the call, which can still compute its result.

        For a function decorated ``frozen=`` *frozen* now: a hit hands back
        one kept object or a copy by that, not by what the entry was stored
        with (`frozen_handback.declare`)."""
        previous = frozen_handback.declare(key, frozen)
        try:
            return self.backend.get(key)
        except CacheBackendError as exc:
            logger.warning("cash: could not read %r from the cache, computing it instead: %s", key, exc)
            return None, None
        finally:
            frozen_handback.undeclare(previous)

    @property
    def built(self) -> CacheBackend | None:
        """The backend if one has been built or given, else ``None``; never builds one."""
        return self._backend

    def local_dir(self) -> str | None:
        """The built backend's local directory, or ``None``; never builds one."""
        backend = self._backend
        return backend.local_dir if backend is not None else None

    def tier_default_ttl(self) -> int | None:
        """The ``default_ttl`` of the first tier that has one, as configured now."""
        backend = self._backend
        return backend.default_ttl if backend is not None else None

    def entry_ttl(self, ttl: int | None, metadata: Any) -> int | None:
        """The ttl a stored entry is judged by: `effective_ttl`, with the
        decorator's ``ttl=`` as it stands now (*ttl*) and the tiers'
        ``default_ttl`` as configured now."""
        return effective_ttl(metadata, self.tier_default_ttl(), current=ttl)
