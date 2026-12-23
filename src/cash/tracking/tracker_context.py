"""Which file tracker records the reads made on this task or thread.

Everything that reports a read looks the tracker up here at call time; a
`FileAccessTracker` sets it for the duration of its block, and `untracked`
clears it for cash's own I/O.
"""

from __future__ import annotations

import contextvars
from typing import TYPE_CHECKING, Any, Optional

from cash.effect_observer import active_observer as _active_effect_observer

if TYPE_CHECKING:
    from cash.tracking.file_tracker import FileAccessTracker

__all__ = ["active_tracker", "set_aside_tracker", "untracked"]

# Active tracker for the current asyncio task / thread.
# Read by the patched I/O dispatchers to decide whether to record the
# access. Isolated per task/thread by contextvars semantics.
active_tracker: contextvars.ContextVar[Optional["FileAccessTracker"]] = contextvars.ContextVar(
    "active_tracker", default=None
)

#: The tracker an `untracked` block set aside: a read made in the block is
#: made in that tracker's call, not outside every cached call, so the user
#: code that made it ran in the call (`note_untracked_read`).
set_aside_tracker: contextvars.ContextVar[Optional["FileAccessTracker"]] = contextvars.ContextVar(
    "set_aside_tracker", default=None
)


class untracked:
    """``with cash.untracked():`` -- the files a block reads or writes are no
    input of the cached call running it (docs/decorator.md#untracked): a
    helper rewriting a config it reads at every start no longer reruns the
    call. The block's code stays in the key; a process setting it changes is
    still seen.

    cash uses it for its OWN I/O, so that it becomes nobody's dependency.
    A nested cached call does its bookkeeping -- resolving configuration,
    reading ``pyproject.toml``, walking up for project markers -- while the
    OUTER call's tracker is live, so those reads were recorded as the outer
    entry's file dependencies: bump the project's version and every cached
    function that calls another one recomputed. The storage-path filters
    (``is_cash_internal``) cannot help, because a config file is not storage.
    A class rather than ``contextlib.contextmanager`` so it costs one
    ContextVar swap, not a generator.
    """

    __slots__ = ("_token", "_observer_token", "_aside_token")

    def __enter__(self) -> None:
        held = active_tracker.get()
        self._token = active_tracker.set(None)
        # The call whose tracker is set aside is still the one running: a
        # helper reading a file here ran in it, and is no memo
        # (`FileDeps.credit_remembered_reads`).
        self._aside_token = set_aside_tracker.set(held) if held is not None else None
        # Nor anyone's observed side effect: cash writing its own bookkeeping
        # file inside a nested call is not the OUTER function writing a file.
        self._observer_token = _active_effect_observer.set(None)

    def __exit__(self, *exc: Any) -> None:
        if self._aside_token is not None:
            set_aside_tracker.reset(self._aside_token)
        _active_effect_observer.reset(self._observer_token)
        active_tracker.reset(self._token)
