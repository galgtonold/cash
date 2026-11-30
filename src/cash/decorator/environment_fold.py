"""The environment variables a cached function reads, folded into its key
at their current values, and the installed versions of the libraries it
calls into (`library_versions`).

Which libraries a call reaches is worked out from the code and the globals
of the function, its helpers and its cached callees (`library_tops`): on a
library's steady hits that walk was a fifth of what a hit cost. It is
remembered beside the state segment it goes with (`state_memo`), and served
only on a call whose segment the state memo served from that very capture:
the memo's proof is that nothing the segment read moved -- the same code,
globals, helpers, cached callees and registrations ``library_tops`` reads,
and ``sys.modules``, whose every change moves the world epoch, so an import
or a module replaced or reloaded drops the capture and the versions with
it. The versions themselves are read once a process
(`library_versions._VERSIONS`) until `library_versions.forget`, which moves
`library_versions.GENERATION`; that and the number of modules loaded are
kept with the remembered list and checked on every reuse.

``CASH_LIBRARY_MEMO=0`` turns it off; ``CASH_LIBRARY_MEMO_VERIFY=1`` (or
``CASH_STATE_MEMO_VERIFY=1``) works the versions out again behind every
reuse and raises `LibraryMemoMismatch` when they differ.
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING

from .. import _verify
from ..dependency_state import ledger_note
from ..effects import environment_component
from . import library_versions as _library_versions_module
from . import state_memo
from .library_versions import library_versions
from .user_code import own_package

if TYPE_CHECKING:
    from ..analysis.purity_report import PurityReport
    from .registry import FunctionRegistry

#: Are the versions remembered beside a state segment? Only where the state memo is on.
ENABLED = state_memo.ENABLED and os.environ.get("CASH_LIBRARY_MEMO", "1").strip().lower() not in (
    "",
    "0",
    "false",
    "no",
    "off",
)
#: Work them out again behind every reuse and compare.
VERIFY = ENABLED and (_verify.requested("CASH_LIBRARY_MEMO_VERIFY") or state_memo.VERIFY)
#: Reuses, and reuses checked by the verify mode.
STATS = {"reused": 0, "verified": 0}


class LibraryMemoMismatch(_verify.Mismatch):
    """``CASH_LIBRARY_MEMO_VERIFY=1``: remembered library versions are not
    what working them out again gives."""


def _stamp() -> tuple[int, int]:
    """What remembered versions are served under besides the state memo's
    proof: `library_versions.forget`'s generation and how many modules are loaded."""
    return _library_versions_module.GENERATION[0], len(sys.modules)


class EnvironmentFold:
    """Folds the environment reads of a cached function, and of the cached
    functions it calls, into the state segment."""

    def __init__(self, registry: FunctionRegistry) -> None:
        self._registry = registry

    def fold_environment(self, func: Callable, func_name: str, state_hash: str, libraries: list | None = None) -> str:
        """Fold the current value of every environment read into the key.

        ``os.environ["TENANT"]`` in a cached body served the first tenant's
        answer to every other tenant: the value is an input that never reached
        the key. The analyzer lists the reads whose name is written out
        (`PurityReport.environment_reads`), in the function, its helpers and
        the cached functions it calls -- a dependency's own key moves with
        the variable, but this function's stored result would not. Each is
        read again on every call, and a new value is a new entry.

        Nothing is added when there are none, so such a key is unchanged.
        *libraries* is where the installed versions may be remembered
        (`state_memo._Capture.libraries`), given when the state memo served
        this call's segment.
        """
        entries = self._environment_reads(func_name, set(), self._registry.report_for(func, func_name))
        if entries:
            component = environment_component(entries, note=lambda label, digest: ledger_note(("env", label), digest))
            state_hash = hashlib.sha256(f"{state_hash}{component}".encode("utf-8")).hexdigest()
        return self._fold_library_versions(func, func_name, state_hash, libraries)

    def _fold_library_versions(
        self, func: Callable, func_name: str, state_hash: str, libraries: list | None = None
    ) -> str:
        """Fold the installed version of each library the call reaches.

        A library is keyed by name, its code not read, so ``pip install -U``
        served the old version's results (`library_versions`). The function,
        its helpers and the cached functions it calls are asked
        (`FunctionRegistry.code_functions`), as their stored results would not
        move with a dependency's own key. Nothing is added when they reach no
        library, so such a key is unchanged.
        """
        versions = self.library_versions(func, func_name, libraries)
        if not versions:
            return state_hash
        for dist, version in versions:
            ledger_note(("installed library", dist), version)
        payload = ",".join(f"{dist}=={version}" for dist, version in versions)
        return hashlib.sha256(f"{state_hash}:libraries:{payload}".encode("utf-8")).hexdigest()

    def library_versions(self, func: Callable, func_name: str, libraries: list | None) -> list[tuple[str, str]]:
        """The installed versions *func_name*'s call reaches: served from
        *libraries* while its stamp holds (see the module doc), else worked
        out and, when *libraries* is given, remembered there."""
        if libraries is None or not ENABLED:
            return self._versions_now(func, func_name)
        stamp = _stamp()
        if libraries and libraries[0] == stamp:
            versions = libraries[1]
            STATS["reused"] += 1
            if VERIFY:
                built = self._versions_now(func, func_name)
                STATS["verified"] += 1
                if built != versions:
                    raise LibraryMemoMismatch(
                        f"library versions of {func_name}: {versions} remembered, {built} worked out again"
                    )
            return versions
        versions = self._versions_now(func, func_name)
        if _stamp() == stamp:
            libraries[:] = [stamp, versions]
        return versions

    def _versions_now(self, func: Callable, func_name: str) -> list[tuple[str, str]]:
        return library_versions(self._registry.code_functions(func, func_name), own_package(func))

    def _environment_reads(
        self, func_name: str, visited: set[str], report: PurityReport | None = None
    ) -> set[tuple[str, str]]:
        """The environment reads of *func_name* and every cached function it
        (transitively) depends on (cycle-guarded). *report* is *func_name*'s
        own, when the caller has it (`FunctionRegistry.report_for`)."""
        if func_name in visited:
            return set()
        visited.add(func_name)
        if report is None:
            report = self._registry.purity_reports.get(func_name)
        found = set(getattr(report, "environment_reads", ()) or ())
        for dep in self._registry.graph.get_dependencies(func_name):
            found |= self._environment_reads(dep, visited)
        return found
