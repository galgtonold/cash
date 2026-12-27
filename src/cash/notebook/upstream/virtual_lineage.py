"""Phase 1 of the notebook simulator: forward simulation of the cells above.

:meth:`VirtualLineage.simulate` replays the cells above the checked one into a
:class:`SimulationResult`, starting from the first cell changed since the
previous simulation (:class:`SimulationCache`). One statement's key and
lineages come from ``statement_lineage.py``, a control structure's from
``control_simulation.py``.
"""

from __future__ import annotations

import ast
import functools
import logging
import os
import re
import types
from collections import ChainMap
from collections.abc import Mapping
from typing import TYPE_CHECKING

from cash._user_attrs import attribute_or
from cash.control_markers import strip_markers

from ..._paths import resolve_file_dep_path
from ...analysis.ast_util import parse_cached, walk_tree
from ...analysis.cacheability import statement_writes_files
from ...analysis.code_analyzer import CodeAnalyzer, clean_cell_source, parse_cell_source, statement_code
from ...source_norm import exact_source_digest
from ...tracking.read_classification import stat_key
from .._protocols import ShellProtocol
from ..cache_key import statement_source_hash
from ..callee_reach import one_walk, reached_user_code
from ..control_structures import is_control_structure
from ..lineage_formula import (
    key_hidden_reads,
    statement_environment_component,
    take_rng_reads_at_last_draw,
)
from ..magic_effects import (
    is_magic_statement,
    is_rerun_magic,
    magic_base,
    magic_effects,
    magic_files,
    magic_output_lineage,
    magic_rng_advances,
    simulation_cell,
)
from ..recorded_reads import REBOUND, one_reading, outside_changes, take_known_as_read, watched_module_data
from ..run_memo import stat_keys_as_recorded, stats_this_run
from ..statement.lineage import rewritten_by_the_notebook_after
from ..tracking_state import TrackingState
from ._types import (
    IncrementalStartResult,
    InputHashes,
    SimulationCache,
    SimulationCacheEntry,
    SimulationResult,
    TraceEntry,
    statements_of,
)
from .cell_memo import (
    VERIFY_LOG_ENV,
    CellMemo,
    RecordingLineage,
    apply_written,
    differences,
    mentioned_names,
    missing,
    namespace_token,
    put_state,
    state_of,
    verify_requested,
)
from .control_simulation import ControlSimulation
from .simulated_callables import SimulatedCallables
from .statement_lineage import StatementLineage

if TYPE_CHECKING:
    pass

__all__ = ["VirtualLineage"]

logger = logging.getLogger(__name__)


def copy_edges(edges: dict[str, set[str]] | None) -> dict[str, set[str]] | None:
    """A copy of the derivation edges *edges* that changes apart from them."""
    return None if edges is None else {src: set(targets) for src, targets in edges.items()}


def loop_derived_vars(vars_mutated_by_loops: set[str], simulation_trace: list[TraceEntry]) -> set[str]:
    """*vars_mutated_by_loops* plus every variable built from one, walking the
    trace forward. These are trusted in memory rather than replaced with stale
    cached values."""
    if not vars_mutated_by_loops:
        return set()
    vars_derived = set(vars_mutated_by_loops)
    for entry in simulation_trace:
        if entry.inputs & vars_derived:
            vars_derived.update(entry.outputs)
    return vars_derived


#: ``reset_magic_deletes`` result for a reset that empties the user namespace.
RESET_ALL = re.compile("")


#: ``get_ipython().run_line_magic("name", "arg")`` on a line of its own.
_RUN_LINE_MAGIC = re.compile(
    r"""\s*get_ipython\(\)\.run_line_magic\(\s*(['"])(?P<magic>\w+)\1\s*,\s*(['"])(?P<arg>[^'"]*)\3\s*\)\s*$"""
)


def reset_magic_deletes(line: str) -> re.Pattern[str] | None:
    """Which user variables the IPython magic on *line* deletes.

    ``None`` when the line is not a reset that deletes variables, else a
    pattern the deleted names match (``RESET_ALL`` for all of them).

    - ``%reset`` with no target, or with ``-s``, empties the namespace.
    - ``%reset in|out|dhist`` flush only IPython's history caches.
    - ``%reset array`` deletes the names that hold numpy arrays, which the
      simulation cannot tell from the source. Treating it as a full wipe would
      make every other name fall back to its live lineage and hide an edit
      above, so it deletes nothing here.
    - ``%reset_selective regex`` deletes the names ``re.search`` matches.
    - ``%xdel name`` deletes *name*.

    A hand-written ``get_ipython().run_line_magic("xdel", "name")`` counts as
    the magic it runs.
    """
    call = _RUN_LINE_MAGIC.match(line)
    if call is not None:
        line = f"%{call['magic']} {call['arg']}"
    parts = line.split()
    if parts and parts[0] == "%xdel":
        names = [p for p in parts[1:] if not p.startswith("-")]
        return re.compile(rf"\A{re.escape(names[0])}\Z") if len(names) == 1 else None
    if not parts or parts[0] not in ("%reset", "%reset_selective"):
        return None
    flags = [p for p in parts[1:] if p.startswith("-")]
    args = [p for p in parts[1:] if not p.startswith("-")]
    if parts[0] == "%reset":
        soft = any(not f.startswith("--") and "s" in f for f in flags)
        return RESET_ALL if soft or not args else None
    if not args:
        return None
    try:
        return re.compile(" ".join(args))
    except re.error:
        return None


class VirtualLineage:
    """Phase 1 of NotebookSimulator: forward simulation of the cells above.

    Walks each cell's statements into a :class:`SimulationResult`, handing a
    simple statement to :class:`StatementLineage` and a control structure to
    :class:`ControlSimulation`, and keeps the per-cell snapshots
    (:class:`SimulationCache`) the next simulation starts from.
    """

    def __init__(
        self,
        shell: ShellProtocol,
        tracking_state: TrackingState,
        *,
        statements: StatementLineage,
        controls: ControlSimulation,
        callables: SimulatedCallables,
        cache: SimulationCache,
    ) -> None:
        self.shell = shell
        #: The checker's, shared with the statement processor.
        self.tracking_state = tracking_state
        #: The key and output lineages of one statement.
        self.statements = statements
        #: Control structures, each simulated as one unit.
        self.controls = controls
        #: Defs and imported callables the kernel does not hold yet.
        self.callables = callables
        #: The previous simulation's per-cell snapshots, where the next one starts.
        self.cache = cache
        #: ``TrackingState.module_generation`` the last pass 1 saw.
        self._simulated_module_generation = 0
        #: Cells a memo stood in for, since the session started.
        self.memo_hits = 0

    def record_replayed_file_deps(self, rerecorded: set[str]) -> None:
        """Add the files behind the *rerecorded* variables to the snapshots of
        the cells that produce them.

        A cell's snapshot records the files the simulation knew of. Before a
        replay -- after a restart above all -- the simulation cannot find a
        statement's cache entry (nothing is live yet to key it with), so the
        snapshot has no file dependency for a file read inside a helper; the
        replay then restores the statement, and the snapshot stays blind. A
        re-delivered file was never looked at again and the old result was
        served. With the files the restore brought back
        (``executed_file_deps``) in the snapshot, a later change of one makes
        the next simulation redo the cell, as it always did without a restart.

        Only the file list changes. Re-simulating the replayed cells instead
        exposed lineages the simulation cannot rebuild (a view-of-view's bump
        of its root base), and the replay then rebuilt the base under a view
        that still pointed at the old one.
        """
        if not rerecorded:
            return
        entries = self.cache.entries
        for at, entry in enumerate(entries):
            added: dict[str, tuple[int, int, int]] = {}
            for trace_entry in entry.trace_segment:
                for var in set(trace_entry.outputs) & rerecorded:
                    for path in self.tracking_state.executed_file_deps.get(var, ()):
                        if path in entry.cell_file_deps or path in added:
                            continue
                        resolved = resolve_file_dep_path(path)
                        if resolved is None:
                            continue
                        try:
                            added[path] = stat_key(os.stat(resolved))
                        except OSError:
                            continue
            if added:
                # A new dict, never the snapshot's own changed in place: a
                # held verdict on it is found by its identity
                # (`run_memo.stat_keys_as_recorded`).
                entries[at] = entry._replace(cell_file_deps={**entry.cell_file_deps, **added})

    def _check_cell_file_deps(
        self,
        cached_file_deps: dict[str, tuple[int, int, int]],
        idx: int,
        simulated_at: int = 0,
    ) -> bool:
        """Return True if any file dep for the cached cell at *idx* has changed.

        A file the notebook rewrote after the cell was simulated, from the
        cell or one below it, and that is still as that write left it, has
        not changed for the cell: as in a top-to-bottom run. A cell above
        run again on its own is a change: Run All would read its write.
        Taken as a change, the cell's loop re-ran alone and read the new text
        (``u = t`` took the 2 a later cell wrote where plain Python has 1).

        Compared by the whole `stat_key` (size, mtime and inode change time,
        to the nanosecond), as the runtime's quick check is: an edit that keeps
        the size and puts the mtime back (``cp -p``, ``rsync -t``) still moves
        the change time on Linux and macOS, and a link re-pointed to a
        same-size file stamped within a few milliseconds of the old one moves
        the tuple too. Whether the entry is really stale is the runtime's
        content check; a ``touch`` costs one re-check of the cell.

        One stat per file per cell run (``run_memo.stats_this_run``), and
        one key of each (``run_memo.stat_keys_this_run``): when every file is
        as recorded, which is most cells, the check is one comparison of the
        two dicts' items. Under the folder watch, a verdict that every file
        is as recorded holds across cells until a folder of them reports a
        change (``run_memo.stat_keys_as_recorded``)."""
        if stat_keys_as_recorded(cached_file_deps):
            return False
        current = stats_this_run(cached_file_deps)
        for fpath, stored in cached_file_deps.items():
            resolved, st = current[fpath]
            if resolved is None or st is None:
                return True
            now = stat_key(st)
            if now != stored and not rewritten_by_the_notebook_after(self.tracking_state, simulated_at, fpath, idx):
                logger.debug(
                    "[UPSTREAM_DEBUG] File dependency changed: %s (cached stat=%s, current=%s)",
                    resolved,
                    stored,
                    now,
                )
                return True
        return False

    def _reaches_watched_module_data(
        self,
        current_cell_idx: int,
        notebook_cells: list[str],
        required_inputs: set[str] | None,
        cell_code: str | None,
    ) -> bool | str:
        """How the cell about to run can be reached by watched module data,
        as `outside_changes` takes it: ``True`` when it reads some itself,
        `REBOUND` when a statement it derives an input from does (the cached
        trace, read backwards from *required_inputs*, as ``read_scope``
        scopes file reads), ``False`` when neither. Unknown inputs or cell:
        ``True``.

        Checking that data for changes made outside the notebook hashes all
        of it, before every cell: once ``v = helpers.score(3)`` had read a
        128 MB table, ``x = 1`` cost 350 ms, and every ``a = v + 1`` below
        the reader 250 ms for a 256 MB one. A cell no reader reaches cannot
        be told anything by it. One that derives from a reader sees the data
        rebound, which costs nothing to tell; a change made to it in place is
        left to a cell that reads it, as the cells in between answer what a
        plain kernel answers from what the reader built.
        """
        labels = watched_module_data(self.tracking_state.reads)
        if not labels:
            return False
        if required_inputs is None:
            return True
        if cell_code is None and current_cell_idx < len(notebook_cells):
            cell_code = notebook_cells[current_cell_idx]
        if cell_code is None:
            return True
        namespace = self.shell.user_ns

        def reads(code: str) -> bool:
            # A magic (``%run``, ``%aimport``) can read anything: yes.
            if "get_ipython()" in code:
                return True
            return any(label in labels for label, _value in reached_user_code(code, namespace).data)

        cell_code = cell_code.replace("\r\n", "\n")
        if parse_cached(cell_code) is None or reads(clean_cell_source(cell_code)):
            return True
        needed = set(required_inputs)
        for cached in reversed(self.cache.entries[: min(current_cell_idx, len(self.cache.entries))]):
            for entry in reversed(cached.trace_segment):
                if entry.outputs & needed:
                    if reads(entry.stmt_code):
                        return REBOUND
                    needed |= entry.inputs
        return False

    def _scan_main_cache_for_changes(
        self,
        current_cell_idx: int,
        notebook_cells: list[str],
        required_inputs: set[str] | None = None,
        cell_code: str | None = None,
    ) -> tuple[int, bool]:
        """Scan the main simulation cache to find the first changed cell.

        Returns ``(first_changed_cell, cache_had_hash_mismatch)``.
        """
        first_changed_cell = 0
        cache_had_hash_mismatch = False
        if self._outside_changed(current_cell_idx, notebook_cells, required_inputs, cell_code):
            # The environment or a module's data, read by a statement, was
            # changed outside the notebook's cells: no cell's code says so, so
            # simulate them all again, as for a changed file.
            return first_changed_cell, cache_had_hash_mismatch
        for idx in range(min(current_cell_idx, len(self.cache.entries))):
            cell_code = notebook_cells[idx].replace("\r\n", "\n")
            cell_hash = exact_source_digest(cell_code)
            cached = self.cache.entries[idx]
            if cached.cell_code_hash != cell_hash:
                cache_had_hash_mismatch = True
                logger.debug(
                    "[UPSTREAM_DEBUG] Hash mismatch in cell %d (cached=%s, current=%s). Re-simulating from here.",
                    idx,
                    cached.cell_code_hash[:12],
                    cell_hash[:12],
                )
                break
            if not self._snapshot_holds(cached, idx, cell_code):
                break
            first_changed_cell = idx + 1
        return first_changed_cell, cache_had_hash_mismatch

    def _outside_changed(
        self,
        current_cell_idx: int,
        notebook_cells: list[str],
        required_inputs: set[str] | None,
        cell_code: str | None,
    ) -> bool:
        """Whether the environment or a module's data a statement read was
        changed outside the notebook's cells (`outside_changes`). Every cell
        memo is dropped then: none of them can tell."""

        def in_notebook(code: str) -> bool:
            self.statements.set_notebook_functions(notebook_cells)
            return self.statements.in_notebook(code)

        module_data = self._reaches_watched_module_data(current_cell_idx, notebook_cells, required_inputs, cell_code)
        if outside_changes(self.tracking_state.reads, in_notebook, module_data=module_data):
            self.cache.memo.clear()
            return True
        if module_data is not True:
            # What this cell did not hash, the statements simulated below do
            # not either.
            take_known_as_read(self.tracking_state.reads)
        return False

    def _snapshot_holds(self, cached: SimulationCacheEntry, idx: int, cell_code: str) -> bool:
        """Whether the snapshot *cached* of cell *idx*, whose text is
        *cell_code* still, may be reused: what else it was simulated under
        is as it was."""
        if cached.magic_generation not in (None, self.tracking_state.magic_generation):
            # A magic has run since: what the cell's magics left changed.
            return False
        if cached.stopped_at != self._stop_index(cell_code):
            # The cell has run (or failed) since: what of it ran changed,
            # not its code.
            return False
        if cached.cell_environment != self._cell_environment(cell_code):
            # An environment variable the cell reads has another value:
            # its outputs' lineages fold it, so re-simulate from here --
            # like a changed file, not like edited code.
            return False
        cached_file_deps = cached.cell_file_deps
        if cached_file_deps and self._check_cell_file_deps(cached_file_deps, idx, cached.file_event_seq):
            # A file-dep change (or a mere mtime touch of identical content)
            # must re-simulate FROM this cell so the reader re-populates
            # ``vars_with_stale_files`` (its dedicated invalidation channel,
            # mismatch_classifier ``_handle_mismatch_prereqs``). But it must
            # NOT set ``cache_had_hash_mismatch``: that flag becomes the global
            # ``upstream_has_modifications``, which disables loop-derived TRUST
            # for EVERY loop var in the notebook — so an unrelated loop chain
            # (whose runtime folds a value-hash and whose sim folds input-
            # lineages, structurally divergent) would be spuriously marked
            # broken and re-executed. Break to re-simulate; leave the flag
            # alone so file staleness stays decoupled from code modification.
            #
            return False
        if self._share_records_changed(cached):
            # A statement of the cell linked other edges when it ran
            # since (`TrackingState.share_edge_records`): what it changed
            # through them is asked again.
            return False
        if cached.vars_with_stale_files:
            # Which names a changed file left stale is a fact of the time
            # the cell was simulated, not of its code: a repair has
            # likely re-read the file since. Kept, it marked a value
            # computed from the new file broken on every later check
            # (``forecast`` re-ran in each cell below a corrected
            # file), so re-simulate from here and ask the entries again.
            return False
        return True

    def _share_records_changed(self, cached: SimulationCacheEntry) -> bool:
        """Whether the record of the edges a statement of *cached*'s cell
        linked changed after the cell was simulated."""
        changes = self.tracking_state.share_edge_changes
        if cached.share_edge_generation > len(changes):
            return True  # the session was reset after the snapshot
        if cached.share_edge_generation == len(changes):
            return False
        return self.tracking_state.share_edges_changed_since(cached.share_edge_generation, cached.statement_hashes)

    def _text_changed_from(self, start: int, current_cell_idx: int, notebook_cells: list[str]) -> bool:
        """Whether a cell from *start* up to the running one has another
        text than its snapshot was simulated with.

        `_scan_main_cache_for_changes` reports an edited cell only when it
        is the first cell it stops at. After a restart and a rebuild, the
        first cell's snapshot is simulated again on the next check (its
        statements ran since), the scan stopped there, and a saved edit to
        a cell below it was not counted as a modification above: the value
        the old code left in memory was then taken for an unsaved edit, or
        for a loop's trusted output, and served."""
        for idx in range(start, min(current_cell_idx, len(self.cache.entries))):
            if self.cache.entries[idx].cell_code_hash != exact_source_digest(notebook_cells[idx].replace("\r\n", "\n")):
                logger.debug("[UPSTREAM_DEBUG] Hash mismatch in cell %d (below the first cell simulated again)", idx)
                return True
        return False

    def _check_lightweight_hash_cache(
        self,
        current_cell_idx: int,
        notebook_cells: list[str],
    ) -> bool:
        """Check the lightweight hash cache for changes beyond the main cache range.

        Returns True if a hash mismatch was detected.
        """
        cache_range_end = min(current_cell_idx, len(self.cache.entries)) if self.cache.entries else 0
        for idx in range(cache_range_end, current_cell_idx):
            if idx not in self.cache.cell_hashes:
                continue
            cell_code = notebook_cells[idx].replace("\r\n", "\n")
            cell_hash = exact_source_digest(cell_code)
            if self.cache.cell_hashes[idx] != cell_hash:
                logger.debug(
                    "[UPSTREAM_DEBUG] Hash mismatch in cell %d "
                    "(detected via lightweight hash cache, main cache truncated)",
                    idx,
                )
                return True
        return False

    def _restore_cached_state(self, first_changed_cell: int) -> SimulationResult:
        """The simulation state after the cached cells before *first_changed_cell*."""
        cached_entry = self.cache.entries[first_changed_cell - 1]
        sim = SimulationResult(
            virtual_lineage=dict(cached_entry.virtual_lineage),
            virtual_modules=set(cached_entry.virtual_modules),
        )
        sim.vars_left_by_failed_runs = dict(cached_entry.vars_left_by_failed_runs or {})
        sim.share_edges = copy_edges(cached_entry.share_edges)
        sim.vars_maybe_changed_by_loops = set(cached_entry.vars_maybe_changed_by_loops or ())
        trace, looped, stale = sim.trace, sim.vars_mutated_by_loops, sim.vars_with_stale_files
        for entry in self.cache.entries[:first_changed_cell]:
            trace.extend(entry.trace_segment)
            if entry.vars_mutated_by_loops:
                looped.update(entry.vars_mutated_by_loops)
            if entry.vars_with_stale_files:
                stale.update(entry.vars_with_stale_files)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[UPSTREAM_DEBUG] Incremental simulation: reusing cache for cells 0-%d, simulating from cell %d",
                first_changed_cell - 1,
                first_changed_cell,
            )
        return sim

    def find_incremental_start(
        self,
        current_cell_idx: int,
        notebook_cells: list[str],
        required_inputs: set[str] | None = None,
        cell_code: str | None = None,
    ) -> IncrementalStartResult:
        """Find the first upstream cell that changed since last simulation.

        Compares cached simulation hashes with current notebook cells and checks
        file dependency mtimes. Returns the index to start re-simulation from,
        along with restored cached state (virtual lineage, modules, trace, etc.).
        """
        sim = SimulationResult()
        first_changed_cell = 0
        had_prior_cache = bool(self.cache.entries)
        cache_had_hash_mismatch = False

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[UPSTREAM_DEBUG] simulate_upstream: current_cell_idx=%d, "
                "had_prior_cache=%s, cache_size=%d, cell_hashes_size=%d",
                current_cell_idx,
                had_prior_cache,
                len(self.cache.entries) if self.cache.entries else 0,
                len(self.cache.cell_hashes),
            )

        if self.cache.entries:
            first_changed_cell, cache_had_hash_mismatch = self._scan_main_cache_for_changes(
                current_cell_idx, notebook_cells, required_inputs, cell_code
            )
        elif self.cache.memo:
            # No snapshot to scan, but memos to reuse: the look for changes
            # made outside the notebook drops them when there was one.
            self._outside_changed(current_cell_idx, notebook_cells, required_inputs, cell_code)

        # A reloaded helper module changes what cells compute without changing
        # their text or their files, which is all that scan compares, so it
        # replayed the pre-edit simulation and a cell below the helper's caller
        # printed the pre-edit value. Re-simulate from the first cell
        # that READS the module -- see TrackingState.reloaded_names for why not
        # from the import. Like a file change, this is not flagged as an
        # upstream CODE modification, which would withdraw trust from every
        # loop in the notebook.
        state = self.tracking_state
        generation = state.module_generation
        reloaded: set[str] = set()
        if generation != self._simulated_module_generation:
            self._simulated_module_generation = generation
            reloaded = set(state.reloaded_names)
            state.reloaded_names = set()
            # What a cell's functions do may have changed with the module.
            self.cache.memo.clear()
            reader = _first_cell_reading(notebook_cells, current_cell_idx, reloaded)
            if reader is not None and reader < first_changed_cell:
                first_changed_cell = reader
                logger.debug(
                    "[UPSTREAM_DEBUG] A tracked module was reloaded; re-simulating from cell %d, its first reader.",
                    reader,
                )

        # The scan stops at the first cell it simulates again for any reason
        # (a share record, a file, what of the cell ran): an edited cell
        # below that one is an upstream modification all the same.
        if not cache_had_hash_mismatch and self._text_changed_from(
            first_changed_cell, current_cell_idx, notebook_cells
        ):
            cache_had_hash_mismatch = True

        # Check the lightweight hash cache for cells beyond the main cache range.
        if not cache_had_hash_mismatch and self.cache.cell_hashes:
            if self._check_lightweight_hash_cache(current_cell_idx, notebook_cells):
                cache_had_hash_mismatch = True

        # Restore cached state for cells before the first change, regardless of
        # what type of change was detected (code hash OR file dep staleness).
        # Without this, stale file deps would cause ALL cached state to be lost,
        # even for cells before the stale cell.
        if first_changed_cell > 0 and self.cache.entries and first_changed_cell <= len(self.cache.entries):
            sim = self._restore_cached_state(first_changed_cell)
        # The cells kept from the cache include the import, so a reloaded
        # module's name still carries its PRE-edit lineage there. A loop that
        # read it recorded its outcome against that lineage and found it
        # matching -- a regional table was adopted stale. The invalidator
        # has already given the name its new lineage; use that one. Module
        # names only: a from-imported name's lineage is cleared on purpose.
        for name in reloaded:
            live = self.tracking_state.variable_lineage.get(name)
            if live and issubclass(type(self.shell.user_ns.get(name)), types.ModuleType):
                sim.virtual_lineage[name] = live

        new_cache_entries = list(self.cache.entries[:first_changed_cell]) if self.cache.entries else []

        return IncrementalStartResult(
            first_changed_cell=first_changed_cell,
            had_prior_cache=had_prior_cache,
            cache_had_hash_mismatch=cache_had_hash_mismatch,
            new_cache_entries=new_cache_entries,
            simulation=sim,
        )

    def simulate(
        self,
        current_cell_idx: int,
        notebook_cells: list[str],
        required_inputs: set[str] | None = None,
        cell_code: str | None = None,
    ) -> SimulationResult:
        """Pass 1: simulate every cell above *current_cell_idx*, starting from
        the first one changed since the previous simulation. *required_inputs*
        and *cell_code* are the cell's (None: not known), see
        `_reaches_watched_module_data`."""
        # No code of the notebook runs while it simulates: module data read
        # by the look for outside changes and by the simulated keys is hashed
        # once, and each class a statement reaches is looked into once.
        with one_reading(), one_walk():
            start = self.find_incremental_start(current_cell_idx, notebook_cells, required_inputs, cell_code)
            sim = start.simulation
            self.simulate_cells_pass1(
                sim, start.first_changed_cell, current_cell_idx, notebook_cells, start.new_cache_entries
            )
        # True only for an EDIT to a cell the previous simulation saw: a cell
        # merely new to the cache (first run of cell 3 after cell 1) is not one.
        sim.upstream_has_modifications = start.had_prior_cache and start.cache_had_hash_mismatch
        logger.debug(
            "[UPSTREAM_DEBUG] upstream_has_modifications=%s "
            "(had_prior_cache=%s, cache_had_hash_mismatch=%s, first_changed_cell=%s)",
            sim.upstream_has_modifications,
            start.had_prior_cache,
            start.cache_had_hash_mismatch,
            start.first_changed_cell,
        )
        return sim

    def build_simulation_trace_codes(self, simulation_trace: list) -> set[str]:
        """Return the set of normalised statement codes present in *simulation_trace*.

        Includes body-level statements from control structures so that
        per-iteration cache entries (which record body statements rather than
        the whole for-loop) are matched correctly.
        """
        simulation_trace_codes: set[str] = set()
        for entry in simulation_trace:
            simulation_trace_codes.update(statement_trace_codes(entry.stmt_code))
        return simulation_trace_codes

    def _update_stale_file_deps(
        self,
        inputs: list[str],
        outputs: set[str],
        files_stale: bool,
        vars_with_stale_files: set[str],
    ) -> None:
        """Mark *outputs* as stale if the statement or any input is stale."""
        stmt_has_stale_deps = files_stale
        if not stmt_has_stale_deps:
            for inp in inputs:
                if inp in vars_with_stale_files:
                    stmt_has_stale_deps = True
                    break
        if stmt_has_stale_deps:
            vars_with_stale_files.update(outputs)

    def _simulate_magic(self, sim: SimulationResult, node: ast.stmt, stmt_code: str) -> None:
        """Give each name the magic statement *node* binds or changes the
        lineage its last run left (``StatementProcessor.record_magic``).

        From the lineages it reads here and the digest of the value it left
        when it last ran with those: when what it reads differs from that
        run, no digest is found, and the lineage differs from the live one.
        A ``%time``/``%timeit``/``%prun`` line (``is_rerun_magic``) leaves a
        trace entry, so a rebuild runs it again; any other magic is never
        rebuilt and leaves none.
        """
        virtual_lineage = sim.virtual_lineage
        live = self.tracking_state.variable_lineage
        changed, read = magic_effects(node, sim.virtual_modules.__contains__)
        # And what the runtime saw it change through a call's argument
        # (`%time train(model)`, ``MutationClassifier.note_magic_changes``).
        changed |= {
            name
            for name in self.statements.recorded_mutations(stmt_code) or ()
            if name not in sim.virtual_modules and name in read
        }
        reads = {name: virtual_lineage.get(name, live.get(name)) for name in read}
        base = magic_base(stmt_code, reads, magic_files(self.tracking_state, stmt_code))
        digests = self.tracking_state.magic_values.get(base, {})
        rerun = is_rerun_magic(node)
        for name in changed:
            lineage = magic_output_lineage(base, digests.get(name, "not run"))
            if not rerun:
                self.tracking_state.magic_lineages.add(lineage)
            virtual_lineage[name] = lineage
        virtual_lineage.update(magic_rng_advances(node, stmt_code, ChainMap(virtual_lineage, live)))
        if rerun and changed:
            # Python a rebuild runs again, as any statement: the planner
            # schedules it where what it binds or changes is needed.
            produced = {name: virtual_lineage[name] for name in changed}
            input_hashes = {name: lineage for name, lineage in reads.items() if lineage is not None}
            sim.trace.append(TraceEntry(stmt_code, set(changed), set(read), input_hashes, produced, False))

    def simulate_one_node(
        self,
        sim: SimulationResult,
        i: int,
        node: ast.AST,
        cell_stmt_occurrence_counts: dict[str, int],
        cell_file_deps: dict[str, tuple[int, int, int]],
        raw_cell: str | None = None,
    ) -> None:
        """Simulate one top-level statement of cell *i* into *sim*.

        A control structure is simulated as one unit
        (``ControlSimulation.simulate``).

        *raw_cell* is the text *node* was parsed from. The runtime keys an
        expression followed by ``;`` WITH the ``;`` (IPython's display
        suppression), which ``ast.unparse`` drops -- so ``ax.bar(...);
        ax.set_xlabel(...)`` on one line got another key and lineage here, and
        every chart drawn that way disagreed.
        """
        if sim.share_edges is None:
            sim.share_edges = copy_edges(self.tracking_state.derivation_edges)
        outer = self.statements.walk_edges
        outer_trace = self.statements.walk_trace
        self.statements.walk_edges = sim.share_edges
        self.statements.walk_trace = sim.trace
        try:
            self._simulate_one_node(sim, i, node, cell_stmt_occurrence_counts, cell_file_deps, raw_cell)
        finally:
            self.statements.walk_edges = outer
            self.statements.walk_trace = outer_trace

    def _simulate_one_node(
        self,
        sim: SimulationResult,
        i: int,
        node: ast.AST,
        cell_stmt_occurrence_counts: dict[str, int],
        cell_file_deps: dict[str, tuple[int, int, int]],
        raw_cell: str | None,
    ) -> None:
        try:
            stmt_code = statement_code(node, raw_cell)
            if is_control_structure(node):
                # Counted as the runtime counts it (`CellExecutor`): two
                # copies of ``with ...: t = next(G)`` in one cell are two
                # statements, each with its own value digests.
                occ = cell_stmt_occurrence_counts.get(stmt_code, 0)
                cell_stmt_occurrence_counts[stmt_code] = occ + 1
                cell_file_deps.update(self.controls.simulate(node, sim, occurrence_index=occ))
                return
        except (ValueError, TypeError, AttributeError) as e:
            logger.debug("[UPSTREAM] Error processing node in cell %d: %s", i, e)
            raise

        if is_magic_statement(node):
            self._simulate_magic(sim, node, stmt_code)
            return

        occ = cell_stmt_occurrence_counts.get(stmt_code, 0)
        cell_stmt_occurrence_counts[stmt_code] = occ + 1
        occurrence_index = occ  # 0-based

        virtual_lineage = sim.virtual_lineage
        virtual_modules = sim.virtual_modules
        inputs, _ = CodeAnalyzer.analyze_code_block(stmt_code)
        input_hashes: dict[str, str] = {}
        for inp in inputs:
            if inp in virtual_lineage:
                input_hashes[inp] = virtual_lineage[inp]
            elif inp in self.tracking_state.variable_lineage:
                input_hashes[inp] = self.tracking_state.variable_lineage[inp]
        callee_lineages = self.callables.callee_lineages(inputs, virtual_lineage, virtual_modules)
        hidden_reads = key_hidden_reads(stmt_code, self.tracking_state)
        take_rng_reads_at_last_draw(self.tracking_state, stmt_code, hidden_reads, virtual_lineage)
        hidden_lineages = {
            var: virtual_lineage.get(var, self.tracking_state.variable_lineage.get(var)) for var in hidden_reads
        }
        if callee_lineages or hidden_lineages:
            input_hashes = InputHashes(input_hashes, callee_lineages, hidden_lineages)

        outputs, lookup_time, files_stale, stmt_file_deps, taken_as_changed = self.statements.apply(
            stmt_code,
            virtual_lineage,
            virtual_modules,
            occurrence_index=occurrence_index,
        )

        if stmt_file_deps:
            cell_file_deps.update(stmt_file_deps)

        self._update_stale_file_deps(inputs, outputs, files_stale, sim.vars_with_stale_files)

        if outputs:
            # A statement that sets state on a local module changes it in
            # place, so it reads it, as `items.append(x)` reads `items`, even
            # where its text does not name it (`set_k(5)` imported from it):
            # a rebuild runs the import before it.
            inputs = set(inputs) | (outputs & self.statements.module_state_outputs(stmt_code))
            # So does one that draws on pyplot's current figure and axes.
            inputs |= outputs & self.statements.pyplot_draw_outputs(stmt_code, parse_cached(stmt_code))

        if outputs:
            produced_lineages = {out: virtual_lineage[out] for out in outputs if out in virtual_lineage}
            sim.trace.append(
                TraceEntry(
                    stmt_code,
                    outputs,
                    inputs,
                    input_hashes,
                    produced_lineages,
                    files_stale,
                    taken_as_changed=taken_as_changed,
                )
            )
            if lookup_time > 0:
                sim.stmt_lookup_times[stmt_code] = lookup_time
        else:
            # No-output statements normally stay out of the trace, but a bare
            # file-writing expression (``df.to_csv(p)``) IS upstream state a
            # reader depends on: without a trace entry the planner can never
            # schedule an edited/stale writer. Empty outputs keep
            # the backward scan indifferent to the entry.
            #
            # Same for a bare CALL (``tot.plot(ax=axes[0])``): it may draw on an
            # object it was handed, which only the carrier-history pass can see
            # (``carrier_fills.fills_carrier``). The runtime's recorded mutation verdict
            # usually gives it an output, but that record dies with the
            # kernel, so after a restart the call vanished from the trace and
            # a figure was rebuilt without it.
            #
            # And for a statement a run of which changed the process (the
            # environment, the working directory, a registry): a restart's
            # rebuild runs it again before the cell
            # (``ReexecutionPlanner.unrun_process_writers``), which looks
            # for it here. ``getcontext().prec = 6`` and ``del
            # os.environ['K']`` bind no name and are no call.
            if (
                statement_writes_files(stmt_code)
                or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call))
                or self._changed_the_process(stmt_code)
            ):
                sim.trace.append(TraceEntry(stmt_code, outputs, inputs, input_hashes, {}, files_stale))

    def _changed_the_process(self, stmt_code: str) -> bool:
        """Whether a run of *stmt_code* changed the process, in this kernel
        or on record from an earlier one."""
        if self.tracking_state.process_state_writers.get(statement_source_hash(stmt_code)):
            return True
        record = self.statements.effects_record(stmt_code)
        return record is not None and bool(record.process)

    def simulate_one_cell(
        self,
        sim: SimulationResult,
        i: int,
        cell_code: str,
        new_cache_entries: list[SimulationCacheEntry] | None = None,
    ) -> None:
        """Simulate cell *i* into *sim*, and append its snapshot to
        *new_cache_entries* when given."""
        if new_cache_entries is None:
            new_cache_entries = []
        cell_hash = exact_source_digest(cell_code)
        stopped_at = self.tracking_state.failed_cells.get(cell_hash)
        simulation_trace = sim.trace
        virtual_lineage = sim.virtual_lineage
        virtual_modules = sim.virtual_modules
        trace_start = len(simulation_trace)
        cell_file_deps: dict = {}

        # Model the ``%reset`` and ``%xdel`` magics BEFORE the strip_magics empty-cell
        # short-circuit below (a reset cell strips to empty). Like ``del`` they
        # clear ``user_ns`` but not ``variable_lineage``; position-scoping (the
        # simulator only replays cells 0..current) means a reset ABOVE the
        # target drops the names it deletes from the virtual state, so the
        # liveness gate does not resurrect them as phantom restores, while a
        # reset BELOW is never simulated.
        for line in cell_code.split("\n"):
            dropped = reset_magic_deletes(line)
            if dropped is None:
                continue
            if dropped is RESET_ALL:
                virtual_lineage.clear()
                virtual_modules.clear()
                continue
            for name in [n for n in virtual_lineage if dropped.search(n)]:
                del virtual_lineage[name]
            virtual_modules.difference_update({m for m in virtual_modules if dropped.search(m)})

        # A cell holding magics is read as the runtime runs it, magic lines
        # included (``simulation_cell``): what they bind is theirs.
        ipython = simulation_cell(cell_code)
        magic_generation = self.tracking_state.magic_generation if ipython is not None else None
        try:
            clean_cell_code = clean_cell_source(cell_code)
            if ipython is None and not clean_cell_code.strip():
                new_cache_entries.append(
                    SimulationCacheEntry(
                        cell_code_hash=cell_hash,
                        virtual_lineage=_plain(virtual_lineage),
                        virtual_modules=set(virtual_modules),
                        trace_segment=[],
                        vars_mutated_by_loops=set(),
                        vars_with_stale_files=set(),
                        cell_file_deps={},
                        vars_left_by_failed_runs=dict(sim.vars_left_by_failed_runs),
                        share_edges=copy_edges(sim.share_edges),
                        share_edge_generation=len(self.tracking_state.share_edge_changes),
                    )
                )
                return

            if ipython is not None:
                clean_cell_code, tree = ipython
            else:
                tree = parse_cell_source(cell_code)
            if tree is None:
                ast.parse(clean_cell_code)  # will raise SyntaxError

            cell_stmt_occurrence_counts: dict = {}

            for index, node in enumerate(tree.body):
                # The statement this cell's last run raised at, and every one
                # after it, never ran: the kernel holds what came before.
                if index == stopped_at:
                    self._hold_what_a_failed_run_left(sim, i, cell_hash)
                    break
                # A top-level ``raise`` unconditionally aborts the cell — every
                # statement after it is dead code that never runs in a real
                # from-start execution. Stop here so the simulation does not
                # register a post-raise assignment (``z = 1; raise; z = 2``) as
                # the variable's producer and later reconstruct that dead value
                # .
                if isinstance(node, ast.Raise):
                    break
                before = len(simulation_trace)
                self.simulate_one_node(
                    sim, i, node, cell_stmt_occurrence_counts, cell_file_deps, raw_cell=clean_cell_code
                )
                if sim.vars_left_by_failed_runs:
                    _carry_what_a_failed_run_left(sim.vars_left_by_failed_runs, simulation_trace[before:])

        except SyntaxError:
            # a single unparseable upstream cell (a half-written cell
            # the user has SAVED but not run) must NOT abort the whole
            # simulation and silently disable caching for every cell below it —
            # a notebook with one mid-edit cell is the normal state of the
            # workflow cash exists to speed up. An unparseable cell cannot have
            # executed, so it contributes no runtime state: treat it as a no-op
            # (carry the virtual state through unchanged, empty trace) by
            # falling through to the cache-entry append below, so cells that do
            # NOT depend on it keep their lineage and their cache. A cell that
            # DID depend on it then follows an ordinary lineage mismatch and
            # recomputes from the current (last-valid) memory — never a wrong
            # cache hit, because the broken cell never ran to change that
            # memory. The visible ``CashUpstreamSyntaxWarning`` naming the
            # offending cell is emitted by
            # ``NotebookVetter._warn_broken_upstream_cells``; here we only keep
            # the simulation alive. Non-syntax errors still propagate below —
            # they signal a real bug, not a user typo. (Was: re-raise, which
            # poisoned every downstream cell silently.)
            logger.debug(
                "[UPSTREAM] Syntax error in cell %d; skipping it and continuing "
                "simulation so unrelated downstream cells keep caching.",
                i,
            )
        except (KeyError, TypeError, ValueError, OSError, AttributeError) as e:
            logger.debug("[UPSTREAM] Error simulating cell %d: %s", i, e)
            raise

        for entry in simulation_trace[trace_start:]:
            entry.cell = i
        cell_trace_segment = simulation_trace[trace_start:]
        new_cache_entries.append(
            SimulationCacheEntry(
                cell_code_hash=cell_hash,
                virtual_lineage=_plain(virtual_lineage),
                virtual_modules=set(virtual_modules),
                trace_segment=cell_trace_segment,
                vars_mutated_by_loops=set(sim.vars_mutated_by_loops),
                vars_with_stale_files=set(sim.vars_with_stale_files),
                cell_file_deps=dict(cell_file_deps),
                cell_environment=self._cell_environment(cell_code),
                stopped_at=stopped_at,
                magic_generation=magic_generation,
                vars_left_by_failed_runs=dict(sim.vars_left_by_failed_runs),
                share_edges=copy_edges(sim.share_edges),
                share_edge_generation=len(self.tracking_state.share_edge_changes),
                statement_hashes=frozenset(statement_source_hash(entry.stmt_code) for entry in cell_trace_segment),
                vars_maybe_changed_by_loops=set(sim.vars_maybe_changed_by_loops),
                file_event_seq=self.tracking_state.file_event_seq,
            )
        )

    # --- Cell memos (``cell_memo``) ---

    def _memo_generations(self) -> tuple:
        """What every memo must have been made under: the module and magic
        generations."""
        state = self.tracking_state
        return (state.module_generation, state.magic_generation)

    def forget_cells_running(self, cell_code: str, cell_idx: int | None = None) -> None:
        """Drop the memo of each cell sharing a statement with *cell_code*,
        which is about to run, and of cell *cell_idx*: what the runtime
        records of a statement when it runs is what simulating it reads."""
        memo = self.cache.memo
        if not memo:
            return
        if cell_idx is not None:
            memo.pop(cell_idx, None)
        running = statements_of(cell_code.replace("\r\n", "\n"))
        if not running and cell_code.strip():
            memo.clear()  # unreadable: it may run any of them
            return
        for idx in [idx for idx, cell in memo.items() if not cell.statements.isdisjoint(running)]:
            del memo[idx]

    def forget_memos(self) -> None:
        """Drop every cell memo."""
        self.cache.memo.clear()

    def _reuse_memo(
        self,
        sim: SimulationResult,
        recording: RecordingLineage,
        i: int,
        cell_code: str,
        new_cache_entries: list[SimulationCacheEntry],
        generations: tuple,
    ) -> bool:
        """Apply cell *i*'s memo to *sim* when it still holds; whether it did."""
        memo = self.cache.memo.get(i)
        if memo is None:
            return False
        cached = memo.entry
        if (
            memo.generations != generations
            or cached.cell_code_hash != exact_source_digest(cell_code)
            or _functions_of(memo.names, self.statements.notebook_functions) != memo.functions
            or not self._snapshot_holds(cached, i, cell_code)
            or state_of(sim, memo.names) != memo.before
            or (memo.empty is not None and memo.empty != (not dict.__len__(recording)))
        ):
            return False
        live = self.tracking_state.variable_lineage
        user_ns = self.shell.user_ns
        absent = missing()
        for name, (virtual, held, token) in memo.reads.items():
            if (
                dict.get(recording, name, absent) != virtual
                or live.get(name, absent) != held
                or namespace_token(user_ns.get(name, absent)) != token
            ):
                return False
        for name, (held, token) in memo.watched.items():
            if live.get(name, absent) != held or namespace_token(user_ns.get(name, absent)) != token:
                return False
        reference = _copy_simulation(sim) if verify_requested() else None
        if reference is not None:
            # The cell simulated from the same state must agree with the memo.
            reference_entries: list[SimulationCacheEntry] = []
            self.simulate_one_cell(reference, i, cell_code, reference_entries)
        apply_written(recording, memo.written)
        put_state(sim, memo.before, memo.after)
        sim.stmt_lookup_times.update(memo.lookup_times)
        sim.trace.extend(memo.trace)
        # The snapshot holds the state after the cell, all of it, as a
        # simulation of the cell leaves it: the memo compared only the
        # modules the cell names (`state_of`), so the modules kept with it
        # may lack an import added above since (``import collections``),
        # and a later check starting after this cell began without it.
        new_cache_entries.append(
            cached._replace(
                virtual_lineage=recording.plain(),
                virtual_modules=set(sim.virtual_modules),
                cell_file_deps=dict(cached.cell_file_deps),
            )
        )
        self.memo_hits += 1
        if reference is not None:
            _report_differences(differences(sim, reference, new_cache_entries[-1:], reference_entries), i)
        return True

    def _simulate_and_memo(
        self,
        sim: SimulationResult,
        recording: RecordingLineage,
        i: int,
        cell_code: str,
        new_cache_entries: list[SimulationCacheEntry],
        generations: tuple,
    ) -> None:
        """Simulate cell *i* into *sim*, and keep what it read and did as its memo."""
        memo = self.cache.memo
        memo.pop(i, None)
        if simulation_cell(cell_code) is not None:
            # What a magic left is read from the kernel, not from the
            # state: simulated every time.
            self.simulate_one_cell(sim, i, cell_code, new_cache_entries)
            return
        names = mentioned_names(cell_code, self.statements.notebook_functions)
        before = state_of(sim, names)
        lookup_times = dict(sim.stmt_lookup_times)
        trace_start = len(sim.trace)
        entries_before = len(new_cache_entries)
        recording.start()
        try:
            self.simulate_one_cell(sim, i, cell_code, new_cache_entries)
        finally:
            recording.stop()
        if recording.whole or len(new_cache_entries) != entries_before + 1:
            return
        absent = missing()
        live = self.tracking_state.variable_lineage
        user_ns = self.shell.user_ns
        trace = sim.trace[trace_start:]
        reads = {
            name: (virtual, live.get(name, absent), namespace_token(user_ns.get(name, absent)))
            for name, virtual in recording.reads.items()
        }
        others = set(recording.written)
        for entry in trace:
            others |= entry.inputs | entry.outputs
        if self._stop_index(cell_code) is not None:
            # Which names a failed run left is read from the kernel
            # (``_hold_what_a_failed_run_left``): whether each is bound,
            # and with what lineage.
            others |= self.tracking_state.failed_cell_names.get(exact_source_digest(cell_code), frozenset())
        for name in reads.keys() | others:
            virtual = reads[name][0] if name in reads else dict.get(recording, name, absent)
            if (
                virtual is absent
                and (name in reads or name not in recording.written)
                and live.get(name, absent) is absent
                and name in user_ns
            ):
                # No lineage anywhere: its lineage is a digest of what it
                # holds now (``LineageStore.resolve``), which changes with
                # nothing a memo compares (``Out``, a name bound untracked).
                return
        memo[i] = CellMemo(
            entry=new_cache_entries[-1],
            reads=reads,
            empty=recording.empty,
            watched={
                name: (live.get(name, absent), namespace_token(user_ns.get(name, absent)))
                for name in others - reads.keys()
            },
            names=names,
            functions=_functions_of(names, self.statements.notebook_functions),
            before=before,
            after=state_of(sim, names),
            written={name: dict.get(recording, name, absent) for name in recording.written},
            lookup_times={
                stmt: seconds for stmt, seconds in sim.stmt_lookup_times.items() if lookup_times.get(stmt) != seconds
            },
            trace=trace,
            generations=generations,
            statements=statements_of(cell_code),
        )

    def _hold_what_a_failed_run_left(self, sim: SimulationResult, i: int, cell_hash: str) -> None:
        """Mark the names cell *i*'s failed run left changed, and has not
        bound since, as left by it (``SimulationResult.vars_left_by_failed_runs``)."""
        recorded = self.tracking_state.variable_lineage
        for name in self.tracking_state.failed_cell_names.get(cell_hash, ()):
            if name in self.shell.user_ns and name not in recorded:
                sim.vars_left_by_failed_runs[name] = i

    def _stop_index(self, cell_code: str) -> int | None:
        """Where the simulation of *cell_code* stops (``TrackingState.failed_cells``)."""
        return self.tracking_state.failed_cells.get(exact_source_digest(cell_code))

    def _cell_environment(self, cell_code: str) -> str:
        """What the environment reads written in *cell_code* return now
        (``statement_environment_component``), for telling a cell simulated
        under another value from one that may be reused."""
        return statement_environment_component(clean_cell_source(cell_code), self.shell.user_ns)

    def simulate_cells_pass1(
        self,
        sim: SimulationResult,
        first_changed_cell: int,
        current_cell_idx: int,
        notebook_cells: list[str],
        new_cache_entries: list[SimulationCacheEntry],
    ) -> None:
        """Run pass-1 simulation for cells *first_changed_cell*..*current_cell_idx* and update caches.

        A cell whose memo still holds is not simulated again (``cell_memo``).
        """
        # Source of every top-level function across all cells, so
        # ``_mutation_receivers`` can decide which bare ``proc(d)`` calls mutate
        # their argument (headless: inspect.getsource has no linecache entry).
        self.statements.set_notebook_functions(notebook_cells)
        generations = self._memo_generations()
        recording = RecordingLineage(sim.virtual_lineage)
        sim.virtual_lineage = recording
        try:
            for i in range(first_changed_cell, current_cell_idx):
                cell_code = notebook_cells[i].replace("\r\n", "\n")
                if not self._reuse_memo(sim, recording, i, cell_code, new_cache_entries, generations):
                    self._simulate_and_memo(sim, recording, i, cell_code, new_cache_entries, generations)
        finally:
            recording.stop()
            sim.virtual_lineage = recording.plain()

        # Update simulation cache for future incremental simulation.
        # NOTE: We only store entries for cells 0..(current_cell_idx-1).
        # Entries beyond that are discarded to avoid stale lineage data.
        # For hash change detection across intermediate cell runs, we use
        # cache.cell_hashes (a separate lightweight structure).
        self.cache.entries = new_cache_entries

        # This persists across intermediate cell runs so that a later cell can
        # detect code changes in cells that were truncated from the main cache.
        for idx, entry in enumerate(new_cache_entries):
            self.cache.cell_hashes[idx] = entry.cell_code_hash

        # Also record the CURRENT cell's hash so that a later cell (e.g., cell 3
        # running after cell 2 in a run_all()) sees the up-to-date hash and
        # doesn't falsely detect a modification from a stale hash left over
        # from a previous run_all().
        if current_cell_idx < len(notebook_cells):
            current_cell_code = notebook_cells[current_cell_idx].replace("\r\n", "\n")
            self.cache.cell_hashes[current_cell_idx] = exact_source_digest(current_cell_code)

    @staticmethod
    def _iter_body_nodes(node: ast.AST):
        """Yield all body statements of a control structure (recursively)."""
        for attr in ("body", "orelse", "finalbody"):
            for child in attribute_or(node, attr, []) or []:
                yield child
                if is_control_structure(child):
                    yield from VirtualLineage._iter_body_nodes(child)
        # ast.Try handlers
        for handler in attribute_or(node, "handlers", []) or []:
            for child in handler.body:
                yield child
                if is_control_structure(child):
                    yield from VirtualLineage._iter_body_nodes(child)


@functools.lru_cache(maxsize=8192)
def statement_trace_codes(stmt_code: str) -> tuple[str, ...]:
    """The normalised codes one trace statement stands for: itself, and the
    body statements of a control structure. The text decides them, and every
    cell asks for every statement above it: parsing and unparsing them again
    was 0.25 s of the last 20 cells of a 400-cell notebook."""
    normalized = strip_markers(stmt_code).strip()
    codes = [normalized]
    try:
        tree = parse_cached(normalized)
        if tree and len(tree.body) == 1 and is_control_structure(tree.body[0]):
            for body_node in VirtualLineage._iter_body_nodes(tree.body[0]):
                try:
                    codes.append(ast.unparse(body_node).strip())
                except (ValueError, TypeError):
                    logger.debug("[UPSTREAM] Failed to unparse body node in simulation trace")
    except (SyntaxError, ValueError):
        logger.debug("[UPSTREAM] Failed to parse control structure for simulation trace codes")
    return tuple(codes)


def _first_cell_reading(notebook_cells: list[str], limit: int, names: set[str]) -> int | None:
    """Index of the first cell before *limit* that loads any of *names*, or
    binds one by a ``from ... import``.

    The binding cell too: kept from the cache, it carried the name's
    pre-reload lineage into every reader below, while a fresh kernel's import
    gives it the reloaded file's. A helper whose function reads the whole
    module (a clock read) was keyed apart in the session from the next
    morning, and nothing it built restored. Replaying
    the import is safe since imports are never restored (b4f2539).
    """
    if not names:
        return None
    for idx in range(min(limit, len(notebook_cells))):
        try:
            tree = parse_cell_source(notebook_cells[idx])
        except (ValueError, TypeError):
            tree = None
        if tree is None:
            return idx  # cannot tell: assume it reads them
        for node in walk_tree(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in names:
                return idx
            if isinstance(node, ast.ImportFrom) and any((alias.asname or alias.name) in names for alias in node.names):
                return idx
    return None


def _carry_what_a_failed_run_left(left: dict[str, int], entries: list) -> None:
    """What *entries* build from a name a failed run left is left by it too,
    and so is a left name they change in place; a name they bind anew from
    anything else is not any more."""
    for entry in entries:
        sources = [left[name] for name in entry.inputs if name in left]
        rebound = _rebound_names(entry.stmt_code) if not sources else set()
        for name in entry.outputs:
            if sources:
                left[name] = min(sources)
            elif name in left and name in rebound:
                del left[name]


def _rebound_names(stmt_code: str) -> set[str]:
    """The names *stmt_code* binds as a whole (``x = ...``, ``import x``,
    ``def x``), not ones it changes in place (``x[0] = ...``, ``x += ...``)."""
    try:
        tree = ast.parse(stmt_code)
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for sub in walk_tree(target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        names.add(sub.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
    return names


def _functions_of(names: frozenset[str], functions: Mapping[str, str]) -> dict[str, str]:
    """The source of each notebook function among *names*."""
    return {name: functions[name] for name in names if name in functions}


def _plain(virtual_lineage: dict[str, str]) -> dict[str, str]:
    """A plain copy of *virtual_lineage*, not noted as a read of all of it."""
    if isinstance(virtual_lineage, RecordingLineage):
        return virtual_lineage.plain()
    return dict(virtual_lineage)


def _copy_simulation(sim: SimulationResult) -> SimulationResult:
    """A copy of *sim* that changes apart from it, for a verify run."""
    copied = SimulationResult(
        virtual_lineage=_plain(sim.virtual_lineage),
        virtual_modules=set(sim.virtual_modules),
        trace=list(sim.trace),
        vars_mutated_by_loops=set(sim.vars_mutated_by_loops),
        vars_with_stale_files=set(sim.vars_with_stale_files),
        vars_maybe_changed_by_loops=set(sim.vars_maybe_changed_by_loops),
        loop_target_vars=set(sim.loop_target_vars),
        stmt_lookup_times=dict(sim.stmt_lookup_times),
        share_edges=copy_edges(sim.share_edges),
        vars_left_by_failed_runs=dict(sim.vars_left_by_failed_runs),
    )
    return copied


#: Each difference a verify run found, for the tests to fail on.
VERIFY_FAILURES: list[str] = []


def _report_differences(found: list[str], current_cell_idx: int) -> None:
    """Fail loudly when a simulation reusing memos differed from one that did not."""
    if not found:
        return
    message = f"cell {current_cell_idx}'s memo differs from simulating it: " + "; ".join(found)
    VERIFY_FAILURES.append(message)
    logger.error("[UPSTREAM] %s", message)
    log = os.environ.get(VERIFY_LOG_ENV)
    if log:
        try:
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(message + "\n")
        except OSError:
            pass
    raise AssertionError(message)
