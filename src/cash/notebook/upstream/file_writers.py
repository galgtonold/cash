"""Upstream statements that write files, and whether what they wrote is current.

A file write binds no variable, so the backward scan never schedules a writer.
:class:`FileWriterScheduler` finds the writers whose output is out of date --
edited or never run this session, or fed by something the plan re-runs -- and
schedules them for the files the checked cell depends on.
"""

from __future__ import annotations

import ast
import collections
import functools
import logging
import os
import stat
import textwrap
import types
from typing import TYPE_CHECKING

from cash._user_attrs import attribute_or, has_attribute, instance_of

from ..._memo import NOTEBOOK_STATEMENTS, STATEMENTS
from ..._paths import resolve_file_dep_path
from ...analysis.ast_util import called_names, parse_cached, walk_tree
from ...analysis.cacheability import statement_writes_files
from ...analysis.file_effects import (
    REPEATABILITY_ACCUMULATING,
    REPEATABILITY_REPLACING,
    statement_only_deletes_files,
    statement_write_repeatability,
)
from ...analysis.namespace_effects import (
    resolve_literal_path,
    statement_calls_user_writer,
    statement_handed_callables,
    statement_read_paths,
    statement_removed_paths,
    statement_written_paths,
)
from ...tracking.file_dep_snapshot import LISTING_MIN_FILES, snapshot_is_fresh
from ...tracking.tracker_context import untracked
from .._trace import is_tracing, trace_event
from ..cache_key import called_function_globals, write_provenance_key
from ..cache_status import CacheStatus
from ..carrier_history import carrier_history_fingerprint
from ..consumables import is_write_stream
from ..run_memo import HeldPaths, stats_this_run
from ._types import key_lineages, latest_producer

if TYPE_CHECKING:
    from collections.abc import Callable

    from .._protocols import ShellProtocol
    from ..tracking_state import TrackingState
    from .cache_probe import CacheProbe

__all__ = ["FileWriterScheduler", "LazyReadPaths"]

#: Fewer files read than this are resolved each time: holding them costs more.
_HOLD_MIN_SOURCES = 256

logger = logging.getLogger(__name__)


def _literal_path_bindings(simulation_trace: list | None) -> dict[str, str]:
    """``{name: path}`` for names the notebook binds to one literal path.

    ``OUT = Path('report')``, ``EXPORTS = BASE / 'exports'``: what a writer's
    ``OUT / 'chart.png'`` means when the kernel does not hold ``OUT`` yet.
    A name bound more than once, or by anything else, is left out. A
    statement that only changes a name in place does not bind it: a path is
    a string or a ``pathlib`` path, which nothing changes in place, and
    ``for old in OUT.glob('*.png'): old.unlink()`` lists ``OUT`` among what
    it changes when the simulation cannot see that ``OUT`` holds a path.
    """

    bound: dict[str, str | None] = {}
    known: dict[str, str] = {}
    for entry in simulation_trace or ():
        if not entry.outputs:
            continue
        names, value_node = _entry_binding(entry.stmt_code, frozenset(entry.outputs))
        value = resolve_literal_path(value_node, known) if value_node is not None else None
        for name in names:
            new = value if name not in bound or bound[name] == value else None
            bound[name] = new
            if new is None:
                known.pop(name, None)
            else:
                known[name] = new
    return known


@functools.lru_cache(maxsize=NOTEBOOK_STATEMENTS)
def _entry_binding(code: str, outputs: frozenset[str]) -> tuple[frozenset[str], ast.expr | None]:
    """What one trace entry tells :func:`_literal_path_bindings`: the names
    of *outputs* it binds (not only changes in place), and the value of its
    assignment when it is one ``name = value``.

    Memoised by the text: asked of every statement above the cell, once per
    file writer, on every cell -- a parse and a walk each time cost a
    Run All of 170 cells tens of seconds.
    """
    try:
        node = ast.parse(code).body
    except (SyntaxError, ValueError, TypeError):
        node = []
    names = frozenset(outputs - _changed_in_place_only(node, outputs)) if node else outputs
    value = None
    if (
        len(node) == 1
        and isinstance(node[0], ast.Assign)
        and len(node[0].targets) == 1
        and isinstance(node[0].targets[0], ast.Name)
    ):
        value = node[0].value
    return names, value


def _plain_entry_names(directory: str) -> set[str] | None:
    """The normcased names of *directory*'s entries that are neither a
    symbolic link nor a junction, from one listing; None when it cannot be
    listed. Listed untracked: the listing is cash's, not the user's."""
    plain: set[str] = set()
    try:
        with untracked(), os.scandir(directory or ".") as entries:
            for entry in entries:
                is_junction = attribute_or(entry, "is_junction", None)
                if entry.is_symlink() or (is_junction is not None and is_junction()):
                    continue
                plain.add(os.path.normcase(entry.name))
    except OSError:
        return None
    return plain


def any_resolves_to(paths, targets: set[str]) -> bool:
    """True when ``os.path.realpath`` of one of *paths* is in *targets*, a
    set of resolved paths.

    The same answer as resolving every path, without resolving most of
    them. A path whose last part is an entry of its folder and not a link
    resolves to its folder's resolution joined with that entry's name, so
    when no target has that name, it is none of them. A crowded folder is
    listed once to tell which entries are links; a path with a target's
    name, a link, an entry the listing does not hold (a short name, a
    missing file) or a folder of few paths is resolved as before.

    Resolving is a walk of every part of a path: 24,000 documents a loop
    read cost 276,000 ``lstat`` calls before each cell that read the frame
    built from them, and on Windows, where resolving opens each file, 13 s
    a cell.
    """
    names = {os.path.normcase(os.path.basename(t)) for t in targets}
    exact: list[str] = []
    by_dir: dict[str, list[tuple[str, str]]] = {}
    for p in paths:
        directory, name = os.path.split(p)
        key = os.path.normcase(name)
        if name in ("", ".", "..") or key in names:
            exact.append(p)
        else:
            by_dir.setdefault(directory, []).append((p, key))
    for directory, group in by_dir.items():
        plain = _plain_entry_names(directory) if len(group) >= LISTING_MIN_FILES else None
        if plain is None:
            exact.extend(p for p, _key in group)
        else:
            exact.extend(p for p, key in group if key not in plain)
    return any(os.path.realpath(p) in targets for p in exact)


#: What can bind a name without an assignment to it.
_BINDS_OTHERWISE = (
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Global,
    ast.Nonlocal,
    ast.Match,
)


def _changed_in_place_only(body: list[ast.stmt], outputs) -> set[str]:
    """The names of *outputs* that *body* never binds: no assignment,
    loop target, ``with ... as`` or ``del`` names them, and nothing else
    in it can bind a name (an import, a ``def``, a ``global``, ``exec``,
    ``globals()``)."""
    stored: set[str] = set()
    for stmt in body:
        for sub in walk_tree(stmt):
            if isinstance(sub, _BINDS_OTHERWISE):
                return set()
            if isinstance(sub, ast.Name):
                if not isinstance(sub.ctx, ast.Load):
                    stored.add(sub.id)
                elif sub.id in {"exec", "eval", "globals", "vars", "setattr", "locals"}:
                    return set()
    return set(outputs) - stored


@functools.lru_cache(maxsize=STATEMENTS)
def _only_defines(code: str) -> bool:
    """True when *code* only defines functions or classes."""
    try:
        body = ast.parse(textwrap.dedent(code)).body
    except (SyntaxError, ValueError, TypeError):
        return False
    return bool(body) and all(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for node in body)


@functools.lru_cache(maxsize=NOTEBOOK_STATEMENTS)
def _writer_by_text(code: str) -> bool | None:
    """Whether *code* writes files, as far as its text alone tells: None when
    it calls something, which may be a user function that writes. Memoised
    by the text: asked of every statement above the cell on every cell run."""
    if _only_defines(code):
        # ``def save_page(...)`` writes nothing when it runs; its callers do,
        # and they are writers above. Taken for one, it had no provenance to
        # vouch for it after a restart, was re-fired, and pulled every write
        # of its cell along.
        return False
    if statement_writes_files(code):
        return True
    if "(" not in code:
        # Calls nothing: no user function, defined or not, can write for
        # it. Most statements of a notebook (``x2 = x1 + 1``); asked of
        # each one above the cell, on every cell.
        return False
    return None


class LazyReadPaths:
    """The files the cell's reconstruction reads and whether that is all of
    them (``ReadScope.relevant_read_paths``), worked out when a writer first
    needs them and then kept for the rest of the check. Passed where the
    paths are, as ``relevant_read_paths``."""

    __slots__ = ("_find", "_found")

    def __init__(self, find: Callable[[], tuple[set[str], bool]]) -> None:
        self._find = find
        self._found: tuple[set[str], bool] | None = None

    def resolve(self) -> tuple[set[str], bool]:
        if self._found is None:
            self._found = self._find()
        return self._found


class FileWriterScheduler:
    """Schedules the upstream file writers whose output is out of date."""

    def __init__(self, shell: ShellProtocol, tracking_state: TrackingState, probe: CacheProbe) -> None:
        self.shell = shell
        self.tracking_state = tracking_state
        self.probe = probe
        #: ``(read paths, their count, index)`` -- see ``_read_path_index``.
        self._read_index: tuple[set[str], int, tuple[set[str], list[str], list[str]]] | None = None
        #: ``(working directory, {read path: (where it is, its forms, its
        #: place)})`` -- see ``_read_path_index``.
        self._read_forms: tuple[str, dict[str, tuple[str, tuple[str, ...], str, bool]]] = ("", {})
        #: The index across runs, while the folder watch vouches for the
        #: paths it was built from -- see ``_held_read_index``.
        self._held_reads = HeldPaths(kept=2)
        #: Whether writers' files are among what their inputs were read
        #: from, across runs -- see ``_held_resolves_to``.
        self._held_sources = HeldPaths(kept=4)
        #: ``(trace, its length, defs)`` -- see ``_trace_defs``. Holds the
        #: trace itself, so an identity match cannot be a reused id.
        self._trace_defs_memo: tuple[list, int, dict] | None = None
        #: ``(trace, its length, bindings)`` -- see ``_path_bindings``.
        self._path_bindings_memo: tuple[list | None, int, dict[str, str]] | None = None

    def _user_ns(self) -> dict:
        return self.shell.user_ns

    def schedule(
        self,
        stmts_to_run_indices: list[int],
        simulation_trace: list,
        restored_statements_info: list[dict],
        broken_vars: set[str] | None = None,
        virtual_lineage: dict | None = None,
        relevant_read_paths: set[str] | None = None,
        relevant_read_paths_known: bool = True,
        stale_exports: list | None = None,
        cell_code: str | None = None,
    ) -> tuple[list[int], list[dict]]:
        """Schedule upstream file-WRITING statements whose effect is stale.

        File writes have no variable edge, so the backward scan never
        schedules them: editing a writer cell and re-running only the reader
        served the stale pre-edit file; and when a writer cell's
        sibling statements DID re-run, the side-effect-only write statement
        was still skipped and the reader's freshness stayed decided against
        the pre-run file state.

        A writer statement is scheduled when

        * its code was never executed in this session (edited or new — the
          runtime records every executed file-writing statement's code in
          ``executed_write_stmt_codes``), or
        * any of its inputs is produced by an already-scheduled statement
          (its payload changed).

        Restored statements positioned after the first scheduled writer whose
        variables carry file dependencies are PROMOTED to re-execution: their
        plan-time restore was validated against the pre-write file state, and
        re-executing them in trace order (after the writer) overwrites the
        stale restore with a fresh read.

        A writer that is not scheduled but whose file is out of date anyway
        is added to *stale_exports* (see :meth:`find_stale_file_writer_indices`).

        *cell_code* is the cell about to run: a file it reads and then writes
        itself is put back as the cells above leave it
        (:meth:`_writers_overwritten_below_a_reread`).
        """
        scheduled = set(stmts_to_run_indices)
        scheduled_outputs: set[str] = set()
        for idx in scheduled:
            scheduled_outputs.update(simulation_trace[idx].outputs)
        # A writer whose input is BROKEN is also stale, even when nothing in
        # the variable plan demands that input (the write may be the only
        # consumer — e.g. an edited payload that exists just to be dumped).
        changed_inputs = scheduled_outputs | set(broken_vars or ())

        runtime_lineage = self.tracking_state.variable_lineage
        # Live kernel namespace, to tell "provably unchanged" apart from
        # "absent". A writer input that is gone from user_ns (kernel restart,
        # ``del``, or an isolated re-run whose producer never ran this session)
        # has no runtime lineage -- but neither does an unchanged one, so the
        # lineage comparison below reads absent-as-unchanged and never schedules
        # the input's producer. That left ``df.to_csv(path)`` scheduled WITHOUT
        # its producer, so it ran against a missing ``df`` and raised NameError
        # post-restart, poisoning the whole notebook.
        user_ns = self._user_ns()

        def _input_changed(name: str) -> bool:
            if name in changed_inputs:
                return True
            if user_ns is not None and name not in user_ns:
                # Genuinely absent from the live namespace: schedule its producer
                # so the writer runs against a re-materialised (cache-restored or
                # recomputed) input rather than crashing -- exactly what run_all
                # already does for the same notebook.
                return True
            if virtual_lineage is None:
                return False
            virt = virtual_lineage.get(name)
            run = runtime_lineage.get(name)
            return virt is not None and run is not None and virt != run

        writer_indices = self.find_stale_file_writer_indices(
            simulation_trace,
            scheduled_outputs=changed_inputs,
            skip=scheduled,
            virtual_lineage=virtual_lineage,
            relevant_read_paths=relevant_read_paths,
            relevant_read_paths_known=relevant_read_paths_known,
            stale_exports=stale_exports,
        )
        writer_indices = self._writers_undone_by_reruns(simulation_trace, scheduled, writer_indices)
        # The cell reads what the cells above leave only when the repair
        # puts something back as they leave it: run again or restored.
        rebuilt = bool(scheduled or restored_statements_info)
        writer_indices = self._writers_overwritten_below_a_reread(
            simulation_trace, scheduled, writer_indices, cell_code=cell_code if rebuilt else None
        )
        # A writer already in the plan, as the producer of a name it also
        # changes (`with open(p, 'wb') as f: pickle.dump(payload, f)` when its
        # watch counts `payload`), writes as much as one scheduled here: what
        # reads its file after it must be read again after it. Only one whose
        # paths resolve, so it never widens the promotion to every reader.
        planned_writers = [
            i
            for i in self.writer_positions(simulation_trace)
            if i in scheduled and self._writer_paths(simulation_trace[i].stmt_code, simulation_trace)
        ]
        if not writer_indices and not planned_writers:
            return stmts_to_run_indices, restored_statements_info

        if writer_indices:
            writer_indices = self._whole_cell_writers(simulation_trace, writer_indices, scheduled)
            # The deletions a cell's writers bring along undo writers too.
            writer_indices = self._writers_undone_by_reruns(simulation_trace, scheduled, writer_indices)
            scheduled.update(writer_indices)
        first_writer = min(list(writer_indices) + planned_writers)

        def _rebound_after(name: str, w: int) -> int | None:
            for j in range(len(simulation_trace) - 1, w, -1):
                if name in simulation_trace[j].outputs:
                    return j
            return None

        # Re-materialise a scheduled writer's changed inputs: their producers
        # may be missing from the plan when the write is the only consumer.
        #
        # An input the trace binds AGAIN after the writer is changed too, for
        # this writer: the live value is the later binding. A chart cell that
        # reuses `fig, axes = plt.subplots(...)` for a second figure re-ran the
        # first figure's `save(fig, ...)` and its draws on the second figure's
        # axes. Its producer before the writer re-runs, and so
        # does the last one, so the name ends bound as the cell leaves it.
        pending = list(writer_indices)
        while pending:
            w = pending.pop()
            for v in self._writer_inputs(simulation_trace[w].inputs, simulation_trace, simulation_trace[w].stmt_code):
                later = _rebound_after(v, w)
                if later is None and not _input_changed(v):
                    continue
                for prod in range(w - 1, -1, -1):
                    if v in simulation_trace[prod].outputs:
                        if prod not in scheduled:
                            scheduled.add(prod)
                            pending.append(prod)
                            logger.debug(
                                "[UPSTREAM] Scheduling producer [%s] of writer input '%s'",
                                prod,
                                v,
                            )
                        break
                if later is not None and later not in scheduled:
                    scheduled.add(later)
                    pending.append(later)

        # Every statement AFTER a scheduled writer whose variables carry file
        # dependencies must re-execute: its cached value (whether restored at
        # plan time or simply sitting untouched in memory) was validated
        # against the PRE-write file state. Re-execution happens in trace
        # order, after the writer, so its freshness is decided against the
        # freshly written file.
        executed_file_deps = self.tracking_state.executed_file_deps
        # Only what depends on a file a scheduled writer WRITES. "Any file
        # dependency" promoted nearly everything after the writer, because
        # recorded dependencies include inherited ones: saving a cleaned copy of
        # the data re-ran the backtest and the forecast behind it for a cell that
        # read only the copy.
        # A writer whose path does not resolve keeps the broad rule.
        written_forms = self._written_path_forms(simulation_trace, writer_indices + planned_writers)
        # A folder a writer makes, removes or deletes files in: a file read
        # inside it was written too.
        written_places = (
            [
                os.path.normcase(os.path.abspath(resolve_file_dep_path(p) or p)) + os.sep
                for w in writer_indices + planned_writers
                for p in self._writer_paths(simulation_trace[w].stmt_code, simulation_trace) or ()
            ]
            if written_forms is not None
            else []
        )

        def _reads_written(outputs) -> bool:
            deps = set()
            for v in outputs:
                dep = executed_file_deps.get(v)
                if dep:
                    deps.update(dep.keys() if has_attribute(dep, "keys") else dep)
            if not deps:
                return False
            if written_forms is None:
                return True
            return any(self._normalize_path_forms(d) & written_forms or self._inside(d, written_places) for d in deps)

        promoted: set[int] = set()
        promoted_outputs: set[str] = set()
        for i in range(first_writer + 1, len(simulation_trace)):
            if i in scheduled:
                continue
            outputs, inputs = simulation_trace[i].outputs, simulation_trace[i].inputs
            # ...and, in trace order, whatever consumes a re-read value.
            if _reads_written(outputs) or (written_forms is not None and set(inputs) & promoted_outputs):
                scheduled.add(i)
                promoted.add(i)
                promoted_outputs.update(outputs)
                logger.debug(
                    "[UPSTREAM] Promoting file-reader [%s] to re-exec (writer scheduled at [%s]): %s",
                    i,
                    first_writer,
                    simulation_trace[i].stmt_code[:40],
                )

        if promoted:
            promoted_codes = {simulation_trace[i].stmt_code for i in promoted}
            restored_statements_info = [
                info for info in restored_statements_info if info.get("code") not in promoted_codes
            ]

        return sorted(scheduled), restored_statements_info

    def _writers_undone_by_reruns(self, simulation_trace: list, scheduled: set[int], writer_indices) -> list[int]:
        """*writer_indices* and the writers a statement that runs before them
        in this repair would undo.

        An export cell clears its folder (``for old in glob(OUT + '/*.csv'):
        os.remove(old)``) and refills it; another cell writes
        ``summary.csv`` into the same folder. Re-running the clearing cell
        removed the summary, whose writer was judged fresh from the disk as
        it was before the repair, and the listing below lost it. A writer
        whose file a statement that runs before it removes (the file, or the
        folder it is in) or writes over is run again after it, as running
        the cells from the top does. A deletion that does not resolve
        says nothing either way.
        """
        chosen = set(writer_indices)
        candidates = [w for w in self.writer_positions(simulation_trace) if w not in scheduled and w not in chosen]
        if not candidates:
            return list(writer_indices)
        namespace = {**self._path_bindings(simulation_trace), **(self._user_ns() or {})}
        user_ns = self._user_ns()

        def where(path: str) -> str | None:
            try:
                return os.path.normcase(os.path.abspath(resolve_file_dep_path(path) or path))
            except (OSError, ValueError, TypeError):
                return None

        # (position, files it writes or removes, folders it clears)
        undoing: list[tuple[int, set[str], list[str]]] = []

        def note(i: int) -> None:
            code = simulation_trace[i].stmt_code
            removed = statement_removed_paths(code, None, namespace) or set()
            written = self._writer_paths(code, simulation_trace) or set() if self._is_file_writer(code) else set()
            # A folder it makes (``OUT.mkdir()``) undoes nothing in it; one it
            # clears or removes undoes everything.
            gone = {w for p in removed if (w := where(p)) is not None}
            overwritten = {w for p in written if (w := where(p)) is not None and not os.path.isdir(w)}
            if gone or overwritten:
                folders = [p + os.sep for p in gone if os.path.isdir(p)]
                undoing.append((i, gone | overwritten, folders))

        for i in sorted(scheduled | chosen):
            note(i)
        added = True
        while added and undoing:
            added = False
            for w in candidates:
                if w in chosen:
                    continue
                entry = simulation_trace[w]
                if statement_write_repeatability(entry.stmt_code) == REPEATABILITY_ACCUMULATING:
                    continue
                if user_ns and any(is_write_stream(user_ns.get(v)) for v in entry.inputs):
                    continue
                paths = {p for p in (self._writer_paths(entry.stmt_code, simulation_trace) or ()) if p}
                mine = {p for raw in paths if (p := where(raw)) is not None}
                if not mine:
                    continue
                if any(
                    i < w and (mine & places or any(p.startswith(f) for p in mine for f in folders))
                    for i, places, folders in undoing
                ):
                    chosen.add(w)
                    note(w)
                    added = True
                    logger.debug(
                        "[UPSTREAM] Scheduling writer [%s] whose file a statement run before it undoes: %s",
                        w,
                        entry.stmt_code[:60],
                    )
        return sorted(chosen)

    def _writers_overwritten_below_a_reread(
        self, simulation_trace: list, scheduled: set[int], writer_indices, cell_code: str | None = None
    ) -> list[int]:
        """*writer_indices* and the writers whose file a statement this repair
        re-runs reads after a statement below it wrote the file again.

        ``open('o.txt', 'w').write('abcd')``, then ``l = [len(open('o.txt').read())]``,
        then ``open('o.txt', 'w').write('xy')``: when the repair runs the read
        again, the file holds what the write below it left, and ``l`` got the
        length of ``'xy'`` where running the cells from the top reads
        ``'abcd'``. The last writer of the file above the read runs again
        before it, as the cells from the top run it; the writes below it
        follow (:meth:`_writers_undone_by_reruns`). Only a write that can be
        repeated, only when the file is not already as it left it, and not
        when a write below appends, which is never re-fired.

        The cell being run, *cell_code*, is such a read too, below every
        statement of the trace, when it reads a file it then writes itself
        and the repair runs or restores anything above it (the caller passes
        it only then): ``l = [2]`` and a write of
        ``'5'``, then a cell ``i = len(open('o.txt').read())``,
        ``l.append(i)``, ``open('o.txt', 'w').write('abcde')``. Run again,
        the repair rebuilt ``l`` from the cell above, and the read got the
        length of what the cell's own last run wrote: ``[2, 5]``, where the
        cells from the top give ``[2, 1]``. Its own writes follow the read
        as the cell runs them, an append too.
        """
        positions = self.writer_positions(simulation_trace)
        cell_reads = self._cell_reads_of_its_own_writes(cell_code, simulation_trace)
        if len(positions) < (1 if cell_reads else 2):
            return list(writer_indices)
        chosen = set(writer_indices)
        namespace = {**self._path_bindings(simulation_trace), **(self._user_ns() or {})}
        efd = self.tracking_state.executed_file_deps
        written: dict[int, set[str]] = {}

        def forms_of(w: int) -> set[str]:
            if w not in written:
                paths = self._writer_paths(simulation_trace[w].stmt_code, simulation_trace) or ()
                written[w] = {f for p in paths for f in self._normalize_path_forms(p)}
            return written[w]

        for r in sorted(scheduled):
            if not positions[0] < r < positions[-1]:
                continue
            entry = simulation_trace[r]
            try:
                reads = statement_read_paths(entry.stmt_code, namespace=namespace)
            except (SyntaxError, ValueError, TypeError):
                reads = None
            if reads is None:
                # What the tracker recorded behind its outputs: a superset of
                # what it read.
                reads = set()
                for o in entry.outputs:
                    dep = efd.get(o)
                    if dep:
                        reads.update(dep.keys() if has_attribute(dep, "keys") else dep)
            if not reads:
                continue
            read_forms = {f for p in reads for f in self._normalize_path_forms(p)}
            below = [w for w in positions if w > r and forms_of(w) & read_forms]
            if not below:
                continue
            # An append below is never re-fired: the file would end without
            # what it adds.
            if any(
                w not in scheduled
                and statement_write_repeatability(simulation_trace[w].stmt_code) == REPEATABILITY_ACCUMULATING
                for w in below
            ):
                continue
            above = [w for w in positions if w < r and forms_of(w) & read_forms]
            if not above or above[-1] in chosen or above[-1] in scheduled:
                continue
            w = self._last_rewindable_writer(simulation_trace, positions, read_forms, r, forms_of)
            if w is None:
                continue
            code = simulation_trace[w].stmt_code
            chosen.add(w)
            logger.debug(
                "[UPSTREAM] Scheduling writer [%s] whose file a write below re-run read [%s] overwrote: %s",
                w,
                r,
                code[:60],
            )
        if cell_reads:
            w = self._last_rewindable_writer(simulation_trace, positions, cell_reads, len(simulation_trace), forms_of)
            if w is not None and w not in chosen and w not in scheduled:
                chosen.add(w)
                logger.debug(
                    "[UPSTREAM] Scheduling writer [%s] whose file the cell run reads after its own last write: %s",
                    w,
                    simulation_trace[w].stmt_code[:60],
                )
        return sorted(chosen)

    def _last_rewindable_writer(self, simulation_trace: list, positions, read_forms: set[str], r: int, forms_of):
        """The last writer above *r* of a file in *read_forms*, when running
        it again puts the file back as it left it, else ``None``: not an
        append, not a write of what was read from the same file, not one
        through a held handle, and not one whose file is still as it left it."""
        above = [w for w in positions if w < r and forms_of(w) & read_forms]
        if not above:
            return None
        w = above[-1]
        code = simulation_trace[w].stmt_code
        inputs = self._writer_inputs(simulation_trace[w].inputs, simulation_trace, code)
        user_ns = self._user_ns()
        if (
            statement_write_repeatability(code) == REPEATABILITY_ACCUMULATING
            or self._rewrites_what_it_read(code, inputs, simulation_trace)
            or (user_ns and any(is_write_stream(user_ns.get(v)) for v in inputs))
        ):
            return None
        if self._writer_output_already_fresh(
            code, inputs, None, self.tracking_state.variable_lineage, simulation_trace=simulation_trace, index=w
        ):
            return None
        return w

    def _cell_reads_of_its_own_writes(self, cell_code: str | None, simulation_trace: list) -> set[str]:
        """Comparable forms of the files *cell_code* reads in a statement at
        or above one of its own that writes them: what its last run left
        there is what it reads when run again. Empty when unknown."""
        if not cell_code or not self._is_file_writer(cell_code, simulation_trace):
            return set()
        tree = parse_cached(textwrap.dedent(cell_code))
        if tree is None:
            return set()
        text = textwrap.dedent(cell_code)
        namespace = {**self._path_bindings(simulation_trace), **(self._user_ns() or {})}
        read_so_far: set[str] = set()
        found: set[str] = set()
        for node in tree.body:
            code = ast.get_source_segment(text, node)
            if not code:
                continue
            try:
                reads = statement_read_paths(code, namespace=namespace)
            except (SyntaxError, ValueError, TypeError):
                reads = None
            read_so_far |= {f for p in reads or () for f in self._normalize_path_forms(p)}
            if not read_so_far or not self._is_file_writer(code, simulation_trace):
                continue
            written = self._writer_paths(code, simulation_trace) or ()
            found |= read_so_far & {f for p in written for f in self._normalize_path_forms(p)}
        return found

    def _whole_cell_writers(self, simulation_trace: list, writer_indices, scheduled) -> list[int]:
        """*writer_indices* plus every other file writer in the same cells.

        A cell's writes are replayed together or not at all. Re-running only
        the stale ones left states no run order produces: a report folder
        whose grid came from the new models and whose ROC chart from the old,
        or -- when ``shutil.rmtree`` re-ran and the loop that refills the
        folder did not -- charts that were simply gone.
        Running the cell writes every one of its files; so does this.

        Only writes that provably REPLACE their file are pulled in: they land
        the same bytes when repeated. A write that is not stale itself and may
        append -- ``os.write(fd, ...)`` on a descriptor opened elsewhere -- is
        left to run when its own cell runs; re-firing it here duplicated a
        counter line on every replay. The exception is a cell
        whose replay already re-fires such a write -- a ``shutil.rmtree`` --
        where everything but a provable append follows it, or ``PACK.mkdir()``
        stays behind and the next write finds no folder. A deletion
        (``for old in OUT.glob('*.png'): old.unlink()``) always follows its
        cell's writes: without it a replay keeps the files a run removes.
        """

        cells = {simulation_trace[w].cell for w in writer_indices} - {-1}
        if not cells:
            return list(writer_indices)
        # Cells whose replay already re-fires a write that is not provably
        # replacing (``rmtree``, ``mkdir``): the rest of their writes follow it.
        destructive = {
            simulation_trace[w].cell
            for w in writer_indices
            if statement_write_repeatability(simulation_trace[w].stmt_code) != REPEATABILITY_REPLACING
        }
        extra = []
        chosen = set(writer_indices)
        for j, entry in enumerate(simulation_trace):
            if j in chosen or j in scheduled or entry.cell not in cells:
                continue
            code = entry.stmt_code
            if not self._is_file_writer(code, simulation_trace):
                continue
            if statement_only_deletes_files(code):
                # Clearing the folder the cell then draws into: the drawing
                # alone left files a run of the cell removes (``c2.txt``
                # after ``N`` went from 3 to 2, a file dropped in from outside).
                extra.append(j)
                logger.debug(
                    "[UPSTREAM] Scheduling same-cell deletion [%s] with its cell's stale writers: %s", j, code[:60]
                )
                continue
            verdict = statement_write_repeatability(code)
            if verdict == REPEATABILITY_ACCUMULATING:
                continue
            if verdict != REPEATABILITY_REPLACING and entry.cell not in destructive:
                continue
            extra.append(j)
            logger.debug(
                "[UPSTREAM] Scheduling same-cell file-writer [%s] with its cell's stale writers: %s",
                j,
                code[:60],
            )
        return sorted(chosen | set(extra))

    def find_stale_file_writer_indices(
        self,
        simulation_trace: list,
        scheduled_outputs: frozenset | set = frozenset(),
        skip: frozenset | set = frozenset(),
        virtual_lineage: dict | None = None,
        relevant_read_paths: set[str] | None = None,
        relevant_read_paths_known: bool = True,
        stale_exports: list | None = None,
        writer_positions: tuple[int, ...] | None = None,
    ) -> list[int]:
        """Trace indices of file-WRITING statements whose effect is stale.

        A writer is stale when its code was never executed in this session
        (edited/new — the runtime records executed file-writing statements'
        code in ``executed_write_stmt_codes``) or when one of its inputs is
        produced by an already-scheduled statement. Also used by the
        simulator to gate its no-broken-vars early return, so the common
        path stays cheap: a textual marker pre-filter runs before any AST
        analysis.

        Scoped to the current cell: a writer whose resolvable
        output path is read by NO consumer relevant to this reconstruction
        (``relevant_read_paths``) is an unrelated / terminal side-effect and is
        never scheduled — re-firing it can only repeat an external write (a
        non-idempotent ``mode='a'`` append corrupts the file) without helping
        reconstruct any value the current cell needs. The gate applies only when
        the read set is fully known and the writer's own path resolves; every
        uncertain case falls through to the prior (conservative) behaviour.

        A writer the scope gate leaves alone although what it writes has
        changed -- an input's lineage drifted from the one it was written
        with -- is appended to *stale_exports* as ``(index, paths)``: the
        file on disk is now out of date, and the badge must not call it
        current.

        *writer_positions* are the trace's writers (:meth:`writer_positions`)
        when the caller has just found them.
        """
        executed_writes = self.tracking_state.executed_write_stmt_codes
        ran_with_lineages = self.tracking_state.executed_write_input_lineages
        runtime_lineage = self.tracking_state.variable_lineage

        def _input_lineage_drifted(
            name: str, ran_with: dict[str, str] | None, at_writer: dict[str, str], writer: int
        ) -> bool:
            # The writer's payload changed even though nothing in the variable
            # plan demands it: the simulated (current-code) lineage differs
            # from the lineage last seen at runtime.
            if virtual_lineage is None:
                return False
            virt = virtual_lineage.get(name)
            run = runtime_lineage.get(name)
            if virt is None or run is None or virt == run:
                return False
            # The runtime's lineage is the last binding's, and a cell below
            # the writer may have bound the name since (``import os`` again):
            # that is no change to what the writer wrote from. What it read
            # when it last ran, met again at the writer, is not a drift.
            recorded = ran_with.get(name) if ran_with else None
            if recorded is not None and recorded != at_writer.get(name) and _replayed_update(name, writer):
                return False
            return recorded is None or recorded != at_writer.get(name)

        def _replayed_update(name: str, writer: int) -> bool:
            # ``n = n + 1 if 'n' in globals() else 1`` above the writer reads
            # what it binds: the simulation, replaying it over the live ``n``
            # its own run bound, takes it a step on. The writer last ran with
            # the ``n`` that run bound, as Run All leaves it, so that is no
            # drift. Only while that code bound the live ``n`` and nothing
            # else it reads moved -- itself included: it read the live ``n``,
            # not one a statement above it bound anew (``weekly =
            # weekly[weekly['units'] >= 0]`` below ``weekly = raw...``, which
            # a changed file moved).
            producer = latest_producer(simulation_trace, name, writer)
            if producer is None:
                return False
            entry = simulation_trace[producer]
            if name not in entry.inputs or self.tracking_state.executed_cell_codes.get(name) != entry.stmt_code:
                return False
            seen = key_lineages(entry.input_hashes)
            if name not in seen or seen.get(name) != runtime_lineage.get(name):
                return False
            return all(
                seen.get(other) == runtime_lineage.get(other)
                for other in entry.inputs
                if other != name and other in seen and other in runtime_lineage
            )

        writer_indices: list[int] = []
        if writer_positions is None:
            writer_positions = self.writer_positions(simulation_trace)
        for i in writer_positions:
            if i in skip:
                continue
            if isinstance(relevant_read_paths, LazyReadPaths):
                relevant_read_paths, relevant_read_paths_known = relevant_read_paths.resolve()
            entry = simulation_trace[i]
            stmt_code, _outputs, inputs = entry.stmt_code, entry.outputs, entry.inputs
            inputs = self._writer_inputs(inputs, simulation_trace, stmt_code)
            # Scope gate: skip a writer whose output file no relevant consumer
            # reads. Its write runs when the user runs its own
            # cell; reconstruction of an unrelated cell must never re-fire it.
            unread = self._writer_output_unread(
                stmt_code,
                relevant_read_paths,
                relevant_read_paths_known,
                simulation_trace,
            )
            if is_tracing():
                # Sorted for the trace alone: unguarded, the files read above
                # (100,000 paths below a loop over documents) were sorted for
                # each writer before every cell, and the record dropped.
                trace_event(
                    "writer_considered",
                    stmt=stmt_code[:80],
                    unread=unread,
                    read_paths_known=relevant_read_paths_known,
                    read_paths=sorted(relevant_read_paths or ())[:20],
                )
            if unread:
                if stale_exports is not None:
                    self._note_if_stale(
                        stale_exports, i, stmt_code, inputs, virtual_lineage, runtime_lineage, simulation_trace
                    )
                logger.debug(
                    "[UPSTREAM] File-writer output read by no relevant consumer; not scheduling (scope): %s",
                    stmt_code[:60],
                )
                continue
            # Repeatability gate. The scope gate above keys on
            # RELEVANCE -- "does a relevant consumer read this file?" -- not on
            # whether repeating the write is safe. Those coincide in the cases
            # it was built for, which is why it reads as a correctness
            # guarantee; they come apart for an APPEND whose file is also read.
            # There the gate steps aside and the re-fire silently duplicates the
            # payload on disk, damage a kernel restart cannot undo.
            #
            # Not re-firing is also what the user's own kernel does: the write
            # runs when they run its own cell, and they did not run it here.
            #
            # ONLY a PROVABLE append is refused. The evidence also suggests refusing
            # UNKNOWN repeatability, and that was measured rather than reasoned
            # about: the two failure modes are not symmetric. Refusing a write
            # that SHOULD re-fire leaves the reader on stale data every time,
            # silently, on a common path -- the measurement broke two
            # tests exactly that way. Leaving an unprovable append re-firing
            # costs a duplicated line in an uncommon shape. Narrow is the right
            # side of that trade; see the recorded measurement.
            if statement_write_repeatability(stmt_code) == REPEATABILITY_ACCUMULATING:
                logger.debug(
                    "[UPSTREAM] File-writer is a non-idempotent append; not re-firing (repeatability): %s",
                    stmt_code[:60],
                )
                continue
            # A write of what was read from the same file (``n =
            # int(open(P).read())`` above it, then ``open(P, 'w').write(str(n +
            # 1))``) moves the file on from where it is each time it runs, as
            # an append does: re-firing it, with its read, adds once more.
            if self._rewrites_what_it_read(stmt_code, inputs, simulation_trace):
                logger.debug(
                    "[UPSTREAM] File-writer rewrites the file its input was read from; not re-firing: %s",
                    stmt_code[:60],
                )
                continue
            # A write through a file handle held in a variable continues
            # that handle: re-firing it writes the same bytes a second time.
            # Its producer is never re-run either (``is_write_stream``).
            user_ns = self._user_ns()
            if user_ns and any(is_write_stream(user_ns.get(v)) for v in inputs):
                logger.debug(
                    "[UPSTREAM] File-writer writes through an open handle; not re-firing: %s",
                    stmt_code[:60],
                )
                continue
            changed = stmt_code not in executed_writes
            scheduled_inputs = set(inputs) & scheduled_outputs
            ran_with = ran_with_lineages.get(stmt_code)
            at_writer = key_lineages(entry.input_hashes) if ran_with else {}
            drifted = any(_input_lineage_drifted(v, ran_with, at_writer, i) for v in inputs)
            inputs_changed = bool(scheduled_inputs) or drifted
            # ``changed`` fires for every writer after a kernel restart because
            # ``executed_write_stmt_codes`` is session-scoped and starts empty.
            # Before re-firing such a writer (which would re-run its
            # non-idempotent side effect and re-derive stale data), check its
            # persisted provenance: if the payload is unchanged AND the output
            # file is still fresh on disk, the effect is already applied — do
            # NOT schedule it.
            #
            # An input whose producer is scheduled is answered the same way. A
            # producer is scheduled to REBUILD a value as often as to change it
            # -- after a restart, everything the cell needs is -- and the
            # provenance tells the two apart: the lineage the input had when
            # the file was written against the lineage the simulation gives it
            # now, which an upstream edit changes. Without this every writer
            # above a restarted cell re-fired, with everything it reads.
            # A lineage that drifted from the
            # runtime's (an unsaved edit) always re-runs.
            if (
                (changed or scheduled_inputs)
                and not drifted
                and self._writer_output_already_fresh(
                    stmt_code,
                    inputs,
                    virtual_lineage,
                    runtime_lineage,
                    must_cover=scheduled_inputs,
                    simulation_trace=simulation_trace,
                    index=i,
                )
            ):
                changed = inputs_changed = False
                logger.debug(
                    "[UPSTREAM] File-writer effect already fresh on disk; not re-firing: %s",
                    stmt_code[:60],
                )
            trace_event(
                "writer_decided",
                stmt=stmt_code[:80],
                refire=changed or inputs_changed,
                changed=changed,
                scheduled_inputs=sorted(scheduled_inputs),
                drifted=drifted,
            )
            if changed or inputs_changed:
                writer_indices.append(i)
                logger.debug(
                    "[UPSTREAM] File-writer scheduling: [%s] %s (changed=%s, inputs_changed=%s)",
                    i,
                    stmt_code[:40],
                    changed,
                    inputs_changed,
                )
        return writer_indices

    def _note_if_stale(
        self,
        stale_exports: list,
        i: int,
        stmt_code: str,
        inputs,
        virtual_lineage: dict | None,
        runtime_lineage: dict,
        simulation_trace: list,
    ) -> None:
        """Add writer *i* to *stale_exports* when what it recorded as it wrote
        says its data has changed since: an input's lineage, or for a figure
        what was drawn into it. Not the drift of its inputs at the end of the
        simulation: that missed a chart drawn through ``for ax in axes`` --
        ``fig`` itself never changes -- and every chart after a restart, which
        has no runtime lineage to drift from. A
        folder has no content to be out of date."""
        reason = self._writer_not_fresh_because(
            stmt_code, inputs, virtual_lineage, runtime_lineage, simulation_trace=simulation_trace, index=i
        )
        if reason not in self._DATA_CHANGED:
            return
        paths = sorted(p for p in (self._writer_paths(stmt_code, simulation_trace) or ()) if not os.path.isdir(p))
        if paths:
            stale_exports.append((i, paths))

    def note_stale_exports(
        self,
        simulation_trace: list,
        stmts_to_run_indices: list[int],
        restored_statements_info: list[dict],
        stale_exports: list[tuple[int, list[str]]],
    ) -> list[dict]:
        """Mark the writers this repair left out of date (see
        :meth:`find_stale_file_writer_indices`) as such, in place of the
        "already current" skipped row they would otherwise get."""
        stale = {i: paths for i, paths in stale_exports if i not in set(stmts_to_run_indices)}
        if not stale:
            return restored_statements_info
        kept = [
            m
            for m in restored_statements_info
            if m.get("position") not in stale or str(m.get("status")) != str(CacheStatus.SKIPPED)
        ]
        for i, paths in sorted(stale.items()):
            trace_event("stale_export", stmt=simulation_trace[i].stmt_code[:80], paths=paths)
            kept.append(
                {
                    "code": simulation_trace[i].stmt_code,
                    "status": CacheStatus.SKIPPED,
                    "saved_time": 0.0,
                    "is_upstream": True,
                    "source": "Skipped",
                    "position": i,
                    "has_cache": False,
                    "stale_export": True,
                    "written_paths": paths,
                }
            )
        return kept

    @staticmethod
    @functools.lru_cache(maxsize=NOTEBOOK_STATEMENTS)
    def _called_names(code: str) -> frozenset[str]:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return frozenset()
        return frozenset(called_names(tree))

    def _path_bindings(self, simulation_trace: list | None) -> dict[str, str]:
        """`_literal_path_bindings` of *simulation_trace*, read once per
        trace: every writer above the cell asks it of the same trace."""
        memo = self._path_bindings_memo
        size = len(simulation_trace or ())
        if memo is not None and memo[0] is simulation_trace and memo[1] == size:
            return memo[2]
        bindings = _literal_path_bindings(simulation_trace)
        self._path_bindings_memo = (simulation_trace, size, bindings)
        return bindings

    def _trace_defs(self, simulation_trace: list | None) -> dict:
        """``{name: trace entry}`` of the last ``def`` binding each name.

        After a kernel restart a helper is not defined yet, so its body can
        only be read from the notebook -- the ``def`` statement in the trace,
        whose inputs are the globals the body reads."""
        memo = self._trace_defs_memo
        if memo is not None and memo[0] is simulation_trace and memo[1] == len(simulation_trace or ()):
            return memo[2]
        defs: dict = {}
        self._trace_defs_memo = (simulation_trace, len(simulation_trace or ()), defs)
        for entry in simulation_trace or ():
            code = entry.stmt_code.lstrip()
            if not code.startswith(("def ", "async def ", "@")):
                continue
            tree = parse_cached(entry.stmt_code)
            if tree is None or not tree.body:
                continue
            node = tree.body[0]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defs[node.name] = entry
        return defs

    def writer_positions(self, simulation_trace: list) -> tuple[int, ...]:
        """Trace positions of the statements that write files
        (:meth:`_is_file_writer`). The simulator asks first: only a writer
        needs the files the cell reads, which are worked out only then."""
        return tuple(
            i for i, entry in enumerate(simulation_trace) if self._is_file_writer(entry.stmt_code, simulation_trace)
        )

    def _unbound_helpers(self, names, defs: dict) -> list:
        """The ``def`` entries for *names* that are not live functions."""
        user_ns = self._user_ns() or {}
        return [defs[n] for n in names if n in defs and not instance_of(user_ns.get(n), types.FunctionType)]

    def _is_file_writer(self, stmt_code: str, simulation_trace: list | None = None) -> bool:
        """A statement that writes files -- in its own text, or through a user
        function it calls (``save_png(kind, path)``, whose ``savefig`` sits in
        the helper). A replay that re-ran a cell's inline writes but not its
        helper's left the report folder half old, half new."""

        by_text = _writer_by_text(stmt_code)
        if by_text is not None:
            return by_text
        # A function of the user's that only appends is not re-fired: as for
        # an inline append, a replay would write its rows twice.
        if statement_calls_user_writer(stmt_code, self._user_ns(), appends=False) is not None:
            return True
        # Seen replacing a file as it last ran, through a call the static
        # check does not read (``gzip.open(p, 'wt')`` in a helper).
        if stmt_code in self.tracking_state.observed_writer_codes:
            return True
        defs = self._trace_defs(simulation_trace)
        seen: set[str] = set()
        pending = self._unbound_helpers(self._called_names(stmt_code), defs)
        while pending:
            entry = pending.pop()
            code = entry.stmt_code
            if code in seen:
                continue
            seen.add(code)
            if statement_writes_files(code) and statement_write_repeatability(code) != REPEATABILITY_ACCUMULATING:
                return True
            pending.extend(self._unbound_helpers(self._called_names(code), defs))
        return False

    def _writer_inputs(self, inputs, simulation_trace: list | None = None, stmt_code: str | None = None) -> set[str]:
        """A writer's inputs plus the notebook globals its callees read: the
        helper that plots ``scores`` depends on ``scores`` though the call
        site never names it. With *stmt_code*, the globals read by what its
        calls run without naming it as well (``bus.emit()`` running the
        ``export`` that ``bus`` holds)."""

        user_ns = self._user_ns()
        names = set(inputs)
        if user_ns:
            names |= called_function_globals(names, user_ns)
            reached = statement_handed_callables(stmt_code, user_ns) if stmt_code is not None else []
            if reached:
                held = {f"<handed {i}>": value for i, value in enumerate(reached)}
                names |= called_function_globals(held, collections.ChainMap(held, user_ns)) - set(held)
        defs = self._trace_defs(simulation_trace)
        pending = self._unbound_helpers(names, defs)
        seen: set[str] = set()
        while pending:
            entry = pending.pop()
            if entry.stmt_code in seen:
                continue
            seen.add(entry.stmt_code)
            new = set(entry.inputs) - names
            names |= new
            pending.extend(self._unbound_helpers(new, defs))
        return names

    def _written_path_forms(self, simulation_trace: list, writer_indices) -> set[str] | None:
        """Comparable forms of every path the writers write, or ``None`` if any
        writer's output does not resolve."""
        forms: set[str] = set()
        for w in writer_indices:
            written = self._writer_paths(simulation_trace[w].stmt_code, simulation_trace)
            if not written:
                return None
            for p in written:
                forms |= self._normalize_path_forms(p)
        return forms

    def _rewrites_what_it_read(self, stmt_code: str, inputs, simulation_trace: list) -> bool:
        """The writer writes a file one of its *inputs* was read from: as
        they were when it last ran this session
        (``executed_write_input_files``), else as the runtime holds them now
        (``executed_file_deps``).

        Now is a later binding's once a cell below binds a name afresh:
        ``df = pd.read_csv(P)`` below ``df.to_csv(P)`` gave ``df`` the very
        file the writer writes, and the writer was never re-fired again --
        an edit of a review file the frame was read from never reached the
        CSV, nor the ``df`` read back from it."""
        recorded = self.tracking_state.executed_write_input_files.get(stmt_code)
        if recorded is not None:
            sources: set[str] | frozenset[str] = recorded
        else:
            sources = self.tracking_state.files_read_into(inputs)
        if not sources:
            return False
        written = self._writer_paths(stmt_code, simulation_trace)
        if not written:
            return False
        targets = frozenset(os.path.realpath(p) for p in written)
        if len(sources) < _HOLD_MIN_SOURCES:
            return any_resolves_to(sources, targets)
        return self._held_resolves_to(sources, targets)

    def _held_resolves_to(self, sources: set[str], targets: frozenset[str]) -> bool:
        """`any_resolves_to` of *sources*, the files a writer's inputs were
        read from, kept across runs while the folder watch vouches for them
        (`run_memo.HeldPaths`): a later run resolves only the paths of a
        folder that reported a change since. A link is never vouched for,
        so it is looked at each time.

        Below a loop over 50,000 review files, the check of ``df.to_csv``
        before each cell went through all 100,000 paths the frame was read
        from, splitting and case-folding each: 0.7 s a cell on Windows."""
        found = self._held_sources.find(sources)
        if found is not None:
            entry, answers, unsure = found
            known = answers.get(targets)
            if known is not None and not unsure:
                return known
            if known is False:
                located = stats_this_run(unsure)
                if not any_resolves_to(unsure, targets):
                    HeldPaths.renew(entry, {targets: False}, self._source_stats(unsure, located), unsure)
                    return False
                answers = {}
            elif not unsure:
                answer = any_resolves_to(sources, targets)
                answers[targets] = answer
                return answer
        answer = any_resolves_to(sources, targets)
        if self._held_sources.worth_keeping(sources):
            located = stats_this_run(sources)
            self._held_sources.keep(sources, {targets: answer}, self._source_stats(sources, located))
        return answer

    @staticmethod
    def _source_stats(paths, located) -> dict:
        """``{path: stat or None}``: where it was recorded, else not there."""
        stats = {}
        for p in paths:
            resolved, st = located[p]
            stats[p] = st if resolved == p else None
        return stats

    def _writer_paths(self, stmt_code: str, simulation_trace: list | None = None) -> set[str] | None:
        """The paths a writer writes: from its code, else from the record it
        left when it last ran.

        After a kernel restart ``OUT`` in ``OUT / 'table.csv'`` is not bound
        yet, so the code alone no longer resolves -- and every writer looked
        like it might feed the cell being run. A name the notebook binds to a
        literal path (``OUT = Path('report')``) resolves from *simulation_trace*;
        a folder removed by ``shutil.rmtree(OUT)`` leaves no record to fall back on.
        """
        user_ns = self._user_ns()
        namespace = {**self._path_bindings(simulation_trace), **(user_ns or {})}
        written = statement_written_paths(stmt_code, namespace=namespace)
        if written:
            return written
        record = self.probe.record(write_provenance_key(stmt_code))
        if not record or not record.get("write_provenance") or not record.get("paths"):
            return None
        return set(record["paths"])

    @staticmethod
    def _normalize_path_forms(path: str) -> set[str]:
        """Comparable forms of a file path: resolved-abspath (normcased) + basename.

        Both sides of the writer-output vs relevant-reads comparison are reduced
        to this set so a cwd-relative write (``'audit.log'``) and an absolute read
        of the same file compare equal, while a basename match keeps the gate
        biased toward NOT suppressing (a false "read" only foregoes a suppression;
        a false "unread" would wrongly drop a needed write).
        """
        forms: set[str] = set()
        try:
            resolved = resolve_file_dep_path(path)
        except (OSError, ValueError, TypeError):
            resolved = None
        for candidate in (resolved, path):
            if not candidate:
                continue
            try:
                forms.add(os.path.normcase(os.path.abspath(candidate)))
                forms.add(os.path.normcase(os.path.basename(candidate)))
            except (OSError, ValueError, TypeError):
                continue
        return forms

    @staticmethod
    def _inside(path: str, folders: list[str]) -> bool:
        """True when *path* lies inside one of *folders* (each ending in a separator)."""
        if not folders:
            return False
        try:
            where = os.path.normcase(os.path.abspath(resolve_file_dep_path(path) or path))
        except (OSError, ValueError, TypeError):
            return True  # cannot tell: count it as written, so its reader re-runs
        return any(where.startswith(f) for f in folders)

    def _read_path_index(self, relevant_read_paths) -> tuple[set[str], list[str], list[str]]:
        """``(comparable forms, folders listed, places)`` of the paths read, once
        per set of read paths rather than once per writer: each is a resolve and
        an ``isdir``, and 12 writers over 1,312 read files made 44,000 of them
        before one restarted cell. The simulator and the planner ask
        with the same set in one check, so it is kept across passes too; one
        notebook's 10,000 documents were indexed twice per cell, 1.8 s, and each resolved
        twice.

        Each cell asks with a new set of the same paths, and spelling each
        path in its comparable forms (absolute, case-folded, its base name)
        cost more than the stats: 0.2-0.5 s before every cell below a loop
        over 24,000 documents. A path's forms follow from the path, where
        this run's stat found it and the working directory, so they are kept
        from one cell to the next while those three stay the same; whether it
        is a folder is read from this run's stat each time."""
        cached = self._read_index
        if cached is not None and cached[0] is relevant_read_paths and cached[1] == len(relevant_read_paths):
            return cached[2]
        index = self._held_read_index(relevant_read_paths)
        if index is None:
            index = self._build_read_index(relevant_read_paths)
        self._read_index = (relevant_read_paths, len(relevant_read_paths), index)
        return index

    def _held_read_index(self, relevant_read_paths) -> tuple[set[str], list[str], list[str]] | None:
        """The index built in an earlier run from the same paths, while the
        folder watch vouches for them (`run_memo.HeldPaths`): the paths of a
        folder that reported a change since are looked at again, and the
        index holds when each is found where and as it was (a file still a
        file, a folder still a folder). None otherwise: it is built anew.

        Below a loop over 50,000 review files, each trivial cell built it
        from all 100,000 paths read -- a stat or a watch look-up of each
        and its spellings -- 2.7 s of a ``df.shape`` on Windows."""
        found = self._held_reads.find(relevant_read_paths)
        if found is None:
            return None
        entry, (rows, index), unsure = found
        if not unsure:
            return index
        try:
            located = stats_this_run(unsure)
        except (OSError, ValueError, TypeError):
            return None
        for rp in unsure:
            if self._read_row(rp, located, rows.get(rp)) != rows.get(rp):
                return None
        stats, loose = self._read_stats(unsure, located, rows)
        HeldPaths.renew(entry, (rows, index), stats, unsure, loose)
        return index

    @staticmethod
    def _read_stats(paths, located, rows) -> tuple[dict, list[str]]:
        """``(found, loose)`` for `HeldPaths`: the stat each of
        *paths* was found with where it was recorded; one found elsewhere
        (the relocation fallbacks) is loose, asked again each run."""
        stats: dict = {}
        loose: list[str] = []
        for rp in paths:
            if rp not in located or rows[rp][0] != rp:
                loose.append(rp)
            else:
                stats[rp] = located[rp][1]
        return stats, loose

    @staticmethod
    def _read_row(rp: str, located, before: tuple | None) -> tuple:
        """``(where it is, its comparable forms, its place, is a folder)`` of
        read path *rp*, by *located* (`stats_this_run`); *before*, its row
        in an earlier build in the same working directory, lends its
        spellings when it is where it was."""
        # One stat answers both "is it there" and "is it a folder" for a
        # path that has not moved; only a missing one takes the relocation
        # fallbacks and a second look.
        if rp in located:
            # Where it was recorded, or where the relocation fallbacks
            # found it, with the stat of that place.
            resolved, st = located[rp]
            resolved = resolved or rp
            is_dir = st is not None and stat.S_ISDIR(st.st_mode)
        else:
            try:
                is_dir = stat.S_ISDIR(os.stat(rp).st_mode)
                resolved = rp
            except (OSError, ValueError, TypeError):
                try:
                    resolved = resolve_file_dep_path(rp) or rp
                except (OSError, ValueError, TypeError):
                    resolved = rp
                is_dir = resolved != rp and os.path.isdir(resolved)
        if before is not None and before[0] == resolved:
            return before if before[3] == is_dir else (*before[:3], is_dir)
        forms: list[str] = []
        for candidate in {resolved, rp}:
            try:
                forms.append(os.path.normcase(os.path.abspath(candidate)))
                forms.append(os.path.normcase(os.path.basename(candidate)))
            except (OSError, ValueError, TypeError):
                continue
        return (resolved, tuple(forms), os.path.normcase(os.path.abspath(resolved)), is_dir)

    def _build_read_index(self, relevant_read_paths) -> tuple[set[str], list[str], list[str]]:
        """The index of every one of *relevant_read_paths* (`_read_path_index`)."""
        read_forms: set[str] = set()
        read_dirs: list[str] = []
        read_places: list[str] = []
        cwd, known = self._read_forms
        try:
            here = os.getcwd()
        except OSError:  # removed from under the kernel: nothing to go by
            here = ""
        if not here or cwd != here:
            known = {}  # a relative path is somewhere else now
        rows: dict[str, tuple] = {}
        # The stats the check of each entry's files took this cell run: one
        # look at each file per run, a listing for a crowded folder on Windows.
        try:
            located = stats_this_run(relevant_read_paths)
        except (OSError, ValueError, TypeError):
            located = {}
        for rp in relevant_read_paths:
            row = rows[rp] = self._read_row(rp, located, known.get(rp))
            read_forms.update(row[1])
            read_places.append(row[2])
            if row[3]:
                # A listed / globbed folder: whatever is written inside it is
                # read by the next listing.
                read_dirs.append(row[2] + os.sep)
        # Only the paths of this set: what the cells above read, no more.
        self._read_forms = (here, rows)
        index = (read_forms, read_dirs, read_places)
        if here and self._held_reads.worth_keeping(relevant_read_paths):
            stats, loose = self._read_stats(relevant_read_paths, located, rows)
            self._held_reads.keep(relevant_read_paths, (rows, index), stats, loose)
        return index

    def _writer_output_unread(
        self,
        stmt_code: str,
        relevant_read_paths: set[str] | None,
        relevant_read_paths_known: bool,
        simulation_trace: list | None = None,
    ) -> bool:
        """True when a writer's output file is read by no relevant consumer.

        The scope gate. Conservative in every uncertain
        case — returns ``False`` (do not suppress) unless the read set is fully
        known AND the writer's output path(s) all resolve statically AND none of
        them match any relevant read path. Then the writer is an unrelated /
        terminal side-effect for this cell and must not be re-fired.
        """
        if not relevant_read_paths_known or relevant_read_paths is None:
            return False
        written = self._writer_paths(stmt_code, simulation_trace)
        if not written:
            return False  # unresolvable target -> stay conservative
        read_forms, read_dirs, read_places = self._read_path_index(relevant_read_paths)
        for wp in written:
            if self._normalize_path_forms(wp) & read_forms:
                return False  # this output IS read by a relevant consumer
            where = os.path.normcase(os.path.abspath(resolve_file_dep_path(wp) or wp))
            if any(where.startswith(d) for d in read_dirs):
                return False
            # A folder made or removed (``OUT.mkdir()``): read by whatever
            # reads a file inside it.
            if any(place.startswith(where + os.sep) for place in read_places):
                return False
        return True

    def _writer_output_already_fresh(
        self,
        stmt_code: str,
        inputs,
        virtual_lineage: dict | None,
        runtime_lineage: dict,
        must_cover: set[str] | frozenset[str] = frozenset(),
        simulation_trace: list | None = None,
        index: int | None = None,
    ) -> bool:
        """True when a writer's effect is already on disk and provably current.

        *must_cover*: inputs the record has to have a lineage for -- ones
        whose producer is being re-run, which it can vouch for only if it
        knows what they were.

        *simulation_trace* / *index*: where the writer is in the simulation. Its
        inputs are compared with the lineages they have THERE, which is what
        the runtime recorded; the end of the simulation is later, and a
        ``plt.close(fig)`` or a second chart after the write had moved ``fig``
        on by then. A figure is compared by its drawing history instead of its
        lineage (``carrier_history``).

        Consulted only for a writer that looks ``changed`` purely because its
        code was never seen THIS session (the post-restart case). Returns True —
        meaning "do not re-fire" — only when the persisted provenance for this
        exact writer source is present, EVERY recorded output path is still fresh
        (:func:`snapshot_is_fresh`), AND every recorded input lineage still
        matches the writer's current (simulated / runtime) lineage.

        Conservative in every uncertain case: no backend, missing provenance, an
        unreadable / stale output file, or a drifted input lineage all return
        False, so the writer is scheduled exactly as before.
        """
        return (
            self._writer_not_fresh_because(
                stmt_code, inputs, virtual_lineage, runtime_lineage, must_cover, simulation_trace, index
            )
            is None
        )

    #: Reasons `_writer_not_fresh_because` gives that mean the file on disk was
    #: written from data that has since changed -- the rest mean only that
    #: nothing vouches for it.
    _DATA_CHANGED = frozenset({"input changed", "figure drawn differently"})

    def _writer_not_fresh_because(
        self,
        stmt_code: str,
        inputs,
        virtual_lineage: dict | None,
        runtime_lineage: dict,
        must_cover: set[str] | frozenset[str] = frozenset(),
        simulation_trace: list | None = None,
        index: int | None = None,
    ) -> str | None:
        """Why a writer's file is not provably current, or ``None`` when it is.
        See :meth:`_writer_output_already_fresh`."""

        def stale(reason: str, **detail) -> str:
            trace_event("writer_not_fresh", stmt=stmt_code[:80], reason=reason, **detail)
            return reason

        backend = self.probe.backend()
        if backend is None:
            return "no backend"
        try:
            record = backend.get_metadata(write_provenance_key(stmt_code))
        except (OSError, TypeError, ValueError, AttributeError):
            return "no provenance"
        if not record or not record.get("write_provenance"):
            return stale("no provenance")
        paths = record.get("paths") or []
        file_deps = record.get("file_deps") or {}
        if not paths or not file_deps:
            return stale("no files recorded")
        missing = [path for path in paths if not file_deps.get(path)]
        if missing:
            return stale("file not recorded", path=missing[0])
        fresh, changed = snapshot_is_fresh({path: file_deps[path] for path in paths})
        if not fresh:
            return stale("file changed", path=changed.path)
        # The output on disk is only the writer's CURRENT output if its inputs
        # still carry the lineage they had when it was written. A drift means
        # the file was produced from a now-stale payload.
        stored_lineages = record.get("input_lineages") or {}
        if not set(must_cover) <= set(stored_lineages):
            return stale("input not recorded", inputs=sorted(set(must_cover) - set(stored_lineages)))
        entry = simulation_trace[index] if simulation_trace is not None and index is not None else None
        histories = record.get("carrier_histories") or {}
        for var, stored_lineage in stored_lineages.items():
            if var in histories:
                if entry is None or histories[var] != self._carrier_history_at(simulation_trace, index, var):
                    return stale("figure drawn differently", var=var)
                continue
            current = None
            if entry is not None:
                # After the writer ran: what the runtime recorded.
                current = (
                    entry.produced_lineages.get(var)
                    if var in entry.outputs
                    else key_lineages(entry.input_hashes).get(var)
                )
            if current is None:
                current = (virtual_lineage or {}).get(var)
            if current is None:
                current = runtime_lineage.get(var)
            if current != stored_lineage:
                return stale("input changed", var=var)
        return None

    @staticmethod
    def _carrier_history_at(simulation_trace: list, index: int, carrier: str) -> str | None:
        """The history fingerprint of figure *carrier* at the writer at *index*,
        from the statements of the writer's cell that come before it -- the same
        span the runtime took (``StatementRecords._carrier_histories``)."""
        cell = simulation_trace[index].cell
        if cell == -1:
            return None
        first = index
        while first > 0 and simulation_trace[first - 1].cell == cell:
            first -= 1
        return carrier_history_fingerprint(
            [(entry.stmt_code, key_lineages(entry.input_hashes)) for entry in simulation_trace[first:index]],
            carrier,
        )
