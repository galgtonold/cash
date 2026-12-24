"""
Control Structure Processing for Statement-Level Caching

This module provides handlers for processing control structures (for, while, if,
with, try).

**For loops** are decomposed per-iteration: each body statement is passed to the
statement processor individually, with an iteration context marker in the code.
This ensures:
- Expensive pure computations inside loops are cached per-iteration.
- Statements that mutate external variables (e.g., ``a.append(x)``) are detected
  by the statement processor's mutation detection and executed directly (no cache).
- If a loop iteration was cached previously and nothing changed, it restores
  instantly.

**If statements** and **try/except blocks** are decomposed per-statement:
each branch statement is processed individually with a control-context marker.
This gives correct per-statement caching, badge display, and ensures that
side-effect statements like ``print()`` always execute.

**All other control structures** (while, with) are executed as single cacheable
units — the entire code is passed to the statement processor, which handles
cache key computation, mutation detection, and side-effect checking.

Loops containing ``break`` or ``continue``, and loops with an ``else``, are
also executed as single units, because decomposing them per-iteration is not
possible (those statements must execute inside a loop context).
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import logging
import textwrap
import types
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from cash._user_attrs import attribute_or, instance_of

from ...analysis.cacheability import statement_writes_files
from ...analysis.callee_effects import callee_global_mutations, writes_a_module_it_imports
from ...analysis.code_analyzer import CodeAnalyzer
from ...analysis.handed_callables import handed_callables, users_object_attributes
from ...analysis.namespace_effects import statement_calls_user_writer
from ...exceptions import SOURCE_RETRIEVAL_ERRORS
from ...live_state import is_live_stream
from ...source_reading import own_source
from ...tracking.randomness import (
    capture_rng_state,
    carrier_positions,
    hidden_lineage_writes,
    mints_unseeded_generator,
    rng_carrier_kind,
    rng_modules_changed,
    rng_virtual_var,
)
from ..cache_key import called_function_globals, control_outcome_key
from ..cache_status import CacheStatus
from ..callee_reach import helper_seeded_modules, reached_user_code
from ..consumables import is_stream
from ..lineage_formula import is_cash_instrumentation, statement_environment_reads
from ..run_memo import file_component_this_run
from ..statement.carrier_advances import carrier_candidates
from ..statement.derivation_edges import apply_share_record, logging_edges
from ..statement.file_deps import compute_file_hash_component
from ..statement.run import NO_LOOP_ITERABLE, NO_REMOTE_READS
from ..tracking_state import outcome_key
from ..write_observer import observe_writes
from . import helpers as _helpers
from .common import (
    ControlStructureResult,
    contains_break_or_continue,
    get_control_structure_type,
)
from .for_handler import ForLoopHandler
from .if_handler import IfHandler
from .try_handler import TryHandler

if TYPE_CHECKING:
    from ...analysis.annotations import CacheAnnotation
    from ..statement import ProcessResult, StatementProcessor

__all__ = ["ControlStructureProcessor"]

logger = logging.getLogger(__name__)


def _status(metric: Any) -> Any:
    status = metric.get("status") if isinstance(metric, dict) else attribute_or(metric, "status", None)
    return CacheStatus(status) if isinstance(status, str) and status in CacheStatus.__members__ else status


def _entry_lineages(
    reads: set[str],
    lineage: dict[str, str],
    simulated: dict[str, str] | None,
) -> dict[str, str]:
    """What each name this structure reads was worth when it ran.

    The runtime's own lineage wherever it has one, and the simulation's where
    it does not -- a name bound in the ``%cash_on`` cell, say, which ran before
    cash was listening. The dict must carry every key the simulation carries:
    ``ControlSimulation._simulate_unit`` compares it whole, and a
    short one never matches, so the loop re-runs after every restart.

    Filling from the simulation rather than comparing only the shared keys
    keeps the comparison honest: edit that cell and the simulated lineage
    moves, so the recorded outcome stops matching. The simulated lineage is a
    weaker witness than the runtime's, but the one the upstream check already
    trusts. *simulated* may be from an earlier cell; a lineage that moved
    since only produces a mismatch.
    """
    entry = {n: lineage[n] for n in reads if n in lineage}
    if simulated:
        for name in reads:
            if name not in entry and name in simulated:
                entry[name] = simulated[name]
    return entry


class ControlStructureProcessor:
    """
    Processor for control structures.

    **For loops** are decomposed per-iteration.  Each body statement is passed
    to the statement processor with an iteration-context comment injected into
    the code.  The statement processor's existing mutation detection decides
    per-statement whether caching is safe:

    - Statements that only *read* external variables and assign to local
      outputs are cached per-iteration (e.g. ``stats = expensive(...)``).
    - Statements that *mutate* external variables in-place (e.g.
      ``a.append(x)``, ``d[k] = v``) get ``skip_cache=True`` from the
      mutation detector and are executed directly every time.

    **If and try/except** are decomposed per-statement for correct caching
    and output handling.  **Other control structures** (while, with) are
    executed as single cacheable units through the statement processor.
    """

    def __init__(self, shell, statement_processor: StatementProcessor):
        self.shell = shell
        self.statement_processor = statement_processor
        # The control-outcome record last written (or ``None``: deleted) per
        # key, so an unchanged loop does not rewrite it on every run.
        self._outcomes_written: dict[str, dict[str, Any] | None] = {}
        # The decomposed loops running now, innermost last (`LoopPass`).
        self.loop_passes: list[_helpers.LoopPass] = []
        # The top-level structure running now, with what `process` saw
        # before it ran (`_unit_digest`).
        self._unit_frame: tuple | None = None
        #: The top-level structure being run and which copy in its cell it is.
        self._unit_occurrence: tuple[ast.AST, int] | None = None
        # Per-strategy handlers — constructed once.  Each owns the
        # strategy-specific logic; the orchestrator stays thin.
        self._for_handler = ForLoopHandler(shell, statement_processor, dispatcher=self)
        self._if_handler = IfHandler(shell, statement_processor, dispatcher=self)
        self._try_handler = TryHandler(shell, statement_processor, dispatcher=self)
        statement_processor.unit_outcome_trusted = self._unit_outcome_trusted

    def process(
        self,
        node: ast.AST,
        ttl: int | None = None,
        silent: bool = False,
        parent_context: dict[str, Any] | None = None,
        raw_cell: str | None = None,
        inherited_annotation: "CacheAnnotation | None" = None,
        prior_nodes: Sequence[ast.stmt] = (),
        occurrence_index: int = 0,
    ) -> ControlStructureResult:
        """
        Process a control structure node.

        For loops are decomposed per-iteration; other control structures are
        executed as single units.

        Args:
            node: The AST node representing the control structure
            ttl: Time-to-live for cache entries
            silent: Suppress output
            parent_context: Iteration context from an enclosing loop (for nesting)
            raw_cell: The cell's original source, needed for ``@cash:``
                directives inside the structure (``ast.unparse`` drops
                comments). ``None`` disables them.
            inherited_annotation: Directives from enclosing structures, already
                resolved, to merge into everything within this one.
            occurrence_index: Which copy of this structure in its cell it is
                (the second ``with ...: t = next(G)``), as for a statement:
                run as one unit, it keys and files its value digests by it,
                as the simulation does (`ControlSimulation.simulate`).
            prior_nodes: The top-level statements before this one in the
                cell, in order. A for loop run as one unit needs the empty
                seeds of the containers it fills there to compute
                ``force_outputs`` (see ``mutations.seeded_accumulator_loop``).

        Returns:
            ControlStructureResult with metrics
        """
        if parent_context is not None:
            return self._dispatch(node, ttl, silent, parent_context, raw_cell, inherited_annotation, prior_nodes)
        # Record what this structure left behind, for the simulation -- see
        # TrackingState.control_outcomes.
        sp = self.statement_processor
        state = sp.tracking_state
        lineage = state.variable_lineage
        code = ast.unparse(node)
        try:
            reads, writes = CodeAnalyzer.analyze_code_block(code)
        except (SyntaxError, ValueError, TypeError):
            reads, writes = set(), set()
        entry = _entry_lineages(reads, lineage, state.simulated_lineage)
        before = dict(lineage)
        reads_before = dict(state.statement_file_reads)
        entries_before = dict(state.entry_file_states)
        rng_before = capture_rng_state() if isinstance(node, ast.For) else None
        self._unit_frame = (node, reads, before, rng_before, reads_before, entries_before)
        self._unit_occurrence = (node, occurrence_index)
        # Where each generator it can draw from stands, so a draw in the body
        # moves the variable on (`carrier_advances`).
        positions = carrier_positions(
            carrier_candidates(reads, self.shell.user_ns, state.variable_lineage), self.shell.user_ns
        )

        sp.begin_structure_cost()
        state.structure_module_writes.clear()
        result = None
        try:
            with observe_writes() as written, logging_edges() as linked:
                result = self._dispatch(node, ttl, silent, parent_context, raw_cell, inherited_annotation, prior_nodes)
                if result is not None and result.success:
                    # What its body called through a closure or an object may
                    # have let go of what they shared (``f([0])`` for ``f`` in
                    # ``[rebind]``): asked of the structure as a whole.
                    try:
                        sp.unlink_what_shares_nothing(ast.Module(body=[node], type_ignores=[]))
                    except Exception:  # never let bookkeeping break the user's loop
                        logger.debug("[CONTROL] unlink check failed", exc_info=True)
        finally:
            self._unit_frame = None
            self._unit_occurrence = None
            # A structure that failed part way leaves no watch open.
            sp.in_loop.drop_watches()
            if positions:
                try:
                    sp.advance_carriers_of_a_structure(
                        code, {n: p for n, p in positions.items() if n not in writes}, before
                    )
                except Exception:  # never let bookkeeping break the user's loop
                    logger.debug("[CONTROL] generator advance failed", exc_info=True)
            if rng_before is not None:
                try:
                    # What it drew through a function it calls, which its text
                    # does not say: the structure reads and moves that stream
                    # as a statement does, in both engines (`observed_rng_reads`).
                    sp.note_hidden_draws_of_a_structure(
                        code, rng_modules_changed(rng_before, capture_rng_state()) & set(rng_before)
                    )
                except Exception:  # never let bookkeeping break the user's loop
                    logger.debug("[CONTROL] could not note the loop's draws", exc_info=True)
            try:
                sp.advance_rng_of_a_structure(code, before)
            except Exception:  # never let bookkeeping break the user's loop
                logger.debug("[CONTROL] RNG advance failed", exc_info=True)
            succeeded = result is not None and result.success
            changed = {v for v, h in lineage.items() if before.get(v) != h} | set(writes) if succeeded else set()
            sp.end_structure_cost(reads, changed, succeeded)
        if result.success:
            self._record_writes(code, reads, written, before)
            # What it linked, for the simulation, which replays the structure
            # as one statement (`StatementRecords.note_share_edges`). A part
            # restored from the cache linked nothing now: what its run linked
            # is put back, as for a statement's hit.
            if any(_status(m) == CacheStatus.RESTORED for m in result.metrics):
                recorded = sp.recorded_share_edges(code) or frozenset()
                apply_share_record(state.derivation_edges, (), recorded)
                linked = linked | recorded
            sp.note_share_edges(code, linked, entry)
            left = {v: h for v, h in lineage.items() if before.get(v) != h or v in writes}
            # Where a draw left an RNG variable depends on the seed above,
            # which the entry lineages do not hold: the simulation moves it on
            # itself, from the structure's key. Only what a seed in the body
            # set is the structure's own.
            for var in _drawn_rng_vars_left(left, code, self.shell.user_ns):
                del left[var]
            # A file the body read changes nothing above, so the entry lineages
            # cannot see it: keep the files behind what it left, and their state.
            files: set[str] = set()
            for var in left:
                files.update(state.executed_file_deps.get(var, ()))
            for key, (local, _remote) in state.statement_file_reads.items():
                if reads_before.get(key, (None,))[0] is not local:
                    files.update(local)

            # Valued as the simulation values it (`ControlSimulation` compares
            # with this), from the run's stats: the upstream check built the
            # same component moments ago for the cell that read the files.
            outcome = (
                entry,
                left,
                frozenset(files),
                file_component_this_run(files),
                stored_lineages(code, result.metrics, left),
            )
            state.note_control_outcome(outcome_key(code, occurrence_index), outcome)
            # When it read them, for a write of the notebook's after it
            # (`rewritten_by_the_notebook_since`).
            state.file_event_seq += 1
            state.file_read_seq[outcome_key(code, occurrence_index)] = state.file_event_seq
            state.file_read_cell[outcome_key(code, occurrence_index)] = state.running_cell
            # Judged only on a run that restored nothing: a restored statement
            # puts back the RNG state it was stored with, so a loop that draws
            # nothing still moves the generators when it hits in a new kernel.
            if not any(_status(m) == CacheStatus.RESTORED for m in result.metrics):
                self._persist_outcome(node, code, reads, before, outcome, rng_before)
                # What the loop read, for the planner of a later kernel -- as a
                # statement's reads are kept (``persist_read_provenance``). A
                # restored iteration records no read, hence the same condition.
                # ``for f in files: pd.read_csv(f)`` names no path a reader can
                # resolve, so without it the read set of every cell below is
                # unknown after a restart and no writer can be ruled out as
                # unread: a table cell under a chart cell would re-draw the
                # charts with everything they read.
                sp.persist_read_provenance(code, files)
        return result

    def _record_writes(self, code: str, reads, written: set[str], before: dict[str, str]) -> None:
        """A structure that wrote files is a writer, as the simulation sees it.

        The simulation plans a loop as one statement, so that is where the
        planner looks for a writer's provenance. Each body statement ran on
        its own and knew its writes, but ``for kind in KINDS: save_chart(kind)``
        as a whole has none unless recorded here, and after a restart the
        planner would re-fire it, with everything it reads, to redraw charts
        already on disk.

        A structure whose text writes files but that was seen writing none
        ran all the same: ``for old in OUT.glob('*.png'): old.unlink()``
        deletes (no file opened), or finds nothing to delete. Its code is
        still this session's, so the planner must not take it for an edited
        writer and re-fire its cell before every later cell.

        *before* holds the lineages at the structure's entry: what it read
        them as is kept with its code
        (``TrackingState.executed_write_input_lineages``).
        """
        sp = self.statement_processor
        state = sp.tracking_state
        try:
            written = sp.user_written_paths(written)
            if not written:
                if statement_writes_files(code):
                    state.executed_write_stmt_codes.add(code)
                    state.executed_write_input_lineages[code] = {v: before[v] for v in reads if v in before}
                    state.executed_write_input_files[code] = state.files_read_into(reads)
                return
            state.executed_write_stmt_codes.add(code)
            state.executed_write_input_lineages[code] = {v: before[v] for v in reads if v in before}
            state.executed_write_input_files[code] = state.files_read_into(reads)
            # A ``with`` block's statement recorded these writes just now.
            sp.persist_write_provenance(code, set(reads), None, written, again=True)
        except Exception:  # never let bookkeeping break the user's loop
            logger.debug("[CONTROL] write provenance failed", exc_info=True)

    def _persist_outcome(self, node, code, reads, before, outcome, rng_before) -> None:
        """Keep a loop's outcome for the simulation of a later kernel.

        ``control_outcomes`` dies with the kernel, and without it the
        simulation's lineages for what a loop built disagree with the
        entries written from them: after a restart nothing downstream of a
        loop restores, and the loop runs again (see ``control_outcome_key``).
        A record is trusted instead of a replay, so it is written only for a
        loop whose outcome is all it did (``_persistable_callees``), together
        with the lineages of what its callees read. A loop that no longer
        qualifies deletes its record. Best-effort both ways: without a record
        the loop is replayed.
        """
        sp = self.statement_processor
        key = control_outcome_key(code)
        written = self._outcomes_written
        try:
            callees = self._persistable_callees(node, code, reads, before, rng_before)
            if callees is None:
                if written.get(key, True) is not None:
                    sp.cash_instance.backend.delete(key)
                    written[key] = None
                return
            entry, left, files, file_component, stored = outcome
            record = {
                "entry": entry,
                "callees": callees,
                "left": left,
                "files": sorted(files),
                "file_component": file_component,
                "stored": stored,
            }
            if written.get(key) == record:
                return
            sp.persist_metadata_only(key, {"control_outcome": True, "code": code, "ttl": None, **record})
            written[key] = record
        except Exception:  # never let bookkeeping break the user's loop
            logger.debug("[CONTROL] control-outcome persistence failed", exc_info=True)

    def _unit_digest(self, node: ast.AST, code: str, metrics: "ProcessResult") -> str | None:
        """What a top-level loop run as one unit left, named by what went in;
        None when only its values can say.

        After the loop, each variable it changed gets a new lineage (see
        ``update_mutated_variable_lineages``), which reads its whole value:
        four lists of 1.7M items filled by a loop of 5.7 s took 7.6 s more.
        When what the loop left is a function of the statement's key, the
        key names it as well as the values do. That holds when the loop's
        outcome is all it did, as a trusted outcome record requires
        (:meth:`_persistable_callees`: no global RNG moved, no clock, no
        environment or module data read outside the key, no file written,
        no hidden global write), and it drew from no iterator. A restored
        loop is named the same way, by the key it was found under.

        The files it read, and the paths it only checked for, join the name
        as they join a statement's lineage (`compute_file_hash_component`):
        ``for line in open(path): rows.append(parse(line))`` filled a list
        of 1.5M dicts in 9.7 s, and reading it back for its lineage took
        7-9 s more. A changed file is a new name, so what was built on the
        list misses. When the loop has an entry, stored or restored in
        this run, the files are named as the entry recorded them instead:
        restored, the loop read nothing, and the computed and the restored
        loop must share a name for what was built on it to hit.
        """
        frame = self._unit_frame
        key = metrics.get("cache_key")
        if frame is None or frame[0] is not node or not isinstance(node, ast.For) or not key:
            return None
        _node, reads, before, rng_before, reads_before, entries_before = frame
        state = self.statement_processor.tracking_state
        try:
            files = _files_read_since(state, reads_before)
            user_ns = self.shell.user_ns
            if any(is_stream(user_ns.get(name)) for name in reads):
                return None
            callees = self._persistable_callees(node, code, reads, before, rng_before)
        except Exception:  # never let bookkeeping break the user's loop; the values say it
            logger.debug("[CONTROL] could not name a loop's outcome by its key", exc_info=True)
            return None
        if callees is None:
            return None
        parts = [str(key), *(f"{name}={lin}" for name, lin in sorted(callees.items()))]
        # The entry this run stored or was restored from names the files as
        # they were stored: one name for the loop computed and the loop
        # restored, so what was built on it hits after a restore. Restored,
        # the loop read nothing now, so without that record only the values
        # can say.
        entry = state.entry_file_states.get(str(key))
        if entry is not None and entry is not entries_before.get(str(key)):
            stored = _entry_file_state_digest(entry[0])
            if stored is None:
                return None
            if stored:
                parts.append(f"stored-files={stored}")
        elif metrics.get("status") == CacheStatus.RESTORED:
            return None
        elif files is not None:
            try:
                parts.append(f"files={compute_file_hash_component(*files)}")
            except Exception:  # never let bookkeeping break the user's loop; the values say it
                logger.debug("[CONTROL] could not name a loop's files", exc_info=True)
                return None
        return hashlib.sha256(":".join(parts).encode()).hexdigest()

    def _lineages_before(self, code: str, names: Iterable[str]) -> dict[str, str]:
        """The lineages *names* had when the structure *code* began, as its
        statement took them as inputs."""
        entry = self.statement_processor.tracking_state.statement_entry_lineages.get(code, {})
        return {name: entry[name] for name in names if name in entry}

    def _unit_outcome_trusted(self, code: str, inputs: Iterable[str]) -> bool:
        """Whether the loop running now as one unit, *code*, did nothing but
        leave its outcome (`_persistable_callees`): only then are the objects
        it changed in place stored with it. One that drew from a global
        counter or read the clock in a helper would be restored with the
        values of the run that stored it.

        A loop run as one unit inside a loop run pass by pass is asked about
        with what it read (*inputs*), and with where the global generators
        stood when the outer structure began: one moved since is no trusted
        outcome either."""
        frame = self._unit_frame
        if frame is None:
            return False
        top, reads, before, rng_before = frame[:4]
        try:
            if ast.unparse(top) == code:
                node = top
            else:
                node = ast.parse(code).body[0]
                reads = set(inputs)
                before = dict(self.statement_processor.tracking_state.statement_entry_lineages.get(code, {}))
            if any(is_stream(self.shell.user_ns.get(name)) for name in reads):
                return False
            return self._persistable_callees(node, code, reads, before, rng_before) is not None
        except Exception:  # never let bookkeeping break the user's loop; it runs again
            logger.debug("[CONTROL] could not tell whether a loop's outcome is all it did", exc_info=True)
            return False

    def _persistable_callees(self, node, code, reads, before, rng_before) -> dict[str, str] | None:
        """What a later kernel must find unchanged to trust this loop's record, or None.

        None -- replay, never trust -- unless the loop's outcome is all it did:

        * a ``for`` loop (the shape that is expensive to replay);
        * every global RNG where it was (``random``, numpy, torch -- the
          capture a cache hit replays): a draw is the loop's effect on every
          draw after it, and a record would skip it;
        * no file written, by its text or by a function it calls: skipping
          the loop would skip the write;
        * no clock, uuid, OS entropy (``os.urandom``, ``secrets``) or
          generator seeded from entropy (``default_rng()``), in it or in the
          BODY of a function it calls, however deep: its outcome is not a
          function of its inputs;
        * no environment read and no data of the user's modules read, in it
          or in a function it calls: a statement folds the value into its key
          and lineage, which a trusted record would skip;
        * no global or object mutated in place by a function it calls or
          hands to a call (``s.apply(tracker.record)``), every callable it
          hands readable, and no RNG object or iterator read, by it or by a
          function it calls
          (``next(ids)`` on a global ``itertools.count``): effects the entry
          lineages do not show.

        Otherwise the lineages of every global its callees read, transitively
        -- an edited helper, even one called through another, has a new
        lineage, which the entry lineages alone do not name.
        """
        if not isinstance(node, ast.For) or rng_before is None:
            return None
        if rng_modules_changed(rng_before, capture_rng_state()):
            return None

        user_ns = self.shell.user_ns
        if statement_writes_files(code) or statement_calls_user_writer(code, user_ns):
            return None
        if any(rng_carrier_kind(user_ns.get(name)) is not None for name in reads):
            return None
        for name in reads:
            # ``idgen.next(i)`` drawing ``next(self.c)``: a method draws on
            # what its object holds, as a function draws on a global.
            # ``sys.stdout`` a progress bar holds is written to, never drawn
            # from: a restore hands back the stream of the process.
            held = users_object_attributes(user_ns.get(name))
            if any(_drawn_from(value) for value in held):
                return None
        callee_names = called_function_globals(
            reads, user_ns, variable_lineage=self.statement_processor.tracking_state.variable_lineage
        )
        for name in callee_names:
            if _drawn_from(user_ns.get(name)):
                return None  # drawn from by a callee: where it stands is not in the key
        resolve = self.statement_processor.resolve_live_function_source
        tree = ast.parse(code)
        # What the loop hands to a call (``s.apply(tracker.record)``,
        # ``ops['dbl']``, ``helpers.record``) runs as much as what it calls.
        handed = handed_callables(tree, user_ns)
        if handed.unreadable or handed.receivers:
            return None  # a callable it cannot read, or one that changes an object in place
        # Each body read with the globals its names are looked up in. Not
        # IPython's ``open`` or a reader cash wraps (`is_cash_instrumentation`),
        # which have no source of the user's: what they read is recorded,
        # and joins the loop's name (`_unit_digest`).
        scanned: list[tuple[str | None, Any]] = [
            (resolve(name), user_ns)
            for name in set(reads) | callee_names
            if instance_of(user_ns.get(name), types.FunctionType) and not is_cash_instrumentation(user_ns.get(name))
        ]
        # Every function of the user's the loop can reach or hands over: a
        # function of their module (``tools.stamp(i)``), a method of their
        # class (``idgen.clock(i)``), a ``__call__``, each read by its own
        # source.
        reach = reached_user_code(code, user_ns)
        if reach.data:
            return None
        for function in (*reach.functions, *handed.functions):
            try:
                # A method's source comes indented; read as it stands it
                # would not parse, and the scans would find nothing.
                scanned.append((textwrap.dedent(own_source(function)), function.__globals__))
            except SOURCE_RETRIEVAL_ERRORS:
                return None
        scanned.extend((textwrap.dedent(source), user_ns) for source in handed.sources)
        for source, namespace in scanned:
            if (
                source is None
                or CodeAnalyzer.scan_function_bodies_for_forbidden_functions(source, namespace)
                or mints_unseeded_generator(source)
                or statement_environment_reads(source, namespace)
                or writes_a_module_it_imports(source)
            ):
                return None
        if (
            CodeAnalyzer.scan_function_bodies_for_forbidden_functions(code, user_ns)
            or mints_unseeded_generator(code)
            or statement_environment_reads(code, user_ns)
        ):
            return None
        if callee_global_mutations(tree, resolve, extra_sources=handed.sources):
            return None
        return {name: before.get(name, "ABSENT") for name in sorted(callee_names)}

    def _dispatch(
        self,
        node: ast.AST,
        ttl: int | None,
        silent: bool,
        parent_context: dict[str, Any] | None,
        raw_cell: str | None,
        inherited_annotation: "CacheAnnotation | None",
        prior_nodes: Sequence[ast.stmt],
    ) -> ControlStructureResult:
        if isinstance(node, ast.For):
            # A loop with break/continue, or with an ``else`` (which runs only
            # when the loop was not broken out of), runs as one unit: the
            # per-iteration path has no loop for those to act on.
            if contains_break_or_continue(node.body) or node.orelse:
                logger.debug("[CONTROL] Loop has break/continue or else, executing as single unit")
                return self.execute_as_single_unit(
                    node,
                    ttl,
                    silent,
                    raw_cell,
                    inherited_annotation,
                    force_outputs=ForLoopHandler._single_unit_outputs(node, prior_nodes),
                )
            return self._for_handler.process(
                node,
                ttl,
                silent,
                parent_context,
                raw_cell,
                inherited_annotation,
                prior_nodes,
            )
        if isinstance(node, ast.If):
            return self._if_handler.process(
                node,
                ttl,
                silent,
                raw_cell,
                inherited_annotation,
            )
        if isinstance(node, ast.Try):
            return self._try_handler.process(
                node,
                ttl,
                silent,
                raw_cell,
                inherited_annotation,
            )
        return self.execute_as_single_unit(
            node,
            ttl,
            silent,
            raw_cell,
            inherited_annotation,
        )

    # ------------------------------------------------------------------
    # Single-unit execution (for while/with and break/continue loops)
    # ------------------------------------------------------------------

    def execute_as_single_unit(
        self,
        node: ast.AST,
        ttl: int | None,
        silent: bool,
        raw_cell: str | None = None,
        inherited_annotation: "CacheAnnotation | None" = None,
        force_outputs: set[str] | None = None,
        update_lineage: bool = True,
        header_value: Any = NO_LOOP_ITERABLE,
        header_files: frozenset[str] = frozenset(),
        header_remote: Mapping[str, str | None] = NO_REMOTE_READS,
        walked: frozenset[str] = frozenset(),
    ) -> ControlStructureResult:
        """
        Execute an entire control structure as a single unit.

        Used for while loops, with statements, and for loops that contain
        break/continue. The whole code is passed to the statement processor,
        which handles caching decisions (mutation detection, side-effect
        checks, etc.).

        The unit is ONE cache entry, so a ``@cash:`` directive anywhere inside
        it scopes to the whole thing — there is no finer entry for it to attach
        to. That is why this resolves the node's whole range rather than a
        per-statement annotation.

        *force_outputs* names extra variables the statement processor must
        capture/restore and treat as expected writes — the accumulator + leaked
        loop variable of an accumulator-loop fast path. ``None`` for every
        other single-unit structure, which keeps their behaviour unchanged.

        *update_lineage* False leaves the lineage update of what the structure
        changed to the caller: a loop that ran its first passes one by one
        and the rest as this unit updates them once, for the whole loop.

        *header_value* is what the ``for`` loop's header gave when the caller
        evaluated it (to size the loop): the unit iterates that value rather
        than evaluating the header a second time, which would draw a second
        random permutation, find a drained queue empty or run a property
        again. The key, the badge and the outputs still come from the loop as
        written. *header_files* / *header_remote* are what that evaluation
        read, the unit's reads too. *walked* are the names among
        *force_outputs* whose items the loop changes in place.
        """
        try:
            code = ast.unparse(node)

            logger.debug("[CONTROL] Processing %s as single unit: %s...", get_control_structure_type(node), code[:80])

            annotation = _helpers.resolve_unit_annotation(
                raw_cell,
                node,
                inherited_annotation,
            )
            top = self._unit_occurrence
            statements = self.statement_processor
            # Outside a loop's pass, the structure's share check follows the
            # statement's, here or in the loop that handed it the rest
            # (``update_lineage``): the statement may leave names to it.
            follows = statements.structure_share_check_follows
            statements.structure_share_check_follows = code if _helpers.current_loop_pass(self) is None else None
            try:
                metrics = statements.process_statement(
                    code,
                    ttl,
                    silent,
                    annotation=annotation,
                    occurrence_index=top[1] if top is not None and top[0] is node else 0,
                    stream_output=True,
                    force_outputs=force_outputs,
                    walked=walked,
                    loop_iterable=header_value,
                    header_files=header_files,
                    header_remote=header_remote,
                )
            finally:
                statements.structure_share_check_follows = follows
            return self._finalize_single_unit(node, code, metrics, update_lineage)
        except Exception as e:  # broad fallback wrapping arbitrary user code executed as a unit
            # Handed back to the cell, which raises it; logged above debug it
            # would print the traceback a second time.
            logger.debug("[CONTROL] Error executing control structure as single unit: %s", e, exc_info=True)
            return ControlStructureResult(success=False, metrics=[], error=e)

    async def process_await_unit(
        self,
        node: ast.AST,
        ttl: int | None = None,
        silent: bool = False,
        raw_cell: str | None = None,
        inherited_annotation: "CacheAnnotation | None" = None,
    ) -> ControlStructureResult:
        """Run a control structure whose body contains a top-level ``await`` as
        ONE awaited unit.

        The per-iteration and sync single-unit paths compile body statements
        with an unflagged ``compile()``, which raises ``SyntaxError: 'await'
        outside function``.  This routes the whole structure through
        :meth:`StatementProcessor.process_statement_async`, whose compile carries
        ``PyCF_ALLOW_TOP_LEVEL_AWAIT`` and awaits the resulting coroutine on
        IPython's live loop — the same primitive the regular top-level-await
        statement path already uses.

        A whole-structure unit (never per-iteration) is the correct granularity
        here: an ``await`` is I/O, so per-iteration caching is inappropriate
        anyway, and the sync ``ControlStructureProcessor`` never reaches its
        break/continue-style per-iteration decomposition for these.
        """
        try:
            code = ast.unparse(node)
            logger.debug(
                "[CONTROL] Processing %s as awaited single unit: %s...", get_control_structure_type(node), code[:80]
            )

            annotation = _helpers.resolve_unit_annotation(
                raw_cell,
                node,
                inherited_annotation,
            )
            metrics = await self.statement_processor.process_statement_async(
                code,
                ttl,
                silent,
                annotation=annotation,
                stream_output=True,
            )
            return self._finalize_single_unit(node, code, metrics)
        except Exception as e:  # broad fallback wrapping arbitrary user code executed as a unit
            # Handed back to the cell, which raises it; logged above debug it
            # would print the traceback a second time.
            logger.debug("[CONTROL] Error executing awaited control structure as single unit: %s", e, exc_info=True)
            return ControlStructureResult(success=False, metrics=[], error=e)

    def _finalize_single_unit(
        self,
        node: ast.AST,
        code: str,
        metrics: "ProcessResult",
        update_lineage: bool = True,
    ) -> ControlStructureResult:
        """Shared post-execution bookkeeping for a single-unit control structure.

        Called by BOTH the sync (:meth:`execute_as_single_unit`) and awaited
        (:meth:`process_await_unit`) paths so their lineage update, badge
        annotation, and clean-traceback line offset can never drift apart.
        """
        # After execution, update lineage for mutated variables
        status = metrics.get("status")
        if update_lineage and status in (CacheStatus.COMPUTED, CacheStatus.RESTORED):
            entry = _helpers.structure_entry([metrics])
            if entry is not None:
                # The lineages its entry stores, before the update below moves
                # what it changed in place on: a restore of the entry by the
                # simulation checks them (`stored_lineages`).
                lineage = self.statement_processor.tracking_state.variable_lineage
                metrics["stored_lineages"] = {name: lineage[name] for name in entry[1] if name in lineage}
            _helpers.update_lineage_after_execution(
                self.shell,
                self.statement_processor,
                node,
                code,
                unchanged=frozenset(metrics.get("estimator_fits", ())),
                unit_digest=self._unit_digest(node, code, metrics),
                also=self.statement_processor.in_loop.close_watch(code, ran=status == CacheStatus.COMPUTED),
                link_shares=_helpers.current_loop_pass(self) is None,
                cost=metrics.get("execution_time", 0.0),
                prior_lineages=self._lineages_before(code, metrics.get("stored_in_place", ())),
                entry=entry,
                # Run as the one statement just checked: nothing ran since.
                nothing_ran=True,
            )
        elif update_lineage:
            self.statement_processor.in_loop.close_watch(code, ran=False)

        # Annotate metrics with control structure body statements
        # so the badge can show individual statements instead of the
        # entire block as one opaque line.
        cs_type = get_control_structure_type(node)
        metrics["control_type"] = cs_type
        body_stmts = _helpers.extract_body_statements(node)
        if body_stmts:
            metrics["body_statements"] = body_stmts

        # Extract error and annotate with line info for clean traceback.
        # For single-unit control structures, the <cash> frame has a line
        # number relative to the unparsed code.  We need to offset it by
        # the node's starting line in the cell so show_clean_error points
        # to the correct cell line.
        error = metrics.get("error") if metrics.get("status") == CacheStatus.ERROR else None
        if error is not None:
            # Try to extract the actual error line from the <cash> traceback
            cash_lineno = _helpers.extract_cash_frame_lineno(error)
            if cash_lineno is not None:
                # ast.unparse produces code starting at line 1;
                # the node in the cell starts at node.lineno.
                cell_lineno = attribute_or(node, "lineno", 1) + cash_lineno - 1
                with contextlib.suppress(AttributeError, TypeError):
                    error._cash_error_lineno = cell_lineno

        return ControlStructureResult(
            success=metrics.get("status") != CacheStatus.ERROR,
            metrics=[metrics],
            error=error,
            total_iterations=1,
            cached_iterations=1 if metrics.get("status") == CacheStatus.RESTORED else 0,
            computed_iterations=1 if metrics.get("status") == CacheStatus.COMPUTED else 0,
        )


def stored_lineages(code: str, metrics: Iterable[Any], left: Mapping[str, str]) -> dict[str, str]:
    """The lineage the cache entry of the structure *code*, run as one unit,
    stores for each variable it then moved on to the lineage in *left*.

    A loop that changes a list in place stores it with the lineage its
    statement gave it, and the structure's lineage update
    (``update_mutated_variable_lineages``) moves it on after: the simulation
    takes *left* as the loop's outcome, and a restore of the entry
    (``CacheRestorer.try_virtual_restore``) checks it for these instead."""
    stored: dict[str, str] = {}
    for m in metrics:
        held = m.get("stored_lineages") if isinstance(m, dict) else None
        if not held or m.get("code") != code:
            continue
        stored.update((name, lin) for name, lin in held.items() if name in left and left[name] != lin)
    return stored


def _drawn_from(value: Any) -> bool:
    """Whether a loop reaching *value* may draw from it: a stream other than
    ``sys.stdout`` or ``sys.stderr``, or a random generator."""
    return (is_stream(value) and not is_live_stream(value)) or rng_carrier_kind(value) is not None


def _drawn_rng_vars_left(left: dict[str, str], code: str, namespace) -> list[str]:
    """The RNG variables in *left* that structure *code* moved by drawing,
    not by a seed of its own (written out, or in a notebook function it calls)."""
    try:
        seeded = hidden_lineage_writes(code) | {rng_virtual_var(m) for m in helper_seeded_modules(code, namespace)}
    except (SyntaxError, ValueError, AttributeError, RecursionError, TypeError):
        seeded = set()
    prefix = rng_virtual_var("")
    return [var for var in left if var.startswith(prefix) and var not in seeded]


def _entry_file_state_digest(file_dependencies) -> str | None:
    """A digest of an entry's ``file_dependencies`` snapshot, "" when it has
    none, or None when a fingerprint is not plain data (its text could hold
    a memory address, a new name in every kernel).

    ``hashed_at`` is left out: it says when the file was last hashed, not
    what it held, and a later check moves it on in place (`_note_settled`),
    so the loop restored in the next kernel would get a new name.
    """
    if not file_dependencies:
        return ""
    state = {
        path: {k: v for k, v in entry.items() if k != "hashed_at"} if isinstance(entry, dict) else entry
        for path, entry in file_dependencies.items()
    }
    try:
        text = json.dumps(state, sort_keys=True)
    except (TypeError, ValueError):
        logger.debug("[CONTROL] an entry's file fingerprints are not plain data", exc_info=True)
        return None
    return hashlib.sha256(text.encode()).hexdigest()


def _files_read_since(
    state, reads_before
) -> tuple[set[str], set[str], dict[str, str], None, None, dict[str, str]] | None:
    """The arguments of `compute_file_hash_component` for what the
    statements of a structure recorded since *reads_before* (a copy of
    ``statement_file_reads``): the files, remote objects and probed paths
    (``{path: answer}``), and each remote object's token from before its
    first read among them; or None when they recorded none."""
    local: set[str] = set()
    remote: set[str] = set()
    probes: dict[str, str] = {}
    as_read: dict[str, str] = {}
    for file_key, (files, objects) in state.statement_file_reads.items():
        if reads_before.get(file_key, (None,))[0] is files:
            continue
        local.update(files)
        remote.update(objects)
        probes.update(state.statement_probes.get(file_key) or {})
        for url, token in (state.statement_remote_as_read.get(file_key) or {}).items():
            as_read.setdefault(url, token)
    if not (local or remote or probes):
        return None
    return local, remote, probes, None, None, as_read
