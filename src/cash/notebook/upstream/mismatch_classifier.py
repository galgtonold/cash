"""Phase 2 of the notebook simulator: which names memory cannot be trusted for.

:meth:`MismatchClassifier.classify` compares a :class:`SimulationResult` with
the live lineages and returns a :class:`ClassificationResult`;
:meth:`MismatchClassifier.backward_scan_pass` then walks the trace back from
the broken names, restoring what the cache holds and scheduling the rest.
"""

from __future__ import annotations

import ast
import functools
import logging
import types
from dataclasses import dataclass, field

from cash._user_attrs import instance_of
from cash.control_markers import strip_markers

from ...analysis.cacheability_decision import is_lineage_exempt
from ...analysis.code_analyzer import CodeAnalyzer, parse_cell_source
from ...value_types import BUILTIN_NAMES
from .._protocols import ShellProtocol
from .._trace import trace_event
from ..cache_key import statement_source_hash
from ..cache_status import CacheStatus
from ..lineage_formula import bound_names
from ..lineage_store import statement_tag
from ..statement.derivation_edges import shared_object_partners
from ..tracking_state import TrackingState
from ..unnamed_reads import cell_reads_names_unseen
from ._types import (
    CellCheck,
    ClassificationResult,
    SimulationResult,
    TraceEntry,
    cell_holds_statement,
    normalize_stmt,
    statements_of,
)
from .cache_restore import CacheRestorer
from .changed_below import held_objects, warn_changed_below
from .library_rules import self_call_resets_lineage
from .loop_rules import LoopRules
from .simulated_callables import SimulatedCallables
from .unsaved_edits import UnsavedEdits
from .virtual_lineage import VirtualLineage, copy_edges, statement_trace_codes

__all__ = ["MismatchClassifier"]

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=4096)
def import_only(stmt_code: str) -> bool:
    """Is *stmt_code* nothing but imports? Such a statement is re-run, never
    restored from the cache: a restored ``from helper import summary`` hands
    back the function object it bound when it was stored -- the RAM tier keeps
    functions by reference -- so after an edit to ``helper.py`` the pre-edit
    function came back, and everything keyed on it matched its pre-edit entry.
    Found as the intermittent ``test_a_from_import`` failure: it needs the
    import to be slow enough to have been stored, which a loaded machine made
    it, and which a helper doing real work at import time always is.
    """
    try:
        body = ast.parse(stmt_code).body
    except SyntaxError:
        return False
    return bool(body) and all(isinstance(node, ast.Import | ast.ImportFrom) for node in body)


@dataclass
class _Mismatch:
    """One variable whose live lineage differs from the simulated one."""

    var_name: str
    actual_lineage: str
    final_virtual_hash: str
    sim: SimulationResult
    check: CellCheck
    broken_vars: set[str]

    @property
    def required(self) -> bool:
        """The checked cell reads it."""
        return bool(self.check.required_inputs) and self.var_name in self.check.required_inputs

    @property
    def cell_output(self) -> bool:
        """The checked cell writes it."""
        outputs = self.check.current_cell_outputs
        return bool(outputs) and self.var_name in outputs


@dataclass
class _BackwardScan:
    """Progress of one backward scan over the trace."""

    needed: set[str]
    """Names still to be produced by a statement above."""

    resolved: set[str] = field(default_factory=set)
    """Names already produced by a scheduled or restored statement."""

    run: list[int] = field(default_factory=list)
    """Trace indices scheduled to re-run, in the order found."""


class MismatchClassifier:
    """Phase 2 of NotebookSimulator: classify broken / tainted variables.

    Re-simulates a cell through the :class:`VirtualLineage` it is given and
    restores through the :class:`CacheRestorer`. A lineage reset goes to
    ``TrackingState`` at once, so the names classified after it see it.
    """

    def __init__(
        self,
        shell: ShellProtocol,
        tracking_state: TrackingState,
        *,
        simulation: VirtualLineage,
        restorer: CacheRestorer,
        loop_rules: LoopRules,
        unsaved_edits: UnsavedEdits,
        callables: SimulatedCallables,
    ) -> None:
        self.shell = shell
        self.tracking_state = tracking_state
        self.simulation = simulation
        self.restorer = restorer
        self.loop_rules = loop_rules
        self.unsaved_edits = unsaved_edits
        self.callables = callables
        #: ``(cell, name, statement)`` already reported as NOTEBOOK-CHANGED-BELOW.
        self._warned_changed_below: set[tuple[int, str, str]] = set()

    def _check_loop_var_inputs_changed(
        self,
        var_name: str,
        input_lineages_for_var: dict[str, str],
        vars_derived_from_loops: set[str],
        loop_target_vars: set[str],
    ) -> bool:
        """Return True if any non-loop data input for *var_name* has changed lineage."""
        for inp_name, expected_lineage in input_lineages_for_var.items():
            if inp_name in vars_derived_from_loops:
                continue  # Skip other loop-derived vars (their lineages are inherently mismatched)
            if inp_name in loop_target_vars:
                continue  # Skip loop iteration vars (e.g., 'x' in 'for x in data')
            actual_inp_lineage = self.tracking_state.variable_lineage.get(inp_name)
            if actual_inp_lineage and actual_inp_lineage != expected_lineage:
                logger.debug(
                    "[UPSTREAM_DEBUG] Loop input '%s' lineage changed: virtual=%s, actual=%s",
                    inp_name,
                    expected_lineage[:8],
                    actual_inp_lineage[:8],
                )
                return True
        return self._built_on_an_older_input(var_name, vars_derived_from_loops, loop_target_vars)

    def _built_on_an_older_input(
        self,
        var_name: str,
        vars_derived_from_loops: set[str],
        loop_target_vars: set[str],
    ) -> bool:
        """True when *var_name*, or a loop-derived value it was built from, was
        built on an input that has been rebuilt since.

        The input check above compares simulated lineages with live ones, and a
        loop-derived chain agrees with itself there even when nothing in it was
        re-run: after the sweep re-ran on edited data, ``best = pick(sweep)``
        and ``best_scores = f(best)`` still looked current.
        What each value was built from is recorded when it ran, so
        compare that with the live lineage instead. Walks the loop-derived
        inputs only; everything else gets the lineage checks.
        """
        # A function or class reads the globals it names when it RUNS, so it
        # holds no copy of them to go stale. `def draw_importance(ax)` records
        # `results` among its inputs; taking that as "built on an older results"
        # rebuilt the chart functions after the comparison cell re-ran, with
        # `results = {}` and not the loop that fills it: UpstreamStateError,
        # 'logreg', on a run order with no edit. A VALUE computed by
        # calling one is still walked through it: `best = score(1)` read `rows`.
        user_ns = self.shell.user_ns
        if instance_of(user_ns.get(var_name), (types.FunctionType, type)):
            return False
        seen: set[str] = set()
        todo = [var_name]
        while todo:
            name = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            for inp, built_on in (self.tracking_state.executed_input_lineages.get(name) or {}).items():
                if inp == name or inp in loop_target_vars:
                    continue
                live = self.tracking_state.variable_lineage.get(inp)
                if live is not None and live != built_on:
                    trace_event(
                        "built_on_older_input",
                        var=var_name,
                        via=name,
                        input=inp,
                        built_on=str(built_on)[:12],
                        live=str(live)[:12],
                    )
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "[UPSTREAM_DEBUG] '%s' was built on an older '%s' (%s, now %s)",
                            name,
                            inp,
                            str(built_on)[:8],
                            live[:8],
                        )
                    return True
                if inp in vars_derived_from_loops:
                    todo.append(inp)
        return False

    def _collect_non_module_inputs(
        self,
        stmt_inputs: list[str],
        virtual_modules: set[str],
    ) -> set[str]:
        """Return the subset of *stmt_inputs* that are data variables (not modules)."""
        data_inputs: set[str] = set()
        for inp in stmt_inputs:
            if inp in virtual_modules:
                continue
            val = self.shell.user_ns.get(inp)
            if val is not None and issubclass(type(val), types.ModuleType):
                continue
            data_inputs.add(inp)
        return data_inputs

    def _find_mismatched_data_inputs(
        self,
        var_name: str,
        data_inputs: set[str],
        sim: SimulationResult,
    ) -> set[str]:
        """Return data inputs whose virtual and actual lineages differ."""
        mismatched: set[str] = set()
        for inp in data_inputs:
            if inp == var_name:
                continue  # skip self-referential input (e.g., df['x'] = f(df))
            if inp in sim.vars_derived_from_loops:
                continue  # loop-derived, expected mismatch
            if inp in sim.loop_target_vars:
                continue  # loop iteration target, expected mismatch
            if (
                inp in sim.virtual_lineage
                and inp in self.tracking_state.variable_lineage
                and sim.virtual_lineage[inp] != self.tracking_state.variable_lineage[inp]
            ):
                mismatched.add(inp)
        return mismatched

    def _check_code_matches_loop_trust(self, var_name: str, last_stmt_for_var: str, sim: SimulationResult) -> bool:
        """Return True if var_name should be trusted in-memory when code matches trace.

        Called only when upstream_has_modifications is False and loop-derived
        check applies.  Checks that no non-loop data inputs have a lineage
        mismatch.
        """
        try:
            stmt_inputs, _ = CodeAnalyzer.analyze_code_block(last_stmt_for_var)
            data_inputs = self._collect_non_module_inputs(stmt_inputs, sim.virtual_modules)
            mismatched_inputs = self._find_mismatched_data_inputs(var_name, data_inputs, sim)
            if not mismatched_inputs:
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "[UPSTREAM_DEBUG]   -> Code matches, required input '%s' mismatch due to "
                        "loop-derived inputs %s. "
                        "Trusting in-memory value (upstream unchanged).",
                        var_name,
                        data_inputs & sim.vars_derived_from_loops,
                    )
                return True
        except (KeyError, ValueError, TypeError):
            logger.debug("[UPSTREAM] Failed to check loop-derived inputs for '%s'", var_name)
        return False

    def _check_var_extension_valid(
        self,
        var_name: str,
        actual_lineage: str,
        sim: SimulationResult,
        notebook_cells: list[str],
    ) -> bool:
        """Return True if the in-memory value is a valid downstream extension."""
        if var_name not in self.tracking_state.executed_cell_codes:
            return False
        mem_code = self.tracking_state.executed_cell_codes[var_name]
        if not self.unsaved_edits.is_valid_extension(
            mem_code, actual_lineage, sim.virtual_lineage, required_dependency=var_name
        ):
            return False
        if sim.upstream_has_modifications:
            code_still_in_notebook = self.unsaved_edits.code_exists_in_notebook(mem_code, notebook_cells)
            if code_still_in_notebook:
                logger.debug("[UPSTREAM_DEBUG]   -> Valid extension (code still exists in notebook), keeping")
                return True
            logger.debug(
                "[UPSTREAM_DEBUG]   -> Extension code no longer exists in notebook (modified/deleted upstream). Rejecting."
            )
            return False
        logger.debug("[UPSTREAM_DEBUG]   -> Valid extension (no upstream modifications), keeping")
        logger.debug("[UPSTREAM] Variable '%s' is a valid extension of notebook state. Keeping.", var_name)
        return True

    def _handle_mismatch_code_matches(
        self,
        var_name: str,
        last_stmt_for_var: str | None,
        sim: SimulationResult,
        check: CellCheck,
        result: ClassificationResult,
    ) -> bool:
        """Handle the code-matches-but-lineage-differs case.

        Returns True if the caller should stop processing this variable (either
        the variable was trusted or marked broken), False if processing should
        continue (code did not match).
        """
        if var_name not in self.tracking_state.executed_cell_codes:
            return False
        last_stmt_for_var_real = last_stmt_for_var
        if last_stmt_for_var_real is None:
            return False
        sim_code = normalize_stmt(last_stmt_for_var_real)
        mem_code = normalize_stmt(self.tracking_state.executed_cell_codes[var_name])
        if sim_code != mem_code:
            return False

        # Code matches simulation but lineage differs.
        required_inputs = check.required_inputs
        if (
            required_inputs
            and var_name in required_inputs
            and sim.vars_derived_from_loops
            and not sim.upstream_has_modifications
            and not result.loop_derived_trust_overridden
        ):
            if self._check_code_matches_loop_trust(var_name, last_stmt_for_var_real, sim):
                return True
            logger.debug(
                "[UPSTREAM_DEBUG]   -> Code matches but '%s' is a REQUIRED INPUT with lineage mismatch. Marking as broken.",
                var_name,
            )
            logger.debug(
                "[UPSTREAM] Variable '%s' is a required input with lineage mismatch. Must re-execute.", var_name
            )
            result.broken_vars.add(var_name)
            return True
        # For non-required variables, trust the memory
        logger.debug(
            "[UPSTREAM_DEBUG]   -> Lineage mismatch but Code Matches trace (%s). Assuming valid extension due to cache miss. Keeping.",
            var_name,
        )
        logger.debug("[UPSTREAM] Variable '%s' mismatch but code matches trace. Keeping.", var_name)
        return True

    def _classify_one_broken_var(
        self,
        var_name: str,
        sim: SimulationResult,
        check: CellCheck,
        result: ClassificationResult,
        loop_var_input_lineages: dict[str, dict[str, str]],
    ) -> None:
        """Classify a single variable and add it to ``result.broken_vars`` if needed."""
        vars_derived_from_loops = sim.vars_derived_from_loops
        vars_mutated_by_loops = sim.vars_mutated_by_loops
        simulation_trace_codes = result.trace_codes
        # Skip loop-derived vars when upstream is unchanged AND producing code
        # is on disk (not overridden by unsaved edit). FAST MODE can't track
        # per-iteration lineage, so we trust in-memory state.
        # ...unless a file behind it changed: nothing upstream shows that, and
        # trusting memory then serves the value read from the old file.
        if (
            var_name in vars_derived_from_loops
            and not sim.upstream_has_modifications
            and not result.loop_derived_trust_overridden
            and var_name not in sim.vars_with_stale_files
        ):
            # Don't trust if the variable was overwritten by a downstream cell.
            # Check that executed_cell_codes for this var matches an upstream statement.
            overwritten_downstream = False
            exec_code = self.tracking_state.executed_cell_codes.get(var_name)
            if exec_code and simulation_trace_codes is not None:
                # A reassignment accumulator (``total = total + b``) is produced by
                # a per-iteration body statement, so its recorded code carries the
                # ``# __iteration_context__:`` marker while the simulation
                # trace codes are stored stripped. Strip it here too (mirroring
                # check_loop_derived_trust_override) or the marked code never
                # matches and the accumulator is falsely treated as overwritten
                # downstream, defeating the loop trust.
                normalized_exec_code = strip_markers(exec_code).strip()
                if exec_code not in simulation_trace_codes and normalized_exec_code not in simulation_trace_codes:
                    overwritten_downstream = True
                    logger.debug(
                        "[UPSTREAM_DEBUG] NOT trusting loop-derived '%s' — "
                        "executed code '%.40s' not in upstream simulation",
                        var_name,
                        exec_code,
                    )
                elif _rebound_below(var_name, normalized_exec_code, sim.trace):
                    # Made by a statement above that a later one above rebinds
                    # anew, and that one has not run since: a run from the top
                    # hands the cell the later binding. A frame built in a
                    # loop, then `df = pd.DataFrame({'time': ...})` in a cell
                    # below it, then the loop cell run again: the cell under
                    # both read the loop's frame.
                    overwritten_downstream = True

            if not overwritten_downstream:
                input_lineages_for_var = loop_var_input_lineages.get(var_name, {})
                inputs_changed = self._check_loop_var_inputs_changed(
                    var_name,
                    input_lineages_for_var,
                    vars_derived_from_loops,
                    sim.loop_target_vars,
                )
                if not inputs_changed:
                    if logger.isEnabledFor(logging.DEBUG):
                        source = (
                            "directly mutated by loop"
                            if var_name in vars_mutated_by_loops
                            else "transitively derived from loop mutation"
                        )
                        logger.debug(
                            "[UPSTREAM_DEBUG] Skipping mismatch check for '%s' - %s, trusting in-memory state (upstream unchanged, inputs consistent)",
                            var_name,
                            source,
                        )
                    return
                if logger.isEnabledFor(logging.DEBUG):
                    source = (
                        "directly mutated by loop"
                        if var_name in vars_mutated_by_loops
                        else "transitively derived from loop mutation"
                    )
                    logger.debug(
                        "[UPSTREAM_DEBUG] NOT trusting '%s' (%s) — loop input lineage changed, will check lineage",
                        var_name,
                        source,
                    )

        actual_lineage = self.tracking_state.variable_lineage[var_name]
        virtual_lineage = sim.virtual_lineage
        if var_name not in virtual_lineage:
            logger.debug(
                "[UPSTREAM_DEBUG] Variable '%s' is in memory but not in virtual state (downstream or external)",
                var_name,
            )
            return

        final_virtual_hash = virtual_lineage[var_name]
        if actual_lineage != final_virtual_hash and self._magic_bound(var_name, sim):
            # Its producer above is not what made it: a magic changed it after.
            result.stale_magic_vars.add(var_name)
            return
        if actual_lineage == final_virtual_hash:
            if var_name in result.tainted_vars:
                logger.debug(
                    "[UPSTREAM_DEBUG] Lineage matches for '%s' but tainted by upstream mismatch. Marking broken.",
                    var_name,
                )
                result.broken_vars.add(var_name)
            elif var_name in sim.vars_with_stale_files:
                # A file behind it has other content under the same size and
                # mtime (`cp -p`, `rsync -t`): the lineage folds those, so it
                # matches, but the entry's content check says the file moved.
                logger.debug(
                    "[UPSTREAM_DEBUG] Lineage matches for '%s' but a file behind it changed. Marking broken.",
                    var_name,
                )
                result.broken_vars.add(var_name)
            return

        self._handle_lineage_mismatch(var_name, actual_lineage, final_virtual_hash, sim, check, result)

    def _handle_mismatch_prereqs(
        self,
        var_name: str,
        actual_lineage: str,
        final_virtual_hash: str,
        sim: SimulationResult,
        check: CellCheck,
        broken_vars: set[str],
    ) -> bool:
        """Settle a lineage mismatch by the first of the rules below that applies.

        Returns True if the caller should stop processing this variable
        (it was already handled — marked broken, kept, or lineage reset).
        """
        mismatch = _Mismatch(var_name, actual_lineage, final_virtual_hash, sim, check, broken_vars)
        return any(
            rule(mismatch)
            for rule in (
                self._own_call_explains_lineage,
                self._reject_read_only_input,
                self._rebuild_after_a_gone_change,
                self._keep_valid_extension,
                self._rerun_on_stale_files,
                self._rerun_single_unit_loop_output,
                self._reset_downstream_advancement,
            )
        )

    def _own_call_explains_lineage(self, m: _Mismatch) -> bool:
        """A required input whose last change was a call on itself that
        leaves its value current (``library_rules.SELF_CALL_LINEAGE_RESETS``):
        reset its lineage to the simulated one.

        Such a call puts its receiver among the statement's outputs but binds
        no name, so the receiver is not a current-cell output and would
        otherwise be rejected below as a read-only input, rebuilding the value
        every time the cell ran again. The reset is cheap and keeps the key
        stable across re-runs. Only while the call would read what it read
        when it ran (`_self_call_reads_the_same`): after a changed data
        file, a reloaded helper or an edited cell moved ``X``, the fit
        ``model.fit(X, y)`` made is stale and must be made again.
        """
        if not m.required:
            return False
        last_code = self.tracking_state.executed_cell_codes.get(m.var_name)
        if not self_call_resets_lineage(m.var_name, last_code, self.shell.user_ns.get(m.var_name)):
            return False
        if not self._self_call_reads_the_same(m, last_code):
            return False
        logger.debug(
            "[UPSTREAM_DEBUG]   -> '%s' was last changed by a call on itself that leaves it current. "
            "Resetting lineage from %s to virtual %s.",
            m.var_name,
            m.actual_lineage[:8],
            m.final_virtual_hash[:8],
        )
        self.tracking_state.lineage.reset_to(m.var_name, m.final_virtual_hash)
        return True

    def _self_call_reads_the_same(self, m: _Mismatch, last_code: str) -> bool:
        """Whether the call *last_code* that last changed *m*'s variable
        would read, run now, the versions it read when it ran.

        What it read is ``executed_input_lineages`` of the variable (``X``,
        ``y`` and ``model`` itself for ``model.fit(X, y)``); what it would
        read is the simulation's lineages at that call (its trace entry).
        Without such an entry, the inputs other than the receiver must hold
        their versions at the end of the simulation, and no cell above may
        have changed.
        """
        read = self.tracking_state.executed_input_lineages.get(m.var_name)
        if not read:
            return False
        code = normalize_stmt(last_code)
        entry = next(
            (e for e in reversed(m.sim.trace) if m.var_name in e.outputs and normalize_stmt(e.stmt_code) == code),
            None,
        )
        if entry is not None:
            now = entry.input_hashes or {}
            return all(now.get(name) == lineage for name, lineage in read.items())
        if m.sim.upstream_has_modifications:
            return False
        final = m.sim.virtual_lineage
        return all(final.get(name) == lineage for name, lineage in read.items() if name != m.var_name)

    def _reject_read_only_input(self, m: _Mismatch) -> bool:
        """A required input the cell does not write: a downstream mutation
        (``df['SMA'] = ...``) is rejected, and the input restored to its
        upstream state."""
        outputs = m.check.current_cell_outputs
        if not m.required or outputs is None or m.var_name in outputs:
            return False
        logger.debug(
            "[UPSTREAM_DEBUG]   -> '%s' is a READ-ONLY required input "
            "(not in current cell outputs). Rejecting downstream extension "
            "to force restoration to upstream state.",
            m.var_name,
        )
        m.broken_vars.add(m.var_name)
        # Rebuilt, it loses an in-place change a cell below made: say so.
        codes = self.tracking_state.executed_cell_codes
        cells, idx, warned = m.check.notebook_cells, m.check.current_cell_idx, self._warned_changed_below
        if not warn_changed_below(
            m.var_name, codes.get(m.var_name), cells, idx, warned, bound_at=self._bound_at(m.var_name)
        ):
            # Changed through what it holds: ``BIG.append(...)`` below, read
            # here through ``draw``'s default ``rows=BIG``.
            held, maybe = self._held_by(m.var_name)
            for name in sorted(held | maybe):
                warn_changed_below(
                    name,
                    codes.get(name),
                    cells,
                    idx,
                    warned,
                    through=m.var_name,
                    maybe=name not in held,
                    bound_at=self._bound_at(name),
                )
        return True

    def _bound_at(self, name: str) -> tuple[int | None, str | None]:
        """The cell whose run bound *name* last and the statement it ran
        there (``TrackingState.bound_in_cell``, ``bound_by``)."""
        return self.tracking_state.bound_in_cell.get(name), self.tracking_state.bound_by.get(name)

    def _held_by(self, name: str) -> tuple[set[str], set[str]]:
        """The variables whose object *name*'s object holds, by identity (a
        function holding ``BIG`` as its default, or in a closure cell a call
        rebound to it), and those it may hold: when the walk over it was cut
        short, the variables sharing an object with it (``derivation_edges``)
        that the walk did not find. A result sharing only elements with
        ``BIG`` is not held."""
        user_ns = self.shell.user_ns
        if name not in user_ns:
            return set(), set()
        ids, complete = held_objects(user_ns[name])
        held = {other for other, value in list(user_ns.items()) if other != name and id(value) in ids}
        if complete or not self.tracking_state.derivation_edges:
            return held, set()
        edges = self.tracking_state.derivation_edges
        found: set[str] = set()
        todo = [name]
        while todo:
            for partner in shared_object_partners(edges, todo.pop()):
                if partner != name and partner not in found:
                    found.add(partner)
                    todo.append(partner)
        return held, {other for other in found - held if other in user_ns}

    def _rebuild_after_a_gone_change(self, m: _Mismatch) -> bool:
        """A required input the cell also writes, last changed by a statement
        edited out of this cell (``df.loc[0, 'a'] = -1``): the text the cell
        last ran with held it (``TrackingState.cell_text_at``), and no cell
        holds it now. No run of the notebook as it stands makes the live
        value, so it is rebuilt before the cell runs. Kept, the cell copied
        or read the changed value and the check before the next cell rebuilt
        the input without it, leaving the copy behind. (A read-only input is
        rebuilt by ``_reject_read_only_input``.)"""
        if not (m.required and m.cell_output) or not self._edited_out_of_this_cell(m):
            return False
        logger.debug(
            "[UPSTREAM_DEBUG]   -> '%s' was last changed by a statement edited out of this cell. Marking broken.",
            m.var_name,
        )
        m.broken_vars.add(m.var_name)
        return True

    def _edited_out_of_this_cell(self, m: _Mismatch) -> bool:
        """Whether the statement that last changed *m*'s variable
        (``TrackingState.executed_cell_codes``) was in the text this cell last
        ran with and is in no cell now, the running one included."""
        last = self.tracking_state.executed_cell_codes.get(m.var_name)
        code = normalize_stmt(last) if last else ""
        before = self.tracking_state.cell_text_at.get(m.check.current_cell_idx)
        if not code or before is None or not cell_holds_statement(before, code):
            return False
        cells = list(m.check.notebook_cells or [])
        if m.check.cell_code:
            cells.append(m.check.cell_code)
        return not any(cell_holds_statement(cell, code) for cell in cells)

    def _keep_valid_extension(self, m: _Mismatch) -> bool:
        """The live value is a valid extension of the notebook's state."""
        return self._check_var_extension_valid(m.var_name, m.actual_lineage, m.sim, m.check.notebook_cells)

    def _rerun_on_stale_files(self, m: _Mismatch) -> bool:
        """A file behind the variable changed: rebuild it."""
        if m.var_name not in m.sim.vars_with_stale_files:
            return False
        logger.debug(
            "[UPSTREAM_DEBUG]   -> Variable '%s' has stale file dependencies. Forcing re-execution.", m.var_name
        )
        logger.debug("[UPSTREAM] Variable '%s' has stale file dependencies. Must re-execute.", m.var_name)
        m.broken_vars.add(m.var_name)
        return True

    def _rerun_single_unit_loop_output(self, m: _Mismatch) -> bool:
        """The cell's own ``while``/``with`` loop output with no lineage of its
        own (``LoopRules.single_unit_loop_self_modifies``): rebuild it.

        Its recorded lineage is ahead because the cell ran the loop, but the
        runtime's value-based loop lineage does not match the simulation's
        projection, so the downstream-advancement reset below would put the
        recorded lineage back to the cell-entry base. The stale-value guard
        would then see nothing to restore, and the loop would accumulate on top
        of its last result. Marked broken, its producer restores the
        cell-entry base and the loop starts from it. Scoped to a name the cell
        both reads and writes, so a downstream reader never triggers it.
        """
        if not (m.required and m.cell_output and self.loop_rules.single_unit_loop_self_modifies(m.var_name)):
            return False
        logger.debug(
            "[UPSTREAM_DEBUG]   -> '%s' is a no-lineage self-modifying "
            "output of a single-unit (while/with) loop. Marking broken so the "
            "loop recomputes from its cell-entry base on isolated re-run.",
            m.var_name,
        )
        m.broken_vars.add(m.var_name)
        return True

    def _reset_downstream_advancement(self, m: _Mismatch) -> bool:
        """A required input the cell also writes is ahead because the cell
        ran: reset its lineage to the simulated one.

        Only when the cell's own last run explains the gap. After an upstream
        edit the live value may be the cell's output built on the old
        upstream value, and keeping it would serve rows an edited filter
        removed: then it is rebuilt.
        """
        if not (m.required and m.cell_output):
            return False
        if m.sim.upstream_has_modifications and not self._current_cell_reproduces(
            m.var_name, m.actual_lineage, m.sim, m.check.cell_code
        ):
            logger.debug(
                "[UPSTREAM_DEBUG]   -> '%s' is written by the current cell, "
                "but re-running it on the edited upstream state does not give "
                "its live lineage. Marking broken.",
                m.var_name,
            )
            m.broken_vars.add(m.var_name)
            return True
        if statement_tag(self.shell.user_ns.get(m.var_name)) is None:
            # A value that carries no lineage (an array, a list): reset, it
            # passes for the cell's entry state, and only the cell's own
            # entry, served, puts that state back. Refused (``w -=
            # float(open(p).read())`` after ``p`` changed), the cell ran on
            # its own last output. Broken, the forward probe keeps it when
            # that entry is served, and the producers rebuild it otherwise.
            logger.debug(
                "[UPSTREAM_DEBUG]   -> '%s' is written by the current cell and carries no lineage. Marking broken.",
                m.var_name,
            )
            m.broken_vars.add(m.var_name)
            return True
        logger.debug(
            "[UPSTREAM_DEBUG]   -> '%s' is also an OUTPUT of the current cell. "
            "Lineage is ahead due to downstream advancement. "
            "Resetting lineage from %s to virtual %s.",
            m.var_name,
            m.actual_lineage[:8],
            m.final_virtual_hash[:8],
        )
        self.tracking_state.lineage.reset_to(m.var_name, m.final_virtual_hash)
        self._reset_moved_along(m)
        return True

    def _reset_moved_along(self, m: _Mismatch) -> None:
        """Reset with *m*'s variable, just reset for its downstream
        advancement, each variable sharing its object that is ahead only
        because the same changes moved it on: every move since the lineage
        the simulation gives it went through that object, under that name
        (`LineageStore.moved_only_through`). ``data`` holds the frame
        ``train = data['train']`` names: ``train['k'] = ...`` below moved
        both, and a run again of ``train['g'] = ...`` reset ``train`` alone,
        so the cell under it found ``data`` ahead of the cells above and
        rebuilt both from the top. Anything else that moved it (a change to
        another of its objects, a write of its own, a restore) leaves it to
        the rules that judge it as it was."""
        name = m.var_name
        value = self.shell.user_ns.get(name)
        if value is None:
            return
        through = frozenset({(name, id(value))})
        store = self.tracking_state.lineage
        recorded = self.tracking_state.variable_lineage
        virtual = m.sim.virtual_lineage
        required = m.check.required_inputs or ()
        seen = {name}
        todo = [name]
        while todo:
            for partner in sorted(shared_object_partners(self.tracking_state.derivation_edges, todo.pop())):
                if partner in seen:
                    continue
                seen.add(partner)
                before = virtual.get(partner)
                if (
                    partner in required
                    or before is None
                    or recorded.get(partner) in (None, before)
                    or partner not in self.shell.user_ns
                    or not store.moved_only_through(partner, before, through)
                ):
                    continue
                logger.debug(
                    "[UPSTREAM_DEBUG]   -> '%s' moved on only through '%s'. Resetting lineage from %s to virtual %s.",
                    partner,
                    name,
                    recorded[partner][:8],
                    before[:8],
                )
                store.reset_to(partner, before)
                todo.append(partner)

    def _current_cell_reproduces(
        self,
        var_name: str,
        actual_lineage: str,
        sim: SimulationResult,
        code: str | None,
    ) -> bool:
        """True when running the current cell (*code*) on the simulated
        cell-entry state gives *var_name* its live lineage -- the gap is the
        cell's own earlier run and nothing upstream. Simulated on copies;
        nothing is kept."""
        if not code:
            return True
        scratch = SimulationResult(
            virtual_lineage=dict(sim.virtual_lineage),
            virtual_modules=set(sim.virtual_modules),
            share_edges=copy_edges(sim.share_edges),
        )
        try:
            self.simulation.simulate_one_cell(scratch, -1, code)
        except Exception:  # noqa: BLE001 - cannot tell: treat as not reproduced
            logger.debug("[UPSTREAM] could not re-simulate the current cell for '%s'", var_name)
            return False
        return scratch.virtual_lineage.get(var_name) == actual_lineage

    def _handle_lineage_mismatch(
        self,
        var_name: str,
        actual_lineage: str,
        final_virtual_hash: str,
        sim: SimulationResult,
        check: CellCheck,
        result: ClassificationResult,
    ) -> None:
        """Handle a confirmed lineage mismatch for *var_name*."""
        logger.debug(
            "[UPSTREAM_DEBUG] Lineage mismatch for '%s': virtual=%s, actual=%s",
            var_name,
            final_virtual_hash[:8],
            actual_lineage[:8],
        )

        if self._handle_mismatch_prereqs(var_name, actual_lineage, final_virtual_hash, sim, check, result.broken_vars):
            return

        last_stmt_for_var = None
        for entry in reversed(sim.trace):
            if var_name in entry.outputs:
                last_stmt_for_var = entry.stmt_code
                break

        if self._handle_mismatch_code_matches(var_name, last_stmt_for_var, sim, check, result):
            return

        if check.required_inputs and var_name in check.required_inputs:
            logger.debug(
                "[UPSTREAM_DEBUG]   -> Required input mismatch and INVALID extension. Forcing strict restoration"
            )
            logger.debug("[UPSTREAM] Variable '%s' is a required input mismatch. Forcing strict restoration.", var_name)
        logger.debug(
            "[UPSTREAM] Variable '%s' is broken. Exp: %s, Act: %s", var_name, final_virtual_hash[:8], actual_lineage[:8]
        )
        result.broken_vars.add(var_name)

    def classify(self, sim: SimulationResult, check: CellCheck) -> ClassificationResult:
        """Pass 2: the names *check*'s cell reads that memory cannot be trusted for."""
        virtual_lineage = sim.virtual_lineage
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[UPSTREAM_DEBUG] Simulation complete. Virtual lineage keys: %s", list(virtual_lineage.keys()))
            logger.debug(
                "[UPSTREAM_DEBUG] Actual variable_lineage keys: %s", list(self.tracking_state.variable_lineage.keys())
            )
            logger.debug("[UPSTREAM_DEBUG] Simulation trace has %s statements", len(sim.trace))
            if sim.vars_mutated_by_loops:
                logger.debug("[UPSTREAM_DEBUG] Variables mutated by loops (trusted): %s", sim.vars_mutated_by_loops)

        required_inputs = check.required_inputs
        vars_to_check = {name for name in required_inputs or () if name in self.tracking_state.variable_lineage}

        trace_codes = self.simulation.build_simulation_trace_codes(sim.trace)
        tainted: set[str] = set()
        if not sim.upstream_has_modifications:
            tainted = self.unsaved_edits.compute_tainted_vars_from_unsaved_edits(
                virtual_lineage,
                sim.trace,
                trace_codes,
                check.current_cell_idx,
                check.notebook_cells,
            )
        result = ClassificationResult(
            broken_vars=set(),
            tainted_vars=tainted,
            trace_codes=trace_codes,
            loop_derived_trust_overridden=self.loop_rules.check_loop_derived_trust_override(
                sim.upstream_has_modifications,
                sim.vars_mutated_by_loops,
                trace_codes,
                own_texts=check.own_texts,
            ),
            texts_not_above=check.own_texts + tuple(check.notebook_cells[check.current_cell_idx + 1 :]),
        )
        loop_var_input_lineages = self.loop_rules.build_loop_var_input_lineages(
            sim.trace,
            sim.vars_derived_from_loops,
            virtual_lineage,
            sim.virtual_modules,
        )

        for var_name in vars_to_check:
            # A lineage reset it makes is seen by the names classified after it.
            self._classify_one_broken_var(var_name, sim, check, result, loop_var_input_lineages)

        # Only required inputs matter here; temporary intermediates can stay missing.
        # So do the globals the functions the cell calls read, when the
        # kernel does not hold them: a function reads them when called, so
        # they are rebuilt as the cells above this one leave them. Found
        # only through the ``def``, the ``K`` of ``def scaled`` came from the
        # ``K = 3`` beside it, not from the ``K = 6`` of a cell below it.
        self._check_missing_required_inputs(
            (required_inputs or set()) | self._absent_callee_reads(required_inputs, sim),
            virtual_lineage,
            sim.virtual_modules,
            result.broken_vars,
            result.stale_magic_vars,
        )
        self._repair_upstream_rerun_bindings(required_inputs, sim.trace, result.broken_vars)
        result.kept_sharers = self._rebuild_what_shares_a_rebuilt_object(
            result.broken_vars, sim.trace, check, sim=sim, tainted=result.tainted_vars
        )
        self._warn_held_changed_below(vars_to_check, check)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[UPSTREAM_DEBUG] Broken vars: %s", result.broken_vars)
            if not result.broken_vars:
                logger.debug("[UPSTREAM_DEBUG] No broken vars, nothing to re-execute")
        return result

    def _absent_callee_reads(self, required_inputs: set[str] | None, sim: SimulationResult) -> set[str]:
        """The globals the functions in *required_inputs* read when called
        that the kernel does not hold (`absent_callee_globals`)."""
        if not required_inputs:
            return set()
        return (
            self.callables.absent_callee_globals(set(required_inputs), sim.virtual_lineage, sim.virtual_modules)
            - required_inputs
        )

    def _warn_held_changed_below(self, inputs: set[str], check: CellCheck) -> None:
        """Say NOTEBOOK-CHANGED-BELOW for a function the cell reads that holds
        a variable a cell below changed in place, rebuilt or kept: the cell
        gets the function as the cells above leave it, without the change.
        ``rebind(BIG)`` set the ``nonlocal rows`` that ``draw`` reads, so
        ``BIG.append(...)`` below links nothing to ``draw``, and the rule
        that rebuilds ``draw`` need not be the one that says so. By identity;
        where the walk over the function was cut short, every variable a cell
        below changed in place is one it may hold. Only a variable last
        changed by a statement of a cell below is asked about."""
        cells, idx = check.notebook_cells, check.current_cell_idx
        if not cells or not 0 <= idx < len(cells) - 1:
            return
        user_ns = self.shell.user_ns
        # Only a function the cell reads can hold one; the look below,
        # every recorded variable against every cell below, is skipped
        # without one (it was a third of a trivial cell's run in a
        # 300-cell notebook).
        holders = [
            name for name in sorted(inputs) if instance_of(user_ns.get(name), (types.FunctionType, functools.partial))
        ]
        if not holders:
            return
        below = cells[idx + 1 :]
        codes = self.tracking_state.executed_cell_codes
        # Matched as a statement, not as text: the code is recorded unparsed
        # (``BIG[0] = 'x'``) and a cell below may write ``BIG[0] = "x"``.
        # Every cell below at once (``cell_holds_statement`` over each): source
        # holds no NUL, so no match spans two cells of the joined text.
        below_text = "\0".join(below)
        below_statements = frozenset().union(*map(statements_of, below))
        changed = set()
        for name, code in codes.items():
            if not code or name not in user_ns:
                continue
            statement = strip_markers(code).strip()
            if statement in below_text or statement in below_statements:
                changed.add(name)
        if not changed:
            return
        warned = self._warned_changed_below
        for name in holders:
            ids, complete = held_objects(user_ns.get(name))
            for other in sorted(changed - {name}):
                if id(user_ns[other]) in ids:
                    warn_changed_below(
                        other, codes.get(other), cells, idx, warned, through=name, bound_at=self._bound_at(other)
                    )
                elif not complete:
                    warn_changed_below(
                        other,
                        codes.get(other),
                        cells,
                        idx,
                        warned,
                        through=name,
                        maybe=True,
                        bound_at=self._bound_at(other),
                    )

    def _rebuild_what_shares_a_rebuilt_object(
        self,
        broken_vars: set[str],
        simulation_trace: list,
        check: CellCheck | None = None,
        *,
        sim: SimulationResult | None = None,
        tainted: set[str] | frozenset[str] = frozenset(),
    ) -> set[str]:
        """Add to *broken_vars* every variable that shares an object with one
        already in it, through the edges the runtime recorded
        (``TrackingState.derivation_edges``, either way: ``g =
        df.groupby('k')`` holds ``df``, ``head = big[:5]`` views ``big``,
        ``data = raw`` is ``raw``).

        A broken variable is rebuilt as a new object. Left alone, a variable
        that held the old one keeps it: after an edited loop changing ``df``
        in place and a run of that cell alone, ``g`` still grouped the frame
        from before. Rebuilt too, it is made again from the rebuilt value.

        When such a variable has no statement in the notebook to make it
        again (its cell was deleted, or it was bound by hand), rebuilding
        would leave it holding the old object: the variable and every broken
        one it shares an object with are then left as they are, and the cell
        runs on the live objects, as a plain kernel runs it.

        The edges have no direction, so the group reaches what the rebuilt
        variable only holds too: ``full = Pipeline([('pre', pre), ...])``
        rebuilt took ``pre`` along, and through it every model built on
        ``pre`` (``lin``, ``tree``) and their fits. With *sim*, a variable
        of the group is left live (`_kept_sharers`, returned) when the
        rebuild cannot touch its object: it was made and last changed above
        the first statement the rebuild can re-run, and it holds what the
        cells above leave it. Re-run, those statements reach its live object
        by name, so the rebuilt variable shares it as a plain Run All has
        them share it; a restore that would give it a new object instead is
        refused unless all that shares it is rebuilt (`backward_scan_pass`).
        A variable made after that statement, which may hold an object it
        makes, is rebuilt as before."""
        edges = self.tracking_state.derivation_edges
        if not edges or not broken_vars:
            return set()
        user_ns = self.shell.user_ns
        produced = {out for entry in simulation_trace or () for out in entry.outputs or ()}
        sharers: set[str] = set()
        in_cells: set[str] | None = None
        made_below = _made_below(self.tracking_state, user_ns, check)
        for root in sorted(broken_vars):
            if root not in broken_vars:
                continue
            group = {root}
            todo = [root]
            while todo:
                name = todo.pop()
                for partner in shared_object_partners(edges, name):
                    if partner not in group and partner in user_ns and partner not in made_below:
                        group.add(partner)
                        todo.append(partner)
            added = group - broken_vars
            if not added:
                continue
            orphans = {name for name in added if name not in produced}
            if orphans:
                if in_cells is None:
                    in_cells = _bound_in_cells(check)
                orphans -= in_cells
            if orphans:
                logger.debug(
                    "[UPSTREAM_DEBUG]   -> %s share an object with %s and have no producer above. Kept live.",
                    sorted(orphans),
                    sorted(group & broken_vars),
                )
                broken_vars -= group
                continue
            logger.debug(
                "[UPSTREAM_DEBUG]   -> %s share an object with rebuilt '%s'. Marking broken.", sorted(added), root
            )
            sharers |= added
            broken_vars |= added
        if sim is None or not sharers:
            return set()
        # Decided once every group is in: what the rebuild re-runs depends on
        # all of them.
        kept = self._kept_sharers(sharers & broken_vars, broken_vars, sim, tainted)
        if kept:
            logger.debug("[UPSTREAM_DEBUG]   -> %s made above what the rebuild re-runs. Kept live.", sorted(kept))
            broken_vars -= kept
        return kept

    def _kept_sharers(
        self, sharers: set[str], broken_vars: set[str], sim: SimulationResult, tainted: set[str] | frozenset[str]
    ) -> set[str]:
        """The variables of *sharers* (taken into *broken_vars* only for
        sharing an object with a rebuilt one) that the rebuild can leave
        live: each holds what the cells above leave it (`_live_as_above`),
        and is made and last changed by a statement above the first one the
        rebuild of the rest can re-run (`_first_rerun`); changed by a
        statement as the simulation has it, which moves its lineage on. Its object then
        predates every object the rebuild makes, so it holds none of them,
        and no statement of the rebuild changes it."""
        last_change: dict[str, int] = {}
        for i, changed in enumerate(what_each_statement_changes(sim.trace)):
            for name in changed:
                last_change[name] = i
        kept = {
            name for name in sharers if name in last_change and name not in tainted and self._live_as_above(name, sim)
        }
        while kept:
            first = self._first_rerun(broken_vars - kept, sim)
            if first is None:
                break
            still = {name for name in kept if last_change[name] < first}
            if still == kept:
                break
            # Rebuilt after all: what rebuilding it re-runs may reach further up.
            kept = still
        return kept

    def _live_as_above(self, name: str, sim: SimulationResult) -> bool:
        """Whether *name* is bound and holds what the cells above leave it:
        its lineage is the simulation's, no file behind it changed, and no
        loop or failed cell left it with a lineage memory is not trusted for."""
        if name not in self.shell.user_ns:
            return False
        live = self.tracking_state.variable_lineage.get(name)
        return (
            live is not None
            and live == sim.virtual_lineage.get(name)
            and name not in sim.vars_with_stale_files
            and name not in sim.vars_maybe_changed_by_loops
            and name not in sim.vars_left_by_failed_runs
        )

    def _first_rerun(self, needed: set[str], sim: SimulationResult) -> int | None:
        """The earliest trace index the backward scan can schedule to rebuild
        *needed*, taking every restore to fail: the scan's own walk, with an
        input taken as needed unless it is a module or builtin in memory or a
        name `_live_as_above`. More than the scan reads (it trusts a loop's
        output or an unsaved edit too), never less. None when nothing runs."""
        needed = set(needed)
        trace = sim.trace
        lineage = self.tracking_state.variable_lineage
        user_ns = self.shell.user_ns
        first = None
        for i in range(len(trace) - 1, -1, -1):
            entry = trace[i]
            outputs = set(entry.outputs or ())
            if not outputs & needed:
                continue
            first = i
            text_inputs, bound = CodeAnalyzer.analyze_code_block(entry.stmt_code)
            inputs = set(text_inputs) | set(entry.inputs or ())
            inputs |= self.callables.absent_callee_globals(
                inputs, sim.virtual_lineage, sim.virtual_modules
            ) | self.callables.stale_callee_globals(inputs, sim.virtual_lineage, sim.virtual_modules)
            for inp in inputs:
                if inp in sim.virtual_modules and inp in user_ns:
                    continue
                if inp in BUILTIN_NAMES and inp not in lineage:
                    continue
                if not self._live_as_above(inp, sim):
                    needed.add(inp)
            needed -= (outputs & set(bound)) - inputs
        return first

    def _restore_keeps_sharing(self, kept: set[str], scan: _BackwardScan):
        """The check `CacheRestorer.try_virtual_restore` asks of a restore
        that would bind the variables *holders* to new objects: when one is
        a variable the rebuild keeps live (*kept*), every variable sharing an
        object with it must come back with the restore or be rebuilt by the
        scan; else the restore is refused and the statement re-runs on the
        live object. Taken, the restore gives them new objects: they leave
        *kept*."""
        edges = self.tracking_state.derivation_edges
        user_ns = self.shell.user_ns

        def allowed(holders: set[str], outputs: set[str]) -> bool:
            held = holders & kept
            if not held:
                return True
            reach = set(held)
            todo = list(held)
            while todo:
                for partner in shared_object_partners(edges, todo.pop()):
                    if partner not in reach and partner in user_ns:
                        reach.add(partner)
                        todo.append(partner)
            if not reach <= holders | outputs | scan.needed | scan.resolved:
                return False
            kept.difference_update(held)
            return True

        return allowed

    def _magic_bound(self, name: str, sim: SimulationResult) -> bool:
        """Whether a magic is the last to bind or change *name* above
        (``magic_effects``): its producer above did not make what it holds,
        so it is never rebuilt from it."""
        return sim.virtual_lineage.get(name) in self.tracking_state.magic_lineages

    def _check_tainted_input_valid(self, inp: str, sim: SimulationResult, result: ClassificationResult) -> bool:
        """Return True if *inp* is an unsaved-edit input that should be trusted.

        This is called when inp has a lineage mismatch to decide if we can
        trust the in-memory value (produced by unsaved code) rather than
        cascading into the old disk code.
        """
        virtual_lineage = sim.virtual_lineage
        if inp not in virtual_lineage or inp not in self.tracking_state.variable_lineage:
            return False
        if self.tracking_state.variable_lineage[inp] == virtual_lineage[inp]:
            return False
        if sim.upstream_has_modifications:
            return False
        inp_producing_code = self.tracking_state.executed_cell_codes.get(inp)
        if inp_producing_code is None:
            return False
        normalized_inp_code = strip_markers(inp_producing_code).strip()
        return (
            normalized_inp_code not in result.trace_codes
            and self._ran_the_notebook_version(inp, sim.trace)
            and not self._bound_not_above(inp, normalized_inp_code, result)
        )

    @staticmethod
    def _bound_not_above(name: str, producing_code: str, result: ClassificationResult) -> bool:
        """Whether *producing_code*, the statement that last wrote *name*,
        binds it anew and is one of the running cell's or of a cell below it
        (`ClassificationResult.texts_not_above`).

        Such a value is no unsaved edit to a cell above: its producer above
        is what a statement above reads. Trusted as one, an edited cell
        rebinding ``t`` had ``df_new = df.drop(np.where(t == False)[0])``
        above it re-run on its own ``t``, a value neither a plain kernel nor
        a run from the top gives. A statement that only changes the value
        in place (``s = Sub()`` appending to ``Base.registry``) leaves the
        value the one the cells above made, and keeps it trusted."""
        if not producing_code or name not in (bound_names(producing_code) or ()):
            return False
        return any(cell_holds_statement(text, producing_code) for text in result.texts_not_above if text)

    @staticmethod
    def _reads_what_it_makes(name: str, producing_code: str, stmt_code: str) -> bool:
        """Whether *producing_code*, which bound *name*, an input of
        *stmt_code*, anew, reads a name *stmt_code* binds: it ran after it,
        so its value is no input from above the statement."""
        if not producing_code or name not in (bound_names(producing_code) or ()):
            return False
        try:
            reads, _ = CodeAnalyzer.analyze_code_block(producing_code)
            _, makes = CodeAnalyzer.analyze_code_block(stmt_code)
        except (SyntaxError, ValueError, RecursionError):
            return False
        return bool(set(reads) & set(makes))

    def _all_tainted_inputs_valid(
        self,
        stmt_code: str,
        sim: SimulationResult,
        result: ClassificationResult,
        read_lineages: dict[str, str] | None = None,
    ) -> bool:
        """Return True if all inputs for a tainted statement are available and fresh.

        *read_lineages* are the lineages the statement reads at its place in
        the notebook (its trace entry's ``input_hashes``). A live input must
        hold that version, not merely be present: the lineage at the end of
        the notebook cannot vouch for a name the notebook deletes or rebinds
        below the statement. ``m = clean.merge(...)``, ``m['hour'] = ...``,
        ``del m`` in one cell: a repair from below re-ran the first two and
        not the ``del``, so an ``m`` built from the old ``clean`` stayed live.
        After the next edit, the repair re-ran ``m['hour'] = ...`` on that
        ``m`` without the merge above it, and every result below was built
        from the cleaning the user had replaced.
        """
        virtual_lineage = sim.virtual_lineage
        read_lineages = read_lineages or {}
        stmt_inputs_check, _ = CodeAnalyzer.analyze_code_block(stmt_code)
        for inp in stmt_inputs_check:
            if inp in sim.virtual_modules:
                if inp in self.shell.user_ns:
                    continue
                return False
            # Skip genuine builtins, but NOT a user variable that shadows a
            # builtin name (``sum = 10``) — such a name IS tracked in
            # variable_lineage and must have its freshness checked.
            if inp in BUILTIN_NAMES and inp not in self.tracking_state.variable_lineage:
                continue
            if inp not in self.shell.user_ns:
                return False
            if self._check_tainted_input_valid(inp, sim, result) and not self._reads_what_it_makes(
                inp, strip_markers(self.tracking_state.executed_cell_codes.get(inp) or "").strip(), stmt_code
            ):
                logger.debug(
                    "[UPSTREAM] Input '%s' has different lineage but produced "
                    "by unsaved edit (code not on disk). Trusting in-memory value.",
                    inp,
                )
                continue
            if (
                inp in virtual_lineage
                and inp in self.tracking_state.variable_lineage
                and self.tracking_state.variable_lineage[inp] != virtual_lineage[inp]
            ):
                logger.debug(
                    "[UPSTREAM] Tainted stmt input '%s' has stale lineage (actual=%s, virtual=%s). Cascading.",
                    inp,
                    self.tracking_state.variable_lineage[inp][:8],
                    virtual_lineage[inp][:8],
                )
                return False
            read = read_lineages.get(inp)
            if read is not None and self.tracking_state.variable_lineage.get(inp) != read:
                logger.debug(
                    "[UPSTREAM] Tainted stmt input '%s' is not the version it reads (actual=%s, read=%s). Cascading.",
                    inp,
                    str(self.tracking_state.variable_lineage.get(inp))[:8],
                    read[:8],
                )
                return False
        return True

    def _resolve_tainted_stmt(
        self,
        i: int,
        stmt_code: str,
        outputs: set[str],
        needed_outputs_pre: set[str],
        sim: SimulationResult,
        result: ClassificationResult,
        scan: _BackwardScan,
    ) -> bool:
        """Schedule a tainted statement whose inputs are all in memory.

        True when it was scheduled; False when its inputs need cascading.
        """
        if self._all_tainted_inputs_valid(stmt_code, sim, result, sim.trace[i].input_hashes):
            scan.run.append(i)
            scan.needed.difference_update(outputs)
            scan.resolved.update(outputs - needed_outputs_pre)
            logger.debug("[UPSTREAM] Tainted stmt scheduled (inputs in memory): %s...", stmt_code[:60])
            return True
        logger.debug("[UPSTREAM] Tainted stmt, inputs missing, cascading: %s...", stmt_code[:60])
        return False

    def _ran_the_notebook_version(self, inp: str, trace: list[TraceEntry]) -> bool:
        """Whether the value *inp* holds, built by code that is not in the
        notebook, can be an edit the user ran and has not saved: the kernel
        has run the statement of the notebook that writes *inp* last above
        the cell, and the value is not one the upstream check built.

        A value built by code that is not in the notebook is trusted as an
        unsaved edit: the user changed a cell, ran it and has not saved. Then
        the saved version ran before it, so it is in the variable's history.
        The other way round it is not: an edit that was saved but never run
        leaves the old value in memory, and trusting it served it. A user edited
        ``models = {...}`` and ran a cell that needed only the edited function,
        then one whose back-test loop reads ``models``: the loop re-ran on the
        dict the old statement had built (silent; old and new code agreed).

        The saved version is the notebook's last writer of the name, not
        any statement that writes it. With ``x = 1`` / ``x = x + 100`` and
        the second edited to ``x = x + 200`` and saved, ``x = 1`` is in the
        history of ``x`` and the edited statement is not: taken as the
        saved version having run, the ``x`` the old code left was trusted
        and the cell below computed from it. A loop or branch that changes
        the name in place leaves no record of its own (the name's history
        holds what its body statements bind), so the writer above it
        answers for it.

        A value the upstream check itself ran again or restored
        (`TrackingState.rebuilt_by_check`) came from the notebook's text as
        it was then, so it is never an unsaved edit.
        """
        state = self.tracking_state
        history = state.executed_cell_hashes.get(inp)
        if not history:
            return False
        built = state.rebuilt_by_check.get(inp)
        if built is not None and built == state.variable_lineage.get(inp):
            return False
        for entry in reversed(trace):
            if inp not in entry.outputs:
                continue
            codes = statement_trace_codes(entry.stmt_code)
            if any(statement_source_hash(code) in history for code in codes):
                return True
            if len(codes) == 1:
                return False  # a plain statement: it has not run
        return False

    def _check_inp_lineage_skip(self, inp: str, sim: SimulationResult, result: ClassificationResult) -> bool:
        """Return True if *inp* should be skipped based on lineage/unsaved-edit checks."""
        virtual_lineage = sim.virtual_lineage
        if inp not in self.tracking_state.variable_lineage or inp not in virtual_lineage:
            return False
        if self.tracking_state.variable_lineage[inp] == virtual_lineage[inp]:
            # Not when a file behind it has other content under the same size
            # and mtime: the lineage cannot show that (`_classify_one_broken_var`).
            if inp in self.shell.user_ns and inp not in sim.vars_with_stale_files:
                logger.debug("[UPSTREAM] Input '%s' already valid in memory (lineage matches virtual). Skipping.", inp)
                return True
            return False
        # Lineage mismatch — check for unsaved edit
        if sim.upstream_has_modifications or inp not in self.shell.user_ns:
            return False
        inp_prod_code = self.tracking_state.executed_cell_codes.get(inp)
        if inp_prod_code is None:
            return False
        norm_code = strip_markers(inp_prod_code).strip()
        if (
            norm_code not in result.trace_codes
            and self._ran_the_notebook_version(inp, sim.trace)
            and not self._bound_not_above(inp, norm_code, result)
        ):
            logger.debug(
                "[UPSTREAM] Input '%s' lineage mismatch but produced by unsaved edit. Trusting in-memory.", inp
            )
            return True
        return False

    def _should_add_input_to_needed(
        self,
        inp: str,
        sim: SimulationResult,
        result: ClassificationResult,
        needed_vars: set[str],
    ) -> bool:
        """Return True if *inp* should be added to *needed_vars* during cascade.

        Handles module, builtin, lineage-matching, unsaved-edit, and loop-derived
        special cases.  Side-effect: may add *inp* to *needed_vars* for modules.
        """
        if inp in sim.virtual_modules:
            if inp not in self.shell.user_ns:
                needed_vars.add(inp)
                logger.debug(
                    "[UPSTREAM] Module '%s' is in virtual_modules but NOT in memory. Scheduling re-import.", inp
                )
            return False  # handled (either added or skipped)
        # A user variable shadowing a builtin name (``sum = 10``) is tracked in
        # variable_lineage — fall through to the real freshness checks so its
        # producer is scheduled when stale, instead of assuming it is a builtin
        # that is always available.
        if inp in BUILTIN_NAMES and inp not in self.tracking_state.variable_lineage:
            return False
        if self._magic_bound(inp, sim):
            if self.tracking_state.variable_lineage.get(inp) != sim.virtual_lineage[inp]:
                result.stale_magic_vars.add(inp)
            return False
        if self._check_inp_lineage_skip(inp, sim, result):
            return False
        if (
            inp in sim.vars_derived_from_loops
            and not sim.upstream_has_modifications
            and not result.loop_derived_trust_overridden
        ):
            if inp in self.shell.user_ns and not self._built_on_an_older_input(inp, sim.vars_derived_from_loops, set()):
                logger.debug("[UPSTREAM] Input '%s' is loop-derived and code matches disk. Trusting in-memory.", inp)
                return False
            logger.debug("[UPSTREAM] Input '%s' is loop-derived but NOT in memory. Scheduling re-execution.", inp)
        return True

    def _cascade_failed_restore_inputs(
        self,
        i: int,
        stmt_code: str,
        outputs: set[str],
        needed_outputs: set[str],
        restored_vars: set[str],
        sim: SimulationResult,
        result: ClassificationResult,
        scan: _BackwardScan,
        trace_inputs: set[str] | None = None,
    ) -> None:
        """Schedule *stmt* for re-execution and cascade its unresolved inputs:
        what its text reads, and the rest of *trace_inputs* (a local module it
        changes in place without naming it)."""
        scan.run.append(i)
        stmt_inputs, bound = CodeAnalyzer.analyze_code_block(stmt_code)
        if trace_inputs:
            stmt_inputs = [*stmt_inputs, *sorted(set(trace_inputs) - set(stmt_inputs))]
        # A callee's globals are inputs too, once the statement runs; the ones
        # missing from the kernel must be rebuilt first (absent_callee_globals),
        # and so must the ones the simulation gave another lineage
        # (stale_callee_globals).
        callee_names = self.callables.absent_callee_globals(
            set(stmt_inputs), sim.virtual_lineage, sim.virtual_modules
        ) | self.callables.stale_callee_globals(set(stmt_inputs), sim.virtual_lineage, sim.virtual_modules)
        for inp in [*stmt_inputs, *sorted(callee_names - set(stmt_inputs))]:
            if inp in scan.resolved or inp in scan.needed:
                continue
            if self._should_add_input_to_needed(inp, sim, result, scan.needed):
                scan.needed.add(inp)

        # Only a name the statement binds is made by it. One it changes
        # without naming it -- through memory it shares with a name it does
        # name (``m.fit(X, y)`` with ``y = data['churn'].to_numpy()`` changes
        # ``data``) or a callee's write to a global in place -- is changed
        # from what it held: it stays needed, and the scan goes on to the
        # statements that made it. Taken as made by ``m.fit``, ``data`` was
        # rebuilt from the cleaning cell's old output after an edit to its
        # filter.
        outputs_only = (outputs & set(bound)) - set(stmt_inputs)
        if outputs_only:
            removed = outputs_only & scan.needed
            if removed:
                scan.needed -= removed
                scan.resolved.update(removed)
                logger.debug("[UPSTREAM] Scheduled stmt [%s] will produce %s. Removing from needed_vars.", i, removed)
        logger.debug(
            "[UPSTREAM] Virtual Restore FAILED for: %s. Needed: %s, Restored: %s",
            stmt_code[:40],
            needed_outputs,
            restored_vars,
        )

    def backward_scan_pass(
        self, sim: SimulationResult, result: ClassificationResult, *, with_outputs: bool = False
    ) -> tuple[list[int], list[dict], float]:
        """Scan the simulation trace backwards to build the re-execution schedule.

        Returns (stmts_to_run_indices, restored_statements_info, total_restore_time).
        With *with_outputs*, each restored statement's info carries what it
        showed when it ran (``stdout``, ``stderr``, ``rich_outputs``), for the
        cell being run to show again; a repair of the cells above shows none.
        """
        trace = sim.trace
        scan = _BackwardScan(needed=set(result.broken_vars))
        restored_statements_info: list[dict] = []

        stmt_positions = {entry.stmt_code: i for i, entry in enumerate(trace)}
        total_restore_time = 0.0
        #: Names a statement further down the trace than the one at hand
        #: binds or changes: what they hold now is that statement's, so a
        #: restore here leaves them unless the scan still needs them (as the
        #: input of a statement below that runs again).
        bound_below: set[str] = set()
        holders_allowed = self._restore_keeps_sharing(result.kept_sharers, scan) if result.kept_sharers else None

        for i in range(len(trace) - 1, -1, -1):
            entry = trace[i]
            stmt_code, outputs = entry.stmt_code, entry.outputs
            later = set(bound_below)
            bound_below.update(outputs)

            if not any(out in scan.needed for out in outputs):
                continue

            needed_outputs_pre = outputs.intersection(scan.needed)
            restored_vars: set[str] = set()
            restore_time = 0.0
            saved_time = 0.0
            if needed_outputs_pre & result.tainted_vars:
                if self._resolve_tainted_stmt(i, stmt_code, outputs, needed_outputs_pre, sim, result, scan):
                    continue
            elif not import_only(stmt_code):  # an import is re-run, never restored: see `import_only`
                restored_vars, restore_time, saved_time = self.restorer.try_virtual_restore(
                    stmt_code,
                    outputs,
                    entry.inputs,
                    entry.input_hashes,
                    sim.virtual_modules,
                    expected_lineages=entry.stored_lineages or entry.produced_lineages,
                    final_lineages=entry.produced_lineages if entry.stored_lineages else None,
                    keep=(outputs & later) - scan.needed,
                    holders_allowed=holders_allowed,
                )
            total_restore_time += restore_time

            needed_outputs = outputs.intersection(scan.needed)
            if needed_outputs and needed_outputs.issubset(restored_vars):
                logger.debug("[UPSTREAM] Virtual Restore SUCCESS for: %s", stmt_code[:40])
                restored_statements_info.append(
                    {
                        "code": stmt_code,
                        "restored_vars": list(restored_vars),
                        "status": CacheStatus.RESTORED,
                        "is_upstream": True,
                        "source": "DISK",
                        "saved_time": saved_time,
                        "total_time": restore_time + sim.stmt_lookup_times.get(stmt_code, 0.0),
                        "position": stmt_positions.get(stmt_code, 999999),
                        **(self.restorer.last_outputs if with_outputs else {}),
                    }
                )
                scan.needed.difference_update(restored_vars)
                scan.resolved.update(restored_vars)
            else:
                self._cascade_failed_restore_inputs(
                    i, stmt_code, outputs, needed_outputs, restored_vars, sim, result, scan, entry.inputs
                )

        return scan.run, restored_statements_info, total_restore_time

    def _needs_lineage_repair(self, var_name: str, utility_vars: set[str]) -> bool:
        """True when *var_name* is in memory but was bound before cash was listening.

        A name bound in the ``%cash_on`` cell by a statement that could have
        read something (``df = pd.read_parquet(...)``) has no runtime lineage.
        ``NotebookSimulator._adopt_untracked_names`` gives one only to bindings
        that provably read nothing, because adopting a lineage for a load
        leaves nothing that knows it came from a file; it lists the others in
        ``TrackingState.rerun_bindings``. Without a repair, every statement
        reading such a name was refused as "Input variable missing lineage",
        run after run, until some other cell happened to trigger one.

        Scheduling the binding to re-run IS the repair: under tracking it gets
        its lineage and its file dependencies and is keyed like any other
        statement, so after a restart the re-run is a restore -- what Restart
        & Run All would do with it.

        Only for those names, and once each. The first version repaired ANY
        in-memory name without a lineage, and that includes a from-import
        whose lineage the module invalidator dropped after an edit precisely
        so its readers recompute: re-running the import put a lineage back
        that keyed them like before the edit, and they were served the old
        value (``test_a_statement_depends_on_the_symbols_it_reads``, caught by
        the integration sweep).
        """
        pending = self.tracking_state.rerun_bindings
        if var_name not in pending or var_name in self.tracking_state.variable_lineage:
            return False
        if var_name in utility_vars or var_name.startswith("_"):
            return False

        if is_lineage_exempt(var_name, self.shell.user_ns.get(var_name)):
            return False
        pending.discard(var_name)
        return True

    def _repair_upstream_rerun_bindings(
        self,
        required_inputs: set[str] | None,
        simulation_trace: list,
        broken_vars: set[str],
    ) -> None:
        """Re-run every pending re-binding the current cell's inputs were built from.

        ``_check_missing_required_inputs`` only sees the names the cell READS.
        After a helper edit the invalidator drops the lineage of everything
        built from the module, which can be a chain: a loop filling ``blocks``
        with ``hm.summary(...)``, then ``tbl = pd.DataFrame(blocks.values())``.
        Repairing only ``tbl`` re-ran its statement on the stale ``blocks``,
        and the table came out pre-edit.
        So walk the simulation trace upstream from the required inputs, and
        repair every name in ``TrackingState.rerun_bindings`` on the way.
        """
        pending = self.tracking_state.rerun_bindings
        if not pending or not required_inputs:
            return
        producers: dict[str, list[set[str]]] = {}
        for entry in simulation_trace or ():
            for out in entry.outputs or ():
                producers.setdefault(out, []).append(set(entry.inputs or ()))
        utility_vars = {"ip", "cash_magics", "get_ipython", "__builtins__", "In", "Out"}
        seen: set[str] = set()
        todo = list(required_inputs)
        repaired: set[str] = set()
        while todo:
            name = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            for inputs in producers.get(name, ()):
                todo.extend(inputs - seen)
            if name in pending and name in self.shell.user_ns and self._needs_lineage_repair(name, utility_vars):
                logger.debug(
                    "[UPSTREAM] '%s' was built from a reloaded module; re-running its binding under tracking.", name
                )
                repaired.add(name)
        if not repaired:
            return
        # Everything between the cell's inputs and a repaired name was built
        # from it and is stale too: `tbl = sorted(blocks.values())` kept its
        # lineage, so re-running only `blocks` left `tbl` pre-edit.
        memo: dict[str, bool] = {}

        def built_from_repaired(name: str, path: frozenset = frozenset()) -> bool:
            if name in memo:
                return memo[name]
            if name in repaired:
                memo[name] = True
                return True
            if name in path:
                return False
            hit = any(built_from_repaired(inp, path | {name}) for inputs in producers.get(name, ()) for inp in inputs)
            memo[name] = hit
            return hit

        for name in seen:
            if name in self.shell.user_ns and built_from_repaired(name):
                broken_vars.add(name)

    def _check_missing_required_inputs(
        self,
        required_inputs: set[str] | None,
        virtual_lineage: dict[str, str],
        virtual_modules: set[str],
        broken_vars: set[str],
        stale_magic: set[str],
    ) -> None:
        """Mark required inputs that exist in virtual lineage but are absent from
        memory; one a magic binds goes to *stale_magic*, as nothing rebuilds it."""
        utility_vars = {"ip", "cash_magics", "get_ipython", "__builtins__", "In", "Out"}
        for var_name in required_inputs or []:
            if var_name not in virtual_lineage:
                continue
            # Modules need their own freshness check: simulating an `import`
            # statement writes the module's lineage into ``variable_lineage``
            # via ``_propagate_import_lineage`` — but after a real kernel
            # restart the module object itself is not in ``user_ns``. The
            # generic ``var_name in self.tracking_state.variable_lineage`` short-circuit
            # below would otherwise hide the missing-module case and the
            # import would never get scheduled for upstream re-execute.
            if var_name in virtual_modules:
                if var_name in self.shell.user_ns:
                    logger.debug("[UPSTREAM_DEBUG] Skipping missing module '%s' (already in memory)", var_name)
                    continue
                logger.debug(
                    "[UPSTREAM_DEBUG] Module '%s' is not in memory. Marking as broken for re-import.", var_name
                )
                broken_vars.add(var_name)
                continue
            # Gate on the LIVE namespace, not the tracking dict. A ``del x`` (or
            # ``%reset``) removes ``x`` from ``user_ns`` but leaves
            # ``variable_lineage['x']`` behind; the old ``in self.tracking_state.variable_lineage``
            # short-circuit therefore hid the missing input and never scheduled the
            # producer to rebuild it. ``virtual_lineage`` is already
            # position-scoped by the simulator (a del/%reset ABOVE the target pops
            # the name; one BELOW is never simulated), so an input that survives to
            # here yet is absent from memory must be reconstructed.
            if var_name in self.shell.user_ns:
                if not self._needs_lineage_repair(var_name, utility_vars):
                    continue
                logger.debug(
                    "[UPSTREAM] Variable '%s' is in memory without a lineage; re-running its binding under tracking.",
                    var_name,
                )
                broken_vars.add(var_name)
                continue

            if var_name in utility_vars or var_name.startswith("_"):
                logger.debug("[UPSTREAM_DEBUG] Skipping utility variable '%s'", var_name)
                continue
            if virtual_lineage[var_name] in self.tracking_state.magic_lineages:
                stale_magic.add(var_name)
                continue

            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "[UPSTREAM_DEBUG] Required input '%s' should exist but is missing from memory. Virtual lineage: %s",
                    var_name,
                    virtual_lineage.get(var_name)[:8],
                )
            logger.debug("[UPSTREAM] Variable '%s' should exist but is missing.", var_name)
            broken_vars.add(var_name)


def what_each_statement_changes(trace: list) -> list[set[str]]:
    """The outputs each statement of *trace* binds or changes, as the
    simulation has it: one it leaves at the lineage it had before is left
    out. ``grid.fit(X, y)`` lists the pipelines its search holds, which
    share objects with it, and leaves them as they were (it fits clones)."""
    lineage_now: dict[str, str] = {}
    changes: list[set[str]] = []
    for entry in trace:
        produced = entry.produced_lineages or {}
        changed = set()
        for name in entry.outputs or ():
            after = produced.get(name)
            if after is None or after != lineage_now.get(name):
                changed.add(name)
            if after is not None:
                lineage_now[name] = after
        changes.append(changed)
    return changes


def _made_below(tracking_state: TrackingState, user_ns: dict, check: CellCheck | None) -> frozenset[str]:
    """The names whose live binding a cell below *check*'s made
    (``TrackingState.bound_in_cell``): not rebuilt with a partner the cell
    needs. The producer above the cell is of an older binding of the name
    -- ``voting_clf`` an earlier section fitted on two features, where the
    ensemble a cell below built holds the estimators the repair refits --
    and binding it back hands every cell below, which does not run again, a
    value a run from the top never gives it there. Left as it is, the name
    is what a plain re-run of the cell leaves, and the check of a cell below
    that reads it rebuilds it from its own cells, above that one.

    Only a name the cell recorded still holds the binding statement of
    (``bound_by``): a cell inserted, moved or deleted since shifts the
    positions. And none when the cell may read a name it does not show
    (`cell_reads_names_unseen`): it is rebuilt, as a run from the top has
    it there."""
    if check is None or check.current_cell_idx is None:
        return frozenset()
    idx = check.current_cell_idx
    cells = check.notebook_cells
    codes = tracking_state.bound_by
    below = frozenset(
        name
        for name, at in tracking_state.bound_in_cell.items()
        if at is not None
        and idx < at < len(cells)
        and name in codes
        and cell_holds_statement(cells[at], normalize_stmt(codes[name]))
    )
    if not below:
        return below
    text = check.cell_code if check.cell_code is not None else cells[idx] if 0 <= idx < len(cells) else ""
    if cell_reads_names_unseen(text, check.required_inputs or (), user_ns, tracking_state.variable_lineage):
        return frozenset()
    return below


def _bound_in_cells(check: CellCheck | None) -> set[str]:
    """The names some statement of the notebook's cells, the running one
    included, binds or changes."""
    if check is None:
        return set()
    cells = list(check.notebook_cells or [])
    if check.cell_code:
        cells.append(check.cell_code)
    bound: set[str] = set()
    for cell in cells:
        tree = parse_cell_source(cell)
        if tree is None:
            continue
        try:
            bound |= CodeAnalyzer.analyze_code_block(cell, tree=tree)[1]
        except (SyntaxError, ValueError):
            continue
    return bound


def _rebound_below(name: str, made_by: str, trace: list) -> bool:
    """Whether the last statement of *trace* that binds *name* without
    reading it comes after every statement whose code is *made_by*, the
    statement memory's *name* came from."""
    for entry in reversed(trace):
        if name not in entry.outputs:
            continue
        if made_by in statement_trace_codes(entry.stmt_code):
            return False
        if name not in entry.inputs:
            return True
    return False
