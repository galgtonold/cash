"""Code run in the kernel but not yet saved to the notebook.

The simulation reads the saved notebook; the kernel ran what the user typed.
:class:`UnsavedEdits` tells an unsaved edit that only extends the saved code
(kept) from one that changes what a name holds (tainted), and puts the
extensions back after an upstream re-run.
"""

from __future__ import annotations

import ast
import logging
from typing import TYPE_CHECKING

from cash._user_attrs import attribute_or
from cash.control_markers import strip_markers

from ...analysis.code_analyzer import CodeAnalyzer, clean_cell_source, parse_cell_source
from ...analysis.mutation_effects import classify_receivers
from ..cache_key import (
    statement_source_hash,
)
from ..lineage_formula import bound_names, recorded_reads_lineage_component
from ._types import TraceEntry, cell_holds_statement, normalize_stmt
from .statement_lineage import unbound_builtin
from .virtual_lineage import statement_trace_codes

if TYPE_CHECKING:
    from ..tracking_state import TrackingState
    from .statement_lineage import StatementLineage


__all__ = ["UnsavedEdits"]

logger = logging.getLogger(__name__)


class UnsavedEdits:
    """The upstream check's handling of unsaved edits."""

    def __init__(self, tracking_state: TrackingState, statements: StatementLineage) -> None:
        self.tracking_state = tracking_state
        #: Projects what an unsaved edit would have bound, as the simulation would.
        self.statements = statements

    def compute_tainted_vars_from_unsaved_edits(
        self,
        virtual_lineage: dict[str, str],
        simulation_trace: list,
        simulation_trace_codes: set[str],
        current_cell_idx: int,
        notebook_cells: list[str],
    ) -> set[str]:
        """Identify variables transitively tainted by an unsaved upstream edit.

        When a user executes modified code without saving, the in-memory variable
        lineage diverges from the simulation's virtual lineage.  This method:

        1. Finds variables whose memory lineage differs from the virtual lineage
           AND whose producing code is traceable to disk (directly mismatched).
        2. Propagates that taint forward through the simulation trace so that
           downstream dependents are also flagged as stale.

        The directly-mismatched variables themselves are NOT included in the
        returned set — they are handled by the backward scan which has full
        unsaved-edit context.  Only their transitive dependents are returned.
        """
        directly_mismatched_vars = self._find_directly_mismatched_vars(
            virtual_lineage, simulation_trace_codes, current_cell_idx, notebook_cells
        )

        if not directly_mismatched_vars:
            return set()

        # Walk simulation trace forward: taint outputs of any statement whose
        # inputs include a directly-mismatched or already-tainted variable.
        # Directly-mismatched vars themselves stay out of the taint set so the
        # backward scan handles them with proper unsaved-edit trust logic.
        #
        # A statement that binds a name anew from nothing tainted (``tfidf =
        # TfidfVectorizer(...)``) leaves it clean: the old value is gone. Kept
        # tainted, a setting a cell below changed on an earlier pass
        # (``np.set_printoptions``) tainted ``tfidf`` through a demo statement
        # above that printed with numpy, and through the clean rebinding the
        # pipeline and the grid search built on it, which then ran again.
        vars_tainted: set[str] = set()
        propagation_sources = set(directly_mismatched_vars)
        behind = self._behind(directly_mismatched_vars, simulation_trace)
        for at, entry in enumerate(simulation_trace):
            if entry.inputs & propagation_sources and not self._built_on_this_version(
                at, simulation_trace, entry.inputs & propagation_sources, behind, directly_mismatched_vars
            ):
                vars_tainted.update(entry.outputs - directly_mismatched_vars)
                propagation_sources.update(entry.outputs)
            else:
                rebound = (bound_names(entry.stmt_code) or set()) & (entry.outputs - directly_mismatched_vars)
                vars_tainted -= rebound
                propagation_sources -= rebound

        if logger.isEnabledFor(logging.DEBUG) and vars_tainted:
            logger.debug(
                "[UPSTREAM_DEBUG] Transitive mismatch propagation (unsaved edit): "
                "root mismatches = %s, tainted dependents = %s",
                directly_mismatched_vars,
                vars_tainted,
            )
        return vars_tainted

    def _behind(self, directly_mismatched: set[str], simulation_trace: list) -> set[str]:
        """The names among *directly_mismatched* whose kernel version is one
        a statement above makes: a later statement making another has not
        run, which is no edit. A version no statement above makes is one
        (an unsaved edit), and what was built before it is stale."""
        recorded = self.tracking_state.variable_lineage
        return {
            name
            for name in directly_mismatched
            if any((entry.produced_lineages or {}).get(name) == recorded.get(name) for entry in simulation_trace)
        }

    def _built_on_this_version(
        self, at: int, simulation_trace: list, read: set[str], behind: set[str], directly_mismatched: set[str]
    ) -> bool:
        """Whether what memory holds of the outputs of statement *at* was
        built on the version of each name in *read* that a run from the top
        gives it.

        A name is directly mismatched by its LAST version: the kernel holds
        another one than the last statement above makes. A statement before
        that one reads an earlier version, and memory can hold what it built
        from exactly that version. ``lines = f.readlines()``, ``lines =
        split(lines)`` and the frame built from ``lines``, then the read again
        in a cell below that has not run since a restart: the kernel's
        ``lines`` is the split one and the simulation's the read one, so
        every value the frame fed was taken as stale and built again before
        each cell that read one, on every run, although a run from the top
        builds them from the same lines.

        Only a name mismatched directly, and only when the kernel holds a
        version a statement above makes (*behind*), is judged so: after an
        unsaved edit the kernel's version is the one the cells below must
        see, and one tainted through it has a lineage that does not show it.

        An output memory last took from a statement further down is that
        statement's to answer for: one that binds it anew, or one that read
        it, and those names, at the versions the cells above give it there
        (``parsed = sorted(parsed)`` below ``parsed = parse(lines)``).
        """
        if not read <= behind:
            return False
        entry = simulation_trace[at]
        outputs = entry.outputs - directly_mismatched
        if not outputs:
            return False
        state = self.tracking_state
        own = set(statement_trace_codes(entry.stmt_code))
        for out in outputs:
            made_by = state.executed_cell_codes.get(out)
            if made_by is None:
                return False
            made_by = strip_markers(made_by).strip()
            built_on = state.executed_input_lineages.get(out) or {}
            if made_by in own:
                if not _read_as_above(built_on, entry, read):
                    return False
                continue
            if not any(
                made_by in statement_trace_codes(later.stmt_code)
                and (out not in later.inputs or _read_as_above(built_on, later, {out} | (read & later.inputs)))
                for later in simulation_trace[at + 1 :]
            ):
                return False
        return True

    def _find_directly_mismatched_vars(
        self,
        virtual_lineage: dict[str, str],
        simulation_trace_codes: set[str],
        current_cell_idx: int,
        notebook_cells: list[str],
    ) -> set[str]:
        """Return variables whose in-memory lineage differs from virtual lineage.

        A variable is included when its producing code is on disk (traceable),
        so its mismatch represents an unsaved upstream edit rather than a
        downstream or external mutation.
        """
        directly_mismatched: set[str] = set()
        recorded = self.tracking_state.variable_lineage
        # The names whose two lineages differ, found by one comparison of the
        # two maps rather than a lookup per name the notebook binds.
        for vname, _ in virtual_lineage.items() - recorded.items():
            if vname not in recorded:
                continue
            producing_code = self.tracking_state.executed_cell_codes.get(vname)
            if producing_code is None:
                continue
            normalized_prod = strip_markers(producing_code).strip()
            if normalized_prod in simulation_trace_codes:
                directly_mismatched.add(vname)
            elif vname in virtual_lineage:
                # Written last by this cell or one below it: ahead of the cells
                # above, not an edit to them. This cell counts: re-running one
                # that adds a column to a frame from above
                # (``docs['topic'] = ...``) found the frame ahead by its own
                # earlier write and rebuilt everything derived from it.
                # Matched as a statement, not as text: the recorded code is
                # unparsed (``played['gd'] = ...``) and the cell may write it
                # another way (``played["gd"] = ...``). Taken for an edit
                # above, a column a cell below added in place made a re-run
                # of a cell reading a value built from the frame re-run that
                # value's statement on the changed frame.
                is_downstream = any(
                    cell_holds_statement(notebook_cells[di], normalized_prod)
                    for di in range(current_cell_idx, len(notebook_cells))
                )
                if not is_downstream:
                    directly_mismatched.add(vname)
        if directly_mismatched:
            directly_mismatched -= self._moved_on_from_below(
                directly_mismatched, virtual_lineage, current_cell_idx, notebook_cells
            )
        return directly_mismatched

    def _moved_on_from_below(
        self,
        names: set[str],
        virtual_lineage: dict[str, str],
        current_cell_idx: int,
        notebook_cells: list[str],
    ) -> set[str]:
        """The names among *names* that hold the lineage the cells above
        give them, moved on since only by changes this cell or one below it
        made through another name (`LineageStore.moved_through_since`).

        Such a name was last written above, so its producing code is in the
        trace, but what moved it is a change below, no edit above.
        ``KEPT.append(l)`` in a function called above, then a loop below
        changing ``l`` in place: the loop moved ``KEPT`` with ``l``, and a
        re-run of the loop's cell took ``KEPT`` for an unsaved edit and
        rebuilt everything that read it -- ``f = [keep(l), sum(l)]`` ran
        again on a ``KEPT`` rebuilt without the call above it, and printed
        ``[1, 1]`` where plain Python prints ``[2, 1]``.
        """
        shell = attribute_or(self.statements, "shell")
        user_ns = attribute_or(shell, "user_ns")
        if user_ns is None:
            return set()
        store = self.tracking_state.lineage
        codes = self.tracking_state.executed_cell_codes
        below = range(current_cell_idx, len(notebook_cells))

        def changed_below(pair: tuple[str, int]) -> bool:
            name, ident = pair
            code = codes.get(name)
            return (
                code is not None
                and name in user_ns
                and id(user_ns[name]) == ident
                and any(cell_holds_statement(notebook_cells[i], strip_markers(code).strip()) for i in below)
            )

        found: set[str] = set()
        for name in names:
            if name not in virtual_lineage:
                continue
            through = store.moved_through_since(name, virtual_lineage[name])
            if through and all(changed_below(pair) for pair in through):
                found.add(name)
        return found

    def is_valid_extension(
        self, code: str, actual_lineage: str, virtual_lineage: dict[str, str], required_dependency: str | None = None
    ) -> bool:
        """
        Check if the 'actual_lineage' is a valid derivation from the 'virtual_lineage' state.
        This verifies if executing 'code' using 'virtual_lineage' inputs produces 'actual_lineage'.
        True implies the actual state is a valid extension (e.g. unsaved downstream cell) of the notebook state.

        If required_dependency is provided, ensures that 'code' actually takes that variable as input.
        This distinguishes valid extensions (x = x + 1) from conflicting redefinitions (x = 5).
        """
        try:
            inputs, outputs = CodeAnalyzer.analyze_code_block(code)

            if required_dependency and required_dependency not in inputs:
                return False
            # A receiver it changes in place (``label = df.pop('label')``,
            # ``del df['label']``) is an output too, as the runtime counts it.
            source_hash = statement_source_hash(code)
            verdict = self.tracking_state.mutation_verdicts.get(source_hash)
            outputs = set(outputs) | (
                classify_receivers(
                    ast.parse(code), self.statements.shell.user_ns, lambda: verdict, arguments=()
                ).mutated
                & set(inputs)
            )

            input_lineage_map: dict[str, str] = {}
            # Note: CodeAnalyzer inputs are a set. We sort for deterministic hashing order.
            # However, the lineage hash construction below sorts them anyway.
            sorted_inputs = sorted(inputs)
            for inp in sorted_inputs:
                if unbound_builtin(inp, self.tracking_state.variable_lineage, virtual_lineage):
                    continue

                if inp in virtual_lineage:
                    input_lineage_map[inp] = virtual_lineage[inp]
                elif inp in self.tracking_state.variable_lineage:
                    # Fallback to memory if virtual missing (external var not in notebook)
                    input_lineage_map[inp] = self.tracking_state.variable_lineage[inp]
                else:
                    # Input missing entirely. Cannot verify.
                    return False

            # Route through the shared func-inclusive projection (matches the
            # recorder in statement/lineage.py) so an unsaved edit that calls a
            # user-defined function is not spuriously rejected for lacking the
            # function-source component. A hand-rolled sha256(code)+input_lineages
            # omitted it, so any function-routed edit always projected != recorded
            # and was wrongly discarded. [layer 1]
            # What the key the runtime ran it under folded beyond the inputs
            # (the environment, the globals its callees read) is read back
            # by that key, as the simulation does.
            keys = {self.tracking_state.variable_sources.get(out) for out in outputs} - {None}
            recorded = [
                recorded_reads_lineage_component(self.tracking_state, key, code, self.statements.shell.user_ns, outputs)
                for key in sorted(keys)
            ] or [None]
            projected = {}
            for reads in recorded:
                projected.update(
                    {
                        f"{out}:{reads}": lineage
                        for out, lineage in self.statements.output_lineages(
                            source_hash,
                            list(input_lineage_map.values()),
                            "",
                            inputs,
                            outputs,
                            code,
                            recorded_reads=reads,
                            input_lineage_map=input_lineage_map,
                        ).items()
                    }
                )

            return actual_lineage in projected.values()

        except (KeyError, TypeError, ValueError, SyntaxError):
            return False

    def code_exists_in_notebook(self, mem_code: str, notebook_cells: list[str]) -> bool:
        """Return True if the normalized form of *mem_code* appears as a top-level
        statement in any notebook cell.

        Used when upstream modifications are detected to verify that an
        extension-validated variable's producing code has not been deleted or
        replaced.  On any parse/IO failure, returns False (conservative).
        """
        try:
            normalized_mem_code = normalize_stmt(mem_code)
            for cell_code in notebook_cells:
                if not clean_cell_source(cell_code).strip():
                    continue
                try:
                    cell_tree = parse_cell_source(cell_code)
                    if cell_tree is None:
                        continue
                    for node in cell_tree.body:
                        try:
                            node_code = normalize_stmt(ast.unparse(node))
                            if node_code == normalized_mem_code:
                                return True
                        except (ValueError, TypeError):
                            logger.debug("[UPSTREAM] Failed to unparse node during notebook code search")
                except (SyntaxError, ValueError):
                    logger.debug("[UPSTREAM] Failed to parse cell during notebook code search")
        except (OSError, SyntaxError, ValueError, ImportError):
            logger.debug("[UPSTREAM] Notebook code search failed, assuming code is gone")
        return False

    def reapply_unsaved_extensions(
        self,
        broken_vars: set[str],
        vars_updated_by_trace: set[str],
        simulation_trace: list,
        notebook_cells: list[str],
        statements_to_reexecute: list[str],
        earlier_text: str | None = None,
    ) -> None:
        """Re-apply unsaved extension code for broken variables.

        If a broken variable's producing code is NOT in the notebook (unsaved
        extension), schedule it for re-execution — unless the trace already
        updated that variable.

        Nor when that code is a statement of *earlier_text*, the text the
        running cell had when it last ran (`CellCheck.earlier_text`): the
        user edited it out of the cell about to run, which is in no
        notebook above it. Re-run, an edited loop ran its old version first,
        printing what it printed and doing what it did a second time, and
        did so again on the next edit.
        """
        all_notebook_stmts = self._collect_notebook_statements(notebook_cells)

        for var_name in broken_vars:
            if var_name in vars_updated_by_trace:
                continue

            if var_name in self.tracking_state.executed_cell_codes:
                mem_code = self.tracking_state.executed_cell_codes[var_name]

                is_in_trace = False
                for entry in simulation_trace:
                    if entry.stmt_code.strip() == mem_code.strip():
                        is_in_trace = True
                        break

                if not is_in_trace:
                    if mem_code.strip() in all_notebook_stmts:
                        logger.debug("[UPSTREAM] Skipping downstream statement for '%s'", var_name)
                        continue

                    if earlier_text is not None and cell_holds_statement(earlier_text, normalize_stmt(mem_code)):
                        logger.debug("[UPSTREAM] Skipping the running cell's own earlier statement for '%s'", var_name)
                        continue

                    if mem_code not in statements_to_reexecute:
                        logger.debug("[UPSTREAM] Re-applying unsaved extension for '%s'", var_name)
                        statements_to_reexecute.append(mem_code)

    def _collect_notebook_statements(self, notebook_cells: list[str]) -> set[str]:
        """Collect all normalized statement codes from notebook cells.

        Used to distinguish downstream statements from unsaved extensions.
        """
        all_notebook_stmts: set[str] = set()
        for cell_code in notebook_cells:
            try:
                if clean_cell_source(cell_code).strip():
                    tree = parse_cell_source(cell_code)
                    if tree is not None:
                        for node in tree.body:
                            try:
                                stmt_code = ast.unparse(node)
                                all_notebook_stmts.add(stmt_code.strip())
                            except (TypeError, ValueError):
                                logger.debug("Failed to unparse AST node in notebook cell")
            except (SyntaxError, ValueError):
                logger.debug("Failed to parse notebook cell for unsaved extension check")
        return all_notebook_stmts


def _read_as_above(built_on: dict[str, str], entry: TraceEntry, names: set[str]) -> bool:
    """Whether a value built on the input versions *built_on* read each of
    *names* at the version the simulation gives *entry*."""
    for name in names:
        version = entry.input_hashes.get(name)
        if version is None or built_on.get(name) != version:
            return False
    return True
