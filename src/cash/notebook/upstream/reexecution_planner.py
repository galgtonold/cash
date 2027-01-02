from __future__ import annotations

import ast
import builtins
import importlib.util
import itertools
import logging
import sys
import textwrap
import types
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

from cash._type_memo import class_dict, class_mro
from cash._user_attrs import attribute_or, has_attribute, own_dict, static_attr
from cash.control_markers import iteration_digest, strip_markers

from ...analysis.ast_util import parse_cached, walk_tree
from ...analysis.cacheability import statement_writes_files
from ...analysis.callee_effects import params_mutated_in_function, positional_param_names, resolve_function_def
from ...analysis.code_analyzer import CodeAnalyzer
from ...analysis.mutation_effects import (
    UNREAD,
    attribute_root,
    calls_through_bound_methods,
    cell_bound_methods,
    live_function_source,
    static_value,
)
from ...analysis.mutations import consumed_input_names
from ...analysis.namespace_effects import bare_call_arguments, users_callee
from ...tracking.randomness import rng_carrier_kind
from .._trace import trace_event
from ..cache_key import statement_source_hash
from ..call_key import TooMuchToLookThrough, holds_a_closure_with_state
from ..callee_reach import module_state_names, names_read
from ..consumables import holds_a_stream, is_consumable_unrestorable, is_stream, is_write_stream
from ..held_functions import defined_again_held
from ..helper_memos import holds_memo
from ..recorded_reads import changed_since_read, read_parts
from ..stateful_carriers import carrier_kind_from_producer, stateful_carrier_kind
from ..statement.derivation_edges import shared_object_partners, text_bound_names
from ..statement.mutation_routing import functions_in
from ._types import (
    CellCheck,
    ClassificationResult,
    ReexecutionPlan,
    SimulationResult,
    cell_holds_statement,
    latest_producer,
)
from .carrier_fills import fills_carrier
from .figure_writes import FigureWriteGuard
from .file_writers import FileWriterScheduler
from .mismatch_classifier import import_only, what_each_statement_changes
from .notebook_vetting import first_forward_read
from .replay import UpstreamRepairGap

if TYPE_CHECKING:
    from .._protocols import ShellProtocol
    from ..tracking_state import TrackingState
    from .cache_probe import CacheProbe
    from .cache_restore import CacheRestorer
    from .loop_rules import LoopRules
    from .mismatch_classifier import MismatchClassifier
    from .simulated_callables import SimulatedCallables
    from .unsaved_edits import UnsavedEdits

logger = logging.getLogger(__name__)


def _is_definition(code: str) -> bool:
    """Is *code* a single top-level ``def`` / ``async def`` / ``class``?"""
    stripped = code.lstrip()
    if not stripped.startswith(("def ", "async def ", "class ", "@")):
        return False
    try:
        body = ast.parse(textwrap.dedent(code)).body
    except (SyntaxError, ValueError):
        return False
    return len(body) == 1 and isinstance(body[0], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))


def _parts_used(tree: ast.AST | None, name: str) -> frozenset[str] | None:
    """The first-level parts of the global *name* that *tree* touches: the
    constant key of ``name['k']`` and the attribute of ``name.k``; None when
    it uses *name* any other way (whole, as an argument, through a method of
    its own such as ``name.update(...)``, under a key spelled at run time),
    or when *tree* is None: any part then."""
    if tree is None:
        return None
    parents: dict[int, ast.AST] = {}
    for node in walk_tree(tree):
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node
    parts: set[str] = set()
    for node in walk_tree(tree):
        if not (isinstance(node, ast.Name) and node.id == name):
            continue
        parent = parents.get(id(node))
        if isinstance(node.ctx, ast.Load) and isinstance(parent, ast.Subscript) and parent.value is node:
            key = parent.slice
            if isinstance(key, ast.Constant) and isinstance(key.value, (str, int)) and not isinstance(key.value, bool):
                parts.add(repr(key.value))
                continue
        elif isinstance(node.ctx, ast.Load) and isinstance(parent, ast.Attribute) and parent.value is node:
            outer = parents.get(id(parent))
            if not (isinstance(outer, ast.Call) and outer.func is parent):
                parts.add("." + parent.attr)
                continue
        return None
    return frozenset(parts)


def _parts_read_by_defs(simulation_trace: list, i: int, functions: set[str], name: str) -> frozenset[str] | None:
    """The parts of the global *name* (`_parts_used`) the bodies of the
    notebook's *functions* touch, as the latest ``def`` of each above
    statement *i* spells them; None when one of them uses it whole, or
    when no such ``def`` spells it at all (what reads it is not seen)."""
    found: set[str] = set()
    seen = False
    for function in sorted(functions):
        p = latest_producer(simulation_trace, function, before=i)
        if p is None or not _is_definition(simulation_trace[p].stmt_code):
            continue
        tree = parse_cached(textwrap.dedent(strip_markers(simulation_trace[p].stmt_code)))
        if tree is None:
            return None
        if not any(isinstance(node, ast.Name) and node.id == name for node in walk_tree(tree)):
            continue
        parts = _parts_used(tree, name)
        if parts is None:
            return None
        seen = True
        found |= parts
    return frozenset(found) if seen else None


def _defs_change(simulation_trace: list, i: int, functions: set[str], name: str) -> bool:
    """Whether the body of one of the notebook's *functions*, as its latest
    ``def`` or ``class`` above statement *i* spells it, changes the global
    *name*: calls a method on it, stores into it, or binds it as a global."""
    for function in sorted(functions):
        p = latest_producer(simulation_trace, function, before=i)
        if p is None or not _is_definition(simulation_trace[p].stmt_code):
            continue
        tree = parse_cached(textwrap.dedent(strip_markers(simulation_trace[p].stmt_code)))
        for node in walk_tree(tree) if tree is not None else ():
            if isinstance(node, (ast.Global, ast.Nonlocal)) and name in node.names:
                return True
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                receiver = node.func.value
                if isinstance(receiver, ast.Name) and receiver.id == name:
                    return True
            if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(node.ctx, (ast.Store, ast.Del)):
                base = node.value
                if isinstance(base, ast.Name) and base.id == name:
                    return True
    return False


def _is_control_code(code: str) -> bool:
    """Is *code* a loop, branch, ``with`` or ``try`` (simulated as one unit)?"""
    return code.lstrip().startswith(("for ", "async for ", "while ", "if ", "with ", "async with ", "try:", "try "))


def _imported_roots(code: str) -> set[str]:
    """The top-level modules an import-only statement imports."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    roots: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            roots.add(node.module.split(".")[0])
    return roots


class ReexecutionPlanner:
    """Phase 3 of NotebookSimulator: build the re-execution plan.

    :meth:`plan` turns a :class:`SimulationResult` and a
    :class:`ClassificationResult` into a :class:`ReexecutionPlan`, starting
    from the classifier's backward scan.
    """

    def __init__(
        self,
        shell: ShellProtocol,
        tracking_state: TrackingState,
        *,
        classifier: MismatchClassifier,
        restorer: CacheRestorer,
        loop_rules: LoopRules,
        unsaved_edits: UnsavedEdits,
        callables: SimulatedCallables,
        probe: CacheProbe,
        in_notebook: Callable[[str], bool] | None = None,
    ) -> None:
        self.shell = shell
        #: Whether a statement is written in one of the notebook's cells
        #: (`StatementLineage.in_notebook`).
        self._in_notebook = in_notebook
        self.tracking_state = tracking_state
        self.classifier = classifier
        self.restorer = restorer
        self.loop_rules = loop_rules
        self.unsaved_edits = unsaved_edits
        self.callables = callables
        self.probe = probe
        #: ``(trace, its length, the indices)`` `unrun_process_writers` last found.
        self._process_writers_of: tuple[list, int, tuple[int, ...]] | None = None
        #: The statements of the last plan that draw from a name not live
        #: when it was made (after a restart), by code: run only when that
        #: name, made again by the plan, moves as it is read
        #: (`_redraw_remade_streams`); with True, refused then instead.
        self.draws_if_stream: dict[str, tuple[frozenset[str], bool]] = {}
        #: The statements of the last plan that make what one of those draws
        #: reads (``k = 2`` above ``a = [next(stream) for _ in range(k)]``),
        #: by code, with the draws they are made for: run when one of them
        #: may (`_plan_inputs_of_conditional_draws`).
        self.inputs_of_draws: dict[str, frozenset[str]] = {}
        #: The file-writer pass, with the memos it keeps.
        self.file_writers = FileWriterScheduler(shell, tracking_state, probe)
        #: Refuses figure saves whose figure would be written blank.
        self.figure_writes = FigureWriteGuard(shell)

    @staticmethod
    def _drop_scheduled_from_restored(simulation_trace, stmts_to_run_indices, restored):
        """A statement scheduled to run is not also reported as restored.

        Several passes promote a statement the backward scan restored to a
        re-run and leave its restore entry behind; the badge then listed it
        twice, ``^CACHED: models = {}`` above ``^CACHED: models = {}``. Done
        once here, by code as the per-pass filters do, so no pass can leave one
        behind.
        """
        scheduled = {simulation_trace[i].stmt_code for i in stmts_to_run_indices}
        if not scheduled:
            return restored
        return [info for info in restored if info.get("code") not in scheduled]

    def plan(
        self,
        sim: SimulationResult,
        result: ClassificationResult,
        check: CellCheck,
        relevant_read_paths: set[str] | None = None,
        relevant_read_paths_known: bool = True,
    ) -> ReexecutionPlan:
        """Pass 3: the statements to re-run, and those restored instead, so the
        names *result* found broken hold what a from-the-top run gives."""
        notebook_cells = check.notebook_cells
        simulation_trace = sim.trace
        broken_vars = result.broken_vars
        self.draws_if_stream = {}
        self.inputs_of_draws = {}
        #: Trace index -> (names it draws, refused when one is a stream):
        #: what `_redraw_remade_streams` added on a name it could not see.
        draws_if_stream: dict[int, tuple[frozenset[str], bool]] = {}
        virtual_lineage = sim.virtual_lineage
        virtual_modules = sim.virtual_modules
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("[UPSTREAM_DEBUG] Simulation trace contents:")
            for i, entry in enumerate(simulation_trace):
                logger.debug("[UPSTREAM_DEBUG]   [%s] outputs=%s: %s...", i, entry.outputs, entry.stmt_code[:60])

        # ``(trace index, paths)`` of the writers this plan leaves out of date.
        stale_exports: list[tuple[int, list[str]]] = []
        stmts_to_run_indices, restored_statements_info, total_restore_time = self.classifier.backward_scan_pass(
            sim, result
        )
        # What the backward scan just put into the kernel, as new objects.
        restored = frozenset(name for info in restored_statements_info for name in info.get("restored_vars") or ())

        stmts_to_run_indices = self._schedule_consumable_producer_touches(
            stmts_to_run_indices,
            simulation_trace,
            result.consumable_broken_vars,
        )

        stmts_to_run_indices = self._complete_shadowed_var_producers(
            stmts_to_run_indices,
            simulation_trace,
            virtual_lineage,
            loop_vars=sim.vars_mutated_by_loops | sim.vars_derived_from_loops | sim.loop_target_vars,
            restored=restored,
            virtual_modules=virtual_modules,
        )

        stmts_to_run_indices = self._schedule_conditional_producer_inits(
            stmts_to_run_indices,
            simulation_trace,
            broken_vars,
            restored=restored,
        )

        stmts_to_run_indices = self._complete_inputs_produced_before(
            stmts_to_run_indices,
            simulation_trace,
        )

        stmts_to_run_indices, restored_statements_info = self.file_writers.schedule(
            stmts_to_run_indices,
            simulation_trace,
            restored_statements_info,
            broken_vars,
            virtual_lineage,
            relevant_read_paths=relevant_read_paths,
            relevant_read_paths_known=relevant_read_paths_known,
            stale_exports=stale_exports,
            cell_code=next(iter(check.own_texts), None),
        )

        stmts_to_run_indices, restored_statements_info = self._complete_stateful_carrier_history(
            stmts_to_run_indices,
            simulation_trace,
            restored_statements_info,
        )

        stmts_to_run_indices, restored_statements_info = self.figure_writes.guard_global_writes(
            stmts_to_run_indices,
            simulation_trace,
            restored_statements_info,
        )

        stmts_to_run_indices, restored_statements_info = self.figure_writes.guard_unfilled_writes(
            stmts_to_run_indices,
            simulation_trace,
            restored_statements_info,
        )

        stmts_to_run_indices = sorted(set(stmts_to_run_indices) | set(self.unrun_process_writers(simulation_trace)))

        # Again, now that the file-write passes are done: they PROMOTE restored
        # statements to re-execution (a restore validated before a scheduled
        # write), and a promoted statement's inputs were never cascaded. After
        # a restart ``counts = build_counts(events)`` restored, was promoted
        # behind ``OUT.mkdir()``, and ran without its ``def`` -- a NameError.
        # Inputs back, later producers forward, until neither adds anything: a
        # producer brought in for an input may itself be followed by writes.
        # A statement any of these brings in reads a name bound twice at the
        # version it read then, as one the backward scan found does: the
        # append that goes on filling a re-run list reads the ``k = 5`` above
        # it, not the ``k = 100`` of a cell below.
        while True:
            before = len(stmts_to_run_indices)
            stmts_to_run_indices = self._complete_shadowed_var_producers(
                stmts_to_run_indices,
                simulation_trace,
                virtual_lineage,
                loop_vars=sim.vars_mutated_by_loops | sim.vars_derived_from_loops | sim.loop_target_vars,
                restored=restored,
                virtual_modules=virtual_modules,
            )
            stmts_to_run_indices = self._complete_inputs_produced_before(
                stmts_to_run_indices,
                simulation_trace,
                virtual_lineage,
                virtual_modules,
            )
            stmts_to_run_indices = self.complete_later_producers(
                stmts_to_run_indices,
                simulation_trace,
            )
            stmts_to_run_indices = self.complete_later_closure_calls(
                stmts_to_run_indices,
                simulation_trace,
            )
            stmts_to_run_indices = self._complete_import_path_setup(
                stmts_to_run_indices,
                simulation_trace,
            )
            stmts_to_run_indices = self._reopen_drawn_inputs(
                stmts_to_run_indices,
                simulation_trace,
            )
            stmts_to_run_indices = self.rerun_what_changes_kept_sharers(
                stmts_to_run_indices,
                simulation_trace,
                restored_statements_info,
                result.kept_sharers,
            )
            stmts_to_run_indices = self._redraw_remade_streams(
                stmts_to_run_indices,
                simulation_trace,
                check,
                None,
                restored_codes={info.get("code") for info in restored_statements_info},
            )
            if len(stmts_to_run_indices) == before:
                break

        restored_statements_info = self._drop_scheduled_from_restored(
            simulation_trace,
            stmts_to_run_indices,
            restored_statements_info,
        )
        skipped_metrics = self.restorer.collect_skipped_statement_metrics(
            simulation_trace,
            stmts_to_run_indices,
            restored_statements_info,
            virtual_modules,
            sim.stmt_lookup_times,
        )
        restored_statements_info.extend(skipped_metrics)
        restored_statements_info = self.file_writers.note_stale_exports(
            simulation_trace, stmts_to_run_indices, restored_statements_info, stale_exports
        )

        stmts_to_run_indices = self._schedule_loop_var_contexts(stmts_to_run_indices, simulation_trace)
        stmts_to_run_indices = self.loop_rules.filter_accumulator_reinits(
            stmts_to_run_indices, simulation_trace, sim.vars_mutated_by_loops
        )
        stmts_to_run_indices = self._dedup_sorted_indices(stmts_to_run_indices)
        gap = (
            self._unclosed_read(stmts_to_run_indices, simulation_trace)
            or self._overwritten_read(
                stmts_to_run_indices, simulation_trace, check, virtual_lineage, restored_statements_info
            )
            or self._failing_import_left_out(stmts_to_run_indices, simulation_trace)
            or self._past_a_forward_read(stmts_to_run_indices, simulation_trace, check)
            or self._writes_what_was_defined_again(stmts_to_run_indices, simulation_trace)
            or self._reads_a_setting_changed_since(stmts_to_run_indices, simulation_trace)
            or self._calls_on_a_global_changed_below(
                stmts_to_run_indices, simulation_trace, virtual_lineage, virtual_modules, check
            )
        )
        if gap is not None:
            raise gap
        restored_statements_info = self._drop_scheduled_from_restored(
            simulation_trace,
            stmts_to_run_indices,
            restored_statements_info,
        )

        # Last, once no other pass can take them for statements that run
        # (and plan what they read): the draws from a name the kernel does
        # not hold yet, run only if it turns out a stream.
        sure_indices = list(stmts_to_run_indices)
        stmts_to_run_indices = self._redraw_remade_streams(
            stmts_to_run_indices,
            simulation_trace,
            check,
            draws_if_stream,
            restored_codes={info.get("code") for info in restored_statements_info},
        )
        stmts_to_run_indices, inputs_of_draws = self._plan_inputs_of_conditional_draws(
            sure_indices, stmts_to_run_indices, simulation_trace, draws_if_stream, virtual_lineage, virtual_modules
        )
        statements_to_reexecute: list[str] = []
        sure = {
            simulation_trace[idx].stmt_code
            for idx in stmts_to_run_indices
            if idx not in draws_if_stream and idx not in inputs_of_draws
        }
        for idx in stmts_to_run_indices:
            stmt_code = simulation_trace[idx].stmt_code
            statements_to_reexecute.append(stmt_code)
            if idx in draws_if_stream and stmt_code not in sure:
                self.draws_if_stream[stmt_code] = draws_if_stream[idx]
            if idx in inputs_of_draws and stmt_code not in sure:
                self.inputs_of_draws[stmt_code] = frozenset(
                    simulation_trace[d].stmt_code for d in inputs_of_draws[idx]
                ) | self.inputs_of_draws.get(stmt_code, frozenset())
            trace_event("schedule_reexec", stmt=stmt_code[:80])
            logger.debug("[UPSTREAM] Scheduled for execution: %s", stmt_code[:40])

        restored_statements_info.reverse()

        vars_updated_by_trace: set[str] = set()
        for stmt_code in statements_to_reexecute:
            try:
                _, outputs = CodeAnalyzer.analyze_code_block(stmt_code)
                vars_updated_by_trace.update(outputs)
            except (SyntaxError, ValueError):
                logger.debug("Failed to analyze statement for variable outputs: %.40s", stmt_code)

        self.unsaved_edits.reapply_unsaved_extensions(
            broken_vars,
            vars_updated_by_trace,
            simulation_trace,
            notebook_cells,
            statements_to_reexecute,
            earlier_text=check.earlier_text,
        )

        return ReexecutionPlan(statements_to_reexecute, restored_statements_info, total_restore_time)

    def _unclosed_read(self, stmts_to_run_indices: list[int], simulation_trace: list) -> UpstreamRepairGap | None:
        """The gap, when a statement of the plan would read a name at
        another version than a run from the top gives it there.

        The plan runs its statements in notebook order. A name a statement
        reads then holds what the last re-run statement above it wrote, or
        else what the kernel holds. Either must be the version the statement
        read in the simulation (``input_hashes``); one that is not, re-run,
        computes on values a run from the top never has: in E8, the
        ``accuracy_score(y_test, y_pred)`` of cell 16 ran on the ``y_pred``
        of a loop in cell 23 and failed the cell. Refused only on evidence:
        the version it would read is one a statement of the notebook made
        (the kernel's lineage of a loop's names may be one no statement
        makes, and says nothing). A def reads nothing when it runs. A name
        an import re-run binds holds the module (or what it holds) as a run
        from the top has it there, whatever lineage the simulation gave the
        import: a reloaded module's import was keyed on the edited file
        while the statements below read the module the kernel holds.
        """
        made: dict[str, set[str]] = {}
        for entry in simulation_trace:
            for name, lineage in (entry.produced_lineages or {}).items():
                made.setdefault(name, set()).add(lineage)
        live = self.tracking_state.variable_lineage
        holds: dict[str, str | None] = {}
        for i in stmts_to_run_indices:
            entry = simulation_trace[i]
            if not _is_definition(entry.stmt_code):
                for name in sorted(entry.inputs or ()):
                    consumed = (entry.input_hashes or {}).get(name)
                    if consumed is None:
                        continue
                    if name in holds:
                        have = holds[name]
                    else:
                        have = live.get(name)
                        if have not in made.get(name, ()):
                            continue
                    if have is None or have == consumed:
                        continue
                    return self._gap(simulation_trace, i, name, consumed)
            imports = import_only(entry.stmt_code)
            for name in entry.outputs or ():
                holds[name] = None if imports else (entry.produced_lineages or {}).get(name)
        return None

    def _failing_import_left_out(
        self, stmts_to_run_indices: list[int], simulation_trace: list
    ) -> UpstreamRepairGap | None:
        """The gap, when the plan re-runs statements below an import it
        leaves out that never bound its names here and would fail.

        A run from the top stops at that import, so nothing below it runs;
        the plan, re-running only the statements the cell needs, ran past
        it: ``from typing import Dict`` re-run without the failing ``from
        parse import parse`` above it, and a cell that a plain kernel fails
        with ``NameError`` ran. Refused only on evidence: the module (or the
        name taken from a module already loaded) cannot be found. An import
        whose names the kernel holds ran here, and is not asked about.
        """
        if not stmts_to_run_indices:
            return None
        last = max(stmts_to_run_indices)
        scheduled = set(stmts_to_run_indices)
        user_ns = self._user_ns()
        for j in range(last):
            if j in scheduled:
                continue
            entry = simulation_trace[j]
            if not import_only(entry.stmt_code):
                continue
            outputs = set(entry.outputs or ())
            if not outputs or all(name in user_ns for name in outputs):
                continue
            failure = _import_failure(entry.stmt_code)
            if failure is None:
                continue
            first = simulation_trace[min(k for k in scheduled if k > j)]
            logger.debug("[UPSTREAM] Plan runs past [%s], an import that would fail (%s); not re-running", j, failure)
            return UpstreamRepairGap(
                f"Cash would re-run statements below {entry.stmt_code.splitlines()[0][:60]!r}, which would fail",
                stmt_code=first.stmt_code,
                error_text=f"a run from the top stops above it, at an import that fails ({failure})",
                producer=entry.stmt_code,
                cell_no=entry.cell + 1 if entry.cell >= 0 else None,
                planned=True,
            )
        return None

    def _writes_what_was_defined_again(
        self, stmts_to_run_indices: list[int], simulation_trace: list
    ) -> UpstreamRepairGap | None:
        """The gap, when the plan re-runs a file writer on a value in memory
        that holds a function or class a cell below the writer defined again.

        The writer pickles it (``joblib.dump(final_model, ...)``), and pickle
        finds the function by its name, which holds the one defined again
        now: "it's not the same object as __main__.column_ratio", where a run
        from the top writes above that cell and the name still holds the
        function the value holds. Re-run, the writer fails, and leaves a
        half-written file behind. Refused only on evidence: a value the
        writer reads from the kernel, not one the plan makes again first,
        holds such an object (`held_functions.defined_again_held`).
        """
        user_ns = self._user_ns()
        if not user_ns:
            return None
        lineages = self.tracking_state.variable_lineage
        remade: set[str] = set()
        for i in stmts_to_run_indices:
            entry = simulation_trace[i]
            if not _is_definition(entry.stmt_code) and statement_writes_files(entry.stmt_code):
                for name in sorted(entry.inputs or ()):
                    if name in remade or name not in user_ns:
                        continue
                    held = defined_again_held(user_ns[name], user_ns, lineages.get(name))
                    gap = self._defined_again_gap(simulation_trace, i, name, held) if held else None
                    if gap is not None:
                        return gap
            remade.update(entry.outputs or ())
        return None

    def _reads_a_setting_changed_since(
        self, stmts_to_run_indices: list[int], simulation_trace: list
    ) -> UpstreamRepairGap | None:
        """The gap, when the plan re-runs a statement that reads an
        environment variable a statement of the notebook below it changed
        since it ran (`recorded_reads.changed_since_read`).

        The simulation keys such a statement with what it read when it ran
        (`recorded_reads.choose`), as a run from the top reads it above a
        setting below it. Re-run now, it reads the changed value, so it
        gives what the simulation did not take it for: Run All of
        ``os.environ['M'] = '9'`` with ``def mode()`` reading it, ``i =
        mode() + 1``, then ``os.environ['M'] = '1'``, then a cell that hands
        ``i`` to a function changing its argument; run alone again, that
        cell's check re-ran ``i = mode() + 1`` and the cell got ``i == 2``
        where every plain run has 10. Refused only on evidence: the value
        read now is the one a statement of the notebook left, and no
        statement above the re-run one makes it: one there (a setting edited
        and run again) is what a run from the top reads, and the re-run
        follows it.
        """
        record = self.tracking_state.reads
        if record is None or not record.read_by_code or not stmts_to_run_indices:
            return None
        user_ns = self._user_ns()
        for i in stmts_to_run_indices:
            entry = simulation_trace[i]
            recorded = record.read_by_code.get(entry.stmt_code)
            if recorded is None or not recorded.env:
                # Module data alone: `changed_since_read` weighs the
                # environment only, so nothing is read again for it.
                continue
            changed = changed_since_read(
                recorded, read_parts(entry.stmt_code, user_ns), record.writes, self._in_notebook
            )
            if changed is None:
                continue
            label, write = changed
            made = strip_markers(write.code).strip()
            if any(strip_markers(simulation_trace[k].stmt_code).strip() == made for k in range(i)):
                # A statement above it makes the value (a setting edited and
                # run again): a run from the top reads it there too.
                continue
            setter = next(
                (
                    simulation_trace[k]
                    for k in range(i + 1, len(simulation_trace))
                    if strip_markers(simulation_trace[k].stmt_code).strip() == made
                ),
                None,
            )
            what = label.split(":", 1)[-1]
            logger.debug("[UPSTREAM] Plan re-runs [%s], which reads %r as a statement below set it", i, what)
            return UpstreamRepairGap(
                f"Cash would re-run {entry.stmt_code.splitlines()[0][:60]!r}, which reads {what!r} "
                "as a statement below it set it",
                stmt_code=entry.stmt_code,
                error_text=f"it would read {what!r} as a statement below it set it, not as a run from the top has it there",
                producer=write.code,
                cell_no=setter.cell + 1 if setter is not None and setter.cell >= 0 else None,
                planned=True,
                after=True,
            )
        return None

    def _calls_on_a_global_changed_below(
        self,
        stmts_to_run_indices: list[int],
        simulation_trace: list,
        virtual_lineage: dict[str, str],
        virtual_modules: set[str],
        check: CellCheck | None = None,
    ) -> UpstreamRepairGap | None:
        """The gap, when the plan re-runs a statement whose called functions
        read a global at another version than a run from the top gives
        them there: one a statement below it changed, which the plan does
        not undo first.

        `_unclosed_read` asks it of the names a statement spells; a function
        reads its globals when it is called, so ``t = {'a': add(6)}``, with
        ``add`` returning ``x + CFG['k']``, reads ``CFG`` too. A cell below
        that set ``CFG['k'] = 0`` left the kernel with the later version, and
        the re-run gave 6 where every plain run has 12. A global bound anew
        below (``K = 0``) has its producers re-run around the reader
        (`_complete_shadowed_var_producers`); one changed in place does not.
        Refused only on evidence: the version the kernel holds is the one a
        statement below the re-run one made, that statement is not the
        re-run one itself, and its text does not change only parts of the
        global that the functions' definitions never read (``C['t'].append(1)``
        below a function reading ``C['r']``: `_parts_used`), and the functions
        do not change the global themselves (``CALLS.append`` in a method: a
        log of what they did, `_defs_change`). A change made through a helper
        the statement below calls (``set_k(0)``, whose body does ``CFG['k'] =
        0``) is refused as one its text spells: the kernel holds the changed
        version either way, and the text tells no part apart. A generator or
        an iterator is left to the passes that redraw it, and a module
        carries its own key.

        The statement below may be in the checked cell or under it, out of
        the trace (`_changed_at_or_below`): ``box = Box(rated(3))``, with
        ``rated`` reading ``CFG['tags']`` and ``CFG['tags'].append(4)`` in
        the last cell, was rebuilt for a re-run of ``box.add(3)`` after Run
        All and gave ``box.n`` 14, where plain Python keeps 13.
        """
        if not stmts_to_run_indices:
            return None
        below_cell = self._changed_at_or_below(check)
        live = self.tracking_state.variable_lineage
        user_ns = self._user_ns()
        holds: dict[str, str | None] = {}
        for i in stmts_to_run_indices:
            entry = simulation_trace[i]
            if not _is_definition(entry.stmt_code):
                named = set(entry.inputs or ())
                outputs = set(entry.outputs or ())
                try:
                    callee = self.callables.callee_globals(named, virtual_lineage, virtual_modules or set())
                except (TypeError, ValueError, AttributeError, RecursionError):
                    callee = set()
                reached = named | callee
                for name in sorted(callee - named - outputs):
                    gap = self._callee_read_gap(simulation_trace, i, name, reached, holds, live, user_ns, below_cell)
                    if gap is not None:
                        return gap
            imports = import_only(entry.stmt_code)
            for name in entry.outputs or ():
                holds[name] = None if imports else (entry.produced_lineages or {}).get(name)
        return None

    def _changed_at_or_below(self, check: CellCheck | None) -> Callable[[str], tuple[str, int] | None] | None:
        """For `_callee_read_gap`: the statement that last wrote a name and
        the cell holding it, when that cell is the checked one or one under
        it; None for a name last written above, or when the check holds no
        cells."""
        cells = attribute_or(check, "notebook_cells")
        at = attribute_or(check, "current_cell_idx")
        if not cells or at is None or at < 0:
            return None
        codes = self.tracking_state.executed_cell_codes

        def find(name: str) -> tuple[str, int] | None:
            code = codes.get(name)
            if not code:
                return None
            code = strip_markers(code).strip()
            return next(((code, c) for c in range(at, len(cells)) if cell_holds_statement(cells[c], code)), None)

        return find

    @staticmethod
    def _callee_read_gap(
        simulation_trace: list,
        i: int,
        name: str,
        reached: set[str],
        holds: Mapping[str, str | None],
        live: Mapping[str, str],
        user_ns: Mapping[str, Any],
        below_cell: Callable[[str], tuple[str, int] | None] | None = None,
    ) -> UpstreamRepairGap | None:
        """`_calls_on_a_global_changed_below` for the global *name* the
        callees of re-run statement *i* read; *reached* names the functions
        the statement reaches, its own names among them. *below_cell* gives
        the statement at or below the checked cell that last wrote a name,
        with its cell (`_changed_at_or_below`)."""
        if name not in user_ns:
            return None
        value = user_ns[name]
        if (
            isinstance(value, (types.ModuleType, Iterator))
            or rng_carrier_kind(value) is not None
            or callable(value)
            or isinstance(value, type)
        ):
            return None
        p = latest_producer(simulation_trace, name, before=i)
        consumed = (simulation_trace[p].produced_lineages or {}).get(name) if p is not None else None
        if consumed is None:
            return None
        if name in holds:
            return None  # the plan re-runs a statement making it above the reader
        have = live.get(name)
        if have is None or have == consumed:
            return None
        setter = next(
            (
                j
                for j in range(len(simulation_trace) - 1, i, -1)
                if (simulation_trace[j].produced_lineages or {}).get(name) == have
            ),
            None,
        )
        entry = simulation_trace[i]
        if setter is not None:
            below_code, below_cell_idx = simulation_trace[setter].stmt_code, simulation_trace[setter].cell
        else:
            # No statement above made the version the kernel holds: one in
            # the checked cell or under it may have, which the trace does
            # not hold.
            found = below_cell(name) if below_cell is not None else None
            if found is None:
                return None
            below_code, below_cell_idx = found
        # Spelled apart: ``C['t'].append(1)`` below, and the functions read
        # only ``C['r']``. A re-run reads what a run from the top reads.
        # A text that never spells the global changed it through a helper it
        # calls (``set_k(0)``, whose body does ``CFG['k'] = 0``): no part is
        # told apart, so it counts as changed whole.
        changed = _parts_used(parse_cached(strip_markers(below_code)), name) or None
        if _defs_change(simulation_trace, i, reached, name):
            # The functions keep it themselves (``CALLS.append(name)``): what
            # it holds is what they did, not what they compute from.
            return None
        read = _parts_read_by_defs(simulation_trace, i, reached, name) if changed else None
        if changed and read is not None and changed.isdisjoint(read):
            return None
        logger.debug("[UPSTREAM] Plan re-runs [%s], whose callees read %r as %r below left it", i, name, below_code)
        return UpstreamRepairGap(
            f"Cash would re-run {entry.stmt_code.splitlines()[0][:60]!r}, whose functions read {name!r} "
            "as a statement below it changed it",
            stmt_code=entry.stmt_code,
            error_text=(
                f"the functions it calls would read {name!r} as a statement below it changed it, "
                "not as a run from the top has it there"
            ),
            producer=below_code,
            cell_no=below_cell_idx + 1 if below_cell_idx >= 0 else None,
            planned=True,
            after=True,
        )

    @staticmethod
    def _defined_again_gap(simulation_trace: list, i: int, name: str, held: str) -> UpstreamRepairGap | None:
        """The :class:`UpstreamRepairGap` for writer *i* pickling *name*,
        which holds *held* (``module.qualname``) as defined before a statement
        below the writer defined it again, naming that statement; None when
        no statement below binds it: a run from the top meets the same
        object there."""
        entry = simulation_trace[i]
        module, _, qualname = held.partition(".")
        bound = qualname.split(".")[0] if module == "__main__" else module
        again = next(
            (
                simulation_trace[j]
                for j in range(len(simulation_trace) - 1, i, -1)
                if bound in (simulation_trace[j].outputs or ())
            ),
            None,
        )
        if again is None:
            return None
        logger.debug("[UPSTREAM] Plan re-runs [%s], which would pickle %r holding %s defined again", i, name, held)
        return UpstreamRepairGap(
            f"Cash would re-run {entry.stmt_code.splitlines()[0][:60]!r}, which would pickle {name!r}",
            stmt_code=entry.stmt_code,
            error_text=f"it would pickle {name!r}, which holds {qualname} as defined before a cell below defined it again",
            producer=again.stmt_code,
            cell_no=again.cell + 1 if again.cell >= 0 else None,
            planned=True,
            after=True,
        )

    @staticmethod
    def _past_a_forward_read(
        stmts_to_run_indices: list[int], simulation_trace: list, check: CellCheck
    ) -> UpstreamRepairGap | None:
        """The gap, when the plan re-runs a statement of a cell a run from
        the top never gets through, or of one below it.

        Such a cell reads a name only a cell below it binds, so a run from
        the top raises ``NameError`` in it and runs nothing after. The
        kernel got through it on a name a cell below had left in memory,
        and no re-run can rebuild what that run made: the plan re-ran the
        ``nps = {}`` above ``for v, g in sv.groupby(...)`` without the
        loop it fills, which the simulation leaves out (its last run under
        cash raised there), and a report below wrote the emptied dict to
        its summary file. Refused only on evidence: a cell above this one
        reads, when it runs, a name that only a cell below it binds.
        """
        cells, current = check.notebook_cells, check.current_cell_idx
        if not stmts_to_run_indices or not cells or current is None:
            return None
        found = first_forward_read(tuple(cells), current)
        if found is None:
            return None
        cell, name, binder = found
        past = [i for i in stmts_to_run_indices if simulation_trace[i].cell >= cell]
        if not past:
            return None
        first = simulation_trace[past[0]]
        logger.debug("[UPSTREAM] Plan runs past cell %s, which reads %r before it is bound; not re-running", cell, name)
        binding = cells[binder].strip()
        producer = binding.splitlines()[0] if binding else name
        return UpstreamRepairGap(
            f"Cash would re-run {first.stmt_code.splitlines()[0][:60]!r}, which a run from the top never reaches",
            stmt_code=first.stmt_code,
            error_text=(
                f"a run from the top stops at cell {cell + 1} with NameError: it reads {name!r}, "
                f"which only cell {binder + 1} below it binds"
            ),
            producer=producer,
            cell_no=binder + 1,
            planned=True,
        )

    @staticmethod
    def _overwritten_read(
        stmts_to_run_indices: list[int],
        simulation_trace: list,
        check: CellCheck,
        virtual_lineage: dict[str, str],
        restored_statements_info: list[dict],
    ) -> UpstreamRepairGap | None:
        """The gap, when the plan leaves a name the cell reads at an earlier
        version than a run from the top hands the cell.

        A re-run statement writes each of its outputs again. A statement
        below it that writes one of them anew, and that the plan neither
        re-runs nor restores after it, leaves the cell reading the re-run's
        version: in E8 a repair re-ran the ``train_test_split`` of the moons
        data for ``X_test``, not the MNIST split below it, and
        ``estimator.score(X_test, ...)`` failed on 2 features for 784.
        Refused only on evidence: a statement below the re-run one makes
        the version the cell reads. A name the re-run one is only taken to
        change (``TraceEntry.taken_as_changed``) it does not write anew,
        unless an earlier re-run made it: else the cell reads what the
        statements below left, and the repair puts its lineage back
        (``UpstreamChecker._keep_what_a_rerun_took_as_changed``).
        """
        reads = check.required_inputs or set()
        if not reads or not stmts_to_run_indices:
            return None
        written_at: dict[str, int] = {}
        for i in sorted(stmts_to_run_indices):
            taken = simulation_trace[i].taken_as_changed
            for name in simulation_trace[i].outputs or ():
                if name not in taken or name in written_at:
                    written_at[name] = i
        for info in restored_statements_info:
            position = info.get("position")
            if isinstance(position, int):
                for name in info.get("restored_vars") or ():
                    if written_at.get(name, -1) < position:
                        written_at[name] = position
        scheduled = set(stmts_to_run_indices)
        for name in sorted(reads):
            at = written_at.get(name)
            if at is None or at not in scheduled:
                continue
            wrote = (simulation_trace[at].produced_lineages or {}).get(name)
            wants = virtual_lineage.get(name)
            if wrote is None or wants is None or wrote == wants:
                continue
            below = next(
                (
                    p
                    for p in range(len(simulation_trace) - 1, at, -1)
                    if (simulation_trace[p].produced_lineages or {}).get(name) == wants
                ),
                None,
            )
            if below is None:
                continue
            producer = simulation_trace[below]
            logger.debug(
                "[UPSTREAM] Plan not closed: the cell would read %r as [%s] leaves it; not re-running", name, at
            )
            return UpstreamRepairGap(
                f"Cash would leave {name!r} as {simulation_trace[at].stmt_code.splitlines()[0][:60]!r} writes it, "
                "not as a run from the top hands it to this cell",
                stmt_code=simulation_trace[at].stmt_code,
                error_text=(
                    f"this cell would read {name!r} as that statement leaves it, not as a run from the top has it here"
                ),
                producer=producer.stmt_code,
                cell_no=producer.cell + 1 if producer.cell >= 0 else None,
                planned=True,
                after=True,
            )
        return None

    @staticmethod
    def _gap(simulation_trace: list, i: int, name: str, consumed: str) -> UpstreamRepairGap:
        """The :class:`UpstreamRepairGap` for statement *i* reading *name*
        at another version than *consumed*, naming the statement that
        makes that version."""
        entry = simulation_trace[i]
        producer = next(
            (
                simulation_trace[p]
                for p in range(i - 1, -1, -1)
                if (simulation_trace[p].produced_lineages or {}).get(name) == consumed
            ),
            None,
        )
        producer_code = producer.stmt_code if producer is not None else name
        cell_no = producer.cell + 1 if producer is not None and producer.cell >= 0 else None
        error_text = f"it would read {name!r} as another statement leaves it, not as a run from the top has it there"
        logger.debug("[UPSTREAM] Plan not closed: [%s] would read %r at another version; not re-running", i, name)
        return UpstreamRepairGap(
            f"Cash would re-run {entry.stmt_code.splitlines()[0][:60]!r} on a {name!r} a run from the top "
            "does not give it there",
            stmt_code=entry.stmt_code,
            error_text=error_text,
            producer=producer_code,
            cell_no=cell_no,
            planned=True,
        )

    def rerun_what_changes_kept_sharers(
        self,
        stmts_to_run_indices: list[int],
        simulation_trace: list,
        restored: list[dict],
        kept: set[str],
    ) -> list[int]:
        """Rebuild a variable the classifier kept live beside a rebuilt one
        it shares an object with (``ClassificationResult.kept_sharers``)
        after all, when a statement of the plan changes it.

        The classifier keeps it only when nothing the backward scan can
        re-run changes it; a later pass of the plan (a file writer, a
        producer brought in for an input) may still schedule one that does.
        Changed again on top of the change it already had, it would hold
        what no Run All gives. Then it is made again as the full cascade
        made it: every statement from its last binding on that changes it,
        each statement restored with a variable sharing an object with it
        re-run instead (a restore anchored it to the old object), and so on
        for every kept variable those change. *kept* loses the names."""
        if not kept or not stmts_to_run_indices:
            return stmts_to_run_indices
        scheduled = set(stmts_to_run_indices)
        changes = what_each_statement_changes(simulation_trace)
        changed = {name for i in scheduled for name in changes[i] if name in kept}
        if not changed:
            return stmts_to_run_indices
        edges = self.tracking_state.derivation_edges
        user_ns = self.shell.user_ns
        while changed:
            kept -= changed
            logger.debug("[UPSTREAM] %s, kept live, is changed by the plan. Rebuilding it.", sorted(changed))
            reach = set(changed)
            todo = list(changed)
            while todo:
                for partner in shared_object_partners(edges, todo.pop()):
                    if partner not in reach and partner in user_ns:
                        reach.add(partner)
                        todo.append(partner)
            for name in changed:
                start = 0
                for i, entry in enumerate(simulation_trace):
                    if name in (entry.outputs or ()) and name in CodeAnalyzer.analyze_code_block(entry.stmt_code)[1]:
                        start = i
                for i in range(start, len(simulation_trace)):
                    if name in changes[i]:
                        scheduled.add(i)
            for info in restored:
                position = info.get("position")
                if isinstance(position, int) and reach & set(info.get("restored_vars") or ()):
                    scheduled.add(position)
            changed = {name for i in scheduled for name in changes[i] if name in kept}
        return sorted(scheduled)

    def _reopen_drawn_inputs(self, stmts_to_run_indices: list[int], simulation_trace: list) -> list[int]:
        """Schedule the statement that made each open file, generator or
        iterator a scheduled statement draws from, and every statement
        between them that draws from it too.

        Such a value moves as it is read and cannot be put back. The kernel's
        one has already been read by the statement's earlier run, so the
        statement run again alone reads what is left: ``lines =
        f.readlines()`` re-run without ``f = open(path)`` read no lines, and
        every cell below ran on an empty list. A run from the top opens the
        file again first, so the plan does too.

        A value no statement above makes afresh cannot be had as a run from
        the top has it: the plan is refused (:class:`UpstreamRepairGap`) and
        the cell runs as written. A stream open for writing is left alone:
        making it again would empty its file.
        """
        if not stmts_to_run_indices:
            return stmts_to_run_indices
        user_ns = self._user_ns()
        scheduled = set(stmts_to_run_indices)
        for i in sorted(stmts_to_run_indices):
            entry = simulation_trace[i]
            inputs = set(entry.inputs or ())
            if not inputs:
                continue
            drawn = {name for name in inputs if _drawn_in_place(user_ns.get(name, None))}
            if not drawn:
                continue
            try:
                drawn &= consumed_input_names(parse_cached(textwrap.dedent(entry.stmt_code)))
            except (SyntaxError, ValueError, TypeError):
                continue
            for name in sorted(drawn):
                if any(name in (simulation_trace[j].outputs or ()) for j in scheduled if j < i):
                    continue
                producer = next(
                    (
                        j
                        for j in range(i - 1, -1, -1)
                        if name in (simulation_trace[j].outputs or ())
                        and name not in (simulation_trace[j].inputs or ())
                    ),
                    None,
                )
                if producer is None:
                    raise UpstreamRepairGap(
                        f"Cash would re-run {entry.stmt_code.splitlines()[0][:60]!r} on a {name!r} already read",
                        stmt_code=entry.stmt_code,
                        error_text=(
                            f"it reads {name!r}, which moves as it is read and which no statement above makes again"
                        ),
                        producer=name,
                        cell_no=None,
                        planned=True,
                    )
                added = [producer]
                for j in range(producer + 1, i):
                    if j in scheduled or name not in (simulation_trace[j].inputs or ()):
                        continue
                    try:
                        between = consumed_input_names(parse_cached(textwrap.dedent(simulation_trace[j].stmt_code)))
                    except (SyntaxError, ValueError, TypeError):
                        between = frozenset({name})
                    if name in between:
                        added.append(j)
                new = [j for j in added if j not in scheduled]
                if new:
                    logger.debug(
                        "[UPSTREAM] [%s] draws from %r, already read: re-running %s with it", i, name, sorted(new)
                    )
                    trace_event("reopen_drawn_input", stmt=entry.stmt_code[:80], name=name, added=sorted(new))
                    scheduled.update(new)
        if len(scheduled) == len(stmts_to_run_indices):
            return stmts_to_run_indices
        return sorted(scheduled)

    def _schedule_consumable_producer_touches(
        self,
        stmts_to_run_indices: list[int],
        simulation_trace: list,
        consumable_broken_vars: set[str],
    ) -> list[int]:
        """Schedule every upstream statement that FILLS a broken consumable.

        The backward scan schedules the producers of a broken var — statements
        with the var among their trace ``outputs``. That is not enough to rebuild
        a consumable, because the statements that *fill* it usually do not own it
        as an output::

            q = Queue()                  outputs={'q'}   <- scheduled
            for i in range(3):
                q.put(i)                 outputs={'i'}   <- NOT scheduled

        ``put`` is not in ``MUTATING_METHODS`` (so the static detector does not
        attribute it), and the runtime's broad-precise mutation observation skips
        control-structure bodies (the simulation treats a loop as one unit), so
        the loop's mutation of ``q`` is invisible from both sides. Re-running only
        ``q = Queue()`` hands the consumer a fresh EMPTY queue — turning
        ``got=[]`` into ``got=[]`` again. (The same notebook with a TOP-LEVEL
        ``q.put(1)`` already worked: there the runtime observes the receiver and
        the trace does carry ``q`` as an output.)

        So for a var broken by the consumable channel specifically, also schedule
        any upstream statement that *draws on or feeds* it — reusing the same
        consumption analysis that scoped the channel. ``q.put(i)`` and a
        first-half consumer (``first3 = [next(it) for _ in range(3)]``) both
        qualify; a reporting read (``n = q.qsize()``) does not. Indices are
        merged and sorted, so ``q = Queue()`` still runs before the loop refills
        it.

        Scoped to ``consumable_broken_vars`` — vars this run's consumable probe
        actually flagged as diverged — so no other broken var's plan changes.

        A statement scheduled here runs again on everything else it changes
        on top of what it finds (``for i in range(3): heapq.heappop(h);
        q.get()``): each such name is rebuilt with it, from the statement that
        last made it afresh through every later one changing it, or the pops
        would be applied twice. When one of them has no such statement in the
        trace, the statement is not scheduled at all, and the reader runs on
        what it finds, as a plain run of that cell would.
        """
        if not consumable_broken_vars:
            return stmts_to_run_indices
        scheduled = set(stmts_to_run_indices)
        for i, entry in enumerate(simulation_trace):
            stmt_code, _outputs, inputs = entry.stmt_code, entry.outputs, entry.inputs
            touched = consumable_broken_vars & set(inputs or ())
            if not touched or i in scheduled:
                continue
            try:
                consumed = consumed_input_names(ast.parse(textwrap.dedent(stmt_code)))
            except (SyntaxError, ValueError, TypeError):
                continue
            if touched & consumed:
                rebuilds = _rebuilds_of_what_it_changes(simulation_trace, i, consumable_broken_vars)
                if rebuilds is None:
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "[UPSTREAM] Consumable-chain completion: not scheduling [%s]; a name it "
                            "changes in place cannot be rebuilt: %.60s",
                            i,
                            stmt_code,
                        )
                    continue
                scheduled.update(rebuilds)
                scheduled.add(i)
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "[UPSTREAM] Consumable-chain completion: scheduling [%s] which fills/draws %s: %.60s",
                        i,
                        sorted(touched & consumed),
                        stmt_code,
                    )
        return sorted(scheduled)

    def _redraw_remade_streams(
        self,
        stmts_to_run_indices: list[int],
        simulation_trace: list,
        check: CellCheck,
        draws_if_stream: dict[int, tuple[frozenset[str], bool]] | None,
        restored_codes: set[str | None] | frozenset[str] = frozenset(),
    ) -> list[int]:
        """Schedule, after each statement of the plan that makes an open file,
        a generator or an iterator afresh, every statement between it and the
        reader that draws from it, as a run from the top runs them.

        Such a value moves as it is read. Made again alone, it stands where
        it was made: ``f = open(path)`` re-run after a restart, without the
        ``header = f.readline()`` below it, and ``rows = f.readlines()`` in
        the cell read the header as a row. The draws are scheduled only when
        something reads the name after them: the cell, or a statement of the
        plan. A statement draws from it, and reads it, through a function,
        method or lambda of the notebook's it calls as well (`_calls_into`:
        ``a = take()`` below ``def take(): return next(stream)``).

        A name live in the kernel is seen for what it is; with
        *draws_if_stream* None only those are taken. One that is not (after a
        restart) cannot be told until the plan makes it, so its draws go
        into *draws_if_stream*: run only when the value the plan made moves
        as it is read (`_moved_by_reading`: a memo a call fills counts too,
        and a ``def`` under ``functools.lru_cache`` is known for one before
        it runs) or, for a module an import loads afresh, when the
        statement sets state on it (``a = lib.note(8)``). That call comes
        after every other pass, so none of them plans for a draw that may not run (``table.to_csv(OUT / ...)``
        taken for a draw from a re-made ``OUT`` brought the backtest that
        makes ``table`` in), nor finds one planned that it needs to run. A draw that also changes, on top of what it
        finds, a name no statement above makes afresh (``lines.append(
        f.readline())``) cannot be run again without applying that change
        twice: the plan is refused (:class:`UpstreamRepairGap`), at once for
        a live stream and as it runs for one that was not live.

        A statement the backward scan restored (*restored_codes*) is left as
        it is: a draw from a stream is never stored, so one restored drew
        from no stream, and taking it into the plan would drop its restore
        for a re-run the replay then leaves out (``big = (sleep(.4), k *
        1000)[1]`` restored below a re-run ``k = 5``). One that makes a
        stream counts as making it afresh, as one the plan runs does: the
        value it restores stands where it was made.
        """
        if not stmts_to_run_indices and not restored_codes:
            return stmts_to_run_indices
        user_ns = self._user_ns()
        required = set(check.required_inputs or ())
        scheduled = set(stmts_to_run_indices)
        sure_pass = draws_if_stream is None
        # A statement the backward scan restored made its value afresh as
        # well: ``stream = iter(range(5, 40))`` stored when it ran, under
        # load, came back where it was made, and ``b = next(stream)`` ran
        # on it without the ``a = next(stream)`` above.
        remade = [i for i, e in enumerate(simulation_trace) if i not in scheduled and e.stmt_code in restored_codes]
        for made_at in sorted(set(stmts_to_run_indices) | set(remade)):
            entry = simulation_trace[made_at]
            if import_only(entry.stmt_code):
                # A module, or a name taken from one: not made afresh here,
                # unless the import loads it for the first time.
                made = _modules_loaded_afresh(entry.stmt_code) if not sure_pass else set()
            else:
                outputs, inputs = set(entry.outputs or ()), set(entry.inputs or ())
                # ``box.it = iter(...)`` sets a stream afresh on what it
                # stores on, as ``it = iter(...)`` binds one.
                made = (outputs - inputs) | {name for name in outputs & inputs if _sets_on(entry.stmt_code, name)}
                # Nor does a statement only taken to change a name
                # (``memo_list(9).append(4)``, `TraceEntry.taken_as_changed`)
                # make it afresh: ``push(l2, 5)`` below it, run again,
                # appended its 5 a second time.
                made -= entry.taken_as_changed
            for name in sorted(made):
                live = name in user_ns
                # Known to move now: a live stream or memo, or a memo the
                # ``def`` makes (`_defines_a_memo`); the rest only once made.
                sure = _moved_by_reading(user_ns[name]) if live else _defines_a_memo(entry.stmt_code, name)
                # A live value that does not move as it is read (``s = S()``
                # the cache gave back, keeping ``self.xs = [1, 2, 3]``) is
                # still changed by a call handing it to a method or function
                # whose body changes it in place (``a = s.take()`` popping
                # from ``self.xs``): those draws run, the others stay out.
                changers_only = live and sure_pass and not sure
                if (sure != sure_pass and not changers_only) or (live and not sure_pass):
                    continue
                end = next(
                    (
                        j
                        for j in range(made_at + 1, len(simulation_trace))
                        if name in (simulation_trace[j].outputs or ())
                        and name not in (simulation_trace[j].inputs or ())
                    ),
                    len(simulation_trace),
                )
                # Drawn from, or changed, through a function, method or
                # lambda of the notebook's too (``a = f(8)`` with ``f``
                # calling ``lib.note``, ``a = outer(2)`` calling a memo,
                # ``a = take()`` calling ``next(stream)``): its text does
                # not name it, the callable's does. A draw planned to run
                # only if another name it may draw from is a stream (``gen``
                # for ``a = s.take()``, ``S`` calling ``gen()``) is asked
                # about this one too.
                drawers = [
                    j
                    for j in range(made_at + 1, end)
                    if (j not in scheduled or (draws_if_stream is not None and j in draws_if_stream))
                    and simulation_trace[j].stmt_code not in restored_codes
                    and (_draws(simulation_trace[j], name) or _calls_into(simulation_trace, j, name))
                    and (not changers_only or _changes_by_its_calls(simulation_trace, j, name, user_ns))
                ]
                if not drawers:
                    continue
                # The cell run reads it too through a method of it kept
                # under a name (``b = f()`` below ``f = s.take``).
                read_after = (
                    end == len(simulation_trace)
                    and (
                        name in required
                        or any(
                            _method_held_on(simulation_trace, read, len(simulation_trace), name)
                            for read in sorted(required)
                        )
                    )
                ) or any(
                    k in scheduled
                    and (name in (simulation_trace[k].inputs or ()) or _calls_into(simulation_trace, k, name))
                    for k in range(drawers[0] + 1, end)
                )
                if not read_after:
                    continue
                for j in drawers:
                    rebuilds = _rebuilds_of_what_it_changes(simulation_trace, j, {name})
                    if rebuilds is None and sure_pass:
                        raise _redraw_gap(simulation_trace[j].stmt_code, name)
                    new = ({j} | (rebuilds or set())) - scheduled
                    if draws_if_stream is not None:
                        for k in new | ({j} & draws_if_stream.keys()):
                            names, refused = draws_if_stream.get(k, (frozenset(), False))
                            draws_if_stream[k] = (names | {name}, refused or (k == j and rebuilds is None))
                    scheduled |= new
                    if new and logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "[UPSTREAM] [%s] makes %r again%s: re-running %s, which draw from it",
                            made_at,
                            name,
                            "" if sure_pass else " (run if it is a stream)",
                            sorted(new),
                        )
                    trace_event("redraw_remade_stream", name=name, added=sorted(new), live=live)
        if len(scheduled) == len(stmts_to_run_indices):
            return stmts_to_run_indices
        return sorted(scheduled)

    def _plan_inputs_of_conditional_draws(
        self,
        sure_indices: list[int],
        stmts_to_run_indices: list[int],
        simulation_trace: list,
        draws_if_stream: Mapping[int, object],
        virtual_lineage: dict[str, str],
        virtual_modules: set[str] | None,
    ) -> tuple[list[int], dict[int, set[int]]]:
        """Plan, for each draw `_redraw_remade_streams` left to run only if
        what it draws from turns out a stream (*draws_if_stream*), the
        producers of what else it reads that the plan does not run yet
        (`_complete_inputs_produced_before`), and return them, by trace
        index, with the draws each is made for.

        Planned last, the draw had nothing else plan its inputs: ``a =
        [next(stream) for _ in range(k)]`` ran without ``k = 2`` and raised
        a NameError, and ``a = g(8)``, ``g`` a lambda changing a module the
        plan imports again, was left out with no ``g`` to tell. They run
        only when a draw they are made for may run (`redraw_check`), as the
        draw does, so a draw that turns out none brings nothing in."""
        new_draws = sorted(set(stmts_to_run_indices) - set(sure_indices))
        if not new_draws:
            return stmts_to_run_indices, {}
        base = set(sure_indices)
        made_for: dict[int, set[int]] = {}
        for draw in new_draws:
            with_inputs = self._complete_inputs_produced_before(
                sorted(base | {draw}), simulation_trace, virtual_lineage, virtual_modules, start=[draw]
            )
            for idx in set(with_inputs) - base - {draw}:
                made_for.setdefault(idx, set()).add(draw)
        if not made_for:
            return stmts_to_run_indices, {}
        trace_event("conditional_draw_inputs", added=sorted(made_for))
        return sorted(set(stmts_to_run_indices) | set(made_for)), made_for

    def _complete_shadowed_var_producers(
        self,
        stmts_to_run_indices: list[int],
        simulation_trace: list,
        virtual_lineage: dict[str, str],
        loop_vars: set[str] | frozenset[str] = frozenset(),
        restored: frozenset[str] = frozenset(),
        virtual_modules: set[str] | None = None,
    ) -> list[int]:
        """Re-schedule all producers of a shadowed variable consumed at a stale version.

        A variable produced by more than one upstream statement (shadowed —
        e.g. ``x`` reassigned across several cells) lives in a single namespace
        slot, which holds only its FINAL version. The backward scan resolves an
        input by name against that final version, so when a scheduled statement
        actually consumed an EARLIER version (``y = x + 100`` reading the cell-1
        ``x`` while a later cell rebinds ``x``), only the consumer is scheduled
        and it re-executes against the wrong value.

        Detect that precisely: a scheduled statement whose recorded input lineage
        for a shadowed variable differs from that variable's final lineage
        consumed a non-final version. To re-materialise the namespace faithfully
        in trace order, schedule (a) the producer whose output lineage equals the
        CONSUMED version (so the consumer sees the right value) and (b) the
        producer whose output lineage equals the FINAL version (so the namespace
        ends in the correct state). Matching on lineage — not "all producers" —
        is what keeps a fully-overwritten earlier definition (e.g. a dead
        ``x = 123`` superseded by a later ``x = {...}``) out of the schedule.
        Gated on the version mismatch, so the common "consume the final version"
        case (and every non-shadowed variable) is untouched.

        A global a function the statement calls reads is consumed there too,
        at the version its latest producer above the statement makes (with
        *virtual_modules*, `SimulatedCallables.callee_globals`): ``d =
        priced(1)`` reads the ``RATE`` of the cell above, and a cell below
        binding ``RATE = [1]`` left the kernel with the final one. Re-run
        alone after ``RATE = 5`` became 8, it gave ``[1]``.
        """
        producers: dict[str, list[int]] = {}
        for i, entry in enumerate(simulation_trace):
            for v in entry.outputs:
                producers.setdefault(v, []).append(i)
        shadowed = {v for v, idxs in producers.items() if len(idxs) > 1}
        live_lineage = self.tracking_state.variable_lineage

        scheduled = set(stmts_to_run_indices)
        #: Statement index -> its input versions with its callees' globals,
        #: looked up once for the passes below.
        callee_versions: dict[int, dict[str, str]] = {}
        #: Shadowed name -> the last statement that binds it by its text.
        last_bound: dict[str, int] = {}
        if shadowed and virtual_modules is not None:
            for p, entry in enumerate(simulation_trace):
                for v in (text_bound_names(entry.stmt_code) or frozenset()) & shadowed:
                    last_bound[v] = p
        changed = True
        while changed:
            changed = False
            for i in list(scheduled):
                entry = simulation_trace[i]
                if _is_definition(entry.stmt_code):
                    # A def or class reads its body's globals when called, at
                    # whatever version they then are: defining it consumes
                    # none. Taken as a consumer, `def plot_region` re-ran the
                    # whole back-test cell the summary cell had just rebuilt.
                    continue
                inputs, input_hashes = entry.inputs, (entry.input_hashes or {})
                if shadowed and virtual_modules is not None:
                    if i not in callee_versions:
                        callee_versions[i] = self._with_callee_versions(
                            simulation_trace,
                            i,
                            inputs,
                            input_hashes,
                            shadowed,
                            last_bound,
                            virtual_lineage,
                            virtual_modules,
                        )
                    input_hashes = callee_versions[i]
                    inputs = [*inputs, *sorted(set(input_hashes) - set(inputs))]
                for v in inputs:
                    if v not in shadowed:
                        if v in producers and v not in loop_vars:
                            changed |= self._schedule_unshadowed_producer(
                                simulation_trace, scheduled, i, v, input_hashes.get(v), live_lineage.get(v)
                            )
                        continue
                    consumed = input_hashes.get(v)
                    final = virtual_lineage.get(v)
                    if consumed is None or final is None or consumed == final:
                        continue  # consumed the final version (or unknown) — no shadow hazard
                    wanted = {consumed, final}
                    for p in producers[v]:
                        if p in scheduled:
                            continue
                        produced = (simulation_trace[p].produced_lineages or {}).get(v)
                        if produced == consumed != final and self._kernel_holds(
                            simulation_trace, scheduled, p, v, restored
                        ):
                            continue
                        if produced in wanted:
                            scheduled.add(p)
                            changed = True
                            if logger.isEnabledFor(logging.DEBUG):
                                logger.debug(
                                    "[UPSTREAM] Shadow-completion: scheduling producer [%s] of "
                                    "shadowed '%s' (produced %s; consumed %s, final %s)",
                                    p,
                                    v,
                                    str(produced)[:8],
                                    str(consumed)[:8],
                                    str(final)[:8],
                                )
        return sorted(scheduled)

    def _with_callee_versions(
        self,
        simulation_trace: list,
        i: int,
        inputs: Iterable[str],
        input_hashes: dict[str, str],
        shadowed: set[str],
        last_bound: dict[str, int],
        virtual_lineage: dict[str, str],
        virtual_modules: set[str],
    ) -> dict[str, str]:
        """*input_hashes* with, for each shadowed global the callees of
        statement *i* read and it does not name, the lineage its latest
        producer above *i* makes: the version the call reads in a run from
        the top.

        Only a global a statement below *i* binds anew by its text (``RATE
        = [1]``): one only changed in place below (``log.append`` in a
        generator's draws) is the same object the call reads, and its
        versions are the in-place passes' to follow.

        And a global the call itself changes in place (one of *i*'s
        outputs): re-run, *i* changes it again, so it needs the version it
        read, not the one it left. ``l = [keep(1)]`` with ``keep``
        appending to ``K``: rebuilt alone for the cell below, it appended
        to the ``K`` its first run had left, and ``l`` held 2, not 1.
        Only while the kernel holds the global as *i* left it: then the
        change is *i*'s own. ``it = g()`` lists the ``log`` its draws
        append to, and a loop below drew; taken as ``it = g()``'s change,
        ``log = []`` and the cell above ran again for the draws below it."""
        named = set(inputs)
        callee = self.callables.callee_globals(named, virtual_lineage, virtual_modules) & shadowed
        found = dict(input_hashes)
        left = simulation_trace[i].produced_lineages or {}
        live = self.tracking_state.variable_lineage
        for v in sorted(callee - named):
            if last_bound.get(v, -1) <= i and (left.get(v) is None or live.get(v) != left[v]):
                continue
            p = latest_producer(simulation_trace, v, before=i)
            produced = (simulation_trace[p].produced_lineages or {}).get(v) if p is not None else None
            if produced is not None:
                found[v] = produced
        return found

    def _kernel_holds(
        self, simulation_trace: list, scheduled: set[int], p: int, v: str, restored: frozenset[str]
    ) -> bool:
        """Whether re-running statement *p* would leave *v* as it is: the
        kernel holds *v* as *p* makes it, no statement the plan re-runs
        before *p* changes it first, and nothing *p* reads is remade.

        The backward scan restores a statement's entry into the kernel, or
        the name never moved. Re-running *p* then makes what is already
        there, and brings in every statement above it that builds its
        inputs: ``data = df_final`` re-ran ``df_final = df.drop(...)``,
        whose entry the scan had just restored, and the ten statements
        building ``df`` above it, before the cell ran. What the plan re-runs
        after *p* runs on *v* either way.

        A name *p* reads that the scan restored (*restored*) or the plan
        re-runs before it is a new object, and *v* may hold the old one:
        ``named = [('a', a), ('b', b)]`` restored ahead of ``a`` and ``b``
        keeps estimators the voting fit no longer sees. Re-run, its restore
        takes the new ones.
        """
        produced = (simulation_trace[p].produced_lineages or {}).get(v)
        if produced is None or self.tracking_state.variable_lineage.get(v) != produced:
            return False
        # A lineage is not a value: the simulation records an import's
        # lineage for the names it binds whether or not the kernel binds them
        # (`_propagate_import_lineage`), as after a restart.
        if v not in self._user_ns():
            return False
        reads = set(simulation_trace[p].inputs or ())
        if reads & restored:
            return False
        return not any(j < p and ({v} | reads) & set(simulation_trace[j].outputs or ()) for j in scheduled)

    @staticmethod
    def _schedule_unshadowed_producer(
        simulation_trace: list, scheduled: set[int], i: int, v: str, consumed: str | None, live: str | None
    ) -> bool:
        """Schedule the one producer of *v* before scheduled statement *i*
        when *i* consumed what that producer makes and the kernel holds
        another version of *v* (*live*): a statement another pass brought
        in reads *v* as it is now. ``rows = [[SCALE, 2], [3, 4]]``, brought
        in for the shared list a later cell changes, ran on the ``SCALE`` of
        an earlier edit. A loop's names are left to the loop rules, whose
        lineages the kernel derives from values. Whether it was scheduled."""
        if consumed is None or live is None or consumed == live:
            return False
        p = latest_producer(simulation_trace, v, before=i)
        if p is None or p in scheduled:
            return False
        producer = simulation_trace[p]
        if (producer.produced_lineages or {}).get(v) != consumed or _is_control_code(producer.stmt_code):
            return False
        scheduled.add(p)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[UPSTREAM] Version completion: scheduling producer [%s] of '%s' for [%s] (consumed %s, live %s)",
                p,
                v,
                i,
                consumed[:8],
                live[:8],
            )
        return True

    def _schedule_conditional_producer_inits(
        self,
        stmts_to_run_indices: list[int],
        simulation_trace: list,
        broken_vars: set[str],
        restored: frozenset[str] = frozenset(),
    ) -> list[int]:
        """Schedule the unconditional initializer behind a conditional rebind.

        Pattern: ``x = 'default'`` followed by ``if flag: x = 'overridden'``.
        When ``flag`` flips and the conditional rebind is scheduled (it lists
        ``x`` among its outputs), the backward scan resolves ``x`` against that
        rebind and stops — it never schedules the earlier ``x = 'default'``
        initializer. Re-running only the conditional, whose branch no longer
        fires, leaves ``x`` at its stale prior value.

        Detect precisely: a SCHEDULED statement that outputs a broken var
        *conditionally only* — the var is in its ``outputs`` but NOT in its
        ``top_level_assigned_names`` (so it never assigns it unconditionally).
        For each such var, schedule the NEAREST EARLIER trace statement that
        DOES assign it unconditionally (in both ``outputs`` and
        ``top_level_assigned_names``) — the guaranteed init — so the namespace
        is correctly re-seeded before the (possibly skipped) conditional runs.

        Narrowing that keeps this off the cost-model floor-skip path: the
        trigger fires ONLY when a single scheduled statement *both* rebinds the
        var conditionally *and* lacks an unconditional assignment of it. A plain
        upstream ``scale = 17`` assigns its var unconditionally, so it is never a
        conditional rebind and never pulls in a spurious earlier init. We only
        reach back for an init when the scheduled statement genuinely cannot
        guarantee the var's value on its own.
        """
        if not broken_vars:
            return stmts_to_run_indices

        # Precompute per-statement unconditional-assignment names lazily.
        top_level_cache: dict[int, set[str]] = {}

        def _top_level(idx: int) -> set[str]:
            if idx not in top_level_cache:
                try:
                    top_level_cache[idx] = CodeAnalyzer.top_level_assigned_names(simulation_trace[idx].stmt_code)
                except (SyntaxError, ValueError):
                    top_level_cache[idx] = set()
            return top_level_cache[idx]

        scheduled = set(stmts_to_run_indices)
        additions: set[int] = set()

        for i in list(scheduled):
            entry = simulation_trace[i]
            outputs = entry.outputs
            cond_only_vars = {v for v in outputs if v in broken_vars and v not in _top_level(i)}
            if not cond_only_vars:
                continue
            for v in cond_only_vars:
                # Already covered by an earlier unconditional producer in the plan?
                if any(p < i and v in simulation_trace[p].outputs and v in _top_level(p) for p in scheduled):
                    continue
                # Find the NEAREST earlier guaranteed init of v.
                for p in range(i - 1, -1, -1):
                    if v in simulation_trace[p].outputs and v in _top_level(p):
                        if self._kernel_holds(simulation_trace, scheduled | additions, p, v, restored):
                            break
                        additions.add(p)
                        logger.debug(
                            "[UPSTREAM] Conditional-init: scheduling unconditional "
                            "initializer [%s] of '%s' behind conditional rebind [%s]",
                            p,
                            v,
                            i,
                        )
                        break

        if not additions:
            return stmts_to_run_indices
        return sorted(scheduled | additions)

    def _complete_inputs_produced_before(
        self,
        stmts_to_run_indices: list[int],
        simulation_trace: list,
        virtual_lineage: dict[str, str] | None = None,
        virtual_modules: set[str] | None = None,
        start: Iterable[int] | None = None,
    ) -> list[int]:
        """Give every scheduled statement a producer, before it, of each input
        that is not live; with *start*, only those statements, and the
        producers they bring in.

        The backward scan resolves an input by NAME, so a name bound twice
        resolves to its last producer. That is right while the name is live or
        the last producer runs first -- but ``import glob`` in cell 2 and again
        in cell 3, after a restart, resolved to cell 3's import, which runs
        AFTER cell 2's ``files = glob.glob(...)``: the replay raised
        ``NameError: glob`` and every jump downstream was refused until the
        imports were merged. The shadow pass above
        cannot see it: both imports bind the same lineage.

        With *virtual_lineage*, the globals the statement's callees read count
        as inputs too (``absent_callee_globals``), and for a statement that
        looks names up by a string (``reads_names_unseen``), every variable
        bound above it.

        A name the statement changes without its text binding it (a callee
        writing a global, ``f(5).append(4)`` taken as changing every
        variable) is an input as well: re-running the statement changes the
        object it finds there, so that object must be the one a run from the
        top hands it, never one a later statement made.
        """
        user_ns = self.shell.user_ns
        live_lineage = self.tracking_state.variable_lineage
        scheduled = set(stmts_to_run_indices)
        pending = sorted(scheduled if start is None else start)
        while pending:
            i = pending.pop(0)
            inputs = set(simulation_trace[i].inputs or ())
            bound = text_bound_names(simulation_trace[i].stmt_code)
            if bound is not None:
                inputs |= set(simulation_trace[i].outputs or ()) - bound
            if virtual_lineage is not None:
                inputs |= self.callables.absent_callee_globals(inputs, virtual_lineage, virtual_modules or set())
                if self.callables.reads_names_unseen(simulation_trace[i].stmt_code, inputs, virtual_lineage):
                    # ``y = eval('K * 10')``: it may read any variable bound
                    # above it, so each is brought up to date before it runs.
                    inputs |= {name for q in range(i) for name in simulation_trace[q].outputs}
            for v in sorted(inputs):
                if v not in user_ns and has_attribute(builtins, v):
                    continue
                if (
                    v in user_ns
                    and not self._live_is_behind_producer(simulation_trace, v, i, live_lineage)
                    and not _live_is_ahead_of_reader(simulation_trace, v, i, live_lineage, scheduled)
                ):
                    continue
                # The LATEST producer before the statement must run, not just
                # any earlier one: a scheduled `sales['timestamp'] = ...` does
                # not stand in for the `sales['refund'] = ...` between it and
                # its reader. Accepting it rebuilt a cleaning cell without the
                # refund write after a restart, and the summary below showed 0
                # refunds for three stores, silently.
                p = latest_producer(simulation_trace, v, before=i)
                if p is not None and p not in scheduled:
                    scheduled.add(p)
                    pending.append(p)
                    trace_event(
                        "input_producer_completion",
                        stmt=simulation_trace[p].stmt_code[:80],
                        var=v,
                        consumer=simulation_trace[i].stmt_code[:80],
                    )
        return sorted(scheduled)

    def _live_is_behind_producer(self, simulation_trace: list, var: str, before: int, live_lineage: dict) -> bool:
        """Is live *var* NOT what its latest producer before *before* makes?

        Live used to be enough. A user ran the export cell (``results["f1"] =
        ...`` in place), re-ran the sweep cell (``results`` rebound, no f1),
        then the chart cell: the plan re-ran ``best = results.sort_values(
        ['f1', ...])`` on the live table without the f1 write above it, and
        raised ``UpstreamStateError: 'f1'``.

        Behind only on evidence: the live lineage is what an EARLIER producer
        made. A live value matching no producer (a loop's iterations, an edit
        the file does not have yet) keeps the old answer, which is what a
        per-iteration loop's statements need.
        """
        p = latest_producer(simulation_trace, var, before=before)
        live = live_lineage.get(var)
        if p is None or live is None:
            return False
        produced = (simulation_trace[p].produced_lineages or {}).get(var)
        if produced is None or produced == live:
            return False
        return any(
            (simulation_trace[q].produced_lineages or {}).get(var) == live
            for q in range(p)
            if var in simulation_trace[q].outputs
        )

    def unrun_process_writers(self, simulation_trace: list) -> list[int]:
        """The statements above the cell that changed the process's
        environment or working directory when they ran
        (``callee_reach.process_state_writes``) and have not run in this
        kernel.

        A restart puts both back as the shell started the kernel, and they
        are no variable a reader names: ``x = mylib.mode()`` reads
        ``os.environ["MODE"]`` inside ``mode``, ``mylib.read("d.txt")`` reads
        a path relative to the working directory. Run alone after a restart,
        the cell got the shell's values where Restart & Run All gives the
        notebook's. They run again, in notebook order, with their inputs.

        Only a statement known to have run (in this kernel or, kept on
        record, an earlier one): a setting edited and not run yet reaches no
        reader, as without a restart.
        """
        state = self.tracking_state
        if not simulation_trace or (not state.process_state_writers and self.probe.cash_instance is None):
            return []
        # Asked by the simulator and then by `plan` of the same trace.
        last = self._process_writers_of
        if last is not None and last[0] is simulation_trace and last[1] == len(simulation_trace):
            return list(last[2])
        found: list[int] = []
        ran, writers = state.process_state_ran, state.process_state_writers
        probe = self.probe if self.probe.cash_instance is not None else None
        for idx, entry in enumerate(simulation_trace):
            source_hash = statement_source_hash(entry.stmt_code)
            if source_hash in ran:
                continue
            kinds = writers.get(source_hash)
            if kinds is None and probe is not None:
                kinds = probe.process_state(source_hash)
                if kinds:
                    writers[source_hash] = kinds
            if kinds:
                found.append(idx)
                trace_event("process_state_writer", stmt=entry.stmt_code[:80], kinds=sorted(kinds))
        self._process_writers_of = (simulation_trace, len(simulation_trace), tuple(found))
        return found

    def complete_later_producers(self, stmts_to_run_indices: list[int], simulation_trace: list) -> list[int]:
        """Every statement after a re-run producer of a variable that also
        writes it re-runs too.

        Re-running ``results = {}`` leaves ``results`` as it binds it: empty,
        unless the ``for`` loop below that fills it runs as well. The plan
        re-ran the init and the functions reading ``results``, not the loop,
        and the report raised ``UpstreamStateError: 'logreg'`` with the dict
        left empty. The backward completion cannot see it:
        it asks for the producer BEFORE a reader, and the init is one.

        Only a statement that READS the variable as it writes it continues
        what the earlier one built. One that only binds the name starts over
        and owes it nothing: a re-run ``for r in sorted(obs.run.unique())``
        pulled in a chart loop with a ``for r`` of its own, whose ``ax`` pulled
        in the UMAP loop ``for ax, col in zip(axes, ...)`` -- which then drew the
        new labels over an embedding nothing had rebuilt.

        Nor is anything owed to a statement only taken to change the variable
        (``TraceEntry.taken_as_changed``): ``memo_list(9).append(4)``
        re-run changes no variable afresh, so the ``push(l2, 5)`` below it
        ran again on the live ``l2`` and appended its 5 a second time.
        """
        scheduled = set(stmts_to_run_indices)
        pending = sorted(scheduled)
        while pending:
            i = pending.pop(0)
            for v in simulation_trace[i].outputs - simulation_trace[i].taken_as_changed:
                for p in range(i + 1, len(simulation_trace)):
                    if p in scheduled or v not in simulation_trace[p].outputs or v not in simulation_trace[p].inputs:
                        continue
                    scheduled.add(p)
                    pending.append(p)
                    trace_event(
                        "later_producer_completion",
                        stmt=simulation_trace[p].stmt_code[:80],
                        var=v,
                        after=simulation_trace[i].stmt_code[:80],
                    )
        return sorted(scheduled)

    def complete_later_closure_calls(self, stmts_to_run_indices: list[int], simulation_trace: list) -> list[int]:
        """Every later call of a function a re-run statement binds re-runs
        too, when the function changes what its closure holds.

        ``draw, rebind = make(BIG)`` re-run gives closures that hold ``BIG``
        again; ``rebind([0])`` below it, which points them at ``[0]``,
        binds nothing, so no pass took it for a producer. The rebuilt
        ``draw`` read all of ``BIG`` where a Run All gives ``len([0])``. A
        call of a function whose closure keeps nothing (`holds_a_closure_with_state`)
        changes nothing a re-run undoes and is left alone.

        So does a later statement binding what holds such a function
        (``HOOKS = {'r': rebind}``): left as it was, it held the old
        ``rebind``, and ``setup()`` calling ``HOOKS['r']([0])`` rebound the
        old closure, not the rebuilt ``draw``'s.
        """
        scheduled = set(stmts_to_run_indices)
        user_ns = self._user_ns()
        stateful: dict[str, bool] = {}

        def with_state(name: str) -> bool:
            if name not in stateful:
                try:
                    stateful[name] = holds_a_closure_with_state(user_ns.get(name))
                except TooMuchToLookThrough:
                    stateful[name] = True
            return stateful[name]

        pending = sorted(scheduled)
        while pending:
            i = pending.pop(0)
            for v in sorted(simulation_trace[i].outputs):
                for p in range(i + 1, len(simulation_trace)):
                    entry = simulation_trace[p]
                    if p in scheduled or v not in entry.inputs:
                        continue
                    called = v in _called_names(entry.stmt_code)
                    if not called and not _holds_it(entry.outputs, user_ns, user_ns.get(v)):
                        continue
                    if not with_state(v):
                        break
                    scheduled.add(p)
                    pending.append(p)
                    trace_event(
                        "later_closure_call_completion",
                        stmt=entry.stmt_code[:80],
                        var=v,
                        after=simulation_trace[i].stmt_code[:80],
                    )
        return sorted(scheduled)

    @staticmethod
    def _complete_import_path_setup(stmts_to_run_indices: list[int], simulation_trace: list) -> list[int]:
        """Before a re-run import of a module that is not loaded, the notebook's
        earlier changes to ``sys.path``.

        ``sys.path.insert(0, lib)`` is a setting of ``sys``, replayed for a
        statement that reads ``sys``. An import does not read it, yet finding a
        module not loaded yet depends on it: after a restart, a jump below
        ``import bt`` re-ran the import without the insert above it and stopped
        on ``No module named 'bt'``.
        """

        scheduled = set(stmts_to_run_indices)
        added: set[int] = set()
        for i in sorted(scheduled):
            code = simulation_trace[i].stmt_code
            if not import_only(code) or all(m in sys.modules for m in _imported_roots(code)):
                continue
            for j in range(i):
                if j in scheduled or j in added:
                    continue
                entry_code = simulation_trace[j].stmt_code
                if "sys" in simulation_trace[j].outputs and "path" in entry_code:
                    added.add(j)
                    trace_event("import_path_setup", stmt=entry_code[:80], before=code[:80])
        return sorted(scheduled | added)

    def _complete_stateful_carrier_history(
        self,
        stmts_to_run_indices: list[int],
        simulation_trace: list,
        restored_statements_info: list[dict],
    ) -> tuple[list[int], list[dict]]:
        """Never re-execute a SUBSET of a stateful carrier's history.

        The backward scan resolves a scheduled statement's inputs by *value
        lineage*. A **stateful carrier** (see ``stateful_carriers``) breaks that
        model: the consumer depends on the carrier's hidden internal state, and
        no value-level edge records it. So the scan schedules the consumer and
        leaves the statements that ESTABLISHED the state behind, producing a
        result matching no execution of the notebook::

            [7] OMIT  rng = np.random.default_rng(7)     <- establishes position
            [8] RUN   steps = rng.standard_normal(n)     <- redraws from an
                                                            ALREADY-ADVANCED rng

            [9]  RUN   fig, ax = plt.subplots()          <- fresh BLANK figure
            [10] OMIT  ax.bar(names, totals)             <- fills it
            [11] OMIT  ax.set_title('Totals')
            [12] RUN   fig.savefig(path)                 <- writes the BLANK one
                                                            over the good chart

        Both are the same defect, so both take the same repair: for a scheduled
        statement consuming carrier ``v``, re-execute ``v``'s whole establishing
        history — its producer ``p``, plus every statement between ``p`` and the
        consumer that mutates ANY name ``p`` produced. The sibling-name clause is
        what catches ``ax.bar`` for a ``fig.savefig``: the write's receiver is
        ``fig``, the fill targets ``ax``, and only their CO-PRODUCTION by
        ``fig, ax = plt.subplots()`` ties them together.

        Gated on ``stateful_carrier_kind`` — a deliberately small, measured table.
        Widening it is not free: a hit FORCES a producer re-execution, and doing
        that for the consumable types (generators/queues), which ``consumables.py``
        already covers behind a divergence probe, re-initialised cross-cell
        accumulators and regressed 12 integration tests.

        The cross-cell-accumulator hazard does not apply here, for the
        reason the consumable channel gives: re-executing a producer chain IN
        TRACE ORDER is exactly what ``run_all`` does. The danger there is
        re-deriving an object while re-executing only PART of what fills it —
        precisely what this pass exists to prevent.
        """
        user_ns = self._user_ns()
        if user_ns is None:
            return stmts_to_run_indices, restored_statements_info

        scheduled = set(stmts_to_run_indices)
        added: set[int] = set()

        # Fixed point: a newly scheduled producer is itself a consumer whose own
        # carrier inputs must be completed. Bounded by the trace length.
        changed = True
        while changed:
            changed = False
            for i in sorted(scheduled):
                for v in simulation_trace[i].inputs:
                    try:
                        kind = stateful_carrier_kind(user_ns.get(v))
                    except (TypeError, ValueError, AttributeError, RecursionError):
                        kind = None
                    p = latest_producer(simulation_trace, v, i)
                    if kind is None and v not in user_ns and p is not None:
                        # No live object after a restart: recognise the carrier
                        # by the code that makes it.
                        kind = carrier_kind_from_producer(simulation_trace[p].stmt_code)
                    if kind is None or p is None:
                        continue
                    pending = set()
                    if p not in scheduled:
                        pending.add(p)
                    sibling_names = set(simulation_trace[p].outputs)
                    for j in range(p + 1, i):
                        if j in scheduled or j in pending:
                            continue
                        # Outputs catch the FLAT fill (``ax.bar(...)``). A loop
                        # is one trace entry whose outputs never mention the
                        # carrier, so the body has to be inspected directly or
                        # the figure is rebuilt from a subset of its history
                        # .
                        entry = simulation_trace[j]
                        if not fills_carrier(entry, sibling_names):
                            continue
                        # A second savefig is not a fill; the write gates decide
                        # whether it re-fires.
                        if set(entry.outputs) & sibling_names or not statement_writes_files(entry.stmt_code):
                            pending.add(j)
                    if not pending:
                        continue
                    # A fill we FORCE must be able to run. The loop above
                    # selects fills by co-produced NAME (`ax`), which says
                    # nothing about the data they read: `ax.plot(sub[...])`
                    # reads `sub`, `sub` is not a carrier, and the backward scan
                    # never treated it as a broken var, so nothing pulls its
                    # producer in. Scheduling the reader without the writer is
                    # a blocking report -- `NameError: name 'sub' is
                    # not defined`, surfaced as an UpstreamStateError on a
                    # completely unrelated cell, five cells blocked at once.
                    #
                    # It took eleven attempts to reproduce because `fig`, `ax`
                    # and `sub` come from one cell and are normally all present
                    # or all absent; both extremes are harmless (no live `fig`
                    # and this pass never fires, live `sub` and the fill just
                    # runs). Only a state that separates them reaches it.
                    pending |= self._producers_of_read_names(
                        simulation_trace,
                        pending,
                        scheduled,
                    )
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "[UPSTREAM] Carrier-history completion for '%s' (%s) consumed "
                            "by [%s]: scheduling %s so the carrier is not rebuilt from a "
                            "subset of its history",
                            v,
                            kind,
                            i,
                            sorted(pending),
                        )
                    for idx in sorted(pending):
                        trace_event(
                            "carrier_history_completion",
                            var=v,
                            kind=kind,
                            consumer=i,
                            stmt=simulation_trace[idx].stmt_code[:80],
                        )
                    scheduled |= pending
                    added |= pending
                    changed = True

        if added:
            # A statement promoted to re-execution must not ALSO appear as
            # restored: its plan-time restore was decided against the carrier's
            # stale state, and re-execution in trace order supersedes it.
            added_codes = {simulation_trace[i].stmt_code for i in added}
            restored_statements_info = [
                info for info in restored_statements_info if info.get("code") not in added_codes
            ]
        return sorted(scheduled), restored_statements_info

    def _producers_of_read_names(
        self,
        simulation_trace: list,
        pending: set[int],
        scheduled: set[int],
    ) -> set[int]:
        """Producers of the data the *pending* statements read, transitively.

        Only reached for statements the carrier-history pass has already decided
        to force, so the blast radius is the closure of what those statements
        need — not the notebook. A statement already scheduled, or already
        pending, is left alone; a name with no producer in the trace (a module,
        a builtin, something bound outside this notebook) contributes nothing.

        Transitive on purpose: ``ax.plot(sub[...])`` needs ``sub = mm[...]``,
        which needs ``mm = monthly_margin(tx)``. Stopping at one level would
        move the same NameError one statement up.

        **A producer that writes files is never added.**
        ``FileWriterScheduler.schedule`` runs BEFORE this pass, so anything
        added here has already bypassed its scope and repeatability gates —
        re-firing a ``to_csv(..., mode='a')`` would duplicate a line on disk,
        which a kernel restart cannot undo. Skipping it can leave the fill
        unrunnable, and that is the right trade: the failure is loud, names the
        missing variable and is fixed by running the cell, whereas a duplicated
        append is silent and permanent.
        """
        user_ns = self._user_ns()
        recorded = self.tracking_state.variable_lineage

        extra: set[int] = set()
        frontier = list(pending)
        while frontier:
            j = frontier.pop()
            expected = simulation_trace[j].input_hashes or {}  # input lineages at j
            for name in simulation_trace[j].inputs:
                # A value that is live and still what this statement read needs
                # no producer: the fill can run as it is. Without this, the
                # wider fill rule pulled `imp.plot.barh(..., ax=ax)` in and then
                # re-fitted the whole model chain behind a perfectly good `imp`.
                if name in user_ns and name in expected and recorded.get(name) == expected[name]:
                    continue
                producer = latest_producer(simulation_trace, name, j)
                if producer is None:
                    continue
                if producer in scheduled or producer in pending or producer in extra:
                    continue
                if statement_writes_files(simulation_trace[producer].stmt_code):
                    logger.debug(
                        "[UPSTREAM] Not scheduling file-writing producer [%s] "
                        "for '%s': re-firing it could duplicate on-disk output",
                        producer,
                        name,
                    )
                    continue
                extra.add(producer)
                frontier.append(producer)
        return extra

    def _user_ns(self) -> dict:
        return self.shell.user_ns

    def _dedup_sorted_indices(self, stmts_to_run_indices: list[int]) -> list[int]:
        """Return *stmts_to_run_indices* sorted and deduplicated while preserving order."""
        stmts_to_run_indices.sort()
        seen: set[int] = set()
        unique: list[int] = []
        for idx in stmts_to_run_indices:
            if idx not in seen:
                seen.add(idx)
                unique.append(idx)
        return unique

    def _is_loop_var_assignment_for_context(
        self,
        i: int,
        stmt_code: str,
        outputs: set[str],
        simulation_trace: list,
        scheduled_contexts: set[str],
    ) -> bool:
        """Return True if *stmt* is a loop-var assignment for a scheduled iteration context."""
        for j in range(i + 1, min(i + 4, len(simulation_trace))):
            next_stmt = simulation_trace[j].stmt_code
            digest = iteration_digest(next_stmt)
            if digest is not None and digest in scheduled_contexts:
                if len(outputs) == 1:
                    var_name = list(outputs)[0]
                    if f"{var_name} = " in stmt_code or f"{var_name}=" in stmt_code:
                        return True
            elif digest is not None:
                break
        return False

    def _schedule_loop_var_contexts(
        self,
        stmts_to_run_indices: list[int],
        simulation_trace: list,
    ) -> list[int]:
        """Ensure loop variable assignments are scheduled alongside their iteration bodies.

        This prevents stale restorations from overwriting loop variable
        assignments when iteration bodies are re-executed.
        """
        stmts_set = set(stmts_to_run_indices)

        scheduled_contexts: set[str] = set()
        for idx in stmts_to_run_indices:
            digest = iteration_digest(simulation_trace[idx].stmt_code)
            if digest is not None:
                scheduled_contexts.add(digest)

        if not scheduled_contexts:
            return stmts_to_run_indices

        additional_indices: list[int] = []
        for i, entry in enumerate(simulation_trace):
            stmt_code, outputs = entry.stmt_code, entry.outputs
            if i in stmts_set or iteration_digest(stmt_code) is not None:
                continue
            if self._is_loop_var_assignment_for_context(
                i,
                stmt_code,
                outputs,
                simulation_trace,
                scheduled_contexts,
            ):
                logger.debug("[UPSTREAM] Adding loop var assignment for scheduled context: %s", stmt_code[:40])
                additional_indices.append(i)

        return stmts_to_run_indices + additional_indices


def _live_is_ahead_of_reader(
    simulation_trace: list, var: str, reader: int, live_lineage: Mapping[str, str], scheduled: set[int]
) -> bool:
    """Is live *var* what a scheduled statement at or after *reader* made
    from *var* itself, and not what the statements before *reader* leave?

    That statement reads the name it binds, and the plan runs it again, so
    the kernel holds its own result, a later version than *reader* reads.
    ``l = f(sum(l))`` re-run after ``f(5).append(4)``, which changes ``l``
    in place and so does not bind it, computed ``l`` from its own result
    and printed ``[7, 12]`` where a run from the top prints ``[1, 6]``.
    Ahead only on evidence: the live lineage is what such a statement made.
    """
    live = live_lineage.get(var)
    if live is None:
        return False
    p = latest_producer(simulation_trace, var, before=reader)
    if p is None or (simulation_trace[p].produced_lineages or {}).get(var) == live:
        return False
    return any(
        (simulation_trace[q].produced_lineages or {}).get(var) == live
        and var in (simulation_trace[q].inputs or ())
        and var in (text_bound_names(simulation_trace[q].stmt_code) or ())
        for q in scheduled
        if q >= reader
    )


def _rebuilds_of_what_it_changes(simulation_trace: list, index: int, consumables: set[str]) -> set[int] | None:
    """The statements to run again before trace entry *index* so each name it
    changes on top of what it finds (an output it also reads), other than the
    *consumables* being refilled, holds what it held then: the last statement
    before it that made the name afresh (an output it does not read) and every
    later one changing it. None when a name has no such statement."""
    entry = simulation_trace[index]
    changed = (set(entry.outputs or ()) & set(entry.inputs or ())) - consumables
    rebuilds: set[int] = set()
    for name in changed:
        writers: list[int] = []
        for j in range(index - 1, -1, -1):
            earlier = simulation_trace[j]
            if name not in (earlier.outputs or ()):
                continue
            writers.append(j)
            if name not in (earlier.inputs or ()):
                break
        else:
            return None
        rebuilds.update(writers)
    return rebuilds


def _draws(entry: Any, name: str) -> bool:
    """Whether the trace *entry* reads *name* in a way that draws from it
    (`consumed_input_names`); when its text cannot be read, it is taken to."""
    if name not in (entry.inputs or ()):
        return False
    try:
        return name in consumed_input_names(parse_cached(textwrap.dedent(entry.stmt_code)))
    except (SyntaxError, ValueError, TypeError):
        return True


#: The builtins that set or delete an attribute of their first argument.
_ATTRIBUTE_SETTERS = frozenset({"setattr", "delattr"})


def _sets_on(stmt_code: str, name: str) -> bool:
    """Whether *stmt_code* sets or deletes an attribute or an item of
    *name* (``lib.FACTOR = v``, ``lib.CONFIG['k'] += 1``, ``setattr(lib,
    'FACTOR', v)``): what a ``def`` or a lambda of the notebook's changes
    on a module once called, which `consumed_input_names` does not count
    as a draw since such a write reads nothing from it."""
    tree = parse_cached(textwrap.dedent(stmt_code))
    if tree is None:
        return True
    for node in walk_tree(tree):
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            root = node.value
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            if isinstance(root, ast.Name) and root.id == name:
                return True
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _ATTRIBUTE_SETTERS
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == name
        ):
            return True
    return False


#: How many callables `_calls_into` follows from one statement.
_CALLABLES_FOLLOWED = 64


def _calls_into(simulation_trace: list, index: int, name: str) -> bool:
    """Whether trace entry *index* calls, through a function, a lambda or a
    class the notebook defines above it, or an instance of such a class,
    code that draws from *name* (`_draws`): ``a = f(8)`` below ``def f(x):
    return lib.note(x)``, ``a = n.add(8)`` below ``n = Noter()``, ``a =
    take()`` below ``def take(): return next(stream)``. Read from the text
    of the statements that bind those names, as the kernel may hold none
    of them yet; whether the call changes a module is asked once the plan
    has made them (`redraw_check`)."""
    todo = [(read, index) for read in sorted(simulation_trace[index].inputs or ()) if read != name]
    seen: set[tuple[str, int]] = set()
    while todo:
        read, before = todo.pop()
        if (read, before) in seen:
            continue
        if len(seen) >= _CALLABLES_FOLLOWED:
            return True
        seen.add((read, before))
        p = before
        while True:
            p = latest_producer(simulation_trace, read, before=p)
            if p is None or read not in (simulation_trace[p].inputs or ()):
                break
        if p is None:
            continue
        producer = simulation_trace[p]
        receiver = _method_bound_on(producer.stmt_code, read)
        if receiver is not None:
            # ``f = s.take``: a call of ``f`` runs ``take`` on ``s``, or on
            # what ``rs`` of ``f = rs[0].take`` holds (``rs = [s]``).
            if _method_held_on(simulation_trace, read, before, name):
                return True
            todo.append((receiver, p))
            continue
        followed = _callable_bound(producer.stmt_code, read)
        if followed is None:
            continue
        if not followed and (_draws(producer, name) or _sets_on(producer.stmt_code, name)):
            return True
        inputs = set(producer.inputs or ())
        if followed:
            inputs &= followed
        todo.extend((found, p) for found in sorted(inputs) if found != name)
    return False


def _changes_by_its_calls(simulation_trace: list, index: int, name: str, user_ns: Mapping[str, Any]) -> bool:
    """`_changed_by_its_calls` of trace entry *index*, asked before the plan
    has run it: its calls of a bound method kept under a name are asked as
    the calls they make (`_as_called`), and one whose receiver the kernel
    does not hold yet (``r = f()`` below ``rs = [s]`` and ``f =
    rs[0].up``) is taken to change *name*: it reaches *name*'s object
    (`_method_held_on`), and what it does to it is told only by running."""
    stmt_code = simulation_trace[index].stmt_code
    spelt = _as_called(simulation_trace, index)
    if _changed_by_its_calls(spelt, name, user_ns):
        return True
    return spelt != stmt_code and any(
        root not in user_ns and not has_attribute(builtins, root) for root in _callee_roots(spelt)
    )


def _as_called(simulation_trace: list, index: int) -> str:
    """The text of trace entry *index*, each call of a bound method or a
    partial kept under a name spelt as the call it makes, by the statement
    the trace binds the name with last (``r = f()`` as ``r = s.up()`` below
    ``f = s.up``): asked before the plan has made the name, the call is
    asked of what the kernel holds, ``s``."""
    stmt_code = simulation_trace[index].stmt_code
    tree = parse_cached(textwrap.dedent(stmt_code))
    if tree is None:
        return stmt_code
    bound: dict[str, str] = {}
    for node in walk_tree(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in bound:
            p = latest_producer(simulation_trace, node.func.id, before=index)
            if p is None:
                continue
            for name, source in cell_bound_methods(textwrap.dedent(simulation_trace[p].stmt_code)):
                if name == node.func.id:
                    bound[name] = source
    spelt = calls_through_bound_methods(tree, bound)
    return stmt_code if spelt is None else ast.unparse(spelt)


def _method_held_on(simulation_trace: list, read: str, before: int, name: str) -> bool:
    """Whether *read*, as the trace binds it last before *before*, is a
    method of *name*'s object kept under a name (``f = s.take``, ``f =
    rs[0].take`` below ``rs = [s]``)."""
    p = latest_producer(simulation_trace, read, before=before)
    if p is None:
        return False
    receiver = _method_bound_on(simulation_trace[p].stmt_code, read)
    return receiver is not None and (receiver == name or _holds_in_display(simulation_trace, receiver, p, name))


def _method_bound_on(stmt_code: str, name: str) -> str | None:
    """The variable whose method *stmt_code* binds to *name* (``s`` for
    ``f = s.take``, ``rs`` for ``f = rs[0].take``), else None
    (`cell_bound_methods`)."""
    for bound, attribute in cell_bound_methods(textwrap.dedent(stmt_code)):
        if bound == name:
            parsed = parse_cached(attribute)
            if parsed is not None and parsed.body and isinstance(parsed.body[0], ast.Expr):
                return attribute_root(parsed.body[0].value)
    return None


def _holds_in_display(simulation_trace: list, holder: str, before: int, name: str) -> bool:
    """Whether *holder*, as the trace binds it last before *before*, is a
    list, a tuple, a set or a dict written out with *name* among its items
    (``rs = [s]``)."""
    p = latest_producer(simulation_trace, holder, before=before)
    if p is None:
        return False
    tree = parse_cached(textwrap.dedent(simulation_trace[p].stmt_code))
    if tree is None or len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign):
        return False
    value = tree.body[0].value
    if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
        items = value.elts
    elif isinstance(value, ast.Dict):
        items = value.values
    else:
        return False
    return any(isinstance(item, ast.Name) and item.id == name for item in items)


def _callable_bound(stmt_code: str, name: str) -> set[str] | None:
    """How *stmt_code* binds *name* to code that may run when it is called:
    an empty set for a ``def``, a ``class`` or a lambda (all it reads is
    followed), the callee's name for ``name = Noter()`` (an instance runs
    its class's methods), None for anything else."""
    tree = parse_cached(textwrap.dedent(stmt_code))
    if tree is None or len(tree.body) != 1:
        return None
    node = tree.body[0]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return set() if node.name == name else None
    if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
        return None
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    if not any(isinstance(target, ast.Name) and target.id == name for target in targets):
        return None
    if isinstance(node.value, ast.Lambda):
        return set()
    if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
        return {node.value.func.id}
    return None


def _redraw_gap(stmt_code: str, name: str) -> UpstreamRepairGap:
    """The gap for a draw from *name* the plan cannot run again (`_redraw_remade_streams`)."""
    return UpstreamRepairGap(
        f"Cash would make {name!r} again without re-running {stmt_code.splitlines()[0][:60]!r}",
        stmt_code=stmt_code,
        error_text=(
            f"it draws from {name!r}, which moves as it is read, and changes something no statement above makes again"
        ),
        producer=name,
        cell_no=None,
        planned=True,
    )


def redraw_check(
    draws_if_stream: Mapping[str, tuple[frozenset[str], bool]],
    user_ns: Mapping[str, Any],
    inputs_of_draws: Mapping[str, frozenset[str]] | None = None,
    recorded: Callable[[str], Iterable[str] | None] | None = None,
) -> Callable[[str], bool]:
    """For the replay: whether a statement of the plan runs. One the plan
    added only for a name it could not see (`_redraw_remade_streams`) runs
    when that name, made again by now, moves as it is read, and is refused
    then (:class:`UpstreamRepairGap`) when it cannot be run again. One that
    makes what such a draw reads (*inputs_of_draws*) runs when one of its
    draws may: that draw's answer once what it asks about is made, and yes
    before (``k = 2`` above ``stream = iter(...)``), unless it changes a
    module itself. That one waits, as a run of the cell alone leaves it out
    when no draw turns out to need it (``box = Box(lib.note(1))`` above ``b
    = 1``, ``box.items.append(b)`` drawing from ``b`` only if it is a
    stream), and a draw that then runs without it is refused.

    A draw also runs when it hands the name to a library call whose effect
    on it nothing decides (`_handed_to_an_undecided_call`): *recorded* gives
    what the runtime saw a statement change (None before it has run)."""
    held_back: set[str] = set()

    def should_run(stmt_code: str) -> bool:
        found = draws_if_stream.get(stmt_code)
        made_for = (inputs_of_draws or {}).get(stmt_code)
        if found is None and made_for is None:
            return True
        if found is not None and _draw_runs(stmt_code, found, user_ns, refuse=True, recorded=recorded):
            waited = sorted(code for code in held_back if stmt_code in (inputs_of_draws or {}).get(code, ()))
            if waited:
                raise _held_back_gap(stmt_code, waited[0])
            return True
        answers = [_draw_told(draw, draws_if_stream.get(draw), user_ns, recorded) for draw in sorted(made_for or ())]
        if any(answers):
            return True
        if None not in answers:
            return False
        if _sets_module_state(stmt_code, user_ns):
            held_back.add(stmt_code)
            return False
        return True

    return should_run


def _sets_module_state(stmt_code: str, user_ns: Mapping[str, Any]) -> bool:
    """Whether *stmt_code* changes a local module the kernel holds by now
    (`module_state_names`): ``box = Box(lib.note(1))``."""
    try:
        return bool(module_state_names(stmt_code, user_ns))
    except Exception:  # noqa: BLE001 - a user module's analysis may raise; the statement runs, as it did before
        return False


def _held_back_gap(stmt_code: str, producer_code: str) -> UpstreamRepairGap:
    """The gap for a draw that runs after `redraw_check` held back
    *producer_code*, which changes a module and makes what the draw reads."""
    return UpstreamRepairGap(
        f"Cash would re-run {stmt_code.splitlines()[0][:60]!r} without {producer_code.splitlines()[0][:60]!r}",
        stmt_code=stmt_code,
        error_text=(
            f"it reads what {producer_code.splitlines()[0][:60]!r} makes, which changes a module and was left out"
            " before cash could tell the re-run was needed"
        ),
        producer=producer_code.splitlines()[0][:60],
        cell_no=None,
        planned=True,
    )


def _draw_runs(
    stmt_code: str,
    found: tuple[frozenset[str], bool],
    user_ns: Mapping[str, Any],
    *,
    refuse: bool,
    recorded: Callable[[str], Iterable[str] | None] | None = None,
) -> bool:
    """Whether the draw *stmt_code* runs now (`redraw_check`); with *refuse*,
    the gap is raised for one that would and cannot be run again."""
    names, refused = found
    changed = _module_state_seen(stmt_code, names, user_ns)
    streams = sorted(
        name
        for name in names
        if name in changed
        or _moved_by_reading(user_ns.get(name))
        or _changed_by_its_calls(stmt_code, name, user_ns)
        or _handed_to_an_undecided_call(stmt_code, name, user_ns, recorded)
    )
    if streams and refused and refuse:
        raise _redraw_gap(stmt_code, streams[0])
    return bool(streams)


def _handed_to_an_undecided_call(
    stmt_code: str,
    name: str,
    user_ns: Mapping[str, Any],
    recorded: Callable[[str], Iterable[str] | None] | None,
) -> bool:
    """Whether *stmt_code* hands *name* straight to a library call whose
    result it drops and whose effect on it nothing decides: no rule says
    the call only reads (`bare_call_arguments`), and the runtime has not
    yet seen the statement run (*recorded*), or saw it change *name*.
    ``struct.pack_into('>I', buf, 0, 7)`` writes into ``buf``: left out of
    a cell run alone, ``buf`` read below held its zeros where Run All gives
    the packed bytes. A function of the user's is read instead
    (`_changed_by_its_calls`)."""
    tree = parse_cached(textwrap.dedent(stmt_code))
    if tree is None:
        return False
    namespace = dict(user_ns)
    handed = False
    for node in tree.body:
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
            continue
        if users_callee(node.value.func, namespace):
            continue
        if name in bare_call_arguments(ast.Module(body=[node], type_ignores=[]), namespace):
            handed = True
            break
    if not handed:
        return False
    verdict = recorded(stmt_code) if recorded is not None else None
    return verdict is None or name in set(verdict)


#: How many methods `_changes_self_through_its_methods` follows through ``self.m()``.
_METHODS_FOLLOWED = 32


def _changed_by_its_calls(stmt_code: str, name: str, user_ns: Mapping[str, Any]) -> bool:
    """Whether *stmt_code* hands *name*, or what it holds, to a function or
    method of the user's whose body changes that parameter in place, asked
    once the plan has made the callable and *name*: ``a = s.take()`` with
    ``take`` returning ``self.xs.pop(0)``, ``a = take(s)`` with ``def
    take(o): return o.xs.pop(0)``. The statement's text does not change
    *name*, the callable's does, so a run from the top leaves *name* changed
    for the statement below as a draw from a stream does (``a = s.take()``
    left out handed ``b = s.take()`` the 1 a run gives ``a``).

    The same for a method reached through an item (``a = rs[0].take()``)
    and for a bound method kept under a name (``f = s.take``, then ``a =
    f()``): the receiver is the object the kernel holds, *name*'s or one
    *name* holds (`_holds`)."""
    tree = parse_cached(textwrap.dedent(stmt_code))
    if tree is None:
        return False
    for call in walk_tree(tree):
        if not isinstance(call, ast.Call):
            continue
        try:
            found = _user_callee(call.func, user_ns)
        except Exception:  # noqa: BLE001 - a user object's lookups may raise; the draw is told by its value alone
            continue
        if found is None:
            continue
        fdef, dotted, receiver = found
        try:
            mutated = params_mutated_in_function(
                fdef, lambda callee: live_function_source(callee, user_ns), frozenset({dotted})
            )
            if receiver is not None and _changes_self_through_its_methods(fdef, receiver[1]):
                mutated = mutated | {positional_param_names(fdef)[0]}
        except Exception:  # noqa: BLE001 - a body that cannot be read leaves the draw to its value
            continue
        if not mutated:
            continue
        params = positional_param_names(fdef)
        if receiver is not None:
            if not params:
                continue
            node, held = receiver
            if params[0] in mutated and (
                _rooted_at(node, name) if node is not None else _holds(user_ns.get(name), held)
            ):
                return True
            params = params[1:]
        handed: list[tuple[str, ast.expr]] = []
        for param, arg in zip(params, call.args):
            if isinstance(arg, ast.Starred):
                break
            handed.append((param, arg))
        handed.extend((kw.arg, kw.value) for kw in call.keywords if kw.arg is not None)
        if any(param in mutated and _rooted_at(arg, name) for param, arg in handed):
            return True
    return False


#: How many items or attributes `_holds` looks through.
_HELD_LOOKED_AT = 1024


def _holds(value: Any, obj: Any) -> bool:
    """Whether *value* is *obj*, or holds it one step in: an item of a list,
    a tuple or a dict, or an attribute kept in its own dict (``rs = [s]``
    holds ``s``). Read without running code of the user's."""
    if value is obj:
        return True
    kind = type(value)
    if kind in (list, tuple):
        items: Iterable[Any] = value
    elif kind is dict:
        items = dict.values(value)
    else:
        held = own_dict(value)
        items = dict.values(held) if held is not None else ()
    return any(item is obj for item in itertools.islice(items, _HELD_LOOKED_AT))


def _rooted_at(node: ast.expr, name: str) -> bool:
    """Whether *node* is *name* or an attribute or an item reached from it
    (``s``, ``s.inner``, ``s.parts[0]``)."""
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return isinstance(node, ast.Name) and node.id == name


def _dotted_name(node: ast.expr) -> str | None:
    """``s.inner.take`` for that chain of attributes on a name, else None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([node.id, *reversed(parts)])


_Callee = tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, tuple[ast.expr | None, Any] | None]


def _user_callee(func: ast.expr, user_ns: Mapping[str, Any]) -> _Callee | None:
    """The ``def`` of the user's function *func* calls, by the kernel's
    values, its dotted name, and, for a method called on an instance, the
    receiver's node and value (its first parameter); None for any other
    callee. Read without running code of the user's (`static_attr`).

    A method reached through an item (``rs[0].take``) is read off the
    item's value; a bound method kept under a name (``f`` of ``f = s.take``)
    off the object it is bound to, the receiver's node then None."""
    if isinstance(func, ast.Name) and type(user_ns.get(func.id)) is types.MethodType:
        bound = user_ns[func.id]
        return _method_of(bound.__func__, bound.__self__, func.id, None)
    dotted = _dotted_name(func)
    if dotted is None:
        if not isinstance(func, ast.Attribute):
            return None
        owner = static_value(func.value, user_ns)
        if owner is UNREAD or isinstance(owner, (type, types.ModuleType)):
            return None
        held = own_dict(owner)
        if held is not None and func.attr in held:
            return None
        return _method_of(static_attr(type(owner), func.attr, None), owner, func.attr, func.value)
    fdef = resolve_function_def(dotted, lambda callee: live_function_source(callee, user_ns))
    if fdef is None:
        return None
    if not isinstance(func, ast.Attribute):
        return fdef, dotted, None
    head, *attrs = dotted.split(".")
    owner = user_ns.get(head)
    for attr in attrs[:-1]:
        owner = static_attr(owner, attr)
    if isinstance(owner, (type, types.ModuleType)):
        return fdef, dotted, None
    held = own_dict(owner)
    if held is not None and attrs[-1] in held:
        return fdef, dotted, None
    if type(static_attr(owner, attrs[-1])) is not types.FunctionType:
        return None
    return fdef, dotted, (func.value, owner)


def _method_of(fn: Any, owner: Any, name: str, node: ast.expr | None) -> _Callee | None:
    """The method *fn* of the user's, called on *owner*, as `_user_callee`
    gives it; None for anything but a plain function of the user's."""
    if type(fn) is not types.FunctionType or isinstance(owner, (type, types.ModuleType)):
        return None
    fdef = resolve_function_def(name, lambda _name: _function_source(fn))
    if fdef is None:
        return None
    return fdef, name, (node, owner)


def _changes_self_through_its_methods(fdef: ast.FunctionDef | ast.AsyncFunctionDef, receiver: Any) -> bool:
    """Whether the method *fdef*, called on *receiver*, calls a method of
    *receiver*'s own (``self.drop()``, or a base class's through
    ``super().drop()``) whose body changes ``self`` in place, followed
    through such calls."""
    mro = class_mro(type(receiver))
    pending = [(fdef, _defining_class(mro, fdef.name, 0))]
    seen: set[tuple[int, str]] = set()
    while pending and len(seen) < _METHODS_FOLLOWED:
        current, at = pending.pop()
        params = positional_param_names(current)
        if not params:
            continue
        own = params[0]
        for node in walk_tree(current):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            on = node.func.value
            if isinstance(on, ast.Name) and on.id == own:
                start = 0
            elif _is_super(on) and at is not None:
                start = at + 1
            else:
                continue
            method = node.func.attr
            found = _defining_class(mro, method, start)
            if found is None or (found, method) in seen:
                continue
            seen.add((found, method))
            fn = class_dict(mro[found]).get(method)
            if type(fn) is not types.FunctionType:
                continue
            callee = resolve_function_def(method, lambda _name, fn=fn: _function_source(fn))
            if callee is None:
                continue
            names = positional_param_names(callee)
            if names and names[0] in params_mutated_in_function(callee):
                return True
            pending.append((callee, found))
    return False


def _defining_class(mro: tuple, method: str, start: int) -> int | None:
    """The place in *mro*, from *start* on, of the first class whose own
    namespace holds *method*; None when none does."""
    for at in range(start, len(mro)):
        if method in class_dict(mro[at]):
            return at
    return None


def _is_super(node: ast.expr) -> bool:
    """Whether *node* is ``super()`` or ``super(Cls, self)``."""
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "super"


def _function_source(fn: types.FunctionType) -> str | None:
    """The source of the user's function *fn*, or None (`live_function_source`)."""
    return live_function_source("fn", {"fn": fn})


def _draw_told(
    stmt_code: str,
    found: tuple[frozenset[str], bool] | None,
    user_ns: Mapping[str, Any],
    recorded: Callable[[str], Iterable[str] | None] | None = None,
) -> bool | None:
    """Whether the draw *stmt_code* may run, asked before it comes: not when
    what it draws from is made by now and moves not as it is read, and, for
    a module, every name it reads is made (``f`` of ``a = f(8)``) and its
    call sets no state on it. None when it cannot be told yet."""
    if found is None:
        return True
    names, _ = found
    if any(name not in user_ns for name in names):
        return None
    if any(root not in user_ns and not has_attribute(builtins, root) for root in _callee_roots(stmt_code)):
        # What it calls is not made yet (``f`` of ``r = f()`` below ``f =
        # s.take``): whether the call changes what it draws from is asked
        # of the callable (`_changed_by_its_calls`).
        return None
    if any(isinstance(user_ns[name], types.ModuleType) for name in names):
        try:
            roots = {root for root, _ in names_read(stmt_code)}
        except Exception:  # noqa: BLE001 - a statement that cannot be read is taken to run, as Run All runs it
            return True
        if any(root not in user_ns and not has_attribute(builtins, root) for root in roots):
            return None
    return _draw_runs(stmt_code, found, user_ns, refuse=False, recorded=recorded)


def _callee_roots(stmt_code: str) -> set[str]:
    """The variables the callables *stmt_code* calls are reached from
    (``f`` of ``f(8)``, ``s`` of ``s.inner.take()``)."""
    tree = parse_cached(textwrap.dedent(stmt_code))
    if tree is None:
        return set()
    return {
        root
        for node in walk_tree(tree)
        if isinstance(node, ast.Call) and (root := attribute_root(node.func)) is not None
    }


def with_conditional_draws(
    planned: list[str], chained: list[str], draws_if_stream: Mapping[str, object]
) -> tuple[list[str], list[int | None]]:
    """*chained* (the plan without its draws-if-stream, with the random
    stream's seeds put in) with those draws put back before the statement
    that followed each in *planned*; and, for each statement, its index in
    *chained*, None for a draw put back."""
    pending = [(i, code) for i, code in enumerate(planned) if code in draws_if_stream]
    if not pending:
        return chained, list(range(len(chained)))
    pending_codes = {code for _, code in pending}
    before: dict[str, list[str]] = {}
    tail: list[str] = []
    for i, code in pending:
        anchor = next((later for later in planned[i + 1 :] if later not in pending_codes), None)
        if anchor is None:
            tail.append(code)
        else:
            before.setdefault(anchor, []).append(code)
    out: list[str] = []
    positions: list[int | None] = []
    for k, code in enumerate(chained):
        for draw in before.pop(code, ()):
            out.append(draw)
            positions.append(None)
        out.append(code)
        positions.append(k)
    for draw in [*(d for draws in before.values() for d in draws), *tail]:
        out.append(draw)
        positions.append(None)
    return out, positions


def _import_failure(stmt_code: str) -> str | None:
    """What an import-only *stmt_code* would raise if run now, as far as can
    be told without importing anything; None when it may well succeed.

    A top-level module with no spec cannot be imported. A name taken from a
    module already loaded that is neither an attribute nor a submodule of it
    cannot be either. Anything else (a module not loaded yet, a relative
    import) is not decided: importing it to find out would run its code.
    """
    try:
        body = ast.parse(stmt_code).body
    except SyntaxError:
        return None
    for node in body:
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
            names: list[tuple[str, str]] = []
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules = [node.module]
            names = [(node.module, alias.name) for alias in node.names if alias.name != "*"]
        else:
            continue
        for module in modules:
            top = module.partition(".")[0]
            if top in sys.modules:
                continue
            try:
                found = importlib.util.find_spec(top) is not None
            except (ImportError, ValueError, AttributeError):
                found = True
            if not found:
                return f"ModuleNotFoundError: No module named {top!r}"
        for module, name in names:
            loaded = sys.modules.get(module)
            if loaded is None or has_attribute(loaded, name):
                continue
            if f"{module}.{name}" in sys.modules:
                continue
            if has_attribute(loaded, "__path__"):
                try:
                    if importlib.util.find_spec(f"{module}.{name}") is not None:
                        continue
                except (ImportError, ValueError, AttributeError):
                    continue
            return f"ImportError: cannot import name {name!r} from {module!r}"
    return None


def _drawn_in_place(value: Any) -> bool:
    """Whether *value* moves as it is read and cannot be put back (an open
    file read from, a generator, an iterator): a statement reading it again
    reads only what is left."""
    if value is None:
        return False
    try:
        return is_consumable_unrestorable(value) and not is_write_stream(value)
    except Exception:  # noqa: BLE001 - a user object's lookups may raise
        return False


def _moved_by_reading(value: Any) -> bool:
    """Whether a statement reading *value* leaves it changed for the next
    one, so a plan making *value* afresh runs the reads between it and the
    reader as a run from the top does: any iterator or stream (one the
    cache could copy too, ``iter(range(5, 40))``: ``a = next(stream)`` left
    out handed ``b = next(stream)`` the 5 a run gives ``a``), or one of the
    user's ``functools`` memos (``a = memo(2)`` left out, ``b = memo(2)``
    computed under the ``BASE`` set between them instead of getting the
    answer ``a``'s call kept), or what holds such a stream: an object of a
    class of the user's, a list or a dict (`holds_a_stream`: ``s = S()``
    keeping ``self.it = iter(...)`` moves with ``a = s.take()`` as the
    iterator does). A stream open for writing is left alone."""
    if value is None:
        return False
    try:
        if is_stream(value):
            return not is_write_stream(value)
        return holds_memo(value) or holds_a_stream(value)
    except Exception:  # noqa: BLE001 - a user object's lookups may raise
        return False


#: The decorators of ``functools`` that make a function a memo, as a
#: ``def`` spells them: ``@functools.lru_cache``, ``@lru_cache(maxsize=3)``.
#: A bare ``@cache`` may be anyone's (``cash.cache`` too) and is told only
#: once it runs (`holds_memo`).
_MEMO_DECORATORS = frozenset({"functools.lru_cache", "functools.cache", "lru_cache"})


def _defines_a_memo(stmt_code: str, name: str) -> bool:
    """Whether *stmt_code* is the ``def`` of *name* under one of
    `_MEMO_DECORATORS`: its calls fill a memo a later call answers from,
    which the plan knows before the ``def`` runs again."""
    if not stmt_code.lstrip().startswith("@"):
        return False
    tree = parse_cached(stmt_code)
    if tree is None or len(tree.body) != 1:
        return False
    node = tree.body[0]
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name != name:
        return False
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if ast.unparse(target) in _MEMO_DECORATORS:
            return True
    return False


def _modules_loaded_afresh(stmt_code: str) -> set[str]:
    """The names an import-only *stmt_code* binds from a module that no
    import has loaded yet (after a restart, every module of the user's):
    run, it runs the module's top level, so the module's state is the one
    it starts with, and each statement below changing it (``a =
    lib.note(8)``) must run again before a reader of it, as a run from the
    top runs them. A module already loaded is handed back as it stands."""
    tree = parse_cached(stmt_code)
    if tree is None:
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in sys.modules:
                    names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            if node.module.split(".")[0] not in sys.modules:
                names.update(alias.asname or alias.name for alias in node.names if alias.name != "*")
    return names


def _module_state_seen(stmt_code: str, names: Iterable[str], user_ns: Mapping[str, Any]) -> frozenset[str]:
    """Those of *names* that see the state of a local module *stmt_code*
    sets state on (`module_state_names`), asked once the plan has loaded
    the module: ``lib``, and ``note`` taken from it."""
    try:
        return module_state_names(stmt_code, user_ns) & set(names)
    except Exception:  # noqa: BLE001 - a user module's analysis may raise; the statement runs, as Run All runs it
        return frozenset(names)


def _holds_it(names: Iterable[str], user_ns: Mapping[str, Any], fn: Any) -> bool:
    """Whether one of *names* is bound to a dict, list or tuple holding *fn*
    (``HOOKS = {'r': rebind}``), as `closure_writers_reached` reaches it."""
    if type(fn) is not types.FunctionType:
        return False
    return any(item is fn for held in map(user_ns.get, names) for item in functions_in(held))


def _called_names(code: str) -> frozenset[str]:
    """The names *code* calls directly (``rebind([0])``, ``x = f(1)``)."""
    tree = parse_cached(code)
    if tree is None:
        return frozenset()
    return frozenset(
        node.func.id for node in walk_tree(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    )
