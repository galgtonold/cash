"""Running the statements the upstream check scheduled, and reporting a failure.

:class:`StatementReplay` re-runs them through the statement processor, and
when one fails it says whether the fault is the user's code or a gap in the
plan cash made.
"""

from __future__ import annotations

import ast
import functools
import logging
import pickle
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from cash import kept_state
from cash.control_markers import strip_markers

from ..._memo import NOTEBOOK_CELLS, NOTEBOOK_VERSIONS
from ..._type_memo import class_name
from ...analysis.annotations import get_statement_annotations
from ...analysis.ast_util import parse_cached, walk_tree
from ...analysis.code_analyzer import clean_cell_source, parse_cell_source, statement_code
from ...exceptions import UpstreamStateError
from ..control_structures import is_control_structure
from ..statement.capture import capture_output
from ..tracking_state import TrackingState

if TYPE_CHECKING:
    from ..statement import ProcessResult

__all__ = ["StatementReplay", "UpstreamRepairGap"]

logger = logging.getLogger(__name__)


class UpstreamRepairGap(UpstreamStateError):
    """A statement cash re-ran above the cell failed because cash's plan left
    out a statement above it that sets what it reads, or, found before
    anything ran (*planned*), would have read a name another statement
    leaves as a run from the top does not have it there, or would have left
    the cell such a name (*after*: the statement that makes it as a run from
    the top has it comes after the re-run one).

    Not the user's failure and not one a run from the top has: cash could not
    give the statement its inputs as the notebook has them. The upstream
    check puts back what the repair rebound, and the cell runs as written,
    uncached, with ``NOTEBOOK-REPAIR-GAP``.
    """

    def __init__(
        self,
        message: str,
        *,
        stmt_code: str,
        error_text: str,
        producer: str,
        cell_no: int | None,
        planned: bool = False,
        after: bool = False,
    ) -> None:
        super().__init__(message)
        self.stmt_code = stmt_code
        self.error_text = error_text
        self.producer = producer
        self.cell_no = cell_no
        #: Found in the plan, before anything ran: the statement would have
        #: read a name at another version than a run from the top gives it.
        self.planned = planned
        #: *producer* would have had to run after the statement, not before.
        self.after = after


@functools.lru_cache(maxsize=NOTEBOOK_CELLS)
def _cell_statement_codes(cell: str) -> tuple[tuple[tuple[str, ...], ...], int]:
    """The statement codes of one cell, per top-level statement: its own
    code first, then those of the statements nested in it; and how many
    top-level statements the cell has. Read it, never change it.

    Memoised per cell text, so an edit to one cell unparses that cell
    alone, not every cell above the one being run.
    """
    tree = parse_cell_source(cell)
    if tree is None:
        return (), 0
    per_node = []
    for node in tree.body:
        # A restored loop pass is keyed by its body statement.
        codes = [ast.unparse(node)]
        codes += [ast.unparse(sub) for sub in walk_tree(node) if sub is not node and isinstance(sub, ast.stmt)]
        per_node.append(tuple(codes))
    return tuple(per_node), len(tree.body)


@functools.lru_cache(maxsize=NOTEBOOK_VERSIONS)
def _statement_order(notebook_cells: tuple[str, ...]) -> tuple[dict[str, int], int]:
    """``{statement code: its place}`` across *notebook_cells*, and a place
    after all of them; read it, never change it.

    A code takes the place of the top-level statement it first appears in
    (a nested statement that of the statement holding it). Memoised per
    notebook version, and each cell's codes per cell text: the check of
    every cell run asks again, and unparsing every statement above made each
    cell cost more the longer the notebook grew.
    """
    order: dict[str, int] = {}
    place = 0
    for cell in notebook_cells:
        per_node, count = _cell_statement_codes(cell)
        for at, codes in enumerate(per_node, start=place):
            for code in codes:
                order.setdefault(code, at)
        place += count
    return order, place


def statement_cells(notebook_cells: list[str] | tuple[str, ...]) -> dict[str, int]:
    """``{statement code: the index of the last cell it appears in}``, keyed
    as `StatementReplay.in_notebook_order` reads a metric's code. The last:
    for a text two cells hold (``voting_clf.fit(X_train, y_train)``) the
    re-run is taken for the later one's, which puts back fewer names
    (`UpstreamChecker._keep_live_bindings`)."""
    cells: dict[str, int] = {}
    for idx, cell in enumerate(notebook_cells):
        per_node, _ = _cell_statement_codes(cell)
        for codes in per_node:
            for code in codes:
                cells[code] = idx
    return cells


class StatementReplay:
    """Re-runs scheduled upstream statements, in order, loudly on failure."""

    def __init__(self, tracking_state: TrackingState) -> None:
        self.tracking_state = tracking_state

    @staticmethod
    def in_notebook_order(metrics: list, notebook_cells: list[str] | None) -> list:
        """*metrics* in the order their statements stand in the notebook.

        The restores came first and the re-runs after them, so the badge's
        Upstream list read ``^CACHED: results[name] = evaluate(...)`` above
        ``^EXECUTED: results = {}`` -- an order nothing ran in.
        The restores carried a simulation-trace position and the
        re-runs none. Both are placed by their statement's place in the
        notebook; a loop's passes carry their loop's (``stmt_code``, stamped
        by ``reexecute``) and keep their order. A metric whose
        statement is not found keeps its place after the ones that are.
        """
        if len(metrics) < 2:
            return list(metrics)
        order, end = _statement_order(tuple(notebook_cells or ()))

        def place(item):
            i, m = item
            code = m.get("upstream_statement") or m.get("code") or ""
            code = strip_markers(code).strip()
            return (order.get(code, end), i)

        return [m for _, m in sorted(enumerate(metrics), key=place)]

    @staticmethod
    def statement_directives(notebook_cells: list[str] | None) -> dict[str, Any]:
        """``{statement code: its # @cash: directives}`` across the notebook.

        A statement re-run as an upstream repair ran with no annotation: one notebook
        put ``# @cash:no-cache-calls`` on a comprehension, and its calls were
        cached whenever a cell below repaired it. The repair has the
        statement's code, keyed as the simulator keys it (``statement_code``,
        which keeps a display-suppressing ``;``); the directive is read
        from its cell as a direct run reads it. Only statements that carry one;
        a ``with cash.assume_safe():`` statement carries ``assume-safe``.
        """

        found: dict[str, Any] = {}
        for cell in notebook_cells or ():
            if "@cash:" not in cell and "assume_safe" not in cell:
                continue
            tree = parse_cell_source(cell)
            if tree is None:
                continue
            clean = clean_cell_source(cell)
            for node in tree.body:
                try:
                    annotation = get_statement_annotations(clean, node)
                    if annotation.has_directives():
                        found.setdefault(statement_code(node, clean), annotation)
                except (ValueError, RecursionError):  # a directive lookup never breaks a repair
                    continue
        return found

    @staticmethod
    def statement_exec_sources(notebook_cells: list[str] | None) -> dict[str, str]:
        """``{statement code: the text to run}`` for each ``def``/``class``
        whose body carries a ``# @cash:`` waiver, across the notebook.

        A repair runs a statement from its unparsed code, which has no
        comments. A helper defined that way lost the ``# @cash:assume-safe``
        on its counter or log line, so after a restart every statement
        calling it ran every time, as if it wrote files. A direct run
        compiles the user's own text for such a function
        (``exec_source_for_node``); the repair does the same.
        """
        from ..ipython.statement_source import exec_source_for_node

        found: dict[str, str] = {}
        for cell in notebook_cells or ():
            if "@cash:" not in cell:
                continue
            tree = parse_cell_source(cell)
            if tree is None:
                continue
            clean = clean_cell_source(cell)
            for node in tree.body:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                try:
                    source = exec_source_for_node(clean, node, None)
                    if source is not None:
                        found.setdefault(statement_code(node, clean), source)
                except (ValueError, TypeError, RecursionError):  # never breaks a repair
                    continue
        return found

    def sum_execution_times(self, executed_metrics: list) -> float:
        """Sum ``total_time`` from a list of metric dicts."""
        total = 0.0
        for metrics in executed_metrics:
            if metrics and "total_time" in metrics:
                total += metrics["total_time"]
        return total

    def reexecute(
        self,
        statements: list[str],
        process_callback: Callable[..., ProcessResult],
        global_ttl: int | None,
        progress_callback: Callable[..., None] | None = None,
        restored_info: list[ProcessResult] | None = None,
        control_structure_callback: Callable[..., Any] | None = None,
        annotations: dict[str, Any] | None = None,
        notebook_cells: list[str] | None = None,
        exec_sources: dict[str, str] | None = None,
        before_statement: Callable[[int], None] | None = None,
        should_run: Callable[[str], bool] | None = None,
        skipped: list[str] | None = None,
    ) -> list[ProcessResult]:
        """Re-execute a list of statements and return their metrics.

        *annotations* maps a statement's code to the ``# @cash:`` directives
        written on it in its cell (see :meth:`statement_directives`), and
        *exec_sources* a waived ``def``/``class`` to the text it runs as
        (see :meth:`statement_exec_sources`). *before_statement* is called
        with each statement's index just before it runs (the random streams
        put where a run has them there, ``RngRewind.before_statement``).
        A statement *should_run* answers False for is left out, and added to
        *skipped*.
        """
        executed_metrics: list[ProcessResult] = []
        try:
            return self._reexecute(
                statements,
                process_callback,
                global_ttl,
                executed_metrics,
                progress_callback,
                restored_info,
                control_structure_callback,
                annotations,
                notebook_cells,
                exec_sources,
                before_statement,
                should_run,
                skipped,
            )
        except UpstreamStateError as failure:
            # What ran before the failure, and the statement that failed, is
            # the cell's to count (``CellExecutor.take_failed_cell``): the
            # cell raises, but that time was spent.
            if failure.upstream_metrics is None:
                failure.upstream_metrics = (restored_info or []) + executed_metrics
            raise

    def _reexecute(
        self,
        statements: list[str],
        process_callback: Callable[..., ProcessResult],
        global_ttl: int | None,
        executed_metrics: list[ProcessResult],
        progress_callback: Callable[..., None] | None,
        restored_info: list[ProcessResult] | None,
        control_structure_callback: Callable[..., Any] | None,
        annotations: dict[str, Any] | None,
        notebook_cells: list[str] | None,
        exec_sources: dict[str, str] | None,
        before_statement: Callable[[int], None] | None,
        should_run: Callable[[str], bool] | None,
        skipped: list[str] | None,
    ) -> list[ProcessResult]:
        """:meth:`reexecute`, its rows gathered into *executed_metrics* as
        each statement runs."""
        total_upstream_steps = len(statements)

        for stmt_idx, stmt_code in enumerate(statements):
            if should_run is not None and not should_run(stmt_code):
                logger.debug("[UPSTREAM] Not re-running, nothing it draws from moves as it is read: %.40s", stmt_code)
                if skipped is not None:
                    skipped.append(stmt_code)
                continue
            # The badge's "Upstream" section is what tells the user; this line
            # is for ``%cash_debug`` (and the integration tests that read it).
            if logger.isEnabledFor(logging.DEBUG):
                stmt_short = stmt_code.split("\n")[0][:40]
                if len(stmt_code) > 40:
                    stmt_short += "..."
                logger.debug("Cash: Auto-executing upstream statement: %s", stmt_short)
            if before_statement is not None:
                before_statement(stmt_idx)

            try:
                # Check if this is a control structure (for/if/try/with/while).
                # If so, delegate to the control structure callback which handles
                # per-iteration caching for loops instead of executing monolithically.
                ctrl_node = self._try_parse_control_structure(stmt_code)
                if ctrl_node is not None and control_structure_callback is not None:
                    logger.debug("[UPSTREAM] Delegating control structure to per-iteration processor")
                    ctrl_annotation = (annotations or {}).get(stmt_code)
                    # Its body's output kept, not shown: ``silent`` there still
                    # streams each body statement's lines (the cell's own
                    # loop runs that way), and the loop is ANOTHER cell's --
                    # ``print("Training the", estimator)`` in a training loop
                    # re-run for ``voting_clf.score(...)`` printed under the
                    # score, which a plain run of that cell never shows.
                    with capture_output(stdout=True, stderr=True, display=True):
                        ctrl_result = (
                            control_structure_callback(
                                ctrl_node, ttl=global_ttl, silent=True, inherited_annotation=ctrl_annotation
                            )
                            if ctrl_annotation is not None
                            else control_structure_callback(ctrl_node, ttl=global_ttl, silent=True)
                        )
                    for m in ctrl_result.metrics:
                        if m:
                            m["is_upstream"] = True
                            m.setdefault("upstream_statement", stmt_code)
                            executed_metrics.append(m)
                    if not ctrl_result.success:
                        raise ctrl_result.error or RuntimeError("Error in upstream control structure")
                else:
                    # Silent, like the control-structure branch above: this is
                    # ANOTHER cell's statement, and its output belongs to that
                    # cell -- a plain run of this cell never prints it. Re-running
                    # a figure's history (``print('panels', len(axes))`` among
                    # its fills) put that line into an unrelated cell's output.
                    # A failure still
                    # surfaces: the processor reports it in ``result['error']``.
                    extra: dict[str, Any] = {}
                    stmt_annotation = (annotations or {}).get(stmt_code)
                    if stmt_annotation is not None:
                        extra["annotation"] = stmt_annotation
                    exec_source = (exec_sources or {}).get(stmt_code)
                    if exec_source is not None:
                        extra["exec_source"] = exec_source
                    result = process_callback(stmt_code, global_ttl, silent=True, **extra)
                    logger.debug("[UPSTREAM] Callback result for '%s...': %s", stmt_code[:20], result)
                    if result:
                        result["is_upstream"] = True  # Mark as upstream so badge categorizes correctly
                        # The statement it re-ran, as the plan has it, as a
                        # loop's passes carry theirs (`ran_statements`).
                        result.setdefault("upstream_statement", stmt_code)
                        executed_metrics.append(result)
                        # The processor reports statement failures via the
                        # 'error' field instead of raising - surface those
                        # through the same loud path below.
                        # With its type: ``str(KeyError('f1'))`` is just ``'f1'``,
                        # and nothing below could tell a NameError from it --
                        # every repair failure took this path and got
                        # "fix the upstream cell" for a cell with nothing wrong.
                        error = result.get("error")
                        if error:
                            text = (
                                f"{class_name(type(error))}: {error}"
                                if isinstance(error, BaseException)
                                else str(error)
                            )
                            raise self._failure(error, text, stmt_code, statements[:stmt_idx], notebook_cells)
            except UpstreamStateError:
                raise
            except Exception as e:
                # ANY exception, not a list of the ones user code was expected
                # to raise. The statement being re-run is the user's, so what it
                # raises is the user's failure to hear about. The list used to
                # be (RuntimeError, NameError, KeyError, TypeError, ValueError),
                # and an ImportError went straight past it into the executor's
                # catch-all for cash's own bugs: a notebook whose cell wrote an
                # .xlsx without openpyxl installed told the user "cash hit an
                # internal error ... Nothing in your code caused this ... Please
                # report it" on the FOLLOWING cell.
                # Swallowing here served the downstream cell a STALE value
                # while the upstream producer was silently broken -
                # the worst failure mode for a caching layer. Fail the user's
                # cell with the upstream failure instead, like a plain
                # top-to-bottom run would.
                logger.error("[ERROR] Failed to auto-execute statement: %s", e)
                raise self._failure(
                    e, f"{class_name(type(e))}: {e}", stmt_code, statements[:stmt_idx], notebook_cells
                ) from e

            # Report progress after each statement
            if progress_callback is not None:
                try:
                    all_so_far = (restored_info or []) + executed_metrics
                    progress_callback(all_so_far, stmt_code, stmt_idx + 1, total_upstream_steps)
                except (TypeError, ValueError, AttributeError):
                    pass  # Don't let progress reporting break execution

        return executed_metrics

    def _failure(
        self,
        exc: object,
        error_text: str,
        stmt_code: str,
        already_scheduled: list[str],
        notebook_cells: list[str] | None,
    ) -> UpstreamStateError:
        """The error a failed repair raises: :class:`UpstreamRepairGap` when a
        statement above, left out of the plan, sets what the failed one
        reads; else an :class:`UpstreamStateError` naming the statement.

        Only the first is cash's own gap: the statement could not run on its
        inputs as the notebook has them, so the cell runs as written instead
        of failing. Any other failure stops the cell, as a run from the top
        stops at that statement. So is a pickle refusing a function or class
        a cell below the statement defined again (`_defined_again_gap`).
        """
        again = self._defined_again_gap(exc, error_text, stmt_code, notebook_cells)
        if again is not None:
            return again
        producer = self._gap_producer(exc, already_scheduled, stmt_code, notebook_cells)
        planning_gap = self._planning_gap_for(
            exc, already_scheduled, stmt_code=stmt_code, notebook_cells=notebook_cells
        )
        message = self._format_upstream_failure(stmt_code, error_text, planning_gap=planning_gap)
        if producer is not None and producer[1] is not None:
            return UpstreamRepairGap(
                message, stmt_code=stmt_code, error_text=error_text, producer=producer[0], cell_no=producer[1]
            )
        return UpstreamStateError(message)

    def _defined_again_gap(
        self, exc: object, error_text: str, stmt_code: str, notebook_cells: list[str] | None
    ) -> UpstreamRepairGap | None:
        """The gap, when *exc* is pickle refusing a function or class whose
        name now holds another object ("it's not the same object as
        __main__.column_ratio"): the statement pickled a value in memory made
        before a cell below it defined that name again. A run from the top
        runs it above that cell, where the name still holds what the value
        holds, so the failure is not one the notebook has. Named after the
        last statement of the notebook binding that name; None when that
        statement is above this one, or the cells are not known: a run from
        the top fails there too.
        """
        if not isinstance(exc, pickle.PicklingError) or not kept_state.stopped_at_defined_again(exc):
            return None
        found = re.search(r"not the same object as ([\w.]+)", str(exc))
        if found is None:
            return None
        module, _, qualname = found.group(1).partition(".")
        name = (qualname.split(".")[0] if module == "__main__" else module) or found.group(1)
        producer: tuple[str, int] | None = None
        below = False
        for cell_idx, cell in enumerate(notebook_cells or ()):
            tree = parse_cell_source(cell)
            if tree is None:
                continue
            clean = clean_cell_source(cell)
            for node in tree.body:
                code = statement_code(node, clean)
                if code == stmt_code:
                    below, producer = True, None
                elif below and self._writes(node, "name", name, set()):
                    producer = (code, cell_idx + 1)
        if producer is None:
            return None
        message = self._format_upstream_failure(stmt_code, error_text)
        return UpstreamRepairGap(
            message,
            stmt_code=stmt_code,
            error_text=error_text,
            producer=producer[0],
            cell_no=producer[1],
            after=True,
        )

    def _gap_producer(
        self,
        exc: object,
        already_scheduled: list[str],
        stmt_code: str | None,
        notebook_cells: list[str] | None,
    ) -> tuple[str, int | None] | None:
        """The statement above, left out of the plan, that sets what *exc*
        says is missing; ``None`` when there is none or it cannot be told."""
        try:
            missing = self._what_is_missing(exc)
            if missing is None:
                return None
            return self._unscheduled_producer(missing[0], missing[1], stmt_code, already_scheduled, notebook_cells)
        except Exception:  # noqa: BLE001 - a diagnostic must never mask the error
            return None

    def _planning_gap_for(
        self,
        exc: object,
        already_scheduled: list[str],
        *,
        stmt_code: str | None = None,
        notebook_cells: list[str] | None = None,
    ) -> str | None:
        """Say so when the failure is a gap in cash's repair, not the user's code.

        A statement cash re-runs as a repair can fail for two very different
        reasons, which the user cannot tell apart from the error alone:

        * the code really fails -- a top-to-bottom run would fail too, and
          "fix the upstream cell" is right;
        * cash scheduled the statement that READS something without the one
          that WRITES it, or ran it against incomplete state -- cash's problem,
          and there is nothing in the cell to fix.

        ``ax.plot(sub[...])`` without ``sub = mm[...]`` four statements
        earlier. In four projects: ``name 'in_cents' is not defined`` with
        ``in_cents = ...`` above it in the same cell; ``KeyError: 'f1'`` right
        below ``results["f1"] = ...``; ``KeyError: 'logreg'`` for a dict whose
        filling loop was not re-run. Each user went looking for a bug in a
        correct cell.

        Evidence, strongest first: a statement above the failing one, not
        re-run first, that writes what is missing -- the name, or the key or
        attribute on a variable the failing statement reads; else this exact
        statement ran without error before. ``None`` when neither holds.
        """
        try:
            missing = self._what_is_missing(exc)
            if missing is None:
                return None
            kind, name = missing
            producer = self._unscheduled_producer(kind, name, stmt_code, already_scheduled, notebook_cells)
            if producer is not None:
                code, cell_no = producer
                first = code.split("\n")[0][:60]
                where = f" (cell {cell_no})" if cell_no else ""
                run_it = f"run cell {cell_no}" if cell_no else "run the cell holding it"
                return (
                    f"NOTE: {name!r} is set by {first!r}{where}, which cash did not "
                    f"re-run first. That is a gap in cash's re-execution plan, not "
                    f"something wrong with your code - to continue, {run_it} yourself "
                    f"and then this cell again (or Restart & Run All), and please report it"
                )
            ran_before = {c for c in (self.tracking_state.executed_cell_codes or {}).values() if isinstance(c, str)}
            if stmt_code and stmt_code in ran_before:
                return (
                    "NOTE: this exact statement ran without error before, so cash most "
                    "likely rebuilt it against incomplete state - your code is probably "
                    "fine unless a file it reads changed or a line it needs was removed. "
                    "To continue, run the cells "
                    "above it yourself (or Restart & Run All), and please report it"
                )
        except Exception:  # noqa: BLE001 - a diagnostic must never mask the error
            return None
        return None

    @staticmethod
    def _what_is_missing(exc: object) -> tuple[str, str] | None:
        """``('name', x)``, ``('key', k)`` or ``('attr', a)``: what the three
        errors a statement run against incomplete state raises are missing."""
        text = str(exc)
        if isinstance(exc, NameError) or "is not defined" in text:
            m = re.search(r"name '([^']+)' is not defined", text)
            return ("name", m.group(1)) if m else None
        if isinstance(exc, KeyError) and exc.args and isinstance(exc.args[0], (str, int)):
            return ("key", str(exc.args[0]))
        if isinstance(exc, AttributeError):
            m = re.search(r"has no attribute '([^']+)'", text)
            return ("attr", m.group(1)) if m else None
        return None

    def _unscheduled_producer(
        self,
        kind: str,
        name: str,
        stmt_code: str | None,
        already_scheduled: list[str],
        notebook_cells: list[str] | None,
    ) -> tuple[str, int | None] | None:
        """The last statement above *stmt_code*, not re-run first, writing *name*."""
        scheduled = set(already_scheduled)
        reads: set[str] = set()
        if stmt_code:
            try:
                reads = {
                    n.id
                    for n in walk_tree(ast.parse(stmt_code))
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                }
            except SyntaxError:
                reads = set()
        if notebook_cells and stmt_code:
            found: tuple[str, int | None] | None = None
            for cell_idx, cell in enumerate(notebook_cells):
                tree = parse_cell_source(cell)
                if tree is None:
                    continue
                clean = clean_cell_source(cell)
                for node in tree.body:
                    # Spelled as the runtime and the trace spell it, trailing
                    # ``;`` included, so it compares with *stmt_code* and
                    # *already_scheduled*.
                    code = statement_code(node, clean)
                    if code == stmt_code:
                        return found
                    if code not in scheduled and self._writes(node, kind, name, reads):
                        found = (code, cell_idx + 1)
            return None
        if kind == "name":
            for code, outputs in self._known_producers():
                if name in outputs and code not in scheduled:
                    return code, None
        return None

    @staticmethod
    def _writes(node: ast.AST, kind: str, name: str, reads: set[str]) -> bool:
        """Whether *node* writes the missing name, or the missing key or
        attribute on a variable the failing statement reads."""
        for sub in walk_tree(node):
            if kind == "name":
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if sub.name == name:
                        return True
                elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                    if any((a.asname or a.name.split(".")[0]) == name for a in sub.names):
                        return True
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store) and sub.id == name:
                    return True
                continue
            if not (isinstance(sub, (ast.Subscript, ast.Attribute)) and isinstance(sub.ctx, ast.Store)):
                continue
            if not (isinstance(sub.value, ast.Name) and sub.value.id in reads):
                continue
            if isinstance(sub, ast.Attribute):
                if sub.attr == name:
                    return True
            elif isinstance(sub.slice, ast.Constant):
                # ``df["week"] = ...`` is also what ``df.week`` reads.
                if str(sub.slice.value) == name:
                    return True
            elif kind == "key":
                return True  # ``results[name] = ...`` in the loop that fills it
        return False

    def _known_producers(self) -> list[tuple[str, set[str]]]:
        """``(statement code, names it assigns)`` for statements cash has seen.

        Read off ``executed_cell_codes``, which maps a variable to the statement
        that last produced it -- already maintained, so this costs nothing until
        something has actually failed.
        """
        pairs: dict[str, set[str]] = {}
        for var, code in (self.tracking_state.executed_cell_codes or {}).items():
            if isinstance(code, str):
                pairs.setdefault(code, set()).add(var)
        return list(pairs.items())

    @staticmethod
    def _format_upstream_failure(
        stmt_code: str,
        error_text: str,
        planning_gap: str | None = None,
    ) -> str:
        """One-line, embeddable message for an upstream statement failure.

        The executor re-raises this inside the user's cell via a generated
        ``raise ...('''<msg>''')`` statement, so the message must stay a
        single line and must not contain a triple quote.
        """
        stmt_short = stmt_code.split("\n")[0][:60]
        if len(stmt_code) > 60 or "\n" in stmt_code:
            stmt_short += "..."

        # "fix the upstream cell" is right for a statement that genuinely
        # raised, and actively misleading for a NameError. That one usually
        # means the cell simply has not run in THIS kernel -- there is nothing
        # to fix, and the remedy (run that cell) is the one thing the old text
        # never suggested. A user lost time to exactly that: five
        # cells blocked at once, the message pointing at a cell they had just
        # read through and found nothing wrong with.
        advice = "fix the upstream cell and re-run"
        missing = re.search(r"NameError: name '([^']+)' is not defined", error_text)
        if planning_gap:
            # The note says what to do; "fix the upstream cell" beside it would
            # send the user to a cell with nothing wrong in it.
            advice = ""
        elif missing:
            advice = (
                f"run the cell that defines '{missing.group(1)}' - it has not "
                f"run in this kernel yet, so there may be nothing to fix"
            )

        msg = (
            f"Upstream statement {stmt_short!r} failed during auto-"
            f"re-execution: {error_text}. Cash stopped instead of running "
            f"this cell against stale upstream state" + (f" - {advice}." if advice else ".")
        )
        if planning_gap:
            msg = f"{msg} {planning_gap}."
        return msg.replace("'''", '"""').replace("\n", " ")

    def _try_parse_control_structure(self, code: str) -> ast.AST | None:
        """Parse code and return the AST node if it's a single control structure."""
        tree = parse_cached(code)
        if tree and len(tree.body) == 1 and is_control_structure(tree.body[0]):
            return tree.body[0]
        return None
