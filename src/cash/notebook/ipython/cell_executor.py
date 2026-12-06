"""Cell-level orchestrator for the cash caching pipeline.

Owns the 7-phase pipeline that ``%cash_on``'s ``run_cell`` and
``run_cell_async`` hooks run every cell through:

    1. Cell ID & notebook path resolution (the caller's: ``cell_id``)
    2. Badge & timing initialisation
    3. Module change detection
    4. Upstream dependency resolution
    5. AST parse
    6. Pre-execution notification assembly
    7. Statement-by-statement execution

Both hooks delegate to :meth:`CellExecutor.execute_cell` (or its async
twin, which shares every phase but statement execution): there is exactly
one cell-execution code path.

**Anti-god-class rule (load-bearing):**

- ``CellExecutor`` does not call IPython's ``display()`` or
  ``publish_display_data()`` directly.  The badge and the error display are
  drawn by the :class:`BadgePresenter` it is given, the same one
  ``CashMagics`` draws the final badge with.
- ``CellExecutor`` does not restore variables.  What the cell reads is
  brought up to date by :class:`UpstreamResolution`; the executor never
  reaches into the backend itself.

**Stepping aside**:

When the upstream check fails (a SyntaxError in a cell above,
``RuntimeError`` / :class:`AmbiguousCellError`, an internal error), the
executor returns :class:`RunInstead` rather than running anything itself.
The sync and the async hook each hand its source to their own original
``run_cell`` / ``run_cell_async``, so a cell with a top-level ``await``
falls back exactly as any other cell does, and the kernel reply status
stays "error" where the cell failed.
"""

from __future__ import annotations

import ast
import contextlib
import dis
import sys
import types
import uuid
from collections.abc import Awaitable, Callable, Generator, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from IPython.core.inputtransformer2 import leading_indent

from cash._user_attrs import attribute_or, has_attribute

from ..._clock import perf_counter as _perf_counter
from ...analysis.annotations import get_statement_annotations
from ...analysis.ast_util import resolve_callee
from ...analysis.callee_effects import (
    argument_roots,
    handed_or_called_on,
    iterated_sources,
    params_mutated_in_function,
    resolve_function_def,
    statement_calls,
)
from ...analysis.cell_runs import jumpable_runs, written_later_in_cell
from ...analysis.code_analyzer import CodeAnalyzer
from ...analysis.handed_callables import new_analysis_round
from ...analysis.mutation_effects import analyze_statement, statement_effects
from ...diagnostics import log_diagnostic, warn_diagnostic
from ...exceptions import SOURCE_RETRIEVAL_ERRORS, CashWarning
from ...remote_source import measured_validation as _measured_validation
from ...source_norm import exact_source_digest
from ...source_reading import getsource
from ...tracking.file_dep_snapshot import begin_file_state_epoch, end_file_state_epoch
from ...tracking.function_tracker import is_local_module
from ...tracking.randomness import get_drawing_rng_modules, rng_lineage_fingerprint
from .._protocols import ShellProtocol
from ..background_threads import BackgroundThreads
from ..cache_status import CacheStatus
from ..compiled_source import is_cash_filename, register_cell_source, statement_place
from ..control_structures import contains_top_level_await, is_control_structure
from ..held_functions import close_walk_share, open_walk_share
from ..plot_outputs import PLOT_FACTS
from ..statement import ProcessResult
from ..statement.capture import replay_outputs, show_unshown_output
from ..statement.identity_holders import end_cell_reads
from ..tracking_state import TrackingState
from ._types import PipelineCompleted, PipelineSyntaxError, RunInstead
from .autoreload_hook import in_place_reload, run_autoreload_now
from .cell_count import running_cell_count
from .ipython_cell import CellMagic, IPythonCell, ipython_cell, runs_no_user_code
from .notifications import (
    function_change_rows,
    module_load_failed_row,
    module_reloaded_row,
    opaque_call_rows,
    stale_notebook_rows,
)
from .plot_runs import PlotRuns, ServedStatement
from .statement_source import statement_texts
from .upstream_phase import UpstreamResolution

if TYPE_CHECKING:
    from ..control_structures import ControlStructureProcessor
    from ..module_invalidator import ModuleInvalidator
    from ..statement import StatementProcessor
    from ..upstream import UpstreamChecker
    from ._types import TimingBreakdown
    from .badges import BadgePresenter

import logging

from ...analysis.ast_util import walk_tree

logger = logging.getLogger(__name__)


_NEW_SCOPES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)
_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _cell_scope_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """The nodes of *node* that run in the cell's own scope: not the body of a
    comprehension, lambda, function or class (their names are their own),
    but the first iterable of a comprehension, decorators, defaults and
    bases, and a walrus anywhere, which binds in the cell."""
    stack = [node]
    while stack:
        sub = stack.pop()
        yield sub
        if isinstance(sub, _NEW_SCOPES):
            if isinstance(sub, ast.Lambda):
                stack.extend(sub.args.defaults + [d for d in sub.args.kw_defaults if d is not None])
            else:
                stack.append(sub.generators[0].iter)
            stack.extend(w for w in walk_tree(sub) if isinstance(w, ast.NamedExpr))
        elif isinstance(sub, _DEFINITIONS):
            stack.extend(_definition_header(sub))
        else:
            stack.extend(ast.iter_child_nodes(sub))


def _definition_header(node: ast.AST) -> list[ast.AST]:
    parts: list[ast.AST] = list(node.decorator_list)
    if isinstance(node, ast.ClassDef):
        parts += node.bases + [k.value for k in node.keywords]
    else:
        parts += node.args.defaults + [d for d in node.args.kw_defaults if d is not None]
    return parts


def _stored_names(node: ast.AST) -> set[str]:
    """The names a statement binds or changes in place in the cell's scope:
    its ``Name`` targets, a ``def``'s or ``class``'s name, and the base of an
    attribute or item target (``df['a'] = ...``)."""
    names: set[str] = set()
    for sub in _cell_scope_nodes(node):
        if isinstance(sub, _DEFINITIONS):
            names.add(sub.name)
        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            names.add(sub.id)
        elif isinstance(sub, (ast.Attribute, ast.Subscript)) and isinstance(sub.ctx, ast.Store):
            base = sub.value
            while isinstance(base, (ast.Attribute, ast.Subscript)):
                base = base.value
            if isinstance(base, ast.Name):
                names.add(base.id)
    return names


def _plain_rebinds(node: ast.AST) -> set[str]:
    """The names a statement only binds anew in the cell's scope: its
    ``Name`` targets (``df = ...``, a loop's ``acc = acc + new``), less the
    targets of an augmented assignment, which may change the object in
    place (``acc += new`` on a list)."""
    bound: set[str] = set()
    augmented: set[str] = set()
    for sub in _cell_scope_nodes(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            bound.add(sub.id)
        elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
            augmented.add(sub.target.id)
    return bound - augmented


def _read_names(node: ast.AST) -> set[str]:
    """The names a statement reads from the cell's scope: every load in it,
    less the names only a comprehension or lambda inside binds."""

    def loads(nodes: Iterable[ast.AST]) -> set[str]:
        return {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}

    in_cell_scope = loads(_cell_scope_nodes(node))
    local: set[str] = set()
    for sub in walk_tree(node):
        if isinstance(sub, ast.Lambda):
            local |= {a.arg for a in sub.args.posonlyargs + sub.args.args + sub.args.kwonlyargs}
        elif isinstance(sub, _NEW_SCOPES):
            for gen in sub.generators:
                local |= {n.id for n in walk_tree(gen.target) if isinstance(n, ast.Name)}
    return in_cell_scope | (loads(walk_tree(node)) - local)


def _changed_by_a_failed_step(
    node: ast.stmt,
    namespace: dict[str, Any] | None = None,
    resolve_source: Callable[[str], str | None] | None = None,
    evaluated: ast.stmt | None = None,
    *,
    with_bindings: bool = True,
) -> set[str]:
    """The names statement *node* may have changed before it raised: what it
    changes in place (``lst.append(x)``), and for a loop or branch also what
    its body binds, since part of it ran (not with *with_bindings* false).

    *evaluated* is given for an assignment that raised before its first
    write (``df['r'] = df['typo'] * 2``, `_evaluated_before_its_writes`):
    what it evaluated by then, the only part of it that can have changed
    anything. Its targets are as they were.

    With *namespace* and *resolve_source*, also what the functions it calls
    change: an argument a helper fills (``proc.fill(tot, data)``), a global a
    function of the notebook's sets (``put(u)`` doing ``tot[u] = ...``), a
    receiver of a callable it hands over. When a callee cannot be read, every
    name the statement hands to a call, or calls a method on, may have
    changed.
    """
    if evaluated is not None:
        return _changed_by_a_failed_step(evaluated, namespace, resolve_source)
    try:
        changed = set(analyze_statement(ast.unparse(node), node).all_mutated_vars)
    except Exception:  # noqa: BLE001 - an analysis of arbitrary code: assume nothing changed in place
        changed = set()
    if with_bindings and is_control_structure(node):
        changed |= _stored_names(node)
    if namespace is not None and resolve_source is not None:
        changed |= _changed_by_its_callees(node, namespace, resolve_source)
    return changed


#: Instructions that write into an object a statement holds: an item or
#: attribute store or delete, and an augmented assignment's in-place operator
#: (``INPLACE_*`` up to 3.10, ``BINARY_OP`` with ``+=`` and the like after).
_WRITES = frozenset({"STORE_SUBSCR", "STORE_ATTR", "STORE_SLICE", "DELETE_SUBSCR", "DELETE_ATTR", "DELETE_SLICE"})


def _evaluated_before_its_writes(node: ast.stmt, raised: BaseException) -> ast.stmt | None:
    """For an assignment *node* that raised *raised* before it wrote anything,
    the expressions it evaluated, as one statement; otherwise None.

    Where it stopped is read off the traceback: the frame of the statement's
    own code (compiled under a cash filename, a module's code) and the
    instruction that raised. Its targets are written only after every
    expression in it was evaluated, so when no write instruction comes before
    that one, its targets are as they were. None whenever that cannot be
    shown: not a plain assignment, no such frame, or a write at or before it.
    """
    if not isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)) or node.value is None:
        return None
    tb = raised.__traceback__
    while tb is not None:
        code = tb.tb_frame.f_code
        if is_cash_filename(code.co_filename) and code.co_name == "<module>":
            break
        tb = tb.tb_next
    if tb is None:
        return None
    try:
        for ins in dis.get_instructions(code):
            if ins.offset > tb.tb_lasti:
                break
            if (
                ins.opname in _WRITES
                or ins.opname.startswith("INPLACE_")
                or (ins.opname == "BINARY_OP" and ins.argrepr.endswith("="))
            ):
                return None
    except Exception:  # noqa: BLE001 - unreadable code: as if it wrote
        return None
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    parts: list[ast.expr] = [node.value]
    for target in targets:
        parts.extend(_evaluated_in_target(target, loaded=isinstance(node, ast.AugAssign)))
    expr = ast.fix_missing_locations(ast.Expr(value=ast.Tuple(elts=parts, ctx=ast.Load())))
    try:
        # Parsed again from its text, so every analysis reads it as written.
        return ast.parse(ast.unparse(expr)).body[0]
    except SyntaxError:
        return None


def _evaluated_in_target(target: ast.expr, *, loaded: bool) -> list[ast.expr]:
    """The expressions an assignment evaluates in *target* before it writes
    it: the object and index of an item, the object of an attribute, and
    with *loaded* (an augmented assignment) the target's own value."""
    if isinstance(target, (ast.Tuple, ast.List)):
        return [part for elt in target.elts for part in _evaluated_in_target(elt, loaded=loaded)]
    if isinstance(target, ast.Starred):
        return _evaluated_in_target(target.value, loaded=loaded)
    if isinstance(target, ast.Subscript):
        parts = [target.value, *_index_parts(target.slice)]
    elif isinstance(target, ast.Attribute):
        parts = [target.value]
    else:
        parts = []
    if loaded:
        load = ast.parse(ast.unparse(target), mode="eval").body
        parts.append(load)
    return parts


def _index_parts(index: ast.expr) -> list[ast.expr]:
    """The expressions an index evaluates: a slice's bounds and step, each
    part of a tuple index."""
    if isinstance(index, ast.Slice):
        return [part for part in (index.lower, index.upper, index.step) if part is not None]
    if isinstance(index, ast.Tuple):
        return [part for elt in index.elts for part in _index_parts(elt)]
    return [index]


def _changed_by_its_callees(
    node: ast.stmt, namespace: dict[str, Any], resolve_source: Callable[[str], str | None]
) -> set[str]:
    """What the functions statement *node* calls may change in the cell's
    scope (`statement_effects`): the globals they set, the arguments they
    change in place, and the receivers of callables it hands over. Not the
    names the statement itself binds: a raise stopped it before it bound
    them."""
    tree = ast.Module(body=[node], type_ignores=[])
    try:
        effects = statement_effects(ast.unparse(node), tree, namespace=namespace, resolve_source=resolve_source)
        bound = {sub.id for sub in walk_tree(node) if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store)}
        changed = set(effects.callee_globals | effects.arg_mutations | (effects.outputs - bound))
        if effects.unanalysed:
            changed |= _handed_or_called_on(tree)
        return changed | _arguments_its_callees_change(tree, namespace, resolve_source)
    except Exception:  # noqa: BLE001 - unknown writes: as for an unreadable callee
        return _handed_or_called_on(tree)


def _arguments_its_callees_change(
    tree: ast.Module, namespace: dict[str, Any], resolve_source: Callable[[str], str | None]
) -> set[str]:
    """The variables a call in *tree* hands to a parameter its function
    changes in place, for the calls `statement_effects` leaves to the run
    itself: through a module (``proc.fill(tot, data)``) and in a loop's
    body. A function whose source cannot be read may change any of them."""
    iterated = iterated_sources(tree)
    changed: set[str] = set()
    for call in statement_calls(tree):
        fn = resolve_callee(call.func, namespace)
        if type(fn) is not types.FunctionType:
            continue
        handed = [argument_roots(arg, iterated) for arg in call.args]
        by_keyword = [(kw.arg, argument_roots(kw.value, iterated)) for kw in call.keywords]
        try:
            fdef = resolve_function_def(fn, getsource)
        except SOURCE_RETRIEVAL_ERRORS:
            fdef = None
        if fdef is None:
            changed.update(*handed, *(roots for _, roots in by_keyword))
            continue
        mutated = params_mutated_in_function(fdef, resolve_source, frozenset({fdef.name}))
        if not mutated:
            continue
        positional = [a.arg for a in (*fdef.args.posonlyargs, *fdef.args.args)]
        open_ended = any(isinstance(arg, ast.Starred) for arg in call.args)
        for index, roots in enumerate(handed):
            if open_ended or (index < len(positional) and positional[index] in mutated):
                changed |= roots
        for name, roots in by_keyword:
            if name is None or name in mutated:
                changed |= roots
    return changed


def _handed_or_called_on(tree: ast.Module) -> set[str]:
    """Every variable *tree* hands to a call or calls a method on, the roots
    of each (``f(s.d)`` hands over ``s``)."""
    return handed_or_called_on(tree)


def _owed_by_skips(
    body: list[ast.stmt],
    skipped: set[int],
    failed: int,
    restored: frozenset[int] | set[int] = frozenset(),
    in_place: set[str] | None = None,
) -> tuple[list[int], set[str]]:
    """What to run after statement *failed* raised, so the cell leaves each
    name as a plain run does.

    The plan of a cell run (``plan_cell_run``) skips or restores statements up
    front, by the version the whole cell ends with. That is the version a
    plain run leaves only when no statement at or after *failed* writes the
    name: a name whose last writer before the failure was *skipped* (in
    *skipped*: current, or overwritten by a later step) or *restored* (in
    *restored*) while a writer at or after the failure stands for it is
    owed -- the overwrite never completed. A name the failed statement may
    have changed in place is never owed: running its writer again would wipe
    what that statement had done before it raised. *in_place* is what it may
    have changed (`_changed_by_a_failed_step`), read from its text alone when
    not given.

    Returns ``(steps, lost)``. *steps* are the statements to run, in cell
    order: the last writer of each owed name, plus every statement whose
    version one of them reads and the live namespace no longer holds (a
    later line rebound it, ``x = load(); y = x * 2; x = heavy(x)``), plus,
    for each name those statements write, its last writer before the failure,
    so each name ends as the plain run left it. When that cannot be done --
    a step is a loop or branch, or writes a name the failed statement
    changed in place, or reads a value from before the cell that the plan
    replaced -- *steps* is empty and *lost* names the owed names, which no
    longer hold what a plain run leaves.
    """
    writers = [_stored_names(node) for node in body]
    if in_place is None:
        in_place = _changed_by_a_failed_step(body[failed]) if failed < len(body) else set()
    planned = set(skipped) | set(restored)

    def last_writer(name: str, before: int) -> int | None:
        return next((k for k in range(before - 1, -1, -1) if name in writers[k]), None)

    def later_writers(name: str) -> list[int]:
        return [k for k in range(failed, len(body)) if name in writers[k]]

    wrong: set[str] = set()
    for name in set().union(*writers[:failed]) if failed else set():
        if name in in_place:
            continue
        last = last_writer(name, failed)
        later = later_writers(name)
        if not later or last not in planned:
            continue  # it ran in this run, or the plan's version is this one
        if last in skipped or any(k in planned for k in later):
            wrong.add(name)
    if not wrong:
        return [], set()

    def held_at_failure(name: str) -> int | None | str:
        """The statement whose version *name* holds when the cell raised:
        an index, ``None`` for the value from before the cell, or ``"?"``."""
        if name in wrong:
            return "?"
        last = last_writer(name, failed)
        if last is not None:
            return last
        return "?" if any(k in restored for k in later_writers(name)) else None

    needed = {last_writer(name, failed) for name in wrong}
    while True:
        size = len(needed)
        for step in sorted(needed):
            for name in writers[step]:
                if name in in_place:
                    return [], wrong
                needed.add(last_writer(name, failed))
            for name in _read_names(body[step]):
                producer = last_writer(name, step)
                if producer in needed:
                    continue
                if held_at_failure(name) != producer or any(k < step and name in writers[k] for k in needed):
                    if producer is None:
                        return [], wrong  # the value from before the cell is gone
                    needed.add(producer)
        if len(needed) == size:
            break
    if any(k is None or is_control_structure(body[k]) for k in needed):
        return [], wrong
    return sorted(needed), set()


@dataclass
class _CellRun:
    """A cell on its way through the pipeline, once phases 1-6 are done."""

    raw_cell: str
    tree: ast.Module
    #: Every row the badge will show, the upstream rows first.
    all_metrics: list[ProcessResult]
    badge_display_id: str
    hook_start: float
    timing_breakdown: TimingBreakdown
    #: The TTL the cell's statements are stored with.
    ttl: int | None = None
    #: The cell as IPython's transform writes it, when it holds IPython syntax.
    ipython: IPythonCell | None = None
    #: For a statement that raised before writing to its targets, what it
    #: evaluated (`_evaluated_before_its_writes`), read off the traceback
    #: before the error display replaces it.
    evaluated_when_raised: ast.stmt | None = None


@dataclass(frozen=True)
class _Step:
    """The one part of a cell the sync and async paths run differently.

    A statement for the statement processor (*kwargs* are its arguments), or,
    with *await_unit*, a control structure whose body awaits, run as one
    awaited unit (*kwargs* then go to ``process_await_unit``).
    """

    kwargs: dict[str, Any]
    await_unit: ast.stmt | None = None


_StepResult = TypeVar("_StepResult")


def _drive(steps: Generator[_Step, Any, _StepResult], run: Callable[[_Step], Any]) -> _StepResult:
    """Run *steps* to completion, handing each yielded step to *run*.

    An exception *run* raises is raised back inside *steps*, at the ``yield``
    that asked for the step, so the loop's own handlers see it exactly as if
    the step had run in place.
    """
    try:
        step = next(steps)
        while True:
            try:
                reply = run(step)
            except BaseException as exc:  # noqa: BLE001 - re-raised inside the loop, where it happened
                step = steps.throw(exc)
            else:
                step = steps.send(reply)
    except StopIteration as done:
        return done.value


async def _drive_async(
    steps: Generator[_Step, Any, _StepResult], run: Callable[[_Step], Awaitable[Any]]
) -> _StepResult:
    """:func:`_drive`, awaiting each step."""
    try:
        step = next(steps)
        while True:
            try:
                reply = await run(step)
            except BaseException as exc:  # noqa: BLE001 - re-raised inside the loop, where it happened
                step = steps.throw(exc)
            else:
                step = steps.send(reply)
    except StopIteration as done:
        return done.value


def _served_texts(
    served: dict, first: int, code: str, source: str, body: list[ast.stmt], occurrence: int, counts: dict[str, int]
) -> list[tuple[str, int]]:
    """The code and occurrence in the cell of each statement of the plot
    run *served* that starts at statement *first* (*code*, *occurrence*),
    as the cell will count them: *counts* holds the occurrences up to *first*."""
    texts = [(code, occurrence)]
    seen: dict[str, int] = {}
    for k in sorted(served)[1:]:
        text = _statement_code(source, body[k]) or ""
        texts.append((text, counts.get(text, 0) + seen.get(text, 0)))
        seen[text] = seen.get(text, 0) + 1
    return texts


def _first_line(node: ast.stmt) -> int:
    """The cell line *node*'s text starts on: its first decorator's for a
    decorated ``def`` or ``class``, whose ``lineno`` is the ``def`` line.
    The statement is compiled from that text (`statement_place`), so its
    code, a traceback through it and a warning naming one of its lines
    stand where the cell has them."""
    decorators = (
        node.decorator_list if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else None
    )
    return decorators[0].lineno if decorators else node.lineno


def _statement_code(source: str, node: ast.stmt) -> str | None:
    """The keyed text of *node*, a statement of the cell *source*."""
    texts = statement_texts(source, node)
    return texts[0] if texts is not None else None


def _builtin_trap(shell: Any):
    """The shell's builtin trap, which IPython enters around every cell it runs.

    It puts ``get_ipython`` (and ``display``) into ``builtins`` for the cell's
    duration. cash runs a cell's statements itself, outside IPython's run, so
    they ran without it: pandas imported in a cached cell asked ``get_ipython()``,
    got NameError, decided it was in a terminal and set ``display.max_columns``
    to 0 instead of 20 -- tables printed differently with cash on.
    Anything else that detects a notebook that way was fooled too. The
    trap nests, so IPython's own run inside it is unaffected.
    """
    trap = attribute_or(shell, "builtin_trap", None)
    if trap is None or not has_attribute(trap, "__enter__"):
        return contextlib.nullcontext()
    return trap


def _runs_no_python(raw_cell: str) -> bool:
    """Whether *raw_cell* is only cash line magics (``%cash_off``) and ``!`` shell
    commands (blank and comment lines aside), so it runs none of the user's
    modules."""
    lines = [line.strip() for line in raw_cell.splitlines()]
    code = [line for line in lines if line and not line.startswith("#")]
    return bool(code) and all(line.startswith("!") or _is_cash_line_magic(line) for line in code)


def _is_cash_line_magic(line: str) -> bool:
    return line.startswith("%") and line[1:].startswith("cash")


#: The name a ``%%time``/``%%prun`` body runs under, for the magic to call.
_BODY_HOOK = "__cash_cell_body__"


class _BodyNotRun(Exception):
    """A cell magic raised before it ran the body it was handed (a usage
    error): IPython runs the cell instead and reports it."""


def _set_written_later(executor: Any, names: frozenset[str]) -> None:
    """Tell the statement processor which names the rest of the cell writes."""
    processor = attribute_or(executor, "_statement_processor", None)
    if processor is not None:
        processor.set_written_later_in_cell(names)


class CellExecutor:
    """Run a single notebook cell through the cached-execution pipeline.

    Single public entry: :meth:`execute_cell` (and its async twin
    :meth:`execute_cell_async`) — there is no separate code path.
    """

    def __init__(
        self,
        shell: ShellProtocol,
        cash_instance: Any,
        badges: "BadgePresenter",
        tracking_state: "TrackingState",
        statement_processor: "StatementProcessor",
        upstream_checker: "UpstreamChecker",
        module_invalidator: "ModuleInvalidator",
        control_structure_processor: "ControlStructureProcessor",
    ) -> None:
        self.shell = shell
        self._cash_instance = cash_instance
        self._badges = badges
        self.tracking_state = tracking_state
        self._statement_processor = statement_processor
        self._upstream_checker = upstream_checker
        self._module_invalidator = module_invalidator
        self._control_structure_processor = control_structure_processor
        self._threads = BackgroundThreads()
        self._upstream = UpstreamResolution(
            shell,
            badges,
            statement_processor,
            upstream_checker,
            control_structure_processor,
        )
        self._plots = PlotRuns(shell, statement_processor, upstream_checker)
        #: ``(rows, hook_start)`` of the last cell whose statements raised,
        #: until `take_failed_cell` hands them on.
        self._failed_cell: tuple[list[ProcessResult], float] | None = None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def execute_cell(
        self,
        raw_cell: str,
        *,
        ttl: int | None = None,
        cell_id: str | None = None,
    ) -> PipelineCompleted | PipelineSyntaxError | RunInstead:
        """Run *raw_cell* through the 7-phase cached-execution pipeline.

        Returns one of:
        - :class:`PipelineCompleted` — caller invokes the finaliser
        - :class:`PipelineSyntaxError` — the cell's own AST failed to parse
        - :class:`RunInstead` — the caller runs its source through IPython
        """
        self._failed_cell = None
        with self._cell_scope():
            cell = self._prepare_cell(raw_cell, ttl, cell_id)
            if not isinstance(cell, _CellRun):
                return cell
            try:
                with self._statements_scope(cell):
                    result = self._execute_cell_statements(cell)
            except _BodyNotRun:
                self._badges.close(cell.badge_display_id)
                return PipelineSyntaxError()
            except BaseException:
                self._failed_cell = (cell.all_metrics, cell.hook_start)
                raise
            return self._complete_cell(cell, result)

    async def execute_cell_async(
        self,
        raw_cell: str,
        *,
        ttl: int | None = None,
        cell_id: str | None = None,
    ) -> PipelineCompleted | PipelineSyntaxError | RunInstead:
        """:meth:`execute_cell` for a cell with a top-level ``await``.

        Every phase is the sync pipeline's own; only the statements are run
        through :meth:`_execute_cell_statements_async`, so a top-level
        ``await`` runs on IPython's live loop.
        """
        self._failed_cell = None
        with self._cell_scope():
            cell = self._prepare_cell(raw_cell, ttl, cell_id)
            if not isinstance(cell, _CellRun):
                return cell
            try:
                with self._statements_scope(cell):
                    result = await self._execute_cell_statements_async(cell)
            except _BodyNotRun:
                self._badges.close(cell.badge_display_id)
                return PipelineSyntaxError()
            except BaseException:
                self._failed_cell = (cell.all_metrics, cell.hook_start)
                raise
            return self._complete_cell(cell, result)

    def take_failed_cell(self) -> tuple[list[ProcessResult], float] | None:
        """The rows of the cell that just raised, with when its hook started,
        once: the statements that ran before the error, the upstream ones
        among them, and the one that raised. None when the last cell did not
        get as far as its statements."""
        failed, self._failed_cell = self._failed_cell, None
        return failed

    @contextlib.contextmanager
    def _cell_scope(self) -> Iterator[None]:
        """What holds for the whole cell run: one file-state epoch (each file
        is hashed at most once per cell), one batch of backend notices (one
        CACHE-NOT-WORTH-BYTES per cell, not per statement), and IPython's
        builtin trap. Containers are looked into afresh: code ran since."""
        begin_file_state_epoch()
        new_analysis_round()
        backend = self._cell_warning_backend()
        if backend is not None:
            backend.hold_notices()
        try:
            with _builtin_trap(self.shell):
                yield
        finally:
            close_walk_share()
            end_file_state_epoch()
            if backend is not None:
                backend.release_notices()

    def _cell_warning_backend(self):
        """The backend that batches this cell's warnings, if it does."""
        try:
            cash = self._statement_processor.get_cash_instance()
            return cash.backend if cash is not None else None
        except Exception:  # noqa: BLE001 - batching is cosmetic; never block a cell
            return None

    def _prepare_cell(
        self,
        raw_cell: str,
        ttl: int | None,
        cell_id: str | None,
    ) -> _CellRun | PipelineSyntaxError | RunInstead:
        """Phases 2-6: everything before the cell's statements run.

        Phase 1, the cell id and the notebook path, is the caller's: *cell_id*
        is what it resolved, and *ttl* the TTL the cell's entries are stored
        with.
        """
        # IPython runs a cell that starts with a space or a tab with that
        # indentation taken off every line; a parser given the raw text
        # refuses it, and the cell would run outside the pipeline, changing
        # variables nothing tracks.
        raw_cell = "".join(leading_indent(raw_cell.splitlines(keepends=True)))

        # 2. Badge & timing init
        badge_display_id = str(uuid.uuid4())
        timing_breakdown = self._init_cell_timing_and_badge(badge_display_id)
        hook_start = _perf_counter()
        logger.debug("[TIMING_PROXY] Start cached_run_cell")

        # A seed set outside any statement cash read (before `%cash_on`) is
        # in the lineage before the upstream check simulates a draw on it.
        self._statement_processor.adopt_unseen_seeds()

        # 3. Module change detection (must precede upstream check)
        pre_upstream_metrics = self._detect_module_changes(raw_cell)
        self._raise_failed_reload(raw_cell, badge_display_id, pre_upstream_metrics, hook_start, timing_breakdown)

        # A cell IPython will only refuse (a SyntaxError) or run as a magic
        # that touches no Python (automagic ``pip install x``) needs nothing
        # from above. Through the upstream check it failed to parse and ran
        # as written (`RunInstead`), which fingerprints every tracked value
        # before and after: 60 s and more a cell with a big list of frames,
        # for an error plain Python shows in 10 ms. It goes the way of a cell
        # whose own parse fails below, as the same line with its ``%`` does.
        # The transform is looked up only for a cell the upstream check
        # cannot read: most cells never need it.
        if runs_no_user_code(raw_cell, lambda cell: self.shell.transform_cell(cell)):
            self._badges.close(badge_display_id)
            return PipelineSyntaxError()

        # 4. Upstream resolution. Its walks of a value with no lineage are
        # shared with the first statement's (`walks_shared`): nothing runs
        # between them unless the cell starts with something else
        # (`_cell_steps`).
        open_walk_share()
        upstream_result = self._upstream.resolve(
            raw_cell,
            pre_upstream_metrics,
            badge_display_id,
            timing_breakdown,
            ttl=ttl,
            cell_id=cell_id,
        )
        if isinstance(upstream_result, RunInstead):
            # A statement above, re-run for this cell, failed: what ran up to
            # it is counted as a cell whose statements raised is.
            ran = attribute_or(upstream_result.error, "upstream_metrics", None)
            if ran:
                self._failed_cell = (list(pre_upstream_metrics) + list(ran), hook_start)
            return upstream_result
        upstream_metrics, _restore_time, _execution_time = upstream_result

        # 5. AST parse (tolerate a top-level ``await``; a bare
        # ast.parse rejects module-level await and would silently skip the cell)
        ipython = None
        tree = None
        internal: Exception | None = None
        try:
            tree = CodeAnalyzer.parse_cell(raw_cell)
        except SyntaxError:
            pass
        except Exception as e:  # noqa: BLE001 - cash's own failure, not the cell's
            # Stepped aside from after the ``except`` block, as the upstream
            # check does (`UpstreamResolution._step_aside`): the cell runs
            # uncached with NOTEBOOK-BAILOUT. Raised, it was the cell's error.
            # The upstream check met such a failure first while it parsed the
            # cell itself; it now shares this text's tree (`parse_cached`).
            internal = e
        if internal is not None:
            return self._upstream._step_aside(internal, raw_cell, badge_display_id)
        if tree is None:
            ipython = ipython_cell(raw_cell, self.shell.transform_cell)
            if ipython is None:
                self._badges.close(badge_display_id)
                return PipelineSyntaxError()
            tree = ipython.tree

        # 6. Pre-execution notifications
        all_metrics = self._build_pre_execution_notifications(
            raw_cell,
            pre_upstream_metrics,
            upstream_metrics,
        )
        return _CellRun(raw_cell, tree, all_metrics, badge_display_id, hook_start, timing_breakdown, ttl, ipython)

    @contextlib.contextmanager
    def _statements_scope(self, cell: _CellRun) -> Iterator[None]:
        """Phase 7's frame around the statements: a fresh RNG observation and
        statement log for the cell, remote freshness checks measured into the
        breakdown, and -- once every statement ran -- the persisting of what
        the cell left that would be costly to rebuild after a restart."""
        logger.debug("[TIMING_PROXY] Start executing statements")
        self._statement_processor.begin_cell_rng_observation()
        self._statement_processor.begin_cell_statement_log()
        self._threads.cell_starts()
        # Remote freshness checks (a cached function reading s3:// and friends)
        # are network round trips that land on the HIT path, where the badge
        # reports a saving and nothing reports what establishing it cost.
        try:
            with _measured_validation(sink=cell.timing_breakdown):
                yield
        finally:
            self._warn_threads_left_running(cell)
            self._statement_processor.end_cell_served_writes()
        t_persist = _perf_counter()
        self._statement_processor.end_cell_persistence()
        end_cell_reads()
        cell.timing_breakdown["persist_final"] = _perf_counter() - t_persist

    def _warn_threads_left_running(self, cell: _CellRun) -> None:
        """NOTEBOOK-THREAD-ALIVE for a thread of the user's this cell started
        and left running."""
        try:
            found = self._upstream_checker.last_found_cell
            number = found[1] + 1 if found is not None and found[0] == cell.raw_cell else None
            self._threads.cell_ends(cell.raw_cell, number)
        except Warning:
            raise  # an "error" warning filter asked for it
        except Exception:  # noqa: BLE001 - a diagnostic must never break a cell
            pass

    def _complete_cell(
        self,
        cell: _CellRun,
        result: tuple[list[ProcessResult], list, float],
    ) -> PipelineCompleted:
        """What the finaliser needs, once the cell's statements have run."""
        all_metrics, buffered_result_outputs, badge_render_time = result
        cell.timing_breakdown["badge_progress"] = badge_render_time
        self._record_executed_cell_hash(cell.raw_cell)
        return PipelineCompleted(
            all_metrics=all_metrics,
            buffered_outputs=buffered_result_outputs,
            badge_display_id=cell.badge_display_id,
            hook_start=cell.hook_start,
            timing_breakdown=cell.timing_breakdown,
            badge_render_time=badge_render_time,
        )

    def note_ran_as_written(self, raw_cell: str, run: RunInstead, outcome: Any) -> None:
        """After IPython ran *raw_cell* as written in place of cash (*run*,
        a ``RunInstead``): when it ran whole, its last run raised no more.

        ``failed_cells`` stops the simulation of a cell where its last run
        raised, and only a run cash makes of the cell cleared it. A cell
        that raised once (``for v, g in sv.groupby(...)`` before the cell
        binding ``sv`` ran) and then ran through on the name in memory
        (NOTEBOOK-FORWARD-READ, uncached) was still taken for one that stops
        at the loop, and a repair re-ran its ``nps = {}`` without the loop
        that fills it. A run that raised again, or the stand-in ``raise`` of
        an error cash found, leaves the record as it is.
        """
        if run.source != raw_cell or attribute_or(outcome, "success", False) is not True:
            return
        try:
            state = self.tracking_state
            digest = exact_source_digest(raw_cell)
            state.failed_cells.pop(digest, None)
            state.failed_cell_names.pop(digest, None)
        except (AttributeError, TypeError):  # pragma: no cover - defensive
            pass

    def _record_executed_cell_hash(self, raw_cell: str) -> None:
        """Remember that this exact cell source ran, so the upstream checker can
        tell an edited-but-not-rerun seed() cell from one that actually ran.
        Also snapshot the RNG state around a cell that
        TOUCHED the global RNG so a downstream draw can be restored to its
        position-correct state, and record which
        modules it changed — which catches draws inside called functions that
        static analysis cannot see.

        The RNG half is HARVESTED from the statement-level observer rather than
        re-measured here. There used to be two observers snapshotting the same
        streams to answer the same question at different granularities; the
        statement one is finer and can reconstruct this one (union of what its
        statements changed), so it is now the single source of truth.

        That also narrows the recorded window to the user's statements. The old
        cell-wide diff spanned cash's OWN machinery, so a cell containing only
        ``import random`` was recorded as having changed ``numpy.random``
        because cash imported numpy while handling it. Those incidental entries
        used to be load-bearing — they were the only thing giving a first
        drawing cell something to rewind to — until the per-cell snapshot recorded each
        cell's own start position instead."""
        try:
            state = self._statement_processor.tracking_state
            digest = exact_source_digest(raw_cell)
            state.executed_cell_source_hashes.add(digest)
            state.failed_cells.pop(digest, None)
            state.failed_cell_names.pop(digest, None)
            self._statement_processor.note_cell_seeds(raw_cell)
            changed, pre, post = self._statement_processor.cell_rng_observation()
            self.record_cell_rng(raw_cell, changed, pre, post, self._statement_processor.cell_rng_lineage())
        except (AttributeError, TypeError):  # pragma: no cover - defensive
            pass

    def record_cell_rng(
        self, raw_cell: str, changed: set[str], pre: dict | None, post: dict | None, pre_lineage: dict[str, str]
    ) -> None:
        """Record where the RNG streams the cell *raw_cell* changed stood
        before (*pre*, with the RNG variables' lineages then, *pre_lineage*)
        and after it (*post*), for a later rewind (``RngRewind``). Also for a
        cell IPython ran on its own (``%time a = np.random.rand(2)``)."""
        try:
            state = self._statement_processor.tracking_state
            digest = exact_source_digest(raw_cell)
            if changed and post is not None:
                state.rng_post_states[digest] = post
                state.observed_rng_cells[digest] = changed
                if pre is not None:
                    # Where this cell's randomness STARTED, plus the seeds in
                    # force for it. Re-executing a draw reproduces its value only
                    # by rewinding to this. The fingerprint is what
                    # makes it safe to prefer over the upstream-anchor scan: it
                    # expires the position when the seed behind it changes,
                    # using the same lineage check that invalidates any other
                    # value.
                    drawing = set(get_drawing_rng_modules(raw_cell)) | changed
                    state.rng_pre_states[digest] = (
                        pre,
                        rng_lineage_fingerprint(pre_lineage, drawing),
                    )
        except (AttributeError, TypeError, SyntaxError, ValueError):  # pragma: no cover - defensive
            pass

    # ------------------------------------------------------------------
    # Phase 2: badge & timing init
    # ------------------------------------------------------------------

    def _init_cell_timing_and_badge(self, badge_display_id: str) -> "TimingBreakdown":
        """Set up timing tracking and render the initial 'RUNNING' badge."""
        timing_breakdown: "TimingBreakdown" = {}
        t_badge_init = _perf_counter()
        self._badges.start_cell(badge_display_id)
        timing_breakdown["badge_init"] = _perf_counter() - t_badge_init
        return timing_breakdown

    # ------------------------------------------------------------------
    # Phase 3: module change detection
    # ------------------------------------------------------------------

    def _detect_module_changes(self, raw_cell: str) -> list[ProcessResult]:
        """Check for changed tracked modules, reload them, and invalidate lineage.

        Returns a list of notification metrics (MODULE_RELOADED entries) for
        the badge display.
        """
        ft = self._statement_processor.function_tracker
        notifications: list[ProcessResult] = []

        # Auto-track local module imports found in this cell
        try:
            newly_tracked = ft.auto_track_local_imports(raw_cell, self.shell.user_ns)
            if newly_tracked:
                logger.debug("[AUTO_TRACK] Auto-tracking local modules: %s", ", ".join(sorted(newly_tracked)))
        except (ImportError, AttributeError, OSError, TypeError) as exc:
            logger.debug("Failed to auto-track local imports: %s", exc)

        # Check tracked modules for source file changes and reload if needed
        try:
            changed_modules, per_module_changed_symbols = ft.check_and_reload_changed_modules(
                self.shell.user_ns,
                # With ``%autoreload`` on, as it reloads: the old classes
                # updated in place, so objects made before the edit run the
                # new methods, as in a plain kernel.
                in_place_reload(self.shell),
            )
            if changed_modules:
                self._module_invalidator.invalidate(
                    changed_modules,
                    self._statement_processor,
                    per_module_changed_symbols,
                )

                notifications.append(module_reloaded_row(changed_modules))
                for mod, path in changed_modules.items():
                    syms = per_module_changed_symbols.get(mod)
                    sym_info = f"changed symbols: {syms}" if syms is not None else "full invalidation"
                    logger.debug("[AUTO_TRACK] Reloaded changed module '%s' (%s) (%s)", mod, path, sym_info)
        except (ImportError, AttributeError, OSError, TypeError, ValueError) as exc:
            logger.debug("Failed to check/reload changed modules: %s", exc)
            changed_modules = {}

        notifications.extend(self._take_in_autoreload(set(changed_modules)))
        return notifications

    def _take_in_autoreload(self, reloaded_by_cash: set[str]) -> list[ProcessResult]:
        """Run ``%autoreload`` now, before the cell's statements, as a plain
        kernel does (`run_autoreload_now`), and treat a local module it
        reloaded that cash did not as an edit cash saw: the module is
        tracked and its readers' lineage moves."""
        try:
            reloaded = run_autoreload_now(self.shell, reloaded_by_cash) - reloaded_by_cash
        except Exception:
            logger.debug("Running autoreload before the cell failed", exc_info=True)
            return []
        ft = self._statement_processor.function_tracker
        changed: dict[str, str] = {}
        for name in sorted(reloaded):
            module = sys.modules.get(name)
            if module is None or not is_local_module(module):
                continue
            path = ft.note_reloaded_elsewhere(name, self.shell.user_ns)
            if path:
                changed[name] = path
        if not changed:
            return []
        self._module_invalidator.invalidate(changed, self._statement_processor, None)
        logger.debug("[AUTO_TRACK] autoreload reloaded: %s", ", ".join(sorted(changed)))
        return [module_reloaded_row(changed)]

    def _raise_failed_reload(
        self,
        raw_cell: str,
        badge_display_id: str,
        module_rows: list[ProcessResult],
        hook_start: float,
        timing_breakdown: "TimingBreakdown",
    ) -> None:
        """Raise what reloading an edited module raised, before the cell runs.

        A module whose file no longer loads (a ``SyntaxError``, a top level
        that raises) keeps its old code in the kernel. Running the cell
        would run that old code as if the edit had been picked up, so the
        cell fails instead, with the error a fresh import of the file gives,
        and keeps failing until the module loads. A cell of only cash
        magics and ``!`` shell commands still runs, so cash can be turned off.
        """
        errors = self._statement_processor.function_tracker.reload_errors()
        if not errors or _runs_no_python(raw_cell):
            return
        self._badges.finish(
            [*module_rows, module_load_failed_row(errors)],
            badge_display_id,
            _perf_counter() - hook_start,
            timing_breakdown,
        )
        for mod_name, exc in errors.items():
            self._badges.show_module_load_error(mod_name, exc)
        raise next(iter(errors.values()))

    # ------------------------------------------------------------------
    # Phase 6: pre-execution notifications
    # ------------------------------------------------------------------

    def _build_pre_execution_notifications(
        self,
        raw_cell: str,
        pre_upstream_metrics: list[ProcessResult],
        upstream_metrics: list[ProcessResult],
    ) -> list[ProcessResult]:
        """Assemble the initial metrics list from module, upstream, and function-change notifications."""
        all_metrics: list[ProcessResult] = []
        if pre_upstream_metrics:
            all_metrics.extend(pre_upstream_metrics)
        if upstream_metrics:
            all_metrics.extend(upstream_metrics)
        function_tracker = self._statement_processor.function_tracker
        all_metrics.extend(function_change_rows(function_tracker, self.shell.user_ns))
        all_metrics.extend(opaque_call_rows(function_tracker, raw_cell, self.shell.user_ns))
        # Deliberately NOT built in `_detect_module_changes` alongside
        # MODULE_RELOADED: that phase runs BEFORE upstream resolution
        # (`_resolve_upstream_state` / `check_and_reexecute`), which is where
        # `staleness.observe()` is called for THIS cell (checker.py's
        # `_find_current_cell_index`). Reading the tracker there would still
        # see the PREVIOUS cell's verdict, so the run that actually proves
        # staleness would show the warning one cell late. This function runs
        # after upstream resolution has completed for the current cell, so the
        # tracker is current.
        all_metrics.extend(stale_notebook_rows(self._upstream_checker))
        return all_metrics

    # ------------------------------------------------------------------
    # Phase 7: statement execution
    # ------------------------------------------------------------------

    @staticmethod
    def _flush_rich_outputs(
        rich_outputs: list,
        is_last_statement: bool,
        buffered_result_outputs: list,
    ) -> list:
        """Publish or buffer rich outputs depending on statement position.

        Returns the (possibly updated) buffer — callers should reassign the
        returned value, as the last-statement path replaces the buffer.
        """
        if is_last_statement:
            return rich_outputs
        replay_outputs(rich=rich_outputs)
        return buffered_result_outputs

    def _show_served(
        self, item: ServedStatement, is_last: bool, all_metrics: list[ProcessResult], buffered: list
    ) -> list:
        """Show what a statement of a served plot run showed when it was
        kept, part by part, as :meth:`_collect_ctrl_outputs` shows a run's."""
        all_metrics.append(item.metrics)  # type: ignore[arg-type]
        for n, (stdout, stderr, rich) in enumerate(item.parts):
            replay_outputs(stdout, stderr)
            buffered = self._flush_rich_outputs(list(rich), is_last and n == len(item.parts) - 1, buffered)
        return buffered

    def _handle_regular_stmt_metrics(
        self,
        metrics: ProcessResult | None,
        is_last_statement: bool,
        all_metrics: list[ProcessResult],
        buffered_result_outputs: list,
    ) -> list:
        """Consume a single non-control statement's metrics; return updated buffer.

        Shared tail for the sync and async statement paths — the only thing
        that differs upstream is how ``metrics`` was produced (sync
        ``process_statement`` vs awaited ``process_statement_async``).
        """
        if not metrics:
            return buffered_result_outputs

        all_metrics.append(metrics)
        if not metrics.get("_output_flushed"):
            replay_outputs(metrics.get("stdout", ""), metrics.get("stderr", ""))
        if metrics.get("status") == CacheStatus.ERROR and metrics.get("error"):
            # What it displayed before it raised is shown too, as in plain.
            replay_outputs(rich=metrics.get("rich_outputs") or [])
            raise metrics["error"]

        return self._flush_rich_outputs(
            metrics.get("rich_outputs", []),
            is_last_statement,
            buffered_result_outputs,
        )

    def _collect_ctrl_outputs(
        self,
        ctrl_result: Any,
        is_last_statement: bool,
        all_metrics: list[ProcessResult],
        buffered_result_outputs: list,
    ) -> list:
        """Flush outputs from all metrics in a control structure result.

        Each part's displays are shown with its printed output, in order, as
        plain shows a loop's. Only the last part's are held back as the
        cell's result: holding every part's kept the last pass's alone (a
        ``display()`` in a loop showed only its last item).
        """
        parts = [metrics for metrics in ctrl_result.metrics if metrics]
        for n, metrics in enumerate(parts):
            all_metrics.append(metrics)
            if not metrics.get("_output_flushed"):
                replay_outputs(metrics.get("stdout", ""), metrics.get("stderr", ""))
            buffered_result_outputs = self._flush_rich_outputs(
                metrics.get("rich_outputs", []),
                is_last_statement and n == len(parts) - 1,
                buffered_result_outputs,
            )
        return buffered_result_outputs

    def _finalize_error_badge(self, e: BaseException, cell: _CellRun, node: ast.stmt) -> None:
        """Show a clean error display + render the final DONE badge.

        Does **not** re-raise — that is the pipeline caller's job.
        """
        # A statement that just raised may have an armed progress timer
        # (it hadn't finished, so nothing cancelled it yet) -- stop it before
        # rendering the DONE badge below so a late fire can't overwrite it.
        self._badges.cancel_progress()
        self._badges.show_error(e, cell.raw_cell, node)
        e._cash_shown = True  # type: ignore[attr-defined] - read by CashMagics._raising_quietly
        self._badges.finish(
            cell.all_metrics,
            cell.badge_display_id,
            _perf_counter() - cell.hook_start,
            cell.timing_breakdown,
        )

    def _execute_cell_statements(self, cell: _CellRun) -> tuple[list[ProcessResult], list, float]:
        """Run the cell's statements (see :meth:`_cell_steps`).

        Returns ``(all_metrics, buffered_result_outputs, badge_render_time)``
        on success, or raises if a statement raised an error (after first
        rendering the error badge via :meth:`_finalize_error_badge`).
        """

        def run() -> tuple[list[ProcessResult], list, float]:
            return _drive(self._cell_steps(cell, awaitable=False), self._run_step)

        magic = cell.ipython.magic if cell.ipython is not None else None
        if magic is not None:
            close_walk_share()  # the magic is code of its own, run first
        return run() if magic is None else self._under_cell_magic(magic, run)

    async def _execute_cell_statements_async(self, cell: _CellRun) -> tuple[list[ProcessResult], list, float]:
        """:meth:`_execute_cell_statements`, awaiting each statement, so a
        top-level ``await`` runs on IPython's live loop. A ``%%time`` body
        runs inside the magic, which does not await: synchronously."""
        if cell.ipython is not None and cell.ipython.magic is not None:
            return self._execute_cell_statements(cell)
        return await _drive_async(self._cell_steps(cell, awaitable=True), self._run_step_async)

    def _under_cell_magic(
        self, magic: CellMagic, run: Callable[[], tuple[list[ProcessResult], list, float]]
    ) -> tuple[list[ProcessResult], list, float]:
        """*run* the cell's statements as the body of ``%%time``/``%%prun``.

        The magic is handed a body that calls *run*, so it times or profiles
        the run cash makes, prints what it prints, and the body runs once.
        An error from the body is raised as the cell's, as ``%%time`` raises
        it; under ``--no-raise-error`` too, since cash has shown it as the
        cell's error already.
        """
        outcome: dict[str, Any] = {}

        def body() -> None:
            outcome["started"] = True
            try:
                outcome["result"] = run()
            except BaseException as exc:
                outcome["error"] = exc
                raise

        ns = self.shell.user_ns
        ns[_BODY_HOOK] = body
        try:
            self.shell.run_cell_magic(magic.name, magic.line, f"{_BODY_HOOK}()")
        except BaseException:
            if "started" not in outcome:
                raise _BodyNotRun() from None
            raise
        finally:
            ns.pop(_BODY_HOOK, None)
        if "error" in outcome:
            raise outcome["error"]
        return outcome["result"]

    def _run_step(self, step: _Step) -> Any:
        return self._statement_processor.process_statement(**step.kwargs)

    async def _run_step_async(self, step: _Step) -> Any:
        if step.await_unit is not None:
            return await self._control_structure_processor.process_await_unit(step.await_unit, **step.kwargs)
        return await self._statement_processor.process_statement_async(**step.kwargs)

    def _cell_steps(
        self, cell: _CellRun, *, awaitable: bool
    ) -> Generator[_Step, Any, tuple[list[ProcessResult], list, float]]:
        """Iterate over the cell's statements, executing or caching each one.

        Yields a :class:`_Step` for the work the sync and async paths run
        differently, and is sent back its result: each regular statement, and
        -- when *awaitable* -- a control structure whose body awaits.
        """
        raw_cell, tree, all_metrics = cell.raw_cell, cell.tree, cell.all_metrics
        buffered_result_outputs: list = []
        badge_render_time = 0.0

        upstream_step_count = len(
            [m for m in all_metrics if m.get("is_upstream", False) and m.get("status") is not CacheStatus.SKIPPED]
        )
        total_steps_unified = upstream_step_count + len(tree.body)
        stmt_occurrence_counts: dict[str, int] = {}
        written_later = written_later_in_cell(tree.body)
        jump_runs = self._jump_runs(tree.body, raw_cell)
        #: Statements a restore of a later version made unnecessary.
        planned: dict[int, ProcessResult] = {}
        #: Statements the plan skipped without a restore.
        skipped: set[int] = set()
        #: Statements the plan restored.
        restored: set[int] = set()
        #: Each statement reached, with what to run it again.
        texts_by_index: dict[int, tuple[str, str | None, str | None, int]] = {}

        #: Statements a kept plot run serves (`PlotRuns`).
        served: dict[int, ServedStatement] = {}
        #: The statement before ran as a statement of its own, and nothing
        #: of the cell's runs before the next one (`DigestCarry`).
        follows = False
        source = cell.ipython.source if cell.ipython is not None else raw_cell
        plots = self._plots
        plots.begin_cell(cell)
        try:
            for i, node in enumerate(tree.body):
                after_statement, follows = follows, False
                if i or i in jump_runs or is_control_structure(node):
                    # The upstream check's walks are the first statement's
                    # alone, when nothing of the cell runs before it.
                    close_walk_share()
                if i in jump_runs:
                    plan = self._upstream_checker.plan_cell_run(
                        tree.body[i : jump_runs[i]], raw_cell, dict(stmt_occurrence_counts)
                    )
                    planned = {i + k: m for k, m in (plan or {}).items()}
                texts = statement_texts(source, node)
                if texts is None:
                    plots.interrupt()
                    continue
                stmt_code, stmt_display, stmt_exec_source = texts
                if cell.ipython is not None:
                    stmt_display = cell.ipython.display_text(raw_cell, node) or stmt_display

                occ = stmt_occurrence_counts.get(stmt_code, 0)
                stmt_occurrence_counts[stmt_code] = occ + 1
                texts_by_index[i] = (stmt_code, stmt_display, stmt_exec_source, occ)
                if i in planned:
                    close_walk_share()
                    plots.interrupt()
                    metric = planned.pop(i)
                    all_metrics.append(metric)
                    # What the statement showed when it ran, as a hit shows it.
                    replay_outputs(metric.pop("stdout", ""), metric.pop("stderr", ""))
                    buffered_result_outputs = self._flush_rich_outputs(
                        metric.pop("rich_outputs", None) or [], i == len(tree.body) - 1, buffered_result_outputs
                    )
                    (skipped if metric.get("status") is CacheStatus.SKIPPED else restored).add(i)
                    continue
                is_last = i == len(tree.body) - 1
                if i not in served and not plots.recording:
                    found = plots.serve(
                        i,
                        occ,
                        lambda k, i=i, code=stmt_code: code if k == i else _statement_code(source, tree.body[k]),
                        tree.body,
                        source,
                        blocked=lambda k: k in planned or k in jump_runs,
                    )
                    if found:
                        close_walk_share()
                    if found and plots.take_place(
                        found, _served_texts(found, i, stmt_code, source, tree.body, occ, stmt_occurrence_counts)
                    ):
                        served = found
                if i in served:
                    # What the plot run showed when it was kept, in place of running it.
                    buffered_result_outputs = self._show_served(
                        served.pop(i), is_last, all_metrics, buffered_result_outputs
                    )
                    continue
                plots.before(i, occ)
                rows_before = len(all_metrics)
                annotation = get_statement_annotations(raw_cell, node)
                unified_step = upstream_step_count + i + 1

                t_badge_pre = _perf_counter()
                self._badges.arm_progress(
                    all_metrics,
                    display_id=cell.badge_display_id,
                    step=unified_step,
                    total=total_steps_unified,
                    code=stmt_code,
                )
                badge_render_time += _perf_counter() - t_badge_pre

                if is_control_structure(node):
                    steps = self._control_structure_steps(
                        cell,
                        i,
                        stmt_code,
                        occurrence_index=occ,
                        is_last=is_last,
                        buffered=buffered_result_outputs,
                        awaitable=awaitable,
                    )
                else:
                    steps = self._statement_steps(
                        cell,
                        stmt_code,
                        annotation=annotation,
                        display_code=stmt_display,
                        exec_source=stmt_exec_source,
                        occurrence_index=occ,
                        is_last=is_last,
                        written_later=written_later[i],
                        buffered=buffered_result_outputs,
                        first_line=_first_line(node),
                        follows_statement=after_statement and i not in jump_runs,
                    )
                try:
                    buffered_result_outputs, render_time = yield from self._badged_steps(
                        cell, node, steps, step=unified_step, total=total_steps_unified
                    )
                except BaseException:
                    # What follows never ran; the upstream check must not credit it.
                    digest = exact_source_digest(raw_cell)
                    self.tracking_state.failed_cells[digest] = i
                    # What the statement changed before it raised was recorded
                    # against no lineage, so each name it may have changed no longer
                    # matches the run that made it: a re-run must rebuild it, and
                    # a cell below keeps it as the failed run left it.
                    left = _changed_by_a_failed_step(
                        node,
                        self.shell.user_ns,
                        self._statement_processor.resolve_live_function_source,
                        evaluated=cell.evaluated_when_raised,
                    )
                    for name in left:
                        self.tracking_state.lineage.discard(name)
                    self.tracking_state.failed_cell_names[digest] = frozenset(left)
                    self._note_what_the_cell_left(tree.body[:i], left, node, cell.evaluated_when_raised)
                    # The plan skipped or restored statements by the version the
                    # whole cell ends with; a name a statement at or after this one
                    # writes holds a version a plain run never reached here.
                    owed, lost = _owed_by_skips(tree.body, skipped, i, restored, left)
                    if any(k not in texts_by_index for k in owed):
                        owed, lost = [], lost | set().union(*(_stored_names(tree.body[k]) for k in owed))
                    if lost:
                        self._drop_what_a_failed_run_left(lost, i)
                    for k in owed:
                        code, display, exec_source, occurrence = texts_by_index[k]
                        yield from self._statement_steps(
                            cell,
                            code,
                            annotation=get_statement_annotations(raw_cell, tree.body[k]),
                            display_code=display,
                            exec_source=exec_source,
                            occurrence_index=occurrence,
                            is_last=False,
                            written_later=frozenset(),
                            buffered=[],
                            first_line=_first_line(tree.body[k]),
                        )
                    raise
                badge_render_time += render_time
                plots.after(i, stmt_code, stmt_display, all_metrics[rows_before:])
                follows = not is_control_structure(node)

            plots.end_cell(len(tree.body) - 1)
        finally:
            for row in all_metrics:
                row.pop(PLOT_FACTS, None)

        return (all_metrics, buffered_result_outputs, badge_render_time)

    def _note_what_the_cell_left(
        self,
        ran: list[ast.stmt],
        left: set[str],
        failed: ast.stmt | None = None,
        evaluated: ast.stmt | None = None,
    ) -> None:
        """Tell the upstream check what the cell that just raised may have
        changed in place: what the statements before the failed one (*ran*)
        change, and *left*, what the failed one (*failed*) may have changed
        before it raised. Every other value it starts from is as the cells
        above left it, and its next run takes it as it is.

        A name these statements only bind anew (``acc = acc + new`` in a
        loop that raised before reaching it) is told apart: a binding gives
        the name another object, so while it still holds the one the cell
        started from, no write of the run reached it."""
        checker = self._upstream_checker
        if checker is None:
            return
        changed = set(left)
        resolve = self._statement_processor.resolve_live_function_source
        user_ns = self.shell.user_ns
        rebound: set[str] = set()
        in_place: set[str] = set()
        for node in ran:
            changed |= _stored_names(node) | _changed_by_a_failed_step(node, user_ns, resolve)
            rebound |= _plain_rebinds(node)
            in_place |= (_stored_names(node) - _plain_rebinds(node)) | _changed_by_a_failed_step(
                node, user_ns, resolve, with_bindings=False
            )
        if failed is not None and evaluated is None:
            rebound |= _plain_rebinds(failed)
            in_place |= (_stored_names(failed) - _plain_rebinds(failed)) | _changed_by_a_failed_step(
                failed, user_ns, resolve, with_bindings=False
            )
        checker.note_cell_raised(changed, rebound_only=rebound - in_place)

    def _drop_what_a_failed_run_left(self, names: set[str], failed: int) -> None:
        """Forget the lineage of *names*, which the cell left in a state no
        run of it produces (``NOTEBOOK-FAILED-CELL``): the next cell that
        reads one builds it again instead of taking it as current."""
        for name in names:
            self.tracking_state.lineage.discard(name)
        listed = ", ".join(f"'{n}'" for n in sorted(names))
        what = (
            f"statement {failed + 1} of this cell raised, and cash could not put {listed} back the way "
            "a plain run of the cell leaves them there: they hold the versions later statements "
            "of the cell give them. A cell below that reads them rebuilds them first."
        )
        fix = "fix the error and re-run this cell."
        log_diagnostic(logger, "NOTEBOOK-FAILED-CELL", what, fix)
        warn_diagnostic(CashWarning, "NOTEBOOK-FAILED-CELL", what, fix, location=("<cash>", failed + 1))

    def _jump_runs(self, body: list[ast.stmt], raw_cell: str) -> dict[int, int]:
        """The runs of the cell a restore may jump (see ``jumpable_runs``);
        none when there is no upstream checker or the analysis fails."""
        checker = self._upstream_checker
        try:
            return jumpable_runs(body, raw_cell, checker.cell_touches_rng) if checker is not None else {}
        except Exception:  # noqa: BLE001 - no jump is the ordinary run
            return {}

    def _badged_steps(
        self,
        cell: _CellRun,
        node: ast.stmt,
        steps: Generator[_Step, Any, list],
        *,
        step: int,
        total: int,
    ) -> Generator[_Step, Any, tuple[list, float]]:
        """Run one top-level statement's *steps* under the badge.

        Returns the buffered result outputs *steps* returned and the time
        spent drawing the badge's progress. A statement that raises gets the
        error display and the final badge before the error propagates.
        """
        try:
            try:
                buffered = yield from steps

                self._badges.cancel_progress()
                t_badge = _perf_counter()
                # `step`, NOT `step + 1`: this fires when a statement has
                # FINISHED, and the next one has not started. The number means
                # "the furthest statement cash has reached", which is what
                # `arm_progress` publishes too.
                self._badges.maybe_progress(
                    cell.all_metrics,
                    display_id=cell.badge_display_id,
                    step=step,
                    total=total,
                    code=None,
                )
                return buffered, _perf_counter() - t_badge

            except (Exception, KeyboardInterrupt, SystemExit) as e:  # intentionally broad: the cell's own error
                # An interrupt and a ``sys.exit()`` end the cell as an error
                # does in IPython: shown, and the cell's reply says error.
                # What it printed before the interrupt comes first, as in plain.
                try:
                    cell.evaluated_when_raised = _evaluated_before_its_writes(node, e)
                except Exception:  # noqa: BLE001 - unread: as if it wrote, never in place of the cell's error
                    cell.evaluated_when_raised = None
                show_unshown_output(e)
                self._finalize_error_badge(e, cell, node)
                raise
        finally:
            # Cancel on EVERY exit from this statement, not just the two
            # paths above. A BaseException the `except` does not take --
            # asyncio.CancelledError from an interrupted await, a
            # GeneratorExit -- skips it entirely. Left armed, that
            # timer fires later, on whatever cell is running by then.
            # Safe to call unconditionally: a no-op once already cancelled.
            self._badges.cancel_progress()

    def _statement_steps(
        self,
        cell: _CellRun,
        stmt_code: str,
        *,
        annotation: Any,
        display_code: str | None,
        exec_source: str | None,
        occurrence_index: int,
        is_last: bool,
        written_later: frozenset[str],
        buffered: list,
        first_line: int = 0,
        follows_statement: bool = False,
    ) -> Generator[_Step, Any, list]:
        """Run one regular top-level statement; returns the buffered result
        outputs with its own added. *follows_statement*: the statement before
        it in the cell ran as one of its own, with nothing between.

        ``display_code`` and ``exec_source`` differ only for a top-level
        ``def``/``class``: the badge withholds the body, and the original text
        is executed only under an ``# @cash:assume-safe`` waiver
        (``exec_source_for_node``).
        """
        _set_written_later(self, written_later)
        shell = attribute_or(self, "shell", None)
        place = statement_place(
            attribute_or(shell, "compile", None), running_cell_count(shell), first_line, cell.raw_cell
        )
        try:
            with place:
                metrics = yield _Step(
                    {
                        "code": stmt_code,
                        "ttl": cell.ttl,
                        "silent": True,
                        # What it prints shows as it runs, as in plain: a
                        # statement stopped part way has shown its prints.
                        "stream_output": True,
                        "keep_displays": True,
                        "annotation": annotation,
                        "display_code": display_code,
                        "exec_source": exec_source,
                        "occurrence_index": occurrence_index,
                        # IPython echoes only the CELL's last expression;
                        # cash executes each statement as its own unit.
                        "is_last": is_last,
                        "follows_statement": follows_statement,
                    }
                )
            return self._handle_regular_stmt_metrics(metrics, is_last, cell.all_metrics, buffered)
        finally:
            _set_written_later(self, frozenset())

    def _compile_whole(self, cell: _CellRun, node: ast.stmt) -> None:
        """Raise the SyntaxError IPython raises for *node*, before any of it runs.

        IPython compiles a cell's top-level statements one by one, so a
        structure that does not compile as a whole (a ``return`` or a
        ``yield`` in an ``if`` at cell level, a ``break`` outside a loop)
        never starts. Cash runs a structure's header and body statements
        one by one, each compiling on its own: the test and the statements
        above the ``return`` ran, and changed names, before it failed.
        """
        shell = attribute_or(self, "shell", None)
        compiler = attribute_or(shell, "compile", None)
        flags = attribute_or(compiler, "flags", 0)
        flags = (flags if isinstance(flags, int) else 0) | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
        with statement_place(compiler, running_cell_count(shell), 1, cell.raw_cell):
            filename = register_cell_source(cell.raw_cell)
            try:
                compile(ast.Module(body=[node], type_ignores=[]), filename, "exec", flags=flags, dont_inherit=True)
            except SyntaxError as e:
                # Its line is the cell's already (`show_clean_error`).
                with contextlib.suppress(AttributeError, TypeError):
                    e._cash_error_lineno = e.lineno  # type: ignore[attr-defined]
                raise

    def _control_structure_steps(
        self,
        cell: _CellRun,
        i: int,
        stmt_code: str,
        *,
        occurrence_index: int = 0,
        is_last: bool,
        buffered: list,
        awaitable: bool,
    ) -> Generator[_Step, Any, list]:
        """Run the control structure at ``cell.tree.body[i]``; returns the
        buffered result outputs with its own added.

        ``raw_cell`` (not the node's annotation) is what goes down: the
        structure's statements each resolve their OWN directive against the
        original source, and ``ast.unparse`` has already dropped the comments
        by the time they are dispatched. The node's annotation is its
        WHOLE-range merge, which cannot tell a directive on the loop from one
        on a single body statement -- passing it would disable caching for
        every sibling in the body.
        """
        node = cell.tree.body[i]
        raw_cell = cell.raw_cell
        self._compile_whole(cell, node)
        # Logged as ONE statement, as the upstream simulation traces it, for
        # the figure histories a writer records.
        control_log = self._statement_processor.begin_control_log(stmt_code)
        try:
            if awaitable and contains_top_level_await(node):
                # The sync ControlStructureProcessor cannot compile a body that
                # awaits (``'await' outside function``), so the whole structure
                # runs as one awaited unit.
                logger.debug("[CONTROL] Await inside control body, running as awaited single unit")
                ctrl_result = yield _Step(
                    {"ttl": cell.ttl, "silent": True, "raw_cell": raw_cell},
                    await_unit=node,
                )
            else:
                logger.debug("[CONTROL] Detected control structure, delegating to ControlStructureProcessor")
                ctrl_result = self._control_structure_processor.process(
                    node,
                    ttl=cell.ttl,
                    silent=True,
                    raw_cell=raw_cell,
                    prior_nodes=cell.tree.body[:i],
                    occurrence_index=occurrence_index,
                )
        finally:
            self._statement_processor.end_control_log(control_log)
        buffered = self._collect_ctrl_outputs(ctrl_result, is_last, cell.all_metrics, buffered)
        logger.debug(
            "[CONTROL] Completed: %s iterations, %s cached, %s computed",
            ctrl_result.total_iterations,
            ctrl_result.cached_iterations,
            ctrl_result.computed_iterations,
        )
        if not ctrl_result.success:
            raise ctrl_result.error or RuntimeError("Unknown error in control structure execution")
        return buffered
