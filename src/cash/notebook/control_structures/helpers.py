"""Shared helpers for control-structure strategy handlers.

**Boundary rule:** this module owns the lineage / mutation / badge / error
helpers that all per-strategy handlers (for / if / try) plus the single-unit
fallback share.  It is import-only: handlers and the orchestrator import the
functions here; the helpers never call back into a handler.

Extracted from ``control_structures/processor.py`` so that ``ForLoopHandler``,
``IfHandler``, and ``TryHandler`` can stay focused on strategy-specific
logic without each carrying a copy of the lineage-update plumbing.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import logging
import sys
import textwrap
from collections.abc import Callable
from typing import Any

from cash._user_attrs import attribute_or, has_attribute
from cash.control_markers import strip_markers

from ...analysis.annotations import (
    CacheAnnotation,
    get_statement_annotations,
    parse_annotations_in_range,
)
from ...analysis.ast_util import walk_tree
from ...analysis.code_analyzer import CodeAnalyzer
from ...analysis.mutation_effects import (
    changed_loop_targets,
    condition_mutations,
    control_structure_mutations,
    is_module_name,
    loop_target_roots,
)
from ...value_hash import is_identity_fallback_hash, unshared_hash
from ...value_types import BUILTIN_NAMES
from ..cache_status import CacheStatus
from ..callee_reach import module_state_names, module_state_writes, state_holders
from ..compiled_source import is_cash_filename
from ..pyplot_draws import holds_artists, pyplot_draw_names
from ..statement.capture import replay_outputs
from .common import extract_target_names
from .share_candidates import share_candidates

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Annotation resolution
# ---------------------------------------------------------------------------
#
# ``cell_executor`` resolves ``@cash:`` directives for each TOP-LEVEL node; a
# directive on a statement nested in a control structure is resolved here, at
# the right scope, from the ``raw_cell`` the handlers pass down (the parser
# already binds it to the body statement).
#
# The governing rule is: **annotation granularity follows cache granularity.**
#
# * A ``for``/``if`` body is decomposed into per-statement cache entries, so each
#   body statement resolves its OWN annotation, and a directive on one statement
#   must not leak onto its siblings.
# * A ``while``/``with`` (and a ``for`` with break/continue, or one taking the
#   fast-loop path) executes as ONE cache unit, so a directive anywhere inside it
#   scopes to the whole unit — there is no finer entry for it to attach to.
# * A directive on a control structure's HEADER scopes to that structure, and is
#   therefore inherited by every statement within it.


def resolve_header_annotation(
    raw_cell: str | None,
    node: ast.AST,
    inherited: CacheAnnotation | None = None,
) -> CacheAnnotation | None:
    """The annotation attached to a control structure's *header*.

    Scans only the header line and the comment block immediately above it — NOT
    the node's whole line range. That separation is the point: the whole-range
    scan cannot tell ``# @cash:no-cache`` written above ``for`` (scopes to the
    loop) from one written on a single statement inside its body (scopes to that
    statement), and conflating them would disable caching for every sibling.

    Returns the merge with *inherited* so an enclosing structure's directive
    flows down into a nested one.
    """
    if raw_cell is None:
        return inherited
    lineno = attribute_or(node, "lineno", None)
    if lineno is None:
        return inherited
    header = parse_annotations_in_range(raw_cell.splitlines(), lineno, lineno)
    if inherited is None:
        return header if header.has_directives() else None
    return inherited.merge(header)


def resolve_statement_annotation(
    raw_cell: str | None,
    node: ast.AST,
    inherited: CacheAnnotation | None = None,
) -> CacheAnnotation | None:
    """The effective annotation for one statement nested in a control structure.

    Its own directives (from the comment block above it and its own lines),
    merged under any inherited from the structures enclosing it.
    """
    if raw_cell is None:
        return inherited
    own = get_statement_annotations(raw_cell, node)
    if inherited is None:
        return own if own.has_directives() else None
    return inherited.merge(own)


def resolve_unit_annotation(
    raw_cell: str | None,
    node: ast.AST,
    inherited: CacheAnnotation | None = None,
) -> CacheAnnotation | None:
    """The effective annotation for a control structure executed as ONE unit.

    Deliberately the node's WHOLE range: the unit is a single cache entry, so a
    directive anywhere inside it applies to the entry. This is the one place the
    coarse whole-range scan is the correct reading rather than a conflation.
    """
    return resolve_statement_annotation(raw_cell, node, inherited)


# ---------------------------------------------------------------------------
# Output flushing
# ---------------------------------------------------------------------------


def flush_metrics_output(metrics: dict[str, Any]) -> None:
    """Immediately show stdout/stderr and the displays from a metrics dict.

    This is called after each body statement so that output streams
    in real-time instead of being batched until the entire control
    structure finishes, each pass's displays after its printed output as
    plain shows them. The metrics dict is marked with
    ``_output_flushed=True`` and its displays taken out, so that the caller
    in ``magics.py`` does not replay the same output a second time.
    """
    if metrics.get("stdout"):
        print(metrics["stdout"], end="", flush=True)
    if metrics.get("stderr"):
        print(metrics["stderr"], end="", file=sys.stderr, flush=True)
    rich = metrics.pop("rich_outputs", None)
    if rich:
        replay_outputs(rich=rich)
    metrics["_output_flushed"] = True


# ---------------------------------------------------------------------------
# Running a body statement
# ---------------------------------------------------------------------------


def run_marked_statement(
    statement_processor: Any,
    body_node: ast.AST,
    mark: Callable[[str], str],
    ttl: int | None,
    silent: bool,
    raw_cell: str | None,
    inherited_annotation: CacheAnnotation | None,
    all_metrics: list,
    tags: dict[str, Any],
) -> dict[str, Any]:
    """Run one body statement of a control structure as its own cache entry.

    *mark* adds the statement's cache-key discriminator (its iteration or
    branch) to the code; *tags* go on its metrics for the badge. Its own
    ``@cash:`` directive is resolved under *inherited_annotation*: body
    statements are separate entries, so one statement's directive must not
    leak onto its siblings. Output is flushed as the statement finishes. A
    statement that failed raises its error, carrying the body line.
    """
    code = ast.unparse(body_node)
    annotation = resolve_statement_annotation(raw_cell, body_node, inherited_annotation)
    # A body statement is never the cell's last expression: Jupyter shows
    # nothing for ``ax.text(...)`` inside a loop.
    metrics = statement_processor.process_statement(mark(code), ttl, silent, annotation=annotation, is_last=False)
    metrics.update(tags)
    flush_metrics_output(metrics)
    all_metrics.append(metrics)
    if metrics.get("status") == CacheStatus.ERROR:
        raise at_line(metrics.get("error", RuntimeError(f"Error executing: {code}")), body_node, overwrite=True)
    return metrics


def run_nested_structure(
    dispatcher: Any,
    body_node: ast.AST,
    ttl: int | None,
    silent: bool,
    parent_context: dict[str, Any] | None,
    raw_cell: str | None,
    inherited_annotation: CacheAnnotation | None,
    all_metrics: list,
    tag: Callable[[dict[str, Any]], None],
) -> Any:
    """Run a control structure nested in a body through the orchestrator.

    *tag* stamps each of its metrics for the enclosing structure's badge
    group; output not yet flushed is flushed. A failure raises the nested
    error, keeping the line it was raised at if it has one.
    """
    result = dispatcher.process(body_node, ttl, silent, parent_context, raw_cell, inherited_annotation)
    for m in result.metrics:
        tag(m)
        if not m.get("_output_flushed"):
            flush_metrics_output(m)
    all_metrics.extend(result.metrics)
    if not result.success:
        raise at_line(result.error or RuntimeError("Error in nested control structure"), body_node, overwrite=False)
    return result


def branch_tag(ctx_hash: str, ctx_label: str) -> Callable[[dict[str, Any]], None]:
    """A *tag* for :func:`run_nested_structure`: the enclosing branch, unless
    a branch nested deeper already claimed the metric."""

    def tag(m: dict[str, Any]) -> None:
        if "control_context" not in m:
            m["control_context"] = ctx_hash
            m["branch_label"] = ctx_label

    return tag


def counts_as_cached(metrics: dict[str, Any]) -> bool:
    return metrics.get("status") in (CacheStatus.RESTORED, CacheStatus.SKIPPED)


def at_line(err: BaseException, node: ast.AST, *, overwrite: bool) -> BaseException:
    """*err* marked with *node*'s cell line, for the clean traceback."""
    if overwrite or not has_attribute(err, "_cash_error_lineno"):
        with contextlib.suppress(AttributeError, TypeError):
            err._cash_error_lineno = attribute_or(node, "lineno", None)  # type: ignore[attr-defined]
    return err


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------


def extract_cash_frame_lineno(exc: Exception) -> int | None:
    """Extract the line number from the cash-compiled frame in the traceback.

    Returns None if no cash frame is found. Matches on the ``<cash-`` prefix:
    each statement compiles under its own ``<cash-{digest}>`` name so its
    source resolves in linecache.
    """
    tb = attribute_or(exc, "__traceback__", None)
    while tb is not None:
        if is_cash_filename(tb.tb_frame.f_code.co_filename):
            return tb.tb_lineno
        tb = tb.tb_next
    return None


# ---------------------------------------------------------------------------
# Lineage management
# ---------------------------------------------------------------------------


def update_lineage_after_execution(
    shell,
    statement_processor,
    node: ast.AST,
    code: str,
    body_files: set[str] | None = None,
    unchanged: frozenset[str] | set[str] = frozenset(),
    unit_digest: str | None = None,
    also: frozenset[str] | set[str] = frozenset(),
    link_shares: bool = True,
    cost: float = 0.0,
    held: tuple[Any, ...] = (),
    prior_lineages: dict[str, str] | None = None,
    bound: frozenset[str] | set[str] = frozenset(),
    entry: tuple[str, frozenset[str]] | None = None,
    nothing_ran: bool = False,
    rebound_only: frozenset[str] | set[str] = frozenset(),
) -> None:
    """
    Update lineage for variables that may have been mutated inside the
    control structure body.

    This ensures downstream statements have correct cache keys even when
    variables were modified in-place (e.g., dict accumulation in loops).

    *unchanged* names variables the structure's text could change but that
    no statement which could change them ran (:meth:`LoopPass.unchanged`):
    they keep their lineage, and their value is not read.

    *unit_digest* names what a loop run as one unit left by what went in
    (``ControlStructureProcessor._unit_digest``); it then stands in for the
    hash of each changed value.

    *also* names what the loop was seen changing beyond its text: through a
    library call it was watched for (``loop_watch``), or by a body statement
    that moved a name on for the passes after it (``InLoopChanges.moved``).

    With *link_shares*, the variables the structure may have made share an
    object (`share_candidates`) are linked to every other variable they
    share one with (``StatementProcessor.record_structure_share_edges``),
    once, before any lineage moves: ``for name, rows in pairs:
    splits[name] = rows`` makes ``splits`` hold ``train_rows``, which a body
    statement does not record. Off for a structure inside a decomposed loop,
    which the loop's own call covers when it ends. *cost* is what the
    structure took, for the check's time budget, and *held* what cash still
    holds of it (the loop's iterable), which is no other holder.

    *prior_lineages* are the lineages some variables had before the
    structure ran, where the structure's own run moved them already: the
    objects a loop run as one unit stores as outputs (``stored_in_place``).

    *bound* names what the structure bound that moves with it even when it
    holds a number or a string, which an in-place change cannot reach.

    *entry* is the key a loop run as one unit was stored or found under,
    with the outputs that entry holds (see `update_mutated_variable_lineages`).

    *nothing_ran*: no code of the structure's ran after its last statement
    or structure ended, so a share check that one made stands for this one
    (``StatementProcessor.record_structure_share_edges``).

    *rebound_only* names what *also* holds only because the structure binds
    it, with nothing seen changing it in place: it moves on, as what the
    loop made of it, but changes nothing another variable holds
    (`update_mutated_variable_lineages`).
    """
    body_nodes = get_body_nodes(node)
    if not body_nodes:
        return

    user_ns = shell.user_ns
    changed_by_text = structure_mutations(shell, statement_processor, node)
    mutated_vars = (changed_by_text - set(unchanged)) | set(also)
    # An ``if`` or ``try`` ran statement by statement: what its statements
    # (and the loops in it) were seen changing through a call the text
    # cannot decide (``if use_heap: heapq.heappush(h, k)``).
    mutated_vars |= statement_processor.in_loop.branch_verdict_changes(
        node, statement_processor.resolve_live_function_source
    )
    # A local module the structure sets state on changes like any receiver:
    # one its text says, or one its body was seen setting state on. Recorded
    # for the simulation, which cannot run it (``module_state_outputs``).
    state = statement_processor.tracking_state
    seen = frozenset(state.structure_module_writes)
    state_names = module_state_names(code, user_ns, structure=True) | state_holders(seen, code, user_ns)
    mutated_vars |= state_names
    statement_processor.note_module_state(code, state_names, module_state_writes(code, user_ns) | seen)
    # Drawing through pyplot changes the current figure and axes
    # (``pyplot_draws``); recorded for the simulation as a statement's is.
    drawn = pyplot_draw_names(node, user_ns)
    statement_processor.note_pyplot_draws(ast.unparse(node), drawn)
    mutated_vars |= drawn
    if link_shares:
        names, static = share_candidates(node, mutated_vars, user_ns)
        statement_processor.record_structure_share_edges(
            code, names, cost, static=static, held=held, nothing_ran=nothing_ran
        )

    if mutated_vars:
        inherit_body_file_deps(shell, statement_processor, body_nodes, mutated_vars, body_files)
        iterable_lineage = None
        target_names: set[str] = set()
        if isinstance(node, ast.For):
            iterable_lineage = get_iterable_lineage(shell, statement_processor, node.iter)

            target_names = set(extract_target_names(node.target))

        update_mutated_variable_lineages(
            shell,
            statement_processor,
            mutated_vars,
            iterable_lineage,
            code,
            input_lineages=collect_body_input_lineages(
                statement_processor,
                body_nodes,
                mutated_vars | target_names,
            ),
            unit_digest=unit_digest,
            prior_lineages=prior_lineages,
            bound=bound,
            entry=entry,
            # A name the structure only bound again changes nothing through
            # it: the simulation moves what it binds without moving what it
            # shares an object with (``ControlSimulation._bump_mutated``).
            through=mutated_vars - (set(rebound_only) - changed_by_text),
            # What it changed through another name (``n = [l]`` before ``for
            # i in xs: l.append(i)``), whose session hash follows as a single
            # statement's partners' do (`replay_derivation_bumps`).
            followed=mutated_vars - changed_by_text,
        )


def structure_entry(metrics: list, moved: set[str] | frozenset[str] = frozenset()) -> tuple[str, frozenset[str]] | None:
    """What names the outcome of a structure whose statements ran with
    *metrics*: the keys their entries were stored or found under, and the
    outputs those entries hold that nothing else in it may have changed;
    None when none has an entry.

    Restored, a statement's entry is the one found under its key. Computed,
    the store wrote one only when it says where (``storage``) and gives no
    reason it skipped it. A statement with no entry (one that reads the
    clock, or one too cheap to keep) may have changed what it binds and
    what it names, and a body statement run every time for an in-place
    change (*moved*) what it changed: none of those is named by the
    entries. One cash refused for a reason it gave may have changed
    anything, and then nothing is.
    """
    keys: list[str] = []
    outputs: set[str] = set()
    others: set[str] = set(moved)
    for m in metrics:
        key = m.get("cache_key")
        status = _status(m.get("status"))
        if key and status == CacheStatus.RESTORED:
            held = m.get("restored_vars")
        elif key and status == CacheStatus.COMPUTED and m.get("storage") and not m.get("skipped_reason"):
            held = m.get("evaluated_vars")
        else:
            if m.get("uncacheable_reasons") or status not in (CacheStatus.COMPUTED, CacheStatus.RESTORED):
                return None
            named = _names_in(m.get("code"))
            if named is None:
                return None
            others.update(named)
            others.update(name for name in m.get("evaluated_vars") or () if isinstance(name, str))
            continue
        keys.append(str(key))
        outputs.update(name for name in held or () if isinstance(name, str))
    if not keys:
        return None
    named = keys[0] if len(keys) == 1 else hashlib.sha256(":".join(keys).encode()).hexdigest()
    return named, frozenset(outputs - others)


def _status(status: object) -> object:
    """A metric's status as a `CacheStatus`, which a stored one may hold as its name."""
    return CacheStatus[status] if isinstance(status, str) and status in CacheStatus.__members__ else status


def _names_in(code: object) -> set[str] | None:
    """Every name *code* mentions; None when it is not there or does not
    parse, which could mention any."""
    if not isinstance(code, str):
        return None
    try:
        tree = ast.parse(textwrap.dedent(strip_markers(code)))
    except (SyntaxError, ValueError, RecursionError):
        return None
    return {node.id for node in walk_tree(tree) if isinstance(node, ast.Name)}


def structure_mutations(shell, statement_processor, node: ast.AST) -> set[str]:
    """The variables *node*'s text may change (``control_structure_mutations``),
    with the runtime's rules for builtins and modules."""
    lineage = statement_processor.tracking_state.variable_lineage
    user_ns = shell.user_ns
    return control_structure_mutations(
        node,
        lambda name: name in BUILTIN_NAMES and name not in lineage,
        lambda name: is_module_name(name, user_ns),
        namespace=user_ns,
        resolve_source=statement_processor.resolve_live_function_source,
    )


def target_roots(shell, statement_processor, node: ast.For) -> dict[str, frozenset[str]]:
    """Each target of *node* with the names its values come out of
    (``loop_target_roots``), with the runtime's rules for modules."""
    user_ns = shell.user_ns
    return loop_target_roots(
        node,
        user_ns,
        lambda name: is_module_name(name, user_ns),
        statement_processor.resolve_live_function_source,
    )


def walked_names_it_changes(shell, statement_processor, node: ast.For) -> frozenset[str]:
    """The variables the loop *node* takes the items from that its body
    changes in place through its targets: ``estimators`` in ``for est in
    estimators: est.fit(X, y)``. Empty when it changes no target, or when
    an item comes out of anything but a variable of the notebook bound to a
    list, a dict or a set (a module, a function, an object of a class, a
    listing of files).

    Run per iteration, each body statement changing a target runs every
    time: a restore brings back what it binds, not the item in the list
    (``MutationRouting._route_receivers``). Run as one unit, the loop
    stores these names as its outputs, with the variables sharing their
    objects, and a hit binds them all to the stored copies: new values, as
    for any output, the items and the container alike."""
    user_ns = shell.user_ns
    resolve = statement_processor.resolve_live_function_source
    changed = changed_loop_targets(node, user_ns, lambda name: is_module_name(name, user_ns), resolve)
    if not changed:
        return frozenset()
    roots = target_roots(shell, statement_processor, node)
    walked = frozenset().union(*(roots.get(target, frozenset()) for target in changed))
    if not walked:
        return frozenset()
    if not all(name in user_ns and type(user_ns[name]) in (list, dict, set) for name in walked):
        return frozenset()
    return walked


def _without_branches(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """*stmts* with the branches of each ``if`` among them left out.

    These are the ``if`` statements a decomposed loop body hands to the if
    handler, which reports the branch it ran (:meth:`LoopPass.if_ran`). Its
    condition is kept (``if test: pass``): it runs on every pass, whichever
    branch is taken. An ``if`` deeper inside another structure is kept whole:
    that structure may run as one unit, and nothing reports which of its
    branches ran.
    """
    return [_condition_only(stmt) if isinstance(stmt, ast.If) else stmt for stmt in stmts]


def _condition_only(node: ast.If) -> ast.If:
    """``if test: pass``: what *node* runs before any branch."""
    return ast.copy_location(ast.If(test=node.test, body=[ast.Pass()], orelse=[]), node)


def _evaluated_chain(node: ast.If, tests: list[ast.expr], body: list[ast.stmt]) -> ast.If:
    """``if t0: pass elif t1: pass ... elif tn: <body>``: the conditions an
    ``if`` chain evaluated, *tests*, and the branch *body* it ran."""
    chain = ast.copy_location(ast.If(test=tests[-1], body=body or [ast.Pass()], orelse=[]), node)
    for test in reversed(tests[:-1]):
        chain = ast.copy_location(ast.If(test=test, body=[ast.Pass()], orelse=[chain]), node)
    return chain


class LoopPass:
    """The ``if`` branches that ran in one decomposed loop, for the loop's
    lineage update when it ends.

    After an ``if`` in a loop body runs a branch, what that branch may have
    changed gets a new lineage (``update_lineage_after_execution``), which
    reads each such value in full (``compute_hash``) so that the statements
    of the passes after it see the change. A pass whose ``if`` runs no branch
    changes nothing through it, so it reads nothing, and when the loop ends,
    a variable only an ``if`` branch can change keeps its lineage unless such
    a branch ran: ``for k in range(7):`` over ``if df.ss[k] is None:
    df.ss[k] = ...`` reads the 1M-row frame zero times, not eight, while the
    branch never runs.

    The conditions are code that ran, whichever branch is taken: what the
    ``if`` condition changes (``if stack.pop() > 7:``) changes on every pass,
    and what an ``elif`` condition changes, on a pass that evaluated it.
    """

    def __init__(self) -> None:
        self.fired: set[str] = set()
        # What each condition changes, asked once per loop rather than per
        # pass: the body's nodes are the same on every pass.
        self._changes: dict[int, tuple[ast.expr, frozenset[str]]] = {}

    def _condition_changes(self, test: ast.expr, statement_processor) -> frozenset[str]:
        known = self._changes.get(id(test))
        if known is None or known[0] is not test:
            changes = condition_mutations(test, statement_processor.resolve_live_function_source)
            known = self._changes[id(test)] = (test, changes)
        return known[1]

    def if_ran(self, shell, statement_processor, node: ast.If, tests: list[ast.expr], body: list[ast.stmt]) -> None:
        """The ``if`` *node* in the loop body evaluated the conditions *tests*
        (the ``if``'s and each ``elif``'s up to the one taken) and ran the
        branch *body* (empty when none was taken)."""
        if not body and not any(self._condition_changes(test, statement_processor) for test in tests):
            return
        branch = _evaluated_chain(node, tests, body)
        own = _evaluated_chain(node, tests, _without_branches(body) or [ast.Pass()])
        self.fired |= structure_mutations(shell, statement_processor, own)
        update_lineage_after_execution(shell, statement_processor, branch, ast.unparse(node), link_shares=False)

    def unchanged(self, shell, statement_processor, node: ast.For) -> set[str]:
        """The variables only an ``if`` branch of *node*'s body may change,
        and no such branch ran."""
        stripped = ast.copy_location(
            ast.For(
                target=node.target,
                iter=node.iter,
                body=_without_branches(node.body),
                orelse=node.orelse,
                type_comment=None,
            ),
            node,
        )
        always = structure_mutations(shell, statement_processor, stripped)
        conditional = structure_mutations(shell, statement_processor, node) - always
        return conditional - self.fired


def current_loop_pass(dispatcher: Any) -> LoopPass | None:
    """The innermost decomposed loop the structure being run is in, if any."""
    passes = attribute_or(dispatcher, "loop_passes", None)
    return passes[-1] if isinstance(passes, list) and passes else None


def inherit_body_file_deps(
    shell, statement_processor, body_nodes: list, mutated_vars: set[str], body_files: set[str] | None = None
) -> None:
    """Give each variable the loop mutated the files its body read.

    ``for f in files: d = pd.read_csv(f); parts.append(d)`` records each file
    against ``d`` and none against ``parts``: ``parts.append(d)`` is a method
    call, and a loop body's calls are not classified. Without this, ``raw =
    pd.concat(parts)`` inherits no file, the next statement's key has no file
    component, and after an existing file is rewritten its result is restored
    from the old content. A statement that reads files already hands them to
    its outputs (``FileDepsTracker.inherit_from_inputs``); this is the same
    rule for the loop's accumulators.

    *body_files* is what a per-iteration loop gathered as it ran: a name the
    body rebinds holds only the last iteration's files by now.
    """
    executed_file_deps = statement_processor.tracking_state.executed_file_deps
    if executed_file_deps is None:
        return
    used = {sub.id for body_node in body_nodes for sub in walk_tree(body_node) if isinstance(sub, ast.Name)}
    files: set[str] = set(body_files or ())
    for name in used:
        files.update(executed_file_deps.get(name, ()))
    if not files:
        return
    for var_name in mutated_vars:
        value = shell.user_ns.get(var_name)
        if value is None or isinstance(value, (int, float, complex, str, bytes, bool)):
            continue
        executed_file_deps.setdefault(var_name, set()).update(files)


def collect_body_input_lineages(
    statement_processor,
    body_nodes: list,
    exclude: set[str],
) -> dict[str, str]:
    """Current lineage of every variable the control-structure body READS.

    The mutated variable's identity has to answer "did this come from the same
    upstream computation as last time?", and the body's inputs are most of that
    answer (see :func:`update_mutated_variable_lineages`).

    Excludes the mutated variables themselves (a loop body almost always reads
    what it mutates, and folding that in would just re-add the value hash by
    another route) and the loop targets (they are bindings the loop creates, not
    upstream inputs). Names with no recorded lineage are skipped rather than
    guessed at: absence is not a lineage, and inventing one would churn the key
    on every run.
    """
    reads: set[str] = set()
    for body_node in body_nodes:
        for sub in walk_tree(body_node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                reads.add(sub.id)
    lineages: dict[str, str] = {}
    for name in reads - exclude:
        lin = statement_processor.tracking_state.variable_lineage.get(name)
        if lin:
            lineages[name] = lin
    return lineages


def get_body_nodes(node: ast.AST) -> list[ast.AST]:
    """Get all body nodes from a control structure."""
    body = []
    if has_attribute(node, "body"):
        body.extend(node.body)
    if has_attribute(node, "orelse"):
        body.extend(node.orelse)
    if has_attribute(node, "handlers"):
        for handler in node.handlers:
            body.extend(handler.body)
    if has_attribute(node, "finalbody"):
        body.extend(node.finalbody)
    return body


def get_expression_iterable_lineage(shell, statement_processor, iter_node: ast.AST) -> str | None:
    """Compute lineage for a complex iterable expression by analyzing its inputs."""

    iter_code = ast.unparse(iter_node)
    try:
        inputs, _ = CodeAnalyzer.analyze_code_block(iter_code)
        lineage_parts = []
        for var_name in sorted(inputs):
            if var_name in statement_processor.tracking_state.variable_lineage:
                lineage_parts.append(statement_processor.tracking_state.variable_lineage[var_name])
            elif var_name in shell.user_ns:
                try:
                    lineage_parts.append(statement_processor.compute_hash(shell.user_ns[var_name]))
                except (TypeError, ValueError, AttributeError) as exc:
                    logger.debug("[CONTROL] Failed to hash input variable '%s' for iterable lineage: %s", var_name, exc)
        if lineage_parts:
            return hashlib.sha256(":".join(lineage_parts).encode()).hexdigest()
    except (SyntaxError, ValueError, AttributeError, TypeError) as exc:
        logger.debug("[CONTROL] Failed to analyze iterable code for lineage: %s", exc)
    return None


def get_iterable_lineage(shell, statement_processor, iter_node: ast.AST) -> str | None:
    """
    Get the lineage hash of the iterable expression.
    """
    if isinstance(iter_node, ast.Name):
        var_name = iter_node.id
        if var_name in statement_processor.tracking_state.variable_lineage:
            return statement_processor.tracking_state.variable_lineage[var_name]
        if var_name in shell.user_ns:
            try:
                return statement_processor.compute_hash(shell.user_ns[var_name])
            except (TypeError, ValueError, AttributeError) as exc:
                logger.debug("[CONTROL] Failed to hash iterable variable '%s': %s", var_name, exc)
    else:
        return get_expression_iterable_lineage(shell, statement_processor, iter_node)
    return None


def update_mutated_variable_lineages(
    shell,
    statement_processor,
    mutated_vars: set[str],
    iterable_lineage: str | None,
    loop_code: str,
    input_lineages: dict[str, str] | None = None,
    unit_digest: str | None = None,
    prior_lineages: dict[str, str] | None = None,
    bound: frozenset[str] | set[str] = frozenset(),
    entry: tuple[str, frozenset[str]] | None = None,
    through: set[str] | None = None,
    followed: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Give every variable the control structure mutated a new lineage.

    The lineage hashes, in order: the structure's code, the value's hash,
    the variable's lineage before the structure ran (``prev=``), the
    iterable's lineage (loops), and the lineage of every OTHER variable the
    body read (*input_lineages*).

    The value hash reads every byte (``compute_hash``); the provenance --
    what went in -- is folded in beside it, so a loop over a frame built two
    different ways upstream leaves with two different lineages, as the
    statements downstream of each were keyed.

    Re-running an unchanged mutation does not churn: the statement restore
    puts the receiver's pre-loop lineage back before the loop mints the next.

    *unit_digest*, when given, stands in for the value hash: what went into a
    loop whose outcome is a function of its key, which names the value
    without reading it.

    A value with no content hash (a progress bar holding the kernel's
    output stream, which does not pickle) gets only its identity
    (`is_identity_fallback_hash`), which is another object on every run of
    the cell that makes it: the loop that updates it, stored and found
    again under the same key, left it with a new lineage each time, and
    every loop after it in the cell missed. When the structure's entry
    holds the value (*entry*: the key it was stored or found under, and
    its outputs), that key names it instead: a hit gives it the state the
    run left under that key. A value the entry does not hold keeps its
    identity.

    Then every other variable bound to, holding or held in what moved
    (``data = raw`` before ``for x in xs: raw.append(x)``) moves on with
    it, through the edges the statements recorded (`bump_derived_lineages`),
    as after a single statement. What the structure moved itself is not
    moved again.

    The session hash of each name in *followed*, which the structure
    changed only through another name, follows the change too: its value
    now is the one a cell below starts from, not that cell's own prior
    output (`StaleValueGuard`). Without it, ``n.append(5)`` below took
    the loop's append to ``l`` for its own earlier run and rebuilt ``n``.
    A name the structure's text changes keeps the hash it entered with,
    which is how a re-run of the structure's own cell is told apart.
    """
    moved: set[str] = set()
    for var_name in mutated_vars:
        if var_name not in shell.user_ns:
            continue

        val = shell.user_ns[var_name]

        # Skip immutable scalar types, unless the structure bound the name
        if var_name not in bound and isinstance(
            val, (int, float, complex, str, bytes, bool, type(None), frozenset, tuple)
        ):
            continue

        try:
            loop_code_hash = hashlib.sha256(loop_code.encode()).hexdigest()
            if unit_digest:
                value_hash = f"unit={unit_digest}"
            elif holds_artists(val):
                # A figure's content is a pickle of the whole figure, which
                # no check reads (`hashed_by_lineage`): the loop's code, what
                # it read and the lineage before name it.
                value_hash = "artists"
            else:
                # Blind to which equal strings in it are one object: the
                # estimators a loop fits, made in one cell or restored from
                # two entries, digest alike (`unshared_hash`).
                value_hash = unshared_hash(val)
                if entry is not None and var_name in entry[1] and is_identity_fallback_hash(val, value_hash):
                    value_hash = f"entry={entry[0]}"

            # `prev=`: what this variable was before the loop touched it.
            # Before the structure ran: a loop that stores what it changed
            # moved it as an output already, computed or restored alike.
            prior_lineage = (prior_lineages or {}).get(
                var_name
            ) or statement_processor.tracking_state.variable_lineage.get(var_name)
            lineage_components = [loop_code_hash, value_hash]
            if prior_lineage:
                lineage_components.append(f"prev={prior_lineage}")
            if iterable_lineage:
                lineage_components.append(iterable_lineage)
            for name, lin in sorted((input_lineages or {}).items()):
                lineage_components.append(f"{name}={lin}")

            new_lineage = hashlib.sha256(":".join(lineage_components).encode()).hexdigest()

            statement_processor.tracking_state.lineage.record(var_name, new_lineage, value=val)
            moved.add(var_name)
            if var_name in followed and var_name in statement_processor.tracking_state.current_session_hashes:
                statement_processor.lineage_builder.note_content_hash(
                    statement_processor.tracking_state, var_name, val, new_lineage
                )

            logger.debug("[CONTROL] Updated lineage for mutated var '%s': %s...", var_name, new_lineage[:20])

        except (TypeError, ValueError, AttributeError) as e:
            logger.debug("[CONTROL] Failed to update lineage for '%s': %s", var_name, e)
    if moved and statement_processor.tracking_state.derivation_edges:
        statement_processor.lineage_builder.replay_derivation_bumps(
            statement_processor.tracking_state, moved, set(mutated_vars if through is None else through)
        )


# ---------------------------------------------------------------------------
# Badge / body-statements extraction
# ---------------------------------------------------------------------------


def extract_while_stmts(node: ast.While) -> list[str]:
    """Extract while/else statements for badge display."""
    stmts = [f"while {ast.unparse(node.test)}:"]
    stmts.extend(f"  {ast.unparse(s)}" for s in node.body)
    if node.orelse:
        stmts.append("else:")
        stmts.extend(f"  {ast.unparse(s)}" for s in node.orelse)
    return stmts


def extract_with_stmts(node: ast.With) -> list[str]:
    """Extract with-block statements for badge display."""
    items_str = ", ".join(ast.unparse(item) for item in node.items)
    stmts = [f"with {items_str}:"]
    stmts.extend(f"  {ast.unparse(s)}" for s in node.body)
    return stmts


def extract_try_stmts(node: ast.Try) -> list[str]:
    """Extract try/except/else/finally statements for badge display."""
    stmts = ["try:"]
    stmts.extend(f"  {ast.unparse(s)}" for s in node.body)
    for handler in attribute_or(node, "handlers", []):
        if handler.type:
            hdr = f"except {ast.unparse(handler.type)}"
            if handler.name:
                hdr += f" as {handler.name}"
        else:
            hdr = "except"
        stmts.append(f"{hdr}:")
        stmts.extend(f"  {ast.unparse(s)}" for s in handler.body)
    if node.orelse:
        stmts.append("else:")
        stmts.extend(f"  {ast.unparse(s)}" for s in node.orelse)
    if attribute_or(node, "finalbody", None):
        stmts.append("finally:")
        stmts.extend(f"  {ast.unparse(s)}" for s in node.finalbody)
    return stmts


def extract_body_statements(node: ast.AST) -> list[str]:
    """Extract individual body statements from a control structure for badge display.

    For if/else returns the statements from ALL branches grouped by branch.
    For while/with/try returns the body statements directly.
    The badge renderer can then show each statement as its own row.
    """
    statements: list[str] = []
    if isinstance(node, ast.If):
        extract_if_body_statements(node, statements)
    elif isinstance(node, ast.While):
        statements = extract_while_stmts(node)
    elif isinstance(node, ast.With):
        statements = extract_with_stmts(node)
    elif isinstance(node, ast.Try):
        statements = extract_try_stmts(node)
    return statements


def extract_if_body_statements(node: ast.If, statements: list[str], is_elif: bool = False) -> None:
    """Recursively extract if/elif/else branch statements."""
    keyword = "elif" if is_elif else "if"
    statements.append(f"{keyword} {ast.unparse(node.test)}:")
    for stmt in node.body:
        statements.append(f"  {ast.unparse(stmt)}")

    if node.orelse:
        # Check if the else is actually an elif (single If node in orelse)
        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            extract_if_body_statements(node.orelse[0], statements, is_elif=True)
        else:
            statements.append("else:")
            for stmt in node.orelse:
                statements.append(f"  {ast.unparse(stmt)}")
