"""What a statement changes in place decides its outputs and whether it caches.

A statement that changes an object in place (``lst.append(x)``, a callee
writing a global, a draw on a live Figure) has no assignment target for the
change, so the static analysis of its inputs and outputs misses it. Before
the statement runs, :meth:`MutationRouting.route` adds the receivers it
mutates to its outputs, so their lineage is bumped, and skip-caches it where
the mutation must really happen on every run. After it ran,
:meth:`MutationRouting.observe` does the same for what execution was seen
changing.
"""

from __future__ import annotations

import ast
import logging
import types
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ... import rewrite_in_place
from ..._user_attrs import attribute_or
from ...analysis.ast_util import walk_tree
from ...analysis.callee_effects import source_free_changes
from ...analysis.mutation_effects import (
    calls_through_bound_methods,
    control_structure_mutations,
    is_module_name,
    live_bound_calls,
    live_function_source,
    statement_watch_candidates,
)
from ...control_markers import strip_markers
from ...diagnostics import log_diagnostic, warn_diagnostic
from ...exceptions import SOURCE_RETRIEVAL_ERRORS, CashCacheIneffectiveWarning
from ...install_paths import is_user_code_file
from ...source_reading import own_source
from ...value_hash import costly_after
from ...value_types import BUILTIN_NAMES
from ..cache_key import statement_source_hash
from ..call_effects import closure_cells
from ..call_key import changes_its_closure
from ..callee_reach import (
    CWD,
    ENVIRON,
    REGISTRY,
    module_state_names,
    module_state_writes,
    process_state_writes,
    state_holders,
)
from ..loop_watch import watch_candidates
from ..shared_objects import history_names
from . import in_place
from .control_body import is_control_body

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...analysis.mutation_effects import StatementEffects
    from .._protocols import ShellProtocol
    from ..tracking_state import TrackingState
    from .in_loop import InLoopChanges
    from .mutations import MutationClassifier
    from .records import StatementRecords
    from .run import StatementRun

__all__ = ["MutationRouting", "closure_held_changes", "functions_in"]

logger = logging.getLogger(__name__)


class MutationRouting:
    """Routes a statement's in-place mutations into its outputs and its
    cacheability, through the :class:`MutationClassifier`."""

    def __init__(
        self,
        shell: ShellProtocol,
        tracking_state: TrackingState,
        classifier: MutationClassifier,
        records: StatementRecords,
        in_loop: InLoopChanges | None = None,
        cheap_to_rerun: Callable[[StatementRun], bool] = lambda run: False,
    ) -> None:
        self.shell = shell
        self.tracking_state = tracking_state
        self._classifier = classifier
        self._records = records
        self._in_loop = in_loop
        #: Whether a loop last ran faster than storing what it changes would
        #: save: it runs again, as it did before such loops were stored.
        self._cheap_to_rerun = cheap_to_rerun
        #: Loop-body statement texts an earlier kernel recorded no verdict for.
        self._unrecorded: set[str] = set()

    # ------------------------------------------------------------------
    # Before execution
    # ------------------------------------------------------------------

    def route(self, run: StatementRun, effects: StatementEffects) -> None:
        """Add the receivers *run* mutates to its outputs, and skip-cache it
        where the mutation must really happen on every run."""
        mut_pre_route, draw_only, fit_only = self._classify(run)
        self._note_shapes(
            run,
            mut_pre_route
            | run.mut_observe
            | self._classifier.fingerprinted_arguments(run.verdict_hash or run.source_hash),
        )
        # ``Out[2].set_title('x')`` changes the axes ``Out`` holds, not
        # IPython's history: never an output, watched or evicted
        # (`history_names`).
        history = history_names(mut_pre_route | fit_only | run.mut_observe, self.shell.user_ns)
        if history:
            mut_pre_route, fit_only = mut_pre_route - history, fit_only - history
            run.mut_observe = run.mut_observe - history
        self._route_receivers(run, effects, mut_pre_route, fit_only)
        # Deliberately the SAME treatment the inline spelling of the identical
        # mutation gets in `_route_receivers`: the statement re-executes so the
        # callee's write to a global really happens.
        #
        # The expensive work is NOT lost. Call interception still serves the
        # call inside this statement, keyed on the mutated global's own
        # pre-call state, so what re-executes is the glue around it.
        callee_globals = set(effects.callee_globals)
        if callee_globals:
            _skip(
                run,
                f"Callee mutates: {', '.join(sorted(callee_globals))} "
                "(global lineage bumped; statement re-executes, call still cached)",
            )
        # The same for a callee that changes its closure: `add` appending to
        # the list `make_log` gave it, `counter` bumping a `nonlocal`. The
        # list is no variable of the notebook, so it is not an output and has
        # no lineage; the statement only re-executes. Restored whole, it
        # would skip the call inside, and the list would stay empty. In a loop
        # or branch body too: without a lineage the body statement's key never
        # moves, so nothing else sends it back to run.
        closure_writers = self._callees_changing_their_closure(run.tree)
        if closure_writers and not is_control_body(run.code):
            # The functions sharing a cell with the callee are outputs, as a
            # list is of `items.append(x)`: `rebind(BIG)` setting `nonlocal
            # rows` changes what `draw` reads, so a rebuild of `draw` runs
            # this statement again after the one that made it.
            run.outputs = run.outputs | sharing_a_cell(closure_writers, self.shell.user_ns)
        if closure_writers:
            _skip(
                run,
                f"Callee changes its closure: {', '.join(sorted(closure_writers))} "
                "(statement re-executes, call still cached)",
            )
        # One whose closure holds a notebook object it changes: ``put = mk(bag)``
        # with ``mk`` returning ``lambda x: grow(b, x)``, then ``put(3)``
        # changes ``bag``. Stored, it was a call that changes nothing: a
        # hit skipped the append, and the cell reading ``bag`` was served
        # the list without it.
        held = closure_held_changes(run.tree, self.shell.user_ns)
        if held and not is_control_body(run.code):
            run.outputs = run.outputs | held
        if held:
            _skip(
                run,
                f"Callee changes what its closure holds: {', '.join(sorted(held))} (statement re-executes)",
            )
        # The same for one that sets state on a local module: `mylib.add(5)`
        # bumping the module's counter, `mylib.K = slow()`. The module is no
        # variable of the notebook either, and a hit restores the statement's
        # outputs, not the module: after a restart the counter stayed at 0.
        # In a loop or branch body too, for the same reason as above.
        modules = module_state_writes(run.code, self.shell.user_ns)
        run.state_modules = modules
        if modules:
            # The module is an output too, as a list is of `items.append(x)`:
            # its lineage moves with each statement that sets state on it, so
            # once a reload drops that state the upstream check rebuilds it
            # from them (`module_state_names`). The loop or branch owns its
            # body's writes, as with any receiver.
            if not is_control_body(run.code):
                run.state_names = module_state_names(run.code, self.shell.user_ns)
                run.outputs = run.outputs | run.state_names
            _skip(
                run,
                f"Sets state on module: {', '.join(sorted(modules))} (statement re-executes, so the module has it)",
            )
        # The same for one that changes the process's environment or working
        # directory, itself or in a function it calls (`setup()` doing
        # `os.environ["MODE"] = "b"`): a hit would leave them as they are, and
        # a restart's rebuild runs it again (`ReexecutionPlanner`).
        # A registry setter (`REGISTRY`) is refused after the run instead
        # (`StatementProcessor._refuse_process_registries`), which names the
        # registry it saw changed and warns the second time it changes one.
        run.process_state = process_state_writes(run.code, self.shell.user_ns)
        if run.process_state - {REGISTRY}:
            what = " and ".join(_PROCESS_WORDS[kind] for kind in sorted(run.process_state - {REGISTRY}))
            _skip(run, f"Changes the {what} (statement re-executes, so the process has it)")
        # A draw inside a loop/branch body. Skip the CACHE without touching
        # ``outputs`` -- the statement must re-execute so the artists actually
        # land on the Axes, but bumping its lineage from a per-statement source
        # is precisely what the control-body rule in `_classify` avoids.
        if draw_only:
            _skip(run, f"Draws on: {', '.join(sorted(draw_only))} (live Figure/Axes; statement re-executes)")
        if fit_only:
            _skip(run, f"Fits: {', '.join(sorted(fit_only))} (estimator fitted in place; statement re-executes)")

    def _classify(self, run: StatementRun) -> tuple[set[str], set[str], set[str]]:
        """``(mutated receivers, drawn-on receivers, fitted receivers)`` of
        *run*, and its receivers to observe, assume and record.

        A standalone bare-Expr method call (``lst.append(x)``, ``bus.on(fn)``)
        has no Store target, so AST analysis never surfaces the receiver as an
        output and its lineage stays frozen -> a cached downstream consumer
        would serve a stale value once the mutation is edited. The classifier
        decides which receivers actually mutate (statically known, a prior
        runtime verdict, or assume-mutate); the rest are observed by content
        after execution (:meth:`observe`).

        Control-structure BODY statements arrive here individually with an
        injected marker comment, but the upstream simulation treats the whole
        loop/branch as one unit (its mutations flow through the loop-mutation
        lineage path, not per-body classification). Classifying a body
        statement would bump the receiver with a per-statement source the
        simulation never reproduces -> cross-cell desync. So they are not
        classified, and the control structure owns its body's mutation
        lineage -- with ONE exception: a draw on a live Figure/Axes, or an
        estimator fitted in place, still skip-caches the body statement.
        """
        tree = run.tree
        run.verdict_hash = run.source_hash
        if is_control_body(run.code):
            draw_only = self._classifier.identity_coupled_call_receivers(tree)
            fit_only = self._classifier.fitted_receivers(tree)
            # What else it changes in place it changes on every run, as the
            # same line does at cell level: classified like one, its verdict
            # shared by every pass (the text without its marker), but the
            # names stay out of its outputs (`_route_receivers`).
            run.verdict_hash = statement_source_hash(strip_markers(run.code))
            self._recall_verdict(run.verdict_hash)
            user_ns = self.shell.user_ns
            extra = statement_watch_candidates(
                tree,
                user_ns,
                lambda name: is_module_name(name, user_ns),
                lambda name: live_function_source(name, user_ns),
            )
            changed, run.mut_observe, run.mut_assumed, run.mut_record = self._classifier.classify(
                tree, run.verdict_hash, run.outputs, extra
            )
            run.must_run = run.mut_record
            return changed - draw_only - fit_only, draw_only, fit_only
        # The verdict an earlier kernel learned for this text, as the
        # simulation reads it (`StatementLineage._mutation_verdict`): without
        # it the first run after a restart fingerprinted every frame the
        # statement hands on before its lookup, and a hit threw that away.
        self._recall_verdict(run.source_hash)
        mut_pre_route, run.mut_observe, run.mut_assumed, run.mut_record = self._classifier.classify(
            tree,
            run.source_hash,
            run.outputs,
            rewatch=True,
            as_called=self._as_called(tree),
        )
        run.est_fit = self._classifier.estimator_fit_receivers(tree, run.outputs)
        if run.est_fit and _is_structure(tree):
            # Stored and restored as outputs: the structure's own lineage
            # update leaves them be (`_finalize_single_unit`), or a hit would
            # move them on from the restored model, whose digest is not the
            # fitted one's (equal dtypes that are one object in a fitted
            # model, copies in a loaded one).
            run.metrics["estimator_fits"] = sorted(run.est_fit)
        self._route_unit(run)
        return mut_pre_route, set(), set()

    def _as_called(self, tree: ast.Module | None) -> ast.Module | None:
        """*tree* with each call of a bound method or a partial kept under a
        name spelt as the call it makes (``f()`` as ``s.up()`` below ``f =
        s.up``), read from the statement that bound the name, as the
        simulation reads it from the notebook's text
        (`calls_through_bound_methods`); None when it calls none."""
        user_ns = self.shell.user_ns
        try:
            bound = live_bound_calls(tree, user_ns, self.tracking_state.executed_cell_codes.get)
            return calls_through_bound_methods(tree, bound) if bound else None
        except Exception:  # fails closed: the call is then decided by its own text and what its run is seen to change
            logger.debug("could not spell out the bound calls of a statement", exc_info=True)
            return None

    def _recall_verdict(self, verdict_hash: str) -> None:
        """Take in the verdict an earlier kernel recorded for a statement,
        once per text: learnt again after every restart, a loop body's first
        pass would run instead of being restored, and a statement's first
        lookup would fingerprint what it hands on."""
        verdicts = self.tracking_state.mutation_verdicts
        if verdict_hash in verdicts or verdict_hash in self._unrecorded:
            return
        recorded = self._records.recorded_mutation_verdict(verdict_hash)
        if recorded is None:
            self._unrecorded.add(verdict_hash)
        else:
            verdicts[verdict_hash] = recorded

    def _route_unit(self, run: StatementRun) -> None:
        """For a loop or branch run as one unit: skip-cache it when it
        changes in place a name it does not store, as the same calls do at
        cell level (``st.push(v)``, ``push(st, v)``, ``tag(df, i)`` in its
        body); the structure's own lineage update moves those names. A loop
        stores those names instead, while it may (``stored_in_place``). A loop
        that hands names to code whose effect is unknown is watched as it
        runs (``loop_watch``), and must run while its verdict is learned."""
        tree = run.tree
        if not _is_structure(tree):
            return
        node = tree.body[0]
        user_ns = self.shell.user_ns
        lineage = self.tracking_state.variable_lineage

        def resolve(name: str) -> str | None:
            return live_function_source(name, user_ns)

        try:
            changed = control_structure_mutations(
                node,
                lambda name: name in BUILTIN_NAMES and name not in lineage,
                lambda name: is_module_name(name, user_ns),
                namespace=user_ns,
                resolve_source=resolve,
            )
        except Exception:  # noqa: BLE001 - what the body changes is unknown: it runs
            _skip(run, "Could not tell what the loop changes in place (statement re-executes)")
            return
        if self._in_loop is not None:
            watch = self._in_loop.open_watch(node, run.code, resolve, run.cache_key)
            if watch is not None:
                if watch.verdict is not None:
                    changed |= watch.verdict
                elif watch.learning:
                    run.must_run = True
                if watch.watching:
                    # Seen running on new inputs: what it changes now is
                    # compared once it ran (`_observe_unit`).
                    run.loop_watch = run.code
        # An estimator fitted in the body (`with warnings.catch_warnings():
        # gs.fit(X, y)`) is stored as the fit at cell level is
        # (`_route_receivers`).
        changed = set(changed) - run.outputs - run.est_fit
        if isinstance(node, ast.For | ast.While):
            # A loop run as one unit stores what it changed in place, as an
            # estimator it fits is stored: the names join its outputs, a hit
            # restores them, and the share check stores and restores the
            # variables that hold them too. ``pbar.update()`` in a loop over
            # 10,000 files sent the whole loop back to run after a restart.
            # One that cannot be stored refuses the store, and the loop runs.
            stored = {name for name in changed if _storable_name(name, user_ns)}
            # A name the loop only assigns into (``p.n += 1``, ``d[k] = v``)
            # is restored into too: bound to a copy, a weak reference or an
            # ``id()`` key on the object no longer found it. One of a kind no
            # restore goes into (``arr[i] = v``) stays an output, bound to
            # the copy.
            copies: set[str] = set()
            for name in (run.outputs & _assigned_into(node)) - run.est_fit - _rebound_names(node):
                if not _storable_name(name, user_ns):
                    continue
                if in_place.routed_as_a_copy(user_ns.get(name), user_ns):
                    copies.add(name)
                else:
                    stored.add(name)
            run.bound_copies = copies
            changed -= self._store_loop_in_place(run, stored)
        run.in_place = changed
        if run.in_place:
            _skip(
                run,
                f"In-place mutation on: {', '.join(sorted(run.in_place))} (statement re-executes)",
            )

    def _store_loop_in_place(self, run: StatementRun, stored: set[str]) -> set[str]:
        """Store *stored*, names a loop changes in place, as its outputs, a
        hit restoring them into the live objects, unless the loop last ran
        faster than that would save. The names stored."""
        if not stored or self._cheap_to_rerun(run):
            return set()
        run.outputs = run.outputs | stored
        run.est_fit = run.est_fit | stored
        run.metrics["stored_in_place"] = sorted(set(run.metrics.get("stored_in_place", ())) | stored)
        return stored

    def reroute_refused(self, run: StatementRun) -> None:
        """After a hit refused *run*'s entry because the notebook now holds
        an object it binds to the stored copy (`in_place.forget_routed`),
        store that object to be written into instead, as a route that
        walked the notebook would have (`in_place.routed_as_a_copy` walks
        only for an object a hit refused): else the run stores the copy
        again, and no hit serves it."""
        user_ns = self.shell.user_ns
        held = {name for name in run.bound_copies if name in user_ns and in_place.refused(user_ns[name])}
        if held:
            # One not stored stays bound to a copy, which a hit asks again.
            run.bound_copies = run.bound_copies - self._store_loop_in_place(run, held)

    def _route_receivers(
        self, run: StatementRun, effects: StatementEffects, mut_pre_route: set[str], fit_only: set[str] = frozenset()
    ) -> None:
        """Add the mutated receivers and arguments to *run*'s outputs, and
        skip-cache it for a receiver that must be mutated on every run.

        Fitted estimators are the exception (``run.est_fit``). A bare
        ``estimator.fit(X, y)`` changes its receiver in place; the receiver
        joins ``outputs`` (its lineage moves on and the fitted value is
        stored) and the statement is NOT skip-cached, so a restart followed by
        Run All restores the fit instead of training again. A hit rebinds the
        receiver like any other output: the variables holding it or an object
        inside it (``backup = clf``, the steps of a ``Pipeline``, the
        ``param_grid`` of a ``GridSearchCV``) are found by the share check and
        stored and restored with it, so they hold the restored objects again;
        a holder that is not a variable, or an object it shares with an input
        (``knn._fit_X is X``), refuses the store and the fit re-runs. A
        receiver that is BOTH an estimator fit AND another genuine skip
        receiver still skips.
        """
        est_fit = run.est_fit
        fam = effects.arg_mutations - run.outputs
        if is_control_body(run.code):
            # The loop or branch owns what its body changes: the statement
            # runs every time, and the names stay out of its outputs. An
            # estimator it fits moves on as well, whether the fit was seen
            # (the pass that learnt the verdict) or recalled (every pass
            # after a restart): moved only when seen, the fitted models of
            # `for est in estimators: est.fit(X, y)` left the loop with other
            # lineages after a restart, and what was built on them missed.
            run.in_place = (mut_pre_route | fam | fit_only) - run.outputs
            if run.in_place:
                _skip(
                    run,
                    f"In-place mutation on: {', '.join(sorted(run.in_place))} (statement re-executes)",
                )
            return
        skip_pre_route = mut_pre_route - est_fit
        if mut_pre_route or est_fit or fam:
            run.outputs = run.outputs | mut_pre_route | est_fit | fam
        # A module a `set_*` call is handed names with gets a reason of its
        # own, taken back if the call is seen setting on a name instead
        # (`_settle_provisional`).
        provisional = {
            module: handed
            for module, handed in self._classifier.provisional_modules(run.source_hash).items()
            if module in skip_pre_route
        }
        run.mut_provisional = provisional
        skip_pre_route -= set(provisional)
        skip_pre_route -= self._store_in_place(run, skip_pre_route)
        if skip_pre_route:
            _skip(
                run,
                f"In-place mutation on: {', '.join(sorted(skip_pre_route))} "
                "(receiver lineage bumped; statement re-executes)" + self._too_costly(skip_pre_route),
            )
        if provisional:
            run.mut_provisional_reason = f"In-place mutation on: {', '.join(sorted(provisional))} (receiver lineage bumped; statement re-executes)"
            _skip(run, run.mut_provisional_reason)

    def _note_shapes(self, run: StatementRun, names: set[str]) -> None:
        """Take the `rewrite_in_place.Shape` of each of *names* that the
        statement may change in place and a hit could write into, before
        it runs (``run.in_place_shapes``)."""
        if not names or is_control_body(run.code) or _is_structure(run.tree):
            return
        user_ns = self.shell.user_ns
        for name in names:
            value = user_ns.get(name)
            if name in user_ns and rewrite_in_place.rewritable_kind(value):
                try:
                    run.in_place_shapes[name] = rewrite_in_place.shape_of(value)
                except Exception:  # no shape: not stored in place
                    logger.debug("could not take the shape of %s", name, exc_info=True)

    def _store_in_place(self, run: StatementRun, names: set[str]) -> set[str]:
        """Of *names*, which the statement changes in place, those stored
        with it instead of making it run every time: a statement (not a loop
        or branch, whose body is theirs) changing an array, a frame or
        Series, or a list, dict or set of plain values (`rewrite_in_place`).
        They are outputs, and a hit writes the state the statement left
        them in back into the objects they are bound to
        (``stored_in_place``), which keeps their identity. Whether that
        holds once it ran is asked again (`_restorable_in_place`)."""
        if not names or is_control_body(run.code) or _is_structure(run.tree):
            return set()
        user_ns = self.shell.user_ns
        stored = set()
        for name in names:
            value = user_ns.get(name)
            if (
                name in run.in_place_shapes
                and run.in_place_shapes[name].kind is type(value)
                and rewrite_in_place.refusal(value) is None
            ):
                stored.add(name)
        if stored:
            run.outputs = run.outputs | stored
            run.metrics["stored_in_place"] = sorted(set(run.metrics.get("stored_in_place", ())) | stored)
        return stored

    def _too_costly(self, names: set[str]) -> str:
        """Which of *names* are assumed changed because a check of them ran
        out of its budget (`value_hash.is_costly`), and after how long: the
        lineage they get makes what reads them miss, for that alone."""
        user_ns = self.shell.user_ns
        cut = {name: costly_after(user_ns.get(name)) for name in sorted(names)}
        said = [f"{name} ({seconds:.1f}s)" for name, seconds in cut.items() if seconds is not None]
        if not said:
            return ""
        return f" -- assumed changed, its change check gave up as too costly to read: {', '.join(said)}"

    def _callees_changing_their_closure(self, tree: ast.AST | None) -> set[str]:
        """The functions *tree* calls by name, outside loop and branch bodies,
        that change their closure (:func:`changes_its_closure`). Past the
        chain `closure_writers_reached` follows, every one of the notebook's,
        with a warning."""
        found, past = closure_writers_reached(tree, self.shell.user_ns)
        if past and found:
            what = (
                f"the statement calls a chain of more than {_CALLEES_FOLLOWED} of your functions, too long for cash "
                "to read whether one of them changes what another's closure holds, so it runs every time"
            )
            fix = "nothing, if the statement is quick; otherwise call the function that does the work directly."
            log_diagnostic(logger, "NOTEBOOK-ANALYSIS-BUDGET", what, fix)
            warn_diagnostic(CashCacheIneffectiveWarning, "NOTEBOOK-ANALYSIS-BUDGET", what, fix)
        return found

    # ------------------------------------------------------------------
    # After execution
    # ------------------------------------------------------------------

    def observe(self, run: StatementRun) -> None:
        """Add the receivers execution was seen mutating to *run*'s outputs.

        Broad-precise mutation observation: for a standalone method call whose
        method is not statically known, compare each candidate receiver's
        content after execution against its pre-statement hash. Runs BEFORE
        capture_and_track so a newly-detected mutation is in the outputs (its
        lineage gets bumped) and skip-caches the statement. The verdict is
        recorded for the upstream simulation, which cannot observe execution.

        A statement of a loop or branch body keeps what it changed out of its
        outputs (the structure owns it) and moves it on for the passes after
        it (``InLoopChanges.moved``). A loop run as one unit that was being
        watched learns what it changed (``loop_watch``).
        """
        self._observe_unit(run)
        body = is_control_body(run.code)
        digests = self._classifier.digests
        digests.begin_settled()
        try:
            self._observe_after(run, body)
        finally:
            run.settled_digests = digests.take_settled()

    def _observe_after(self, run: StatementRun, body: bool) -> None:
        if run.mut_record:
            newly_mutated = self._observe_receivers(run, body)
            self._settle_provisional(run, newly_mutated)
            verdict_hash = run.verdict_hash or run.source_hash
            self.tracking_state.mutation_verdicts[verdict_hash] = set(run.mut_assumed) | newly_mutated
            self._records.persist_mutation_verdict(verdict_hash, self.tracking_state.mutation_verdicts[verdict_hash])
            self._unrecorded.discard(verdict_hash)  # recorded now, for after a reset
        elif run.rewatching:
            self._observe_rewatch(run)
        if body and self._in_loop is not None:
            self._in_loop.note_bindings(run.tree)
            if run.in_place:
                self._in_loop.moved(run.in_place, run.cache_key)

    @staticmethod
    def _settle_provisional(run: StatementRun, newly_mutated: set[str]) -> None:
        """A module a ``set_*`` call was handed names with, when the call was
        seen changing one of them: it set on that name, not on the module
        (``nx.set_node_attributes(G, ...)``), so the module leaves the
        outputs and the reasons. The verdict, which then lists the name and
        not the module, decides the next runs and the simulation alike."""
        settled = {module for module, handed in run.mut_provisional.items() if handed & newly_mutated}
        if not settled:
            return
        run.outputs = run.outputs - settled
        reasons = run.metrics.get("uncacheable_reasons", [])
        if run.mut_provisional_reason in reasons:
            reasons.remove(run.mut_provisional_reason)
        left = sorted(set(run.mut_provisional) - settled)
        if left:
            run.mut_provisional_reason = (
                f"In-place mutation on: {', '.join(left)} (receiver lineage bumped; statement re-executes)"
            )
            reasons.append(run.mut_provisional_reason)
        run.mut_provisional = {m: h for m, h in run.mut_provisional.items() if m not in settled}

    def _observe_rewatch(self, run: StatementRun) -> None:
        """A statement whose verdict is known ran on new inputs, watched for
        what the verdict does not hold (`MutationClassifier.start_rewatch`):
        what it changed now joins the verdict, the outputs and the reasons
        it re-executes, as on the run that learned the verdict."""
        changed = self._classifier.rewatched_changes(run.source_hash) - run.outputs
        if not changed:
            return
        verdicts = self.tracking_state.mutation_verdicts
        verdicts[run.source_hash] = set(verdicts.get(run.source_hash, ())) | changed
        self._records.persist_mutation_verdict(run.source_hash, verdicts[run.source_hash])
        run.outputs = run.outputs | changed
        produced = run.metrics.setdefault("evaluated_vars", [])
        produced.extend(n for n in sorted(changed) if n not in produced)
        changed -= self._store_in_place(run, changed)
        if not changed:
            return
        run.skip_cache = True
        run.metrics.setdefault("uncacheable_reasons", []).append(
            f"In-place mutation on: {', '.join(sorted(changed))} (observed; receiver lineage bumped; statement re-executes)"
        )

    def _observe_receivers(self, run: StatementRun, body: bool) -> set[str]:
        metrics = run.metrics
        newly_mutated = self._classifier.observed_mutations(run.mut_observe, run.verdict_hash or run.source_hash)
        if not newly_mutated:
            return newly_mutated
        if body:
            fresh = newly_mutated - run.outputs - run.in_place
            run.in_place |= newly_mutated - run.outputs
            if fresh:
                run.skip_cache = True
                metrics.setdefault("uncacheable_reasons", []).append(
                    f"In-place mutation on: {', '.join(sorted(fresh))} (observed; statement re-executes)"
                )
            return newly_mutated
        # Estimator-fit receivers (``run.est_fit``) still enter the outputs
        # (lineage bump + fitted value capture) and are still recorded in
        # ``mutation_verdicts`` (so the upstream simulation bumps downstream
        # lineage on a data edit), but they are NOT skip-cached. Every
        # other observed mutation still skip-caches its receiver.
        run.outputs = run.outputs | newly_mutated
        # The metrics hold their own copy of the outputs: without this the
        # badge row would say "Produced -" for ``sc.pp.normalize_total(adata)``
        # on its first run.
        produced = metrics.setdefault("evaluated_vars", [])
        produced.extend(n for n in sorted(newly_mutated) if n not in produced)
        skip_observed = newly_mutated - run.est_fit
        skip_observed -= self._store_in_place(run, skip_observed)
        if skip_observed:
            run.skip_cache = True
            metrics.setdefault("uncacheable_reasons", []).append(
                f"In-place mutation on: {', '.join(sorted(skip_observed))} "
                "(observed; receiver lineage bumped; statement re-executes)"
            )
        return newly_mutated

    def _observe_unit(self, run: StatementRun) -> None:
        """A loop run as one unit whose watch was learning ran: what it
        changed among the names it was watched for is a change it does not
        store, so it is skip-cached for them too."""
        if run.loop_watch is None or self._in_loop is None:
            return
        seen = self._in_loop.finish_watch(run.loop_watch) - run.outputs - run.in_place
        if seen:
            run.in_place |= seen
            run.skip_cache = True
            run.metrics.setdefault("uncacheable_reasons", []).append(
                f"In-place mutation on: {', '.join(sorted(seen))} (observed; statement re-executes)"
            )

    def note_module_state(self, run: StatementRun) -> None:
        """Take in the local modules *run* was seen setting state on, and
        record those it set state on for the simulation.

        One the text did not say (``mylib.put("K", 5)`` doing ``globals()[name]
        = v``, ``s.apply(5)`` doing ``global K`` in a method) is routed as
        `route` routes one it says: the names holding the module are outputs,
        the statement re-executes, and a reload of the module rebuilds it.
        A loop or branch owns its body's, as with any receiver
        (``update_lineage_after_execution``).
        """
        user_ns = self.shell.user_ns
        observed = run.rebound_modules - run.state_modules
        structure = is_control_body(run.code) or _is_structure(run.tree)
        if observed:
            names = state_holders(observed, run.code, user_ns)
            if structure:
                self.tracking_state.structure_module_writes.update(observed)
            else:
                run.outputs = run.outputs | names
                run.state_names = run.state_names | names
                produced = run.metrics.setdefault("evaluated_vars", [])
                produced.extend(n for n in sorted(names) if n not in produced)
            writers = self.tracking_state.module_state_writers
            for module in observed:
                listed = writers.setdefault(module, [])
                if run.code in listed:
                    listed.remove(run.code)
                listed.append(run.code)
            _skip(
                run,
                f"Seen setting state on module: {', '.join(sorted(observed))} "
                "(statement re-executes, so the module has it)",
            )
        if not structure:
            self._records.note_module_state(run.code, run.state_names, run.state_modules | observed)
        if run.process_state:
            self._records.note_process_state(run.code, run.process_state)


def callees_changing_their_closure(tree: ast.AST | None, user_ns: Mapping[str, Any]) -> set[str]:
    """The functions *tree* calls by name, outside loop and branch bodies,
    that change their closure (:func:`changes_its_closure`), and those of
    *user_ns* a notebook function it calls names in turn: ``def setup():
    rebind([0])``, then ``setup()``, rebinds ``rebind``'s cell."""
    return closure_writers_reached(tree, user_ns)[0]


def closure_writers_reached(tree: ast.AST | None, user_ns: Mapping[str, Any]) -> tuple[set[str], bool]:
    """`callees_changing_their_closure`, and whether the chain ran past
    `_CALLEES_FOLLOWED` functions. Past it, every function of *user_ns*
    that changes its closure is taken as reached: ``h299() -> ... -> h0()
    -> rebind([0])`` was served, ``rebind``'s cell left as the last run set
    it."""
    found: set[str] = set()
    seen: set[str] = set()
    todo = list(_called_when_run(tree))
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        if len(seen) >= _CALLEES_FOLLOWED:
            found |= {name for name, value in list(user_ns.items()) if changes_its_closure(value)}
            return found, True
        seen.add(name)
        value = user_ns.get(name)
        # A function, or the functions a dict, list or tuple holds (``HOOKS
        # = {'r': rebind}``, then ``HOOKS['r']([0])``).
        for fn in functions_in(value):
            if changes_its_closure(fn):
                # By its name, or the container's and the names the
                # function it holds is bound to.
                found.add(name)
                if fn is not value:
                    found |= {n for n, v in list(user_ns.items()) if v is fn}
            if fn.__globals__ is user_ns:
                todo.extend(_global_names(fn.__code__))
    return found, False


def _called_when_run(tree: ast.AST | None) -> set[str]:
    """The names *tree* calls by name as it runs, outside loop and branch
    bodies. A loop or branch run as one unit owns what its body changes:
    ``if True: setup()`` calls ``setup``. A ``def`` or ``lambda`` runs only
    its decorators and defaults: ``def h2(): h1()`` calls nothing, where
    following its body made each ``def`` of a chain read the whole chain."""
    if tree is None:
        return set()
    structure = _is_structure(tree)
    found: set[str] = set()
    todo: list[ast.AST] = [tree]
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            todo.extend([*args.defaults, *(d for d in args.kw_defaults if d is not None)])
            if not isinstance(node, ast.Lambda):
                todo.extend(node.decorator_list)
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            found.add(node.func.id)
        if not structure and isinstance(node, _CONTROL_STATEMENTS):
            todo.extend(
                child
                for field, value in ast.iter_fields(node)
                if field not in _CONTROL_BODY_FIELDS
                for child in (value if isinstance(value, list) else [value])
                if isinstance(child, ast.AST)
            )
            continue
        todo.extend(ast.iter_child_nodes(node))
    return found


_CONTROL_STATEMENTS = (ast.For, ast.AsyncFor, ast.While, ast.If, ast.With, ast.AsyncWith, ast.Try)
_CONTROL_BODY_FIELDS = frozenset({"body", "orelse", "finalbody", "handlers"})


#: How many items `functions_in` looks at in all.
_ITEMS_LOOKED_AT = 1000
#: How many levels of holders `functions_in` looks down.
_DEPTH_LOOKED_AT = 3


def functions_in(value: Any) -> list[types.FunctionType]:
    """*value* if a function, or the functions an exact dict, list, tuple or
    ``SimpleNamespace`` holds, down to `_DEPTH_LOOKED_AT` levels
    (``HOOKS = {'a': {'r': rebind}}``), `_ITEMS_LOOKED_AT` items in all."""
    if type(value) is types.FunctionType:
        return [value]
    found: list[types.FunctionType] = []
    level, seen, looked = [value], set(), 0
    for _depth in range(_DEPTH_LOOKED_AT):
        below = []
        for holder in level:
            if id(holder) in seen:
                continue
            seen.add(id(holder))
            kind = type(holder)
            if kind is dict:
                items = list(holder.values())
            elif kind in (list, tuple):
                items = list(holder)
            elif kind is types.SimpleNamespace:
                items = list(vars(holder).values())
            else:
                continue
            looked += len(items)
            if looked > _ITEMS_LOOKED_AT:
                return found
            for item in items:
                if type(item) is types.FunctionType:
                    found.append(item)
                else:
                    below.append(item)
        if not below:
            break
        level = below
    return found


#: How many functions `callees_changing_their_closure` looks at.
_CALLEES_FOLLOWED = 256


def _global_names(code: types.CodeType) -> set[str]:
    """The names *code* and the code nested in it look up: its globals among them."""
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _global_names(const)
    return names


def closure_held_changes(tree: ast.AST | None, user_ns: Mapping[str, Any]) -> set[str]:
    """The variables of *user_ns* bound to an object that a function *tree*
    calls by name changes through its closure: in place, or by handing it
    to a function of the user's that changes it (`source_free_changes`).
    ``put = mk(bag)``, with ``mk`` returning ``lambda x: grow(b, x)``:
    ``put(3)`` changes ``bag``, held in ``put``'s cell ``b``. The call's
    text names only ``put``."""
    held: list[Any] = []
    for name in _called_when_run(tree):
        for fn in functions_in(user_ns.get(name)):
            cells = closure_cells(fn)
            if not cells or not is_user_code_file(fn.__code__.co_filename):
                continue
            try:
                source = own_source(fn)
            except SOURCE_RETRIEVAL_ERRORS:
                continue
            scope = fn.__globals__
            try:
                changed = source_free_changes(source, lambda callee, scope=scope: live_function_source(callee, scope))
            except Exception:  # fails closed: unknown, so each object its closure holds is taken as changed
                logger.debug("could not read what %s changes of its closure", name, exc_info=True)
                changed = set(cells)
            for cell_name in changed & cells.keys():
                try:
                    value = cells[cell_name].cell_contents
                except ValueError:  # an empty cell
                    continue
                if type(value) not in _UNCHANGING_CELLS:
                    held.append(value)
    if not held:
        return set()
    ids = {id(value) for value in held}
    return {
        name
        for name, value in list(user_ns.items())
        if id(value) in ids and not name.startswith("_") and name not in ("In", "Out")
    }


#: What a cell can hold that no call changes in place.
_UNCHANGING_CELLS = frozenset({int, float, complex, str, bytes, bool, type(None), tuple, frozenset})


def sharing_a_cell(writers: set[str], user_ns: Mapping[str, Any]) -> set[str]:
    """The functions of *user_ns* that share a closure cell with one of
    *writers* (or one a dict, list or tuple of them holds), those included:
    what a call of one of them changes."""
    cells = {
        id(cell)
        for name in writers
        for fn in functions_in(user_ns.get(name))
        for cell in attribute_or(fn, "__closure__", None) or ()
    }
    if not cells:
        return set()
    return {
        name
        for name, value in list(user_ns.items())
        if type(value) is types.FunctionType and any(id(cell) in cells for cell in value.__closure__ or ())
    }


_PROCESS_WORDS = {ENVIRON: "environment", CWD: "working directory", REGISTRY: "process's settings"}


def _assigned_into(node: ast.AST) -> set[str]:
    """The names *node* assigns into: the root of an attribute or item it
    assigns, augments or deletes (``p.n += 1``, ``d[k] = v``, ``del a.x``)."""
    names: set[str] = set()
    for sub in walk_tree(node):
        if isinstance(sub, ast.Attribute | ast.Subscript) and isinstance(sub.ctx, ast.Store | ast.Del):
            root = sub.value
            while isinstance(root, ast.Attribute | ast.Subscript):
                root = root.value
            if isinstance(root, ast.Name):
                names.add(root.id)
    return names


def _rebound_names(node: ast.AST) -> set[str]:
    """The names *node* binds or deletes itself, its loop target among them,
    as against the names it only assigns into."""
    names: set[str] = set()
    for sub in walk_tree(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store | ast.Del):
            names.add(sub.id)
        elif isinstance(sub, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(sub.name)
        elif isinstance(sub, ast.alias):
            names.add((sub.asname or sub.name).split(".")[0])
        elif isinstance(sub, ast.Global | ast.Nonlocal):
            names.update(sub.names)
        elif isinstance(sub, ast.ExceptHandler) and sub.name:
            names.add(sub.name)
        elif isinstance(sub, ast.MatchAs | ast.MatchStar) and sub.name:
            names.add(sub.name)
    return names


def rebound_only(tree: ast.Module | None, user_ns: Mapping[str, Any], lineage: Mapping[str, str]) -> frozenset[str]:
    """The names the loop *tree* binds anew on its passes and nothing in it
    can change in place: not assigned into (``a[i] = v``), not changed by
    a call its text decides (``a.append(v)``), not handed to code whose
    effect is unknown (`watch_candidates`). Such a name holding the same
    object after the loop as before it was bound to that object again
    (``actions = session['actions']`` on the same last session), not
    changed through it. Empty for anything but a loop, or when what the
    loop changes cannot be told."""
    if tree is None or len(tree.body) != 1 or not isinstance(tree.body[0], ast.For | ast.AsyncFor | ast.While):
        return frozenset()
    node = tree.body[0]
    bound = _rebound_names(node) - _assigned_into(node)
    if not bound:
        return frozenset()

    def resolve(name: str) -> str | None:
        return live_function_source(name, user_ns)

    def is_module(name: str) -> bool:
        return is_module_name(name, user_ns)

    try:
        changed = control_structure_mutations(
            node,
            lambda name: name in BUILTIN_NAMES and name not in lineage,
            is_module,
            namespace=user_ns,
            resolve_source=resolve,
        )
        handed = watch_candidates(node, user_ns, is_module, resolve)
    except Exception:  # noqa: BLE001 - what the loop changes is unknown: none is exempt
        return frozenset()
    return frozenset(bound - set(changed) - set(handed))


def _storable_name(name: str, user_ns: dict) -> bool:
    """Whether a loop's in-place change of *name* can be stored as its
    output: a variable of the notebook holding a value, not a module, a
    class or a function, whose state the loop's store does not keep."""
    if name not in user_ns:
        return False
    value = user_ns[name]
    return not isinstance(value, type | types.ModuleType | types.FunctionType | types.BuiltinFunctionType)


def _is_structure(tree: ast.Module | None) -> bool:
    """Whether *tree* is one loop or branch, run as one unit."""
    from ..control_structures.common import is_control_structure

    return tree is not None and len(tree.body) == 1 and is_control_structure(tree.body[0])


def _skip(run: StatementRun, reason: str) -> None:
    """Skip-cache *run*, giving *reason*."""
    run.skip_cache = True
    run.metrics["uncacheable_reasons"].append(reason)
