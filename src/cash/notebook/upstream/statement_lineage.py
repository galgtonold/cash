"""One simulated statement: its key, and the lineage of each name it writes.

:class:`StatementLineage` reproduces, for a statement the simulation reaches,
the key and output lineages the runtime would give it. It reads what the
statement reads and writes as the runtime does, builds the key with the same
``compute_cache_key``, forward-propagates the lineages a cache entry recorded
when the entry is still valid, and otherwise computes them with the runtime's
own formula (``lineage_formula``).
"""

from __future__ import annotations

import ast
import logging
import types
from collections import ChainMap, Counter
from collections.abc import Callable, Container, Iterable, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

from cash._user_attrs import attribute_or, instance_of

from ..._clock import perf_counter as _perf_counter
from ...analysis.argument_writers import import_aliases
from ...analysis.ast_util import parse_cached, walk_tree
from ...analysis.callee_effects import closure_call_changes, function_arg_mutations
from ...analysis.code_analyzer import CodeAnalyzer, clean_cell_source, parse_cell_source
from ...analysis.mutation_effects import (
    WATCHED_STRUCTURES,
    StatementEffects,
    attribute_root,
    bound_partial,
    calls_through_bound_methods,
    captured_call_receiver_names,
    cell_bound_methods,
    cell_closure_factories,
    cell_definitions,
    cell_lambdas,
    classify_receivers,
    comprehension_watch_candidates,
    is_module_name,
    live_function_source,
    statement_effects,
)
from ...analysis.namespace_effects import (
    call_argument_names,
    call_arguments,
    callee_handed_globals,
    proven_unchanged,
    rewatch_exempt,
)
from ...control_markers import strip_markers
from ...tracking.file_dep_snapshot import dep_is_fresh
from ...tracking.randomness import (
    advanced_carrier_lineage,
    advanced_rng_lineage,
    drawn_rng_vars,
    hidden_lineage_writes,
    hidden_write_lineage,
    rng_virtual_var,
)
from ...tracking.read_classification import stat_key
from ...value_types import BUILTIN_NAMES
from .._protocols import ShellProtocol
from ..cache_key import CacheKeyContext, compute_cache_key, draw_key, statement_source_hash
from ..callee_reach import helper_seeded_modules, module_state_names
from ..consumables import (
    drawn_stream_inputs,
    is_stream,
    watched_call_receivers,
    with_other_names,
    without_read_handles,
)
from ..effects_record import EffectsRecord, inputs_digest
from ..lineage_formula import (
    binding_source_hash,
    call_time_reads,
    callable_source_component,
    changed_module_environment,
    def_time_names,
    function_identity,
    held_lineage,
    input_lineage,
    key_hidden_reads,
    lineage_hidden_reads,
    module_source_component,
    no_cache_value_component,
    note_function_identity,
    output_lineage,
    recorded_reads_lineage_component,
    seeded_unseen_by,
    setting_output_lineage,
    statement_environment_component,
    take_rng_reads_at_last_draw,
    value_digests_key,
    without_drawn,
)
from ..loop_watch import branch_changes, loop_watch_hash, watch_candidates
from ..pyplot_draws import pyplot_draw_names
from ..recorded_reads import imported_data_component
from ..restored_var import present_holders
from ..run_memo import HeldPaths, file_component_this_run, file_state_this_run, stats_this_run
from ..shared_objects import history_names
from ..stateful_carriers import carrier_kind_from_producer
from ..statement import is_control_body
from ..statement.carrier_advances import reachable_generators
from ..statement.derivation_edges import (
    apply_share_record,
    bound_names,
    bump_derived_lineages,
    edges_among,
    own_share_edges,
    rebound_outputs,
    static_share_edges,
)
from ..statement.lineage import rewritten_by_the_notebook_since
from ..statement.mutation_routing import callees_changing_their_closure, closure_held_changes, sharing_a_cell
from ..tracking_state import TrackingState
from .cache_probe import CacheProbe
from .simulated_callables import SimulatedCallables

if TYPE_CHECKING:
    from ...tracking.function_tracker import FunctionTracker

__all__ = ["StatementLineage", "StatementOutcome", "unbound_builtin"]

logger = logging.getLogger(__name__)

#: The files of statements' outputs, each set with the files of it found
#: where they were recorded and their `stat_key`, across cell runs while
#: the folder watch vouches for them (`StatementLineage._file_hash_component`).
_HELD_FILE_KEYS = HeldPaths(kept=8)

#: Fewer files than this are looked at each time: holding them costs more.
_HOLD_MIN_FILES = 256

#: An entry's metadata not read yet (`_entry_metadata`).
_UNREAD = object()


def unbound_builtin(name: str, variable_lineage: Mapping[str, str], bound: Mapping[str, str] | None = None) -> bool:
    """Is *name* a builtin here: one of `BUILTIN_NAMES` that neither the
    kernel (*variable_lineage*) nor the simulation so far (*bound*) has
    bound? A user's ``max = ...`` or ``id = ...`` is an input like any other,
    as the runtime treats it."""
    return name in BUILTIN_NAMES and name not in variable_lineage and (bound is None or name not in bound)


class StatementOutcome(NamedTuple):
    """What simulating one statement gave."""

    #: The names it writes, including the aliases its write bumps.
    outputs: set[str]
    #: Seconds spent reading its cache entry's metadata.
    lookup_time: float
    #: Whether a file its entry recorded changed since.
    files_stale: bool
    #: ``{path: mtime}`` of the files it depends on.
    file_deps: dict[str, float]
    #: Those of *outputs* it is only taken to change, by a write into an
    #: object no name in its text roots (``StatementEffects.taken_as_changed``).
    taken_as_changed: frozenset[str] = frozenset()


class _CacheLookup(NamedTuple):
    """What a statement's cache entry said about its outputs' lineages."""

    #: The entry was valid and its lineages were taken.
    hit: bool
    lookup_time: float
    files_stale: bool
    file_deps: dict[str, float]
    #: On a miss, the files the entry recorded, for the file component.
    files_to_check: set[str]
    #: On a hit, the aliases the write bumped and the variables stored with
    #: the outputs (``holders``); on a miss, those variables, moved on.
    bumped: set[str]
    #: The generators the entry says the statement drew from
    #: (``StatementCacheMetadata.carriers_advanced``); None when it does not say.
    carriers: list[str] | None = None
    #: Those of ``bumped`` stored with the outputs the entry left as they
    #: were (`keep_held_lineage`).
    kept: frozenset[str] = frozenset()


def _present_file_keys(paths: set[str]) -> tuple[frozenset[str], dict[str, tuple[int, int, int]]]:
    """``(present, keys)``: those of *paths* found where they were recorded,
    and the `stat_key` of each (`stats_this_run`).

    Kept across runs while the folder watch vouches for the files
    (`run_memo.HeldPaths`): a later run looks again only at the files of a
    folder that reported a change since. Below a loop over 50,000 review
    files, each statement over the frame went through all 100,000 paths it
    was read from, a stat or a watch look-up and a key of each: 1.6 s of a
    ``pd.read_csv`` cell on Windows."""
    found = _HELD_FILE_KEYS.find(paths) if len(paths) >= _HOLD_MIN_FILES else None
    if found is not None:
        entry, (present, keys), unsure = found
        if not unsure:
            return present, keys
        current = stats_this_run(unsure)
        keys = dict(keys)
        stats: dict[str, Any] = {}
        for p in unsure:
            resolved, st = current[p]
            if st is not None and resolved == p:
                keys[p] = stat_key(st)
                stats[p] = st
            else:
                keys.pop(p, None)
                stats[p] = None
        if len(keys) != len(present) or not present.issuperset(keys):
            present = frozenset(keys)
        HeldPaths.renew(entry, (present, keys), stats, unsure)
        return present, keys
    # Asked again of an equal set by each statement below the read that runs
    # in the simulation: worked out once per cell run, from the run's stats.
    run = file_state_this_run()
    answers = run.setdefault("present_file_keys", []) if run is not None and len(paths) >= _HOLD_MIN_FILES else None
    if answers:
        n = len(paths)
        for asked, answer in answers:
            if len(asked) == n and asked == paths:
                return answer
    current = stats_this_run(paths)
    keys = {}
    # What `HeldPaths.keep` takes, only when it is offered the set.
    stats: dict[str, Any] | None = (
        {} if len(paths) >= _HOLD_MIN_FILES and _HELD_FILE_KEYS.worth_keeping(paths) else None
    )
    for p in paths:
        resolved, st = current[p]
        # Only a file that is where it was recorded, as before: the
        # relocation fallbacks would put a different path's state in a key.
        # One that is not is held while the watch has it as not there.
        if st is not None and resolved == p:
            keys[p] = stat_key(st)
            if stats is not None:
                stats[p] = st
        elif stats is not None:
            stats[p] = None
    present = frozenset(keys)
    if stats is not None:
        _HELD_FILE_KEYS.keep(paths, (present, keys), stats)
    if answers is not None:
        answers[:] = [*answers[-3:], (frozenset(paths), (present, keys))]
    return present, keys


def _bound_once(notebook_cells: list[str], names: set[str]) -> frozenset[str]:
    """Those of *names* that the cells *notebook_cells* bind once: in one
    place of one statement, by an assignment, a loop, a ``def``, an import
    or any other binding."""
    if not names:
        return frozenset()
    counts = dict.fromkeys(names, 0)
    for code in notebook_cells:
        tree = parse_cell_source(code)
        for node in walk_tree(tree) if tree is not None else ():
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                found = node.id
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                found = node.name
            elif isinstance(node, ast.alias):
                found = node.asname or node.name.split(".")[0]
            elif isinstance(node, ast.arg):
                found = node.arg
            else:
                continue
            if found in counts:
                counts[found] += 1
    return frozenset(name for name, count in counts.items() if count == 1)


class StatementLineage:
    """The key and output lineages of one simulated statement, as the runtime has them.

    What it propagates for an import (the lineage of each bound name) it
    writes to ``TrackingState`` at once, because the next statement's cache
    key reads it.
    """

    def __init__(
        self,
        shell: ShellProtocol,
        tracking_state: TrackingState,
        probe: CacheProbe,
        callables: SimulatedCallables,
        compute_hash_fn: Callable[[Any], str] | None = None,
        function_tracker: FunctionTracker | None = None,
    ) -> None:
        self.shell = shell
        #: The checker's. ``mutation_verdicts`` and
        #: ``observed_rng_statement_draws`` are read from it because the
        #: simulation must reproduce the runtime's key inputs exactly.
        self.tracking_state = tracking_state
        self.probe = probe
        self.callables = callables
        self.compute_hash_fn = compute_hash_fn
        #: The runtime's tracker, so the simulation hashes called functions
        #: and modules exactly as the statement processor does.
        self.function_tracker = function_tracker
        #: The lineage ``_propagate_import_lineage`` last gave each name, so a
        #: later import of that name can replace it -- but not one the runtime set.
        self.propagated_imports: dict[str, str] = {}
        #: ``{name: source}`` of every top-level def in the notebook's cells
        #: (see ``set_notebook_functions``).
        self._notebook_functions: dict[str, str] = {}
        #: ``{name: [attribute, ...]}`` of each top-level ``name =
        #: receiver.method`` across the notebook's cells, in order (see
        #: ``set_notebook_functions``).
        self._notebook_bound_methods: dict[str, list[str]] = {}
        #: ``{name: [call, ...]}`` of each top-level ``name = factory(...)``
        #: across the notebook's cells, in order (see ``set_notebook_functions``).
        self._notebook_factory_calls: dict[str, list[str]] = {}
        #: What the notebook's top-level imports bind, by name (`import_aliases`):
        #: after a restart the kernel holds none of the modules a call is spelt
        #: through (``np.copyto(a, b)``).
        self._notebook_imports: dict[str, str] = {}
        #: The names of ``_notebook_bound_methods`` no statement of the
        #: notebook binds but the one there (see ``set_notebook_functions``).
        self._bound_once: frozenset[str] = frozenset()
        #: The notebook's cells, joined (see ``set_notebook_functions``): a
        #: statement found in them is the notebook's (``in_notebook``).
        self._notebook_text = ""
        #: The cells as the runtime writes their statements, joined: unparsed,
        #: magics as IPython runs them. Built when first needed.
        self._notebook_cells: list[str] = []
        self._notebook_statements: str | None = None
        #: How many top-level statements of the cells have each text, in
        #: `_statement_form` (``made_above``). Built when first needed.
        self._statement_counts: Counter[str] | None = None
        #: Lineages the simulation gave a variable that holds a random
        #: generator: one bound by a call that makes one, and each lineage a
        #: draw moved it on to. After a restart the namespace has no
        #: generator to look at, and a draw no record describes is assumed
        #: from these (see ``_advanced_carriers``).
        self._generator_lineages: set[str] = set()
        #: The edges as the statements simulated so far leave them
        #: (``SimulationResult.share_edges``), while a forward simulation
        #: walks; None outside one, where the runtime's own are read.
        self.walk_edges: dict[str, set[str]] | None = None
        #: The trace of the statements simulated so far
        #: (``SimulationResult.trace``), while a forward simulation walks:
        #: what stands above the statement keyed (``made_above``). None
        #: outside one.
        self.walk_trace: list | None = None

    @property
    def edges(self) -> dict[str, set[str]]:
        """The derivation edges a simulated statement bumps through: the
        walk's (`walk_edges`), else the runtime's."""
        return self.walk_edges if self.walk_edges is not None else self.tracking_state.derivation_edges

    def share_record(self, stmt_code: str, tree: ast.AST | None) -> frozenset[tuple[str, str]]:
        """The edges *stmt_code* linked when it last ran: this session's
        record, else an earlier kernel's, kept in ``share_edge_records`` once
        read; else, for a statement no run has recorded, what its text says
        (`static_share_edges`)."""
        source_hash = statement_source_hash(stmt_code)
        known = self.tracking_state.share_edge_records
        recorded = known.get(source_hash)
        if recorded is not None:
            return recorded
        recorded = self.probe.share_edges(source_hash) if self.probe.cash_instance else None
        if recorded is not None:
            known.setdefault(source_hash, recorded)
            return recorded
        return static_share_edges(tree, self._function_source, self.shell.user_ns)

    def share_record_at(self, stmt_code: str, entry: Mapping[str, str]) -> frozenset[tuple[str, str]] | None:
        """The edges a run of *stmt_code* that read *entry* linked
        (``TrackingState.share_edge_records_at``), or None."""
        key = (statement_source_hash(stmt_code), tuple(sorted(entry.items())))
        found = self.tracking_state.share_edge_records_at.get(key)
        if found is None:
            self.tracking_state.note_share_record_miss(key)
        return found

    def relink(
        self,
        stmt_code: str,
        tree: ast.AST | None,
        rebound: set[str],
        bound: Container[str],
        own: frozenset[tuple[str, str]] | None = None,
    ) -> None:
        """Leave the walk's edges as running *stmt_code* left the runtime's:
        drop those of the names it binds afresh (*rebound*), then add the
        ones its run here linked (*own*, from its entry), else the last run
        of its text (`share_record`), between names *bound* when it runs,
        as a hit does. Outside a walk, nothing."""
        edges = self.walk_edges
        if edges is None or is_control_body(stmt_code):
            return
        if own is None:
            own = self.share_record(stmt_code, tree)
        apply_share_record(edges, rebound, own, bound)

    # -- What a statement reads and writes ------------------------------------

    def set_notebook_functions(self, notebook_cells: list[str]) -> None:
        """Take the source of every top-level ``def`` across *notebook_cells*.

        Resolves from cell SOURCE (not ``inspect.getsource``, which has no
        linecache entry under nbclient) so ``function_arg_mutations`` can analyse
        a called function's body during the headless simulation. Later same-name
        defs win (last definition), matching the runtime namespace. A cell's
        magics are stripped first, as the simulation reads every cell.
        """
        self._notebook_text = "\n".join(notebook_cells)
        self._notebook_cells = list(notebook_cells)
        self._notebook_statements = None
        self._statement_counts = None
        sources: dict[str, str] = {}
        bound: dict[str, list[str]] = {}
        made: dict[str, list[str]] = {}
        imported: dict[str, str] = {}
        for code in notebook_cells:
            sources.update(cell_definitions(code, (ast.FunctionDef, ast.AsyncFunctionDef)))
            # A lambda bound to a name, as its source: the line binding it,
            # as ``inspect`` gives the runtime a lambda's.
            sources.update(cell_lambdas(code))
            imported.update(import_aliases(parse_cell_source(code)))
            for name, attribute in cell_bound_methods(code):
                bound.setdefault(name, []).append(attribute)
            for name, call in cell_closure_factories(code):
                made.setdefault(name, []).append(call)
        self._notebook_functions = sources
        self._notebook_bound_methods = bound
        self._notebook_factory_calls = made
        self._notebook_imports = imported
        self._bound_once = _bound_once(notebook_cells, {name for name, found in bound.items() if len(found) == 1})

    @property
    def notebook_functions(self) -> Mapping[str, str]:
        """``{name: source}`` of every top-level def in the notebook's cells."""
        return self._notebook_functions

    def _function_source(self, name: str) -> str | None:
        """Source of function *name* for the headless mutation analysis.

        Cell-defined functions have no ``linecache`` entry under nbclient, so
        they come from the notebook's cell text. A function imported from a
        ``.py`` file is not in the cell text; it resolves as the runtime
        resolves it, so an imported helper that mutates its argument is seen by
        both engines.
        """
        source = self._notebook_functions.get(name)
        if source is not None:
            return source
        return live_function_source(name, self.shell.user_ns)

    def _mutation_verdict(self, source_hash: str) -> set[str] | None:
        """The runtime's verdict on a bare method call: this session's, else
        an earlier kernel's, kept in ``mutation_verdicts`` once read (the
        runtime overwrites it when the statement runs again)."""
        verdict = self.tracking_state.mutation_verdicts.get(source_hash)
        if verdict is not None:
            return verdict
        verdict = self.probe.mutation_verdict(source_hash)
        if verdict is not None:
            self.tracking_state.mutation_verdicts.setdefault(source_hash, verdict)
        return verdict

    def function_source(self, name: str) -> str | None:
        """Source of function *name*, as the simulation reads it (`_function_source`)."""
        return self._function_source(name)

    def loop_watch_changes(
        self,
        node: ast.AST,
        virtual_modules: set[str],
        inputs_changed: Callable[[], bool] | None = None,
        unseen_out: set[str] | None = None,
    ) -> set[str]:
        """What the loop *node* changed through code its text cannot decide
        (``loop_watch``): what the runtime recorded when it ran this loop
        source, this session or an earlier one; before it has, every name
        the loop hands to such code. A ``with`` block is watched the same
        way; an ``if`` or ``try`` is moved by what its statements were seen
        changing (:meth:`branch_verdict_changes`).

        The record only says what earlier runs changed: on other inputs
        (*inputs_changed*) the loop may change a name it never changed
        before (it first ran on no items), which the runtime then sees as
        it runs it. So such a run counts every name the loop hands straight
        to such code; at worst a reader below is planned again and hits.
        Not one no call of the loop can change (`proven_unchanged`): a
        source of the user's that leaves it alone, or the rule kept for a
        scikit-learn estimator's ``fit``. Those names, beyond the record,
        are added to *unseen_out*."""
        if isinstance(node, (ast.If, ast.Try)):
            return self.branch_verdict_changes(node, virtual_modules)
        if not isinstance(node, WATCHED_STRUCTURES):
            return set()
        verdict = self._mutation_verdict(loop_watch_hash(ast.unparse(node)))
        user_ns = self.shell.user_ns
        candidates = set(
            watch_candidates(
                node, user_ns, lambda name: is_module_name(name, user_ns, virtual_modules), self._function_source
            )
        )
        if verdict is None:
            return candidates
        # As the runtime reads it (``InLoopChanges.open_watch``): only what
        # is still a candidate.
        verdict = set(verdict) & candidates
        unseen = candidates - set(verdict)
        if unseen:
            tree = ast.Module(body=[node], type_ignores=[])
            unseen -= rewatch_exempt(tree, user_ns, self._function_source)
            # What no call of the loop can change, by the source of the
            # user's own code or the rules kept for a few popular libraries
            # (`proven_unchanged`); what earlier runs saw is no proof.
            unseen -= proven_unchanged(tree, unseen, user_ns, self._function_source)
        if unseen and inputs_changed is not None and inputs_changed():
            if unseen_out is not None:
                unseen_out |= unseen
            return unseen | set(verdict)
        return set(verdict)

    def branch_verdict_changes(self, node: ast.AST, virtual_modules: set[str]) -> set[str]:
        """What the statements, loops and ``with`` blocks in the branches of
        the ``if`` or ``try`` *node* change through calls the text cannot
        decide, as the runtime recorded them (``branch_changes``), as its
        lineage update for the structure reads them."""
        user_ns = self.shell.user_ns
        return branch_changes(
            node,
            self._mutation_verdict,
            user_ns,
            lambda name: is_module_name(name, user_ns, virtual_modules),
            self._function_source,
        )

    def recorded_mutations(self, stmt_code: str) -> set[str] | None:
        """What the runtime recorded *stmt_code* changing in place when it
        ran it (``mutation_verdicts``, else an earlier kernel's); None when it
        recorded nothing."""
        return self._mutation_verdict(statement_source_hash(stmt_code))

    def _mutation_receivers(
        self,
        stmt_code: str,
        tree: ast.Module,
        virtual_modules: set[str] | None = None,
        inputs_changed: Callable[[set[str]], bool] | None = None,
    ) -> set[str]:
        """Names *tree*'s calls change in place, decided as the runtime decides
        them (``classify_receivers``).

        The runtime's verdict for the statement is read from this session, else
        from the backend (an earlier kernel). *virtual_modules* names modules
        the simulation bound but the kernel does not hold yet: after a restart
        ``pd.set_option(...)`` must still read as a module call, not as an
        unknown method that bumps ``pd`` for every reader.
        """
        user_ns = self.shell.user_ns

        def load_verdict() -> set[str] | None:
            return self._mutation_verdict(statement_source_hash(stmt_code))

        # Call arguments: the live ones the runtime watches, and, after a
        # restart, the ones not live yet, whose recorded verdict is all there
        # is to go on (`heapq.heapify(xs)` must replay before `xs[0]`).
        # Likewise the receivers of a method call whose result is bound
        # (`history = net.fit(X)`), which the runtime fingerprints too.
        arguments = (
            call_arguments(tree, user_ns, self._function_source)
            | watched_call_receivers(tree, user_ns)
            | frozenset(
                name
                for name in comprehension_watch_candidates(
                    tree,
                    user_ns,
                    lambda name: is_module_name(name, user_ns, virtual_modules or ()),
                    self._function_source,
                )
                if not is_stream(user_ns.get(name))
            )
            | {
                n
                for n in call_argument_names(tree)
                | captured_call_receiver_names(tree)
                | callee_handed_globals(tree, user_ns, self._function_source)
                if n not in user_ns
            }
        )
        classes = classify_receivers(
            tree,
            user_ns,
            load_verdict,
            arguments=arguments,
            virtual_modules=virtual_modules or (),
            imported=self._notebook_imports,
        )
        # The simulation cannot watch the statement run: an undecided
        # receiver is assumed to change, an undecided argument not to.
        mutated = set(classes.mutated | classes.unknown_receivers)
        if inputs_changed is not None and load_verdict() is not None:
            # The verdict holds what earlier runs changed; on new inputs the
            # runtime watches again what it does not hold
            # (`MutationClassifier.start_rewatch`), and may see it change.
            fresh = classify_receivers(
                tree,
                user_ns,
                lambda: None,
                arguments=arguments,
                virtual_modules=virtual_modules or (),
                imported=self._notebook_imports,
            )
            unseen = (fresh.unknown_receivers | fresh.unknown_args) - mutated
            if unseen:
                unseen -= rewatch_exempt(tree, user_ns, self._function_source)
                unseen -= proven_unchanged(tree, unseen, user_ns, self._function_source)
            # What the statement changes itself (`clf` in `clf.fit(X, y)`)
            # always differs from what the kernel holds after it ran: only
            # the rest says whether it runs on new inputs.
            if unseen and inputs_changed(mutated):
                mutated |= unseen
        return mutated

    def _bound_method_receivers(self, stmt_code: str, tree: ast.Module, virtual_modules: set[str] | None) -> set[str]:
        """The receivers *tree* changes by calling a bound method kept under
        a name: ``put(3)`` below ``put = bag.append`` changes ``bag``, as
        ``bag.append(3)`` does; below ``put = partial(push, bag)``, as
        ``push(bag, 3)`` does. The call's text names only ``put``; the
        runtime sees ``bag`` change as it runs (`EffectsRecord`), and the
        simulation, with no run to go by (a fresh kernel), reads the
        notebook's ``put = bag.append``, taken only while the walk's edges
        still link ``put`` to what it holds: rebound since, it holds another
        object. The call spelt out is decided by the receiver rules and
        the runtime's verdict on it, an undecided receiver assumed to
        change, as ``bag.append(3)`` is, and
        by what a function of the notebook's it reaches changes of what it
        is handed (`function_arg_mutations`)."""
        known = self._notebook_bound_methods
        if not known:
            return set()
        bound: dict[str, str] = {}
        for node in walk_tree(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in known):
                continue
            name = node.func.id
            linked = self.edges.get(name, ())
            for attribute in reversed(known[name]):
                parsed = parse_cached(attribute)
                if parsed is None or not parsed.body or not isinstance(parsed.body[0], ast.Expr):
                    continue
                value = parsed.body[0].value
                if bound_partial(value) is not None:
                    # A partial links no edge to what it holds, at run time
                    # either: taken when nothing else in the notebook binds
                    # the name.
                    if name in self._bound_once:
                        bound[name] = attribute
                    break
                if attribute_root(value) in linked:
                    bound[name] = attribute
                    break
        spelt = calls_through_bound_methods(tree, bound)
        if spelt is None:
            return set()
        # What the runtime saw the call change, read off the call spelt out
        # as here (`MutationRouting._as_called`), else undecided.
        classes = classify_receivers(
            spelt,
            self.shell.user_ns,
            lambda: self._mutation_verdict(statement_source_hash(stmt_code)),
            arguments=(),
            virtual_modules=virtual_modules or (),
            imported=self._notebook_imports,
        )
        try:
            handed = function_arg_mutations(spelt, self._function_source)
        except Exception:  # noqa: BLE001 - fails closed: the call's receivers still count; what the callee changes of its arguments is then the runtime's to see
            handed = frozenset()
        return set(classes.mutated | classes.unknown_receivers | handed) - {
            name for name in handed if is_module_name(name, self.shell.user_ns, virtual_modules or ())
        }

    def _closure_call_changes(
        self, tree: ast.Module, virtual_modules: set[str] | None, bound_above: Mapping[str, str] | None
    ) -> set[str]:
        """The variables *tree* changes by calling a function a factory of
        the notebook's made: ``put(3)`` below ``put = mk(bag)``, with ``mk``
        returning ``lambda x: b.append(x)``, changes ``bag``. The call's text
        names only ``put``, and after a restart, or in a fresh kernel, there
        is no function to ask what it holds; the runtime sees ``bag`` change
        as it runs (`EffectsRecord`). Read from every ``put = ...(...)`` of
        the notebook: which one the name holds here is not known, and a
        call taken to change what it does not costs a run, never a value
        (`closure_call_changes`)."""
        known = self._notebook_factory_calls
        if not known:
            return set()
        stored = {
            node.id for node in walk_tree(tree) if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
        }
        called = {
            node.func.id
            for node in walk_tree(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in known
            and node.func.id not in stored
        }
        changed: set[str] = set()
        for name in called:
            for call in known[name]:
                try:
                    changed |= closure_call_changes(call, self._function_source)
                except Exception:  # noqa: BLE001 - fails closed: unknown, so each variable the factory is handed is taken as changed
                    nodes = list(walk_tree(parse_cached(call) or ast.Module(body=[], type_ignores=[])))
                    callees = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
                    changed |= {node.id for node in nodes if isinstance(node, ast.Name) and id(node) not in callees}
        if not changed:
            return set()
        user_ns = self.shell.user_ns
        simulated = _SimulatedVariables(bound_above or {}, virtual_modules or set())
        return {
            name
            for name in changed
            if not is_module_name(name, user_ns, virtual_modules or ()) and (name in user_ns or name in simulated)
        }

    def reads_writes(
        self,
        stmt_code: str,
        tree: ast.Module | None,
        virtual_modules: set[str],
        virtual_lineage: Mapping[str, str] | None = None,
        bound_above: Mapping[str, str] | None = None,
    ) -> tuple[StatementEffects, set[str], set[str]]:
        """*stmt_code*'s effects, and what it reads and writes, as its key sees them.

        The same analysis the runtime's ``_analyze_and_hash`` runs, with the
        notebook's cell text as the source of called functions: the two
        engines must agree on what a statement reads and writes, or they mint
        different keys. A bare method call (``lst.append(x)``) or a bare call
        to a helper that mutates its argument has no Store target, so the
        receivers the runtime treats as mutated are writes too. The globals a
        callee writes (``effects.callee_globals``) are left to the caller.

        Whether a name a called function changes is a variable of the
        notebook's is asked of what the simulation bound above the statement
        (*bound_above*, else *virtual_lineage*) as of the kernel's namespace:
        after a restart the kernel holds none of them.
        """
        if bound_above is None:
            bound_above = virtual_lineage
        effects = statement_effects(
            stmt_code,
            tree,
            namespace=self.shell.user_ns,
            resolve_source=self._function_source,
            control_body=is_control_body(stmt_code),
            virtual_modules=virtual_modules,
            simulated=_SimulatedVariables(bound_above or {}, virtual_modules),
        )
        inputs, outputs = set(effects.inputs), set(effects.outputs)
        if tree is not None:
            outputs |= self._mutation_receivers(
                stmt_code,
                tree,
                virtual_modules,
                None
                if virtual_lineage is None
                else lambda changed: self._inputs_moved(inputs - outputs - changed, virtual_lineage, stmt_code),
            )
            outputs |= effects.arg_mutations
            outputs |= self._bound_method_receivers(stmt_code, tree, virtual_modules)
            outputs |= self._closure_call_changes(tree, virtual_modules, bound_above)
        if not is_control_body(stmt_code):
            # A statement that sets state on a local module changes the
            # module, as the runtime routes it (``MutationRouting.route``).
            outputs |= self.module_state_outputs(stmt_code)
            # One that calls a function changing its closure changes every
            # function sharing that cell, as the runtime routes it.
            writers = callees_changing_their_closure(tree, self.shell.user_ns)
            if writers:
                outputs |= sharing_a_cell(writers, self.shell.user_ns)
            # And the variables bound to what a callee's closure holds and
            # it changes (``put(3)`` below ``put = mk(bag)``), as the
            # runtime routes them.
            outputs |= closure_held_changes(tree, self.shell.user_ns)
            # One that draws through pyplot changes the current figure and
            # axes, as the runtime took them (``pyplot_draws``).
            drawn = self.pyplot_draw_outputs(stmt_code, tree)
            outputs |= drawn
            inputs |= drawn
            # What its runs were seen to change that its text does not say,
            # where no object is left to ask (`EffectsRecord`).
            outputs |= self._changed_as_recorded(stmt_code, tree, bound_above)
        # Nor IPython's history it does not bind, as the runtime takes it
        # (`history_names`).
        outputs -= history_names(outputs - set(effects.outputs), self.shell.user_ns)
        return effects, inputs, outputs

    def effects_record(self, stmt_code: str) -> EffectsRecord | None:
        """What the runs of *stmt_code* were seen to change: this session's
        record, else an earlier kernel's, else None."""
        source_hash = statement_source_hash(stmt_code)
        record = self.tracking_state.effects_records.get(source_hash)
        if record is None and self.probe.cash_instance is not None:
            record = self.probe.effects(source_hash)
        return record

    def _changed_as_recorded(
        self, stmt_code: str, tree: ast.Module | None, bound_above: Mapping[str, str] | None
    ) -> frozenset[str]:
        """The variables a run of *stmt_code* changed besides those its text
        binds: of the run that read the inputs its text names at the
        lineages the simulation gives them here (*bound_above*, else the
        kernel's), else of every run on record."""
        record = self.effects_record(stmt_code)
        if record is None or not record.runs:
            return frozenset()
        live = self.tracking_state.variable_lineage
        entry: dict[str, str] = {}
        for name in CodeAnalyzer.analyze_code_block(stmt_code, tree=tree)[0]:
            lineage = bound_above.get(name) if bound_above is not None else None
            if lineage is None:
                lineage = live.get(name)
            if lineage is not None:
                entry[name] = lineage
        return record.changed(inputs_digest(entry))

    def _inputs_moved(self, inputs: set[str], virtual_lineage: Mapping[str, str], stmt_code: str = "") -> bool:
        """Whether the simulation gives one of *inputs* another lineage than
        each set the statement ran with in this kernel
        (``statement_entry_history``), else than the one the kernel holds
        it with: the statement then runs on inputs it did not run on. A name
        with no lineage there (after a restart) says nothing either way.

        Every set, not the last: ``voting_clf.score(X_test, y_test)`` ran in
        two cells of E8, on two fits. Asked against the second, the first
        ran on inputs it never had, took ``X_test`` and ``y_test`` for
        changed, and every cell below re-ran the cells above it."""
        helds: list[Mapping[str, str]] = list(self.tracking_state.statement_entry_history.get(stmt_code, ()))
        if not helds:
            last = self.tracking_state.statement_entry_lineages.get(stmt_code)
            helds = [self.tracking_state.variable_lineage if last is None else last]
        return all(
            any(name in virtual_lineage and name in held and virtual_lineage[name] != held[name] for name in inputs)
            for held in helds
        )

    def pyplot_draw_outputs(self, stmt_code: str, tree: ast.AST | None) -> frozenset[str]:
        """The names *stmt_code* changed by drawing through pyplot when the
        runtime last ran it; else, where it has not, the names bound to the
        current figure and axes now (`pyplot_draw_names`)."""
        source_hash = statement_source_hash(stmt_code)
        known = self.tracking_state.pyplot_draw_outputs
        recorded = known.get(source_hash)
        if recorded is not None:
            return recorded
        # An earlier kernel's record: after a restart pyplot holds no figure
        # to find them on (``pyplot_draws_key``).
        recorded = self.probe.pyplot_draws(source_hash) if self.probe.cash_instance else None
        if recorded is not None:
            known.setdefault(source_hash, recorded)
            return recorded
        return pyplot_draw_names(tree, self.shell.user_ns)

    def module_state_outputs(self, stmt_code: str) -> frozenset[str]:
        """The names that see the state of a local module *stmt_code* sets
        state on, as the runtime routed them when it last ran it
        (`recorded_module_state`); else what its text says now
        (``module_state_names``)."""
        recorded = self.recorded_module_state(stmt_code)
        if recorded is not None:
            return recorded[0]
        return module_state_names(stmt_code, self.shell.user_ns)

    def recorded_module_state(self, stmt_code: str) -> tuple[frozenset[str], frozenset[str]] | None:
        """``(names, modules)`` of the local modules *stmt_code* set state on
        when it last ran: this session's record, else an earlier kernel's,
        kept in ``module_state_outputs`` once read (the runtime overwrites it
        when the statement runs again); None when neither has one.

        The text alone cannot say it where the module is not loaded (after a
        restart ``mylib.configure(5)`` reads as a call of a module function),
        nor where only running it showed it (``globals()[name] = v``); and
        it names the holders the namespace had then, not the ones it has
        now, as the runtime's outputs did."""
        source_hash = statement_source_hash(stmt_code)
        known = self.tracking_state.module_state_outputs
        recorded = known.get(source_hash)
        if recorded is not None:
            return recorded
        recorded = self.probe.module_state(source_hash) if self.probe.cash_instance else None
        if recorded is not None:
            known.setdefault(source_hash, recorded)
            if recorded[1] and not recorded[0]:
                # No name of the notebook saw the module: nothing rebuilds it
                # (``UpstreamChecker`` reports it while the statement has not
                # run in this kernel).
                self.tracking_state.unheld_module_state.setdefault(source_hash, (stmt_code, recorded[1]))
        return recorded

    def is_unbound_builtin(self, name: str, bound: Mapping[str, str] | None = None) -> bool:
        """``unbound_builtin`` against the kernel's lineages."""
        return unbound_builtin(name, self.tracking_state.variable_lineage, bound)

    # -- Keys and lineages -----------------------------------------------------

    def key_context(self, virtual_lineage: Mapping[str, str], virtual_modules: set[str]) -> CacheKeyContext:
        """The ``compute_cache_key`` context for a statement simulated with
        *virtual_lineage* and *virtual_modules*."""
        return CacheKeyContext(
            variable_lineage=self.tracking_state.variable_lineage,
            user_ns=self.shell.user_ns,
            function_tracker=self.function_tracker,
            virtual_lineage=virtual_lineage,
            virtual_modules=virtual_modules,
            compute_hash_fn=self.compute_hash_fn,
            virtual_callables=self.callables.by_lineage,
            reads=self.tracking_state.reads,
            in_notebook=self.in_notebook,
            made_above=self.made_above,
        )

    def made_above(self, code: str) -> bool:
        """Whether the statement *code* stands above the one the forward
        simulation keys now: what it changed is what a run from the top
        reads there (``recorded_reads.choose``)."""
        trace = self.walk_trace
        if not trace:
            return False
        statement = _statement_form(code)
        if not statement:
            return False
        above = sum(1 for entry in trace if _statement_form(entry.stmt_code) == statement)
        if not above:
            return False
        # The same text at or below the statement keyed too (``m.v =
        # next(it)`` in a cell above the reader and one below it): which of
        # them made the change cannot be told, so it is not taken for the
        # one above.
        if self._statement_counts is None:
            counts: Counter[str] = Counter()
            for cell in self._notebook_cells:
                tree = parse_cached(self._as_run(cell))
                for node in tree.body if tree is not None else ():
                    counts[_statement_form(ast.unparse(node))] += 1
            self._statement_counts = counts
        return self._statement_counts[statement] <= above

    def in_notebook(self, code: str) -> bool:
        """Whether the statement *code* is written in one of the notebook's
        cells: a change it made to the environment or a module is the
        notebook's own, not one made from outside it."""
        statement = strip_markers(code).strip()
        if not statement:
            return False
        if statement in self._notebook_text:
            return True
        # The runtime keys the unparsed statement: ``os.environ['MODE'] =
        # 'b'`` for a cell holding ``os.environ["MODE"] = "b"``, and
        # ``get_ipython().run_line_magic('env', 'MODE=b')`` for ``%env``.
        if self._notebook_statements is None:
            self._notebook_statements = "\n".join(self._as_run(cell) for cell in self._notebook_cells)
        return statement in self._notebook_statements

    def _as_run(self, cell: str) -> str:
        """*cell*'s statements as the runtime writes them, or "" when it does
        not parse."""
        transform = attribute_or(self.shell, "transform_cell", None)
        try:
            text = transform(cell) if callable(transform) else clean_cell_source(cell)
            return ast.unparse(ast.parse(text))
        except Exception:  # noqa: BLE001 - fails closed: IPython's transform of arbitrary text
            tree = parse_cell_source(cell)
            return ast.unparse(tree) if tree is not None else ""

    def _input_lineages(
        self, stmt_code: str, inputs: set[str], virtual_lineage: dict[str, str], virtual_modules: set[str]
    ) -> dict[str, str]:
        """Each input's lineage (``lineage_formula.input_lineage``), with the
        simulation's own lineages in front of the recorded ones, by name."""
        input_lineages_all: dict[str, str] = {}
        for inp in sorted(inputs):
            if inp in {"get_ipython", "__builtins__"}:
                continue
            lineage = input_lineage(
                inp,
                self.shell.user_ns,
                (virtual_lineage, self.tracking_state.variable_lineage),
                compute_hash=self.compute_hash_fn,
                function_tracker=self.function_tracker,
                code=stmt_code,
                virtual_modules=virtual_modules,
            )
            if lineage:
                input_lineages_all[inp] = lineage
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[LINEAGE_DEBUG] %s... inputs %s -> %s",
                stmt_code[:50],
                sorted(inputs),
                [ln[:12] + "..." for ln in input_lineages_all.values()],
            )
        return input_lineages_all

    def read_as_last_run(self, stmt_code: str, inputs: Iterable[str], virtual_lineage: dict[str, str]) -> None:
        """Give each of *inputs* that nothing above binds the version
        *stmt_code* read when it last ran (`_read_before_its_producer`)."""
        for name in sorted(inputs):
            read = self._read_before_its_producer(name, stmt_code, virtual_lineage)
            if read is not None:
                virtual_lineage[name] = read

    def _read_before_its_producer(self, name: str, stmt_code: str, virtual_lineage: Mapping[str, str]) -> str | None:
        """The version of *name* the statement *stmt_code* read when it last
        ran, when no statement above it binds *name* and the kernel's
        version is one a statement of the notebook made since: the cell
        binds it again itself (``lines = lines2`` below ``for line in
        lines``) or a cell below does (the cell that reads the file, saved
        below the one that splits what it read).

        Nothing above can give such a name, so the kernel's value stands in
        for what a run from the top would hold there. The kernel's CURRENT
        version is what the statement made of it, though, not what it read:
        valued by it, ``lines2 = []`` and the split loop above were taken as
        stale before every cell below, re-run, and the re-run moved ``lines``
        on again, so the loop and everything built from ``lines`` ran again
        before each reader, 15-225 s a cell. A version a statement outside
        the notebook made (a deleted cell, an edit not saved) is no part of
        the run from the top and is still read as the kernel holds it.
        """
        if name in virtual_lineage:
            return None
        state = self.tracking_state
        current = state.variable_lineage.get(name)
        read = (state.statement_entry_lineages.get(stmt_code) or {}).get(name)
        if current is None or read is None or read == current:
            return None
        made_by = state.executed_cell_codes.get(name)
        if made_by is None or not self.in_notebook(made_by):
            return None
        return read

    def output_lineages(
        self,
        source_hash: str,
        input_lineages_all: list[str],
        file_hash_component: str,
        inputs: set[str],
        outputs: set[str],
        stmt_code: str,
        tree: ast.Module | None = None,
        virtual_lineage: dict[str, str] | None = None,
        no_cache_values: dict[str, str] | None = None,
        recorded_reads: str | None = None,
        virtual_modules: set[str] | None = None,
        input_lineage_map: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """The lineage of each output of a simulated statement.

        *no_cache_values* are the value digests a ``no-cache`` statement
        recorded when it last ran, read back so the simulation reaches the
        lineage the runtime recorded; *recorded_reads* the same for the
        environment and the data of the user's modules it read
        (``recorded_reads_lineage_component``).

        Built by the runtime's own formula (``lineage_formula``), one output at
        a time as the runtime does: a module-source component belongs to the
        name that came from the module.

        A callee that is only a simulated def contributes its digest as the
        live function would (``SimulatedCallables.source_hashes``).

        *input_lineage_map* names the lineages of *input_lineages_all*: a
        module set by a setting that is the same when run again
        (``setting_output_lineage``) is given its lineage from them.
        """
        function_tracker = self.function_tracker
        user_ns = self.shell.user_ns
        func_component = self._func_component(
            def_time_names(stmt_code, inputs, user_ns, virtual_modules or (), virtual_lineage or ()), virtual_lineage
        )
        environment = statement_environment_component(stmt_code, user_ns) if recorded_reads is None else recorded_reads
        lineages: dict[str, str] = {}
        for out in outputs:
            value = user_ns.get(out)
            components = (
                file_hash_component,
                func_component,
                module_source_component(function_tracker, value, out, stmt_code, tree)
                + imported_data_component(
                    self.tracking_state.reads,
                    stmt_code,
                    out,
                    as_run=False,
                    in_notebook=self.in_notebook,
                    made_above=self.made_above,
                ),
                changed_module_environment(out, value, stmt_code, environment, virtual_modules or ()),
                no_cache_value_component(no_cache_values, out),
            )
            own_hash = binding_source_hash(source_hash, stmt_code, out)
            setting = None
            if input_lineage_map is not None:
                setting = setting_output_lineage(
                    out,
                    value,
                    stmt_code,
                    input_lineage_map,
                    lambda others, components=components, own_hash=own_hash: output_lineage(
                        own_hash, others, *components
                    ),
                    virtual_modules or (),
                )
            lineages[out] = setting or output_lineage(own_hash, input_lineages_all, *components)
        return lineages

    def _func_component(self, inputs: set[str], virtual_lineage: Mapping[str, str] | None) -> str:
        """The source digests of the callables among *inputs*, as the runtime
        folds them (``callable_source_component``); a callee that is only a
        simulated def contributes its digest as the live function would
        (``SimulatedCallables.source_hashes``)."""
        function_tracker = self.function_tracker
        user_ns = self.shell.user_ns
        try:
            func_component = callable_source_component(function_tracker, inputs, user_ns)
            virtual = self.callables.source_hashes(inputs, virtual_lineage or {})
            if virtual and function_tracker is not None:
                hashes = function_tracker.get_callable_source_hashes(inputs, user_ns)
                hashes.update(virtual)
                func_component = ":" + ":".join(f"{k}:{v}" for k, v in sorted(hashes.items()))
        except (TypeError, ValueError, AttributeError):
            logger.debug("[UPSTREAM] Failed to compute function source hashes for capture")
            func_component = ""
        return func_component

    def _note_function_identities(
        self,
        stmt_code: str,
        inputs: set[str],
        lineage_by_out: Mapping[str, str],
        virtual_lineage: dict[str, str],
        virtual_modules: set[str],
        cache_key: str,
    ) -> None:
        """For a plain ``def`` keyed *cache_key*, record its function's
        identity as the runtime does (``lineage_formula.note_function_identity``)."""
        body_only = call_time_reads(stmt_code, self.shell.user_ns, virtual_modules)
        if not body_only:
            return
        def_time = self._input_lineages(
            stmt_code, (inputs | lineage_hidden_reads(stmt_code)) - body_only, virtual_lineage, virtual_modules
        )
        func_component = self._func_component(
            def_time_names(stmt_code, inputs, self.shell.user_ns, virtual_modules, virtual_lineage), virtual_lineage
        )
        for lineage in lineage_by_out.values():
            note_function_identity(
                lineage,
                stmt_code,
                statement_source_hash(stmt_code),
                [function_identity(h) for h in def_time.values()],
                func_component,
                self.shell.user_ns,
                self.tracking_state,
                cache_key,
            )

    # -- Files -----------------------------------------------------------------

    def _session_file_deps(self, outputs: set[str]) -> set[str]:
        """Return file dependencies from the current session for *outputs*."""
        file_deps: set[str] = set()
        executed_file_deps = self.tracking_state.executed_file_deps
        for out in outputs:
            file_deps.update(executed_file_deps.get(out, ()))
        return file_deps

    @staticmethod
    def _file_hash_component(file_deps_to_check: set[str], stmt_file_deps: dict[str, tuple[int, int, int]]) -> str:
        """The file component of a statement's lineage when the runtime's own
        record of what it read is not available: the files its outputs depend
        on, valued by the runtime's formula (``compute_file_hash_component``).

        Also updates stmt_file_deps with the current `stat_key` of tracked files.
        """
        if not file_deps_to_check:
            return ""
        present, keys = _present_file_keys(file_deps_to_check)
        stmt_file_deps.update(keys)
        return file_component_this_run(present) if present else ""

    # -- Imports ---------------------------------------------------------------

    def _bound_modules(self, outputs: set[str], tree: ast.Module | None, stmt_code: str = "") -> set[str]:
        """The names an import statement binds to a MODULE.

        ``import x`` always binds one. ``from m import name`` usually binds a
        function or a constant, and the runtime's key builder decides by the
        value (``is_module_like``): a function goes in as an input with its
        source hash. Counting every imported name as a module would give
        ``df = clean(raw)`` a different key in the simulation, so the
        simulation would never find that statement's entry.

        A name not bound yet is answered by what the statement bound when it
        last ran (``CacheProbe.import_bindings``), and without that record
        counts as a module.
        """
        if tree is None:
            return set(outputs)
        from_bound = {
            alias.asname or alias.name for node in tree.body if isinstance(node, ast.ImportFrom) for alias in node.names
        }
        user_ns = self.shell.user_ns
        recorded = self.probe.import_bindings(stmt_code) if stmt_code and (from_bound - set(user_ns)) else {}

        def is_module(out: str) -> bool:
            if out in user_ns:
                return instance_of(user_ns[out], types.ModuleType)
            if out in recorded:
                return bool(recorded[out].get("module"))
            return True

        return {out for out in outputs if out not in from_bound or is_module(out)}

    def _propagate_import_lineage(self, outputs: set[str], lineage_by_out: dict[str, str]) -> None:
        """Record the lineage of each name an import binds in ``variable_lineage``.

        Done at once so that ``compute_cache_key`` finds the module in
        ``variable_lineage`` for the next statement and includes it in the
        module component, as the runtime does.
        """
        # Every name the import binds, not only modules: an import the runtime
        # SKIPPED leaves its names without a lineage otherwise, and a statement
        # reading one is then not cached ("input variable missing lineage").
        # A lineage put there for an EARLIER import of the name is replaced:
        # `import os, sys` in the cell that turns cash on (it runs uncached) and
        # `import sys` in the next. After a restart the second never runs
        # (`sys` is bound), and `sys` must still carry the second's lineage,
        # which is the one the session before keyed everything with.
        for out in outputs:
            if out not in lineage_by_out:
                continue
            held = self.tracking_state.variable_lineage.get(out)
            if held is None or held == self.propagated_imports.get(out):
                self.tracking_state.lineage.record(out, lineage_by_out[out])
                self.propagated_imports[out] = lineage_by_out[out]
                logger.debug(
                    "[LINEAGE_DEBUG] Propagated module '%s' lineage to variable_lineage: %s...",
                    out,
                    lineage_by_out[out][:12],
                )

    # -- Forward propagation from the cache ------------------------------------

    def _take_cached_lineages(
        self,
        stmt_code: str,
        outputs: set[str],
        inputs: set[str],
        virtual_lineage: dict[str, str],
        is_import: bool,
        output_lineages: dict[str, str],
        moved: set[str] | frozenset[str] = frozenset(),
        kept: set[str] | frozenset[str] = frozenset(),
        before: dict[str, frozenset[str]] | None = None,
    ) -> set[str]:
        """Take a valid cache entry's *output_lineages* into *virtual_lineage*,
        and return the aliases the write bumps. The variables in *moved* are
        the entry's holders, moved on already (`_move_holders`): not bumped
        again, as the runtime's hit does not bump them. *before* are the
        edges before the statement linked its own (`edges_among`)."""
        logger.debug("[UPSTREAM] Forward propagating cached lineages for %s...", stmt_code[:30])
        for var, h in output_lineages.items():
            virtual_lineage[var] = h
        # Even on a cache hit, replay the derivation-alias bump so a mutation of
        # a base/frame (its own lineage restored from cache here) still bumps its
        # live-alias derivatives. Same skip-inputs rule and
        # deterministic formula as the runtime and the miss path. Bumped vars are
        # threaded back so the caller can union them into ``outputs``.
        bumped = bump_derived_lineages(
            self.edges,
            virtual_lineage,
            outputs,
            inputs,
            record=lambda t, h: virtual_lineage.__setitem__(t, h),
            present=lambda t: True,
            skip=moved,
            kept=kept,
            code=stmt_code,
            before=before,
        )
        if is_import:
            for out in outputs:
                if out not in self.tracking_state.variable_lineage:
                    lineage_val = output_lineages.get(out)
                    if lineage_val:
                        # Recorded now: later statements' cache keys read it.
                        self.tracking_state.lineage.record(out, lineage_val)
                        logger.debug(
                            "[LINEAGE_DEBUG] Propagated module '%s' lineage (from cache): %s...",
                            out,
                            lineage_val[:12],
                        )
        return bumped

    def _bound(self, virtual_lineage: dict[str, str]) -> Container[str]:
        """The names bound when the simulated statement runs: in the
        namespace now, or made by a statement simulated before it."""
        return ChainMap(virtual_lineage, self.shell.user_ns)

    def _holders_current(self, holders: Mapping[str, str], virtual_lineage: Mapping[str, str]) -> bool:
        """Whether each variable an entry stores with its outputs has the
        lineage it had when the entry was written, as the runtime checks
        before it restores the entry (``CacheFreshnessChecker``)."""
        recorded = self.tracking_state.variable_lineage
        return all(virtual_lineage.get(name, recorded.get(name)) == before for name, before in holders.items())

    def _move_holders(
        self, holders: Mapping[str, str], cache_key: str, virtual_lineage: dict[str, str], kept: set[str]
    ) -> set[str]:
        """Move on the lineage of each of *holders* from where it is now
        (``held_lineage``), as the runtime does; the names moved. Those the
        statement leaves as they were (`keep_held_lineage`) go in *kept*."""
        moved = set()
        recorded = self.tracking_state.variable_lineage
        for name in holders:
            before = virtual_lineage.get(name, recorded.get(name))
            if before is not None:
                virtual_lineage[name] = held_lineage(name, before, cache_key)
                moved.add(name)
                if virtual_lineage[name] == before:
                    kept.add(name)
        return moved

    def _lookup_cached_lineages(
        self,
        stmt_code: str,
        cache_key: str,
        outputs: set[str],
        inputs: set[str],
        virtual_lineage: dict[str, str],
        is_import: bool,
        metadata: dict | None | object = _UNREAD,
        before: dict[str, frozenset[str]] | None = None,
    ) -> _CacheLookup:
        """Forward-propagate lineages from *cache_key*'s entry when it is valid.
        *metadata* is the entry's, when the caller read it already; *before*,
        the edges before the statement linked its own.

        A hit takes the entry's output lineages. A miss -- no entry, no
        lineages, or a file the entry recorded has changed -- returns the
        files the entry recorded, for the caller's file component.
        """
        lookup_time = 0.0
        files_stale = False
        carriers = None
        stmt_file_deps: dict[str, tuple[int, int, int]] = {}
        files_to_check: set[str] = set()
        held: set[str] = set()
        kept: set[str] = set()

        if not self.probe.cash_instance:
            return _CacheLookup(False, lookup_time, files_stale, stmt_file_deps, files_to_check, set())

        # What the runtime last did under this key this session decides which
        # variables stored with the outputs it moved on (``held_with``);
        # without that, the entry's record of them does.
        session_held = self.tracking_state.held_with.get(cache_key)
        try:
            logger.debug("[UPSTREAM] Virtual lookup Key: %s", cache_key)

            t_lookup = _perf_counter()
            if metadata is _UNREAD:
                metadata = self.probe.metadata(cache_key)
            lookup_time = _perf_counter() - t_lookup

            if metadata:
                carriers = metadata.get("carriers_advanced")
                hist_files = self.probe.entry_files(metadata)
                output_lineages = metadata.get("output_lineages", {})
                files_valid = not hist_files or self.probe.files_fresh(hist_files, memo_key=cache_key)
                if not files_valid and rewritten_by_the_notebook_since(
                    self.tracking_state, cache_key, self._stale_paths(hist_files)
                ):
                    # Changed by the notebook's own write after this read
                    # (`rewritten_by_the_notebook_since`): what it read stands.
                    files_valid = True
                # As the runtime: one not bound when the statement runs holds
                # nothing (`present_holders`), nor is it moved on.
                holders = present_holders(metadata.get("holders") or {}, self._bound(virtual_lineage))
                if session_held is not None:
                    moved = session_held
                else:
                    moved = holders if metadata.get("holders_moved") else {}

                if files_valid and output_lineages and self._holders_current(holders, virtual_lineage):
                    # The variables stored with the outputs move on as the
                    # runtime moves them (`apply_held_var`), from where they
                    # were before the statement; then what changed through an
                    # alias, past them, as the runtime's hit does.
                    held = self._move_holders(moved, cache_key, virtual_lineage, kept)
                    bumped = self._take_cached_lineages(
                        stmt_code, outputs, inputs, virtual_lineage, is_import, output_lineages, held, kept, before
                    )
                    bumped |= held
                    hit_file_deps = CacheProbe.stat_file_deps(hist_files)
                    return _CacheLookup(True, lookup_time, False, hit_file_deps, set(), bumped, carriers)

                if not files_valid:
                    files_stale = True
                elif moved:
                    # A holder changed: the runtime runs the statement, which
                    # finds the same holders and moves them on from where
                    # they are now.
                    held |= self._move_holders(moved, cache_key, virtual_lineage, kept)

                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "[UPSTREAM] Forward prop aborted. files_valid=%s, output_lineages keys=%s",
                        files_valid,
                        list(output_lineages.keys()) if output_lineages else "None/Empty",
                    )

                if hist_files:
                    files_to_check.update(hist_files.keys())
                    stmt_file_deps.update(CacheProbe.stat_file_deps(hist_files))
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "[UPSTREAM] Found historical file deps (validation failed/skipped): %s",
                            list(hist_files.keys()),
                        )
            elif session_held:
                # An entry it cannot see (evicted) whose run or hit moved the
                # variables stored with its outputs on this session.
                held |= self._move_holders(session_held, cache_key, virtual_lineage, kept)
        except (KeyError, TypeError, OSError, ValueError) as e:
            logger.debug("[UPSTREAM] Virtual lookup failed: %s", e)

        return _CacheLookup(
            False, lookup_time, files_stale, stmt_file_deps, files_to_check, held, carriers, frozenset(kept)
        )

    def _entry_metadata(self, cache_key: str) -> dict | None | object:
        """The metadata of *cache_key*'s entry, read once for the statement
        (`_lookup_cached_lineages` takes it); `_UNREAD` when it could not be
        read, for the lookup to try again as it always did.

        For an entry gone since the runtime restored the statement from it
        this session (evicted, or dropped as no faster than its compute),
        the metadata it was restored with (`TrackingState.restored_entries`):
        the outputs hold what that restore gave them, checked against the
        files it recorded as a stored entry is. Built afresh, their lineage
        took the files they inherited, which no run of the statement makes,
        and the cells below rebuilt them as stale."""
        if not self.probe.cash_instance:
            return None
        try:
            found = self.probe.metadata(cache_key)
        except (KeyError, TypeError, OSError, ValueError):
            return _UNREAD
        if found is None:
            return self.tracking_state.restored_entries.get(cache_key)
        return found

    @staticmethod
    def _stale_paths(hist_files: Mapping[str, Any]) -> list[str]:
        """The paths of *hist_files* that are no longer as recorded."""
        run = file_state_this_run()
        memo = run["memo"] if run is not None else None
        return [path for path, recorded in hist_files.items() if not dep_is_fresh(path, recorded, memo)[1]]

    # -- One statement ---------------------------------------------------------

    def apply(
        self,
        stmt_code: str,
        virtual_lineage: dict[str, str],
        virtual_modules: set[str] | None = None,
        occurrence_index: int = 0,
        own_edges: frozenset[tuple[str, str]] | None = None,
    ) -> StatementOutcome:
        """Simulate *stmt_code*: update *virtual_lineage* and *virtual_modules*
        with what it binds, and return what it wrote.

        *occurrence_index* is the zero-based occurrence of the same statement
        text within its cell, which the runtime's key counts. *own_edges* are
        the edges a run with these inputs linked (`share_record_at`), when
        no entry says.
        """
        held = self.callables.held_defs(virtual_lineage)
        outcome = self._apply(stmt_code, virtual_lineage, virtual_modules, occurrence_index, own_edges)
        if held:
            # A call of a ``@cash.cache`` function, or ``f.tag = 1``, moves
            # the name's lineage; it still holds the same function (`carry_defs`).
            self.callables.carry_defs(held, virtual_lineage, bound_names(parse_cached(stmt_code)))
        return outcome

    def _apply(
        self,
        stmt_code: str,
        virtual_lineage: dict[str, str],
        virtual_modules: set[str] | None,
        occurrence_index: int,
        own_edges: frozenset[tuple[str, str]] | None,
    ) -> StatementOutcome:
        """:meth:`apply`, but for the functions it keeps under a moved lineage."""
        try:
            if virtual_modules is None:
                virtual_modules = set()

            tree = parse_cached(stmt_code)
            effects, inputs, outputs = self.reads_writes(stmt_code, tree, virtual_modules, virtual_lineage)
            self.read_as_last_run(stmt_code, inputs, virtual_lineage)
            _apply_deletes(tree, virtual_lineage, virtual_modules)

            is_import = stmt_code.strip().startswith(("import ", "from "))
            if is_import:
                virtual_modules.update(self._bound_modules(outputs, tree, stmt_code))

            # RNG state is a hidden lineage variable: a draw reads it,
            # a seed produces it. Kept out of the plain ``inputs``.
            hidden_reads = key_hidden_reads(stmt_code, self.tracking_state)
            take_rng_reads_at_last_draw(self.tracking_state, stmt_code, hidden_reads, virtual_lineage)
            hidden_writes = hidden_lineage_writes(stmt_code) | self._helper_seed_writes(stmt_code, virtual_lineage)

            # A bare ``seed()`` carries no output, so it would return below before
            # recording its hidden variable. Compute its key (a seed is not a
            # draw, so no hidden read) and write the variable first.
            if hidden_writes and not outputs:
                seed_key = self._key(stmt_code, inputs, outputs, virtual_lineage, virtual_modules, occurrence_index)
                for var in hidden_writes:
                    virtual_lineage[var] = hidden_write_lineage(seed_key)

            # The globals a CALLEE writes join ``outputs`` so the
            # simulated lineage is bumped with the same source-based formula
            # the runtime uses. The runtime ALSO skip-caches such a statement;
            # that half is runtime-only.
            outputs = outputs | effects.callee_globals

            # The RNG streams it draws from move on once it ran, from its key
            # with the lineages before it (`StatementProcessor._advance_rng`).
            drawn = drawn_rng_vars(
                hidden_reads, stmt_code, ChainMap(virtual_lineage, self.tracking_state.variable_lineage)
            )
            draw_key = (
                self._key(stmt_code, inputs | hidden_reads, outputs, virtual_lineage, virtual_modules, occurrence_index)
                if drawn and not is_control_body(stmt_code)
                else None
            )
            seeded_unseen = self._seeded_unseen(
                stmt_code, draw_key, inputs | hidden_reads, outputs, virtual_lineage, virtual_modules, occurrence_index
            )

            if not outputs:
                # A bare call can still keep what it is handed on a class
                # (``boxes[0].hold(d)``): the edges its run linked, as there
                # (`StatementProcessor._link_inputs_kept_by`).
                self.relink(stmt_code, tree, set(), ChainMap(virtual_lineage, self.shell.user_ns), own=own_edges)
                # A bare call can still draw from a generator it is handed
                # (`print(draw(0, rng))`), which moves the generator's lineage.
                advanced = self._advance_carriers_without_outputs(
                    stmt_code, inputs, hidden_reads, virtual_lineage, virtual_modules, occurrence_index
                )
                self._advance_rng(drawn, draw_key, virtual_lineage)
                virtual_lineage.update(seeded_unseen)
                return StatementOutcome(advanced, 0.0, False, {})

            # Its outputs are bound when its edges are linked, as after a
            # hit's restore (`_apply_writes`).
            bound = ChainMap(dict.fromkeys(outputs), virtual_lineage, self.shell.user_ns)
            rebound = rebound_outputs(outputs, inputs, tree, self.shell.user_ns)

            outcome = self._apply_writes(
                stmt_code,
                tree,
                inputs,
                outputs,
                hidden_reads,
                hidden_writes,
                is_import,
                virtual_lineage,
                virtual_modules,
                occurrence_index,
                (rebound, bound),
                own_edges,
            )
            self._advance_rng(drawn, draw_key, virtual_lineage)
            virtual_lineage.update(seeded_unseen)
            if effects.taken_as_changed:
                return outcome._replace(taken_as_changed=effects.taken_as_changed & outcome.outputs)
            return outcome
        except (KeyError, TypeError, ValueError, OSError) as e:
            logger.error("[UPSTREAM] Error simulating statement '%s...': %s", stmt_code[:20], e)
            raise

    def _helper_seed_writes(self, stmt_code: str, virtual_lineage: Mapping[str, str]) -> set[str]:
        """The RNG variables *stmt_code* writes by calling a notebook function
        that seeds (``set_seed(42)``), as the runtime's ``record_seeds``."""
        try:
            modules = helper_seeded_modules(
                stmt_code, self.shell.user_ns, lambda name: self.callables.def_source(name, virtual_lineage)
            )
        except (SyntaxError, ValueError, AttributeError, RecursionError, TypeError):
            return set()
        return {rng_virtual_var(m) for m in modules}

    def _seeded_unseen(
        self,
        stmt_code: str,
        draw_key: str | None,
        inputs: set[str],
        outputs: set[str],
        virtual_lineage: dict[str, str],
        virtual_modules: set[str],
        occurrence_index: int,
    ) -> Mapping[str, str]:
        """The RNG lineages the runtime adopted after *stmt_code*, keyed as
        here, ran or was served: a seed set inside a function it called
        (``random.seed`` in a ``functools.cache`` helper it filled), which
        no statement spells and the runtime takes from where the stream
        stood (`StatementRandomness.adopt_seeds_set_by`). Empty when it
        never ran in this kernel so: the stream then moves as a draw moves
        it, as before.

        Under a key no run of it recorded (an edited helper it calls),
        where it leaves a stream another key's run seeded is not known
        here: the stream moves on from this key, as a draw moves it. A run
        that seeded before it drew is not in the draw ledger
        (`_record_hidden_draws`), so nothing else moves the stream, and a
        draw below, keyed on the lineage the old run adopted, was served
        the value drawn after the old seed."""
        if is_control_body(stmt_code):
            return {}
        recorded = seeded_unseen_by(self.tracking_state, stmt_code)
        if not recorded:
            return {}
        key = draw_key or self._key(stmt_code, inputs, outputs, virtual_lineage, virtual_modules, occurrence_index)
        adopted = recorded.get(key)
        if adopted:
            return adopted
        seeded = {var for lineages in recorded.values() for var in lineages}
        return {var: advanced_rng_lineage(key, var) for var in sorted(seeded)}

    @staticmethod
    def _advance_rng(drawn: set[str], draw_key: str | None, virtual_lineage: dict[str, str]) -> None:
        """Give each RNG variable in *drawn* the lineage the draw keyed
        *draw_key* leaves it at (``advanced_rng_lineage``)."""
        if draw_key is None:
            return
        for var in drawn:
            virtual_lineage[var] = advanced_rng_lineage(draw_key, var)

    def _key(
        self,
        stmt_code: str,
        inputs: set[str],
        outputs: set[str],
        virtual_lineage: dict[str, str],
        virtual_modules: set[str],
        occurrence_index: int,
    ) -> str:
        """*stmt_code*'s cache key, built by the runtime's ``compute_cache_key``."""
        cache_key, _, _, _, _ = compute_cache_key(
            stmt_code,
            inputs,
            ctx=self.key_context(virtual_lineage, virtual_modules),
            outputs=outputs,
            occurrence_index=occurrence_index,
        )
        return cache_key

    def _apply_writes(
        self,
        stmt_code: str,
        tree: ast.Module | None,
        inputs: set[str],
        outputs: set[str],
        hidden_reads: set[str],
        hidden_writes: set[str],
        is_import: bool,
        virtual_lineage: dict[str, str],
        virtual_modules: set[str],
        occurrence_index: int,
        relinked: tuple[set[str], Container[str]] = (set(), ()),
        own_edges: frozenset[tuple[str, str]] | None = None,
    ) -> StatementOutcome:
        """Give each of *outputs* its lineage: the cache entry's when it is
        valid, else the runtime's formula's. First the edges as its run left
        them (`relink`, with *relinked*'s names bound afresh and bound),
        before what it changed in place moves the names that share an
        object with it."""
        input_lineage_map = self._input_lineages(
            stmt_code,
            def_time_names(
                stmt_code,
                inputs | lineage_hidden_reads(stmt_code),
                self.shell.user_ns,
                virtual_modules,
                virtual_lineage,
            ),
            virtual_lineage,
            virtual_modules,
        )
        input_lineages_all = list(input_lineage_map.values())
        cache_key = self._key(
            stmt_code, inputs | hidden_reads, outputs, virtual_lineage, virtual_modules, occurrence_index
        )

        # Combined seed+draw statement (has an output): record its hidden
        # write AFTER its key, matching the runtime's ordering.
        for var in hidden_writes:
            virtual_lineage[var] = hidden_write_lineage(cache_key)

        metadata = self._entry_metadata(cache_key)
        own = own_share_edges(metadata)
        if own is None:
            own = own_edges if own_edges is not None else self.share_record_at(stmt_code, {"": cache_key})
        # Before it links its own, as the runtime takes them: an edge it makes
        # moves no input on (`bump_derived_lineages`).
        before = edges_among(self.edges, inputs | outputs)
        self.relink(stmt_code, tree, *relinked, own=own)

        file_deps_to_check = self._session_file_deps(outputs)
        lookup = self._lookup_cached_lineages(
            stmt_code, cache_key, outputs, inputs, virtual_lineage, is_import, metadata, before
        )

        # The generators it draws from move on, as the runtime moves them on
        # after the run or the hit (`carrier_advances`).
        advanced = self._advanced_carriers(stmt_code, lookup.carriers, inputs, outputs, virtual_lineage)
        for name in advanced:
            virtual_lineage[name] = advanced_carrier_lineage(draw_key(cache_key), name)
            self._generator_lineages.add(virtual_lineage[name])

        if lookup.hit:
            # A ``def`` whose entry gave its function the lineage: the
            # function's identity, which a key reading it takes, is noted as
            # on a miss. After a restart nothing else noted it, so a call of
            # the function keyed on its whole lineage instead and missed --
            # once the ``def`` was slow enough (or the machine busy enough)
            # to be stored at all.
            self._note_function_identities(
                stmt_code,
                inputs,
                {out: virtual_lineage[out] for out in outputs if out in virtual_lineage},
                virtual_lineage,
                virtual_modules,
                cache_key,
            )
            # Union derivation-bumped vars so this cached mutation statement
            # is still recorded as a producer of the aliased base.
            self._note_made_generators(stmt_code, outputs, virtual_lineage)
            # What holds a generator it drew from moves through its edges,
            # past what the hit moved already, as the runtime's hit moves it.
            carried = (
                bump_derived_lineages(
                    self.edges,
                    virtual_lineage,
                    advanced,
                    inputs,
                    record=lambda t, h: virtual_lineage.__setitem__(t, h),
                    present=lambda t: True,
                    skip=lookup.bumped,
                    code=stmt_code,
                    before=before,
                )
                if advanced
                else set()
            )
            outputs = outputs | lookup.bumped | advanced | carried
            self._register_callables(stmt_code, tree, virtual_lineage, is_import)
            return StatementOutcome(outputs, lookup.lookup_time, False, lookup.file_deps)

        stmt_file_deps = lookup.file_deps
        file_deps_to_check.update(lookup.files_to_check)
        own_reads = self.tracking_state.statement_file_reads.get(cache_key)
        if own_reads is not None:
            # The runtime hashed the files THIS statement read -- not the
            # ones its outputs inherited -- with compute_file_hash_component.
            # Same files, same function: an unchanged file gives the
            # runtime's lineage, a changed one a different lineage.
            file_hash_component = file_component_this_run(
                *own_reads, self.tracking_state.statement_probes.get(cache_key)
            )
            # The inherited files' keys still go to the outcome; their
            # component, which this one replaces, is not built: below a
            # read of 13,000 photos each statement that ran built it anew
            # before every cell, 2 s on Windows, for nothing.
            if file_deps_to_check:
                stmt_file_deps.update(_present_file_keys(file_deps_to_check)[1])
        else:
            file_hash_component = self._file_hash_component(file_deps_to_check, stmt_file_deps)

        source_hash = statement_source_hash(stmt_code)
        no_cache_values = self.tracking_state.no_cache_values.get(
            value_digests_key(source_hash, input_lineage_map, occurrence_index)
        )
        lineage_by_out = self.output_lineages(
            source_hash,
            # Less the streams its run drew from, as the runtime left them out.
            without_drawn(input_lineage_map, no_cache_values),
            file_hash_component,
            inputs,
            outputs,
            stmt_code,
            tree,
            virtual_lineage,
            no_cache_values=no_cache_values,
            recorded_reads=recorded_reads_lineage_component(
                self.tracking_state,
                cache_key,
                stmt_code,
                self.shell.user_ns,
                outputs,
                as_last_run=True,
                simulated=virtual_lineage,
            ),
            virtual_modules=virtual_modules,
            input_lineage_map=input_lineage_map,
        )
        _log_lineage_calc(stmt_code, source_hash, input_lineages_all, file_hash_component, lineage_by_out)
        self._note_function_identities(stmt_code, inputs, lineage_by_out, virtual_lineage, virtual_modules, cache_key)

        virtual_lineage.update(lineage_by_out)
        self._note_made_generators(stmt_code, outputs, virtual_lineage)
        written = outputs | advanced
        outputs = written | lookup.bumped
        self._register_callables(stmt_code, tree, virtual_lineage, is_import)

        # Mirror the runtime derivation-alias bump: when
        # a base/frame is mutated in place, bump its live-alias derivatives.
        # The simulator cannot observe ``.base`` / ``.obj`` identity, so it
        # only REPLAYS the runtime-recorded edge map with the SAME
        # skip-inputs rule and the SAME deterministic derived-hash formula,
        # keeping runtime and simulation byte-identical. No live namespace,
        # so every edge target counts as present. Union bumped vars into
        # ``outputs`` so the reexecution planner records THIS statement as a
        # producer of the aliased base and reschedules it on an isolated
        # re-run (the base's own cache is the stale pre-mutation value).
        bumped = bump_derived_lineages(
            self.edges,
            virtual_lineage,
            written,
            inputs,
            record=lambda t, h: virtual_lineage.__setitem__(t, h),
            present=lambda t: True,
            skip=lookup.bumped,
            kept=lookup.kept,
            code=stmt_code,
            before=before,
        )
        outputs = outputs | bumped

        # The next statement's key must find an imported module's lineage in
        # ``variable_lineage``, or it leaves the module out of its module
        # component and disagrees with the runtime's key.
        if is_import:
            self._propagate_import_lineage(outputs, lineage_by_out)

        return StatementOutcome(outputs, lookup.lookup_time, lookup.files_stale, stmt_file_deps)

    def _note_made_generators(self, stmt_code: str, outputs: set[str], virtual_lineage: Mapping[str, str]) -> None:
        """Remember the lineages *stmt_code* gave its *outputs* when its code
        makes a random generator (``rng = np.random.default_rng(42)``)."""
        if carrier_kind_from_producer(stmt_code) not in _GENERATOR_KINDS:
            return
        for name in outputs:
            if name in virtual_lineage:
                self._generator_lineages.add(virtual_lineage[name])

    def _recorded_draws(self, stmt_code: str) -> frozenset[str] | None:
        """The generators *stmt_code* drew from when it last ran: this
        session's record, else an earlier kernel's, kept in
        ``carrier_advances`` once read (the runtime overwrites it when the
        statement runs again). None when neither says."""
        source_hash = statement_source_hash(stmt_code)
        recorded = self.tracking_state.carrier_advances.get(source_hash)
        if recorded is not None:
            return recorded
        recorded = self.probe.carrier_advances(source_hash) if self.probe.cash_instance else None
        if recorded is not None:
            self.tracking_state.carrier_advances.setdefault(source_hash, recorded)
        return recorded

    def _reachable_generators(self, inputs: set[str], virtual_lineage: Mapping[str, str]) -> set[str]:
        """The generators a statement reading *inputs* can draw from: the live
        ones, and those not live yet whose simulated lineage is a generator's."""
        user_ns = self.shell.user_ns
        dead = {
            name for name in inputs if name not in user_ns and virtual_lineage.get(name) in self._generator_lineages
        }
        return reachable_generators(inputs, user_ns, self.tracking_state.variable_lineage) | dead

    def _drawn_streams(self, stmt_code: str, inputs: set[str], outputs: set[str]) -> set[str]:
        """The iterators and streams *stmt_code* reads from, which move as a
        generator does (``drawn_stream_inputs``, as the runtime finds them)."""
        drawn = drawn_stream_inputs(parse_cached(stmt_code), inputs, outputs, self.shell.user_ns)
        if not drawn:
            return set()
        found = with_other_names(drawn, self.shell.user_ns, self.tracking_state.variable_lineage) - outputs
        return set(without_read_handles(found, self.shell.user_ns))

    def _advanced_carriers(
        self,
        stmt_code: str,
        in_entry: list[str] | None,
        inputs: set[str],
        outputs: set[str],
        virtual_lineage: Mapping[str, str],
    ) -> set[str]:
        """The variables holding a generator that *stmt_code* draws from.

        As its cache entry recorded them (*in_entry*: the runtime moves those
        on after a hit), else as its last run saw them (this session's, or an
        earlier kernel's record: a cheap draw has no entry). A statement never
        seen run is assumed to draw from every generator it can reach: when it
        does not, the simulation only re-runs something it could have kept.
        """
        if is_control_body(stmt_code):
            return set()
        recorded = in_entry
        if recorded is None:
            recorded = self._recorded_draws(stmt_code)
        if recorded is None:
            recorded = self._reachable_generators(inputs, virtual_lineage) | self._drawn_streams(
                stmt_code, inputs, outputs
            )
        return set(recorded) - outputs

    def _advance_carriers_without_outputs(
        self,
        stmt_code: str,
        inputs: set[str],
        hidden_reads: set[str],
        virtual_lineage: dict[str, str],
        virtual_modules: set[str],
        occurrence_index: int,
    ) -> set[str]:
        """:meth:`_advanced_carriers` for a statement that binds nothing, with
        their new lineages written into *virtual_lineage*. Keyed only when it
        reads a generator, or its last run drew from one."""
        if is_control_body(stmt_code) or not inputs:
            return set()
        recorded = self._recorded_draws(stmt_code)
        if recorded is not None and not recorded:
            return set()
        if (
            recorded is None
            and not self._reachable_generators(inputs, virtual_lineage)
            and not self._drawn_streams(stmt_code, inputs, set())
        ):
            return set()
        cache_key = self._key(
            stmt_code, inputs | hidden_reads, set(), virtual_lineage, virtual_modules, occurrence_index
        )
        try:
            metadata = self.probe.metadata(cache_key) if self.probe.cash_instance else None
        except (KeyError, TypeError, ValueError, OSError, AttributeError):
            metadata = None
        in_entry = metadata.get("carriers_advanced") if metadata else None
        advanced = self._advanced_carriers(stmt_code, in_entry, inputs, set(), virtual_lineage)
        for name in advanced:
            virtual_lineage[name] = advanced_carrier_lineage(draw_key(cache_key), name)
            self._generator_lineages.add(virtual_lineage[name])
        return advanced

    def _register_callables(
        self, stmt_code: str, tree: ast.Module | None, virtual_lineage: dict[str, str], is_import: bool
    ) -> None:
        """Remember a def, or what an import bound, for later statements' keys."""
        self.callables.register_def(stmt_code, tree, virtual_lineage)
        if is_import:
            self.callables.register_imports(tree, virtual_lineage, stmt_code)


#: The kinds ``carrier_kind_from_producer`` gives a random generator.
_GENERATOR_KINDS = frozenset({"numpy Generator", "random.Random"})


class _SimulatedVariables:
    """The names a simulation holds as variables: each it has a lineage for
    that it did not bind to a module. A container to ask, not a set built
    for every statement."""

    __slots__ = ("_lineage", "_modules")

    def __init__(self, lineage: Mapping[str, str], modules: set[str] | frozenset[str]) -> None:
        self._lineage = lineage
        self._modules = modules

    def __contains__(self, name: object) -> bool:
        return name in self._lineage and name not in self._modules


def _apply_deletes(tree: ast.Module | None, virtual_lineage: dict[str, str], virtual_modules: set[str]) -> None:
    """Drop the names a bare-name ``del x`` in *tree* removes.

    Modelled as a namespace removal so the position-scoped liveness check
    downstream reconstructs an above-the-del consumer's inputs. Only
    ``ast.Name`` targets remove a lineage entry; ``del d[k]`` / ``del
    obj.attr`` are container mutations (``MutationVisitor.visit_Delete``), so
    they must NOT pop the base's lineage.
    """
    if tree is None:
        return
    for node in tree.body:
        if not isinstance(node, ast.Delete):
            continue
        for tgt in node.targets:
            if isinstance(tgt, ast.Name):
                virtual_lineage.pop(tgt.id, None)
                virtual_modules.discard(tgt.id)


def _log_lineage_calc(
    stmt_code: str,
    source_hash: str,
    input_lineages_all: list[str],
    file_hash_component: str,
    lineage_by_out: dict[str, str],
) -> None:
    """Debug-log how a statement's output lineages were computed."""
    if not logger.isEnabledFor(logging.DEBUG):
        return
    logger.debug("[LINEAGE_CALC] Statement: %s...", stmt_code[:40])
    logger.debug("[LINEAGE_CALC]   source_hash: %s...", source_hash[:16])
    logger.debug(
        "[LINEAGE_CALC]   sorted(input_lineages_all): %s",
        [h[:12] + "..." for h in sorted(input_lineages_all)],
    )
    logger.debug(
        "[LINEAGE_CALC]   file_hash_component: %s...",
        file_hash_component[:20] if file_hash_component else "(empty)",
    )
    logger.debug("[LINEAGE_CALC]   => lineages: %s", {v: h[:16] for v, h in lineage_by_out.items()})


def _statement_form(code: str) -> str:
    """*code*, a statement, in one form whichever way it was written (as the
    runtime keys it, or as a cell holds it): unparsed, markers dropped."""
    text = strip_markers(code).strip()
    tree = parse_cached(text) if text else None
    return text if tree is None else ast.unparse(tree)
