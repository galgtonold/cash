"""Simulating a control structure (a loop, ``if``, ``with`` or ``try``) as one unit.

:class:`ControlSimulation` gives a control structure one key and one lineage
update for everything it writes, adds the names its body changes in place,
splits a loop the runtime recorded a split for, and adopts the outcome the
runtime recorded for the structure when its inputs and files are unchanged.
"""

from __future__ import annotations

import ast
import builtins
import logging
import os
from collections import ChainMap
from collections.abc import Callable, Mapping

from cash._user_attrs import has_attribute

from ..._paths import is_remote_url, normalize_path
from ...analysis.ast_util import called_names
from ...analysis.cacheability import statement_writes_files
from ...analysis.code_analyzer import CodeAnalyzer
from ...analysis.mutation_effects import control_structure_mutations, is_module_name
from ...tracking.randomness import hidden_lineage_writes
from ..cache_key import statement_source_hash
from ..callee_reach import module_state_names
from ..control_structures import extract_target_names, get_control_structure_type
from ..lineage_formula import UNSEEDED, key_hidden_reads, output_lineage, take_rng_reads_at_last_draw
from ..loop_split import split_nodes
from ..run_memo import file_component_this_run, stat_keys_this_run
from ..statement.derivation_edges import bump_derived_lineages
from ..statement.lineage import rewritten_by_the_notebook_since
from ..tracking_state import TrackingState, outcome_key
from ._types import SimulationResult, TraceEntry
from .cache_probe import CacheProbe, ControlOutcome
from .statement_lineage import StatementLineage

__all__ = ["ControlSimulation"]

logger = logging.getLogger(__name__)


class ControlSimulation:
    """Simulates one control structure into a :class:`SimulationResult`."""

    def __init__(self, tracking_state: TrackingState, probe: CacheProbe, statements: StatementLineage) -> None:
        self.tracking_state = tracking_state
        self.probe = probe
        self.statements = statements

    def collect_mutations(
        self,
        node: ast.AST,
        loop_target_vars: set[str],
        vars_mutated_by_loops: set[str],
        virtual_modules: set[str],
        inputs_changed: Callable[[], bool] | None = None,
        maybe_changed: set[str] | None = None,
    ) -> set[str]:
        """Collect control-body mutation info and return the mutated vars for this node.

        Updates *loop_target_vars* (for ``ast.For``) and *vars_mutated_by_loops*
        in place. Covers ALL control structures, not just loops: a var mutated in
        place inside an ``if`` / ``with`` / ``try`` body (``if cond:
        items.append(x)``) is not reported as a static output by
        ``CodeAnalyzer``, so without this its virtual lineage would stay stale and
        a downstream cell reading it would serve a pre-mutation value.
        Treated like a loop mutation so it is trusted in memory and its lineage is
        bumped, matching the runtime's ``update_lineage_after_execution``.

        What a structure running on new inputs only may change (its watch
        has not seen it change, *inputs_changed*) is returned too, so its
        lineage moves, but added to *maybe_changed* instead of the trusted
        *vars_mutated_by_loops*.
        """
        if isinstance(node, ast.For):
            loop_target_vars.update(extract_target_names(node.target))
        if not isinstance(node, (ast.For, ast.While, ast.If, ast.With, ast.AsyncWith, ast.Try)):
            return set()
        user_ns = self.statements.shell.user_ns
        mutated_vars = control_structure_mutations(
            node,
            self.statements.is_unbound_builtin,
            lambda name: is_module_name(name, user_ns, virtual_modules),
            namespace=user_ns,
            resolve_source=self.statements.function_source,
        )
        # What the runtime saw the loop change through a library call
        # (``heapq.heappush(h, x)``), as it recorded it; before it has run
        # this loop, every name such a call is handed.
        unseen: set[str] = set()
        watched = self.statements.loop_watch_changes(node, virtual_modules, inputs_changed, unseen)
        unseen -= mutated_vars  # changed by the text itself: trusted as before
        mutated_vars |= watched
        if maybe_changed is not None:
            maybe_changed |= unseen
        vars_mutated_by_loops.update(mutated_vars - unseen)
        # A local module the structure sets state on moves on too, as the
        # runtime's ``update_lineage_after_execution`` moves it; but it is
        # not trusted in memory as a loop's accumulator is: a reload drops
        # its state, which only its producers put back.
        code = ast.unparse(node)
        # Drawing through pyplot changes the current figure and axes, as the
        # runtime took them (``pyplot_draws``).
        mutated_vars |= self.statements.pyplot_draw_outputs(code, node)
        vars_mutated_by_loops.update(mutated_vars - unseen)
        recorded = self.statements.recorded_module_state(code)
        if recorded is not None:
            return mutated_vars | recorded[0]
        return mutated_vars | module_state_names(code, user_ns, structure=True)

    def _bump_mutated(
        self,
        mutated_vars: set[str],
        outputs: set[str],
        inputs: set[str],
        stmt_code: str,
        input_hashes: dict[str, str],
        virtual_lineage: dict[str, str],
    ) -> set[str]:
        """Update virtual lineage for loop-mutated vars and return the extra output set."""
        extra_outputs: set[str] = set()
        if not mutated_vars:
            return extra_outputs
        source_hash = statement_source_hash(stmt_code)
        for mv in mutated_vars:
            if mv not in outputs and mv in inputs:
                new_lineage = output_lineage(source_hash, input_hashes.values())
                virtual_lineage[mv] = new_lineage
                extra_outputs.add(mv)
                logger.debug(
                    "[UPSTREAM_DEBUG] Loop-mutated var '%s' virtual lineage updated to %s...",
                    mv,
                    new_lineage[:12],
                )
        # What the structure changed through another name moves on with it,
        # through the edges the runtime recorded, as the runtime's
        # ``update_mutated_variable_lineages`` moves it.
        if extra_outputs:
            extra_outputs |= bump_derived_lineages(
                self.statements.edges,
                virtual_lineage,
                set(extra_outputs),
                set(mutated_vars),
                record=virtual_lineage.__setitem__,
                present=lambda _name: True,
            )
        return extra_outputs

    def simulate(
        self, node: ast.AST, sim: SimulationResult, occurrence_index: int = 0
    ) -> dict[str, tuple[int, int, int]]:
        """
        Simulate execution of a control structure as a single unit; the files
        it read, each with its stat now, for the cell's snapshot.

        The entire control structure is treated as one statement for
        simulation purposes: ``stmt_code = ast.unparse(node)``, one key, one
        lineage update for everything the structure writes.

        **This does NOT always match the runtime.** The simulator models every
        loop as one unit; ``ControlStructureProcessor`` only executes one as a
        unit when ``single_unit_policy.should_run_as_single_unit`` says
        so (roughly ``n >= 125`` for a one-statement body). Below that the
        runtime decomposes per-iteration and writes per-iteration entries,
        while this method still models the whole loop.

        That divergence is deliberate and load-bearing, not an oversight to
        "fix" by decomposing here:

        * What the simulator owes its callers is the loop's **effect on
          lineage** -- which variables it writes and what they now depend on --
          so downstream consumers invalidate correctly. Modelling the whole
          loop gets that right for both dispatch modes.
        * Reproducing per-iteration keys would mean re-deriving each
          iteration's ``__iteration_context__`` discriminator without running
          the loop, which requires the iteration VALUES the simulator does not
          have.

        The practical consequence, worth knowing before reasoning about loop
        cache keys: for a decomposed loop the key computed here corresponds to
        no entry the runtime ever writes, so it simply misses. What keeps an
        unrelated upstream edit from re-planning such a loop is the
        outcome the runtime recorded for it -- see
        ``TrackingState.control_outcomes`` in ``_simulate_unit``.
        """
        # A loop with a recorded split verdict is modelled as TWO statements.
        #
        # This is the mechanism, not a parity nicety: the re-execution planner
        # runs the statements simulated here, so splitting this model is what
        # actually makes the runtime execute a head and a tail. Splitting only
        # in the runtime leaves the planner re-running the whole loop against
        # entries written for halves -- a silent stale value, and the cause of
        # three reverted attempts. See ``notebook/loop_split.py``.
        #
        # Unless the loop's last run left an outcome that still holds. A
        # verdict applies from the NEXT run, so a loop that learned it ran
        # whole, and so did one a direct re-run split (the runtime records
        # its outcome under the whole loop's source either way). Its halves
        # have no outcome of their own until the planner runs them as two
        # statements, so modelled as halves after a restart, what the loop
        # built got lineages no entry was written with, and a restart plus
        # one run of the last cell replayed the loop and everything above
        # it -- whenever the first run's timing had recorded a verdict. The
        # record holding means the loop's inputs, files and callees are what
        # they were, so it has nothing to re-run and its outputs are the
        # recorded ones; any change falls through to the split.
        split_k = self.probe.loop_split(node)
        if split_k is not None and not self._recorded_outcome_holds(node, sim):
            try:
                halves = split_nodes(node, split_k)
            except ValueError:  # for/else -- not splittable
                halves = ()
            if halves:
                logger.debug("[UPSTREAM_DEBUG] loop split at k=%d -> simulating head and tail separately", split_k)
                files: dict[str, tuple[int, int, int]] = {}
                for half in halves:
                    files.update(self._simulate_unit(half, sim))
                return files

        return self._simulate_unit(node, sim, occurrence_index)

    def _simulate_unit(
        self, node: ast.AST, sim: SimulationResult, occurrence_index: int = 0
    ) -> dict[str, tuple[int, int, int]]:
        """Simulate ONE control structure as a single statement.

        Split out of :meth:`simulate` so a split loop can
        run it twice -- the second half seeing the virtual lineage the first
        produced, exactly as two source-level statements would.
        """
        stmt_code = ast.unparse(node)
        virtual_lineage = sim.virtual_lineage

        inputs, input_hashes = self._input_hashes(stmt_code, virtual_lineage)
        unseeded_before = _unseeded_streams_it_spells_seeds_of(stmt_code, virtual_lineage)
        rng_reads = self._rng_reads(stmt_code, virtual_lineage)

        # The edges a run with these inputs linked: one of the same text
        # elsewhere may have linked others.
        outputs, lookup_time, files_stale, files, _taken = self.statements.apply(
            stmt_code,
            virtual_lineage,
            sim.virtual_modules,
            occurrence_index=occurrence_index,
            own_edges=self.statements.share_record_at(stmt_code, input_hashes),
        )
        files = dict(files or {})

        mutated_vars = self.collect_mutations(
            node,
            sim.loop_target_vars,
            sim.vars_mutated_by_loops,
            sim.virtual_modules,
            # Taken from the lineages the loop is entered with: `apply`
            # has already moved what it binds (its target).
            lambda: not self._outcome_holds(stmt_code, input_hashes, ChainMap(input_hashes, virtual_lineage)),
            sim.vars_maybe_changed_by_loops,
        )

        # CRITICAL FIX: Update virtual lineage for variables mutated inside loops.
        # CodeAnalyzer doesn't detect loop-mutated vars (like `groups` in
        # `for k, v in data: groups.setdefault(k, []).append(v)`) as outputs,
        # so their virtual lineage stays stale.  We compute a new lineage hash
        # that depends on the loop's code and input lineages, ensuring downstream
        # consumers (like `sums = {k: sum(v) for k, v in groups.items()}`) get
        # a different cache key when the loop's inputs change.
        extra_outputs = self._bump_mutated(mutated_vars, outputs, inputs, stmt_code, input_hashes, virtual_lineage)

        all_outputs = outputs | extra_outputs

        # What the runtime left behind when it last ran this very structure
        # (see TrackingState.control_outcomes): the files it read, and the
        # lineages it produced.
        recorded = self._recorded_outcome(stmt_code, virtual_lineage, occurrence_index, input_hashes)
        stored_lineages: dict[str, str] = {}
        if recorded is not None:
            # The cell's snapshot must know these files, or the next check
            # reuses it after one changed and never asks the record again: a
            # loop reading a file per name kept serving the old text.
            files.update(_stats_of(recorded[2], files))
            if file_component_this_run(recorded[2]) != recorded[3] and not rewritten_by_the_notebook_since(
                self.tracking_state, outcome_key(stmt_code, occurrence_index), recorded[2]
            ):
                # A file behind its outputs moved: the one change the entry
                # lineages cannot show, because a `Path` does not change when
                # the file it names does. Say so, or the loop trust keeps the
                # stale value.
                #
                # Checked BEFORE the input-lineage comparison and regardless of
                # how it comes out, because the two answer different questions.
                # "Have the files this structure read changed?" is decided by
                # the files alone; the entry lineages have nothing to say about
                # it either way. Requiring a match first made the check
                # unreachable whenever a name the loop reads is bound in the
                # same cell as `%cash_on`:
                #
                #     import cash
                #     %cash_on
                #     DATA = Path(...)
                #
                # Such a name has no runtime lineage (cash was not yet
                # listening when that cell started) while the simulation, which
                # reads that cell from the file, has one -- so `entry` lacked a
                # key `input_hashes` carried, equality was false forever, and
                # neither branch ran. (The gap itself
                # is closed separately, in `_entry_lineages`; this check no
                # longer depends on it either way.)
                #
                # Marking the outputs stale can only cause a re-run, never a
                # restore, so running it on a mismatch is the safe direction of
                # the one it was already taking on a match.
                files_stale = True
                sim.vars_with_stale_files.update(all_outputs | set(recorded[1]))
            elif recorded[0] == input_hashes:
                # The runtime ran this very structure with these very inputs
                # and the files it read are where it left them: what it left
                # behind is the answer, not a formula it never used.
                #
                # Its entry stores what it changed in place with the lineages
                # its statement gave them, which the runtime then moved on
                # (``update_mutated_variable_lineages``): a restore checks the
                # entry for those, as the runtime recorded them, and leaves
                # the outputs where the record says the run left them.
                stored_lineages = dict(recorded[4]) if len(recorded) > 4 else {}
                virtual_lineage.update(recorded[1])
                _unseed_what_it_did_not_seed(unseeded_before, recorded[1], virtual_lineage)
                all_outputs = all_outputs | set(recorded[1])

        if logger.isEnabledFor(logging.DEBUG):
            cs_type = get_control_structure_type(node) if node else "unknown"
            logger.debug(
                "[UPSTREAM_DEBUG] Simulating %s as single unit: %s... Outputs: %s", cs_type, stmt_code[:60], all_outputs
            )

        if all_outputs:
            produced_lineages = {out: virtual_lineage[out] for out in all_outputs if out in virtual_lineage}
            sim.trace.append(
                TraceEntry(
                    stmt_code,
                    all_outputs,
                    inputs,
                    input_hashes,
                    produced_lineages,
                    files_stale,
                    stored_lineages=_stored_for(produced_lineages, stored_lineages),
                    rng_reads=rng_reads,
                )
            )
            if lookup_time > 0:
                sim.stmt_lookup_times[stmt_code] = lookup_time
        elif self._may_write_files(node, stmt_code):
            # ``if PACK.exists(): shutil.rmtree(PACK)`` binds nothing, so it had
            # no trace entry, and a replay after a restart re-ran the cell's
            # ``PACK.mkdir()`` without it.
            # The same rule simple statements follow in simulate_one_node.
            sim.trace.append(TraceEntry(stmt_code, set(), inputs, input_hashes, {}, files_stale, rng_reads=rng_reads))
        return _absolute_only(files)

    def _rng_reads(self, stmt_code: str, virtual_lineage: dict[str, str]) -> dict[str, str | None] | None:
        """The lineage each global stream *stmt_code* draws from has as the
        structure is entered, read as a plain statement's is
        (``VirtualLineage._simulate_one_node``): what the upstream check
        puts the stream back to before it runs the structure again."""
        try:
            hidden_reads = key_hidden_reads(stmt_code, self.tracking_state)
        except (SyntaxError, ValueError, TypeError, RecursionError):  # pragma: no cover - defensive
            return None
        if not hidden_reads:
            return None
        take_rng_reads_at_last_draw(self.tracking_state, stmt_code, hidden_reads, virtual_lineage)
        live = self.tracking_state.variable_lineage
        return {var: virtual_lineage.get(var, live.get(var)) for var in hidden_reads}

    def _input_hashes(self, stmt_code: str, virtual_lineage: dict[str, str]) -> tuple[set[str], dict[str, str]]:
        """What *stmt_code* reads, and the lineage each of those names has here."""
        inputs, _ = CodeAnalyzer.analyze_code_block(stmt_code)
        self.statements.read_as_last_run(stmt_code, inputs, virtual_lineage)
        input_hashes = {}
        for inp in inputs:
            if inp in virtual_lineage:
                input_hashes[inp] = virtual_lineage[inp]
            elif inp in self.tracking_state.variable_lineage:
                input_hashes[inp] = self.tracking_state.variable_lineage[inp]
        return inputs, input_hashes

    def _recorded_outcome(
        self,
        stmt_code: str,
        virtual_lineage: Mapping[str, str],
        occurrence_index: int = 0,
        input_hashes: Mapping[str, str] | None = None,
    ) -> ControlOutcome | None:
        """The outcome the runtime recorded for *stmt_code*: this session's
        (for that copy in its cell; the run that read *input_hashes*, when
        one did, as a second cell of the same text may have run since),
        else an earlier kernel's that may still be trusted."""
        recorded = self.tracking_state.control_outcome(outcome_key(stmt_code, occurrence_index), input_hashes)
        if recorded is None:
            variable_lineage = self.tracking_state.variable_lineage
            recorded = self.probe.control_outcome(
                stmt_code, lambda name: virtual_lineage.get(name) or variable_lineage.get(name) or "ABSENT"
            )
        return recorded

    def _recorded_outcome_holds(self, node: ast.AST, sim: SimulationResult) -> bool:
        """Whether *node*'s recorded outcome would be taken as its result here:
        read with these input lineages, and every file behind it unchanged --
        the two checks ``_simulate_unit`` makes before trusting it."""
        stmt_code = ast.unparse(node)
        try:
            _, input_hashes = self._input_hashes(stmt_code, sim.virtual_lineage)
        except Exception:  # any doubt keeps the split
            logger.debug("[UPSTREAM_DEBUG] could not check a loop's recorded outcome", exc_info=True)
            return False
        return self._outcome_holds(stmt_code, input_hashes, sim.virtual_lineage)

    def _outcome_holds(self, stmt_code: str, input_hashes: dict[str, str], lineage: Mapping[str, str]) -> bool:
        """Whether the outcome recorded for *stmt_code* was left by a run on
        these *input_hashes*, with every file behind it unchanged. *lineage*
        answers the names the record is looked up by (an earlier kernel's
        outcome is keyed by more than the inputs)."""
        try:
            recorded = self._recorded_outcome(stmt_code, lineage, input_hashes=input_hashes)
            return (
                recorded is not None
                and recorded[0] == input_hashes
                and file_component_this_run(recorded[2]) == recorded[3]
            )
        except Exception:  # any doubt: it does not hold
            logger.debug("[UPSTREAM_DEBUG] could not check a loop's recorded outcome", exc_info=True)
            return False

    @staticmethod
    def _may_write_files(node: ast.AST, stmt_code: str) -> bool:
        """A write in the text, or a call to something that might be a
        user function that writes (the planner decides which)."""

        if statement_writes_files(stmt_code):
            return True
        return any(not has_attribute(builtins, name) for name in called_names(node))


def _unseeded_streams_it_spells_seeds_of(stmt_code: str, virtual_lineage: Mapping[str, str]) -> dict[str, str | None]:
    """The RNG variables *stmt_code* spells a seed of that are unseeded as
    it is entered, each with what *virtual_lineage* holds for it then
    (None: nothing)."""
    try:
        spelled = hidden_lineage_writes(stmt_code)
    except (SyntaxError, ValueError, TypeError, RecursionError):  # pragma: no cover - defensive
        return {}
    return {var: virtual_lineage.get(var) for var in spelled if virtual_lineage.get(var) in (None, UNSEEDED)}


def _unseed_what_it_did_not_seed(
    unseeded_before: Mapping[str, str | None], left: Mapping[str, str], virtual_lineage: dict[str, str]
) -> None:
    """Leave unseeded a stream the structure spells a seed of in a branch
    its run did not take: *left*, what the run left behind, has no lineage
    for it.

    The unit is keyed as written, so its seeds count whichever branch runs
    (``if version...: df = df.sample(...) else: np.random.seed(0)`` in
    mlbook ch08). The runtime runs the branch it takes: the stream stays
    unseeded, and a draw below (``gs.fit(X, y)``) keys on that. Read as
    seeded, the check took the draw for one it had to put the stream back
    for, could not (``RANDOM-STREAM-UNRESTORED``) and ran it without storing
    it: after an edit above it, every restart ran the fit again. A stream
    unseeded before stays so whatever the structure drew from it.
    """
    for var, was in unseeded_before.items():
        if var in left:
            continue
        if was is None:
            virtual_lineage.pop(var, None)
        else:
            virtual_lineage[var] = was


def _stored_for(produced: Mapping[str, str], stored: Mapping[str, str]) -> dict[str, str] | None:
    """The lineage the structure's entry stores for each output it
    produced: *stored* where the runtime recorded one the structure moved
    on from, else the one it leaves with. None when that is every one."""
    moved = {name: lin for name, lin in stored.items() if name in produced and produced[name] != lin}
    return {**produced, **moved} if moved else None


def _stats_of(paths: set[str], known: Mapping[str, tuple[int, int, int]]) -> dict[str, tuple[int, int, int]]:
    """Each of *paths* not in *known*, with its stat key now; a path that
    cannot be resolved or stat'ed is left out.

    The keys of this cell run's stats (`stat_keys_this_run`), found as
    `resolve_file_dep_path` finds them: a loop over a frame read from
    13,000 photos took an ``exists`` and a ``stat`` of each of its files'
    two spellings in the first check after it ran, four more stats a file
    the run had taken already."""
    todo = [path for path in paths or () if path not in known]
    if not todo:
        return {}
    keys = stat_keys_this_run(todo)
    return {path: key for path in todo if (key := keys.get(path)) is not None}


def _absolute_only(files: dict[str, tuple[int, int, int]]) -> dict[str, tuple[int, int, int]]:
    """*files* without the relative spelling of a read they hold the
    absolute one of too (``FileAccessTracker.track_path`` records both).
    Checked later, the relative one is resolved against the folder the
    notebook is in then, not the one it read in: after an ``os.chdir`` it
    names another file, or none, and the reading cell re-ran in the wrong
    folder."""
    by_name: dict[str, list[str]] = {}
    for path in files:
        if os.path.isabs(path):
            absolute = normalize_path(path)
            by_name.setdefault(absolute.rpartition("/")[2], []).append(absolute)
    kept: dict[str, tuple[int, int, int]] = {}
    for path, stat in files.items():
        if not os.path.isabs(path) and not is_remote_url(path):
            parts = normalize_path(os.path.normpath(path)).split("/")
            while parts and parts[0] == "..":
                del parts[0]
            tail = "/" + "/".join(parts)
            if any(other.endswith(tail) for other in by_name.get(parts[-1], ())):
                continue
        kept[path] = stat
    return kept
