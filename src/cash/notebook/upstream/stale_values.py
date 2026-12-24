"""Inputs whose live value is stale although their lineage says otherwise.

The classifier compares lineages. A value can be wrong with a lineage that
matches: a cell that changes its own input in place leaves the input's lineage
where the cell started, and a drained iterator keeps its identity. The
:class:`StaleValueGuard` finds those and adds them to the broken names.
"""

from __future__ import annotations

import ast
import logging
import types
from collections.abc import Callable
from typing import Any

from cash._user_attrs import attribute_or, has_attribute, instance_of
from cash.control_markers import strip_markers

from ... import _weak
from ..._type_memo import class_name
from ...analysis.ast_util import parse_cached
from ...analysis.cacheability import analyze_statement
from ...analysis.code_analyzer import CodeAnalyzer, statement_code
from ...analysis.mutation_effects import CellEffects
from ...analysis.mutations import consumed_input_names
from ...diagnostics import log_diagnostic, warn_diagnostic
from ...exceptions import CashWarning
from ...kept_state import cached_properties
from ...value_hash import budgeted_hash
from ...value_types import BUILTIN_NAMES
from .._protocols import ShellProtocol
from .._trace import trace_event
from ..cache_key import statement_source_hash
from ..consumables import consumable_state, has_diverged, is_consumable_unrestorable
from ..lineage_store import statement_tag
from ..restored_var import hashed_by_lineage
from ..shared_objects import holds_part_of
from ..statement.derivation_edges import shared_object_partners
from ..tracking_state import TrackingState
from ._types import cell_holds_statement
from .class_state import ClassState
from .unsaved_edits import UnsavedEdits

__all__ = ["StaleValueGuard"]

logger = logging.getLogger(__name__)


class StaleValueGuard:
    """Marks broken the inputs whose live value no lineage shows as stale."""

    def __init__(
        self,
        shell: ShellProtocol,
        tracking_state: TrackingState,
        unsaved_edits: UnsavedEdits,
        compute_hash_fn: Callable[[Any], str] | None,
    ) -> None:
        self.shell = shell
        self.tracking_state = tracking_state
        self.unsaved_edits = unsaved_edits
        self.compute_hash_fn = compute_hash_fn
        #: ``(cell index, name) -> (id, weak reference or None)`` of the object
        #: the cell last started from, for a value whose content is not
        #: compared (`hashed_by_lineage`). Never a strong reference: holding
        #: the value would keep it alive and count as a second holder.
        self._started_from: dict[tuple[int, str], tuple[int, Any]] = {}
        #: The cell :meth:`note_cell_start` last recorded, with the names it
        #: recorded for it (`note_cell_raised`).
        self._noted_at_start: tuple[int | None, frozenset[str]] = (None, frozenset())
        #: Function name -> the last cell checked that calls it (see
        #: :meth:`_mark_stateful_funcs_broken`).
        self._stateful_called_in: dict[str, int] = {}
        #: ``(cell index, name, partners)`` already warned about as kept
        #: (`_kept_for_partner_below`), so a cell re-run in a loop warns once.
        self._warned_kept: set[tuple[int, str, tuple[str, ...]]] = set()
        #: Class name -> the last cell checked that changes its state while
        #: another cell does too (see :meth:`_warn_class_state_kept`).
        self._class_changed_in: dict[str, int] = {}
        #: ``(cell index, class)`` already warned about (`_warn_class_state_kept`).
        self._warned_class_kept: set[tuple[int, str]] = set()
        #: The classes the current cell keeps, each with whether this run is a
        #: re-run; acted on where the cell starts (`note_cell_start`).
        self._class_pending: dict[str, bool] = {}
        #: ``(cell index, class) -> ClassState`` saved where the cell started
        #: on its last run in order (`class_state.ClassState`).
        self._class_saved: dict[tuple[int, str], ClassState] = {}
        #: Cell index -> ``name -> (id, weak reference or None)`` of each
        #: value its last run, which raised, may have written
        #: (`note_cell_raised`); read and dropped at the cell's next check.
        self._left_by_failed_run: dict[int, dict[str, tuple[int, Any]]] = {}
        #: Cell index -> ``name -> (id, weak reference or None)`` of each name
        #: a run of the cell changed and read, with the value the cell left it
        #: at (`note_cell_left`; None while it runs).
        self._own_changes: dict[int, dict[str, tuple[int, Any] | None]] = {}
        #: The cell the current check is for.
        self._cell_idx: int | None = None
        self._cells: list[str] | None = None

    def mark_stale_value_inputs_broken(
        self,
        required_inputs: set[str] | None,
        effects: CellEffects,
        broken_vars: set[str],
        notebook_cells: list[str] | None = None,
        current_cell_idx: int | None = None,
        virtual_lineage: dict[str, str] | None = None,
    ) -> None:
        """Flag self-modifying required inputs whose live value is stale.

        ``variable_lineage[var]`` can be reset to a pre-cell base (downstream
        advancement / forward simulation) WITHOUT touching the in-memory value,
        whose own ``_cash_lineage_hash`` still reflects the later (advanced)
        version. The recorded lineage then *looks* consistent with the virtual
        state, so Pass 2 does not flag the variable — yet the cell would
        re-execute on a stale value. This is the self-referential re-run case:
        ``df = df.sort(); ...; df = df.rename()`` re-run reads the
        already-renamed frame and raises ``KeyError``. Modelling ``df`` as
        distinct versions (df_in -> df_out), the cell consumes the input
        version; when the live value's lineage disagrees with the recorded one
        the input version is not actually present, so mark it broken and let the
        normal restore / upstream-re-execution machinery re-derive its base.

        Two regimes, split on whether the live value carries a
        ``_cash_lineage_hash``:

        * **Lineage-carrying objects** (DataFrame/Series — branches (a)/(b)
          below). Restricted to variables the current cell **reassigns** with a
          fresh value (a ``Name`` store, ``df = ...``). In-place mutation of a
          such a var (``df['c'] = ...`` / ``df.attr = ...``) is deliberately
          excluded: it replays through the mutation-lineage restoration path,
          and its live value legitimately runs ahead of the reset base —
          flagging it here would force needless recompute of the whole cell (and
          wrongly defeat per-statement cache hits, e.g. an unchanged
          ``df['VolAdj']`` when only a later ``df['SMA']`` window changed).
        * **No-lineage values** (primitives / builtin containers / ndarray —
          ``_mark_nolineage_self_write_broken``). These cannot hold the attribute
          and their self-modifying statements skip the per-statement cache for
          missing input lineage, so an isolated re-run computes on the cell's own
          prior output (``lst.append`` doubles, ``total = total + k`` doubles).
          Both pure reassignment *and* in-place mutation are eligible here —
          there is no per-statement cache to defeat.

        Builtins are skipped.
        """
        changed_elsewhere = self._classes_changed_elsewhere(effects.stateful_funcs, notebook_cells, current_cell_idx)
        self._mark_stateful_funcs_broken(effects.stateful_funcs - changed_elsewhere, broken_vars, current_cell_idx)
        self._keep_class_state(effects.class_state_kept | changed_elsewhere, notebook_cells, current_cell_idx)
        self._put_back_instead_of_rerun(broken_vars, current_cell_idx, virtual_lineage)
        self._cell_idx = current_cell_idx
        self._cells = notebook_cells
        left_by_failed_run = self._left_by_failed_run.pop(current_cell_idx, {}) if current_cell_idx is not None else {}
        changes_and_reads = (effects.reassigned | effects.mutated) & required_inputs if required_inputs else set()
        self._rebuild_what_an_edit_stopped_changing(current_cell_idx, changes_and_reads, broken_vars)
        if not required_inputs:
            return
        reassigned = effects.reassigned
        # A no-lineage var the current cell mutates in place (``lst.append`` /
        # ``arr += 1`` / ``d.update``) is *self-written* even though it is not a
        # ``Name``-store reassignment.  Treat both as self-modifying inputs.
        inplace_self = effects.mutated & required_inputs
        self_written = reassigned | inplace_self
        if not self_written:
            return
        if current_cell_idx is not None:
            own = self._own_changes.setdefault(current_cell_idx, {})
            for var_name in changes_and_reads:
                own[var_name] = None
        self._reset_what_a_failed_run_left(left_by_failed_run, self_written & required_inputs, broken_vars)
        self._keep_shared_own_writes(inplace_self & broken_vars, broken_vars, virtual_lineage)
        # Vars that an *upstream* cell also mutates in place. A no-lineage var
        # mutated across several cells (``results.append(..)`` once per cell) has
        # no recorded per-cell base — current_session_hashes never advances past
        # the first assignment — so the content-base check below would wrongly
        # reset it to that assignment and drop the intermediate cells' mutations.
        # Computed lazily (only when an in-place no-lineage candidate exists).
        upstream_inplace_mutated: set[str] | None = None
        # Names this cell changes without producing them again; lazily too.
        lineage_invisible: set[str] | None = None
        for var_name in required_inputs:
            # A user variable shadowing a builtin name is tracked in
            # variable_lineage; only skip genuine (untracked) builtins.
            if var_name in BUILTIN_NAMES and var_name not in self.tracking_state.variable_lineage:
                continue
            if var_name not in self_written:
                continue
            # A swap / rotate / temp-swap target (``a, b = b, a``) reads its own
            # pre-cell value but on an isolated re-run holds the swapped OUTPUT,
            # whose content and lineage both equal the recorded output — so the
            # lineage-base and content-base signals below are BOTH fooled. The
            # staleness is lineage-invisible, so force the reset from the static
            # detector: mark broken and let the producers restore the cell-entry
            # base. Only when the cell itself last wrote the name: when the
            # statement that did is in a cell above, the live value is what
            # that cell left, the one this cell starts from on a run from
            # the top. Rebuilding it there re-ran a producer no entry could
            # restore (``i = logged(1)`` above ``print(i); i = 5``), so its
            # effect happened twice and a producer reading a value changed
            # since (``CFG.append(i)`` between) answered differently.
            if var_name in effects.crossref_reassigned:
                if self._written_above(var_name, notebook_cells, current_cell_idx):
                    continue
                # Not a module: its producers make it again empty, without
                # the ``m.v = ...`` cells set on it, which are no writes of
                # ``m`` (``m, k = k, m`` raised where plain Python swaps).
                live = self.shell.user_ns.get(var_name)
                if not instance_of(live, types.ModuleType) and not self._held_by_a_partner(var_name, live):
                    broken_vars.add(var_name)
                continue
            live_value = self.shell.user_ns.get(var_name)
            live_lineage = statement_tag(live_value)
            # The value is the one the simulation of the cells above says this
            # cell starts from: current, and not this cell's own earlier output.
            # The checks below compare it with what the LAST statement writing
            # it read -- this cell's starting state only when that statement
            # is in this cell. When it is in a cell above (``df['b'] = ...``
            # there, ``df['a'] = ...`` here), a first run looked stale and the
            # value was rebuilt.
            # Only when each write this cell makes moves the value's lineage:
            # ``del df['b']`` or ``lst.append(x)`` changes it in place and
            # leaves the lineage where it was, so a re-run would pass for a
            # first run -- those keep the checks below.
            if (
                live_lineage is not None
                and virtual_lineage is not None
                and live_lineage == virtual_lineage.get(var_name)
                and var_name not in effects.method_receivers
            ):
                if lineage_invisible is None:
                    lineage_invisible = self._lineage_invisible_writes(notebook_cells, current_cell_idx)
                if var_name not in lineage_invisible:
                    continue
            if live_lineage is None:
                # Primitives / builtin containers / ndarray carry no
                # ``_cash_lineage_hash`` and their self-modifying statements skip
                # the per-statement cache (missing input lineage), so an isolated
                # re-run would compute on the cell's own prior output. Restore the
                # cell-entry base by marking the input broken (producer re-runs).
                if upstream_inplace_mutated is None:
                    upstream_inplace_mutated = self._scan_upstream_inplace_mutations(
                        notebook_cells,
                        current_cell_idx,
                    )
                self._mark_nolineage_self_write_broken(
                    var_name,
                    live_value,
                    broken_vars,
                    upstream_inplace_mutated,
                    virtual_lineage,
                )
                continue
            if var_name not in reassigned:
                # A lineage-carrying var mutated in place -- not a Name
                # reassignment -- whose isolated re-run is non-idempotent and would
                # accumulate unless restored to its cell-entry base. Two cases:
                #   * METHOD receivers (``b.items.append(..)``): no-output method
                #     statements skip the per-statement cache (``results.append(x)``
                # + ``obj.total += x``).
                #   * SELF-REFERENTIAL subscript/attr writes (``df['a']=df['a']*2``,
                # ``df['a']+=1``, ``df.iloc[i,j]+=x``).
                # Restore via the same content/lineage-base machinery used for
                # no-lineage self-writes. Scoped so that a write to a NEW column read
                # from OTHER columns (``df['VolAdj']=df.groupby('Close')..``) is NOT
                # included and keeps its per-statement cache (preserved).
                force_reset = var_name in effects.method_receivers or var_name in effects.selfref
                if force_reset:
                    before = var_name in broken_vars
                    # The live VALUE's own lineage (``_cash_lineage_hash``) reflects
                    # the object actually in memory. When the mutation is nested in a
                    # control structure (``if c: df['a']=df['a']*2``) the runtime
                    # advances it past the cell-entry base, but the downstream-
                    # advancement fallback collapses the recorded ``variable_lineage``
                    # back to the base via ``reset_to`` (which leaves the value's
                    # attribute intact). So compare the VALUE's lineage against the
                    # cell-entry base — it survives the collapse and still betrays the
                    # stale (own-prior-mutation) value on an isolated re-run, while a
                    # fresh forward run (producer restored the base) leaves them equal.
                    #
                    # Only a base this cell consumed: one a cell above
                    # consumed (``df['x'] += 1`` there) is passed rightly on
                    # a forward run (see `_mark_nolineage_self_write_broken`).
                    base_lineage = self.tracking_state.executed_input_lineages.get(var_name, {}).get(var_name)
                    if base_lineage is not None and self._written_above(var_name, notebook_cells, current_cell_idx):
                        base_lineage = None
                    if base_lineage is not None and live_lineage != base_lineage:
                        # The value has the lineage the cells above leave it
                        # with: what this cell starts from on a run from the
                        # top. Its own last write moved the lineage past the
                        # base it consumed, so a re-run holds a later one.
                        # The text alone cannot tell: a second cell holding
                        # ``box.add(0)`` took its first run for a re-run of
                        # the first, rebuilt ``box`` with a new list, and an
                        # alias ``l = box.items`` missed the change.
                        from_above = self._tag_from_above(var_name, live_value, live_lineage, virtual_lineage)
                        if not from_above and not self._kept_for_partner_below(var_name, live_value):
                            broken_vars.add(var_name)
                    else:
                        if upstream_inplace_mutated is None:
                            upstream_inplace_mutated = self._scan_upstream_inplace_mutations(
                                notebook_cells,
                                current_cell_idx,
                            )
                        self._mark_nolineage_self_write_broken(
                            var_name,
                            live_value,
                            broken_vars,
                            upstream_inplace_mutated,
                            virtual_lineage,
                        )
                    trace_event("force_reset", var=var_name, broke=(var_name in broken_vars and not before))
                continue
            recorded = self.tracking_state.variable_lineage.get(var_name)
            if recorded is None:
                continue
            # A reassigned lineage-carrying input whose live value is a VALID
            # EXTENSION of the notebook state — executing its recorded producing
            # code on the simulated inputs reproduces the live lineage — is a
            # legitimate fresh value produced UPSTREAM, not the current cell's own
            # stale self-referential output. Pass 2 already kept it via this exact
            # check; the stale-value guard must not override that, or the forward
            # probe would restore a stale cache entry keyed on the outdated virtual
            # lineage (the unsaved cell edit routing through a user function).
            # Scoped to vars produced by an UPSTREAM cell: a genuine
            # self-modification whose producer is a statement of the CURRENT cell
            # (``df = df.iloc[1:]`` re-run) must still hit the guard, or its
            # isolated re-run would double-apply. [layer 2]
            if virtual_lineage is not None:
                prod_code = self.tracking_state.executed_cell_codes.get(var_name)
                produced_by_current_cell = True
                if prod_code:
                    # Strip cash's context markers (``# control_context: ...`` /
                    # ``# __iteration_context__: ...``) so a control-nested
                    # self-write still matches its cell's source text.
                    norm_prod = strip_markers(prod_code).strip()
                    cur_src = (
                        notebook_cells[current_cell_idx]
                        if notebook_cells is not None
                        and current_cell_idx is not None
                        and 0 <= current_cell_idx < len(notebook_cells)
                        else ""
                    )
                    # As a statement, not as text: cash records it unparsed
                    # (``df = df[df['a'] > 0]``), the cell may write it
                    # another way (``df = df[df["a"] > 0]``).
                    produced_by_current_cell = (not norm_prod) or cell_holds_statement(cur_src, norm_prod)
                if (
                    prod_code is not None
                    and not produced_by_current_cell
                    and self.unsaved_edits.is_valid_extension(
                        prod_code, recorded, virtual_lineage, required_dependency=var_name
                    )
                ):
                    continue
            # (a) ``variable_lineage[var]`` was reset to a pre-cell base (the
            # downstream-advancement reset, e.g. test_134's multi-statement
            # chain) but the live value still carries the advanced lineage: the
            # recorded/live disagreement betrays the stale value directly.
            if live_lineage != recorded:
                logger.debug(
                    "[UPSTREAM_DEBUG] '%s' has a stale in-memory value "
                    "(recorded lineage %s but value lineage %s); marking broken "
                    "so its input version is restored before the cell re-runs.",
                    var_name,
                    recorded[:8],
                    live_lineage[:8],
                )
                broken_vars.add(var_name)
                continue
            # (b) Self-modifying single statement (``df = df.iloc[1:]``): the
            # forward simulation reproduces the advanced lineage exactly, so
            # recorded == live == virtual and the reset in (a) never fires.
            # ``executed_input_lineages[var][var]`` is the version this cell
            # *consumed* the last time it ran (its cell-entry base). When the
            # live value's lineage differs from that base, the namespace holds
            # the cell's own prior OUTPUT rather than the base it must
            # re-consume on an isolated re-run -- mark it broken so the same
            # restore machinery re-derives the base. Self-disables on the first
            # run (no recorded input version yet) and on legitimate forward runs
            # (live == base). Primitives carry no ``_cash_lineage_hash`` and were
            # already skipped above; in-place mutation is excluded via
            # ``effects.reassigned``.
            base_input = self.tracking_state.executed_input_lineages.get(var_name, {}).get(var_name)
            if base_input is not None and live_lineage != base_input:
                logger.debug(
                    "[UPSTREAM_DEBUG] '%s' holds its own prior output on re-run "
                    "(value lineage %s but cell-entry base %s); marking broken "
                    "so its base is restored before the cell re-runs.",
                    var_name,
                    live_lineage[:8],
                    base_input[:8],
                )
                broken_vars.add(var_name)

    def _tag_from_above(
        self, var_name: str, live_value: Any, live_lineage: str, virtual_lineage: dict[str, str] | None
    ) -> bool:
        """Whether *live_value*'s tag, *live_lineage*, is the one the cells
        above leave it with: *var_name*'s lineage there, or that of another
        name bound to this very object. The tag is the object's, keyed by
        identity, so the last name moved on while holding it wrote it:
        ``b2 = box`` above, and the change ``box.add(0)`` made moved ``b2``
        after ``box``. Read as ``box``'s alone, a first run of a second
        ``box.add(0)`` passed for a re-run of the first, ``box`` was rebuilt
        with a new list, and ``l = b2.items`` missed the change. A re-run
        has moved every name holding the object past what the cells above
        leave it with."""
        if virtual_lineage is None:
            return False
        if live_lineage == virtual_lineage.get(var_name):
            return True
        user_ns = self.shell.user_ns
        for partner in shared_object_partners(self.tracking_state.derivation_edges, var_name):
            if user_ns.get(partner) is live_value and virtual_lineage.get(partner) == live_lineage:
                return True
        return False

    def _held_by_a_partner(self, var_name: str, live_value: Any) -> bool:
        """Whether another variable holds *live_value* (``g = [t]``): a
        restore would hand the cell a copy the other one does not hold.
        ``t.tag = 2`` then ``t = O()`` in one cell read and rebound ``t``, so
        ``t`` was taken for a swap and put back from its entry before the
        cell ran, and the write landed on that copy: ``g[0].tag`` stayed
        unset where a run sets it. The live object is what the cell's own
        run changes, as in plain Python."""
        user_ns = self.shell.user_ns
        for partner in shared_object_partners(self.tracking_state.derivation_edges, var_name):
            held = user_ns.get(partner)
            if held is not None and (held is live_value or holds_part_of(held, [live_value])):
                return True
        return False

    def mark_consumed_unrestorable_inputs_broken(
        self,
        required_inputs: set[str] | None,
        broken_vars: set[str],
        notebook_cells: list[str] | None = None,
        current_cell_idx: int | None = None,
        cell_code: str | None = None,
    ) -> set[str]:
        """Flag consumed, unrestorable inputs whose live object is already drained.

        Returns the subset of vars flagged here, so the planner can also schedule
        the upstream statements that FILL them (a consumable's filler statements
        are usually not its trace ``outputs`` — see
        ``ReexecutionPlanner._schedule_consumable_producer_touches``).

        The sibling guard above only ever examines variables the current cell
        **writes** (``self_written``; it returns early otherwise). A drained
        ``queue.Queue`` or an exhausted generator is a READ-ONLY input, so it is
        never looked at — the cell re-runs against the leftovers of its own
        previous run and prints ``got=[]`` / ``total=0`` where ``run_all`` (which
        re-runs the producer first) prints ``got=[0, 1, 2]`` / ``total=55``.


        Neither existing staleness signal can see this. The var carries no
        ``_cash_lineage_hash`` and its lineage never advances (the producer's
        record still points at ``q = Queue()``), so the lineage-base check is
        blind; and because a consumable drains IN PLACE its identity is constant,
        so ``compute_hash``'s ``sha256(str(id(obj)))`` fallback returns the SAME
        hash before and after draining and the content-base check is blind too.
        Hence the dedicated per-type probes in ``consumables.py``.

        Marking the var broken is most of the fix: the planner's backward scan
        then re-executes the statements that OWN it as a trace output. The
        remainder — scheduling the statements that FILL it, which typically do
        not own it — is the returned set's job (see the planner method named
        above).

        Self-disabling by construction: the probe compares against a baseline
        recorded at this cell's ENTRY on its previous run
        (:meth:`record_consumable_bases`), so a ``run_all`` (producer re-ran,
        object fresh) compares equal and this is a no-op, and a first run of
        the cell has no baseline at all. The baseline is this cell's own: a
        handle read by cell B and then by cell C reaches C further along than
        it reached B, which is a forward run, not a re-run.

        *cell_code* is the source being run (the saved cell when None); an
        edited cell has no baseline.

        The cross-cell-accumulator hazard does not apply: that reset
        re-derives an object that another cell also mutates in place, whereas
        here re-executing the producer chain is exactly what ``run_all`` does.
        """
        flagged: set[str] = set()
        if not required_inputs:
            return flagged
        cell_src = (
            notebook_cells[current_cell_idx]
            if notebook_cells is not None
            and current_cell_idx is not None
            and 0 <= current_cell_idx < len(notebook_cells)
            else None
        )
        if not cell_src:
            return flagged
        try:
            consumed = consumed_input_names(parse_cached(cell_src))
        except (SyntaxError, ValueError, TypeError):
            return flagged
        candidates = required_inputs & consumed
        if not candidates:
            return flagged
        bases = self.tracking_state.consumable_bases
        source = cell_code if cell_code is not None else cell_src
        for var_name in candidates:
            if var_name in BUILTIN_NAMES and var_name not in self.tracking_state.variable_lineage:
                continue
            live_value = self.shell.user_ns.get(var_name)
            if live_value is None:
                continue
            recorded = bases.get((current_cell_idx, var_name))
            had_baseline = recorded is not None and recorded[0] == source
            baseline = recorded[1] if had_baseline else None
            try:
                if not is_consumable_unrestorable(live_value):
                    continue
                diverged = has_diverged(live_value, baseline, had_baseline=had_baseline)
            except (TypeError, ValueError, AttributeError, RecursionError):
                continue
            if not diverged:
                continue
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "[UPSTREAM_DEBUG] consumed unrestorable input '%s' (%s) is already "
                    "drained on re-run (cell-entry base %r but live %r); marking broken "
                    "so its producer re-runs.",
                    var_name,
                    class_name(type(live_value)),
                    baseline,
                    consumable_state(live_value),
                )
            broken_vars.add(var_name)
            flagged.add(var_name)
            trace_event("consumable_broken", var=var_name)
        return flagged

    def record_consumable_bases(self, inputs: set[str], current_cell_idx: int, cell_code: str) -> None:
        """Record how far each consumable input of this cell has been drained.

        Called once the upstream repair has settled the namespace and before
        the cell body draws from it: the cell-ENTRY baseline that
        :meth:`mark_consumed_unrestorable_inputs_broken` compares against on
        the next run of this same cell. Equal means the producer handed the
        cell the same state as last time (``run_all``), different means the
        cell is looking at its own previous run's leftovers. Recording before
        the repair would store the drained state and lose the signal.

        Only consumable, unrestorable objects (generator / queue / file
        handle) get an entry. A name that holds anything else loses its entry,
        so a rebound variable is never compared against an unrelated
        predecessor's token.
        """
        bases = self.tracking_state.consumable_bases
        user_ns = self.shell.user_ns
        for var_name in inputs:
            key = (current_cell_idx, var_name)
            value = user_ns.get(var_name)
            token = None
            if value is not None:
                try:
                    if is_consumable_unrestorable(value):
                        token = consumable_state(value)
                except (TypeError, ValueError, AttributeError, RecursionError):
                    token = None
            if token is None:
                bases.pop(key, None)
            else:
                bases[key] = (cell_code, token)

    def _written_above(self, var_name: str, notebook_cells: list[str] | None, cell_idx: int | None) -> bool:
        """Whether the statement that last wrote *var_name* is found in a cell
        above *cell_idx* and not in it: the version it consumed is that
        cell's starting state, not this one's."""
        prod_code = self.tracking_state.executed_cell_codes.get(var_name)
        if not prod_code or notebook_cells is None or cell_idx is None or not 0 <= cell_idx < len(notebook_cells):
            return False
        norm_prod = strip_markers(prod_code).strip()
        # Matched as a statement: the recorded code is unparsed, and a cell
        # writing ``df["b"] = ...`` holds ``df['b'] = ...``.
        if not norm_prod or cell_holds_statement(notebook_cells[cell_idx], norm_prod):
            return False
        return any(cell_holds_statement(cell, norm_prod) for cell in notebook_cells[:cell_idx])

    def _mark_nolineage_self_write_broken(
        self,
        var_name: str,
        live_value: Any,
        broken_vars: set[str],
        upstream_inplace_mutated: set[str] | None = None,
        virtual_lineage: dict[str, str] | None = None,
    ) -> None:
        """Mark a no-lineage self-modifying input broken if its live value is stale.

        Values with no ``_cash_lineage_hash`` (int/str, builtin list/dict/set,
        ndarray) cannot be tracked by the lineage branches (a)/(b). Two staleness
        signals, each of which self-disables on a fresh forward run (where the
        producer has already restored the cell-entry base) and only fires on an
        isolated re-run (where it has not):

        * **Lineage-base** — the var is a self-modifying *output*
          (``total = total + k``, ``arr += 1``). ``executed_input_lineages[var]
          [var]`` is the lineage of the version this cell *consumed* last run (the
          cell-entry base). After the cell ran, ``variable_lineage[var]`` advanced
          to the output lineage; on an isolated re-run the producer has not reset
          it, so base != current betrays the stale value. (On ``run_all`` the
          producer runs first and resets ``variable_lineage[var]`` to the base, so
          base == current and nothing is flagged.)
        * **Content-base** — pure in-place mutation (``lst.append``) produces no
          output, so ``executed_input_lineages[var]`` is absent and
          ``current_session_hashes[var]`` still holds the upstream producer's
          *content* hash (the base, never advanced by the mutation). A live
          content hash that differs means the namespace holds this cell's own
          prior mutation.

        The content-base check is suppressed when an *upstream* cell also mutates
        the var in place: such a var is accumulated across cells
        (``results.append(..)`` once per cell), its ``current_session_hashes``
        entry never advances past the first assignment, and restoring it to that
        assignment would drop the intermediate cells' contributions.
        """
        base_lineage = self.tracking_state.executed_input_lineages.get(var_name, {}).get(var_name)
        if base_lineage is not None and self._written_above(var_name, self._cells, self._cell_idx):
            # The base is what a statement of another cell consumed
            # (``c['n'] += 1`` above ``c.update()``): not this cell's entry
            # state, and on a forward run the value has moved past it
            # rightly. Re-running the producers then applied the update
            # above a second time, onto the object an alias (``c =
            # cfg['a']``) had kept.
            base_lineage = None
        if base_lineage is not None:
            current_lineage = self.tracking_state.variable_lineage.get(var_name)
            if virtual_lineage is not None and current_lineage == virtual_lineage.get(var_name):
                # The lineage the cells above leave it with: what this cell
                # starts from on a run from the top, not its own last output,
                # whose write would have moved the lineage on. Its text
                # alone cannot tell: two cells holding ``lib.FACTOR = i``
                # took the second's first run for a re-run of the first, and
                # the producers ran again (``i = lib.note([1])`` twice).
                return
            if current_lineage is not None and current_lineage != base_lineage:
                if self._kept_for_partner_below(var_name, live_value):
                    return
                logger.debug(
                    "[UPSTREAM_DEBUG] no-lineage self-write '%s' holds its own prior "
                    "output on re-run (cell-entry base lineage %s but current %s); "
                    "marking broken so its base is restored before the cell re-runs.",
                    var_name,
                    base_lineage[:8],
                    current_lineage[:8],
                )
                broken_vars.add(var_name)
            return

        if upstream_inplace_mutated and var_name in upstream_inplace_mutated:
            return
        if self.compute_hash_fn is None:
            return
        session_hashes = self.tracking_state.current_session_hashes
        base_content = session_hashes.get(var_name)
        if base_content is None:
            return
        lineage_hashed = hashed_by_lineage(live_value)
        if not lineage_hashed:
            try:
                live_content = budgeted_hash(live_value, self.compute_hash_fn)
            except (TypeError, ValueError, AttributeError, RecursionError):
                return
            # Too costly to read (`budgeted_hash`): its identity answers, as
            # for a value hashed by its lineage.
            lineage_hashed = live_content is None
        if lineage_hashed:
            # Its session hash is a lineage, which no content hash equals, and
            # hashing it in full costs seconds. Its identity answers instead:
            # the value is this cell's own prior output when it is the very
            # object the cell started from last time. On a forward run the
            # producer above has bound a new one (or this cell never ran),
            # and rebuilding it would cut the views, aliases and containers
            # that share the object.
            if self._started_from_before(var_name, live_value) and not self._kept_for_partner_below(
                var_name, live_value
            ):
                logger.debug(
                    "[UPSTREAM_DEBUG] in-place mutation '%s' holds its own prior output on "
                    "re-run (the cell already started from this object); marking broken.",
                    var_name,
                )
                broken_vars.add(var_name)
            return
        if live_content == base_content or self._only_filled_caches_differ(live_value, base_content):
            return
        if not self._kept_for_partner_below(var_name, live_value):
            logger.debug(
                "[UPSTREAM_DEBUG] no-lineage in-place mutation '%s' holds its own prior "
                "output on re-run (cell-entry base content %s but live %s); marking "
                "broken so its base is restored before the cell re-runs.",
                var_name,
                base_content[:8],
                live_content[:8],
            )
            broken_vars.add(var_name)

    def _only_filled_caches_differ(self, live_value: Any, base_content: str) -> bool:
        """Whether *live_value* hashes to *base_content* without the
        ``functools.cached_property`` values filled in its ``__dict__``.

        Reading such a property stores what it computed on the object, so
        ``s4 = {lazy.total}`` above ``lazy.items.append(6)`` moved ``lazy``'s
        content, and the append's first run took it for its own earlier
        one: ``lazy`` was rebuilt without the stored total, and the next
        ``lazy.total`` computed it again where a plain run keeps the first
        answer. Hashed as a twin of the object, of its class and holding
        the rest of its ``__dict__``; a class the twin cannot be made of,
        or one whose content is not its ``__dict__``, compares as before.
        """
        names = cached_properties(type(live_value))
        if not names:
            return False
        try:
            state = vars(live_value)
        except TypeError:
            return False
        if not isinstance(state, dict) or not any(name in state for name in names):
            return False
        try:
            twin = object.__new__(type(live_value))
            vars(twin).update((key, value) for key, value in state.items() if key not in names)
            digest = budgeted_hash(twin, self.compute_hash_fn, remember=False)
        except Exception:  # noqa: BLE001 - fails closed: compared as before, so it is rebuilt
            return False
        return digest == base_content

    def _keep_shared_own_writes(
        self, names: set[str], broken_vars: set[str], virtual_lineage: dict[str, str] | None
    ) -> None:
        """Take back from *broken_vars* each of *names* (changed in place by
        this cell) that is stale only through this cell's own last run and is
        kept for a variable below that shares it (`_kept_for_partner_below`).

        Stale only through its own last run: the cells above leave it with
        the lineage this cell started from last time, so nothing above
        changed. When something did, it is rebuilt as before.
        """
        if not names or virtual_lineage is None:
            return
        consumed = self.tracking_state.executed_input_lineages
        for var_name in sorted(names):
            base = consumed.get(var_name, {}).get(var_name)
            if base is None or virtual_lineage.get(var_name) != base:
                continue
            if self._written_above(var_name, self._cells, self._cell_idx):
                continue
            if self._kept_for_partner_below(var_name, self.shell.user_ns.get(var_name)):
                broken_vars.discard(var_name)

    def _kept_for_partner_below(self, var_name: str, live_value: Any) -> bool:
        """Whether *var_name* is kept as it is, rather than rebuilt, because a
        variable a cell below produced still shares its object; warns
        (``NOTEBOOK-SHARED-KEPT``) when so.

        Rebuilding binds a new object to *var_name* only. The cell below that
        made the other name share it (``log = history``, ``cfg = {'f':
        feats}``) is not re-run for this cell, so the two names would stop
        sharing: the next change through one would no longer reach the other,
        as it does in the notebook's own run. Keeping the live object is what
        a plain re-run of the cell does, so the cell's own change applies on
        top of the one it made last time, and the warning says so.
        """
        cells, idx = self._cells, self._cell_idx
        if cells is None or idx is None or not 0 <= idx < len(cells):
            return False
        user_ns = self.shell.user_ns
        codes = self.tracking_state.executed_cell_codes
        above = cells[: idx + 1]
        below = []
        for partner in sorted(shared_object_partners(self.tracking_state.derivation_edges, var_name)):
            if partner not in user_ns:
                continue
            prod = strip_markers(codes.get(partner) or "").strip()
            # As a statement: ``cfg = {"f": feats}`` above is recorded
            # ``cfg = {'f': feats}``, and is no partner below.
            if not prod or any(cell_holds_statement(cell, prod) for cell in above):
                continue
            if user_ns[partner] is live_value or holds_part_of(user_ns[partner], [live_value]):
                below.append(partner)
        if not below:
            return False
        key = (idx, var_name, tuple(below))
        if key not in self._warned_kept:
            self._warned_kept.add(key)
            names = ", ".join(f"'{p}'" for p in below)
            what = (
                f"cell {idx + 1} changes '{var_name}' in place and has run before, so a re-run would "
                f"normally start from '{var_name}' rebuilt as the cells above leave it. {names}, made by "
                f"a cell below, shares that object, and a rebuilt '{var_name}' would no longer be shared "
                f"with it. cash keeps '{var_name}' as it is: the cell's change applies again on top of "
                "the one it made last time."
            )
            fix = f"run the notebook from the top (or from the cell that creates '{var_name}') for a first-run value."
            log_diagnostic(logger, "NOTEBOOK-SHARED-KEPT", what, fix)
            warn_diagnostic(CashWarning, "NOTEBOOK-SHARED-KEPT", what, fix, location=("<cash>", idx + 1))
        trace_event("shared_kept", var=var_name, partners=below)
        return True

    def _started_from_before(self, var_name: str, live_value: Any, cell_idx: int | None = None) -> bool:
        """Whether the current cell (or *cell_idx*) started from *live_value*
        last time it ran.

        Fails closed: a recorded ``id`` without a weak reference (a list or
        dict takes none) that a new object happens to reuse reads as the same
        object, which costs a needless rebuild, never a doubled write.
        """
        if cell_idx is None:
            cell_idx = self._cell_idx
        if cell_idx is None:
            return True
        seen = self._started_from.get((cell_idx, var_name))
        if seen is None:
            return False
        seen_id, ref = seen
        if ref is not None:
            return ref() is live_value
        return seen_id == id(live_value)

    def note_cell_start(self, cell_idx: int, names: set[str]) -> None:
        """Record the objects cell *cell_idx* starts from, among *names*, once
        the upstream check has restored and re-run what it found stale.

        Only for values whose content is not compared (`hashed_by_lineage`),
        which :meth:`_started_from_before` asks about on the cell's next run.
        """
        self._class_state_at_start(cell_idx)
        user_ns = self.shell.user_ns
        noted: set[str] = set()
        for var_name in names:
            value = user_ns.get(var_name)
            if value is None or not (hashed_by_lineage(value) or _weakly_held(value)):
                # A value that takes a weak reference is recorded all the
                # same: a check may find it too costly to read before the
                # cell's next run (`budgeted_hash`), and then asks this.
                self._started_from.pop((cell_idx, var_name), None)
                continue
            try:
                ref = _weak.ref(value)
            except TypeError:
                ref = None
            self._started_from[(cell_idx, var_name)] = (id(value), ref)
            noted.add(var_name)
        self._noted_at_start = (cell_idx, frozenset(noted))

    def note_cell_left(self, cell_idx: int | None) -> None:
        """Cell *cell_idx* ran last: record the value it left each name a
        run of it changed and read (`_own_changes`)."""
        own = self._own_changes.get(cell_idx) if cell_idx is not None else None
        if not own:
            return
        user_ns = self.shell.user_ns
        for var_name in list(own):
            if var_name in user_ns:
                own[var_name] = _identity(user_ns[var_name])
            else:
                del own[var_name]

    def _rebuild_what_an_edit_stopped_changing(
        self, cell_idx: int | None, changes_and_reads: set[str], broken_vars: set[str]
    ) -> None:
        """Mark broken each name an earlier run of cell *cell_idx* changed
        and read, which the cell as it is now no longer both changes and
        reads (*changes_and_reads*), while it still holds what the cell left
        it at: it is rebuilt from the cells above, the value Restart & Run
        All gives.

        Every re-run of a cell that changes a name it reads starts from what
        the cells above give, not from what the cell left (``acc =
        pd.concat([acc, new])`` re-run, after a run that went through or one
        that raised), so the name holds a value only the cell's text makes.
        Edited not to change it any more (the line commented out), the cell
        left it there: a value neither a plain kernel (every run on top of
        the last) nor Run All (the cells above, with the cell as it is now)
        gives. So did one edited to bind it without reading it (``acc =
        pd.append(new)``) that raised before the binding. A name the
        notebook has bound anew since is not touched."""
        own = self._own_changes.get(cell_idx) if cell_idx is not None else None
        if not own:
            return
        user_ns = self.shell.user_ns
        for var_name in sorted(own):
            if var_name in changes_and_reads:
                continue
            left = own.pop(var_name)
            if left is None or var_name not in user_ns or var_name in broken_vars:
                continue
            live = user_ns[var_name]
            if _same(left, live) and not self._kept_for_partner_below(var_name, live):
                logger.debug(
                    "[UPSTREAM_DEBUG] '%s' holds what the cell left from the cells above; the cell no "
                    "longer changes it, so it is rebuilt.",
                    var_name,
                )
                broken_vars.add(var_name)

    def note_cell_raised(self, cell_idx: int, changed: set[str], rebound_only: set[str] = frozenset()) -> None:
        """Cell *cell_idx* raised, having changed in place at most *changed*:
        forget the object it started from, as :meth:`note_cell_start`
        recorded it for this run, for every other name.

        Such an object is as the upstream check passed it, and its next run
        takes it as it is (`_started_from_before`). Kept, a cell re-run while
        its error is fixed (``rows[0] = rows['x']`` raising before it writes)
        rebuilt every large value it changes in place each time, where plain
        Python only shows the error. A record from an earlier run (a name
        this run did not start from) stays: that run may have written it.

        So is the record of a name among *changed* that the run can only
        have bound anew (*rebound_only*: ``acc = acc + new`` in a loop that
        raised before reaching it) and that still holds the object it
        started from: no write of the run reached it, so it is as the
        cells above gave it. Kept, each next attempt rebuilt it again.

        Every other name the run may have written, as it left it, is kept
        for the cell's next check, which rebuilds it from the cells above
        (`_reset_what_a_failed_run_left`).
        """
        user_ns = self.shell.user_ns
        noted_idx, noted = self._noted_at_start
        if noted_idx != cell_idx:
            noted = frozenset()
        untouched: set[str] = set()
        for var_name in noted:
            if var_name in changed and not (
                var_name in rebound_only
                and var_name in user_ns
                and self._started_from_before(var_name, user_ns[var_name], cell_idx)
            ):
                continue
            untouched.add(var_name)
            self._started_from.pop((cell_idx, var_name), None)
        self._noted_at_start = (None, frozenset())
        left: dict[str, tuple[int, Any]] = {}
        for var_name in changed - untouched:
            if var_name in user_ns:
                left[var_name] = _identity(user_ns[var_name])
        self._left_by_failed_run[cell_idx] = left

    def _reset_what_a_failed_run_left(
        self, left: dict[str, tuple[int, Any]], self_written: set[str], broken_vars: set[str]
    ) -> None:
        """Mark broken each of *self_written* (names the cell changes and
        reads) that still holds the value its last run, which raised, left
        (*left*, `note_cell_raised`): its next run starts from what the
        cells above give, as after a run that went through.

        One rule for every re-run of a cell that changes a name it reads:
        it starts from the cells above, so the cell's value is the one
        Restart & Run All gives. Kept instead, a run after a failed one went
        on from what the failed run left, where a run after one that went
        through started again: ok, part way, ok left an accumulator neither
        a plain kernel (each run on top of the last) nor Run All gives.
        A value the cells above have made again since is not touched."""
        user_ns = self.shell.user_ns
        for var_name in sorted(self_written & left.keys()):
            if var_name not in user_ns or var_name in broken_vars:
                continue
            seen_id, ref = left[var_name]
            live = user_ns[var_name]
            same = ref() is live if ref is not None else seen_id == id(live)
            if same and not self._kept_for_partner_below(var_name, live):
                logger.debug("[UPSTREAM_DEBUG] '%s' holds what the cell's failed run left; rebuilt.", var_name)
                broken_vars.add(var_name)

    def _classes_changed_elsewhere(
        self, stateful: frozenset[str], notebook_cells: list[str] | None, current_cell_idx: int | None
    ) -> frozenset[str]:
        """The classes among *stateful* (the cell changes them, so their def
        would be re-run before it) that a statement outside the cell changed
        when it ran (``TrackingState.class_changed_by``): ``type(sbox).held
        .append(d)``, ``super().held``, a helper's ``type(o).held``, which the
        text of the other cells does not show as a change to the class.
        Re-running the def would drop what that statement left on it: its
        state is kept and put back instead (`_keep_class_state`)."""
        changers = self.tracking_state.class_changed_by
        if not stateful or not changers or not notebook_cells or current_cell_idx is None:
            return frozenset()
        if not 0 <= current_cell_idx < len(notebook_cells):
            return frozenset()
        cell = notebook_cells[current_cell_idx].replace("\r\n", "\n")
        tree = parse_cached(cell)
        if tree is None:
            return frozenset()
        own: set[str] = set()
        for node in tree.body:
            try:
                own.add(statement_source_hash(statement_code(node, cell)))
            except Exception:  # noqa: BLE001 - ast.unparse of a node it cannot render
                return frozenset()
        return frozenset(
            name
            for name in stateful
            if changers.get(name, set()) - own and isinstance(self.shell.user_ns.get(name), type)
        )

    def _mark_stateful_funcs_broken(
        self, stateful_funcs: frozenset[str], broken_vars: set[str], current_cell_idx: int | None
    ) -> None:
        """Mark broken a called function that carries state on its own object
        (a closure's cell, a mutated default argument, a function attribute)
        when that state is ahead of this cell: so its producer re-runs and
        hands the cell fresh state.

        Ahead means this cell or one below it called the function last: an
        isolated re-run would start from its own or a later cell's calls. A
        call from a cell ABOVE is where this cell starts in plain Jupyter
        too: ``log = make_log()``, then ``log('loaded')`` in one cell and
        ``log('cleaned')`` in the next. Re-running the producer before each
        cell handed every cell fresh state on a first Run All.
        """
        for fn in stateful_funcs:
            if fn not in self.shell.user_ns:
                continue
            last = self._stateful_called_in.get(fn)
            if current_cell_idx is None or (last is not None and last >= current_cell_idx):
                broken_vars.add(fn)
            if current_cell_idx is not None:
                self._stateful_called_in[fn] = current_cell_idx

    def _keep_class_state(
        self, classes: frozenset[str], notebook_cells: list[str] | None, current_cell_idx: int | None
    ) -> None:
        """Decide, for each class whose own state the current cell changes
        while another cell changes it too (`CellEffects.class_state_kept`),
        whether this run is a re-run of the cell: acted on where the cell
        starts (:meth:`_class_state_at_start`).

        Re-running the class def would undo the other cell's change, so the
        class's state is saved where the cell starts on a run in order, and
        put back before a re-run. A first run in order starts where plain
        Jupyter does; so does a cell checked after a cell above it changed
        the class last. A cell defining the class rebuilds it anyway.
        """
        self._class_pending = {}
        if not classes or current_cell_idx is None:
            return
        defined: set[str] = set()
        if notebook_cells and 0 <= current_cell_idx < len(notebook_cells):
            tree = parse_cached(notebook_cells[current_cell_idx].replace("\r\n", "\n"))
            if tree is not None:
                defined = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
        for name in sorted(classes - defined):
            if not isinstance(self.shell.user_ns.get(name), type):
                continue
            last = self._class_changed_in.get(name)
            self._class_changed_in[name] = current_cell_idx
            self._class_pending[name] = last is not None and last >= current_cell_idx

    def _put_back_instead_of_rerun(
        self, broken_vars: set[str], current_cell_idx: int | None, virtual_lineage: dict[str, str] | None
    ) -> None:
        """Take a class this re-run puts back off *broken_vars*.

        The cell's own change to the class (any channel: a constructor, a
        method, the class passed to a call) runs its lineage ahead of the
        simulation's, which would re-run the def and drop the other cells'
        changes. Only while the class is the one saved, at the lineage the
        simulation gives it before the cell: an edit above rebuilds it."""
        if virtual_lineage is None:
            return
        for name, rerun in self._class_pending.items():
            saved = self._class_saved.get((current_cell_idx, name))
            if (
                rerun
                and name in broken_vars
                and saved is not None
                and saved.is_for(self.shell.user_ns.get(name))
                and saved.lineage is not None
                and virtual_lineage.get(name) == saved.lineage
            ):
                broken_vars.discard(name)
                trace_event("class_state_not_rerun", cls=name)

    def _class_state_at_start(self, cell_idx: int) -> None:
        """Save, or put back for a re-run, the state of the classes
        :meth:`_keep_class_state` decided on, now that the upstream check
        has restored and re-run what it found stale.

        A class whose def ran again above is a new object, as the cells above
        leave it: saved afresh, nothing put back. When the state could not
        be saved (over `class_state.CLASS_STATE_BUDGET`, or not copyable) or
        put back, the class is kept as it is and the re-run warns
        (``NOTEBOOK-CLASS-KEPT``)."""
        pending, self._class_pending = self._class_pending, {}
        module = self.shell.user_ns.get("__name__", "__main__")
        for name, rerun in pending.items():
            cls = self.shell.user_ns.get(name)
            if not isinstance(cls, type):
                continue
            key = (cell_idx, name)
            saved = self._class_saved.get(key)
            if rerun and saved is not None and saved.is_for(cls):
                try:
                    saved.put_back()
                except Exception as e:  # noqa: BLE001 - a class refusing it keeps its state, with the warning
                    self._warn_class_state_kept(cell_idx, name, f"putting it back failed ({class_name(type(e))})")
                else:
                    trace_event("class_state_put_back", cls=name)
                continue
            try:
                self._class_saved[key] = ClassState(cls, module, self.tracking_state.variable_lineage.get(name))
            except Exception as e:  # noqa: BLE001 - too big, or not copyable: kept as it is
                self._class_saved.pop(key, None)
                if rerun:
                    self._warn_class_state_kept(cell_idx, name, f"it could not be saved ({e})")

    def _warn_class_state_kept(self, cell_idx: int, name: str, why: str) -> None:
        """Warn (``NOTEBOOK-CLASS-KEPT``) that class *name* is kept as
        it is for a re-run of cell *cell_idx*, its state not put back."""
        key = (cell_idx, name)
        if key in self._warned_class_kept:
            return
        self._warned_class_kept.add(key)
        what = (
            f"cell {cell_idx + 1} changes the state of class '{name}' (an attribute its constructor or "
            f"methods set on the class), and another cell changes it too. Re-running the class definition "
            f"would undo that cell's change, and the state the cell started from was not put back: {why}. "
            "cash keeps the class as it is: the cell's change applies again on top of the one it made last time."
        )
        fix = f"run the notebook from the top (or from the cell that defines '{name}') for a first-run value."
        log_diagnostic(logger, "NOTEBOOK-CLASS-KEPT", what, fix)
        warn_diagnostic(CashWarning, "NOTEBOOK-CLASS-KEPT", what, fix, location=("<cash>", cell_idx + 1))
        trace_event("class_state_kept", cls=name)

    @staticmethod
    def _lineage_invisible_writes(
        notebook_cells: list[str] | None,
        current_cell_idx: int | None,
    ) -> set[str]:
        """Names a statement of the current cell changes without producing them.

        ``del df['b']``, ``lst.append(x)``: the value changes in place and its
        lineage does not move, unlike ``df['b'] = ...``, which binds ``df`` as
        an output. Every simple statement is looked at on its own, so one
        nested in a loop or a branch counts; a ``def`` or ``class`` body is
        not the cell writing anything. A cell that does not parse never ran,
        so it has nothing to report.
        """
        if not notebook_cells or current_cell_idx is None or not 0 <= current_cell_idx < len(notebook_cells):
            return set()
        tree = parse_cached(notebook_cells[current_cell_idx].replace("\r\n", "\n"))
        if tree is None:
            return set()
        invisible: set[str] = set()
        pending: list[ast.stmt] = list(tree.body)
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if has_attribute(node, "body"):  # for / while / if / with / try / match
                for field in ("body", "orelse", "finalbody"):
                    pending.extend(attribute_or(node, field, ()) or ())
                for part in [*attribute_or(node, "handlers", ()), *attribute_or(node, "cases", ())]:
                    pending.extend(part.body)
                continue
            try:
                code = ast.unparse(node)
                _, outputs = CodeAnalyzer.analyze_code_block(code)
                mutated = analyze_statement(code, None).top_level_mutated_vars
            except (SyntaxError, ValueError, TypeError):
                continue
            invisible |= set(mutated) - set(outputs)
        return invisible

    def _scan_upstream_inplace_mutations(
        self,
        notebook_cells: list[str] | None,
        current_cell_idx: int | None,
    ) -> set[str]:
        """Return the set of names mutated in place by any cell *before* the current one.

        Used to suppress the content-base staleness check for variables
        accumulated across several cells (see ``_mark_nolineage_self_write_broken``).
        """
        if not notebook_cells or not current_cell_idx:
            return set()
        muts: set[str] = set()
        for code in notebook_cells[:current_cell_idx]:
            try:
                # top-level only: a cell that merely DEFINES a function whose body
                # mutates ``g`` (``def bump(): global g; g += 1``) does not itself
                # accumulate ``g`` across cells, so it must not suppress the
                # content-base reset for a later cell that CALLS it.
                muts |= set(analyze_statement(code, None).top_level_mutated_vars)
            except (SyntaxError, ValueError, TypeError):
                continue
        return muts


def _identity(value: Any) -> tuple[int, Any]:
    """``(id, weak reference or None)`` of *value*: never a strong one."""
    try:
        return id(value), _weak.ref(value)
    except TypeError:
        return id(value), None


def _same(seen: tuple[int, Any], live: Any) -> bool:
    """Whether *live* is the object *seen* (`_identity`) recorded."""
    seen_id, ref = seen
    return ref() is live if ref is not None else seen_id == id(live)


def _weakly_held(value: Any) -> bool:
    """Whether *value* takes a weak reference."""
    try:
        _weak.ref(value)
    except TypeError:
        return False
    return True
