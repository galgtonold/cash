"""Restoring a simulated statement's outputs from the cache.

The upstream check restores what it can instead of re-running it:
:class:`CacheRestorer` loads a statement's cached outputs into the namespace
and records their producer, probes the checked cell's own statements for cache
hits that make an upstream re-run unnecessary, and reports the statements the
plan leaves alone. It keys each statement exactly as the forward simulation
does, through the :class:`StatementLineage` it is given.
"""

from __future__ import annotations

import ast
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ... import rewrite_in_place
from ..._clock import perf_counter as _perf_counter
from ..._user_attrs import instance_of
from ...analysis.annotations import get_statement_annotations
from ...analysis.ast_util import parse_cached
from ...analysis.cacheability import analyze_statement
from ...analysis.code_analyzer import CodeAnalyzer, clean_cell_source, parse_cell_source, statement_code
from ...analysis.handed_callables import forget_held_answers
from ...backends._base import ttl_expired
from ...tracking import reference_states
from ...tracking.env_reads import environment_unchanged
from ...tracking.file_dep_snapshot import snapshot_is_fresh
from .. import shadow as _shadow
from ..anchors import link_anchors, resolve_anchors
from ..cache_key import called_function_globals, compute_cache_key
from ..cache_status import CacheStatus
from ..call_refs import resolve_call_refs
from ..control_structures import is_control_structure
from ..file_records import entry_file_records
from ..held_functions import drop_shared_walks
from ..helper_memos import carries_changes
from ..helper_memos import unfilled as memos_unfilled
from ..holder_patches import HolderPatch, apply_patch
from ..lineage_formula import (
    held_lineage,
    key_hidden_reads,
)
from ..lineage_store import restore_frozen_tag, tag_value
from ..restored_var import FORWARD_PROBE_PLACEHOLDER, HeldObject, apply_held_var, present_holders
from ..run_memo import stats_this_run
from ..statement import in_place
from ..statement._metadata import StatementCacheMetadata
from ..statement.control_body import is_one_structure
from ..statement.derivation_edges import note_bound_in_cell
from ..statement.directives import statement_directives, ttl_floor_from_called_functions
from ..statement.in_place import restore_into
from ..statement.output_refusals import live_shared_reason
from ._types import key_inputs, key_lineages
from .cache_probe import CacheProbe

if TYPE_CHECKING:
    from .._protocols import ShellProtocol
    from ..tracking_state import TrackingState
    from .statement_lineage import StatementLineage


__all__ = ["CacheRestorer", "lineage_confirmed_vars", "lineage_conflict"]

logger = logging.getLogger(__name__)


def lineage_conflict(
    metadata: dict[str, Any], file_deps: dict[str, Any], expected_lineages: dict[str, str] | None
) -> str | None:
    """An output whose cached lineage is not the one the simulation expects,
    or None.

    Not compared for an entry with file dependencies: its lineages fold the
    files' state, which the freshness check has already judged.
    """
    if file_deps or not expected_lineages or "output_lineages" not in metadata:
        return None
    cached = metadata["output_lineages"]
    for var, expected in expected_lineages.items():
        if cached.get(var) and cached[var] != expected:
            return var
    return None


def lineage_confirmed_vars(
    metadata: dict[str, Any], file_deps: dict[str, Any], expected_lineages: dict[str, str] | None
) -> frozenset[str]:
    """Outputs whose cached lineage was positively matched against the expected one.

    Only these may have an EMPTY cached value restored over a non-empty live
    one: a confirmed lineage makes the empty value the correct result (a
    filter that legitimately matched nothing), not a corrupt entry. Where
    :func:`lineage_conflict` compares nothing, nothing is confirmed.
    """
    if file_deps or not expected_lineages or "output_lineages" not in metadata:
        return frozenset()
    cached = metadata["output_lineages"]
    return frozenset(var for var, expected in expected_lineages.items() if cached.get(var) and cached[var] == expected)


class CacheRestorer:
    """Restores upstream statements from the cache, keyed as simulated."""

    def __init__(
        self, shell: ShellProtocol, tracking_state: TrackingState, probe: CacheProbe, statements: StatementLineage
    ) -> None:
        self.shell = shell
        self.tracking_state = tracking_state
        self.probe = probe
        #: Keys each statement as the forward simulation does.
        self.statements = statements
        #: Names the forward probe bound to ``FORWARD_PROBE_PLACEHOLDER``.
        self._probe_placeholders: set[str] = set()
        #: Called with the names a restore is about to bind, before it binds
        #: them; raises to stop it (the checker's unsaved-run refusal).
        self.guard: Callable[[set[str]], None] | None = None
        #: The cell's TTL (``ttl=`` of the run), which the statement's lookup
        #: applies to the entry the forward probe finds (`_lookup_refuses`).
        self.lookup_ttl: int | None = None
        #: What the entry the last successful `try_virtual_restore` restored
        #: showed when it ran: ``{"stdout", "stderr", "rich_outputs"}``.
        self.last_outputs: dict[str, Any] = {}
        #: Statement -> where the global random streams its run moved stood
        #: after it, for each entry `try_virtual_restore` restored since the
        #: check began (``RngRewind`` puts a stream back there).
        self.restored_rng_states: dict[str, dict] = {}

    def try_virtual_restore(
        self,
        stmt_code: str,
        outputs: set[str],
        inputs: set[str],
        input_hashes: dict[str, str],
        virtual_modules: set[str] | None = None,
        expected_lineages: dict[str, str] | None = None,
        final_lineages: dict[str, str] | None = None,
        keep: set[str] | frozenset[str] = frozenset(),
        holders_allowed: Callable[[set[str], set[str]], bool] | None = None,
    ) -> tuple[set[str], float, float]:
        """Attempt to restore a statement using virtual input hashes.

        Directly queries backend and updates memory if successful.

        *expected_lineages* are the lineages the entry must hold for its
        outputs. *final_lineages*, when given, are where the outputs end
        after the statement: a control structure run as one unit moves what
        it changed in place on after its entry is stored or found
        (``update_mutated_variable_lineages``), and a restored output is
        moved there too, as a hit at the structure's own place moves it.

        *keep* names outputs the restore leaves as they are: a statement
        further down bound them again, so what they hold now is not the
        statement's (``a, b = split()`` restored for ``b`` leaves the ``a``
        that ``a = list(a)`` made below it).

        *holders_allowed*, when given, is asked with the variables the entry
        would restore with the outputs (``holders``) and the outputs: the
        restore is refused when it answers False (a holder the repair keeps
        live, which a restore would give a new object).

        Returns:
            Tuple of (set of variables successfully restored, restore_time_seconds, saved_time_seconds).
        """
        start_time = _perf_counter()

        if not self.probe.cash_instance:
            return set(), 0.0, 0.0

        if virtual_modules is None:
            virtual_modules = set()

        try:
            # 1. Reconstruct Cache Key using the unified function.
            # Pass input_hashes as virtual_lineage so the unified function
            # can look up lineages for inputs that aren't in variable_lineage yet.
            cache_key, _, _, _, _ = compute_cache_key(
                stmt_code,
                key_inputs(inputs, input_hashes),
                ctx=self.statements.key_context(key_lineages(input_hashes), virtual_modules),
                outputs=outputs,
            )

            logger.debug("[UPSTREAM] Attempting virtual restore Key: %s", cache_key)

            # 2. Query Memory Backend first (fastest) - Or just generic backend
            metadata, cached_data = self.probe.backend().get(cache_key)
            found = metadata
            if cached_data is not None:
                # Call results the entry refers to rather than copies (call_refs).
                cached_data = resolve_call_refs(cached_data, self.probe.backend())
                if metadata:
                    # Raises KeyError, a failed restore, when an anchor changed.
                    cached_data = resolve_anchors(
                        cached_data, metadata.get("anchors"), self.shell.user_ns, holds=metadata.get("anchor_holds")
                    )

            # Extract saved execution time
            saved_time = metadata.get("execution_time", 0.0) if metadata else 0.0

            if metadata and carries_changes(metadata.get("helper_memos")):
                # What it put into a helper memo goes back at the statement's
                # place (`CacheHitServer.serve`), where its lookup checks the
                # memo: restored here, out of order, a statement between
                # would find the memo filled where a run finds it empty.
                logger.debug("[UPSTREAM] Restore failed: it put answers into a helper memo")
                return set(), _perf_counter() - start_time, 0.0
            if metadata and cached_data is not None:
                # 3. Check file dependencies (Critical!)
                file_deps = self.probe.entry_files(metadata)
                fresh, stale = snapshot_is_fresh(file_deps)
                if not fresh:
                    logger.debug("[UPSTREAM] Restore failed: stale file dependency (%s)", stale)
                    return set(), _perf_counter() - start_time, 0.0
                moved = reference_states.changed(metadata.get("reference_states"))
                if moved is not None:
                    # As at a lookup (``CacheFreshnessChecker``).
                    logger.debug("[UPSTREAM] Restore failed: %s", moved)
                    return set(), _perf_counter() - start_time, 0.0

                if _shadow.SHADOW is not None and _shadow.SHADOW.entry_stale(cache_key):
                    # Code it ran changed since it was stored: refused at a
                    # lookup (``StatementProcessor._prepare``), so not
                    # restored here either. Restored, ``v = inner(3)`` came
                    # back as the old code gave it above its reader.
                    logger.debug("[UPSTREAM] Restore failed: code the entry ran changed")
                    return set(), _perf_counter() - start_time, 0.0

                conflict = lineage_conflict(metadata, file_deps, expected_lineages)
                if conflict is not None:
                    logger.debug("[UPSTREAM] Restore failed: lineage mismatch for %s", conflict)
                    return set(), _perf_counter() - start_time, 0.0
                holders = metadata.get("holders") or {}
                variables_to_restore = cached_data.get("variables", {})
                present = present_holders(holders, self.shell.user_ns)
                unbound_inputs = sorted((set(holders) - set(present)) & set(inputs or ()))
                if unbound_inputs:
                    # The statement reads the variable it shares an object
                    # with, so a statement above binds it first: restored
                    # here, before the scan reaches that one, the outputs
                    # would hold a copy of their own, and the variable
                    # another (``put = partial(push, bag)`` restored before
                    # ``bag = [1]``: ``put(3)`` below left ``bag`` as it
                    # was). Scheduled, it is restored at its place, where
                    # the variable is bound and kept with the outputs.
                    logger.debug(
                        "[UPSTREAM] Restore failed: %s, which the outputs hold, is not bound yet", unbound_inputs
                    )
                    return set(), _perf_counter() - start_time, 0.0
                if len(present) < len(holders):
                    # Not bound now, so holding nothing (`present_holders`).
                    variables_to_restore = {
                        k: v for k, v in variables_to_restore.items() if k in present or k not in holders
                    }
                    metadata = {**metadata, "holders": present or None}
                    holders = present
                if keep:
                    variables_to_restore = {
                        k: v for k, v in variables_to_restore.items() if k not in keep or k in holders
                    }
                if holders and holders_allowed is not None and not holders_allowed(set(holders), set(outputs)):
                    logger.debug(
                        "[UPSTREAM] Restore failed: it would give a variable the repair keeps live a new object"
                    )
                    return set(), _perf_counter() - start_time, 0.0
                lineage = self.tracking_state.variable_lineage
                if any(lineage.get(name) != before for name, before in holders.items()):
                    # As at a hit (``CacheFreshnessChecker``): the entry would
                    # restore a variable stored with the outputs as it was.
                    logger.debug("[UPSTREAM] Restore failed: a variable stored with the outputs changed")
                    return set(), _perf_counter() - start_time, 0.0

                why, into = self._live_refusal(stmt_code, outputs, metadata, variables_to_restore)
                if why is not None:
                    logger.debug("[UPSTREAM] Restore failed: %s", why)
                    return set(), _perf_counter() - start_time, 0.0
                if into:
                    metadata = {**metadata, "kept_into": sorted(into)}

                # 4. Success! Restore into shell.
                # Cache stores variables under 'variables' key (see StatementStore._payload)
                if self.guard is not None:
                    self.guard(set(variables_to_restore))
                restored_vars = self._restore_vars_from_cache(
                    variables_to_restore,
                    metadata,
                    lineage_confirmed_vars(metadata, file_deps, expected_lineages),
                )
                if holders and restored_vars:
                    self.tracking_state.held_with[cache_key] = dict(holders) if metadata.get("holders_moved") else {}
                if restored_vars:
                    # For the simulation, should the entry be gone when it
                    # is asked of again (`TrackingState.restored_entries`).
                    self.tracking_state.restored_entries[cache_key] = dict(found)
                if restored_vars and metadata.get("anchor_links"):
                    # As the run linked them (`anchors`).
                    link_anchors(
                        self.tracking_state.derivation_edges,
                        sorted(restored_vars),
                        [name for name in metadata["anchor_links"] if name in self.shell.user_ns],
                        metadata.get("anchors"),
                    )
                self._update_tracking_after_restore(restored_vars, metadata, input_hashes)
                if final_lineages:
                    self._move_to_final_lineages(restored_vars, metadata, final_lineages)
                if restored_vars and cached_data.get("rng_state"):
                    self.restored_rng_states[stmt_code] = cached_data["rng_state"]
                self.last_outputs = {
                    "stdout": cached_data.get("stdout", "") or "",
                    "stderr": cached_data.get("stderr", "") or "",
                    "rich_outputs": list(cached_data.get("rich_outputs") or []),
                }
                return restored_vars, _perf_counter() - start_time, saved_time

        except (KeyError, TypeError, ValueError, OSError) as e:
            logger.debug("[UPSTREAM] Virtual restore error: %s", e)

        return set(), _perf_counter() - start_time, 0.0

    def recorded_replay(self, entry: Any, virtual_modules: set[str]) -> dict | None:
        """What the statement of trace *entry* showed when it last ran, as
        its entry's metadata keeps it (``capture.replay_record``): None when
        it has no entry or showed nothing."""
        backend = self.probe.backend()
        if backend is None:
            return None
        try:
            cache_key, _, _, _, _ = compute_cache_key(
                entry.stmt_code,
                key_inputs(entry.inputs, entry.input_hashes),
                ctx=self.statements.key_context(key_lineages(entry.input_hashes), virtual_modules),
                outputs=entry.outputs,
            )
            metadata = backend.get_metadata(cache_key)
        except (KeyError, TypeError, ValueError, OSError):
            return None
        replay = metadata.get("replay") if isinstance(metadata, dict) else None
        return replay if isinstance(replay, dict) else None

    def _restore_vars_from_cache(
        self,
        variables_to_restore: dict,
        metadata: dict,
        lineage_confirmed: frozenset[str] = frozenset(),
    ) -> set[str]:
        """Restore variables into shell namespace.  Returns the set of restored var names.

        ``lineage_confirmed`` names the variables whose cached lineage matched
        the expected one; it defaults to empty so any caller that cannot
        establish that keeps the conservative behaviour.
        """
        restored_vars: set[str] = set()
        holders = metadata.get("holders") or {}
        if holders and self._blocked(variables_to_restore, lineage_confirmed):
            # The outputs and the variables stored with them hold one another's
            # objects: restored in part, they would not.
            return restored_vars
        # What the statement changed in place goes into the live object, as
        # at a hit (`StatementRestorer.restore_from_cache`): checked for every
        # name before any is written.
        live_outputs: dict[str, Any] = {}
        kept = set(metadata.get("kept_into") or ())
        for var in [*(metadata.get("restored_into") or ()), *sorted(kept)]:
            if var not in variables_to_restore or var not in self.shell.user_ns:
                continue
            live = self.shell.user_ns[var]
            stored = variables_to_restore[var]
            if var in kept:
                # Checked a moment ago (`in_place.identity_kept`).
                live_outputs[var] = live
                continue
            why = in_place.refusal(live, self.shell.user_ns) if type(live) is type(stored) else "another kind"
            if why is None and in_place.written_into(live):
                why = rewrite_in_place.mismatch(live, stored)
            if why is not None:
                logger.debug("[UPSTREAM] Restore failed: cannot restore into %s (%s)", var, why)
                return restored_vars
            live_outputs[var] = live
        try:
            # A holder stored by where it holds the outputs' objects
            # (`holder_patches`): the live one, given the restored objects.
            patched = {
                var: apply_patch(self.shell.user_ns[var], val, variables_to_restore, live_outputs)
                for var, val in variables_to_restore.items()
                if instance_of(val, HolderPatch)
            }
        except KeyError as e:
            logger.debug("[UPSTREAM] Restore failed: a variable stored with the outputs lost its place (%s)", e)
            return restored_vars
        live_for: dict[int, Any] = {}
        for var, live in live_outputs.items():
            restore_into(live, variables_to_restore[var])
            live_for[id(variables_to_restore[var])] = live
        for var, val in variables_to_restore.items():
            val = live_for.get(id(val), val)
            if var in holders:
                val = patched.get(var, val)
                self.shell.user_ns[var] = val
                lineage = holders[var]
                if metadata.get("holders_moved"):
                    lineage = held_lineage(var, lineage, metadata.get("key") or "")
                apply_held_var(self.tracking_state, var, val, lineage)
                continue
            if var in self.shell.user_ns and var not in lineage_confirmed:
                # Refuse to let an empty cached value clobber live data UNLESS
                # its lineage was confirmed above. Without that confirmation an
                # empty value is indistinguishable from a corrupt entry, and
                # overwriting 1000 rows with 0 is the more expensive mistake.
                # With it, blocking the restore is what costs correctness: the
                # statement re-executes forever and a legitimately-empty result
                # can never be served from cache.
                existing = self.shell.user_ns[var]
                try:
                    if len(existing) > 0 and len(val) == 0:
                        logger.debug(
                            "[UPSTREAM] Restore BLOCKED for '%s': cached value is empty "
                            "but in-memory has %d items, and its lineage is unconfirmed. "
                            "Keeping in-memory value.",
                            var,
                            len(existing),
                        )
                        continue
                except (TypeError, AttributeError):
                    pass
            self.shell.user_ns[var] = val
            restored_vars.add(var)
            frozen = (metadata.get("frozen_tags") or {}).get(var)
            if frozen is not None:
                restore_frozen_tag(val, frozen)
            if "output_lineages" in metadata:
                new_lineage = metadata["output_lineages"].get(var)
                if var in self.tracking_state.lineage and new_lineage is not None:
                    # Recorded with the value, so the live object is tagged too.
                    self.tracking_state.lineage.record(var, new_lineage, value=val)
                else:
                    # Variable wasn't tracked in the lineage store before, but
                    # we still want the value tagged so future cache-key
                    # computation finds it via the ladder fallback.
                    tag_value(val, new_lineage)
        return restored_vars

    def _blocked(self, variables_to_restore: dict, lineage_confirmed: frozenset[str]) -> bool:
        """Whether `_restore_vars_from_cache` would keep one live value of
        *variables_to_restore* rather than restore its empty cached one."""
        for var, val in variables_to_restore.items():
            if var in self.shell.user_ns and var not in lineage_confirmed:
                try:
                    if len(self.shell.user_ns[var]) > 0 and len(val) == 0:
                        return True
                except (TypeError, AttributeError):
                    pass
        return False

    def _update_tracking_after_restore(
        self,
        restored_vars: set[str],
        metadata: dict,
        input_hashes: dict[str, str],
    ) -> None:
        """Record what produced each of *restored_vars*, as running the
        statement would have: its lineage, code, code hash, input lineages
        and file dependencies."""
        state = self.tracking_state
        output_lineages = metadata.get("output_lineages", {}) if "output_lineages" in metadata else {}
        output_digests = metadata.get("output_digests") or {}
        stored_code = metadata.get("code")
        stored_hash = metadata.get("source_hash")

        # Resolve file deps once.
        resolved_paths: set[str] = set()
        file_deps_meta = entry_file_records(metadata, self.probe.backend() if self.probe is not None else None)
        if file_deps_meta:
            # Found with the run's stats (`run_memo.stats_this_run`): one
            # look per path per cell run, none while the folder watch vouches
            # for it, and a path recorded as absent looked for where it was
            # recorded only. A look of their own at each (`resolve_file_dep_path`)
            # was 76,000 ``os.path.exists`` in the first cell after a restart.
            asked = file_deps_meta if isinstance(file_deps_meta, dict) else dict.fromkeys(file_deps_meta)
            for _path, (resolved, _st) in stats_this_run(asked).items():
                if resolved is not None:
                    resolved_paths.add(resolved)

        holders = metadata.get("holders") or {}
        for var in restored_vars:
            if var in holders:
                # Not produced by the statement: only its lineage moved on.
                continue
            lin = output_lineages.get(var) if output_lineages else None
            if lin is not None:
                state.lineage.record(var, lin)
                if var in output_digests:
                    state.value_cutoff.remember(output_digests[var], lin)
            if stored_code:
                state.executed_cell_codes[var] = stored_code
            note_bound_in_cell(state, var, stored_code)
            if stored_hash:
                state.executed_cell_hashes.setdefault(var, set()).add(stored_hash)
            if input_hashes:
                state.executed_input_lineages[var] = dict(input_hashes)
            if resolved_paths:
                state.executed_file_deps.setdefault(var, set()).update(resolved_paths)

    def _live_refusal(
        self, stmt_code: str, outputs: set[str], metadata: dict, variables_to_restore: dict
    ) -> tuple[str | None, set[str]]:
        """Why the live objects forbid restoring *variables_to_restore*, as
        a hit at the statement's own place refuses (`StatementHit.serve`,
        `StatementProcessor._live_objects_shared`), or None when they do
        not; and the variables the statement wrote into whose stored state
        goes into the live object (`in_place.identity_kept`).

        A copy bound where something points at the live object (a weak
        reference, an ``id()`` key: ``bound_copies``), unless the stored
        state can be written into it (`in_place.copies_kept`), or where another
        variable or container holds the object the statement changes in
        place or stores with its outputs (``keep = actions`` before a loop
        filling ``actions`` is restored) would not be that object: the
        statement runs instead."""
        user_ns = self.shell.user_ns
        kept, why = in_place.copies_kept(metadata.get("bound_copies") or (), variables_to_restore, user_ns)
        if why is not None:
            return why, set()
        holders = set(metadata.get("holders") or ())
        names = {
            name
            for name in set(variables_to_restore) | holders
            if name in user_ns and user_ns.get(name) is not FORWARD_PROBE_PLACEHOLDER
        }
        try:
            tree = parse_cached(stmt_code)
            mutated = set(analyze_statement(stmt_code, None, user_ns).all_mutated_vars) & (
                outputs | set(variables_to_restore)
            )
        except (SyntaxError, ValueError, TypeError):
            return "cash could not read what it changes in place", set()
        into: set[str] = set(kept)
        if not is_one_structure(tree):
            # As at a hit: what it wrote into keeps its object.
            written = in_place.written_names(tree, mutated)
            # Bound again to the object it held: plain Python keeps it too.
            written |= set(metadata.get("kept_objects") or ()) & set(variables_to_restore)
            written -= {*(metadata.get("restored_into") or ()), *(metadata.get("bound_copies") or ()), *holders}
            if written:
                found, why = in_place.identity_kept(written, variables_to_restore, user_ns)
                if why is not None:
                    return why, set()
                into |= found
        keep = (holders | mutated) & names
        if not keep:
            return None, into
        # What the analyses kept of the user's objects is cash's reference,
        # not a holder of the user's.
        forget_held_answers()
        drop_shared_walks()
        return live_shared_reason(names, keep, user_ns, shell=self.shell), into

    def _move_to_final_lineages(self, restored_vars: set[str], metadata: dict, final_lineages: dict[str, str]) -> None:
        """Give each of *restored_vars* the lineage it leaves the statement
        with (*final_lineages*), where that is not the one its entry holds."""
        holders = metadata.get("holders") or {}
        stored = metadata.get("output_lineages") or {}
        for var in restored_vars:
            final = final_lineages.get(var)
            if var in holders or final is None or stored.get(var) == final:
                continue
            self.tracking_state.lineage.record(var, final, value=self.shell.user_ns.get(var))

    def eliminate_broken_vars_via_current_cell_probe(
        self,
        broken_vars: set[str],
        notebook_cells: list[str],
        current_cell_idx: int,
        virtual_lineage: dict[str, str],
        virtual_modules: set[str],
    ) -> None:
        """Remove variables from *broken_vars* that would be restored by current cell cache hits.

        When a broken variable (e.g. ``df``) is absent from memory but the
        current cell contains a statement that both uses it as input AND
        produces it as output (e.g. ``df['col'] = heavy_computation(df)``),
        and that statement would be a cache hit on DISK, then the cache
        restore will inject both the output variable and its data into
        memory.  In that case we do NOT need upstream re-execution to
        produce the broken variable — the cache restore will provide it.

        This avoids expensive upstream re-execution for scenarios like
        kernel restarts where heavy current-cell statements are on disk.
        """
        if not self.probe.cash_instance or not broken_vars:
            return

        try:
            raw_cell = notebook_cells[current_cell_idx]
        except IndexError:
            return
        tree = parse_cell_source(raw_cell)
        if tree is None:
            return
        clean_cell = clean_cell_source(raw_cell)
        # Track which broken vars are resolved by forward cache hits.
        # We simulate forward through the current cell's statements:
        # if a statement (a) would cache-hit and (b) its outputs overlap
        # with broken_vars, those outputs become available in memory.
        resolved_by_cache = set()
        # A broken var a statement that misses reads before any hit restores it
        # is needed from upstream: a later hit would come too late.
        needed_first: set[str] = set()
        occurrences: dict[str, int] = {}

        for node in tree.body:
            if is_control_structure(node):
                # Too complex to probe: what it reads is needed as it runs.
                try:
                    reads, _ = CodeAnalyzer.analyze_code_block(ast.unparse(node))
                except (SyntaxError, ValueError, TypeError):
                    reads = set(broken_vars)
                needed_first |= reads & broken_vars
                continue

            # The statement's key, built as ``StatementLineage.apply`` builds
            # it (and so as the runtime does): its text with an expression's
            # trailing ``;``, its occurrence in the cell, its reads with the
            # hidden ones (an RNG a draw reads), and its writes with the
            # globals its callees write.
            try:
                stmt_code = statement_code(node, clean_cell)
            except (ValueError, TypeError):
                continue
            occurrence_index = occurrences.get(stmt_code, 0)
            occurrences[stmt_code] = occurrence_index + 1

            effects, inputs, outputs = self.statements.reads_writes(
                stmt_code, parse_cached(stmt_code), virtual_modules, bound_above=virtual_lineage
            )
            outputs |= effects.callee_globals
            pending = broken_vars - resolved_by_cache - needed_first
            unresolved = inputs & pending
            # And what the functions it calls read, run on a miss before a
            # later statement's hit restores it: ``t = [add(6),
            # next(stream)]`` reads the ``CFG`` that ``CFG['k'] = 0`` below
            # it in the cell changes. Taken as restored by that hit, the cell
            # ran ``add`` on the changed value.
            through = (self._read_through_callees(inputs) & pending) - unresolved
            if not unresolved and not through:
                continue

            # Probe the cache's metadata only: nothing is restored here.
            try:
                cache_key, _, _, _, _ = compute_cache_key(
                    stmt_code,
                    inputs | key_hidden_reads(stmt_code, self.tracking_state),
                    ctx=self.statements.key_context(virtual_lineage, virtual_modules),
                    outputs=outputs,
                    occurrence_index=occurrence_index,
                )
                metadata = self.probe.metadata(cache_key)
            except (KeyError, TypeError, ValueError, OSError):
                metadata = None
            # A metadata-only record (the value stayed in RAM, or was too large
            # to write) restores nothing; file deps must still be valid (mtime +
            # size, both forms -- see ``CacheProbe.files_fresh``).
            if (
                not metadata
                or metadata.get("metadata_only")
                or not CacheProbe.files_fresh(self.probe.entry_files(metadata), memo_key=cache_key)
                or self._lookup_refuses(metadata, self._statement_ttl(raw_cell, node, inputs))
            ):
                needed_first |= unresolved | through
                continue

            # Cache hit! Its restore puts back what its entry recorded,
            # including any broken vars among them.
            produced = outputs & unresolved & set(metadata.get("output_lineages") or ())
            if not produced:
                continue
            resolved_by_cache.update(produced)
            # The runtime keys the statement with these lineages, as the
            # simulation did: record them, so the restore finds the entry, and
            # hold each name's place until the restore fills it.
            for var in produced:
                self.tracking_state.probe_held[var] = (
                    HeldObject(self.shell.user_ns.get(var, FORWARD_PROBE_PLACEHOLDER)),
                    self.tracking_state.variable_lineage.get(var),
                    stmt_code,
                )
                if var in virtual_lineage:
                    # Recorded now, so later statements probing the cache key
                    # with it.
                    self.tracking_state.lineage.record(var, virtual_lineage[var])
                if var not in self.shell.user_ns:
                    self.shell.user_ns[var] = FORWARD_PROBE_PLACEHOLDER
                    self._probe_placeholders.add(var)
            logger.debug(
                "[UPSTREAM] Forward probe: cache hit for '%s' resolves broken vars: %s",
                stmt_code[:50],
                produced,
            )

        if resolved_by_cache:
            broken_vars -= resolved_by_cache
            logger.debug(
                "[UPSTREAM] Forward probe eliminated %d broken vars: %s. Remaining: %s",
                len(resolved_by_cache),
                resolved_by_cache,
                broken_vars,
            )

    def _read_through_callees(self, inputs: set[str]) -> set[str]:
        """The notebook names the functions among *inputs* read when called
        (`called_function_globals`); none when they cannot be told."""
        try:
            return called_function_globals(inputs, self.shell.user_ns)
        except (TypeError, ValueError, AttributeError, RecursionError):
            return set()

    def _statement_ttl(self, raw_cell: str, node: ast.stmt, inputs: set[str]) -> int | None:
        """The TTL the statement's lookup applies: the cell's, or its own
        ``# @cash:ttl``, lowered to that of a ``@cash.cache`` function it
        calls (`statement_directives`, `ttl_floor_from_called_functions`)."""
        try:
            annotation = get_statement_annotations(raw_cell, node)
        except (SyntaxError, ValueError, TypeError):
            annotation = None
        ttl = statement_directives(annotation, self.lookup_ttl, False)[0]
        return ttl_floor_from_called_functions(inputs, ttl, self.shell.user_ns)

    def _lookup_refuses(self, metadata: dict, ttl: int | None = None) -> bool:
        """Would the statement's lookup refuse the entry the probe found, as
        `StatementFreshness.check_cache` does: past its *ttl*, a variable
        stored with its outputs (``holders``) that is bound now with another
        lineage, an environment variable it read changed, or an object pickled
        by reference it read (`reference_states`)? The probe keys a broken var it
        resolves by the lineage the hit gives it, and leaves its value as it
        is: refused after all, the statement ran on that value (``w -= 1``
        run again alone, its result stored with ``layers``, reached -2)."""
        if ttl is not None and ttl_expired(metadata.get("timestamp"), ttl):
            return True
        lineage = self.tracking_state.variable_lineage
        user_ns = self.shell.user_ns
        for name, before in (metadata.get("holders") or {}).items():
            if name in user_ns and lineage.get(name) != before:
                return True
        recorded = StatementCacheMetadata.from_dict(metadata)
        if recorded.helper_memos and memos_unfilled(recorded.helper_memos, user_ns, refill=False):
            return True
        env_reads = recorded.env_reads
        if env_reads and not environment_unchanged(env_reads):
            return True
        return reference_states.changed(recorded.reference_states) is not None

    def drop_probe_placeholders(self) -> None:
        """Unbind the names the forward probe held that no restore filled.

        The probe binds a placeholder for the cell it checked; its restore
        replaces it as the cell runs. One still bound afterwards (the restore
        failed) is not a value: left in place it would read as present to the
        next check and to the user. It goes, with the lineage recorded for it.
        """
        for var in self._probe_placeholders:
            if self.shell.user_ns.get(var) is FORWARD_PROBE_PLACEHOLDER:
                del self.shell.user_ns[var]
                self.tracking_state.lineage.discard(var)
        self._probe_placeholders.clear()

    def collect_skipped_statement_metrics(
        self,
        simulation_trace: list,
        stmts_to_run_indices: list[int],
        restored_statements_info: list,
        virtual_modules: set[str],
        stmt_lookup_times: dict[str, float],
    ) -> list[dict]:
        """Identify implicitly skipped statements and collect their cache metrics.

        Skipped statements are dependencies of restored variables that were
        neither scheduled for execution nor explicitly restored. Returns a list
        of metric dicts to be appended to ``restored_statements_info``.
        """
        executed_indices = set(stmts_to_run_indices)
        restored_indices = set()
        restored_outputs = set()
        for info in restored_statements_info:
            if "position" in info:
                restored_indices.add(info["position"])
                if "restored_vars" in info:
                    restored_outputs.update(info["restored_vars"])

        dependency_chain: set[int] = set()
        if restored_outputs:
            needed = set(restored_outputs)
            for i in range(len(simulation_trace) - 1, -1, -1):
                entry = simulation_trace[i]
                if entry.outputs & needed:
                    dependency_chain.add(i)
                    needed.update(entry.inputs)

        skipped_metrics: list[dict] = []
        for i, entry in enumerate(simulation_trace):
            if i in executed_indices or i in restored_indices or i not in dependency_chain:
                continue
            metric = self._skipped_stmt_metric(
                i, entry.stmt_code, entry.outputs, entry.inputs, entry.input_hashes, virtual_modules
            )
            if metric is not None:
                skipped_metrics.append(metric)
        return skipped_metrics

    def _skipped_stmt_metric(
        self,
        i: int,
        stmt_code: str,
        outputs: set[str],
        inputs: set[str],
        input_hashes: dict[str, str],
        virtual_modules: set[str],
    ) -> dict | None:
        """Return a metric dict for a single skipped statement, or ``None`` on error."""
        logger.debug("[UPSTREAM] Checking skipped stmt [%d]: %.30s...", i, stmt_code)
        try:
            cache_key, _, _, _, _ = compute_cache_key(
                stmt_code,
                key_inputs(inputs, input_hashes),
                ctx=self.statements.key_context(key_lineages(input_hashes), virtual_modules),
                outputs=outputs,
            )
            metadata = self.probe.metadata(cache_key)
            if metadata:
                saved_time = metadata.get("execution_time", 0.0)
                is_metadata_only = metadata.get("metadata_only", False)
                logger.debug(
                    "[UPSTREAM] Skipped stmt [%d] hit cache. Saved: %ss (metadata_only=%s)",
                    i,
                    saved_time,
                    is_metadata_only,
                )
                entry: dict = {
                    "code": stmt_code,
                    "status": CacheStatus.SKIPPED,
                    "saved_time": saved_time,
                    "is_upstream": True,
                    "source": "Skipped",
                    "position": i,
                    "has_cache": True,
                }
                if "storage" in metadata:
                    entry["storage"] = metadata["storage"]
                return entry
            logger.debug("[UPSTREAM] Skipped stmt [%d] miss cache: %s. Key: %s", i, stmt_code[:60], cache_key)
            return {
                "code": stmt_code,
                "status": CacheStatus.SKIPPED,
                "saved_time": 0.0,
                "is_upstream": True,
                "source": "Skipped",
                "position": i,
                "has_cache": False,
            }
        except (KeyError, TypeError, OSError, ValueError) as e:
            logger.debug("[UPSTREAM] Error checking skipped stmt: %s", e)
            return None
