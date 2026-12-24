"""Value objects passed between the upstream simulator's phases.

A check is a :class:`CellCheck`. :class:`VirtualLineage` simulates the cells
above it into a :class:`SimulationResult`; :class:`MismatchClassifier` reads
that and returns a :class:`ClassificationResult`; :class:`ReexecutionPlanner`
reads both and returns the :class:`ReexecutionPlan`. Data one phase hands the
next is a field here, not another parameter. A trace entry's input lineages
(``InputHashes``) and the helpers that read them live here too, since every
part of the package reads them.
"""

from __future__ import annotations

import ast
import functools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

from cash._user_attrs import attribute_or
from cash.control_markers import strip_markers

from ...analysis.ast_util import walk_tree
from ...analysis.code_analyzer import parse_cell_source

if TYPE_CHECKING:
    from ...analysis.mutation_effects import CellEffects
    from .cell_memo import CellMemo


def normalize_stmt(s: str) -> str:
    """Strip iteration-context comments and whitespace for code comparison."""
    return strip_markers(s).strip()


def cell_holds_statement(cell_code: str, code: str) -> bool:
    """Whether *cell_code* holds the statement *code* (normalized), nested or not."""
    return code in cell_code or code in statements_of(cell_code)


@functools.lru_cache(maxsize=1024)
def statements_of(cell_code: str) -> frozenset[str]:
    """Every statement of *cell_code*, nested ones too, as
    ``normalize_stmt(ast.unparse(...))`` gives it; empty when it does not parse.

    Memoised per cell text: a check asks it of every cell above or below for
    each name it looks up."""
    tree = parse_cell_source(cell_code)
    if tree is None:
        return frozenset()
    found: set[str] = set()
    for node in walk_tree(tree):
        if isinstance(node, ast.stmt):
            try:
                found.add(normalize_stmt(ast.unparse(node)))
            except (ValueError, TypeError, RecursionError):
                continue
    return frozenset(found)


class InputHashes(dict):
    """A trace entry's input lineages, plus what only its cache key reads.

    ``input_hashes`` names the statement's own inputs, and other code copies
    it as such (a restore records it as the variable's input lineages). Two
    more things belong in the key, at the statement's position, but nowhere
    else, so they ride alongside and are read back only when the key is
    rebuilt from the trace: the globals a simulated-only callee reads (see
    ``VirtualCallable``), and the hidden RNG variables the statement reads
    (``lineage_formula.key_hidden_reads``).
    """

    __slots__ = ("callee_lineages", "hidden_lineages")

    def __init__(
        self,
        own: dict[str, str],
        callee_lineages: dict[str, str] | None = None,
        hidden_lineages: dict[str, str | None] | None = None,
    ) -> None:
        super().__init__(own)
        self.callee_lineages = callee_lineages or {}
        self.hidden_lineages = hidden_lineages or {}


def key_lineages(input_hashes: dict[str, str]) -> dict[str, str]:
    """*input_hashes* plus the key-only lineages riding on it (``InputHashes``)."""
    callee = attribute_or(input_hashes, "callee_lineages", None) or {}
    hidden = {k: v for k, v in (attribute_or(input_hashes, "hidden_lineages", None) or {}).items() if v is not None}
    return {**callee, **hidden, **input_hashes} if callee or hidden else input_hashes


def key_inputs(inputs: set[str], input_hashes: dict[str, str]) -> set[str]:
    """The names a trace entry's cache key reads: its inputs plus the hidden
    variables riding on *input_hashes*, as the runtime keys it."""
    hidden = attribute_or(input_hashes, "hidden_lineages", None)
    return set(inputs) | set(hidden) if hidden else set(inputs)


def latest_producer(simulation_trace: list, var: str, before: int) -> int | None:
    """Index of the LAST statement before *before* that outputs *var*."""
    for p in range(before - 1, -1, -1):
        if var in simulation_trace[p].outputs:
            return p
    return None


class SimulationCacheEntry(NamedTuple):
    """Per-cell snapshot stored in the incremental simulation cache.

    Using a NamedTuple instead of a raw tuple makes the fields
    self-documenting and allows attribute access instead of magic indices.
    """

    cell_code_hash: str
    """SHA-256 hex digest of the cell's source code."""

    virtual_lineage: dict[str, str]
    """Snapshot of ``virtual_lineage`` after simulating this cell."""

    virtual_modules: set[str]
    """Snapshot of known module names after simulating this cell."""

    trace_segment: list[TraceEntry]
    """Simulation trace entries produced by this cell."""

    vars_mutated_by_loops: set[str]
    """Variables whose lineage was affected by loop mutations up to this cell."""

    vars_with_stale_files: set[str]
    """Variables depending on files whose mtime has changed."""

    cell_file_deps: dict[str, tuple[int, int, int]]
    """``{filepath: stat_key}`` (size, mtime_ns, ctime_ns) for files read
    during this cell's simulation. Never changed in place: a check of the
    files finds its held verdict by the dict's identity
    (``run_memo.stat_keys_as_recorded``), so a change is a new dict."""

    cell_environment: str = ""
    """What the environment reads written in the cell returned when it was
    simulated (``statement_environment_component``): empty when it reads none."""

    stopped_at: int | None = None
    """The statement the simulation stopped before, because the cell's last
    run raised there (``TrackingState.failed_cells``); None when it ran whole."""
    magic_generation: int | None = None
    """``TrackingState.magic_generation`` when a cell holding magics was
    simulated, whose lineages come from what they last left; None for others."""
    vars_left_by_failed_runs: dict[str, int] | None = None
    """Snapshot of ``SimulationResult.vars_left_by_failed_runs`` after this cell."""
    share_edges: dict[str, set[str]] | None = None
    """Snapshot of ``SimulationResult.share_edges`` after this cell."""
    share_edge_generation: int = 0
    """How many changes ``TrackingState.share_edge_changes`` held when the
    cell was simulated: a record of one of its statements changed since means
    simulate it again."""
    statement_hashes: frozenset[str] = frozenset()
    """The source hashes of the cell's simulated statements."""
    vars_maybe_changed_by_loops: set[str] | None = None
    """Snapshot of ``SimulationResult.vars_maybe_changed_by_loops`` after this cell."""
    file_event_seq: int = 0
    """``TrackingState.file_event_seq`` when the cell was simulated: a file
    of *cell_file_deps* the notebook itself rewrote after that, and left as
    it is now, was rewritten below the cell, as in a top-to-bottom run."""


@dataclass
class SimulationCache:
    """What one simulation leaves behind for the next one to start from."""

    entries: list[SimulationCacheEntry] = field(default_factory=list)
    """One snapshot per cell above the cell last checked, in notebook order."""

    cell_hashes: dict[int, str] = field(default_factory=dict)
    """Source hash of every cell seen so far, by index. Outlives *entries*,
    which are cut at the checked cell, so an edit below it is still noticed."""

    last_index_by_cell_id: dict[str, int] = field(default_factory=dict)
    """Where each cell id last sat in the notebook."""

    memo: dict[int, CellMemo] = field(default_factory=dict)
    """The last simulation of each cell, by index, kept past *entries*: a
    later simulation of the same text from a state that agrees on what it
    read reuses it (``cell_memo``)."""

    def __len__(self) -> int:
        return len(self.entries)

    def entry(self, idx: int) -> SimulationCacheEntry | None:
        return self.entries[idx] if 0 <= idx < len(self.entries) else None

    def reset(self) -> None:
        """Forget the snapshots and hashes; cell positions stay."""
        self.entries.clear()
        self.cell_hashes.clear()
        self.memo.clear()


@dataclass(slots=True)
class TraceEntry:
    """One statement of the simulation trace, in notebook order."""

    stmt_code: str
    """The statement as the runtime keys it."""

    outputs: set[str]
    """Names the statement binds or changes."""

    inputs: set[str]
    """Names the statement reads."""

    input_hashes: dict[str, str]
    """The simulated lineage of each input at this statement."""

    produced_lineages: dict[str, str]
    """The simulated lineage each output leaves with."""

    files_stale: bool
    """Whether a file the statement read changed since it last ran."""

    cell: int = -1
    """The notebook cell the statement belongs to; -1 when unknown."""

    stored_lineages: dict[str, str] | None = None
    """The lineage each output has in the statement's own cache entry, where
    that is not the one it leaves with; None when every one is.

    A control structure run as one unit stores what it changed in place with
    the lineages its statement gave them, then moves them on
    (``update_mutated_variable_lineages``): *produced_lineages* is where they
    end, this is what the entry holds, as the runtime recorded it
    (``TrackingState.control_outcomes``)."""

    rng_reads: dict[str, str | None] | None = None
    """For a control structure, the lineage each RNG variable it draws from
    has as it is entered (None or ``UNSEEDED`` for an unseeded stream).

    A plain statement carries these on its *input_hashes*
    (``InputHashes.hidden_lineages``), where its key reads them back; a
    structure's input lineages are compared with its recorded outcome as
    they are, so the streams ride here. Read by ``RngRewind`` only."""

    taken_as_changed: frozenset[str] = frozenset()
    """Those of *outputs* the statement is only taken to change, by a write
    into an object no name in its text roots (NOTEBOOK-UNSEEN-WRITES,
    ``make(7).append(i)``). Run again, it changes them in place at most:
    it never makes one afresh."""


class IncrementalStartResult(NamedTuple):
    """Where the forward simulation starts: the first cell it must redo."""

    first_changed_cell: int
    """Index of the first upstream cell that needs re-simulation."""

    had_prior_cache: bool
    """Whether a simulation cache existed before this call."""

    cache_had_hash_mismatch: bool
    """Whether any cached cell hash differed from the current notebook."""

    new_cache_entries: list[SimulationCacheEntry]
    """Cache entries carried forward from unchanged cells."""

    simulation: SimulationResult
    """The simulation state at the end of the cells taken from the cache."""


@dataclass
class CellCheck:
    """One upstream check: the cell about to run and the notebook above it."""

    current_cell_idx: int
    """Where the cell sits in *notebook_cells*."""

    notebook_cells: list[str]
    """Every cell's source, as saved."""

    required_inputs: set[str] | None = None
    """Names the cell reads that it does not bind first."""

    effects: CellEffects | None = None
    """What the cell writes; None when not known, which is not the same as
    a cell that writes nothing."""

    cell_code: str | None = None
    """The source actually being run, which may differ from the saved cell."""

    earlier_text: str | None = None
    """The text the cell ran with the last time it was checked
    (``TrackingState.cell_text_at``), None when it was not. A statement of
    it that the cell no longer holds is the cell's own past, never a
    statement above it."""

    @property
    def current_cell_outputs(self) -> set[str] | None:
        return set(self.effects.outputs) if self.effects is not None else None

    @property
    def own_texts(self) -> tuple[str, ...]:
        """The cell's text as it runs now and as it ran at its previous
        check: code of the cell itself, never of a cell above it."""
        now = self.cell_code
        if now is None and 0 <= self.current_cell_idx < len(self.notebook_cells):
            now = self.notebook_cells[self.current_cell_idx]
        return tuple(text for text in (now, self.earlier_text) if text)


@dataclass
class SimulationResult:
    """The forward simulation's state after the cells it simulated.

    Pass 1 fills it cell by cell; the classifier and the planner read it.
    """

    virtual_lineage: dict[str, str] = field(default_factory=dict)
    """The lineage each name would have after a from-the-top run."""

    virtual_modules: set[str] = field(default_factory=set)
    """Names the simulation saw bound to a module."""

    trace: list[TraceEntry] = field(default_factory=list)
    """Every simulated statement that binds or writes something, in order."""

    vars_mutated_by_loops: set[str] = field(default_factory=set)
    """Names a control structure's body changes in place."""

    vars_with_stale_files: set[str] = field(default_factory=set)
    """Names built from a file that changed since it was read."""

    vars_maybe_changed_by_loops: set[str] = field(default_factory=set)
    """Names a control structure running on new inputs may change through
    code whose effect is unknown, which the runtime watches as it runs it
    (``StatementLineage.loop_watch_changes``). Their lineages move, but
    memory is never trusted for them as for a loop's accumulator: nothing
    says the loop changed them."""

    loop_target_vars: set[str] = field(default_factory=set)
    """Loop iteration variables (``item`` in ``for item in data``)."""

    stmt_lookup_times: dict[str, float] = field(default_factory=dict)
    """Seconds each statement's cache lookup took, by statement."""

    upstream_has_modifications: bool = False
    """A cell above was edited since the previous simulation (not merely
    new to it, and not merely reading a changed file)."""

    vars_derived_from_loops: set[str] = field(default_factory=set)
    """Names built, directly or not, from a trusted loop's output."""

    share_edges: dict[str, set[str]] | None = None
    """The derivation edges as the statements simulated so far leave them
    (``TrackingState.derivation_edges``' shape): each statement drops the
    edges of the names it binds afresh and adds the ones its run linked
    (``TrackingState.share_edge_records``). None until the first statement,
    which starts from a copy of the runtime's."""

    vars_left_by_failed_runs: dict[str, int] = field(default_factory=dict)
    """Names a cell that raised part way left changed (``TrackingState.
    failed_cell_names``), and the names built from them since, each with the
    index of that cell: no run of the cells makes what they hold, so they are
    kept as they are, never rebuilt or restored."""


@dataclass
class ClassificationResult:
    """Which names the in-memory state cannot be trusted for."""

    broken_vars: set[str]
    """Names whose live value is not what a from-the-top run would give."""

    tainted_vars: set[str]
    """Names whose lineage matches but whose producer was edited unsaved."""

    trace_codes: set[str]
    """Every statement of the trace, and of its control bodies, as text."""

    loop_derived_trust_overridden: bool = False
    """An unsaved edit to a loop's code withdraws the trust loop output gets."""

    consumable_broken_vars: set[str] = field(default_factory=set)
    """Broken names that are drained iterators or queues."""
    stale_magic_vars: set[str] = field(default_factory=set)
    """Names a magic last bound or changed that do not hold what it would
    leave now, or are gone: kept as they are, since cash does not re-run a
    magic, and warned about (``NOTEBOOK-MAGIC-STALE``)."""
    failed_run_vars: set[str] = field(default_factory=set)
    """Broken names a cell that raised part way left, or built from them
    (``SimulationResult.vars_left_by_failed_runs``): kept as they are, and
    warned about (``NOTEBOOK-FAILED-CELL``)."""
    kept_sharers: set[str] = field(default_factory=set)
    """Names sharing an object with a rebuilt one that the rebuild leaves
    live (`MismatchClassifier._rebuild_what_shares_a_rebuilt_object`): made
    and last changed above every statement the rebuild can re-run, and as
    the cells above leave them. The rebuilt name, made again, holds their
    live objects. A restore that would give one of them a new object is
    taken only when every name sharing with it is rebuilt too
    (`MismatchClassifier.backward_scan_pass`), and a plan that re-runs a
    statement changing one rebuilds it after all
    (`ReexecutionPlanner.rerun_what_changes_kept_sharers`)."""
    texts_not_above: tuple[str, ...] = ()
    """The running cell's texts (`CellCheck.own_texts`) and the cells below
    it: a value one of their statements bound is never an unsaved edit to a
    cell above."""


class ReexecutionPlan(NamedTuple):
    """What the upstream repair runs and what it restored."""

    statements: list[str]
    """Statements to re-execute, in notebook order."""

    restored_info: list[dict[str, Any]]
    """One metric per statement restored from the cache or skipped."""

    restore_time: float
    """Seconds spent restoring."""
