"""The notebook subsystem's shared mutable tracking state."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping, Set
from dataclasses import MISSING, dataclass, field, fields
from typing import TYPE_CHECKING, Any

from cash._memo import RECORDS_AS_RUN, RESTORED_ENTRIES, LruMemo
from cash._user_attrs import has_attribute
from cash.notebook.file_round_trips import FileRoundTrips
from cash.notebook.lineage_store import InputLineages, LineageStore
from cash.notebook.per_item_reruns import PerItemReruns
from cash.notebook.recorded_reads import ReadRecord
from cash.notebook.value_cutoff import ValueCutoff

if TYPE_CHECKING:
    from cash.notebook.effects_record import EffectsRecord
    from cash.notebook.restored_var import HeldObject

__all__ = ["ENTRY_HISTORY", "TrackingState", "outcome_key"]

#: How many sets of input lineages ``TrackingState.statement_entry_history``
#: keeps per statement: as many as the runtime watches a statement on before
#: it starts over (``MutationClassifier.start_rewatch``).
ENTRY_HISTORY = 16

#: Most keys ``TrackingState.share_record_misses`` holds before every new
#: share record counts as a change.
SHARE_RECORD_MISSES_MAX = 4096


def outcome_key(code: str, occurrence_index: int = 0) -> str:
    """Where `TrackingState.control_outcomes` files the structure *code*: by
    its text, and for a second copy in its cell also by which copy it is.
    Filed by text alone, the second ``with ...: t = next(G)`` left its
    lineages for the first, and the next cell's check reran the first
    copy's reader with the second draw."""
    from cash.source_norm import exact_source_digest

    digest = exact_source_digest(code)
    return digest if not occurrence_index else f"{digest}:{occurrence_index}"


#: Most records ``TrackingState.control_outcomes_at`` holds.
CONTROL_OUTCOMES_AT_MAX = 4096


@dataclass
class TrackingState:
    """Shared mutable state for variable lineage and dependency tracking.

    ``CashMagics`` creates one instance and hands the same object to the
    ``StatementProcessor`` and the ``UpstreamChecker``, so
    every component reads and writes the same containers. Each field below
    says who writes it and who reads it; keep that comment current when a
    writer or reader is added. Lineage itself is written only through
    :attr:`lineage` (see :mod:`cash.notebook.lineage_store`).
    """

    # Variable -> the code of the statement that last produced it.
    # W: StatementLineageBuilder, both restorers, the simulator's restore drain.
    # R: UpstreamChecker (simulated vs executed code), ModuleInvalidator, %cash_status.
    executed_cell_codes: dict[str, str] = field(default_factory=dict)

    # Variable -> the notebook position (0-based) of the cell whose own run
    # last bound it, by its text (``running_cell`` then; `note_bound_in_cell`).
    # An upstream repair runs before ``running_cell`` is placed, so it
    # records None; the checker then gives each name the repair bound the
    # cell of the statement that bound it (``_place_repair_bindings``).
    # None stays where no cell up to the running one holds that statement.
    # A change in place (``BIG.append(...)``, ``voting_clf.fit(...)``)
    # leaves it. Tells a name a cell below bound anew from one the cells
    # above made, which the statement's text alone cannot when two cells
    # hold the same text.
    # W: StatementLineageBuilder, both restorers, UpstreamChecker.
    # R: MismatchClassifier (``_made_below``, ``_bound_at``),
    #    UpstreamChecker (``_keep_live_bindings``,
    #    ``_warn_rebuilt_changed_below``).
    bound_in_cell: dict[str, int | None] = field(default_factory=dict)
    # Variable -> the statement whose run recorded ``bound_in_cell``, to
    # check the cell there still holds it (cells inserted, moved, deleted).
    bound_by: dict[str, str] = field(default_factory=dict)

    # Variable -> sha256 of every statement that defined it this session (a set:
    # a re-run cell, a loop body and a restore can each define it).
    # W: StatementLineageBuilder, both restorers, the simulator's restore drain.
    # R: UpstreamChecker, the RNG lineage helpers.
    executed_cell_hashes: dict[str, set[str]] = field(default_factory=dict)

    # Variable -> the lineage the upstream check last left it with, by
    # running a statement of the notebook again or restoring it. While the
    # variable holds that lineage, its value is one the notebook's own text
    # gave it, as the notebook was then: never an edit the user ran and did
    # not save, whatever the notebook holds now.
    # W: UpstreamChecker. R: MismatchClassifier.
    rebuilt_by_check: dict[str, str] = field(default_factory=dict)

    # Every variable's lineage hash; read it as ``variable_lineage``.
    # W: StatementProcessor, StatementLineageBuilder, the control-structure
    # handlers, both restorers, ModuleInvalidator, the upstream simulation
    # (resynchronising with memory). R: nearly everything.
    lineage: LineageStore = field(default_factory=LineageStore)

    # Variable -> the files its value was built from, read directly or inherited.
    # W: StatementFileDeps, the control-structure helpers, the simulator's
    # restore drain, ReexecutionPlanner. R: the upstream check, freshness
    # checks, %cash_provenance.
    executed_file_deps: dict[str, set[str]] = field(default_factory=dict)

    # Code of every statement that wrote a file this session. File writes have
    # no variable edge, so this is how the simulation tells an edited or new
    # writer from one that already ran.
    # W: StatementProcessor, ControlStructureProcessor. R: ReexecutionPlanner.
    executed_write_stmt_codes: set[str] = field(default_factory=set)
    # The statements of those seen REPLACING a file of the user's as they ran
    # (``write_observer``), whatever their code spells: a helper's
    # ``gzip.open(p, 'wt')``. The upstream writer scheduler counts them as
    # writers; an append-only one is not re-fired (its rows would double).
    observed_writer_codes: set[str] = field(default_factory=set)

    # Code of a statement that wrote a file this session -> the lineages its
    # inputs had when it last ran. The simulation compares them with the
    # lineages its inputs have at the writer now: the lineage the runtime
    # holds at the end is a later binding's when a cell below the writer
    # (``import os`` again) bound the name since.
    # W: StatementProcessor, ControlStructureProcessor. R: FileWriterScheduler.
    executed_write_input_lineages: dict[str, dict[str, str]] = field(default_factory=dict)

    # Code of a statement that wrote a file this session -> the files its
    # inputs were read from when it last ran (their ``executed_file_deps``
    # then). The simulation tells by them a writer that writes back what
    # it read (a counter, never re-fired): ``executed_file_deps`` holds a
    # later binding's once a cell below binds the name afresh, and ``df =
    # pd.read_csv(P)`` below ``df.to_csv(P)`` is read from the very file
    # the writer writes, where the frame it wrote from was not.
    # W: StatementProcessor, ControlStructureProcessor. R: FileWriterScheduler.
    executed_write_input_files: dict[str, frozenset[str]] = field(default_factory=dict)

    # The files statements of this session wrote, and the rereads of them
    # that made a statement run again (``NOTEBOOK-FILE-ROUNDTRIP``).
    # W/R: StatementProcessor.
    file_round_trips: FileRoundTrips = field(default_factory=FileRoundTrips)

    # The block fingerprints of costly statements' inputs, and the hints
    # given when one ran again over mostly unchanged rows
    # (``CACHE-PER-ITEM-RERUN``). W/R: StatementProcessor.
    per_item_reruns: PerItemReruns = field(default_factory=PerItemReruns)

    # Code of a statement the runtime keyed this session -> the lineages its
    # inputs had then. The simulation asks whether a statement runs on new
    # inputs against these, not against the lineage the kernel holds at the
    # end, which a later statement (``lg.handlers.clear()`` after
    # ``lg.setLevel(...)``) has moved on.
    # W: StatementProcessor. R: StatementLineage._inputs_moved.
    statement_entry_lineages: dict[str, dict[str, str]] = field(default_factory=dict)

    # Code of a statement the runtime keyed this session -> each set of
    # lineages its inputs had when it ran, the latest last, at most
    # ``ENTRY_HISTORY`` of them. The same text runs in more than one place
    # (``clf.score(X_test, y_test)`` in two cells, a call in each pass of a
    # loop): a run of the first is not one on new inputs because the second
    # ran last. W: StatementProcessor. R: StatementLineage._inputs_moved.
    statement_entry_history: dict[str, list[dict[str, str]]] = field(default_factory=dict)

    # sha256 of every whole-cell source that ran this session, to tell an
    # edited-but-not-rerun seed() cell from one that ran.
    # W: CellExecutor. R: UpstreamChecker.
    executed_cell_source_hashes: set[str] = field(default_factory=set)

    # sha256(cell source) -> the index of the top-level statement that raised
    # when the cell last ran, for a cell whose last run failed. The statements
    # after it never ran, so the upstream simulation stops there rather than
    # crediting (and re-running) them; a run that completes drops the entry.
    # W: CellExecutor. R: VirtualLineage.
    failed_cells: dict[str, int] = field(default_factory=dict)

    # sha256(cell source) -> the names the statement that raised may have
    # changed before it did, for a cell in ``failed_cells``: they hold what
    # the failed run left, which no run of the cells makes, so the upstream
    # check keeps them (and what is built from them) as they are.
    # W: CellExecutor. R: VirtualLineage.
    failed_cell_names: dict[str, frozenset[str]] = field(default_factory=dict)

    # notebook position -> the text the cell there last ran with, as the
    # upstream check saw it. A statement that text held and the cell's
    # running text does not was edited out of the cell.
    # W/R: NotebookSimulator (MismatchClassifier).
    cell_text_at: dict[int, str] = field(default_factory=dict)

    # The notebook position (0-based) of the cell whose own statements run
    # now; None while the upstream check rebuilds the cells above it, and
    # when the check could not place the cell. For warnings that name it.
    # W: UpstreamChecker. R: ForLoopHandler, StatementRandomness.
    running_cell: int | None = None

    # Whether that cell runs on its own: not the first cell, and not right
    # after the cell above it (a re-run, or out of order).
    # W: UpstreamChecker. R: StatementRandomness.
    running_cell_rerun: bool = False

    # name -> (the object it held, by `HeldObject`, its lineage, the statement) for
    # each broken input that statement's own cache hit is to restore (the
    # forward probe): keyed as the restored value, it holds the old one until
    # the hit binds it. A miss must not run on it (``NOTEBOOK-INPUT-UNBUILT``).
    # W: CacheRestorer, UpstreamChecker. R: StatementProcessor.
    probe_held: dict[str, tuple[HeldObject, str | None, str]] = field(default_factory=dict)

    # sha256(cell source) -> the global RNG state after that cell ran, so a
    # downstream draw can be restored to its position-correct state.
    # W: CellExecutor. R: UpstreamChecker.
    rng_post_states: dict[str, Any] = field(default_factory=dict)

    # sha256(cell source) -> the RNG state just before that cell ran, with the
    # seeds in force. Re-executing a draw reproduces it only by rewinding to
    # where it started. Kept only for cells that touched an RNG.
    # W: CellExecutor. R: UpstreamChecker.
    rng_pre_states: dict[str, Any] = field(default_factory=dict)

    # RNG module -> where its global stream stood before cash moved it back to
    # a recorded position (a rewind or a cache hit's replay). A ``no-cache``
    # statement drawing from an unseeded stream resumes from here, so it draws
    # a new value each run instead of the rewound one; the entry is used up.
    # W: RngRewind, StatementRestorer. R/W: StatementRandomness.
    rng_live_states: dict[str, Any] = field(default_factory=dict)

    # (RNG variable, its lineage) -> where that global stream stood under
    # that lineage, taken after a statement that moved it ran or was served.
    # A lineage fixes a seeded stream's position wherever it occurs, so a
    # draw re-run below the same seeds and draws starts from here. Bounded
    # (``RNG_POSITIONS_KEPT``), oldest first out.
    # W: StatementRandomness. R: RngRewind.
    rng_states_by_lineage: OrderedDict[tuple[str, str], Any] = field(default_factory=OrderedDict)

    # A ``position_after`` key of ``rng_states_by_lineage`` -> the lineages
    # the statement's inputs had when it left the stream there. The number
    # of draws can follow an input (``rng.rand(h)``, ``Model(hidden)``):
    # the position is where the statement leaves the stream only under them.
    # W: StatementRandomness. R: RngRewind.
    rng_position_inputs: dict[tuple, dict[str, str]] = field(default_factory=dict)

    # A ``position_after`` key of ``rng_states_by_lineage`` -> the lineage
    # the run gave the stream it left there. The simulation can name that
    # place otherwise (it forwards a lineage an earlier run left, while a
    # hidden seed or memo moved the stream elsewhere this run), so a stream
    # put back from this key takes this name, never the simulation's.
    # W: StatementRandomness. R: RngRewind.
    rng_position_names: dict[tuple, str] = field(default_factory=dict)

    # The global streams the upstream check could not put where a run from
    # the top has them (``RANDOM-STREAM-UNRESTORED``): a draw from one is
    # not stored and its position not kept, until a seed or a hit places it.
    # W: RngRewind, StatementRandomness. R: StatementRandomness.
    rng_unplaced: set[str] = field(default_factory=set)

    # sha256(cell source) -> RNG modules the cell changed at runtime, including
    # draws inside called functions that static analysis cannot see.
    # W: CellExecutor. R: UpstreamChecker.
    observed_rng_cells: dict[str, set[str]] = field(default_factory=dict)

    # sha256(statement source) -> RNG modules the statement drew from without
    # the draw showing in its AST (``rf.fit(X, y)``). Makes the statement read
    # its module's virtual RNG variable, so a re-seed above it re-keys it.
    # W: StatementProcessor. R: the key and lineage builders on both engines.
    observed_rng_statement_draws: dict[str, set[str]] = field(default_factory=dict)

    # sha256(statement source) -> RNG variable -> the lineage the seeded stream
    # had when the statement last drew from it in this kernel: what its key
    # read. The simulation reads a stream nothing above sets from here, not
    # from the live lineage the draw itself (or a later one) moved on.
    # W: StatementProcessor. R: StatementLineage, VirtualLineage.
    rng_read_at_last_draw: dict[str, dict[str, str]] = field(default_factory=dict)

    # sha256(statement source) -> its key -> RNG variable -> the lineage a
    # seed set inside a function it called, which no statement spells
    # (``random.seed`` in a ``functools.cache`` helper it filled), gave the
    # stream once it ran (`adopt_unseen_seeds`, from where the stream stood).
    # The simulation cannot read that position, so it takes the lineage from
    # here for the statement with the same key: without it, every draw (and
    # every ``def`` whose body draws) below keyed on another stream than the
    # kernel's and was run again before each cell below.
    # W: StatementRandomness. R: StatementLineage.
    rng_seeded_unseen_by: dict[str, dict[str, dict[str, str]]] = field(default_factory=dict)

    # `pass_slot` (a statement in one pass of the loops around it) -> the
    # lineages its inputs had when it last ran or was served there. The
    # records by output name (`executed_input_lineages`) and the stored
    # versions of a statement are shared by every pass: compared with them,
    # a miss named the loop variables, which differ from pass to pass.
    # Bounded (`PASS_RECORDS`), oldest first out.
    # W: StatementProcessor. R: the miss reason (`pass_input_change_reason`).
    pass_entry_lineages: dict[str, dict[str, str]] = field(default_factory=dict)

    # sha256(statement source) -> the RNG variables it last drew from while
    # they were unseeded (no lineage): a seed since moved its random state.
    # W: StatementProcessor. R: the miss reason (`rng_reads_changed`).
    rng_unseeded_at_last_draw: dict[str, frozenset[str]] = field(default_factory=dict)

    # Variable -> every content hash seen for it.
    # W: StatementLineageBuilder, both restorers. R: UpstreamChecker.
    variable_hashes: dict[str, set[str]] = field(default_factory=dict)

    # Variable -> the cache key that last produced it.
    # W: StatementLineageBuilder, StatementRestorer. R: freshness checks,
    # end-of-cell persistence, UpstreamChecker.
    variable_sources: dict[str, str] = field(default_factory=dict)

    # The names the cells below the running one read: what a restart may need
    # restored from this cell. None when there is no notebook to read, and
    # then nothing is persisted ahead of need.
    # W: UpstreamChecker (per cell). R: StatementProcessor.end_cell_persistence (RebuildCostLedger).
    read_by_later_cells: Set[str] | None = None

    # The simulation's lineage for every name as of just before the current
    # cell ran. Used for one thing: a name a control structure read that the
    # runtime has no lineage for (bound in the ``%cash_on`` cell, before cash
    # was listening), so its recorded outcome can still match the simulation.
    # W: NotebookSimulator. R: ControlStructureProcessor.
    simulated_lineage: dict[str, str] = field(default_factory=dict)

    # Names in memory whose value can no longer be vouched for and must be
    # re-bound under tracking before a cell uses them: names bound untracked
    # before ``%cash_on`` by a statement that could have read something, and
    # variables built from an edited module. Never a from-imported name itself:
    # re-running the import would put back a key serving the pre-edit value.
    # W: NotebookSimulator, ModuleInvalidator. R/emptied: MismatchClassifier.
    rerun_bindings: set[str] = field(default_factory=set)

    # Bumped on every reload of a tracked module. The simulation caches per-cell
    # results by cell text and files read, which a helper-module edit does not
    # change, so this is part of that cache's key.
    # W: ModuleInvalidator. R: VirtualLineage.
    module_generation: int = 0

    # The names a notebook reaches a reloaded module through (the module, its
    # aliases, every name from-imported from it). The simulation re-simulates
    # from the first cell that reads or from-imports one of them.
    # W: ModuleInvalidator (with each generation). R: VirtualLineage.
    reloaded_names: set[str] = field(default_factory=set)

    # Variable -> its most recent content hash this session.
    # W: StatementLineageBuilder, StatementRestorer, StatementProcessor.
    # R: StatementProcessor (observed mutations), UpstreamChecker.
    current_session_hashes: dict[str, str] = field(default_factory=dict)

    # Variable -> the lineage of each input when its statement last ran.
    # W: StatementLineageBuilder, StatementRestorer, the simulator's restore
    # drain. R: the upstream check, ModuleInvalidator, miss attribution.
    # Its writes are seen by the watches of :attr:`lineage` (see
    # ``LineageStore.watch``): it becomes ``InputLineages`` on construction.
    executed_input_lineages: dict[str, dict[str, str]] = field(default_factory=dict)

    # Cache key -> (files, object-storage URLs) that statement itself read on
    # its last run. The simulation hashes exactly these to reach the lineage
    # the runtime recorded; ``executed_file_deps`` cannot stand in, because it
    # also holds what a variable inherited from its inputs.
    # W: StatementLineageBuilder. R: VirtualLineage, ControlStructureProcessor.
    statement_file_reads: dict[str, tuple[frozenset[str], frozenset[str]]] = field(default_factory=dict)

    # Cache key -> (the ``file_dependencies`` snapshot,) of the entry the
    # statement was last stored as or restored from: each file, folder,
    # probe and remote object with the fingerprint it had. A loop run as one
    # unit is named by it (``ControlStructureProcessor._unit_digest``), so
    # that the loop restored and the loop computed take one name. A fresh
    # tuple each time, so a loop can tell its own record from an older one.
    # W: StatementStore, StatementRestorer. R: ControlStructureProcessor.
    entry_file_states: dict[str, tuple[Mapping[str, Any] | None]] = field(default_factory=dict)

    # Cache key -> the metadata (`StatementCacheMetadata.to_dict`) of the
    # entry the statement was restored from this session, until it runs
    # again. The simulation takes it for an entry gone since (evicted, or
    # dropped as no faster than its compute): the outputs hold what that
    # restore gave them. Without it the simulation built their lineage
    # from the files they inherited, which no run of the statement makes
    # (its own reads are known only once it ran, `statement_file_reads`),
    # and rebuilt them as stale. Session state, like the values it describes.
    # W: StatementRestorer, StatementLineageBuilder. R: StatementLineage.
    restored_entries: LruMemo[str, dict[str, Any]] = field(default_factory=lambda: LruMemo(RESTORED_ENTRIES))

    # Cache key -> the file records that statement made of what it read on
    # its last run this session (``store._RecordsAsRun``), taken when first
    # asked for: what a statement below takes over when the key's entry
    # holds none (not stored, refused, too cheap). Session state: a restart
    # has only what the entries hold.
    # W, R: StatementStore.
    records_as_run: LruMemo[str, Any] = field(default_factory=lambda: LruMemo(RECORDS_AS_RUN))

    # Cache key -> {path: answer} of the existence checks that statement made
    # on its last run without reading the path (``probe_answers``): they join
    # its file component as whether each path is there now.
    # W: StatementLineageBuilder. R: StatementLineage.
    statement_probes: dict[str, dict[str, str]] = field(default_factory=dict)

    # Cache key -> {url: token} of the remote objects that statement read on
    # its last run, each under the token its store gave before the read
    # (``FileAccessTracker.remote_as_read``): what a loop it ran in is named
    # by, in place of a token asked for after the loop.
    # W: StatementLineageBuilder. R: ControlStructureProcessor.
    statement_remote_as_read: dict[str, dict[str, str]] = field(default_factory=dict)

    # The order statements read and wrote files in this session: a counter,
    # the count at each cache key's last read, and per path the count at the
    # notebook's last write of it with the file's `stat_key` right after. A
    # file a statement read and the notebook itself rewrote LATER (``n =
    # int(open(P).read())`` then ``open(P, 'w').write(str(n + 1))``) is no
    # change to that read: a top-to-bottom run read it before the write too,
    # when the write is in the reading cell or one below it (`running_cell`
    # at the read and at the write; None while the upstream check rebuilds).
    # W: _record_file_reads, StatementProcessor._record_file_effects.
    # R: StatementLineage (`rewritten_by_the_notebook_since`).
    file_event_seq: int = 0
    file_read_seq: dict[str, int] = field(default_factory=dict)
    file_read_cell: dict[str, int | None] = field(default_factory=dict)
    own_file_writes: dict[str, tuple[int, tuple[int, int, int], int | None]] = field(default_factory=dict)

    # Cache key -> {output: digest of the value} a ``no-cache`` statement bound
    # on its last run. It goes into those outputs' lineage, so a reader below
    # misses when the value changed; the simulation reads it back to reach the
    # same lineage.
    # W: StatementLineageBuilder. R: StatementLineageBuilder, VirtualLineage.
    no_cache_values: dict[str, dict[str, str]] = field(default_factory=dict)

    # Source hashes of the statements whose last run bound a value holding
    # the id() of an object the notebook holds, keyed by that value
    # (``StatementProcessor._id_held_outputs``): only a run tells what it
    # spells, so a plan of the cell (``plan_cell_run``) never skips one.
    # W: StatementProcessor. R: NotebookSimulator.
    id_keyed_statements: set[str] = field(default_factory=set)

    # Variable -> (the lineage a statement that may have changed it in place
    # gave it, seconds of the change check that gave up on it) when that
    # check ran out of its budget (`value_hash.is_costly`): it counts as
    # changed without being compared, and a miss below it says so.
    # W: StatementLineageBuilder. R: input_change_reason.
    budget_cut_lineages: dict[str, tuple[str, float]] = field(default_factory=dict)

    # magic_base -> {name: digest of the value} for each name a line magic or
    # shell command bound or changed on its last run (``magic_effects``), and
    # every lineage such a name was given by a magic a rebuild never runs
    # (not ``is_rerun_magic``). The simulation reads the digests back to reach
    # the same lineage; the upstream check never rebuilds a name holding one of
    # those lineages from the Python above it.
    # W: StatementProcessor, VirtualLineage. R: VirtualLineage, MismatchClassifier.
    magic_values: dict[str, dict[str, str]] = field(default_factory=dict)
    magic_lineages: set[str] = field(default_factory=set)
    # magic statement code -> (files, remote objects, probes) it read on its
    # last run, folded into its ``magic_base``.
    # W: StatementProcessor. R: StatementProcessor, VirtualLineage.
    magic_file_reads: dict[str, tuple[frozenset[str], frozenset[str], dict[str, str]]] = field(default_factory=dict)
    # Bumped each time a magic records its values: a simulation snapshot of a
    # cell holding magics taken before is out of date.
    magic_generation: int = 0

    # What the environment variables and the data of the user's modules a
    # statement reads held when the runtime last keyed it, and the last change
    # the runtime saw a statement make to each of them (``recorded_reads``).
    # The simulation takes a value from the record where a statement of the
    # notebook changed it, so ``os.environ["MODE"] = "b"`` or ``mylib.K = 7``
    # in a cell BELOW a reader does not re-key the reader; a change made
    # outside the notebook's cells is read live and seen.
    # W: compute_cache_key (runtime keys), StatementProcessor (writes).
    # R: compute_cache_key (other keys), StatementLineageBuilder, StatementLineage.
    reads: ReadRecord = field(default_factory=ReadRecord)

    # Local module name -> the statements that set state on it
    # (``callee_reach.module_state_writes``), in the order they last ran. A
    # reload runs the module's top level again and drops that state; the
    # upstream check rebuilds it from those of them the notebook holds, as
    # it rebuilds a variable (``callee_reach.module_state_names``).
    # W: StatementProcessor. R: ModuleInvalidator.
    module_state_writers: dict[str, list[str]] = field(default_factory=dict)

    # Statement source hash (``statement_source_hash``) -> (the names holding
    # a local module, the modules) the statement set state on when it last
    # ran: what ``module_state_writes`` read in its text, and what running it
    # was seen to rebind (``callee_reach.rebound_modules``). The simulation
    # reads it where it cannot tell itself -- after a restart the module is
    # not loaded, and ``mylib.configure(5)`` reads as a module call -- and
    # takes those names for outputs of the statement, as the runtime did.
    # Kept for a later kernel too (``module_state_key``).
    # W: MutationRouting, control structures; StatementLineage (read back
    # after a restart). R: StatementLineage, ControlSimulation, UpstreamChecker.
    module_state_outputs: dict[str, tuple[frozenset[str], frozenset[str]]] = field(default_factory=dict)

    # Statement source hash -> the names bound to pyplot's current figure and
    # axes (or to an array of Axes holding the current one) when the statement
    # last drew through pyplot (``plt.plot(...)``, ``plt.title(...)``): the
    # runtime took them for changed in place, and the simulation takes them
    # for outputs of the statement as well (``pyplot_draws``).
    # W: StatementProcessor, control structures. R: StatementLineage,
    # ControlSimulation.
    pyplot_draw_outputs: dict[str, frozenset[str]] = field(default_factory=dict)

    # Statement source hash -> (statement, modules) of an earlier kernel's
    # record of a statement that set state on local modules no name of the
    # notebook sees (``helper2.helper.set_k(5)``): the simulation cannot
    # rebuild that state. W: StatementLineage. R/emptied: UpstreamChecker,
    # which reports each one not run in this kernel.
    unheld_module_state: dict[str, tuple[str, frozenset[str]]] = field(default_factory=dict)

    # The local modules the body statements of the top-level loop or branch
    # running now were seen rebinding globals of: the structure's, as the
    # simulation sees it. W: MutationRouting. R: update_lineage_after_execution.
    # Emptied when a top-level structure starts.
    structure_module_writes: set[str] = field(default_factory=set)

    # The names of reloaded modules whose state the next upstream check
    # rebuilds: required inputs of that check, whatever the cell reads.
    # W: ModuleInvalidator. R/emptied: UpstreamChecker.
    module_state_rebuilds: set[str] = field(default_factory=set)

    # Statement source hash -> what of the process (``callee_reach.ENVIRON``,
    # ``CWD``) the statement changed when it ran, in this kernel or, read
    # back, an earlier one (``statement_effects_key``). A restart puts the
    # environment and the working directory back as the shell started them;
    # the upstream check runs again each statement above the cell that
    # changed them and has not run in this kernel (``process_state_ran``).
    # W: MutationRouting; ReexecutionPlanner (read back). R: ReexecutionPlanner.
    process_state_writers: dict[str, frozenset[str]] = field(default_factory=dict)
    # Source hashes of those that ran in this kernel.
    # W: MutationRouting. R: ReexecutionPlanner.
    process_state_ran: set[str] = field(default_factory=set)

    # Statement source hash -> what its runs were seen to change besides the
    # names its text binds (``effects_record.EffectsRecord``): of this
    # kernel's runs, or read back from an earlier kernel's
    # (``statement_effects_key``). The upstream simulation adds it to what
    # the statement's text says. W: StatementRecords; StatementLineage (read
    # back). R: StatementLineage, VirtualLineage.
    effects_records: dict[str, EffectsRecord] = field(default_factory=dict)

    # `outcome_key` (sha256 of ``ast.unparse`` of a top-level
    # if/for/while/with/try, and which copy in its cell it is) ->
    # ({input: lineage at entry}, {var: lineage it left behind}, files behind
    # those, their file-hash component, and {var: lineage its entry holds}
    # for what it moved on after its entry was stored or found). The runtime
    # derives a control structure's output lineages from values, which the
    # simulation cannot reproduce from code; reached again with the same
    # inputs and file state, the simulation takes what the runtime recorded,
    # and a restore of the entry checks it for the lineages it holds.
    # A record of four items holds no entry lineages.
    # W: ControlStructureProcessor. R: VirtualLineage.
    control_outcomes: dict[str, tuple] = field(default_factory=dict)
    # (``outcome_key``, the lineages it read when it ran) -> that run's
    # outcome, in the shape of ``control_outcomes``. Two cells holding a loop
    # of one text file it under one key, and the record by text is the later
    # run's: the simulation of the earlier copy found it read other inputs
    # and fell back on its formula, which no runtime lineage matches, and
    # the check of a cell below took the list both loops fill for a stale one
    # and re-ran what it was built from. Read where the inputs match
    # (`control_outcome`), as ``share_edge_records_at`` is. At most
    # ``CONTROL_OUTCOMES_AT_MAX``, the oldest dropped first.
    # W: ControlStructureProcessor. R: ControlSimulation, LoopRules.
    control_outcomes_at: dict[tuple[str, tuple], tuple] = field(default_factory=dict)

    # Module name -> variables whose stored input lineages need refreshing once
    # that module's import statement re-executes.
    # W: StatementLineageBuilder, ModuleInvalidator. R: ModuleInvalidator.
    granular_preserved_vars: dict[str, set[str]] = field(default_factory=dict)

    # Variable -> {module -> {attributes it read}}.
    # W: StatementLineageBuilder, StatementProcessor.forget_variable.
    # R: ModuleInvalidator, UpstreamChecker.
    module_attribute_deps: dict[str, dict[str, set[str]]] = field(default_factory=dict)

    # Variable -> source module, for ``from X import Y`` bindings.
    # W: StatementLineageBuilder. R: ModuleInvalidator, UpstreamChecker.
    from_import_sources: dict[str, str] = field(default_factory=dict)

    # Variable -> the narrowed source component (only what Y reaches inside X)
    # a ``from X import Y`` name's lineage was built with. On a reload of X the
    # invalidator recomputes it and keeps Y's lineage when it is unchanged,
    # instead of dropping every name X exported.
    # W: StatementLineageBuilder, StatementProcessor.forget_variable.
    # R: ModuleInvalidator.
    from_import_components: dict[str, str] = field(default_factory=dict)

    # Statement source hash -> the receivers its bare method call mutates, so
    # the simulation, which never executes user code, reproduces the runtime's
    # mutation decision.
    # W: StatementProcessor (observed), VirtualLineage (read back from the
    # persisted verdict after a restart). R: both of them.
    mutation_verdicts: dict[str, set[str]] = field(default_factory=dict)

    # Statement source hash -> the variables holding a random generator that
    # the statement was seen drawing from when it last ran or was restored
    # (empty: it read one and left it where it was). Each such variable takes
    # a new lineage (``advanced_carrier_lineage``); the simulation reads this
    # to give it the same one. Absent: the statement read no generator, or has
    # not run this session. The processor also keeps it for a later kernel
    # (``carrier_advances_key``).
    # W: StatementProcessor, StatementLineage (read back from that record
    # after a restart). R: StatementLineage (simulation).
    carrier_advances: dict[str, frozenset[str]] = field(default_factory=dict)

    # (cell index, variable) -> (cell source, ``consumables.consumable_state``
    # token) a consumable, unrestorable input (generator, queue, file handle)
    # held when THAT cell last started. A consumable drains in place, so this
    # is the only way to tell a fresh object from the reader's own leftovers
    # (``consumables.py``). Per cell, not per variable: several cells read one
    # handle in turn, and each must be compared with its own previous entry,
    # never with the position the cell before it started from.
    # W: StaleValueGuard (after the upstream repair). R: StaleValueGuard (the
    # next check of the same cell).
    consumable_bases: dict[tuple[int, str], tuple[str, Any]] = field(default_factory=dict)

    # Source variable -> variables to bump when its lineage bumps through an
    # in-place mutation (a numpy view of it, a groupby holding it). The runtime
    # observes the object graph; the simulation only replays this map.
    # W: StatementLineageBuilder (derivation_edges). R: VirtualLineage.
    derivation_edges: dict[str, set[str]] = field(default_factory=dict)

    # Statement (or control structure) source hash -> the edges it linked
    # (``(src, dst)`` pairs of ``derivation_edges``) when it last ran, or an
    # earlier kernel's record of them (``share_edges_key``), once read. The
    # simulation replays a statement's record where the runtime linked them,
    # so a restart, or an edit that rebinds a name, leaves the edges as a
    # run from the top would.
    # W: StatementProcessor, control structures, StatementLineage (read back
    # after a restart). R: StatementLineage, ControlSimulation, the hit path.
    share_edge_records: dict[str, frozenset[tuple[str, str]]] = field(default_factory=dict)
    # (Structure source hash, the lineages it read when it ran) -> the edges
    # that run linked. Two loops of one text in two cells link apart (one
    # finds the records it reads held by its list alone, the other also by a
    # tuple built between them), and the one record by text is the later
    # run's: the simulation of the earlier one moved what only the later one
    # linked. Read where the inputs match, as ``control_outcomes`` are; a
    # statement's under its cache key (``{"": key}``), which holds them.
    # W: StatementRecords. R: ControlSimulation.
    share_edge_records_at: dict[tuple[str, tuple], frozenset[tuple[str, str]]] = field(default_factory=dict)
    # The keys of ``share_edge_records_at`` a simulation looked up and found
    # no record under: a snapshot simulated then took the record by text,
    # and a run that keeps one under such a key changes what it reads. A
    # run under a key no simulation asked for changes nothing a snapshot
    # read. Past ``SHARE_RECORD_MISSES_MAX`` keys, every new record counts
    # (``share_record_misses_overflowed``).
    # W: StatementLineage.share_record_at. R: StatementRecords.note_share_edges.
    share_record_misses: set[tuple[str, tuple]] = field(default_factory=set)
    share_record_misses_overflowed: bool = False
    # The source hash of each change a run made to ``share_edge_records``,
    # in order: its length is the generation a simulation snapshot keeps. A
    # snapshot taken before a record of one of its statements changed is
    # simulated again.
    share_edge_changes: list[str] = field(default_factory=list)
    # The source hash -> the index of its last change in
    # ``share_edge_changes``: a snapshot asks whether one of its statements
    # changed after its generation without reading the changes since, a
    # list growing with every statement run. W: `note_share_edge_change`.
    share_edge_last_change: dict[str, int] = field(default_factory=dict)
    # Class name -> the source hashes of the statements whose run changed
    # the class in place or left a value on it (``sbox.hold(d)`` through
    # ``type(self).held``): a re-run of another cell that changes the class
    # puts its state back instead of re-running its def, which would drop
    # what these did. Dropped when a statement binds the name afresh.
    # W: StatementProcessor. R: StaleValueDetector.
    class_changed_by: dict[str, set[str]] = field(default_factory=dict)

    # Cache key -> {variable: its lineage before} for each statement whose
    # run or hit moved on the lineages of the variables stored with its
    # outputs (``StatementCacheMetadata.holders``, ``held_lineage``) this
    # session. The simulation reads the entry's own record first; this is for
    # an entry it cannot see (evicted), so it still moves them as the runtime
    # did.
    # W: StatementProcessor. R: StatementLineage (simulation).
    held_with: dict[str, dict[str, str]] = field(default_factory=dict)

    # The content digest of each frame, series or array seen bound, and the
    # lineage of the first value seen with it (`value_cutoff`).
    # W: StatementLineageBuilder (a statement that ran), apply_restored_var
    # and the simulation's restore (an entry's ``output_digests``).
    # R: StatementLineageBuilder, StatementStore (the digests an entry keeps).
    value_cutoff: ValueCutoff = field(default_factory=ValueCutoff)

    # The writers a statement was refused for this session (NOTEBOOK-UNSEEN-
    # WRITES), by its text and place: a later run that did not reach them (a
    # ``cached_property`` filled, a hash a tuple kept) is not stored while
    # one is still alive.
    # W/R: StatementProcessor._refuse_unseen_writes.
    unseen_refused: dict[str, tuple[str, list[Any]]] = field(default_factory=dict)

    # The statements, by text and place, whose last run was refused only for
    # code a garbage collection ran in it (a ``__del__``, a weakref callback):
    # garbage left over from earlier work, or the statement's own. Their next
    # run starts with a collection, which frees what was left over, so a
    # finalizer inside it is the statement's.
    # W/R: StatementProcessor._refuse_unseen_writes, StatementProcessor.process.
    collect_first: dict[str, None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.executed_input_lineages, InputLineages):
            self.executed_input_lineages = self.lineage.input_lineages(self.executed_input_lineages)

    def note_share_edge_change(self, source_hash: str) -> None:
        """Record that a run changed the share-edge record of the statement
        with *source_hash* (``share_edge_changes``)."""
        self.share_edge_last_change[source_hash] = len(self.share_edge_changes)
        self.share_edge_changes.append(source_hash)

    def note_control_outcome(self, key: str, outcome: tuple) -> None:
        """Record *outcome* of the structure filed under *key*
        (``outcome_key``): as its latest (``control_outcomes``) and under the
        lineages it read (``control_outcomes_at``)."""
        self.control_outcomes[key] = outcome
        at = self.control_outcomes_at
        where = (key, tuple(sorted(outcome[0].items())))
        at.pop(where, None)
        if len(at) >= CONTROL_OUTCOMES_AT_MAX:
            del at[next(iter(at))]
        at[where] = outcome

    def control_outcome(self, key: str, entry: Mapping[str, str] | None = None) -> tuple | None:
        """The outcome recorded for the structure filed under *key*: the run
        that read *entry*, when one did, else the latest run's."""
        if entry is not None:
            found = self.control_outcomes_at.get((key, tuple(sorted(entry.items()))))
            if found is not None:
                return found
        return self.control_outcomes.get(key)

    def note_share_record_miss(self, key: tuple[str, tuple]) -> None:
        """Record that a simulation found no record under *key*
        (``share_record_misses``)."""
        if self.share_record_misses_overflowed:
            return
        misses = self.share_record_misses
        if len(misses) >= SHARE_RECORD_MISSES_MAX and key not in misses:
            misses.clear()
            self.share_record_misses_overflowed = True
            return
        misses.add(key)

    def share_record_was_missed(self, key: tuple[str, tuple]) -> bool:
        """Whether a simulation may have looked for a record under *key*
        and found none (``share_record_misses``); forgets it."""
        if self.share_record_misses_overflowed:
            return True
        if key in self.share_record_misses:
            self.share_record_misses.discard(key)
            return True
        return False

    def share_edges_changed_since(self, generation: int, source_hashes: Iterable[str]) -> bool:
        """Whether the record of one of *source_hashes* changed at or after
        *generation* (an index into ``share_edge_changes``)."""
        last = self.share_edge_last_change
        return any(last.get(h, -1) >= generation for h in source_hashes)

    def files_read_into(self, names: Iterable[str]) -> frozenset[str]:
        """The files the values of *names* were read from, as recorded now."""
        deps = self.executed_file_deps
        found: set[str] = set()
        for name in names:
            found.update(deps.get(name, ()))
        return frozenset(found)

    def reset_session_state(self) -> None:
        """Forget everything this session recorded, as a fresh kernel would.

        Every field goes back to its default. Containers are emptied in place
        rather than replaced, because the components above hold this object
        and may hold its containers too; a replaced dict would leave them
        reading the old one.
        """
        from cash.tracking import lookups_seen

        lookups_seen.forget()
        for f in fields(self):
            current = getattr(self, f.name)
            if has_attribute(current, "clear"):
                current.clear()
            elif f.default_factory is not MISSING:
                setattr(self, f.name, f.default_factory())
            else:
                setattr(self, f.name, f.default)

    @property
    def variable_lineage(self) -> Mapping[str, str]:
        """A read-only live view of :attr:`lineage`; write through the store."""
        return self.lineage.view
