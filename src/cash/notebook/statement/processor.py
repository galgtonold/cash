"""Core statement processing: analysis, cache lookup, execution, and lineage tracking."""

from __future__ import annotations

import ast
import collections
import contextlib
import functools
import gc
import hashlib
import io
import itertools
import logging
import operator
import os
import secrets
import sys
import types
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from cash import _plain_data, rewrite_in_place, stored_pickle, value_hash
from cash._active import default_cash
from cash._clock import perf_counter as _perf_counter
from cash._user_attrs import attribute_or, instance_of, is_routine
from cash.backends import memory_backend
from cash.backends.persistence_policy import COMPUTE_FLOOR_S, PersistencePolicy
from cash.control_markers import has_marker
from cash.diagnostics import log_diagnostic, warn_diagnostic
from cash.exceptions import (
    CacheKeyComputationError,
    CashCacheIneffectiveWarning,
    CashImpurityWarning,
    CashWarning,
)
from cash.lineage_tag import clear_tags, tags_untrusted
from cash.mutation_fingerprint import mutation_fingerprint, reads_beyond_content
from cash.notebook import shadow as _shadow
from cash.notebook._protocols import CashInstanceProtocol, ShellProtocol
from cash.notebook.cache_key import (
    THE_STATEMENT,
    CacheKeyContext,
    CacheKeyResult,
    called_function_globals,
    compute_cache_key,
    import_body_modules,
    imported_since,
    statement_source_hash,
    unkeyed_reach,
    unloaded_body_imports,
)
from cash.notebook.cache_status import CacheStatus, ExecutionResult
from cash.notebook.call_effects import DigestHandoff
from cash.notebook.compiled_source import register_cell_source
from cash.notebook.consumables import (
    LOCK,
    STREAM,
    UNREAD,
    drawn_stream_inputs,
    drawn_stream_inputs_why,
    effect_calls_on_functions,
    moved_through_callables,
    with_other_names,
    without_read_handles,
)
from cash.notebook.per_item_reruns import MIN_COST_S as PER_ITEM_MIN_COST_S
from cash.notebook.read_handles import reaches_read_handle
from cash.notebook.statement import reducer_writes, sparse_order
from cash.notebook.statement._metadata import StatementCacheMetadata
from cash.notebook.statement.amplification import AmplificationGuard
from cash.notebook.statement.call_routing import CallRouting
from cash.notebook.statement.capture import display_execution_output, make_capture_ctx, unshown_output
from cash.notebook.statement.carrier_advances import (
    advance_carriers,
    carrier_candidates,
    carriers_an_entry_advanced,
)
from cash.notebook.statement.control_body import is_control_body, is_one_structure
from cash.notebook.statement.derivation_edges import (
    apply_share_record,
    bound_names,
    link_memory_homes,
    logging_edges,
    own_share_edges,
    read_only_view_homes,
    record_shared_object_edges,
    shared_object_partners,
    unlink,
)
from cash.notebook.statement.directives import statement_directives
from cash.notebook.statement.evictions import EvictedRecomputes
from cash.notebook.statement.expression_memo import ExpressionMemo
from cash.notebook.statement.file_deps import StatementFileDeps
from cash.notebook.statement.freshness import CacheFreshnessChecker
from cash.notebook.statement.hit import CacheHitServer
from cash.notebook.statement.identity_holders import (
    ID_KIND,
    IdentityHeld,
    identity_held_reason,
    reading_every_spelling,
)
from cash.notebook.statement.imports import (
    import_bindings_hold,
    import_needs_reexecution,
    import_source_modules,
    redundant_import_names,
)
from cash.notebook.statement.in_loop import InLoopChanges
from cash.notebook.statement.input_change import (
    input_change_reason,
    note_pass_entry,
    pass_input_change_reason,
    pass_slot,
    random_state_change_reason,
    stored_input_change_reason,
    version_slot,
)
from cash.notebook.statement.last_runs import KeyParts, LastRuns
from cash.notebook.statement.lineage import StatementLineageBuilder, clear_rebound_edges
from cash.notebook.statement.lookup import StatementLookup
from cash.notebook.statement.miss_guard import GUARD_SKIP_REASON, MissGuard
from cash.notebook.statement.mutation_routing import MutationRouting, rebound_only
from cash.notebook.statement.mutations import MutationClassifier
from cash.notebook.statement.output_refusals import is_history_name, live_shared_reason, unrestorable_output_reason
from cash.notebook.statement.randomness import StatementRandomness
from cash.notebook.statement.rebuild_cost import RebuildCostLedger
from cash.notebook.statement.records import StatementRecords
from cash.notebook.statement.restore import StatementRestorer, rng_replay_is_current
from cash.notebook.statement.results import COST_MODEL_KEYS, ProcessResult
from cash.notebook.statement.run import (
    ECHO_FIELD,
    LOOP_ITERABLE_NAME,
    MEMO_ANSWERS_NAME,
    NO_LOOP_ITERABLE,
    NO_REMOTE_READS,
    CodeRunner,
    StatementExecution,
    StatementRun,
    error_result,
    over_the_handed_iterable,
)
from cash.notebook.statement.served_frame_writes import ServedFrameWrites
from cash.notebook.statement.share_giveups import CostlyDigests, ShareGiveUps
from cash.notebook.statement.store import StatementStore
from cash.notebook.statement.unstored import MEMORY_ONLY, UnstoredNotes
from cash.notebook.tracking_state import ENTRY_HISTORY, TrackingState
from cash.notebook.versioned_json_store import resolve_cache_dir
from cash.purity import is_known_pure, is_stateful
from cash.tracking.file_tracker import unrecorded_reads, unseen_native_reads

from ..._type_memo import class_dict, class_mro, class_name, mro_of
from ...analysis.analysis_budget import (
    ANALYSIS_BUDGET_REASON,
    AnalysisBudget,
    AnalysisBudgetExceeded,
    analysis_budget,
    analysis_budget_seconds,
    no_analysis_budget,
)
from ...analysis.annotations import CacheAnnotation
from ...analysis.ast_util import called_names, handed_names, parse_cached, resolve_dotted_name, walk_tree
from ...analysis.cacheability import analyze_statement, statement_writes_files
from ...analysis.cacheability_decision import (
    analysis_failed,
    cacheability_verdict,
    identity_coupled_reason,
)
from ...analysis.code_analyzer import CodeAnalyzer, calls_ipython, statement_code
from ...analysis.handed_callables import answers_shared, forget_held_answers, new_analysis_round, stop_sharing_answers
from ...analysis.mutation_effects import (
    StatementEffects,
    live_function_source,
    statement_effects,
)
from ...analysis.namespace_effects import (
    forget_handoffs,
    statement_calls_through_ctypes,
    statement_calls_user_writer,
    statement_starting_workers,
)
from ...analytics import AnalyticsManager
from ...loaded_modules import loaded_module
from ...tracking import lookups_seen, process_registries, reference_states
from ...tracking.env_reads import environment_digests
from ...tracking.env_reads import recording as recording_env_reads
from ...tracking.file_dep_snapshot import file_state_epoch, probe_answers, young_digests_kept
from ...tracking.file_tracker import FileAccessTracker
from ...tracking.function_tracker import FunctionTracker
from ...tracking.randomness import (
    advanced_rng_lineage,
    capture_rng_state,
    carrier_positions,
    drawn_rng_vars,
    hidden_lineage_writes,
    moved_carrier_names,
    restore_rng_state,
    rng_carrier_kind,
    rng_virtual_var,
)
from ...tracking.trace_recorder import other_thread_alive
from ...tracking.tracker_context import untracked
from .. import helper_memos
from ..anchors import MEMORY_HOME, anchor_digests, array_digest, array_memory_held_apart, memory_homes
from ..borrowed_memory import borrowed_memory_names, lazy_frame_sources
from ..callee_reach import (
    CWD,
    ENVIRON,
    REGISTRY,
    import_state_writes,
    library_streams_read,
    module_globals,
    module_state_writes,
    reads_a_builtin,
    rebound_modules,
)
from ..held_functions import close_walk_share, drop_shared_walks, walks_shared
from ..holder_patches import holder_patches
from ..lineage_formula import (
    forward_helpers,
    held_lineage,
    keep_held_lineage,
    key_hidden_reads,
    no_cache_value_digest,
    note_rng_read,
    rng_reads_now,
    use_lineage_alias_store,
)
from ..magic_effects import (
    is_magic_statement,
    is_rerun_magic,
    magic_base,
    magic_effects,
    magic_files,
    magic_output_lineage,
    magic_rng_advances,
    simulation_cell,
)
from ..plot_outputs import PLOT_FACTS, is_pyplot_reason, statement_plot_facts
from ..pyplot_draws import holds_artists, pyplot_draw_names
from ..pyplot_state import CHANGED_PYPLOT_REASON, pyplot_state
from ..recorded_reads import note_writes, snapshot
from ..restored_var import FORWARD_PROBE_PLACEHOLDER, apply_held_var
from ..run_memo import forget_file_state_this_run
from ..shared_objects import (
    VALUE_TYPES,
    GaveUp,
    ViewBasesCutShort,
    WalkBudgetExceeded,
    anchors_held,
    check_walk_budget,
    children_of,
    forget_heap_unreadable,
    heap_unreadable,
    history_names,
    holds_part_of,
    is_value,
    library_exact_values,
    library_value_types,
    names_holding_alone,
    names_reaching,
    note_raw_attribute_writes,
    output_history,
    owners_sharing,
    referring_names,
    scalar_identity,
    scalar_identity_news,
    share_group,
    turn_on_scalar_identity,
    view_base_names,
    walk_budget,
)
from ..value_cutoff import LineageAliasStore, ValueLineageLog, use_value_lineage_log
from ..write_observer import (
    OBSERVED_EFFECT_REASON,
    child_works,
    children_left_running,
    keeps_a_write,
    kept_writes,
    observe_writes,
)
from . import hidden_generators, in_place
from .collect_first import CollectFirstStore
from .digest_carry import DigestCarry
from .lineage import note_own_writes
from .observed_draws import ObservedDrawStore
from .thread_reach import ThreadReach
from .unseen_writes import (
    COLLECTED_ONLY_REASON,
    COULD_RUN_REASON,
    COULD_RUN_TOO_BIG_REASON,
    LEFT_FINALIZER_REASON,
    PROCESS_REGISTRY_REASON,
    SET_LATER,
    SET_LATER_REASON,
    UNREADABLE,
    UNREADABLE_REASON,
    UNSEEN_WRITES_REASON,
    called_methods,
    finalizer_left,
    finalizer_writer,
    finalizers_made,
    live_writers,
    unreadable_changers,
    unseen_writers,
    writers_without_a_trace,
)

__all__ = ["StatementProcessor", "is_control_body"]

#: Why a statement that put an answer another holder holds into a helper
#: memo is not stored (``NOTEBOOK-MEMO-SHARED``).
MEMO_ANSWER_HELD_REASON = (
    "It filled a helper memo with an answer something outside its outputs holds too: "
    "served, the memo would get a copy (statement re-executes)"
)

# Debug log prefixes — module-level constants for filtering and consistency.
_LOG_PROCESSOR = "[PROCESSOR]"

#: How long the share check of a statement's outputs may take: a multiple of
#: what the statement cost, but not less than a tenth of a second. A second
#: let a 0.05 s loop over a big list of sessions take 1.1 s, every run: past
#: the budget the statement only re-runs, which costs what it is worth.
SHARE_CHECK_FACTOR = 2.0
SHARE_CHECK_FLOOR_S = 0.1
#: The least time that share check takes for a statement marked
#: ``@cash:persist``: the user has said storing it is worth its cost, so the
#: check is not cut to what the statement took. A loop of 1,500 small frames
#: ran 0.03 s, and walking what they hold took 0.10 to 0.16 s of the 0.1 s
#: floor, so the persisted loop ran again three runs in four.
SHARE_CHECK_PERSIST_FLOOR_S = 1.0
#: The least time the search for the variables sharing an object with a
#: statement's outputs takes when the share check could not say
#: (`referring_names`).
SHARE_FALLBACK_FLOOR_S = 1.0
#: How long the in-place-edit digests of the variables a statement may leave
#: holding a changed object take (`StatementRun.holder_digests`), each way
#: (before the statement runs, and after): `HOLDER_DIGEST_FACTOR` of what
#: the statement last took, at least `HOLDER_DIGEST_FLOOR_S` and at most
#: `HOLDER_DIGEST_BUDGET_S`. No value is read past it, nor marked costly for
#: other checks by it (`budgeted_hash`, ``remember=False``). One not digested
#: in time moves on, as every holder did before. A forest of 100 trees, 85
#: MB pickled, digests in 0.06 s; ``a[0] = 1.0`` on an array 22 names hold
#: reads none of them (`_holds_one_of`).
HOLDER_DIGEST_BUDGET_S = 1.0
HOLDER_DIGEST_FLOOR_S = 0.1
HOLDER_DIGEST_FACTOR = 0.5
#: How deep, and over how many objects, `_holds_one_of` looks.
_HOLDS_DEPTH = 2
_HOLDS_ITEMS = 2000
#: The packages of the kernel's own objects, left out of the share check
#: (`StatementProcessor._kernel_object`).
_KERNEL_PACKAGES = frozenset({"IPython", "ipykernel"})
#: How many statements refused for an unseen writer are remembered.
_UNSEEN_REFUSED_KEPT = 1024


def _refuse_unanalysed(run: StatementRun, check: str, exc: BaseException) -> None:
    """Refuse to store *run*: a *check* that guards its entry raised *exc*.
    "Could not tell" is not "found nothing": the statement runs every time,
    and the user is told once (``NOTEBOOK-ANALYSIS-FAILED``)."""
    run.skip_cache = True
    run.metrics["uncacheable_reasons"].append(analysis_failed(check, exc))


#: The messages `_log_once` has logged at warning level.
_LOGGED_ONCE: set[str] = set()


def _log_once(message: str, code: str) -> None:
    """Log that a check on *code* raised and what follows is the safe side
    of it: at warning level the first time for each *message*, at debug
    level after. Call it from the ``except`` block."""
    level = logging.DEBUG if message in _LOGGED_ONCE else logging.WARNING
    _LOGGED_ONCE.add(message)
    logger.log(level, f"%s {message}", _LOG_PROCESSOR, code[:80], exc_info=True)


def _may_hold_memory(value: Any) -> bool:
    """Could another value borrow *value*'s memory? Not a module, class or
    function, nor a number or a string."""
    if issubclass(type(value), (types.ModuleType, type, types.FunctionType, types.BuiltinFunctionType)):
        return False
    return not isinstance(value, (int, float, complex, str, bool, type(None)))


def _changed_by_rebinding_only(value: Any) -> bool:
    """Whether *value* is a module, class or function: what a cell does to
    one, as far as a lineage tells, is bind its name again."""
    return instance_of(value, (types.ModuleType, type)) or is_routine(value)


def _fingerprint(value: Any) -> str | None:
    """*value*'s ``mutation_fingerprint``, or None when it cannot be taken."""
    try:
        return mutation_fingerprint(value)
    except Exception:  # noqa: BLE001 - fails closed: user code in a value's hash or pickle: count it as changed
        return None


class _TooCostly(Exception):
    """A value's digest did not finish within its budget."""


def _bounded_fingerprint(
    value: Any, compute_hash: Callable[[Any], str], seconds: float, out_of_time: list[bool] | None = None
) -> str | None:
    """*value*'s ``mutation_fingerprint``, its content read within *seconds*
    (`budgeted_hash`, not run on past them, nor marking the value costly for
    other checks); None when it cannot be taken or not in time, and then
    ``True`` appended to *out_of_time* when it was the time."""
    if seconds <= 0:
        return None
    try:
        if reads_beyond_content(value):
            # Read part by part, past the budget's reach: moves on.
            return None
    except Exception:  # noqa: BLE001 - fails closed: a value whose attribute lookups raise: moves on
        return None

    def content(obj: Any) -> str:
        digest = value_hash.budgeted_hash(obj, compute_hash, seconds, remember=False)
        if digest is None:
            if out_of_time is not None:
                out_of_time.append(True)
            raise _TooCostly
        return digest

    try:
        return mutation_fingerprint(value, content)
    except Exception:  # noqa: BLE001 - fails closed: user code in a value's hash or pickle, or too costly: count it as changed
        return None


def _holds_one_of(value: Any, ids: set[int]) -> bool:
    """Whether *value* is, or holds within `_HOLDS_DEPTH` steps (items of a
    list, tuple, set or dict, attributes of an object), an object whose id
    is in *ids*: a holder of the very object a statement may change, which
    moves with it and is not worth a digest (``k0 = [a]`` before
    ``a[0] = 1.0``). Counts objects, not time, so the answer does not
    depend on the machine's load; past `_HOLDS_ITEMS` it says no."""
    seen: set[int] = set()
    frontier = [value]
    for _ in range(_HOLDS_DEPTH + 1):
        nxt: list[Any] = []
        for obj in frontier:
            if id(obj) in ids:
                return True
            if id(obj) in seen or len(seen) >= _HOLDS_ITEMS:
                continue
            seen.add(id(obj))
            t = type(obj)
            try:
                if t in (list, tuple, set, frozenset):
                    nxt.extend(obj)
                elif t is dict:
                    nxt.extend(obj.values())
                elif not issubclass(t, (str, bytes, int, float, complex, bool, type(None), type)):
                    attrs = attribute_or(obj, "__dict__", None)
                    if type(attrs) is dict:
                        nxt.extend(attrs.values())
            except Exception:  # noqa: BLE001 - fails closed: a value whose iteration raises: looked no further
                continue
        frontier = nxt[:_HOLDS_ITEMS]
    return False


def share_check_budget(cost: float) -> float:
    """Seconds the share check of a statement that took *cost* may take."""
    return max(SHARE_CHECK_FLOOR_S, SHARE_CHECK_FACTOR * cost)


#: The builtins whose result can spell an object's address: ``id(x)``, and
#: ``repr(x)`` of an object without a ``__repr__`` of its own.
_ID_SPELLERS = frozenset({"id", "repr"})


def store_share_budget(cost: float, persist: bool) -> float:
    """Seconds the share check that decides whether a statement that took
    *cost* is stored may take: `share_check_budget`, and at least
    `SHARE_CHECK_PERSIST_FLOOR_S` under ``@cash:persist`` (*persist*)."""
    budget = share_check_budget(cost)
    return max(budget, SHARE_CHECK_PERSIST_FLOOR_S) if persist else budget


_LOG_DEBUG = "[DEBUG]"
_LOG_MUTATION = "[MUTATION]"
_LOG_CACHE_HIT = "[CACHE_HIT_DEBUG]"
_LOG_CACHE = "[CACHE]"
_LOG_CACHE_DEBUG = "[CACHE DEBUG]"
_LOG_OPTIMIZATION = "[OPTIMIZATION]"
_LOG_FORBIDDEN = "[FORBIDDEN]"
_LOG_ANNOTATION = "[ANNOTATION]"

#: Why a statement that runs a magic or a shell command is not cached.
_IPYTHON_REASON = "Runs an IPython magic or shell command, which cash cannot see into, so it runs every time"
#: The miss reason of a statement marked ``# @cash:no-cache``.
NO_CACHE_REASON = "marked # @cash:no-cache, so it runs every time"
#: The miss reason of an import, which is never stored.
IMPORT_REASON = "an import is never stored: it runs whenever what it binds is not already in place"

#: Why a statement that read a file replaced while it ran is not cached.
INPUT_CHANGED_REASON = (
    "A file it read changed while it ran, so this run is not cached: the next run reads the settled file"
)


logger = logging.getLogger(__name__)


#: The share of a statement's run time its store may spend pickling an
#: output whose change check ran out of budget (`_keeping_outputs`). A hit
#: reads those bytes back in about the time they took to make, or longer:
#: past half the statement's run, keeping them saves little, and the store
#: gives them up having spent at most that.
PAST_BUDGET_SHARE = 0.5

#: The level a hint's own error is logged at (`_note_per_item_rerun`,
#: `_note_round_trips`): debug, as a hint never breaks a statement. The test
#: suite raises it to warning, so an error there shows with a failing test
#: instead of passing for a hint that had nothing to say.
HINT_ERROR_LEVEL = logging.DEBUG

#: What `_keeping_outputs` reads an unbound name as.
_ABSENT = object()


def _describe_streams(streams: frozenset[str] | set[str]) -> str:
    """*streams*, global random stream modules, as a reason names them."""
    names = {"random": "Python's random stream", "numpy.random": "NumPy's global random stream"}
    return " and ".join(names.get(module, f"{module}'s random stream") for module in sorted(streams))


def _entry_values(cached_data: Any) -> dict[str, Any] | None:
    """The values a stored entry held, by name; None when it says none."""
    variables = cached_data.get("variables") if isinstance(cached_data, dict) else None
    return variables if isinstance(variables, dict) else None


#: Most items, of all the lists, tuples and dicts among a statement's
#: inputs together, whose classes `_classes_with_state` reads, and how deep
#: it reads into lists of lists: ``boxes[64].hold(d)`` and
#: ``boxes[0][0].hold(d)`` reach their object through one. Past them it
#: cannot tell which class a call reached.
_ITEMS_READ = 1_000_000
_DEPTH_READ = 4
#: Items `_classes_with_state` neither counts nor looks into.
_ATOMS = frozenset({int, float, complex, bool, str, bytes, type(None)})


def _calls_a_method(tree: ast.AST | None) -> bool:
    """Whether *tree* calls anything: a method (``boxes[0].hold(d)``), or a
    function handed the object (``keep(sbox, d)`` doing ``type(o).held``)."""
    return tree is not None and any(isinstance(node, ast.Call) for node in walk_tree(tree))


def _classes_with_state(
    values: list[Any], user_ns: Mapping[str, Any], value_types: tuple[type, ...]
) -> tuple[dict[str, set[str]], bool]:
    """``(found, unread)``: the notebook's classes with state of their own
    (an attribute that is no value, function or class) around *values*: a
    class among them, its bases and its metaclass's, and for any other value
    the same of its class, or of the classes of what it holds
    (`_items_held`), and of theirs (`_ITEMS_READ` objects that are no number
    or string, `_DEPTH_READ` levels); a container of another kind that is no
    value is left unread. Each by its name,
    with the names of the classes of *values* it came from
    (`_link_inputs_kept_by`). *unread* is True when items were left unread."""
    if not values:
        # Nothing to read around: the namespace is not looked through.
        return {}, False
    named = {id(value): name for name, value in user_ns.items() if instance_of(value, type)}
    if not named:
        return {}, False
    found: dict[str, set[str]] = {}
    left = _ITEMS_READ
    unread = False
    stateful: dict[int, bool] = {}

    def has_state(cls: type) -> bool:
        key = id(cls)
        if key not in stateful:
            stateful[key] = _has_class_state(cls, value_types)
        return stateful[key]

    # Once every class with state is among the classes reached, reading on
    # finds nothing new. Read on first need: with ``from pylab import *``
    # the namespace binds hundreds of classes, and reading each one's
    # attributes twice a statement was most of a one-line statement's time.
    wanted: set[int] | None = None
    for value in values:
        if instance_of(value, (types.ModuleType, types.FunctionType)) or is_value(value, value_types):
            continue
        if instance_of(value, type):
            classes = {value}
        else:
            classes = {type(value)}
            # Read a level at a time, each kind of holder in one go, at C
            # speed: 100,000 objects in a list cost what 100,000 ints do.
            level: dict[type, list[Any]] = {type(value): [value]}
            depth = 0
            while level:
                if wanted is None:
                    wanted = {key for key, name in named.items() if has_state(user_ns[name])}
                if wanted <= _reached(classes):
                    break
                held: list[Any] = []
                for kind, group in level.items():
                    held.extend(_items_held(kind, group, named))
                kinds_of = list(map(type, held))
                kinds = set(kinds_of)
                if kinds <= _ATOMS:
                    break
                # Numbers and strings (``sum(big)``) keep nothing and cost
                # none of the budget, nor do numpy's scalars and pandas'
                # times (`library_exact_values`), whose classes are still
                # among those reached: three million Timedeltas a loop
                # collected (``deltas += list(group['t'].diff())``) ran it
                # every time.
                plain = _ATOMS | library_exact_values()
                left -= len(held) - sum(map(plain.__contains__, kinds_of))
                if left < 0 or depth >= _DEPTH_READ:
                    unread = True
                    break
                classes |= kinds
                level = {}
                for kind in kinds - _ATOMS:
                    if _read_into(kind, named):
                        level[kind] = list(
                            itertools.compress(held, map(operator.is_, kinds_of, itertools.repeat(kind)))
                        )
                    elif issubclass(kind, Collection) and not is_value(held[kinds_of.index(kind)], value_types):
                        # A container of a kind cash does not read into.
                        unread = True
                depth += 1
        for cls in classes:
            origin = named.get(id(cls))
            for related in (*class_mro(cls), *mro_of(type(cls))):
                name = named.get(id(related))
                if name is not None and has_state(related):
                    found.setdefault(name, set()).update({origin} if origin else ())
    return found, unread


def _reached(classes: set[type]) -> set[int]:
    """The ids of *classes* and of the classes they derive from."""
    return {id(related) for cls in classes for related in (*class_mro(cls), *mro_of(type(cls)))}


def _read_into(kind: type, named: Mapping[int, str]) -> bool:
    """Whether `_items_held` reads into a value of *kind*."""
    return issubclass(kind, (list, tuple, dict, set, frozenset, collections.deque)) or _notebook_class(kind, named)


def _notebook_class(kind: type, named: Mapping[int, str]) -> bool:
    """Whether *kind* is a class the notebook defines and binds: a library's
    objects (an estimator holding its steps) are not read into."""
    return id(kind) in named and attribute_or(kind, "__module__", None) == "__main__"


def _items_held(kind: type, group: list[Any], named: Mapping[int, str]) -> Iterable[Any]:
    """What the values of *group*, all of *kind*, hold that
    `_classes_with_state` reads, by the base type's own methods: the items of
    a list, tuple, set, frozenset or deque, the keys and values of a dict,
    the stored attributes of an object of a class the notebook defines."""
    chain = itertools.chain.from_iterable
    for base in (list, tuple, frozenset, set, collections.deque):
        if issubclass(kind, base):
            return chain(map(base.__iter__, group))
    if issubclass(kind, dict):
        return itertools.chain(chain(map(dict.keys, group)), chain(map(dict.values, group)))
    if not _notebook_class(kind, named):
        return ()
    try:
        return list(chain(map(dict.values, map(_ATTRIBUTES, group))))
    except (AttributeError, TypeError):  # a __dict__ of its own making, or none
        attributes = [attribute_or(obj, "__dict__", None) for obj in group]
        return chain(map(dict.values, (a for a in attributes if isinstance(a, dict))))


_ATTRIBUTES = operator.attrgetter("__dict__")


#: Most objects `_class_state` reads of one class.
_STATE_READ = 1_000


def _class_state(cls: type) -> tuple | None:
    """What *cls* keeps in its own attributes, by identity and length, down
    through lists, tuples, dicts, sets and objects' attributes: equal before
    and after a statement when it put nothing on the class. None past
    `_STATE_READ` objects, when it cannot tell."""
    out: list[Any] = []
    stack: list[Any] = _own_attributes(cls)
    seen: set[int] = {id(cls)}
    while stack:
        value = stack.pop()
        out.append(id(value))
        if id(value) in seen or instance_of(value, (types.ModuleType, types.FunctionType)):
            continue
        if instance_of(value, type):
            # A class defined inside it (``cls.Store.held``) keeps its
            # state as the class does; another class is its own.
            if attribute_or(value, "__module__", None) == attribute_or(cls, "__module__", None) and attribute_or(
                value, "__qualname__", ""
            ).startswith(attribute_or(cls, "__qualname__", "") + "."):
                seen.add(id(value))
                stack.extend(_own_attributes(value))
            continue
        seen.add(id(value))
        if len(seen) > _STATE_READ:
            return None
        if type(value) in (list, tuple, set, frozenset, collections.deque):
            out.append(len(value))
            stack.extend(value)
        elif type(value) is dict:
            out.append(len(value))
            stack.extend(value.keys())
            stack.extend(value.values())
        else:
            attributes = attribute_or(value, "__dict__", None)
            if type(attributes) is dict:
                out.append(len(attributes))
                stack.extend(attributes.values())
    return tuple(out)


def _own_attributes(cls: type) -> list[Any]:
    """What *cls* holds in its own attributes but Python's ``__dunder__`` ones."""
    return [value for key, value in class_dict(cls).items() if not (key.startswith("__") and key.endswith("__"))]


def _defined_class_bases(tree: ast.AST, user_ns: Mapping[str, Any]) -> list[type]:
    """The notebook's classes the top-level ``class`` statements of *tree*
    derive from, by name (``class A(Base):``)."""
    return [
        user_ns[base.id]
        for node in attribute_or(tree, "body", ())
        if isinstance(node, ast.ClassDef)
        for base in node.bases
        if isinstance(base, ast.Name) and instance_of(user_ns.get(base.id), type)
    ]


def _classes_it_redefines(tree: ast.AST | None, user_ns: Mapping[str, Any]) -> dict[str, type]:
    """The class each top-level ``class`` statement of *tree* binds its name
    over, by name: the ones a run will replace."""
    return {
        node.name: user_ns[node.name]
        for node in attribute_or(tree, "body", ())
        if isinstance(node, ast.ClassDef) and instance_of(user_ns.get(node.name), type)
    }


def _instances_of(classes: Collection[type]) -> list[Any]:
    """The live objects whose class is one of *classes* (one heap scan). A
    class is never an object of one but a metaclass's, and no object
    passes for a class by its ``__class__`` (`instance_of`): asked per
    class, not of each of 1.5 million objects."""
    exact = {id(cls) for cls in classes if not issubclass(cls, type)}
    return [obj for obj in gc.get_referrers(*classes) if id(type(obj)) in exact]


def _a_closure(value: Any) -> bool:
    """Whether *value* is a function of the user's with cells it closes over."""
    return type(value) is types.FunctionType and bool(value.__closure__)


def _notebook_object(value: Any) -> bool:
    """Whether *value* is an object of a class defined in the notebook."""
    return not instance_of(value, type) and attribute_or(type(value), "__module__", None) == "__main__"


#: What `_read_through` takes for a leaf that holds nothing of the notebook's.
_EMPTY_LEAVES = (type, types.ModuleType, types.BuiltinFunctionType, types.CodeType)


def _read_through(value: Any, value_types: tuple[type, ...]) -> bool:
    """Whether `holds_part_of` reads all *value* holds: nothing in its reach
    is an object it cannot open (a pandas object, an object array's view, a
    weakref, a lock), which may hold what it does not see."""
    seen: set[int] = set()
    stack = [value]
    while stack:
        obj = stack.pop()
        if is_value(obj, value_types) or id(obj) in seen:
            continue
        seen.add(id(obj))
        check_walk_budget()
        if _plain_data.is_tree(obj):
            continue  # JSON-like data: builtins all the way down
        held = children_of(obj)
        if held is None:
            if not instance_of(obj, _EMPTY_LEAVES):
                return False
            continue
        stack.extend(held)
    return True


def _rechecked_partner(value: Any) -> bool:
    """Whether an edge to *value* can be asked again by `holds_part_of`: a
    builtin container, a closure or an object of the notebook's. A class,
    a module or a library's object (a frame and its groupby) is not."""
    return type(value) in (list, dict, set, tuple) or _a_closure(value) or _notebook_object(value)


def _has_class_state(cls: type, value_types: tuple[type, ...]) -> bool:
    """Whether *cls* has an attribute of its own a value can be kept in (a
    list, a dict, an object), not a method, a property or a number."""
    return any(
        not (key.startswith("__") and key.endswith("__"))
        and not is_value(member, value_types)
        and not instance_of(member, _NO_STATE)
        for key, member in list(class_dict(cls).items())
    )


#: What a class attribute that keeps no value is. A C type's own methods
#: (``datetime.now``, ``defaultdict.copy``) are descriptors of its code that
#: hold nothing: counted as state, ``from datetime import datetime`` made
#: every later statement that handed a big list to a call search for what
#: keeps it (student_8: 2 to 4 s for ``print(len(logs))``).
_NO_STATE = (
    types.FunctionType,
    staticmethod,
    classmethod,
    property,
    type,
    types.MemberDescriptorType,
    types.GetSetDescriptorType,
    types.MethodDescriptorType,
    types.ClassMethodDescriptorType,
    types.WrapperDescriptorType,
)


_PYTHON = ".".join(map(str, sys.version_info[:3]))


def _asking(asked: list[str]) -> Callable[[str], bool]:
    """An *anchorable* for `unrestorable_output_reason` that takes no
    anchor and notes in *asked* each variable it was asked about. The
    check walks as it does with none (`share_group` takes no anchor, and
    takes nothing back), so what it asked is what a retry with anchors
    asks first."""

    def anchorable(name: str) -> bool:
        asked.append(name)
        return False

    return anchorable


def _remembered(anchorable: Callable[[str], bool]) -> Callable[[str], bool]:
    """*anchorable*, asked once per name: a digest per variable, asked
    first by `_anchors_could_help` and again by the retry."""
    known: dict[str, bool] = {}

    def remembered(name: str) -> bool:
        answer = known.get(name)
        if answer is None:
            answer = known[name] = anchorable(name)
        return answer

    return remembered


def _anchors_could_help(asked: list[str], anchorable: Callable[[str], bool]) -> bool:
    """Whether the share check's retry with anchors can end otherwise than
    its first walk: only when one of the variables that walk *asked* about
    can be an anchor. With none, the retry asks the same variables, takes
    none, walks the same objects and refuses the same. A loop over a list
    of 200,000 records walked them twice for it, 0.06 s each, past its
    0.1 s budget on a slower machine."""
    return any(map(anchorable, dict.fromkeys(asked)))


def _cut_short_why(what: str, budget: float) -> str:
    """Why a statement whose share check was cut short re-runs: out of time,
    or a Python that cannot read what holds an object (`heap_unreadable`)."""
    if heap_unreadable():
        return f"{what} cannot be done on Python {_PYTHON} with asyncio loaded, so it re-runs every time"
    return f"{what} would take longer than {budget:.1f}s, more than the statement is worth, so it re-runs every time"


def _only_defines(tree: ast.Module | None) -> bool:
    """Whether *tree* is only ``def`` and ``class`` statements, which bind a
    function or class and call no body of theirs."""
    return (
        tree is not None
        and bool(tree.body)
        and all(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for node in tree.body)
    )


def _binds_modules_only(run: StatementRun, namespace: Mapping[str, Any]) -> bool:
    """Whether *run*'s statement is imports alone that bound modules
    (``import numpy as np``): no entry can hold a module, so a restart
    runs it again whatever is on disk, and a value built over it is no
    costlier to rebuild for the time it took (`RebuildCostLedger.note`).
    Counted, a numpy import of 0.4 s on a slow disk wrote a 40 MB array
    read in 0.01 s below it to disk at the end of its cell."""
    tree = run.tree
    if tree is None or not tree.body or not all(isinstance(node, (ast.Import, ast.ImportFrom)) for node in tree.body):
        return False
    return bool(run.outputs) and all(issubclass(type(namespace.get(name)), types.ModuleType) for name in run.outputs)


def _bound_names(tree: ast.AST | None) -> set[str] | None:
    """The names *tree* binds: assigned, defined, imported; None when there
    is no tree to read them from."""
    if tree is None:
        return None
    found: set[str] = set()
    for node in walk_tree(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            found.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            found.update((a.asname or a.name).split(".")[0] for a in node.names)
    return found


def _pointed_into(name: str, why: IdentityHeld) -> IdentityHeld:
    """`in_place.refusal`'s *why* for the object of *name*, with what the
    warning says (``NOTEBOOK-IDENTITY-HELD``)."""
    if why.what == "itself":
        what = (
            f"this loop assigns into '{name}', and the notebook holds {why.kind} of it. A stored copy bound "
            "in its place would not be the object it finds, so the loop runs every time instead."
        )
        return IdentityHeld(why, name, why.kind, what)
    if why.kind == "too many":
        where = f" ('{why.name}')" if why.name else ""
        found = (
            f"the notebook holds a container too big to look through{where} for a weak reference to, or the "
            "id() of, an object in it"
        )
    else:
        found = f"the notebook holds {why.kind} of an object in it"
    what = (
        f"this loop changes '{name}' in place, and {found}. A restore would hand '{name}' copies of its "
        "objects, so the loop runs every time instead."
    )
    return IdentityHeld(why, name, why.kind, what)


def _is_while(tree: ast.Module | None) -> bool:
    """Whether *tree* is a single ``while`` loop."""
    body = attribute_or(tree, "body", None) or []
    return len(body) == 1 and isinstance(body[0], ast.While)


def _collect_place(run: StatementRun) -> str:
    """*run*'s statement in `TrackingState.collect_first`: its text and
    place, known before its key is (`StatementProcessor._collect_first`)."""
    return f"{statement_source_hash(run.code)}:{run.occurrence_index}"


class StatementProcessor:
    """
    Processes and caches individual Python statements.

    This class handles the complete lifecycle of statement execution:
    1. Analyze code to detect inputs and outputs
    2. Compute cache key from code and input hashes
    3. Check cache for existing results
    4. Execute statement if cache miss
    5. Capture outputs and store in cache
    6. Track variable lineage for dependency checking

    Attributes:
        shell: IPython shell instance
        cash_instance: Cash backend for cache storage
        compute_hash_fn: Function to compute variable hashes
    """

    #: The text of the structure run as one statement whose own share check
    #: (`record_structure_share_edges`) follows the statement's, set by the
    #: control-structure processor while it runs it.
    structure_share_check_follows: str | None = None

    def __init__(
        self,
        shell: ShellProtocol,
        cash_instance: CashInstanceProtocol,
        compute_hash_fn: Callable[[Any], str] | None = None,
        tracking_state: TrackingState | None = None,
        function_tracker: FunctionTracker | None = None,
    ) -> None:
        self.shell: ShellProtocol = shell
        self.cash_instance: CashInstanceProtocol = cash_instance
        self.compute_hash: Callable[[Any], str] | None = compute_hash_fn
        if _shadow.SHADOW is None and _shadow.requested():
            # What each statement ran is recorded and checked before it is
            # served (`cash.notebook.shadow`).
            _shadow.enable()

        self._amplification = AmplificationGuard()
        #: The variables work a statement left running can change (`thread_reach`).
        self._thread_reach = ThreadReach()
        #: Whether the loop run as one unit with this text did nothing but
        #: leave its outcome; set by the control-structure processor.
        self.unit_outcome_trusted: Callable[[str, Collection[str]], bool] | None = None
        #: The work NOTEBOOK-WORK-RUNNING was given for.
        self._work_running_warned: set[str] = set()
        #: Statements already warned NOTEBOOK-CALLABLE-UNREAD about.
        self._callable_unread_warned: set[str] = set()
        #: Statements already warned NOTEBOOK-MEMO-UNREAD or NOTEBOOK-MEMO-SHARED about.
        self._memo_unread_warned: set[str] = set()
        self._unseen_warned: set[str] = set()
        #: ``statement -> why``: the statements a run changed a registry of
        #: the process's in, not stored again (`_refuse_process_registries`).
        self._registry_writers: dict[str, str] = {}
        #: ``key -> (the entry's timestamp, {output: digest of its stored
        #: value})`` a rerun under that key took (`_changed_from_refused_entry`)
        #: and did not store, refused after it ran (`_refuse_unseen_writes`):
        #: the next rerun compares with these, not with the value read back
        #: and hashed again.
        self._refused_entry_digests: dict[str, tuple[Any, dict[str, str]]] = {}
        #: Statements the share check refused, by key (`_refused_again`).
        self._share_refused: dict[str, list] = {}
        #: Statements already warned NOTEBOOK-SHARE-UNCHECKED about.
        self._share_unchecked_warned: set[str] = set()
        #: The share check's last give-up for each output, taken again for
        #: the same objects (`_given_up_again`).
        self._share_giveups = ShareGiveUps()
        #: The holders whose digest ran out of time (`_holder_digests`).
        self._costly_digests = CostlyDigests()
        #: Writes into served tables an array taken before did not see.
        self._served_writes = ServedFrameWrites()
        #: Moved on as each statement starts: what ran since a share check.
        self._statements_started = 0
        #: ``(statements started then, {(name, id of its value)})`` the last
        #: share check that found every holder looked at
        #: (`record_structure_share_edges`).
        self._share_checked: tuple[int, frozenset[tuple[str, int]]] | None = None
        #: The variables restored from entries stored while pandas scalars
        #: were values (`_warn_scalar_copies`).
        self._restored_scalar_values: set[str] = set()
        #: Statements already warned NOTEBOOK-IDENTITY-HELD about.
        self._identity_held_warned: set[str] = set()
        #: Source hashes of the statements whose outputs the share check
        #: found holding an id() though their code reads no `_ID_SPELLERS`
        #: (a default ``repr`` in an f-string): looked through before their
        #: lineage from their next run on (`_id_held_outputs`).
        self._spells_ids: set[str] = set()
        #: Statements already told about NOTEBOOK-ANALYSIS-BUDGET.
        self._past_budget_told: set[str] = set()
        #: Statements already told about NOTEBOOK-ITEMS-UNREAD for a draw.
        self._items_unread_told: set[str] = set()
        self._by_string_told: set[str] = set()
        #: What a statement's text last took to run, in seconds, or None when
        #: never measured (``CashSession.expected_compute``, set by the
        #: magics): its analysis budget (`analysis_budget_seconds`).
        self.expected_run_time: Callable[[str], float | None] = lambda code: None

        # The Cash instance's own, which the dashboard reads (`Cash.show_stats`).
        analytics = attribute_or(cash_instance, "analytics", None)
        self.analytics_manager = (
            analytics
            if isinstance(analytics, AnalyticsManager)
            else AnalyticsManager(
                enabled=attribute_or(attribute_or(cash_instance, "config", None), "analytics", True) is not False
            )
        )

        # Shared with the upstream checker (the magics pass the same one to
        # both), so the simulation keys calls with the same source hashes.
        self.function_tracker = function_tracker if function_tracker is not None else FunctionTracker()

        # The one shared record of lineage and dependency state (see
        # TrackingState); the processor never aliases its fields.
        self.tracking_state: TrackingState = tracking_state or TrackingState()
        self._randomness = StatementRandomness(shell, self.tracking_state)
        #: (statement, the RNG lineages its key read) of the last statement whose
        #: draws moved the streams on (`_advance_rng`), for the positions kept.
        self._rng_read: tuple[str, Mapping[str, str | None]] | None = None
        # What a cell's last line showed, for the next edit that computes it again.
        self._memo = ExpressionMemo()
        self._rebuild_cost = RebuildCostLedger(shell, self.tracking_state, cash_instance)
        # A statement's argument digests, handed between its in-place-change
        # check and the calls inside it, so each hashes a big argument once.
        digests = DigestHandoff()
        #: The holder digests a statement took after it ran, for the next
        #: statement of the cell to take before it runs (`DigestCarry`).
        self._digest_carry = DigestCarry()
        self._mutations = MutationClassifier(shell, self.tracking_state, compute_hash_fn, digests)
        self._calls = CallRouting(
            shell,
            self.tracking_state,
            self.function_tracker,
            compute_hash_fn,
            cash_instance=self.get_cash_instance,
            is_stateful_call=self._check_callable_stateful,
            digests=digests,
        )

        # Cache-freshness checker (TTL / file-dep / input-file invalidation).
        # Stateless w.r.t. tracking state — receives it per call. It reads the
        # backend statements are stored in, which `cash.configure` may replace.
        self._freshness = CacheFreshnessChecker(
            backend_of=(lambda: self.cash_instance.backend) if cash_instance is not None else None,
        )

        # Perpetual-miss guard: learns which statements can never hit
        # (unstable cache key -> a new key every run -> zero hits) and stops
        # SERIALISING them, while keeping the hash + the lookup. Verdicts persist
        # to the cache dir so a restart doesn't re-pay the learning. An
        # unresolvable dir just means session-scoped verdicts.
        try:
            _guard_dir = resolve_cache_dir(cash_instance.backend if cash_instance is not None else None)
        except (AttributeError, TypeError):
            _guard_dir = None
        self._miss_guard = MissGuard(_guard_dir)
        self._unstored = UnstoredNotes(_guard_dir)
        # Each statement's last run in this session, for a miss nothing
        # else explains (`LastRuns`).
        self._last_runs = LastRuns()
        #: What :meth:`running_as_written` read of each value after the last
        #: cell it watched: ``name -> (id, lineage, fingerprint)``.
        self._as_written_prints: dict[str, tuple[int, str, str]] = {}
        self._key_parts: KeyParts | None = None
        #: The error of the last statement keyed whose module-state writes
        #: could not be read (`_record_module_state_writes`), or None.
        self._module_state_unread: BaseException | None = None
        self._randomness.use_draw_store(ObservedDrawStore(_guard_dir) if _guard_dir else None)
        #: `TrackingState.collect_first`, kept across kernels.
        self._collect_first_store = CollectFirstStore(_guard_dir) if _guard_dir else None
        self._evicted = EvictedRecomputes()

        # Statement-level file-dep tracker. Stateless w.r.t. tracking state —
        # receives it per call. ``executed_file_deps`` lives on TrackingState.
        self._file_deps = StatementFileDeps()

        # Statement-level cache restorer. Hydrates outputs from a cached
        # payload + replays stdout/stderr/rich-outputs.
        # Stateless w.r.t. tracking state — receives it per call.
        self._stmt_restorer = StatementRestorer(shell=shell, compute_hash=compute_hash_fn)
        self._records = StatementRecords(shell, self.tracking_state, cash_instance, self.function_tracker)
        self._in_loop = InLoopChanges(shell, self.tracking_state, self._records)
        self._lookups = StatementLookup(shell, self.tracking_state, self._freshness, self._miss_guard, self._records)
        self._mutation_routing = MutationRouting(
            shell, self.tracking_state, self._mutations, self._records, self._in_loop, self._cheap_to_rerun
        )

        # Used to prevent the "redundant import" optimization from skipping
        # import statements for modules that need re-execution after source changes.
        self.recently_reloaded_modules: set[str] = set()

        # Statement-level lineage builder. Owns the lineage hash + content
        # hash + module-source hash bookkeeping for each output variable.
        # Stateless w.r.t. tracking state — receives it per call.  The three
        # dicts it writes (``granular_preserved_vars``, ``module_attribute_deps``,
        # ``from_import_sources``) live on TrackingState.
        self.lineage_builder = StatementLineageBuilder(
            shell=shell,
            function_tracker=self.function_tracker,
            file_deps=self._file_deps,
            compute_hash=compute_hash_fn,
        )
        # Lineages found to name the same value as an earlier one (`value_cutoff`).
        use_lineage_alias_store(LineageAliasStore(_guard_dir) if _guard_dir else None)
        use_value_lineage_log(ValueLineageLog(_guard_dir) if _guard_dir else None)
        self._hits = CacheHitServer(self.tracking_state, self._stmt_restorer, self._rebuild_cost)
        self._store = StatementStore(
            shell,
            self.tracking_state,
            cash_instance,
            lineage_builder=self.lineage_builder,
            amplification=self._amplification,
            rebuild_cost=self._rebuild_cost,
            calls=self._calls,
        )

    @property
    def in_loop(self) -> InLoopChanges:
        """What the statements of the loops running now change (`InLoopChanges`)."""
        return self._in_loop

    def get_cash_instance(self) -> CashInstanceProtocol | None:
        """Return the Cash instance for decorator call tracking.

        Tries ``self.cash_instance`` first, then the default instance, so
        that ``@cash.cache`` calls are captured even when the user imports
        ``from cash import cache``.
        """
        if self.cash_instance is not None:
            return self.cash_instance
        return default_cash()

    def forget_variable(self, name: str) -> None:
        """Drop everything recorded about how *name* was computed.

        Its lineage, defining code, input lineages, session hash, narrowed
        from-import component and module-attribute accesses all go, so the
        next statement that reads *name* treats it as having no lineage. The
        value in ``user_ns`` is left alone.
        """
        self.tracking_state.lineage.discard(name)
        self.tracking_state.executed_cell_codes.pop(name, None)
        self.tracking_state.executed_input_lineages.pop(name, None)
        self.tracking_state.current_session_hashes.pop(name, None)
        self.tracking_state.from_import_components.pop(name, None)
        self.tracking_state.module_attribute_deps.pop(name, None)

    def persistence_policy(self) -> PersistencePolicy:
        """The persistence policy statements are stored under right now
        (see :meth:`StatementStore.policy`)."""
        return self._store.policy()

    def set_written_later_in_cell(self, names: frozenset[str]) -> None:
        """Tell the store which names a later top-level statement of the cell
        writes (see :meth:`StatementStore.set_written_later_in_cell`)."""
        self._store.set_written_later_in_cell(names)

    def mark_module_reloaded(self, module_name: str) -> None:
        """Note that *module_name* was just reloaded, so the next import of it
        runs instead of being skipped as redundant."""
        self.recently_reloaded_modules.add(module_name)

    def loop_vars_scope(self, loop_vars: dict[str, Any], loop_var_digests: dict[str, str] | None = None):
        """Push one loop iteration's variables for the calls in its body
        (see :meth:`CallRouting.loop_vars_scope`)."""
        return self._calls.loop_vars_scope(loop_vars, loop_var_digests)

    def begin_structure_cost(self) -> None:
        """A control structure starts (see :meth:`RebuildCostLedger.begin_structure`)."""
        self._rebuild_cost.begin_structure()

    def end_structure_cost(self, reads, changed, success: bool) -> None:
        """A control structure ended (see :meth:`RebuildCostLedger.end_structure`)."""
        self._rebuild_cost.end_structure(reads, changed, success)

    def end_cell_persistence(self) -> None:
        """Write to disk what this cell left that would be costly to rebuild
        (see :meth:`RebuildCostLedger.end_cell_persistence`)."""
        self._rebuild_cost.end_cell_persistence()

    def begin_control_log(self, code: str):
        """Start logging control structure *code* as one statement
        (see :meth:`StatementRecords.begin_control_log`)."""
        return self._records.begin_control_log(code)

    def end_control_log(self, mark) -> None:
        """Replace what the structure's body logged with the structure itself."""
        self._records.end_control_log(mark)

    def persist_read_provenance(self, code: str, accessed_files: set[str]) -> None:
        """Record, across restarts, which files *code* read."""
        self._records.persist_read_provenance(code, accessed_files)

    def persist_write_provenance(
        self,
        code: str,
        inputs: set[str],
        tree: ast.Module | None,
        written: frozenset[str] | set[str] = frozenset(),
        again: bool = False,
    ) -> None:
        """Record what file(s) the writer statement *code* produced; *again*:
        the writes the statement that ran it recorded just now."""
        self._records.persist_write_provenance(code, inputs, tree, written, again)

    def persist_metadata_only(self, key: str, metadata: dict[str, Any]) -> None:
        """Write *metadata* under *key* with no value, for a later kernel to
        read. Only a tier that keeps metadata alone (a file tier) stores it."""
        self.cash_instance.backend.set_metadata_only(key, metadata)

    def user_written_paths(self, paths) -> frozenset[str]:
        """*paths* without cash's own storage (its cache directories)."""
        return self._records.user_written_paths(paths)

    def note_share_edges(self, code: str, edges, entry: Mapping[str, str] | None = None) -> None:
        """Record the edges the control structure *code* linked when it ran
        (``StatementRecords.note_share_edges``), under its source hash, and
        under the lineages it read (*entry*)."""
        self._records.note_share_edges(statement_source_hash(code), edges, entry)

    def recorded_share_edges(self, code: str):
        """The edges the control structure *code* linked when it last ran
        (``StatementRecords.recorded_share_edges``), or None."""
        return self._records.recorded_share_edges(statement_source_hash(code))

    def note_pyplot_draws(self, code: str, names: frozenset[str]) -> None:
        """Record the names the control structure *code* changed by drawing
        through pyplot (``StatementRecords.note_pyplot_draws``)."""
        self._records.note_pyplot_draws(statement_source_hash(code), names)

    def note_module_state(self, code: str, names, modules) -> None:
        """Record the local *modules*, held by *names*, the loop or branch
        *code* set state on (``StatementRecords.note_module_state``)."""
        self._records.note_module_state(code, names, modules)

    def _advance_carriers(self, source_hash: str, names: frozenset[str] | set[str] | None, key: str, code: str) -> None:
        """``advance_carriers`` for the statement *code*, keyed *key*, and the
        same record kept for a later kernel: a cheap draw is never stored, and
        without it the simulation after a restart does not know it drew."""
        advance_carriers(self.tracking_state, source_hash, names, key, code, self.shell.user_ns)
        self._records.persist_carrier_advances(source_hash, names)

    def advance_carriers_of_a_structure(self, code: str, positions: dict, before: dict[str, str]) -> None:
        """Move on the generators a top-level loop or branch *code* drew from.

        Its body runs statement by statement, and a body statement moves
        nothing (see :meth:`_executing`), so the structure does it as a whole,
        as the simulation sees it: one statement keyed on its lineages at
        entry. *positions* are the generators' positions before it ran
        (``carrier_positions``); *before* the lineages then. A generator the
        structure rebound, or that a statement run whole moved already, has
        its lineage.
        """
        user_ns = self.shell.user_ns
        lineage = self.tracking_state.variable_lineage
        moved = {name for name in moved_carrier_names(positions, user_ns) if lineage.get(name) == before.get(name)}
        try:
            key = self.key_as_one_statement(code, before)
        except Exception:  # noqa: BLE001 - fails closed: unkeyable: a lineage no statement shares
            key = "unkeyable:" + secrets.token_hex(16)
        self._advance_carriers(statement_source_hash(code), moved, key, code)

    def note_hidden_draws_of_a_structure(self, code: str, drew: set[str]) -> None:
        """Record that the top-level loop *code* drew from the streams of the
        modules in *drew* through functions its text does not show drawing.

        A body statement's draw is recorded under the body statement, so the
        loop's own key and the lineage it leaves the stream at read no stream:
        the same loop run twice over equal items in one cell had one key for
        each pass's draw, and the second loop was served the first's values.
        Recorded under the loop's code, the stream is read and moved on by
        the loop (:meth:`advance_rng_of_a_structure`) as the simulation reads
        the same ledger (``observed_rng_reads``)."""
        self._randomness.note_hidden_draws(code, drew)

    def advance_rng_of_a_structure(self, code: str, before: dict[str, str]) -> None:
        """Move on the RNG variables a top-level loop or branch *code* drew from.

        A body statement's draw moves one only for the passes after it, until
        the loop ends (see :meth:`_advance_rng`), so the structure does it as
        a whole, as the simulation sees it: one statement keyed on its
        lineages at entry (*before*). A variable a seed in the body or a
        statement run whole moved already keeps its lineage.
        """
        lineage = self.tracking_state.variable_lineage
        drawn = drawn_rng_vars(key_hidden_reads(code, self.tracking_state), code, before)
        drawn = {var for var in drawn if lineage.get(var) == before.get(var)}
        if not drawn:
            return
        try:
            key = self.key_as_one_statement(code, before)
        except Exception:  # noqa: BLE001 - fails closed: unkeyable: a lineage no statement shares
            key = "unkeyable:" + secrets.token_hex(16)
        for var in sorted(drawn):
            self.tracking_state.lineage.record(var, advanced_rng_lineage(key, var))
        self._randomness.remember_positions(var[len(rng_virtual_var("")) :] for var in drawn)

    def _remember_rng_positions(self, run: StatementRun) -> None:
        """Keep where the streams *run*'s statement moved stand, under the
        lineages it left them at (`StatementRandomness.remember_positions`).
        Not for a loop or branch body, whose stream lineage moves only with
        the structure (:meth:`advance_rng_of_a_structure`)."""
        if is_control_body(run.code) or run.magic_reads is not None:
            return
        read = self._rng_read[1] if self._rng_read is not None and self._rng_read[0] == run.code else None
        inputs = self.tracking_state.statement_entry_lineages.get(run.code)
        self._randomness.remember_positions(code=run.code, read=read, inputs=inputs)

    def _advance_rng(self, run: StatementRun) -> None:
        """Move on the RNG variables *run*'s statement drew from, once it ran
        or was restored (a restore puts the stream where the run left it).

        A seeded draw reads its module's RNG variable, and leaves it at a new
        lineage derived from its own key (``advanced_rng_lineage``), so a
        change in the number or order of draws above re-keys every draw below.
        After the output lineages, which read the variable as it stood before
        the draw, as the simulation's do. A loop or branch body's draw moves
        it only inside its loop (`InLoopChanges.drew`): the structure moves
        it as a whole (:meth:`advance_rng_of_a_structure`).
        """
        self._rng_read = None
        if not run.cache_key or run.magic_reads is not None:
            return  # a magic statement's draw moves it in record_magic
        state = self.tracking_state
        if is_control_body(run.code):
            # Moved on for the passes after it only, and taken back when the
            # loop ends (`InLoopChanges.drew`).
            try:
                read = rng_reads_now(state, run.code)
            except (SyntaxError, ValueError, AttributeError, RecursionError):
                return
            self._in_loop.drew((var for var, lineage in read.items() if lineage is not None), run.cache_key)
            return
        try:
            read = rng_reads_now(state, run.code)
        except (SyntaxError, ValueError, AttributeError, RecursionError):
            return
        note_rng_read(state, run.code, read)
        self._rng_read = (run.code, read)
        drawn = {var for var, lineage in read.items() if lineage is not None}
        key = run.rng_advance_key or run.cache_key
        for var in sorted(drawn):
            state.lineage.record(var, advanced_rng_lineage(key, var))

    def _adopt_seeds_it_set(self, run: StatementRun, reseeded: frozenset[str] = frozenset()) -> None:
        """Adopt the seeds *run*'s statement set where no statement spells
        them (*reseeded*, or put back by its hit) now, keyed by the key its
        draws move the streams on from, so the simulation can give the
        streams the same lineage after it (`adopt_seeds_set_by`). Not for a
        loop or branch body, whose seeds the next statement adopts."""
        if not run.cache_key or is_control_body(run.code) or run.magic_reads is not None:
            return
        self._randomness.adopt_seeds_set_by(run.code, run.rng_advance_key or run.cache_key, reseeded)

    def _reads_a_stream(self, run: StatementRun) -> bool:
        """Whether *run* reads, itself or through the functions it calls, a
        random generator or an iterator a variable holds: computing it
        again draws the next values, so what it showed is not kept."""
        user_ns = self.shell.user_ns
        try:
            names = carrier_candidates(run.inputs or (), user_ns, self.tracking_state.variable_lineage)
        except Exception:  # noqa: BLE001 - fails closed: not told: assume it does
            return True
        for name in names:
            value = user_ns.get(name) if isinstance(name, str) else None
            if isinstance(value, Iterator) or rng_carrier_kind(value) is not None:
                return True
        return False

    def _memo_key(self, code: str) -> str | None:
        """*code*'s key as a statement of its own, now: what a value the
        expression memo kept must still have to be handed out."""
        try:
            return self.key_as_one_statement(code, self.tracking_state.variable_lineage)
        except Exception:  # fails closed: no key, no reuse
            logger.debug("%s no key for the kept expression %r", _LOG_PROCESSOR, code[:80], exc_info=True)
            return None

    def key_as_one_statement(self, code: str, lineages: dict[str, str]) -> str:
        """The key the upstream simulation gives *code* as one statement, with
        the variables at *lineages* (``StatementLineage._key``)."""
        tree = ast.parse(code)
        effects = statement_effects(
            code,
            tree,
            namespace=self.shell.user_ns,
            resolve_source=self.resolve_live_function_source,
            control_body=False,
        )
        key, _, _, _, _ = compute_cache_key(
            code,
            set(effects.inputs) | key_hidden_reads(code, self.tracking_state),
            ctx=CacheKeyContext(
                variable_lineage=lineages,
                user_ns=self.shell.user_ns,
                function_tracker=self.function_tracker,
                compute_hash_fn=self.compute_hash,
                reads=self.tracking_state.reads,
            ),
            outputs=set(effects.outputs),
        )
        return key

    def adopt_unseen_seeds(self) -> None:
        """Record a seed no statement set, before the cell's upstream check
        (see :meth:`StatementRandomness.adopt_unseen_seeds`)."""
        self._randomness.adopt_unseen_seeds()

    def settle_served_plot_run(self, statements: list[tuple[str, int, dict | None, frozenset[str]]]) -> bool:
        """Account for each statement of a served plot run, in order
        (`settle_served_plot_statement`), given as ``(code, occurrence,
        rng_state, reseeded)``. False when one cannot be: the random streams,
        the RNG variables' lineages and the seed ledger are then put back as
        they stood, and the plot run is to run instead."""
        prefix = rng_virtual_var("")
        lineage = self.tracking_state.variable_lineage
        streams = capture_rng_state()
        lineages = {var: value for var, value in lineage.items() if var.startswith(prefix)}
        epochs = dict(self._randomness.seed_epochs)
        try:
            for code, occurrence, rng_state, reseeded in statements:
                self.settle_served_plot_statement(code, occurrence, rng_state, reseeded)
        except Exception:  # fails closed
            logger.warning("cash could not account for a plot shown from the cache; it is drawn again", exc_info=True)
            restore_rng_state(streams)
            for var in [var for var in lineage if var.startswith(prefix) and var not in lineages]:
                self.tracking_state.lineage.discard(var)
            for var, value in lineages.items():
                self.tracking_state.lineage.record(var, value)
            self._randomness.seed_epochs.clear()
            self._randomness.seed_epochs.update(epochs)
            return False
        return True

    def settle_served_plot_statement(
        self, code: str, occurrence_index: int, rng_state: dict | None, reseeded: frozenset[str] | set[str]
    ) -> None:
        """Account for the statement *code* of a served plot run as for a hit
        on it: keyed as its run was (the seeds it spells are recorded under
        that key), the random streams it moved put where its run left them
        (*rng_state*), the seeds it set unseen (*reseeded*) adopted, and the
        RNG variables it drew from moved on. The statements below then key
        and draw as after its run."""
        run = StatementRun(code, occurrence_index=occurrence_index)
        run.metrics = {"uncacheable_reasons": []}
        self._randomness.adopt_unseen_seeds()
        run.tree = parse_cached(code.strip())
        self._analyze(run)
        self._note_entry_lineages(run)
        if rng_state:
            before = self._randomness.before_hit()
            restore_rng_state(dict(rng_state), self.tracking_state.rng_live_states)
            self._randomness.observe_hit(before, rng_state)
        self._randomness.adopt_seeds_of_a_hit(reseeded, code)
        self._advance_rng(run)
        self._adopt_seeds_it_set(run)
        self._remember_rng_positions(run)

    def unseed_streams_not_seeded_above(self, cells_above: list[str]) -> None:
        """Count a stream no cell above seeds as unseeded for the cell about
        to run (see :meth:`StatementRandomness.unseed_streams_not_seeded_above`)."""
        self._randomness.unseed_streams_not_seeded_above(cells_above)

    def begin_cell_rng_observation(self) -> None:
        """Open a fresh per-cell RNG accumulation, before the cell's statements run."""
        self._randomness.begin_cell()

    def note_cell_seeds(self, raw_cell: str) -> None:
        """Record what the cell *raw_cell*, which ran to its end, seeded."""
        self._randomness.note_cell_seeds(raw_cell)

    def cell_rng_lineage(self) -> dict[str, str]:
        """The RNG variables' lineages where the cell's start position was taken
        (see :meth:`StatementRandomness.cell_pre_lineage`)."""
        return self._randomness.cell_pre_lineage()

    def rng_lineages(self) -> dict[str, str]:
        """The lineage of each RNG variable, now."""
        return self._randomness.rng_lineages()

    def cell_rng_observation(self) -> tuple[set[str], dict | None, dict | None]:
        """What this cell's statements changed in the RNG streams, and the
        positions either side (see :meth:`StatementRandomness.cell_observation`)."""
        return self._randomness.cell_observation()

    def process_statement(
        self,
        code: str,
        ttl: int | None = None,
        silent: bool = False,
        annotation: CacheAnnotation | None = None,
        display_code: str | None = None,
        exec_source: str | None = None,
        occurrence_index: int = 0,
        stream_output: bool = False,
        keep_displays: bool = False,
        force_outputs: set[str] | None = None,
        is_last: bool = True,
        loop_iterable: Any = NO_LOOP_ITERABLE,
        walked: frozenset[str] = frozenset(),
        header_files: frozenset[str] = frozenset(),
        header_remote: Mapping[str, str | None] = NO_REMOTE_READS,
        follows_statement: bool = False,
    ) -> ProcessResult:
        """
        Process a single statement: Analyze -> Check Cache -> Execute/Restore.

        **Side effects**: updates ``shell.user_ns`` with output variables
        on cache hit (restore) or successful execution (compute).

        Args:
            code: Python code to execute
            ttl: Time-to-live for cache entry (seconds)
            silent: If True, suppress output display
            annotation: Optional CacheAnnotation for cache control directives
            occurrence_index: Zero-based occurrence index for duplicate statements
                within the same cell. Used to generate unique cache keys when
                the same statement appears multiple times.
            stream_output: If True, output is teed to the real stream in
                real-time AND recorded in metrics.  Useful for long-running
                statements (e.g. single-unit for loops) where the user needs
                to see progress.  When True, ``metrics['_output_flushed']``
                is set so callers don't replay the output a second time.
            keep_displays: With *stream_output*, the displays are still
                captured and held, so a hit shows them again (a top-level
                statement: its prints stream as in plain).
            force_outputs: Extra output variable names to capture/restore on top
                of those AST analysis discovers, and to treat as expected writes
                so an in-place mutation on them does NOT block caching. Used by
                the accumulator-loop fast path to route ``out = []`` +
                ``for e in it: out.append(f(e))`` through the cache as one unit,
                capturing the accumulator AND the leaked loop variable. Does NOT
                affect the cache key (outputs only enter it when they are
                modules), so the key still tracks the loop source + input
                lineages.
            exec_source: The statement's ORIGINAL text (comments intact), when
                the caller could recover one -- see ``statement_source`` in
                ``ipython/statement_source.py``. Compiled in place of ``code`` so a
                function defined here keeps its comments for
                ``inspect.getsource`` (and therefore for a per-line
                ``# @cash:assume-safe`` waiver). Never affects the cache key:
                ``code`` (the unparsed form) is what is hashed. Discarded
                whenever call interception rewrote an eligible call in
                ``code`` -- see ``CallRouting.code_and_tree_for_execution``.
            loop_iterable: For a ``for`` loop run as one unit whose header the
                caller already evaluated: that value, which the loop iterates
                instead of evaluating its header again (a random draw, a
                drained queue or a property would otherwise give a second,
                different value). Never affects the cache key: ``code`` keeps
                the header as written.
            header_files / header_remote: What evaluating that header read,
                recorded as the statement's own reads; each remote URL with
                the token taken before it was read.
            follows_statement: The cell executor ran the statement before
                this one of the same cell as a statement of its own, and
                nothing of the cell's ran between: this one may take the
                holder digests that one took after it ran (`DigestCarry`).

        Returns:
            ProcessResult with keys: 'status', 'execution_time', 'total_time',
            'saved_time', 'restored_vars', 'code', plus optional keys depending
            on cache status.
        """
        self._statements_started += 1
        self._digest_carry.take_up(
            follows_statement,
            self.shell.user_ns,
            self.tracking_state.variable_lineage,
            self._statements_started,
            self._thread_reach.still_running(),
        )
        # A young file read is hashed once for the statement (`young_digests_kept`).
        with young_digests_kept():
            forget_heap_unreadable()
            run = StatementRun(
                code,
                ttl=ttl,
                silent=silent,
                annotation=annotation,
                display_code=display_code,
                exec_source=exec_source,
                occurrence_index=occurrence_index,
                stream_output=stream_output,
                keep_displays=keep_displays,
                force_outputs=force_outputs,
                walked=walked,
                is_last=is_last,
                loop_iterable=loop_iterable,
                header_files=header_files,
                header_remote=header_remote,
            )
            # The analyses before the statement runs share their walks through
            # what it reads (`answers_shared`), up to the moment it runs.
            shadow = _shadow.SHADOW
            with answers_shared(), walks_shared():
                done = self._prepare(run)
                if done is not None:
                    if shadow is not None:
                        shadow.statement_served(run, done)
                    self._advance_rng(run)
                    self._adopt_seeds_it_set(run)
                    self._remember_rng_positions(run)
                    self._move_what_reducers_wrote(run)
                    return done
                with self._executing(run) as runner:
                    self._offer_digests(run, runner)
                    unit = self._begin_recording(shadow, run)
                    try:
                        runner.run()
                    finally:
                        self._end_recording(shadow, run, unit)
                        self._mutations.digests.withdraw_offer()
                self.check_served_writes(run.code)
            try:
                result = self._finish(run, runner.execution)
                if shadow is not None:
                    shadow.statement_finished(run, unit, result)
                else:
                    self._warn_settings_unseen(run, result)
            finally:
                self._advance_rng(run)
                self._adopt_seeds_it_set(run, runner.execution.rng_reseeded)
                self._remember_rng_positions(run)
                self._move_what_reducers_wrote(run)
            self._digest_carry.keep(
                self.shell.user_ns,
                self.tracking_state.variable_lineage,
                self._statements_started,
                self._thread_reach.still_running(),
                last=run.is_last,
            )
            return result

    def _collect_first(self, run: StatementRun) -> None:
        """Collect the garbage before *run* when its statement's last run was
        refused only for code a collection ran in it (`collect_first`): what
        earlier work left is freed now, before its key reads its inputs, so
        a finalizer that runs inside it is its own. Plain Python runs those
        finalizers at a moment no code chooses, too: these only come sooner."""
        collect_first = self.tracking_state.collect_first
        place = _collect_place(run)
        kept = self._collect_first_store
        if place in collect_first:
            del collect_first[place]
        elif kept is None or place not in kept:
            return
        if kept is not None:
            kept.discard(place)
        with untracked():
            gc.collect()
        run.collected_first = True
        # A finalizer it ran is code of the user's.
        drop_shared_walks()

    def _warn_settings_unseen(self, run: StatementRun, result: Mapping[str, Any]) -> None:
        """KEY-LIBRARY-STATE-UNSEEN, once a process: a statement reaching a
        library was stored, and nothing recorded what it ran (``CASH_TRACE=0``,
        or no monitoring tool id free), so the library settings it read are
        not checked before it is served (`Shadow._library_item` does when
        the statement is recorded), as an unrecorded ``@cash.cache`` call says."""
        from ...decorator import code_trace, library_reads

        if library_reads.UNSEEN_SAID or run.skip_cache or not result.get("storage"):
            return
        if CacheStatus.parse(result.get("status")) is not CacheStatus.COMPUTED:
            return
        ns = self.shell.user_ns
        if not library_reads.reaches_library(ns[name] for name in run.inputs or () if name in ns):
            return
        library_reads.UNSEEN_SAID = True
        if not code_trace.on():
            where = "CASH_TRACE=0 turns off recording what a statement runs"
        else:
            where = "the monitoring tool that records what a statement runs could not be had"
        # A result that may be stale, not a cache that does nothing.
        warn_diagnostic(
            CashImpurityWarning,
            "KEY-LIBRARY-STATE-UNSEEN",
            f"a cached statement reaches library code and {where}, so a library setting changed in another "
            "cell (sklearn.set_config, pd.set_option, np.seterr, a ContextVar, an attribute set on a library's "
            "class, ...) is not detected: the statement is restored with the result made under the old "
            "setting. Said once per process.",
            "run with tracing on (the default), or put `# @cash:no-cache` on a statement "
            "whose result a setting changes.",
        )

    @staticmethod
    def _begin_recording(shadow: Any, run: StatementRun) -> Any:
        """Start recording which code *run*'s statement runs (shadow mode)."""
        if shadow is None or run.skip_cache:
            return None
        spent = shadow.spent
        unit = shadow.begin("stmt")
        run.record_time = shadow.spent - spent
        run.trace_unit = unit
        if unit is not None and run.needs_trace:
            unit.lookups_followed = True
        return unit

    @staticmethod
    def _end_recording(shadow: Any, run: StatementRun, unit: Any) -> None:
        if unit is not None:
            spent = shadow.spent
            shadow.end(unit)
            # And the library settings read as its code started: cash's work.
            run.record_time += shadow.spent - spent + attribute_or(unit, "lib_seconds", 0.0)

    def _offer_digests(self, run: StatementRun, runner: CodeRunner) -> None:
        """Offer the arguments' digests taken before the statement to the
        ``@cash.cache`` call it is (`DigestHandoff.offer_to_decorator`):
        only when it runs as written (or as its original text, comments and
        quotes intact), not through the call cache."""
        if runner.source != (run.exec_source if run.exec_source is not None else run.code):
            return
        started = _perf_counter()
        try:
            run.offered_as = register_cell_source(runner.source)
            self._mutations.digests.offer_to_decorator(run.offered_as, run.tree, self.shell.user_ns)
        finally:
            runner.execution.watch_setup += _perf_counter() - started

    async def process_statement_async(
        self,
        code: str,
        ttl: int | None = None,
        silent: bool = False,
        annotation: CacheAnnotation | None = None,
        display_code: str | None = None,
        exec_source: str | None = None,
        occurrence_index: int = 0,
        stream_output: bool = False,
        keep_displays: bool = False,
        force_outputs: set[str] | None = None,
        is_last: bool = True,
        follows_statement: bool = False,
    ) -> ProcessResult:
        """:meth:`process_statement` for a statement holding a top-level ``await``.

        The same pipeline, step for step; only the execution differs, which
        awaits the compiled code on IPython's running loop. A cache hit returns
        before any coroutine is built, so an identical second run skips the
        await entirely.

        No holder digest is carried into or out of it (*follows_statement*
        is not taken up): other tasks run on the loop while it awaits.
        """
        self._statements_started += 1
        self._digest_carry.drop()
        # A young file read is hashed once for the statement (`young_digests_kept`).
        with young_digests_kept():
            run = StatementRun(
                code,
                ttl=ttl,
                silent=silent,
                annotation=annotation,
                display_code=display_code,
                exec_source=exec_source,
                occurrence_index=occurrence_index,
                stream_output=stream_output,
                keep_displays=keep_displays,
                force_outputs=force_outputs,
                is_last=is_last,
            )
            shadow = _shadow.SHADOW
            with answers_shared(), walks_shared():
                done = self._prepare(run)
                if done is not None:
                    if shadow is not None:
                        shadow.statement_served(run, done)
                    self._advance_rng(run)
                    self._adopt_seeds_it_set(run)
                    self._move_what_reducers_wrote(run)
                    return done
                with self._executing(run) as runner:
                    unit = self._begin_recording(shadow, run)
                    try:
                        await runner.run_async()
                    finally:
                        self._end_recording(shadow, run, unit)
                self.check_served_writes(run.code)
            try:
                result = self._finish(run, runner.execution)
                if shadow is not None:
                    shadow.statement_finished(run, unit, result)
                else:
                    self._warn_settings_unseen(run, result)
                return result
            finally:
                self._advance_rng(run)
                self._adopt_seeds_it_set(run, runner.execution.rng_reseeded)
                self._move_what_reducers_wrote(run)

    def _prepare(self, run: StatementRun) -> ProcessResult | None:
        """Analyse, key and look up *run*'s statement, before it may execute.

        Returns the finished result when the statement needs no execution -- a
        redundant import, or a cache hit whose restore succeeded -- and
        ``None`` when it must run, with *run* filled in for :meth:`_executing`
        and :meth:`_finish`.
        """
        # Before the key reads the inputs: a finalizer it runs may change one.
        self._collect_first(run)
        self._begin(run)
        run.analysis_budget = AnalysisBudget(analysis_budget_seconds(self._expected_run_time(run.code)))
        effects, analysis_time, hash_time = self._within_budget(run, lambda: self._analyze(run))
        if effects.unanalysed:
            run.metrics["uncacheable_reasons"].extend(effects.unanalysed)
            run.skip_cache = True
        if effects.unreadable_callables:
            self._warn_callable_unread(run, effects.unreadable_callables[0])
        if effects.unrooted is not None:
            self._tell_unrooted_write(run, effects.unrooted)
        if run.tree is not None and calls_ipython(run.tree):
            run.metrics["uncacheable_reasons"].append(_IPYTHON_REASON)
            run.skip_cache = True
            run.ipython_bindings = self.bindings()
            # One the user wrote at cell level: the simulation reads a loop or
            # a branch as one unit, so one in a body keeps no lineage, as before.
            if len(run.tree.body) == 1 and is_magic_statement(run.tree.body[0]) and not is_control_body(run.code):
                run.magic_reads = self.magic_reads(run.tree.body[0])
                run.magic_snapshots = self._mutations.magic_snapshots(run.tree.body[0], run.code)

        done = self._check_redundant_import(run)
        if done is not None:
            return done

        # Computed once: used by the cacheability decision and (on the
        # cache-miss path) by _post_execute for in-place-mutation tracking.
        run.analysis = analyze_statement(run.code, run.tree, self.shell.user_ns)
        self._within_budget(run, lambda: self._mutation_routing.route(run, effects))
        try:
            with analysis_budget(run.analysis_budget):
                self._decide_cacheability(run)
        except AnalysisBudgetExceeded:
            run.analysis_budget.tripped = True
        self._settle_budget(run)
        entry = self._note_entry_lineages(run)
        if self._calls.in_loop:
            run.pass_slot = pass_slot(run.code, self._calls.current_loop_var_digests_for_call_key())
            run.pass_lineages_before = note_pass_entry(self.tracking_state, run.pass_slot, entry)
        # An UNSEEDED estimator fit routed to caching above is frozen on re-run
        # with no warning -- cash's AST detector cannot see the randomness inside
        # sklearn's compiled .fit(). Warn now (compute time); the same set drives
        # the restore-time warning on a cache hit below. Only once the statement
        # is known to be cached: one that re-executes fits afresh every run.
        fits_cached = run.est_fit if not run.skip_cache else set()
        unseeded_fits = self._randomness.warn_unseeded_estimator_fit(run.code, fits_cached, run.allow_random)
        self._randomness.stamp_random_effect(run.metrics, run.code, run.unseeded_calls, unseeded_fits)

        metadata, cached_data = self._lookups.lookup(run, analysis_time, hash_time)
        if run.must_run:
            # It learns what it changes as it runs: a restore would not.
            metadata, cached_data = None, None
        elif cached_data is not None and (running := self._thread_reach.still_running()) is not None:
            # Work a statement left running may still write what this one
            # reads, or this one may be what waits for it (``time.sleep``):
            # served, it took none of the time the work had while it ran.
            metadata, cached_data = None, None
            run.metrics["uncacheable_reasons"].append(
                f"{running}, which an earlier statement left running, has not finished, "
                "so the statement runs rather than be served"
            )
            self._warn_work_running(running)
        run.entry_holders = bool(metadata is not None and metadata.holders)
        if _shadow.SHADOW is not None:
            _shadow.SHADOW.statement_lookup(self, run, bool(cached_data))
            if cached_data and _shadow.SHADOW.stale(run.shadow):
                # Code it ran changed since it was stored: it runs again.
                run.key_blind = True
                self._note_refused_entry(run, metadata, cached_data)
                self._freshness.last_miss_reason = _shadow.SHADOW.stale_reason(run.shadow)
                cached_data = None
            elif cached_data and run.needs_trace and not _shadow.SHADOW.agreed(run.shadow):
                # Its key does not name what a string found: only a trace
                # checked unchanged serves it.
                run.key_blind = True
                self._note_refused_entry(run, metadata, cached_data)
                self._freshness.last_miss_reason = (
                    "it looks code up by a string, and what that found when it was stored "
                    "could not be checked unchanged"
                )
                cached_data = None
            elif (
                cached_data
                and not attribute_or(run.annotation, "assume_safe", False)
                and _shadow.SHADOW.unseen_writes(run.cache_key, run.outputs)
            ):
                # Stored before code it ran was seen to change what its
                # outputs leave out: it runs, and is not stored again.
                self._freshness.last_miss_reason = (
                    "code it runs was seen to change something its stored value leaves out"
                )
                cached_data = None
            elif not cached_data and _shadow.SHADOW.changed_since_traced(run.cache_key):
                # No entry (cleared, or a rerun not stored again), and code
                # it ran when last stored changed: it can bind a new value
                # under the same key, with no entry to compare it with.
                run.key_blind = True
        elif run.needs_trace:
            cached_data = None
            run.key_blind = True
        if cached_data and metadata is not None and metadata.scalar_identity is False and scalar_identity():
            # Stored while pandas scalars were values: its outputs may hold a
            # copy of a ``Timestamp`` a variable holds, which an attribute set
            # on it since must reach. It runs, and is stored again.
            self._freshness.last_miss_reason = "stored before pandas scalars were kept by identity"
            cached_data = None
        if cached_data and self._live_objects_shared(run, metadata):
            cached_data = None
        if cached_data and not import_needs_reexecution(run.tree, self.shell.user_ns):
            # A restore may run code of the user's (an unpickled class's),
            # and writes into a live object: what was walked before it is not
            # what the statement runs on when the restore falls through.
            self._digest_carry.give_up()
            drop_shared_walks()
            hit_result = self._serve_hit(run, cached_data, metadata, unseeded_fits)
            if hit_result is not None:
                return hit_result
            if run.bound_copies:
                self._mutation_routing.reroute_refused(run)

        self._not_rebuilt(run)
        if not run.mut_record and not is_control_body(run.code):
            run.rewatching = self._mutations.start_rewatch(run.source_hash, run.cache_key, run.tree)
        user_ns = self.shell.user_ns
        run.bound_before = {
            name: id(user_ns[name]) for name in run.outputs | run.mut_observe | run.mut_assumed if name in user_ns
        }
        run.share_giveups_live = self._share_giveups.live(
            user_ns, self.tracking_state.variable_lineage, self.tracking_state.derivation_edges
        )
        run.holder_digests = self._holder_digests(run)
        self._route_calls(run)
        return None

    def _note_entry_lineages(self, run: StatementRun) -> dict[str, str]:
        """Record the lineages *run*'s inputs have as it begins."""
        lineage = self.tracking_state.variable_lineage
        entry = {name: lineage[name] for name in run.inputs if name in lineage}
        self.tracking_state.statement_entry_lineages[run.code] = entry
        history = self.tracking_state.statement_entry_history.setdefault(run.code, [])
        if entry in history:
            history.remove(entry)
        history.append(entry)
        if len(history) > ENTRY_HISTORY:
            del history[0]
        return entry

    def _expected_run_time(self, code: str) -> float | None:
        """What *code* last took to run (`expected_run_time`); None when
        unknown or when asking fails."""
        try:
            return self.expected_run_time(code.strip())
        except Exception:  # noqa: BLE001 - fails closed: no measurement: the floor applies
            return None

    def _within_budget(self, run: StatementRun, step: Callable[[], Any]) -> Any:
        """*step*, with *run*'s analysis budget (`analysis_budget`).

        The analyses answer "could not tell in time" themselves, each as for
        a callee it cannot read. One that does not, and lets the budget's
        exception out, is asked again without a budget: a step left half
        done would answer for less than the statement does.
        """
        budget = run.analysis_budget
        try:
            with analysis_budget(budget):
                return step()
        except AnalysisBudgetExceeded:
            budget.tripped = True
            with no_analysis_budget():
                return step()

    def _settle_budget(self, run: StatementRun) -> None:
        """Note what *run*'s analyses took, and when they ran past its budget,
        run it uncached with its outputs keyed by value, and watch what of
        the process it changes (`_observe_process_state`)."""
        budget = run.analysis_budget
        if budget is None:
            return
        run.analysis_spent = budget.spent()
        if not budget.tripped:
            return
        run.past_budget = True
        run.skip_cache = True
        reasons = run.metrics["uncacheable_reasons"]
        if ANALYSIS_BUDGET_REASON not in reasons:
            reasons.append(ANALYSIS_BUDGET_REASON)
        run.process_before = (os.getcwd(), dict(os.environ))

    @staticmethod
    def _noting_budget(run: StatementRun) -> float:
        """The CPU seconds noting what *run* finds by a lookup as it runs may
        take (`lookups_seen.watching`): its analysis budget."""
        budget = run.analysis_budget
        return analysis_budget_seconds(None) if budget is None else budget.seconds

    def _budget_left(self, run: StatementRun) -> AnalysisBudget | None:
        """What is left of *run*'s analysis budget, for the analyses after it
        ran; None for a statement that has none."""
        budget = run.analysis_budget
        if budget is None:
            return None
        return AnalysisBudget(max(0.0, budget.seconds - run.analysis_spent))

    @contextmanager
    def _after_it_ran(self, run: StatementRun) -> Generator[None, None, None]:
        """Run the analyses below, after *run* ran, within what is left of
        its budget, and count what they took."""
        left = self._budget_left(run)
        if left is None:
            yield
            return
        try:
            with analysis_budget(left):
                yield
        finally:
            run.analysis_spent += left.spent()

    @staticmethod
    def _keeps_plot_displays(run: StatementRun) -> bool:
        """Whether *run*, refused only because it draws through pyplot,
        has its displays held for the cell all the same: what a plot run
        showed is what keeps it (`plot_outputs`)."""
        reasons = run.metrics.get("uncacheable_reasons") or ()
        return run.keep_displays and bool(reasons) and all(is_pyplot_reason(r) for r in reasons)

    def _memos_used(
        self, run: StatementRun, memos_before: list | None, memos_cleared: helper_memos.Clears | None
    ) -> tuple[Any, list[dict] | None]:
        """What *run*'s statement did to the helper memos it called
        (`helper_memos.used`), with the changes an entry carries. A
        statement of ``def`` and ``class`` blocks only binds: one that called
        no memo (its decorators, defaults and class body ran none, and
        cleared none) used none, though its text names ``cache_clear`` and
        a memo it can reach holds more answers than `helper_memos.used` reads."""
        if _only_defines(run.tree) and helper_memos.none_moved(memos_before, memos_cleared):
            return None, None
        user_ns = self.shell.user_ns
        clears = bool(memos_before) and helper_memos.clears(run.code, user_ns)
        # What it put into a memo is stored with the outputs, unless it
        # reads a memo's counters, which no hit gives back.
        changes: list[dict] | None = None if clears and helper_memos.reads_counters(run.code, user_ns) else []
        memos = helper_memos.used(
            memos_before, clears=clears, ns=user_ns, site=(run.code, None), changes=changes, cleared=memos_cleared
        )
        return memos, changes

    def _note_plot_memos(
        self, run: StatementRun, memos_before: list, memos_cleared: helper_memos.Clears | None
    ) -> None:
        """For a statement refused only for drawing: what a served plot run
        holding it must find in the memos it read and put into the ones it
        filled, as a hit does (`PlotFacts.memos`)."""
        if not self._keeps_plot_displays(run):
            return
        try:
            memos, changes = self._memos_used(run, memos_before, memos_cleared)
        except Exception:  # noqa: BLE001 - fails closed: not read: the plot run is not kept
            run.plot_memos = "cash could not read the helper memos it called"
            return
        run.plot_memos = memos[1] if isinstance(memos, tuple) else (memos, changes or None)

    def _refuse_entropy_seed(self, run: StatementRun, execution: StatementExecution) -> None:
        """Refuse *run* when it seeded a global random stream from the
        system's entropy (``random.seed()``), at any point: a run leaves the
        stream somewhere new each time, which no stored run can stand in for,
        so it runs every time, as a plot run holding it does."""
        streams = self._randomness.entropy_seeded
        if not streams or not execution.result.success:
            return
        run.skip_cache = True
        run.metrics["uncacheable_reasons"].append(
            f"it seeds {_describe_streams(streams)} from the system's entropy, which a run leaves "
            "somewhere new each time: it runs every time"
        )

    @staticmethod
    def _refuse_if_it_drew(run: StatementRun, execution: StatementExecution) -> None:
        """Refuse *run*, cached on the condition that it does not touch
        pyplot (``unless_it_draws``), when pyplot's code ran in it, as the
        helper's text alone refused it before: it runs every time, its
        outputs keyed by value. Not recorded, it is taken to have drawn."""
        if run.unless_it_draws is None or run.skip_cache or not execution.result.success:
            return
        unit = run.trace_unit
        if unit is not None and not unit.pyplot_ran:
            return
        run.skip_cache = True
        run.value_varies = True
        run.metrics["uncacheable_reasons"].append(run.unless_it_draws)

    def _refuse_process_registries(
        self, run: StatementRun, execution: StatementExecution, before: process_registries.Snapshot
    ) -> None:
        """Refuse *run* when it changed a registry the process keeps outside
        any variable (`process_registries`): ``atexit.register(flush)``,
        ``signal.signal(...)``, ``logging.getLogger("lib").setLevel(10)``.
        A served entry would not change it again: after a restart the
        handler was never installed.

        Nor, after that, a run that finds it already as the statement sets
        it (``setLevel(10)`` on a level that is 10): it still writes it,
        which a served entry would not, and a new process finds it unset.
        The same for a first run that finds it so, when the statement calls
        a setter cash names (`callee_reach.process_state_writes`).
        Said the second time the statement changes one, once for each
        statement and registry: a library's setup made once a process on
        first use (tqdm's monitor thread and its ``atexit`` callback, on
        the first bar) changes it only the first time."""
        if not execution.result.success or attribute_or(run.annotation, "assume_safe", False):
            return
        found = process_registries.changed(before)
        if not found:
            what = self._registry_writers.get(run.code)
            if what is None and REGISTRY in run.process_state:
                # It calls a setter (`callee_reach.process_state_writes`)
                # and found the setting already made: a new process has not.
                what = PROCESS_REGISTRY_REASON.format(registries="a setting the process keeps, already as it sets it")
            if what is not None:
                run.process_state = run.process_state | {REGISTRY}
                if not run.skip_cache:
                    run.skip_cache = True
                    run.metrics["uncacheable_reasons"].append(what)
            return
        # Kept for a later kernel too (`StatementRecords.note_process_state`):
        # after a restart, a cell run alone gets the statement run again
        # first (`ReexecutionPlanner.unrun_process_writers`), as Restart &
        # Run All runs it.
        run.process_state = run.process_state | {REGISTRY}
        what = PROCESS_REGISTRY_REASON.format(registries="; ".join(found))
        again = run.code in self._registry_writers
        self._registry_writers[run.code] = what
        if run.skip_cache:
            return
        run.skip_cache = True
        run.metrics["uncacheable_reasons"].append(what)
        said = f"{what}\n{run.code}"
        if not again or said in self._unseen_warned:
            return
        self._unseen_warned.add(said)
        fix = (
            "nothing, if the statement should run every time (a setup cell); put '# @cash:assume-safe' "
            "on the statement if the change does not matter."
        )
        log_diagnostic(logger, "NOTEBOOK-UNSEEN-WRITES", what, fix)
        warn_diagnostic(CashWarning, "NOTEBOOK-UNSEEN-WRITES", what, fix)

    def _refuse_unseen_writes(
        self,
        run: StatementRun,
        execution: StatementExecution,
        memos_before: list | None = None,
        memos_cleared: helper_memos.Clears | None = None,
    ) -> None:
        """Refuse *run* when a function of the user's that ran in it changes
        something its outputs leave out (`unseen_writes`): a served entry
        would not change it. Said once for each function. *memos_before*
        and *memos_cleared* (`helper_memos.watched`, `watching_clears`): the
        memos it could call, whose bodies that ran are read where no trace
        recorded them."""
        unit = run.trace_unit
        if run.skip_cache or not execution.result.success:
            return
        if attribute_or(run.annotation, "assume_safe", False):
            return
        ns = self.shell.user_ns
        ran = unit is not None
        if unit is None:
            # No record of what ran. The body of a memo whose miss count
            # moved did run: read as the trace reads it, as a served entry
            # would put the memo's answer back without running it
            # (``next(_ctr)`` inside it, the counter left behind). Else what
            # the statement's objects could run (`writers_without_a_trace`).
            too_big: set[str] = set()
            try:
                bodies = helper_memos.bodies_run(memos_before, memos_cleared)
                found = unseen_writers(bodies, (), run.outputs, ns, run.code) if bodies else []
                ran = bool(found)
                if not found:
                    found = writers_without_a_trace(run.code, ns, run.outputs, too_big)
            except Exception:  # fails closed
                logger.debug("unseen writer walk failed", exc_info=True)
                found = [("?", (UNREADABLE,))]
        else:
            statement = [code for code, (g, _m) in unit.codes.items() if code.co_qualname == "<module>" and g is ns]
            collected = unit.collected
            by_code = unseen_writers(unit.codes, statement, run.outputs, ns, run.code, collected)
            found = by_code + [finalizer_writer(name) for name, _inside in unit.finalizers]
            if found and not run.collected_first:
                # Only what a garbage collection ran in it, which may be
                # garbage earlier work left: its next run collects first
                # (`_collect_first`), and is refused for what then runs.
                own = {code: where for code, where in unit.codes.items() if code not in collected}
                mine = unseen_writers(own, statement, run.outputs, ns) if collected and by_code else by_code
                mine = mine + [finalizer_writer(name) for name, inside in unit.finalizers if not inside]
                if not mine:
                    collect_first = self.tracking_state.collect_first
                    collect_first[_collect_place(run)] = None
                    while len(collect_first) > _UNSEEN_REFUSED_KEPT:
                        del collect_first[next(iter(collect_first))]
                    if self._collect_first_store is not None:
                        self._collect_first_store.add(_collect_place(run))
                    run.skip_cache = True
                    run.metrics["uncacheable_reasons"].append(COLLECTED_ONLY_REASON.format(fn=found[0][0]))
                    return
        refused = self.tracking_state.unseen_refused
        place = f"{run.source_hash}:{run.occurrence_index}"
        if not found:
            if unit is not None:
                self._still_refused_for_unseen_writes(run, place)
            return
        fn, targets = found[0]
        if targets == (SET_LATER,):
            what = SET_LATER_REASON.format(fn=fn)
        elif targets == (UNREADABLE,):
            what = UNREADABLE_REASON
        else:
            if ran:
                reason = UNSEEN_WRITES_REASON
            else:
                reason = COULD_RUN_TOO_BIG_REASON if fn in too_big else COULD_RUN_REASON
            what = reason.format(fn=fn, targets=", ".join(targets), it="it" if len(targets) == 1 else "them")
        run.skip_cache = True
        run.metrics["uncacheable_reasons"].append(what)
        if unit is not None:
            # A later run need not reach the writer (a ``cached_property``
            # filled, a hash a tuple kept): its trace would not hold it, and
            # stored, it would be served after a restart, where the writer
            # runs again.
            refused.pop(place, None)
            refused[place] = (what, live_writers(unit.codes, found, ns, _shadow.SHADOW.notebook_name))
            while len(refused) > _UNSEEN_REFUSED_KEPT:
                del refused[next(iter(refused))]
        # Read from the objects, a statement only near the method (one
        # filling the list) counts too: said for each statement.
        said = fn if unit is not None else f"{fn}\n{run.code}"
        if said in self._unseen_warned:
            return
        self._unseen_warned.add(said)
        fix = (
            "name what the function changes in the statement (pass it in and return it), or put "
            "'# @cash:assume-safe' on the statement if the change does not matter."
        )
        log_diagnostic(logger, "NOTEBOOK-UNSEEN-WRITES", what, fix)
        warn_diagnostic(CashWarning, "NOTEBOOK-UNSEEN-WRITES", what, fix)

    def _tell_unrooted_write(self, run: StatementRun, what: str) -> None:
        """Warn, once per statement, that it writes into an object no name
        in its text roots (`unrooted_write`): it runs every time, and what
        reads any variable after it runs again."""
        said = f"unrooted\n{run.code}"
        if said in self._unseen_warned:
            return
        self._unseen_warned.add(said)
        fix = (
            "write into the variable by its name (`points[7].x = -3`, `setattr(points[7], 'x', -3)`), "
            "or put '# @cash:assume-safe' on the statement if the change does not matter."
        )
        what = f"{what}, so the statement runs every time and every variable is taken as changed by it"
        log_diagnostic(logger, "NOTEBOOK-UNSEEN-WRITES", what, fix)
        warn_diagnostic(CashWarning, "NOTEBOOK-UNSEEN-WRITES", what, fix)

    def _tell_unreadable_changers(self, run: StatementRun, what: str) -> None:
        """Warn, once per statement, that it calls a function whose text
        cannot be read (`unreadable_changers`): it runs every time, waived
        or not, so a statement that carries the waiver is not told to add
        it."""
        said = f"unreadable\n{run.code}"
        if said in self._unseen_warned:
            return
        self._unseen_warned.add(said)
        if attribute_or(run.annotation, "assume_safe", False):
            fix = (
                "define the function in a cell or a file instead of through exec or a compiled string. "
                "The '# @cash:assume-safe' on the statement does not cache it: a waiver cannot cover a "
                "function whose code cash cannot read."
            )
        else:
            fix = (
                "define the function in a cell or a file instead of through exec or a compiled string, or put "
                "'# @cash:assume-safe' on the statement if what it changes does not matter."
            )
        log_diagnostic(logger, "NOTEBOOK-UNSEEN-WRITES", what, fix)
        warn_diagnostic(CashWarning, "NOTEBOOK-UNSEEN-WRITES", what, fix)

    def _still_refused_for_unseen_writes(self, run: StatementRun, place: str) -> None:
        """Refuse *run*, whose trace holds no writer, when its statement was
        refused for one this session and that writer is still alive."""
        refused = self.tracking_state.unseen_refused
        entry = refused.get(place)
        if entry is None:
            return
        what, writers = entry
        if not any(there() for there in writers):
            del refused[place]
            return
        run.skip_cache = True
        run.metrics["uncacheable_reasons"].append(what)

    @staticmethod
    def _observe_process_state(run: StatementRun) -> None:
        """What of the process a statement past its budget changed, seen:
        what it hands over was not read for it (`callee_reach.handed`)."""
        if run.process_before is None:
            return
        cwd, environ = run.process_before
        run.process_before = None
        changed = set(run.process_state)
        try:
            if os.getcwd() != cwd:
                changed.add(CWD)
        except OSError:
            changed.add(CWD)
        if dict(os.environ) != environ:
            changed.add(ENVIRON)
        run.process_state = frozenset(changed)

    def _tell_items_unread(self, run: StatementRun, unread: list[str]) -> None:
        """Say once per statement that it runs every time because a
        container it reads an item of holds more objects than cash reads to
        rule out an iterator in it (``NOTEBOOK-ITEMS-UNREAD``)."""
        if run.source_hash in self._items_unread_told:
            return
        self._items_unread_told.add(run.source_hash)
        what = (
            f"this statement reads an item of {', '.join(unread)} by an index or method cash cannot follow, and "
            "it holds more objects than cash reads to rule out an iterator or stream, which a cache hit would "
            "not advance: the statement runs every time rather than be served from the cache"
        )
        fix = (
            "read the item by a constant index or key, or keep iterators and streams out of a container this "
            "big; then the statement is cached again."
        )
        log_diagnostic(logger, "NOTEBOOK-ITEMS-UNREAD", what, fix)
        warn_diagnostic(CashWarning, "NOTEBOOK-ITEMS-UNREAD", what, fix)

    def _tell_looked_up_by_string(self, run: StatementRun, reason: str) -> None:
        """Say once per statement that it runs every time because what it
        reaches is looked up by a string its trace cannot follow
        (``KEY-UNTRACKABLE-DEP``): ``m = importlib.import_module(name)`` in
        a helper, then ``m.scale(x)``. Keyed by its text without the loop's
        pass marker, so a loop's fifty passes say it once."""
        told = run.verdict_hash or run.source_hash
        if told in self._by_string_told:
            return
        self._by_string_told.add(told)
        if run.source_hash in self._callable_unread_warned:
            return  # already told it runs every time (NOTEBOOK-CALLABLE-UNREAD)
        fix = (
            "import what it needs with an import statement rather than by a string (importlib.import_module, "
            "globals()[...], eval), so the key names it."
        )
        log_diagnostic(logger, "KEY-UNTRACKABLE-DEP", reason, fix)
        warn_diagnostic(CashCacheIneffectiveWarning, "KEY-UNTRACKABLE-DEP", reason, fix)

    def _tell_past_budget(self, run: StatementRun, cost: float) -> None:
        """Say once per statement that it was not cached because working out
        how to key it took longer than it could save
        (``NOTEBOOK-ANALYSIS-BUDGET``); only for a statement slow enough that
        caching it would have mattered."""
        if not run.past_budget or cost < COMPUTE_FLOOR_S or run.source_hash in self._past_budget_told:
            return
        self._past_budget_told.add(run.source_hash)
        budget = run.analysis_budget.seconds if run.analysis_budget is not None else 0.0
        what = (
            f"this statement ran {cost:.2f}s and was not cached: working out what it can run through the "
            f"objects it hands over took more than its {budget:.1f}s budget (four times what it took the last "
            "time it ran, at least half a second). It runs every time, and what it binds is keyed by its value."
        )
        fix = (
            "nothing to do: when it runs, it measures itself, and its next budget follows. To cache it anyway, "
            "pass the function and the values it needs rather than an object graph holding them, or wrap the "
            "work in a function decorated with @cash.cache."
        )
        log_diagnostic(logger, "NOTEBOOK-ANALYSIS-BUDGET", what, fix)
        warn_diagnostic(CashCacheIneffectiveWarning, "NOTEBOOK-ANALYSIS-BUDGET", what, fix)

    def _begin(self, run: StatementRun) -> None:
        """Read *run*'s annotation, warn about its randomness, start its
        metrics and parse it."""
        code = run.code
        reducer_writes.watch(self.shell.user_ns)
        run.reducer_mark = reducer_writes.runs_now()
        run.effective_ttl, run.force_persist, run.skip_cache, run.allow_random = statement_directives(
            run.annotation, run.ttl, self.persist_all
        )
        self._calls.begin_statement(run.effective_ttl, run.force_persist)
        # A seed set where no statement shows it (before `%cash_on`, inside an
        # imported function, or by the statement above) is in force from here.
        self._randomness.adopt_unseen_seeds()
        run.unseeded_calls = self._randomness.warn_unseeded(code, run.allow_random, skip_cache=run.skip_cache)
        self._randomness.warn_entropy_reseed(code)
        run.metrics = {
            "status": CacheStatus.UNKNOWN,
            "execution_time": 0.0,
            "total_time": 0.0,
            "saved_time": 0.0,
            "error": None,
            "restored_vars": [],
            "code": code.strip(),
            # The badge shows the user's own layout. NEVER part of the cache
            # key: `code` above is what is hashed, always.
            "display_code": run.display_code,
            "uncacheable_reasons": [],
        }
        if run.skip_cache:
            # Only ``# @cash:no-cache`` refuses it this early.
            run.metrics["miss_reason"] = NO_CACHE_REASON
        self._randomness.stamp_random_effect(run.metrics, code, run.unseeded_calls)
        logger.debug("%s Processing statement: %s...", _LOG_DEBUG, code[:50])

        run.process_start = _perf_counter()

        # Shared with every other reading of this text (`parse_cached`):
        # the analyses of the statement walk its tree once (`walk_tree`).
        run.tree = parse_cached(code.strip())

    def _analyze(self, run: StatementRun) -> tuple[StatementEffects, float, float]:
        """Key *run* and settle its inputs and outputs.

        Returns ``(effects, analysis_time, hash_time)``.
        """
        effects, run.source_hash, run.cache_key, analysis_time, hash_time = self._analyze_and_hash(
            run.code, occurrence_index=run.occurrence_index, tree=run.tree
        )
        run.key_parts = self._key_parts
        if self._module_state_unread is not None:
            _refuse_unanalysed(run, "tell which modules it sets state on", self._module_state_unread)
            self._module_state_unread = None
        outputs = set(effects.outputs)
        callee_globals = set(effects.callee_globals)
        run.callee_globals = frozenset(callee_globals)
        # Caller-forced outputs (accumulator-loop fast path): capture
        # and restore these on top of the AST-discovered outputs, and mark them
        # as expected writes so an in-place accumulator mutation (``out.append``)
        # is not read as a caching blocker. Added AFTER the cache key is computed
        # so it is unaffected — the key already tracks the loop source + input
        # lineages (a forced output only ever enters the key when it is a module,
        # which an accumulator never is).
        if run.force_outputs:
            outputs = outputs | run.force_outputs
        # A callee's writes to globals join ``outputs`` so their lineage is
        # bumped (a downstream consumer of the accumulator must re-key), and the
        # statement is skip-cached (`_route_mutations`) so the write actually
        # happens.
        #
        # NOT captured and restored: that is unsound the moment a global has
        # more than ONE writer, because an absolute end state does not compose
        # with a prefix that was itself skipped. Two calls to the same
        # appending helper in one cell, cold run::
        #
        #     expected  ['ok:3.3', 'cleanup', 'err:zero_div', 'cleanup']
        #     observed  ['err:zero_div', 'cleanup']
        #
        # The first writer's contribution is simply gone. ``force_outputs``
        # above CAN restore an accumulator, but only under
        # ``seeded_accumulator_loop``'s conditions -- each container seeded
        # empty in the same cell, written only inside this one loop -- which
        # are precisely the guarantees that make one writer's snapshot
        # sufficient.
        if callee_globals:
            outputs = outputs | callee_globals
        # ``Out[2].set_title('x')`` changes the axes ``Out`` holds, not
        # IPython's history, which as an output got a lineage and was
        # evicted as a name no cell binds (`history_names`). A statement
        # binding ``Out`` (``Out = {...}``) binds it all the same: still
        # IPython's before it runs, it is the user's after.
        bound = set(effects.outputs) - callee_globals
        outputs -= history_names(outputs - bound, self.shell.user_ns)
        run.inputs, run.outputs = set(effects.inputs), outputs
        # Exposed so the badge can show a short prefix in the row-detail "Key"
        # field: two runs of the same statement in the same slot or not.
        run.metrics["cache_key"] = run.cache_key
        return effects, analysis_time, hash_time

    def _value_keyed(self, run: StatementRun) -> frozenset[str]:
        """The outputs of *run* keyed by value (`_drawn_names`,
        `_changed_from_refused_entry`), noted for its entry to keep.

        In a control structure's body too: the simulation takes what the
        structure bound from the outcome its run recorded, filed for that
        copy of it in the cell (`outcome_key`), value-keyed lineages
        included. Left out there, a draw in an ``if`` handed its reader in
        the next cell the value built on the first draw on every run."""
        keyed = self._drawn_names(run) | self._changed_from_refused_entry(run)
        if run.needs_trace and run.skip_cache:
            # Its key does not name what a string found, and it is not
            # stored, so no entry is refused to say it ran again: refused as
            # it ran (it wrote a file), it runs every time under the same
            # key, and can bind a new value each time.
            keyed |= frozenset(run.outputs)
        run.value_keyed_outputs = keyed
        return keyed

    def _id_held_outputs(self, run: StatementRun, cost: float) -> frozenset[str]:
        """The outputs of *run* that hold the ``id()`` of an object the
        notebook holds (`identity_held_reason`), to be keyed by their value.

        Such a value is not stored, and runs again; but its lineage named
        only its code and inputs, which stay the same when the object it
        points at is a new one (restored, or after a restart). What a later
        statement or call built from it was then served by that lineage,
        spelling the old address where plain Python spells the new one:
        ``df = make_frame(keys)`` below ``keys = [... str(id(p.child))]``.
        Keyed by its value, a new address is a new lineage, and an equal
        value keeps what is built on it served.

        Asked of a statement whose code, or a function of the user's it
        calls, reads ``id`` or ``repr`` (`_ID_SPELLERS`), stored or not: one
        priced out of the store, or refused for another reason, is never
        walked by the share check, and its readers are served by its lineage
        all the same. Not of any other: the walk reads every text of the
        value, 0.3 s for a frame of a million texts, after a statement that
        took a millisecond. One the share check later finds holding an id()
        all the same is asked from its next run on (`_spells_ids`). The
        answers are kept for the share check (`run.identity_verdicts`),
        which then does not walk the same values again. Within the share
        check's budget for a statement that took *cost*, as there."""
        run.identity_verdicts = {}
        if not run.outputs or (
            run.source_hash not in self._spells_ids and not reads_a_builtin(run.code, self.shell.user_ns, _ID_SPELLERS)
        ):
            return frozenset()
        user_ns = self.shell.user_ns
        restored_into = run.metrics.get("stored_in_place") or ()
        held: set[str] = set()
        try:
            with walk_budget(store_share_budget(cost, run.force_persist)), reading_every_spelling():
                for name in sorted(run.outputs):
                    value = user_ns.get(name)
                    if value is None or self._kernel_object(value):
                        continue
                    reason = identity_held_reason(name, value, user_ns, weak_holders=name not in restored_into)
                    run.identity_verdicts[name] = (value, reason)
                    if isinstance(reason, IdentityHeld) and reason.kind == ID_KIND:
                        held.add(name)
        except WalkBudgetExceeded:
            run.identity_verdicts = {}
        return frozenset(held)

    def _note_refused_entry(self, run: StatementRun, metadata: Any, cached_data: Any) -> None:
        """What `_changed_from_refused_entry` compares with: the entry's digests
        of its outputs, its values for the outputs it has none of, and which
        it had keyed by value."""
        run.refused_value_keyed = frozenset(attribute_or(metadata, "value_keyed", None) or ())
        run.refused_digests = dict(attribute_or(metadata, "rerun_digests", None) or {})
        run.refused_stamp = attribute_or(metadata, "timestamp", None)
        kept = self._refused_entry_digests.get(run.cache_key)
        if kept is not None and run.refused_stamp is not None and kept[0] == run.refused_stamp:
            # A rerun before this one hashed this entry's values and was not
            # stored: what it found stands while the entry does.
            run.refused_digests = {**kept[1], **run.refused_digests}
        if not set(run.refused_digests) >= set(attribute_or(metadata, "outputs", None) or ()):
            run.refused_values = _entry_values(cached_data)

    def _changed_from_refused_entry(self, run: StatementRun) -> frozenset[str]:
        """The outputs of *run* keyed by value after a rerun under the same
        key (`StatementRun.key_blind`).

        Run again under the same key, a statement can bind a new value: those
        outputs are keyed by value, so what is built on them misses. One
        that came out as the entry held it keeps the formula's lineage: a
        statement the trace refuses on every run (code it ran is rebuilt
        each time) would otherwise move every reader below once, and on, a
        level per session. But only while the entry holds what was built on
        the formula's lineage: one a rerun stored after keying an output by
        value holds that rerun's value, so the output is keyed by value
        again, and an equal value finds what was built on it. A value that
        cannot be compared within the budget of a change check counts as
        changed."""
        if not run.key_blind:
            return frozenset()
        stored = run.refused_values
        run.refused_values = None
        ns = self.shell.user_ns
        changed = set(run.refused_value_keyed & run.outputs)
        for name in run.outputs:
            if name not in ns:
                changed.add(name)
                continue
            after = value_hash.budgeted_hash(ns[name], self.compute_hash)
            if after is None or value_hash.is_identity_fallback_hash(ns[name], after):
                changed.add(name)
                continue
            run.rerun_digests[name] = after
            if name in changed:
                continue
            before = run.refused_digests.get(name)
            if before is None and stored is not None and name in stored:
                before = value_hash.budgeted_hash(stored[name], self.compute_hash)
                if before is not None and run.refused_stamp is not None:
                    self._keep_refused_entry_digest(run, name, before)
            if before is None or before != after:
                changed.add(name)
        return frozenset(changed)

    def _keep_refused_entry_digest(self, run: StatementRun, name: str, digest: str) -> None:
        """Keep the digest of the stored value of *name* the entry *run* refused
        held (`_refused_entry_digests`)."""
        kept = self._refused_entry_digests.get(run.cache_key)
        if kept is None or kept[0] != run.refused_stamp:
            kept = (run.refused_stamp, {})
        kept[1][name] = digest
        self._refused_entry_digests.pop(run.cache_key, None)
        self._refused_entry_digests[run.cache_key] = kept
        while len(self._refused_entry_digests) > _UNSEEN_REFUSED_KEPT:
            del self._refused_entry_digests[next(iter(self._refused_entry_digests))]

    @staticmethod
    def _drawn_names(run: StatementRun) -> frozenset[str]:
        """The names *run* bound afresh when it runs every time because it
        changed what it read in place: ``t = Q.popleft()``, ``t =
        OBJ.draw()``, ``t = G.send(None)``. Each run can bind a new value
        under the same key, so they are keyed by value, as a no-cache
        statement's outputs are; the objects it changed are left as they
        are (`capture_and_track_variables`)."""
        if not run.skip_cache:
            return frozenset()
        changed = run.in_place | (run.outputs & run.inputs)
        if not changed:
            return frozenset()
        return frozenset(run.outputs - run.inputs - changed)

    def _decide_cacheability(self, run: StatementRun) -> None:
        """Skip-cache *run* when the static cacheability decision refuses it."""
        if run.skip_cache:
            return
        # A ``def`` is judged without the helpers defined below it that its
        # body calls (`forward_helpers`), as on a first Run All or after a
        # restart, where they are not bound yet: found on the next Run All,
        # one that draws with pyplot turned the verdict to "varies", which
        # put the function's value into its lineage, so the function and
        # all that holds or calls it took another lineage than the first
        # Run All's and missed. Its body runs when it is called, and the
        # call is judged then.
        user_ns = self.shell.user_ns
        later = forward_helpers(run.code, user_ns)
        if later:
            user_ns = {name: value for name, value in user_ns.items() if name not in later}
        cacheable, reasons, varies, unless_it_draws = cacheability_verdict(
            code=run.code,
            tree=run.tree,
            inputs=run.inputs,
            outputs=run.outputs,
            annotation=run.annotation,
            analysis=run.analysis,
            user_ns=user_ns,
            variable_lineage=self.tracking_state.variable_lineage,
            is_stateful_call=self._check_callable_stateful,
            scan_forbidden=CodeAnalyzer.scan_for_forbidden_functions,
            # What it runs is recorded (``Unit.pyplot_ran``): a helper that
            # can draw refuses it only when it did (`_refuse_if_it_drew`).
            pyplot_seen_as_it_runs=_shadow.SHADOW is not None,
        )
        if not cacheable:
            run.metrics["uncacheable_reasons"].extend(reasons)
            run.skip_cache = True
            # Refused for another reason first (a name with no lineage), a
            # draw (``t = next(G)``) still binds a new value each run.
            run.value_varies = varies or bool(
                drawn_stream_inputs(run.tree, run.inputs, run.outputs, self.shell.user_ns)
            )
            return
        run.unless_it_draws = unless_it_draws
        unfollowed, by_string, unkeyed_modules, followed = unkeyed_reach(
            run.code, run.inputs, self.shell.user_ns, self.tracking_state.variable_lineage
        )
        if unfollowed:
            # Its key cannot name what the notebook functions held in them
            # read (``held_functions``): served, it could be stale.
            names = ", ".join(repr(n) for n in sorted(unfollowed))
            run.metrics["uncacheable_reasons"].append(
                f"Reads {names}, which holds more objects than cash walks to find the notebook functions in it: "
                f"what those functions read cannot be keyed, so the statement runs every time"
            )
            run.skip_cache = True
            run.value_varies = True
            return
        if by_string and followed and _shadow.SHADOW is not None:
            # What the string found is recorded as it runs, and its trace is
            # checked before a hit is served (``cache_key.lookups_followed``).
            run.needs_trace = True
        elif by_string:
            # Its key cannot name the function a string spells at run time
            # (``string_lookups``): served, it could be stale.
            who = "The statement" if THE_STATEMENT in by_string else ", ".join(repr(n) for n in sorted(by_string))
            reason = (
                f"{who} looks names up by a string (globals(), eval, vars(), getattr on a module, "
                f"importlib.import_module, __import__): which function that reaches, and what it reads, "
                f"is known only when it runs, so the statement runs every time"
            )
            run.metrics["uncacheable_reasons"].append(reason)
            self._tell_looked_up_by_string(run, reason)
            run.skip_cache = True
            run.value_varies = True
            return
        if unkeyed_modules:
            # Its key names the code of the modules whose objects it calls
            # into (``held_modules``), and the file of these cannot be read:
            # served, it could be stale.
            names = ", ".join(repr(n) for n in sorted(unkeyed_modules))
            run.metrics["uncacheable_reasons"].append(
                f"Reads objects of classes from your module {names}, whose file cannot be read: "
                f"what their methods run cannot be keyed, so the statement runs every time"
            )
            run.skip_cache = True
            run.value_varies = True
            return
        unreadable = unreadable_changers(
            called_names(run.tree) | handed_names(run.tree) | called_methods(run.tree), self.shell.user_ns
        )
        if unreadable:
            names = ", ".join(repr(n) for n in unreadable)
            run.metrics["uncacheable_reasons"].append(
                f"Calls {names}, whose text cannot be read (defined through exec, or compiled from a string): "
                f"what it reads or changes cannot be told, so the statement runs every time"
            )
            run.skip_cache = True
            run.value_varies = True
            self._tell_unreadable_changers(run, run.metrics["uncacheable_reasons"][-1])
            return
        why = drawn_stream_inputs_why(run.tree, run.inputs, run.outputs, self.shell.user_ns)
        drawn = list(why)
        if drawn:
            streams = [repr(name) for name, kind in why.items() if kind == STREAM]
            unread = [repr(name) for name, kind in why.items() if kind == UNREAD]
            if streams:
                run.metrics["uncacheable_reasons"].append(
                    f"Reads from {', '.join(streams)}, an iterator or stream: "
                    f"a cache hit would not advance it, so the statement runs every time"
                )
            if unread:
                run.metrics["uncacheable_reasons"].append(
                    f"Reads an item of {', '.join(unread)} by an index or method cash cannot follow, and it holds "
                    f"more objects than cash reads to rule out an iterator a cache hit would not advance, "
                    f"so the statement runs every time"
                )
                self._tell_items_unread(run, unread)
            run.skip_cache = True
            run.value_varies = True
            run.drew_from_stream = any(isinstance(self.shell.user_ns.get(name), io.IOBase) for name in drawn)
            return
        held = moved_through_callables(run.tree, run.inputs, run.outputs, self.shell.user_ns)
        if held:
            # ``w = buf.write`` then ``w('hi')``: the same call as
            # ``buf.write('hi')``, which the statement's text refuses.
            streams = [repr(name) for name, kind in held.items() if kind == STREAM]
            locks = [repr(name) for name, kind in held.items() if kind == LOCK]
            if streams:
                run.metrics["uncacheable_reasons"].append(
                    f"Calls {', '.join(streams)}, which holds an iterator or stream: "
                    f"a cache hit would not advance it, so the statement runs every time"
                )
            if locks:
                run.metrics["uncacheable_reasons"].append(
                    f"Calls {', '.join(locks)}, which holds a lock: "
                    f"a cache hit would not take or release it, so the statement runs every time"
                )
            run.skip_cache = True
            run.value_varies = True
            return
        registered = effect_calls_on_functions(run.tree, self.shell.user_ns)
        if registered:
            run.metrics["uncacheable_reasons"].append(
                f"Calls {', '.join(registered)} on a function for its effect: "
                f"what it changes is kept on the function, which a cache hit would not change, "
                f"so the statement runs every time"
            )
            run.skip_cache = True
            return
        deleted = _deleted_names(run.tree)
        if deleted:
            run.metrics["uncacheable_reasons"].append(
                f"Deletes {', '.join(repr(name) for name in deleted)}: "
                f"a cache hit would leave it bound, so the statement runs every time"
            )
            run.skip_cache = True
            return
        drawn = library_streams_read(run.code, self.shell.user_ns)
        if drawn:
            run.metrics["uncacheable_reasons"].append(
                f"Reads from {', '.join(drawn)}, an iterator or stream set on a library's module: "
                f"a cache hit would not advance it, so the statement runs every time"
            )
            run.skip_cache = True
            return
        looked_at = reads_open_handle(run.inputs - run.outputs, self.shell.user_ns)
        if looked_at:
            # The handle's lineage names where it stood when it was opened,
            # not where it stands now: ``pos = fh.tell()`` after a read must
            # not be served the position an earlier run saw before it.
            run.metrics["uncacheable_reasons"].append(
                f"Reads {', '.join(repr(n) for n in looked_at)}, an open file: "
                f"where it stands changes as it is read, so the statement runs every time"
            )
            run.skip_cache = True
            run.drew_from_stream = True

    def _serve_hit(
        self,
        run: StatementRun,
        cached_data: Any,
        metadata: StatementCacheMetadata | None,
        unseeded_fits: Any,
    ) -> ProcessResult | None:
        """Restore *run* from its entry; the finished result, or None when the
        restore failed and the statement must run after all."""
        # The modules its callees imported in their body as its run did.
        if metadata is not None:
            import_body_modules(metadata.body_imported)
        # Read before the restore moves the generators.
        advanced = None if is_control_body(run.code) else carriers_an_entry_advanced(cached_data, self.shell.user_ns)
        reseeded = (
            cached_data.get("rng_reseeded")
            if isinstance(cached_data, dict)
            and cached_data.get("rng_state")
            and rng_replay_is_current(cached_data, self._randomness.seed_epochs)
            else None
        )
        # The streams the hit puts back, which the cell's observation counts.
        replayed = (
            set(cached_data.get("rng_state") or ())
            if isinstance(cached_data, dict) and rng_replay_is_current(cached_data, self._randomness.seed_epochs)
            else set()
        )
        before_hit = self._randomness.before_hit() if replayed else None
        hit_result = self._hits.serve(run, cached_data, metadata, self._randomness.seed_epochs)
        if hit_result is not None and before_hit is not None:
            self._randomness.observe_hit(before_hit, replayed)
        if hit_result is None:
            if self._hits.last_refusal:
                self._freshness.last_miss_reason = self._hits.last_refusal
            return None
        self._last_runs.note(
            run.pass_slot or run.code,
            run.cache_key,
            self.tracking_state.statement_entry_lineages.get(run.code),
            parts=run.key_parts,
        )
        if metadata is not None and metadata.scalar_identity:
            # Stored where an attribute was set on a pandas scalar: this
            # session's statements keep them by identity too.
            turn_on_scalar_identity()
        elif metadata is not None and metadata.scalar_identity is False:
            self._restored_scalar_values.update(run.outputs)
        # The streams its run seeded, put back where that run left them.
        self._randomness.adopt_seeds_of_a_hit(reseeded, run.code)
        if metadata is not None:
            sparse_order.put_in_order(metadata.sparse_ordered, self.shell.user_ns)
        # What changed through an alias moves on as a run moves it, past the
        # variables the entry restored with its outputs (moved on already).
        moved = set((metadata.holders or {}) if metadata is not None and metadata.holders_moved else ())
        # Those the restore left at the lineage they had (`keep_held_lineage`).
        lineage = self.tracking_state.variable_lineage
        kept = {name for name in moved if lineage.get(name) == metadata.holders[name]}
        before = self.lineage_builder.edges_now(self.tracking_state, run.inputs | run.outputs)
        clear_rebound_edges(self.tracking_state, run.outputs, run.inputs, self.shell.user_ns, run.tree)
        # The restore put back the objects its run shared with other
        # variables (the entry stores them together): link them as its run
        # did, as the simulation does for a hit.
        if not is_control_body(run.code):
            recorded = own_share_edges(metadata)
            if recorded is None:
                recorded = self._records.recorded_share_edges(run.source_hash)
            if recorded:
                apply_share_record(self.tracking_state.derivation_edges, (), recorded, self.shell.user_ns)
        bumped = self.lineage_builder.replay_derivation_bumps(
            self.tracking_state, run.outputs, run.inputs, skip=moved, code=run.code, kept=kept, before=before
        )
        # The restore put the generators where the run left them; their
        # lineages follow, as the run's did, and move what holds them
        # through their edges, as the simulation's hit moves them.
        self._advance_carriers(run.source_hash, advanced, run.cache_key, run.code)
        if advanced:
            self.lineage_builder.replay_derivation_bumps(
                self.tracking_state, set(advanced), run.inputs, skip=moved | bumped, code=run.code, before=before
            )
        self.analytics_manager.record_event(
            status="HIT",
            execution_time=hit_result["total_time"],
            saved_time=hit_result["saved_time"],
            code_hash=run.cache_key,
        )
        # The restore SUCCEEDED, so the value handed back is a replay.
        self._randomness.warn_stale(run.code, run.unseeded_calls, run.allow_random)
        self._randomness.warn_stale_estimator_fit(run.code, unseeded_fits, run.allow_random)
        self._randomness.flag_inline_unseeded_fit(
            hit_result, run.code, run.tree, run.outputs, run.allow_random, is_hit=True
        )
        return hit_result

    def _keep_stored_in_place(self, run: StatementRun) -> None:
        """Store what a loop run as one unit changed in place only when it is
        stored and its outcome is all it did (`unit_outcome_trusted`); else
        it runs every time, as before, and the structure's lineage update
        names those objects by their values."""
        if not is_one_structure(run.tree):
            # A statement's other effects (a draw, the clock, a file) are
            # weighed by its own checks, as for any output it stores.
            return
        trusted = self.unit_outcome_trusted
        if not run.skip_cache and trusted is not None and trusted(run.code, run.inputs):
            return
        names = ", ".join(sorted(run.metrics["stored_in_place"]))
        if _is_while(run.tree):
            why = "a while loop is not stored with what it changes"
        else:
            why = "it reads a clock, draws a value or changes what its key does not name"
        self._unstore_in_place(run, f"In-place mutation on: {names} ({why}; statement re-executes)")

    def _refused_in_place_early(self, run: StatementRun, captured_vars: dict[str, Any]) -> bool:
        """Whether what *run* changed in place cannot be restored into, by
        what the objects are alone (`_rewrite_refusal`, `in_place.refusal`):
        then it runs every time, with the reason, and the share check of
        its outputs (`_refuse_unrestorable_outputs`) is not walked for a
        store that cannot happen. A loop growing a frame per session over a
        list of 3,000 frames walked its outputs for 0.4 s, then was refused
        here as holding too many objects."""
        statement = not is_one_structure(run.tree)
        for name in sorted(run.metrics["stored_in_place"]):
            obj = captured_vars.get(name)
            why = (self._rewrite_refusal(run, name, obj) if statement else None) or in_place.refusal(
                obj, self.shell.user_ns
            )
            if why is not None:
                self._refuse_in_place(run, name, why)
                return True
        return False

    def _left_to_structure(self, run: StatementRun) -> set[str]:
        """Of *run*'s outputs, those whose share check is left to its
        structure's, which follows it before any other code runs
        (`record_structure_share_edges`, asked of the names
        `share_candidates` gives, a superset of these): a loop run as one
        statement, refused before its own check (`_refused_in_place_early`),
        and not in a pass of a loop, whose structure's check would come only
        when that loop ends, if it does. Asked twice, the notebook was
        walked twice. A loop target linked to its iterable without a check
        (*static*) is still checked here, for every holder of its object."""
        if run.code != self.structure_share_check_follows or not is_one_structure(run.tree):
            return set()
        from cash.notebook.control_structures.share_candidates import share_candidates

        names, _static = share_candidates(run.tree.body[0], set(), self.shell.user_ns)
        return names & run.outputs

    def _restorable_in_place(
        self, run: StatementRun, captured_vars: dict[str, Any], holders: dict[str, Any] | None
    ) -> None:
        """Keep what the loop changed stored only when a hit can restore it
        into the live object (`in_place`): the object keeps its identity, so
        a weak reference or an ``id()`` key still finds it. Else it runs
        every time, with the reason. What the objects are alone was asked
        before the share check (`_refused_in_place_early`); here, what the
        holders it found share with them."""
        names = sorted(run.metrics["stored_in_place"])
        values = {**captured_vars, **(holders or {})}
        for name in names:
            obj = captured_vars.get(name)
            why = in_place.holder_refusal(name, obj, values) or in_place.memory_refusal(name, obj, values)
            if why is not None:
                self._refuse_in_place(run, name, why)
                return
        run.restored_into = set(names)

    def _refuse_in_place(self, run: StatementRun, name: str, why: str) -> None:
        """Run *run* every time for *why*, the reason *name*'s object cannot
        be restored into, warning when the notebook holds it by identity."""
        if isinstance(why, IdentityHeld):
            self._warn_identity_held(run, _pointed_into(name, why))
        self._unstore_in_place(run, f"In-place mutation on: {name} ({why}; statement re-executes)")

    @staticmethod
    def _rewrite_refusal(run: StatementRun, name: str, obj: Any) -> str | None:
        """Why the state a statement left *obj* in (*name*'s) cannot be
        written back into the object on a hit: not of a kind written into
        (`rewrite_in_place.refusal`), or the statement changed what a write
        in place cannot (a column added, an array reshaped), so no hit could
        put it back."""
        shape = run.in_place_shapes.get(name)
        if shape is None:
            return "its state before the statement ran was not taken"
        return rewrite_in_place.refusal(obj) or rewrite_in_place.shape_change(shape, obj)

    def _cheap_to_rerun(self, run: StatementRun) -> bool:
        """Whether a loop last ran in less than the cost model's compute
        floor: storing what it changes costs its run the checks and the
        write, and a hit saves next to nothing, so it runs again. A loop not
        measured yet is stored."""
        if run.force_persist:
            return False
        last = self._expected_run_time(run.code)
        return last is not None and last < self.persistence_policy().compute_floor_s

    def _unstore_in_place(self, run: StatementRun, reason: str) -> None:
        """Run the loop or statement every time, as before it stored what it
        changed."""
        names = set(run.metrics.pop("stored_in_place"))
        run.restored_into = set()
        run.est_fit = run.est_fit - names
        if is_one_structure(run.tree):
            run.in_place = run.in_place | names
            run.outputs = run.outputs - names
        # A statement's receivers stay its outputs, as on the path that never
        # tried to store them: their lineage moves on, and through their
        # edges the variables holding them (``config = {'f': features}``
        # before ``features.append(x)``) move too, so what reads those misses.
        if run.skip_cache:
            # It runs every time for another reason: named by its key, what
            # it changed would keep the lineage of the run that stored it.
            return
        run.skip_cache = True
        run.metrics["uncacheable_reasons"].append(reason)

    def _live_objects_shared(self, run: StatementRun, metadata: StatementCacheMetadata | None) -> bool:
        """Whether a hit of *run* must not restore over the objects its names
        are bound to now (`live_shared_reason`), with the miss reason set.

        Asked of the objects whose identity the run keeps: the outputs it
        changes in place (a fitted estimator among them) and the variables the
        entry stores with them. Nor is a name the upstream check's forward probe
        holds the place of (``FORWARD_PROBE_PLACEHOLDER``): no object of the
        notebook's, it is there for this very hit to replace.
        """
        held = set((metadata.holders or {}) if metadata is not None else ())
        mutated = set(run.analysis.all_mutated_vars) & run.outputs if run.analysis is not None else set()
        # What the analyses of this statement kept of its objects is cash's
        # reference, not a holder of the user's.
        forget_held_answers()
        drop_shared_walks()
        user_ns = self.shell.user_ns
        names = {name for name in run.outputs | held if user_ns.get(name) is not FORWARD_PROBE_PLACEHOLDER}
        keep = (held | mutated) & names
        if not keep:
            return False
        reason = live_shared_reason(
            names,
            keep,
            user_ns,
            cash_held=self._calls.held_call_results(),
            shell=self.shell,
        )
        if reason is None:
            return False
        self._freshness.last_miss_reason = reason
        return True

    def _not_rebuilt(self, run: StatementRun) -> None:
        """*run* is to run, and an input of it the upstream check left for its
        own cache hit to restore (`CacheRestorer` forward probe,
        ``probe_held``) still holds the value it had: the hit was refused
        after all. Run on it, its result is not what a run from the top
        gives, and stored, it would be served under the key of the restored
        value (``w -= 1`` run again alone reached -2). The input keeps the
        lineage of what it holds, nothing is stored, and the cell warns
        (``NOTEBOOK-INPUT-UNBUILT``); a name held only in place of the
        restore is unbound, and the statement raises NameError."""
        held = self.tracking_state.probe_held
        if not held:
            return
        user_ns = self.shell.user_ns
        stale = sorted(
            name
            for name, (was, _lineage, code) in held.items()
            if code == run.code and name in run.inputs and was.is_(user_ns.get(name, FORWARD_PROBE_PLACEHOLDER))
        )
        if not stale:
            return
        lineage = self.tracking_state.lineage
        for name in stale:
            _was, before, _code = held.pop(name)
            if before is None:
                lineage.discard(name)
            else:
                lineage.reset_to(name, before)
            if user_ns.get(name) is FORWARD_PROBE_PLACEHOLDER:
                user_ns.pop(name, None)
        run.skip_cache = True
        listed = ", ".join(f"'{name}'" for name in stale)
        reason = (
            f"Reads {listed}, which cash left for this statement's own cache entry to restore, "
            f"and the entry could not be used: it runs on the value in memory and is not stored"
        )
        run.metrics["uncacheable_reasons"].append(reason)
        what = (
            f"cash left {listed} for this statement's own cache entry to rebuild, and then could not use "
            f"the entry, so it ran on the value {listed} holds now, which is not the one a run from the top "
            f"gives it. Its result is not stored."
        )
        fix = "run the cells above that build " + listed + " again, then this cell."
        log_diagnostic(logger, "NOTEBOOK-INPUT-UNBUILT", what, fix)
        from cash.notebook.ipython.cell_count import running_cell_count  # the ipython package imports this one

        warn_diagnostic(
            CashWarning, "NOTEBOOK-INPUT-UNBUILT", what, fix, location=("<cash>", running_cell_count(self.shell))
        )

    def _route_calls(self, run: StatementRun) -> None:
        """Settle what executes: *run*'s code with eligible calls routed
        through the call cache."""
        code = run.code
        run.exec_code, run.exec_tree = self._calls.code_and_tree_for_execution(
            code, run.tree, run.annotation, key=run.cache_key
        )
        # `code_and_tree_for_execution` returns a NEW string, never `code`
        # itself, only when it routed an eligible call through the call cache.
        # Compiling the pre-rewrite original text after that would run a version
        # of the statement that never went through the indirection, so the
        # original text is used only when the rewrite made no change.
        if run.exec_code is not code:
            run.exec_source = None

    def _note_reference_states(
        self, run: StatementRun, known: dict[str, str] | None
    ) -> tuple[set[str], dict[str, str]]:
        """Before *run* executes: the state of each object pickled by
        reference (a logger) that its inputs, or the globals the functions it
        calls read, hold now, and those the entries that made its inputs
        recorded (`reference_states`). A lookup serves its entry only while
        each is as it was: a change through the name that finds it
        (``logging.getLogger('app').setLevel(10)``) moves no variable.
        Returns the names read, the inputs and those globals, and the state
        now of each object they hold. A digest *known* has is not taken
        again."""
        user_ns = self.shell.user_ns
        names = set(run.inputs)
        try:
            names |= called_function_globals(run.inputs, user_ns, variable_lineage=self.tracking_state.variable_lineage)
        except Exception as exc:  # noqa: BLE001 - fails closed: not read: nothing guards its entry, so none is made
            _refuse_unanalysed(run, "read the globals the functions it calls read", exc)
        held = reference_states.states(names, self.tracking_state.current_session_hashes, known) or {}
        found = dict(held)
        for key, digest in self._freshness.inherited_reference_states(self.tracking_state, run.inputs).items():
            found.setdefault(key, digest)
        run.reference_states = found or None
        return names, held

    def _note_looked_up(self, run: StatementRun, looked_up: dict[str, str]) -> None:
        """*run* found the objects of *looked_up* (`lookups_seen`) by a
        lookup as it ran, each with the state it had then: its entry is
        served only while each has it again, as for one an input holds. One
        it changed is not stored, as a hit would not change it again."""
        found = dict(run.reference_states or {})
        for key, digest in looked_up.items():
            found.setdefault(key, digest)
        run.reference_states = found
        if run.skip_cache:
            return
        changed = reference_states.moved(looked_up)
        if changed:
            run.skip_cache = True
            run.metrics["uncacheable_reasons"].append(f"it changed {', '.join(changed)}, which is pickled by reference")

    @contextmanager
    def _executing(self, run: StatementRun) -> Generator[CodeRunner, None, None]:
        """Run *run*'s code under output capture and cash's observers.

        Yields the :class:`CodeRunner`; the caller runs it (``run()``, or
        ``await run_async()``) inside the ``with`` block. Around it this
        captures stdout/stderr/display, observes file reads and writes and the
        global RNG streams, and records all of it on ``runner.execution``. An
        exception from the user's code becomes the execution's error result
        rather than propagating.

        A statement that may have written a file drops the freshness answers
        kept for the cell (``_forget_file_answers_if_it_wrote``).
        """
        logger.debug("%s Executing (cache miss)", _LOG_CACHE_DEBUG)
        code = run.exec_code
        source = run.exec_source if run.exec_source is not None else code
        # A tree parsed from the unparsed text has line numbers that do not
        # match the original source, so the runner re-parses that instead.
        tree = run.exec_tree if run.exec_source is None else None
        handed = run.loop_iterable is not NO_LOOP_ITERABLE
        if handed:
            source, tree = over_the_handed_iterable(source)
        memo = None
        if run.tree is not None and not handed:
            # Matched on the statement as written; it then runs as written,
            # with the kept value in place, not through the call cache.
            memo = self._memo.substitute(
                run.tree, self.tracking_state.variable_lineage, self.shell.user_ns, self._memo_key
            )
            if memo is not None:
                tree = memo[0]
                source = ast.unparse(tree)
                run.memo_used = True
        run.handed_iterable = handed
        run.class_state_before = self._class_states_around(run)
        run.classes_before = _classes_it_redefines(run.tree, self.shell.user_ns)
        if not is_one_structure(run.tree):
            # A loop's own objects are `in_place`'s (``stored_in_place``).
            run.bound_anew_before = in_place.objects_bound_anew(run.tree, self.shell.user_ns)
        runner = CodeRunner(code, source, tree, run.is_last, self.shell.user_ns)
        execution = runner.execution
        marks = self._calls.cash_time_marks()
        # Only the statement's own run is timed. Setting up the observation
        # around it is cash's cost, not the statement's, and the first setup
        # in a process installs the reader patches: counted, a trivial first
        # statement would look worth storing.
        wall_time = 0.0
        if run.annotation is not None and run.annotation.no_cache:
            self._randomness.resume_live_stream(run.code)
        self._randomness.before_compute(run.code)
        # Snapshot the global RNG streams around execution so a before/after
        # diff catches a draw that static analysis and object-introspection
        # both miss -- one hidden inside a called function.
        pre_rng = self._randomness.begin_statement()
        # Where each generator among the inputs stands, to see which ones the
        # statement draws from (`carrier_advances`). Not for a loop or branch
        # body: the structure is one statement to the simulation, as for
        # in-place mutations (`MutationRouting._classify`).
        candidates = (
            set()
            if is_control_body(run.code)
            else carrier_candidates(run.inputs, self.shell.user_ns, self.tracking_state.variable_lineage)
        )
        positions = carrier_positions(candidates, self.shell.user_ns) if candidates else {}
        # And those it reaches deeper, which no variable's lineage follows
        # (`hidden_generators`): a run that moves one is not stored.
        hidden = (
            {}
            if run.skip_cache or not candidates
            else hidden_generators.positions(
                {name: self.shell.user_ns[name] for name in candidates if name in self.shell.user_ns},
                (obj for obj, _ in positions.values()),
            )
        )
        # What the globals of the local modules it reaches hold, to see one
        # it sets state on that its text does not say (`note_module_state`).
        try:
            held = module_globals(run.code, self.shell.user_ns)
        except Exception as exc:  # noqa: BLE001 - fails closed: not watched: what it sets on a module is not seen
            _refuse_unanalysed(run, "watch the modules it reaches", exc)
            held = {}
        # pyplot's figures, to see a statement change them through a name
        # cash does not know (`pyplot_state`). Not read for one that already
        # runs every time.
        figures_before = None if run.skip_cache else pyplot_state()
        lineage = self.tracking_state.variable_lineage
        run.entry_lineages = {name: lineage[name] for name in run.inputs if name in lineage}
        # The objects pickled by reference it reads, as they are now: what
        # the run changes of them is seen (`reference_states`), by the
        # statement and by each call in it the call cache keeps. Those it
        # finds by a lookup as it runs are seen as found (`lookups_seen`);
        # where they cannot be, every one known in the process is read.
        known = None if lookups_seen.available() else reference_states.known_states()
        read_names, held_references = self._note_reference_states(run, known)
        references_before = known if known is not None else held_references
        # The functions of the user's it may call, from a library's code too
        # (a callback): what they find by a lookup is seen (`lookups_seen`).
        user_ns = self.shell.user_ns
        called = [user_ns[name] for name in read_names if type(user_ns.get(name)) is types.FunctionType]
        unordered = sparse_order.unordered_sparse(run.inputs, self.shell.user_ns)
        unloaded = unloaded_body_imports(run.cache_key)
        env_reads: set[str] = set()
        helper_memos.new_statement()
        # One refused only for drawing too: what it does to a memo decides
        # whether the plot run holding it may be skipped (`plot_outputs`).
        watch_memos = not run.skip_cache or self._keeps_plot_displays(run)
        memos_before = helper_memos.watched(self.shell.user_ns) if watch_memos else None
        memos_cleared: helper_memos.Clears | None = None
        finalizers_before = finalizers_made()
        registries_before = process_registries.snapshot()
        try:
            with (
                self.watching_reads(run.code),
                make_capture_ctx(
                    run.stream_output,
                    run.skip_cache and run.stream_output and not self._keeps_plot_displays(run),
                    run.keep_displays,
                ) as captured,
            ):
                execution.captured = captured
                # Hashed as read, as the decorator does: a file replaced while
                # the statement runs is then caught at store time
                # (`StatementStore.save`), and the snapshot reuses the digest.
                with (
                    observe_writes() as written_paths,
                    FileAccessTracker(self.shell.user_ns, hash_on_read=not run.skip_cache) as file_tracker,
                    helper_memos.watching_clears(memos_before) as memos_cleared,
                    reference_states.running(references_before, run.reference_states),
                    lookups_seen.watching(called, user_ns, self._noting_budget(run)) as looked_up,
                ):
                    user_ns = self.shell.user_ns
                    shadowed = user_ns.get(LOOP_ITERABLE_NAME, NO_LOOP_ITERABLE) if handed else None
                    if handed:
                        user_ns[LOOP_ITERABLE_NAME] = run.loop_iterable
                    if memo is not None:
                        user_ns.update(memo[1])
                    stop_sharing_answers()
                    close_walk_share()
                    start_time = _perf_counter()
                    env_scope = recording_env_reads()
                    env_reads = env_scope.__enter__()
                    try:
                        yield runner
                    finally:
                        env_scope.__exit__(None, None, None)
                        wall_time = max(0.0, _perf_counter() - start_time - run.record_time - execution.watch_setup)
                        if memo is not None:
                            # Bound only while it ran; what the value cost
                            # to compute is what the statement is worth.
                            for name in memo[1]:
                                user_ns.pop(name, None)
                            wall_time += memo[2]
                        new_analysis_round()
                        if handed:
                            # Gone before the outputs are captured, and the
                            # value no longer held once the loop is done.
                            run.loop_iterable = NO_LOOP_ITERABLE
                            if shadowed is NO_LOOP_ITERABLE:
                                user_ns.pop(LOOP_ITERABLE_NAME, None)
                            else:
                                user_ns[LOOP_ITERABLE_NAME] = shadowed
                execution.accessed_files = file_tracker.get_accessed_files() | run.header_files
                execution.written_paths = frozenset(written_paths)
                execution.appended_paths = frozenset(written_paths.appended)
                execution.unseen_writer = written_paths.unseen
                execution.observed_effect = written_paths.effect
                execution.children_running = children_left_running(written_paths)
                execution.waived_paths = written_paths.waived
                execution.file_tracker = file_tracker
                execution.accessed_remote = file_tracker.get_accessed_remote_urls() | run.header_remote.keys()
                # The header was read first: its token is the one from before.
                execution.remote_as_read = {
                    **file_tracker.remote_as_read,
                    **{url: token for url, token in run.header_remote.items() if token is not None},
                }
                execution.probes = probe_answers(file_tracker)
                # The keyed form (`run.code`), not what ran: a call routed
                # through the call cache rewrites the text, and the key and
                # the simulation look the observation up by the statement's
                # own text.
                self._randomness.observe_statement(pre_rng, run.code)
                execution.rng_moved = self._randomness.moved_streams
                execution.rng_reseeded = self._randomness.reseeded_streams
                execution.rng_seeded_first = self._randomness.seeded_first
                execution.result = ExecutionResult(success=True)
        except Exception as e:  # noqa: BLE001 - fails closed: broad fallback wrapping arbitrary user code
            execution.result = error_result(e)
        except BaseException as e:
            # An interrupt leaves the statement here, past the step that
            # shows what it printed, which plain has shown by the time the
            # KeyboardInterrupt's traceback comes.
            unshown_output(e, execution.captured, run.silent, run.stream_output)
            raise
        self._refuse_if_it_drew(run, execution)
        self._refuse_entropy_seed(run, execution)
        self._refuse_unseen_writes(run, execution, memos_before, memos_cleared)
        if not run.skip_cache and execution.result.success:
            left = finalizer_left(finalizers_before)
            if left is not None:
                run.skip_cache = True
                run.metrics["uncacheable_reasons"].append(LEFT_FINALIZER_REASON.format(fn=left))
        self._refuse_process_registries(run, execution, registries_before)
        if (
            figures_before is not None
            and not run.skip_cache
            and execution.result.success
            and pyplot_state() != figures_before
        ):
            run.skip_cache = True
            run.metrics["uncacheable_reasons"].append(CHANGED_PYPLOT_REASON)
        if looked_up:
            # What its calls found by a lookup (``getLogger('app')``), as
            # found: read as an input's objects are, and changed by it when
            # not so now.
            self._note_looked_up(run, looked_up)
        if references_before and not run.skip_cache:
            changed_references = reference_states.moved(references_before)
            if changed_references:
                # A hit could not change it again: a pickle of it holds its
                # name, and loading it finds it as it is.
                run.skip_cache = True
                run.metrics["uncacheable_reasons"].append(
                    f"it changed {', '.join(changed_references)}, which is pickled by reference"
                )
        if memos_before is not None and run.skip_cache and execution.result.success:
            self._note_plot_memos(run, memos_before, memos_cleared)
        if env_reads:
            # What the environment variables installed code read held: a
            # lookup checks them again (`env_reads`).
            run.env_reads = environment_digests(env_reads)
        if not run.skip_cache and execution.result.success:
            # What the helper memos it called held: a lookup checks them
            # again. One it made compute is changed, as a list appended to.
            user_ns = self.shell.user_ns
            memos, changes = self._memos_used(run, memos_before, memos_cleared)
            if isinstance(memos, tuple):
                # What it returns can differ run to run with the memo's
                # state, which no key holds: its outputs are keyed by value.
                run.skip_cache = True
                run.value_varies = True
                run.metrics["uncacheable_reasons"].append(memos[1])
                if memos[2]:
                    self._warn_memo_unread(run, memos[2])
            else:
                run.helper_memos = memos
                run.memo_misses_before = helper_memos.misses_before(memos_before)
                run.memo_changes = changes or None
        if not run.skip_cache and execution.written_paths and execution.result.success:
            wrote = self._kept_writes_reason(run, execution)
            if wrote:
                run.skip_cache = True
                run.metrics["uncacheable_reasons"].append(wrote)
        if (
            not run.skip_cache
            and execution.observed_effect is not None
            and execution.result.success
            and not attribute_or(run.annotation, "assume_safe", False)
        ):
            # ``session.request("POST", url)``, a helper's ``sp.run(cmd)``,
            # ``urlopen(req)`` with a request built in a cell above: nothing
            # in the statement's text names the effect, and it was seen.
            run.skip_cache = True
            label, what = execution.observed_effect
            run.metrics["uncacheable_reasons"].append(OBSERVED_EFFECT_REASON.format(what=what, label=label))
        if not run.skip_cache and execution.result.success and not attribute_or(run.annotation, "assume_safe", False):
            workers = self._workers_reason(run)
            if workers:
                run.skip_cache = True
                run.metrics["uncacheable_reasons"].append(workers)
        if execution.result.success:
            self._left_work_running(run, execution)
        unseen = unseen_native_reads(execution.file_tracker)
        if unseen is not None:
            reason = (
                f"{unseen}, opening the file in compiled code, which cash cannot see on this platform "
                "(the native file hook is off), so the statement is not stored and runs every time"
            )
            warn_diagnostic(
                CashCacheIneffectiveWarning,
                "KEY-NATIVE-READ-UNSEEN",
                f"{reason}.",
                "nothing, for a right result. To cache the work, move the read into a function "
                "cached with @cash.cache(file_depends_on=<the file>).",
            )
            if not run.skip_cache:
                run.skip_cache = True
                run.metrics["uncacheable_reasons"].append(reason)
        unrecorded = unrecorded_reads(execution.file_tracker)
        if unrecorded is not None:
            reason = f"cash failed to record {unrecorded}, so the statement is not stored and runs every time"
            warn_diagnostic(
                CashCacheIneffectiveWarning,
                "KEY-READ-UNRECORDED",
                f"{reason}.",
                "nothing to change in your code; please report the error so cash can record that read.",
            )
            if not run.skip_cache:
                run.skip_cache = True
                run.metrics["uncacheable_reasons"].append(reason)
        if positions:
            run.carriers_advanced = moved_carrier_names(positions, self.shell.user_ns)
        # An iterator or stream it read from moved as a generator does: a
        # cell re-run on its own then finds it past where the cells above
        # leave it, and has it rebuilt, as a restart and Run All would.
        streams = drawn_stream_inputs(run.tree, run.inputs, run.outputs, self.shell.user_ns)
        if streams:
            streams = with_other_names(streams, self.shell.user_ns, self.tracking_state.variable_lineage)
            streams = without_read_handles(streams, self.shell.user_ns)
        if streams:
            run.carriers_advanced = frozenset(run.carriers_advanced or ()) | frozenset(streams)
        if hidden and not run.skip_cache and execution.result is not None and execution.result.success:
            drawn = hidden_generators.moved(hidden)
            if drawn:
                run.skip_cache = True
                run.metrics["uncacheable_reasons"].append(
                    f"it drew from a generator its key does not hold ({drawn[0]})"
                )
        if unordered:
            run.sparse_ordered = sparse_order.were_put_in_order(unordered, self.shell.user_ns) or None
        if unloaded:
            run.body_imported = imported_since(unloaded)
        registering = process_registries.registering_imports(registries_before)
        if registering:
            run.body_imported = list(dict.fromkeys([*(run.body_imported or ()), *registering]))
        if held:
            run.rebound_modules = rebound_modules(held)
            del held
        elif execution.result is not None and execution.result.success:
            # An import whose module's top level sets state on another local
            # module (``import plugin`` doing ``@mylib.register``): seen once
            # it ran and the module is loaded.
            try:
                run.rebound_modules = run.rebound_modules | import_state_writes(run.code, self.shell.user_ns)
            except Exception as exc:  # noqa: BLE001 - fails closed: not read: an entry would not bring that state back
                _refuse_unanalysed(run, "read what its imports set on other modules", exc)
        with self._after_it_ran(run):
            self._forget_file_answers_if_it_wrote(code, execution)
        execution.wall_time = wall_time
        price = self._calls.price(execution.wall_time, marks)
        execution.cost, execution.store_cost, execution.tax, execution.routing = price
        execution.cached_call_reads = self._calls.files_read_in_cached_calls(marks)
        self._refuse_if_a_call_changed_a_default(run, marks)

    def _refuse_if_a_call_changed_a_default(self, run: StatementRun, marks: Any) -> None:
        """Not stored when a call it routed changed a default of a function
        (``def g(x, L=[])`` called by ``f``): the call was refused for it
        (STORE-DEFAULT-CHANGED), and a hit of the statement would leave the
        default as it was all the same."""
        changed = self._calls.defaults_changed_in_calls(marks)
        if not changed:
            return
        function, param = changed[0]
        run.skip_cache = True
        run.metrics["uncacheable_reasons"].append(
            f"{function} changes its default {param!r} on each call, and a stored result would not change it"
        )

    def _left_work_running(self, run: StatementRun, execution: StatementExecution) -> None:
        """Not stored when *run* left work running in a thread, or read a
        variable such work can change (`thread_reach`), as the decorator
        refuses a call that does (STORE-WORK-RUNNING)."""
        tracker = execution.file_tracker
        user_ns = self.shell.user_ns
        # ``# @cash:assume-safe`` on the statement: the user's word that the
        # work writes nothing the cells after it read, so they are served.
        waived = attribute_or(run.annotation, "assume_safe", False)
        if execution.children_running:
            if not waived:
                for child in execution.children_running:
                    self._thread_reach.left_running(functools.partial(child_works, child), _process_label(child))
            if not run.skip_cache:
                run.skip_cache = True
                run.metrics["uncacheable_reasons"].append(
                    "it left a process it started running when it returned: what that process writes "
                    "from then on is in no key, so the statement runs every time"
                )
        if tracker is not None and tracker.work_outlived_block:
            self._thread_reach.note(tracker.work_functions, user_ns)
            if not waived:
                self._thread_reach.left_running(lambda: tracker.work_running, _work_label(tracker.work_functions))
            if not run.skip_cache:
                run.skip_cache = True
                run.metrics["uncacheable_reasons"].append(
                    "it left work running in a thread when it returned: what that work reads or changes "
                    "from then on is in no key, so the statement runs every time"
                )
            return
        if not run.skip_cache:
            try:
                names = carrier_candidates(run.inputs or (), user_ns, self.tracking_state.variable_lineage)
            except Exception:  # noqa: BLE001 - fails open: the inputs alone, then: a carrier beyond them is not checked
                names = set(run.inputs or ())
            reached = self._thread_reach.reached(names)
            if reached:
                run.skip_cache = True
                shown = ", ".join(f"'{name}' (by {fn})" for name, fn in reached[:3])
                run.metrics["uncacheable_reasons"].append(
                    f"it reads {shown}, which work left running in a thread can change outside cash's view, "
                    "so the statement runs every time"
                )
        self._thread_reach.rebound(run.outputs or ())

    def _warn_work_running(self, running: str) -> None:
        """NOTEBOOK-WORK-RUNNING, once for each piece of work: cells run
        rather than be served while it runs."""
        if running in self._work_running_warned:
            return
        self._work_running_warned.add(running)
        what = (
            f"{running}, which a statement started and left running, has not finished, so cash runs "
            "every statement rather than serve it from the cache until it ends: what it writes could "
            "land while they run (a time.sleep waiting for it would not wait). Cells run as they would "
            "without cash."
        )
        fix = (
            "join it (t.join(), p.wait()) in the cell that needs what it does; if it writes nothing a "
            "cell reads (a server, a monitor), put '# @cash:assume-safe' on the line in the cell that "
            "starts it (the call, if it starts in a function), and cash serves cells while it runs."
        )
        log_diagnostic(logger, "NOTEBOOK-WORK-RUNNING", what, fix)
        warn_diagnostic(CashWarning, "NOTEBOOK-WORK-RUNNING", what, fix)

    def _workers_reason(self, run: StatementRun) -> str | None:
        """Why *run* may not be stored when it starts worker processes or
        threads, itself or in a function of the user's it calls, or None.

        The write observer sees the statement's own process and context: a
        file a worker wrote (``ProcessPoolExecutor``, ``multiprocessing.Pool``,
        ``joblib.Parallel``, ``ThreadPool``, ``threading.Thread``) was not
        seen, the statement was stored, and the next Run All skipped every
        write. Whether the work writes cannot be told, so the statement runs
        every time (``# @cash:assume-safe`` caches it anyway)."""
        try:
            started = statement_starting_workers(run.code, self.shell.user_ns, run.tree)
        except Exception as exc:  # noqa: BLE001 - fails closed: not told: taken to start them
            return analysis_failed("tell whether it starts worker processes or threads", exc)
        if not started:
            return None
        return (
            f"Starts worker processes or threads ({started}): a file they write is not seen, "
            "and a cache hit would skip it, so the statement runs every time "
            "(# @cash:assume-safe caches it anyway)"
        )

    def _kept_writes_reason(self, run: StatementRun, execution: StatementExecution) -> str | None:
        """Why *run* may not be stored when it was seen writing a file of the
        user's that is still there, or None.

        Cash's static writer check reads the calls it knows
        (``df.to_csv``, ``open(p, 'w')``); ``np.savetxt``, ``joblib.dump``,
        ``gzip.open(p, 'wt')`` and ``os.open`` in a helper are none of
        those. Stored, the next Run All restored the value without the
        write: the folder cleared at the top stayed empty, and a staging file
        written twice was read with its later content. A file written and
        removed again within the statement is no effect a hit skips.
        ``# @cash:assume-safe`` on the statement, or a waiver on the write's
        way in a function it calls (`WrittenPaths.waived`), keeps it
        cacheable; a waiver on another line does not."""
        backend = self.cash_instance.backend if self.cash_instance else None
        written = kept_writes(
            execution.written_paths,
            attribute_or(backend, "local_dir", None),
            execution.appended_paths,
            execution.waived_paths,
            lstats=execution.written_lstats,
        )
        if not written:
            return None
        if attribute_or(run.annotation, "assume_safe", False):
            return None
        more = f" and {len(written) - 1} more" if len(written) > 1 else ""
        return (
            f"Wrote {written[0]}{more} as it ran: a cache hit would skip the write, "
            "so the statement runs every time (# @cash:assume-safe caches it anyway)"
        )

    @contextmanager
    def watching_reads(self, code: str) -> Generator[None, None, None]:
        """Around running *code*: what it changes of the environment and the
        module data statements were keyed on, itself or in a function it
        calls, is the notebook's own (`recorded_reads`)."""
        reads = self.tracking_state.reads
        try:
            before = snapshot(reads.watched, code, self.shell.user_ns)
        except Exception:  # noqa: BLE001 - fails closed
            # Fails safe: a value no write is noted for is taken as changed
            # from outside the notebook, and the keys that read it move
            # (`recorded_reads.choose`).
            _log_once("could not watch the reads %r may change", code)
            before = {}
        try:
            yield
        finally:
            if before:
                try:
                    note_writes(before, code, reads)
                except Exception:  # noqa: BLE001 - fails closed: fails safe, as above
                    _log_once("could not note what %r changed", code)

    def _finish(self, run: StatementRun, execution: StatementExecution) -> ProcessResult:
        """Record what the executed statement did, and store it."""
        metrics = run.metrics
        decorator_calls: list = []
        try:
            cash_instance = self.get_cash_instance()
            if cash_instance is not None:
                decorator_calls = cash_instance.drain_decorator_calls()
        except (AttributeError, TypeError, RuntimeError):
            logger.debug("%s Failed to drain decorator call log", _LOG_PROCESSOR)
        decorator_calls.extend(self._calls.drain_call_unit_events())
        self._calls.learn_call_wrapping(run.code, execution.wall_time, decorator_calls)

        captured = execution.captured
        metrics["stdout"] = captured.stdout
        metrics["stderr"] = captured.stderr
        # IPython rich-display capture (RichOutput objects). Distinct from
        # ``metadata['outputs']`` and ``evaluated_vars`` (which hold variable
        # NAMES from AST analysis), so they never mix in badge fields.
        metrics["rich_outputs"] = captured.outputs
        if execution.echo:
            metrics[ECHO_FIELD] = execution.echo[0]
        if decorator_calls:
            metrics["decorator_calls"] = decorator_calls

        display_execution_output(captured, run.silent, run.stream_output, metrics)
        metrics["execution_time"] = execution.wall_time
        metrics["compute_cost"] = execution.cost
        metrics["routing_time"] = execution.routing
        metrics["cash_tax"] = execution.tax

        result = execution.result
        if not result.success:
            # A draw before the error still moved the generator.
            if run.carriers_advanced:
                self._advance_carriers(run.source_hash, run.carriers_advanced, run.cache_key, run.code)
            self._forget_ipython_bindings(run)
            metrics["status"] = CacheStatus.ERROR
            metrics["error"] = result.error
            metrics["total_time"] = _perf_counter() - run.process_start
            self._handle_execution_error(result, run.silent)
            return metrics

        user_ns = self.shell.user_ns
        if any(
            instance_of(user_ns.get(name), (types.FunctionType, type, types.ModuleType)) for name in run.outputs or ()
        ):
            # A function bound anew (``def leaf``) may be one a function two
            # calls up reaches: the hand-off answers kept by the direct
            # callees' text do not see it.
            forget_handoffs()
        self._randomness.flag_inline_unseeded_fit(
            metrics, run.code, run.tree, run.outputs, run.allow_random, is_hit=False, skip_cache=run.skip_cache
        )
        self._randomness.flag_observed_hidden_draw(
            metrics, run.code, run.outputs, skip_cache=run.skip_cache, allow_random=run.allow_random
        )
        metrics["status"] = CacheStatus.COMPUTED
        metrics["evaluated_vars"] = list(run.outputs) if run.outputs else []
        # For the cell: whether a plot run holding it may be skipped (`plot_outputs`).
        metrics[PLOT_FACTS] = statement_plot_facts(
            run,
            execution,
            drew=self._randomness.observed_draw,
            seeded_first=self._randomness.seeded_first,
            unplaced=bool(
                set(self._randomness.observed_draw)
                & (self.tracking_state.rng_unplaced - set(self._randomness.seeded_first))
            ),
        )
        # Input names, so provenance and badge tooltips can rebuild the
        # dependency graph. The no-name inputs the AST sometimes emits are dropped.
        metrics["inputs"] = [v for v in (run.inputs or []) if isinstance(v, str)]
        # Attribute the miss for the badge's row-detail drawer when it is cheap:
        # ``CacheFreshnessChecker`` sets ``last_miss_reason`` for TTL / file
        # invalidations. Never a backend-wide scan for the empty-key path.
        if not run.skip_cache and self._freshness.last_miss_reason:
            metrics["miss_reason"] = self._freshness.last_miss_reason
        elif not run.skip_cache and not self._evicted.attribute(
            metrics, self.cash_instance.backend, run.cache_key, run.code, execution.cost
        ):
            if run.pass_slot is not None:
                # In a loop's pass: the record by output name and a version
                # stored for the statement both belong to whichever pass ran
                # last; only the same pass's record says what moved.
                reason = pass_input_change_reason(
                    run.pass_lineages_before, self.tracking_state.variable_lineage, run.inputs, run.outputs
                )
            else:
                reason = input_change_reason(self.tracking_state, run.inputs, run.outputs)
            if reason is None:
                reason = random_state_change_reason(self.tracking_state, run.code)
            if reason is None:
                # This very key ran before and left no entry on disk: that is
                # why, whatever a version stored since by another cell of the
                # same text was built from (``voting_clf.fit(X_train,
                # y_train)`` in c10, kept in memory only, and in c47 on MNIST).
                reason = self._unstored.reason(run.cache_key)
            if reason is None and (run.pass_slot is None or has_marker(run.code)):
                # A statement of a pass carries the pass in its text, and so
                # in its versions' slot; a loop run as one unit in a pass does not.
                reason = stored_input_change_reason(
                    self.cash_instance.backend,
                    run.cache_key,
                    run.source_hash,
                    run.inputs or (),
                    run.outputs or (),
                    self.tracking_state.variable_lineage,
                )
            if reason is None:
                reason = self._unstored.reason(run.cache_key, version_slot(run.source_hash, run.outputs))
            if reason is None:
                # Against its last run in this session.
                reason = self._last_run_reason(run)
            if reason is not None:
                metrics["miss_reason"] = reason

        self._post_execute(run, execution)
        if execution.echo and run.cache_key and not run.skip_cache and not run.outputs:
            if (
                not execution.accessed_files
                and not execution.accessed_remote
                and not self._randomness.observed_draw
                # What it printed or warned would be lost where it is reused.
                and not execution.printed
            ):
                self._memo.keep(
                    run.tree,
                    execution.echo[0],
                    execution.wall_time,
                    self.tracking_state.variable_lineage,
                    self.shell.user_ns,
                    self._memo_key,
                    computed_under=run.cache_key,
                    reads_a_stream=lambda: self._reads_a_stream(run),
                )
        self._forget_ipython_bindings(run)
        if run.magic_reads is not None:
            self.note_magic_changes(run.code, run.magic_snapshots)
            self.tracking_state.magic_file_reads[run.code] = (
                frozenset(execution.accessed_files or ()),
                frozenset(execution.accessed_remote or ()),
                dict(execution.probes or {}),
            )
            self.record_magic(run.code, run.tree.body[0], run.magic_reads)
        return metrics

    def _last_run_reason(self, run: StatementRun) -> str | None:
        """Why *run* missed, against its last run in this session
        (`LastRuns.reason`): one metadata read, of its own key, at most.
        In a loop's pass, its last run in that same pass (`pass_slot`): the
        pass before binds the loop's variables to other values."""
        backend = self.cash_instance.backend

        def has_entry(key: str) -> bool | None:
            try:
                return backend.peek_metadata(key) is not None
            except Exception:  # fails closed: a miss reason is a diagnostic
                logger.debug("Could not look for the entry of %s", key, exc_info=True)
                return None

        return self._last_runs.reason(
            run.pass_slot or run.code,
            run.cache_key,
            self.tracking_state.statement_entry_lineages.get(run.code),
            has_entry,
            parts=run.key_parts,
        )

    def _note_last_run(self, run: StatementRun, storage: Iterable[str]) -> None:
        """Note what *run*, which ran, left to serve a later run from
        (`LastRuns`)."""
        storage = tuple(storage)
        unkept = None
        if run.skip_cache:
            reasons = run.metrics.get("uncacheable_reasons") or ()
            unkept = str(reasons[0]) if reasons else run.unkept_why or run.metrics.get("miss_reason")
            unkept = unkept or "it was not stored, and cash recorded no reason"
        elif run.metrics.get("skipped_reason"):
            unkept = str(run.metrics["skipped_reason"])
        elif run.unkept_why:
            # Too quick to store: a metadata-only entry may be there.
            unkept = run.unkept_why
        elif not storage:
            unkept = "it was not stored, and cash recorded no reason"
        self._last_runs.note(
            run.pass_slot or run.code,
            run.cache_key,
            self.tracking_state.statement_entry_lineages.get(run.code),
            unkept,
            memory_only=storage == ("RAM",),
            parts=run.key_parts,
        )

    def _forget_ipython_bindings(self, run: StatementRun) -> None:
        """Forget how every name a magic or shell command bound was computed
        (:meth:`forget_rebound`), its assignment targets among them."""
        if run.ipython_bindings is None:
            return
        self.forget_rebound(run.ipython_bindings)
        for name in run.outputs:
            self.forget_variable(name)

    def _is_module(self, name: str) -> bool:
        return issubclass(type(self.shell.user_ns.get(name)), types.ModuleType)

    def magic_reads(self, node: ast.stmt) -> dict[str, str | None]:
        """The lineage of each name the magic statement *node* reads, now
        (``magic_effects``): taken before it runs, for :meth:`record_magic`."""
        _, read = magic_effects(node, self._is_module)
        lineage = self.tracking_state.variable_lineage
        return {name: lineage.get(name) for name in read}

    def magic_cell_snapshots(self, raw_cell: str) -> dict[str, dict[str, str | None]]:
        """:meth:`MutationClassifier.magic_snapshots` for every statement of
        *raw_cell*, a cell of magics only that IPython runs on its own, by
        statement, before it runs; for :meth:`record_magic_cell`."""
        cell = simulation_cell(raw_cell)
        if cell is None:
            return {}
        source, tree = cell
        snapshots: dict[str, dict[str, str | None]] = {}
        for node in tree.body:
            if is_magic_statement(node):
                code = statement_code(node, source)
                taken = self._mutations.magic_snapshots(node, code)
                if taken is not None:
                    snapshots[code] = taken
        return snapshots

    def note_magic_changes(self, code: str, snapshots: dict[str, str | None] | None) -> None:
        """Record what the magic statement *code* changed through a call's
        argument (``MutationClassifier.note_magic_changes``), across restarts too."""
        changed = self._mutations.note_magic_changes(code, snapshots)
        if changed is not None:
            self._records.persist_mutation_verdict(statement_source_hash(code), changed)

    def record_magic_cell(
        self,
        raw_cell: str,
        lineage_before: Mapping[str, str],
        snapshots: Mapping[str, dict[str, str | None]] | None = None,
    ) -> None:
        """:meth:`record_magic` for every statement of *raw_cell*, a cell of
        magics only that IPython ran on its own, in order, from the lineages
        before it ran (*lineage_before*) and the fingerprints taken before it
        ran (*snapshots*, :meth:`magic_cell_snapshots`)."""
        cell = simulation_cell(raw_cell)
        if cell is None:
            return
        source, tree = cell
        if not all(is_magic_statement(node) for node in tree.body):
            return
        running: dict[str, str | None] = dict(lineage_before)
        for node in tree.body:
            _, read = magic_effects(node, self._is_module)
            code = statement_code(node, source)
            self.tracking_state.magic_file_reads.pop(code, None)  # IPython ran it untracked
            self.note_magic_changes(code, (snapshots or {}).get(code))
            running.update(self.record_magic(code, node, {n: running.get(n) for n in read}))

    def record_magic(self, code: str, node: ast.stmt, reads: Mapping[str, str | None]) -> dict[str, str]:
        """Give each name the magic statement *node* (*code*) bound or changed
        the lineage of a magic's output (``magic_output_lineage``), from the
        lineages it read (*reads*, :meth:`magic_reads`) and its value now;
        returns them.

        After :meth:`forget_rebound`: the names the magic is not known to bind
        (``%run``) stay without one.
        """
        ns = self.shell.user_ns
        changed, read = magic_effects(node, self._is_module)
        # And what it was seen changing through a call's argument
        # (`%time train(model)`), as the simulation reads it back.
        changed |= {n for n in self._mutations.magic_changed_arguments(code) if n in read and not self._is_module(n)}
        rerun = is_rerun_magic(node)
        base = magic_base(code, reads, magic_files(self.tracking_state, code))
        digests: dict[str, str] = {}
        for name in sorted(changed):
            if name not in ns:
                continue
            digests[name] = no_cache_value_digest(ns[name])
            lineage = magic_output_lineage(base, digests[name])
            if not rerun:
                self.tracking_state.magic_lineages.add(lineage)
            self.tracking_state.lineage.record(name, lineage, value=ns[name])
            # The files it read are in its lineage: as the name's own files,
            # they would key the statement that bound it before (``p =
            # load()``) on them, and a change rebuild ``p`` from it.
            self.tracking_state.executed_file_deps.pop(name, None)
        if digests:
            self.tracking_state.magic_values[base] = digests
            self.tracking_state.magic_generation += 1
        for var, lineage in magic_rng_advances(node, code, self.tracking_state.variable_lineage).items():
            self.tracking_state.lineage.record(var, lineage)
        return {name: magic_output_lineage(base, digest) for name, digest in digests.items()}

    @contextmanager
    def running_as_written(self) -> Generator[None, None, None]:
        """Around a cell IPython runs as written, cash watching none of its
        statements (the upstream check stepped aside: ``RunInstead``).

        Such a cell changes values in place without moving their lineage or
        the tag beside the object, so the lineage keyed what the value held
        before: ``m.data[3]['v'] = 1000; m.total(2)`` served a ``@cash.cache``
        method the result for ``m`` as it was, and a statement below reading
        ``m`` its entry from before. While the cell runs, a cached function
        keys a value by its content, not its tag (`tags_untrusted`). After
        it, a name it bound again is forgotten (:meth:`forget_rebound`), and
        so is one whose value it changed in place, by its fingerprint before
        and after (``mutation_fingerprint``; one that cannot be taken counts
        as changed): a statement reading it then keys it by what it holds.

        The fingerprint a value had after the last such cell is its
        fingerprint before this one while it is the same object under the
        same lineage: forty cells in a row that each read a 2-million-row
        frame (``NOTEBOOK-FORWARD-READ``) fingerprinted every variable twice
        per cell, 13-16 s a cell where plain Python took 0.03 s. A change
        made between the two cells shows as a change made by this one, so
        the value is forgotten: what costs a re-run, never a stale value.
        """
        ns = self.shell.user_ns
        before = self.bindings()
        lineage_before = dict(self.tracking_state.variable_lineage)
        last = self._as_written_prints
        prints: dict[str, tuple[int, str | None]] = {}
        for name, lineage in lineage_before.items():
            if name in ns and not _changed_by_rebinding_only(ns[name]):
                identity = id(ns[name])
                kept = last.get(name)
                if kept is not None and kept[0] == identity and kept[1] == lineage:
                    prints[name] = (identity, kept[2])
                else:
                    prints[name] = (identity, _fingerprint(ns[name]))
        last.clear()
        try:
            with tags_untrusted():
                yield
        finally:
            self.forget_rebound(before, lineage_before)
            lineage_after = self.tracking_state.variable_lineage
            for name, (identity, print_before) in prints.items():
                if name not in ns or id(ns[name]) != identity:
                    continue  # rebound: forgotten above
                value = ns[name]
                print_after = None if print_before is None else _fingerprint(value)
                if print_after is None or print_after != print_before:
                    self.forget_variable(name)
                    clear_tags(value)
                elif lineage_after.get(name) == lineage_before[name]:
                    last[name] = (identity, lineage_before[name], print_after)

    def bindings(self) -> dict[str, int]:
        """The identity of every binding in the namespace, for :meth:`forget_rebound`."""
        return {name: id(value) for name, value in self.shell.user_ns.items()}

    def forget_rebound(self, before: dict[str, int], lineage_before: Mapping[str, str] | None = None) -> None:
        """Forget how every name bound, rebound or deleted since *before*
        (:meth:`bindings`) was computed, unless cash recorded its lineage
        since (it differs from *lineage_before*, when given).

        IPython binds them (``files = !ls``, ``%time x = f()``, ``%run``),
        not code cash can read, so no lineage describes their values: the one
        they had would key a downstream statement to the value before. Without
        one, a statement reading them runs uncached.
        """
        ns = self.shell.user_ns
        lineage = self.tracking_state.variable_lineage
        for name in before.keys() | ns.keys():
            if name in ns and before.get(name) == id(ns[name]):
                continue
            if lineage_before is not None and lineage.get(name) != lineage_before.get(name):
                continue
            self.forget_variable(name)

    @property
    def persist_all(self) -> bool:
        """Force-persist every statement (bypass the cost-aware floors), as if
        each carried ``# @cash:persist``.

        Read from config at each statement, so ``cash.configure(persist_all=
        True)`` and ``%cash_persist`` (which writes config) both take effect
        on the next one. ``is True``, because tests pass a MagicMock
        cash_instance whose attributes are all truthy.
        """
        return attribute_or(attribute_or(self.cash_instance, "config", None), "persist_all", False) is True

    def begin_cell_statement_log(self) -> None:
        """Start this cell's statement log, before its statements run."""
        self._served_writes.cell_starts()
        self._records.begin_cell()
        self._rebuild_cost.begin_cell()
        self._calls.begin_cell()

    def _other_thread_alive(self) -> bool:
        """`trace_recorder.other_thread_alive` in the notebook's namespace."""
        return other_thread_alive(self.shell.user_ns)

    def _binds_a_stream(self, run: StatementRun) -> bool:
        """Whether the statement bound an open file, or read from one: a
        handle is a new stream at its start on every run, and a read leaves it
        elsewhere, which a lineage made of the code and the handle's cannot
        tell, so a reader below (``lines = fh.readlines()``, ``n = text.count(x)``
        after ``text = fh.read()``) would be served what it computed from an
        earlier handle or an earlier read.

        A closed handle is no stream: ``with open(path) as f:`` leaves one
        bound, which nothing can read from, and the statement is cached as
        any other -- the file it read is its dependency. Taken as a stream,
        it made every value the block read uncacheable and hashed in full
        on every run (300,000 records: 2.2 s of CPU a run).
        """
        if run.drew_from_stream:
            return True
        user_ns = self.shell.user_ns
        return any(_open_stream(user_ns.get(name)) for name in run.outputs)

    def _note_changed_names(self, run: StatementRun, execution: StatementExecution) -> None:
        """Keep for the upstream simulation the variables *run* changed that
        its statement's text does not bind (`StatementRecords.note_changed_names`):
        what the objects it met said (``f(4)`` with ``f`` holding
        ``lst.append``, a call of a closure that counts), which a
        simulation after a restart has no object to ask.

        Of a statement the user wrote at cell level: a loop's or a branch's
        body statements are the structure's, which the simulation reads as
        one unit from the outcome its run recorded."""
        if not execution.result.success or run.tree is None or not run.source_hash:
            return
        if is_control_body(run.code) or is_one_structure(run.tree) or run.magic_reads is not None:
            return
        try:
            names = set(run.outputs) - {
                node.id
                for node in walk_tree(run.tree)
                if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
            }
            if not names and run.source_hash not in self.tracking_state.effects_records:
                return
            # What the text alone says, as a simulation with no object to
            # ask reads it: the names it binds, and the inputs the run is
            # filed under.
            reads, binds = CodeAnalyzer.analyze_code_block(run.code, tree=run.tree)
            # ``lst.append(5)``: the simulation takes the receiver of a
            # bare method call as changed from the text.
            names -= binds | _bare_call_receivers(run.tree)
            entry = {name: lineage for name, lineage in run.entry_lineages.items() if name in reads}
            self._records.note_changed_names(run.source_hash, entry, names)
        except Exception:  # fails closed: best-effort: the simulation reads the text alone
            logger.debug("%s could not record what %r changed", _LOG_PROCESSOR, run.code[:80], exc_info=True)

    def _post_execute(self, run: StatementRun, execution: StatementExecution) -> None:
        """Auto-track imports, capture vars, detect mutations, save to cache, record analytics.

        Updates ``run.outputs`` and ``run.skip_cache`` with what execution
        revealed (an observed mutation, an uncacheable value).

        From its start to its outputs' lineage, only cash's code runs on this
        thread: each value is read once there (`value_hash.one_read`), unless
        another thread is alive and could change it in between.
        """
        alive = self._other_thread_alive()
        with contextlib.ExitStack() as reads:
            if not alive:
                reads.enter_context(value_hash.one_read())
            self._post_execute_reading_once(run, execution, reads, alive)

    def _post_execute_reading_once(
        self, run: StatementRun, execution: StatementExecution, reads: contextlib.ExitStack, alive: bool
    ) -> None:
        note_raw_attribute_writes(run.tree, self.shell.user_ns)
        if scalar_identity_news() and self._restored_scalar_values:
            self._warn_scalar_copies(run)
        self._observe_process_state(run)
        self._mutation_routing.observe(run)
        self._mutation_routing.note_module_state(run)
        if run.bound_anew_before:
            run.kept_objects = in_place.kept_objects(run.bound_anew_before, self.shell.user_ns)
            run.bound_anew_before = {}
        if run.metrics.get("stored_in_place"):
            # Before its outputs are captured: what it will not store is
            # left out of them, as before it ran.
            self._keep_stored_in_place(run)
        if run.carriers_advanced is not None:
            # A generator the statement rebinds or was seen changing in place
            # is an output, with an output's lineage.
            run.carriers_advanced -= run.outputs

        # Auto-track newly imported local modules so _capture_variables includes
        # the module source hash in the lineage on first execution.
        try:
            self.function_tracker.auto_track_local_imports(run.code, self.shell.user_ns)
        except (ImportError, AttributeError, OSError):
            logger.debug("%s Failed to auto-track local imports", _LOG_PROCESSOR)
        self._records.persist_import_bindings(run.code, run.tree)

        self._key_a_newly_seen_draw(run)
        self._route_pyplot_draws(run)
        # A file it read was replaced while it ran: its outputs are not what
        # that file holds now, and their lineage, which folds the file's
        # present stat, would say they are. Run uncached, and keyed by value
        # as a no-cache statement's are, so nothing below is stored under a
        # lineage a settled run gives again.
        inputs_moved = not run.skip_cache and self._store.inputs_moved(run, execution, reuse_end_stats=True)
        if inputs_moved:
            run.skip_cache = True
            run.metrics["uncacheable_reasons"].append(INPUT_CHANGED_REASON)
        # From here to the store, only cash's code runs: the pickle a digest
        # of an output takes is kept for the store to take
        # (`stored_pickle.keeping`), instead of pickling the value again.
        returned = self._calls.returned_digest(run.code)
        if alive:
            # Another thread may have changed a value since a check read it:
            # each output is read again for its lineage.
            run.settled_digests = {}
            returned = None
        if returned is not None:
            # ``x = f(...)``: the digest the call's store took of its result
            # is the one the statement would take of ``x`` now.
            run.settled_digests = {**run.settled_digests, id(returned[0]): returned}
            run.watched_return = next(
                (
                    (name, id(returned[0]), returned[1])
                    for name in run.outputs
                    if self.shell.user_ns.get(name) is returned[0]
                ),
                None,
            )
        del returned
        # Before the outputs are recorded as this statement's: an input it
        # also binds (``n += len(f.read())``) inherits its files as the entry
        # it came from recorded them (`StatementStore._producer_records`).
        sources = self.tracking_state.variable_sources
        run.entry_sources = {name: sources[name] for name in run.inputs & run.outputs if name in sources}
        # Before it records its own: an edge it makes moves no input on.
        before = self.lineage_builder.edges_now(self.tracking_state, run.inputs | run.outputs)
        no_cache = (
            (run.annotation is not None and run.annotation.no_cache)
            or run.value_varies
            or run.past_budget
            or inputs_moved
            or self._binds_a_stream(run)
        )
        with self._keeping_outputs(run, execution.echo, execution.cost or 0.0):
            # Before their lineage: an output holding an id() is keyed by its
            # value (`_id_held_outputs`).
            value_keyed = self._value_keyed(run)
            id_held = frozenset() if no_cache else self._id_held_outputs(run, execution.cost or 0.0)
            if id_held:
                value_keyed |= id_held
                run.value_keyed_outputs = value_keyed
                self.tracking_state.id_keyed_statements.add(run.source_hash)
            else:
                self.tracking_state.id_keyed_statements.discard(run.source_hash)
            # What it links, from its outputs' edges dropped to those found
            # now, is kept for the simulation (`note_share_edges`).
            with logging_edges() as linked:
                captured_vars = self.lineage_builder.capture_and_track_variables(
                    self.tracking_state,
                    run.outputs,
                    run.inputs,
                    run.code,
                    run.source_hash,
                    cache_key=run.cache_key,
                    accessed_files=execution.accessed_files,
                    tree=run.tree,
                    accessed_remote=execution.accessed_remote,
                    remote_as_read=execution.remote_as_read,
                    probes=execution.probes,
                    no_cache=no_cache,
                    value_keyed=value_keyed,
                    drawn=frozenset(run.carriers_advanced or ()) - run.outputs,
                    occurrence_index=run.occurrence_index,
                    replay_bumps=False,
                    lineage_reads=run.pyplot_drawn,
                    settled=run.settled_digests,
                    file_stats=attribute_or(execution.file_tracker, "checked_stats", None),
                )
            # Let go of the values they hold: the checks below count references,
            # and weak references: the window takes none from here, and keeps
            # what it read by the names the notebook binds, to the outputs'
            # lineage below (`value_hash.no_weak_reads`).
            run.settled_digests = {}
            value_hash.no_weak_reads()
            # Nor the frame memo's copy of a block of lists a frame replaced
            # (``df.sort_values(..., inplace=True)``): it holds every list a
            # second time, and the share check took that for a variable it
            # could not find, a second and more a statement, and re-ran it.
            rewrite_in_place.forget_moved_lists(captured_vars[name] for name in run.outputs if name in captured_vars)
            # The share check, the closure check and the RAM tier each look into
            # the outputs; JSON-like ones are walked once for all of them.
            with _plain_data.one_look(captured_vars):
                holders = None
                left_to_structure: set[str] = set()
                if not run.skip_cache:
                    # Priced first: a store dearer than a hit saves is refused
                    # whatever the checks below find, which only decide
                    # whether it can be stored. The statement runs again next
                    # time; the share edges below are recorded as for any
                    # statement not stored.
                    run.store_refused = self._store.priced_refusal(run, execution, captured_vars)
                walks = not run.skip_cache and run.store_refused is None
                if walks and run.metrics.get("stored_in_place"):
                    # Before the share check: refused, the statement is not
                    # stored, and the check's walks would be for nothing.
                    if self._refused_in_place_early(run, captured_vars):
                        left_to_structure = self._left_to_structure(run)
                if walks and not run.skip_cache:
                    # What the analyses kept of the outputs is cash's, not a
                    # holder the share check should count.
                    forget_held_answers()
                    holders = self._refuse_unrestorable_outputs(run, captured_vars, execution.echo, execution.cost)
                if walks and not run.skip_cache and run.metrics.get("stored_in_place"):
                    self._restorable_in_place(run, captured_vars, holders)
                with logging_edges() as shared:
                    self._record_shared_object_edges(
                        run,
                        {name: value for name, value in captured_vars.items() if name not in left_to_structure}
                        if left_to_structure
                        else captured_vars,
                        holders,
                        execution.echo,
                        execution.cost,
                    )
                    self._link_inputs_kept_by(run, execution.echo, execution.cost)
                    self._unlink_what_shares_nothing(run, execution.cost)
                if not is_control_body(run.code):
                    run.linked_edges = frozenset((src, dst) for src, dst in linked | shared if src != dst)
                    self._records.note_share_edges(
                        run.source_hash, run.linked_edges, {"": run.cache_key} if run.cache_key else None
                    )
                with self._after_it_ran(run):
                    self._record_file_effects(run, execution)
                self._note_per_item_rerun(run, execution)
                self._forget_holders_of_replaced_classes(run, execution.cost)

                # Detect in-place mutations (detection-only; do not modify lineage).
                # Reuses the StatementAnalysis from process_statement to avoid a
                # second pass of AST visitors over the same tree.
                pure_mutations = run.analysis.all_mutated_vars - run.outputs
                if pure_mutations:
                    logger.debug("%s Detected in-place mutations on: %s", _LOG_MUTATION, pure_mutations)

                miss_guarded = self._miss_guarded(run, execution, captured_vars)
                self._skip_a_newly_seen_draw(run)

                saved_metadata = None
                # The store runs the user's pickling and sizing hooks, which
                # may change an output another check walked; it never reads
                # the facts over wider leaves those checks took.
                _plain_data.forget_wider_facts()
                if not run.skip_cache and reducer_writes.writes_into(run.reducer_mark, self.shell.user_ns):
                    # A reducer of the user's that cash ran wrote: stored, the
                    # entry would be served without that write
                    # (`_move_what_reducers_wrote`).
                    run.skip_cache = True
                    run.unkept_why = "pickling its value ran code of the user's that wrote to a variable"
                if run.metrics.get("stored_in_place"):
                    self._keep_stored_in_place(run)
                if not run.skip_cache:
                    saved_metadata = self._store.save(
                        run,
                        execution,
                        captured_vars,
                        miss_guarded=miss_guarded,
                        seed_epochs=self._randomness.seed_epochs,
                    )
                else:
                    logger.debug(
                        "%s Skipping cache save: %s",
                        _LOG_ANNOTATION,
                        "; ".join(run.metrics.get("uncacheable_reasons") or ()) or "@cash:no-cache",
                    )
                    if not inputs_moved:
                        # What the statements below inherit from its outputs.
                        self._store.note_ran(run, execution)
                if run.watched_return is not None:
                    # Here, where the look knows the result's facts
                    # (`_plain_data.tree_facts`), and no check counts its
                    # references any more.
                    name, result_id, digest = run.watched_return
                    run.watched_return = None
                    result = captured_vars.get(name)
                    if id(result) == result_id:
                        self._calls.watch_returned(result, digest)
                    del result
        self._compare_partner_digests(run)
        moved = self._move_holders(run, saved_metadata)
        # After the save: the entry records each input's lineage as the
        # statement read it, before its draw moved it on.
        self._advance_carriers(run.source_hash, run.carriers_advanced, run.cache_key, run.code)
        # After the holders moved: a variable the entry stores moves as a hit
        # of it moves it (`held_lineage`), not through its edges, so a hit,
        # a run and the simulation leave it alike. The generators it drew
        # from move what holds them through their edges, as the simulation
        # moves them (``box = deque([it])``, then ``next(it)``).
        self.lineage_builder.replay_derivation_bumps(
            self.tracking_state,
            run.outputs | (run.carriers_advanced or set()),
            run.inputs,
            skip=moved,
            code=run.code,
            kept=run.holders_unchanged,
            before=before,
            # What this run's digests saw change moves on, whatever alias an
            # earlier run left; the rest as the simulation moves it.
            moved_on=run.holders_changed,
        )
        # The give-ups this run noted or took again, with the lineages it left.
        lineage = self.tracking_state.variable_lineage
        self._share_giveups.settle(self.shell.user_ns, lineage, self.tracking_state.derivation_edges)
        self._costly_digests.settle(self.shell.user_ns, lineage, run.outputs)
        self._report_saved(run, saved_metadata)
        self._tell_past_budget(run, execution.cost or execution.wall_time or 0.0)
        storage = (saved_metadata.storage if saved_metadata else None) or ()
        self._note_unstored(run, storage, execution.cost or execution.wall_time or 0.0)
        self._note_last_run(run, storage)
        self._note_changed_names(run, execution)
        self._rebuild_cost.note(
            run.cache_key,
            run.inputs,
            run.outputs,
            0.0 if _binds_modules_only(run, self.shell.user_ns) else execution.store_cost,
            on_disk=any(s != "RAM" for s in storage),
        )

        run.metrics["total_time"] = _perf_counter() - run.process_start
        self.analytics_manager.record_event(
            status="MISS",
            execution_time=run.metrics["total_time"],
            saved_time=0.0,
            code_hash=run.cache_key,
        )

    def _keeping_outputs(
        self, run: StatementRun, echo: tuple[Any, ...] = (), cost: float = 0.0
    ) -> contextlib.AbstractContextManager[None]:
        """`stored_pickle.keeping` the pickles of *run*'s outputs, the values
        its store may hold; nothing for a statement that is not stored.
        The other outputs and the value it *echo*es are checked for objects
        an output's pickle shares with them (`stored_pickle.apart`). A
        pickle a change check's budget cut short is left to the RAM tier
        (`memory_backend.room_past_budget`), when the statement took longer
        than that budget (*cost*), to make if it keeps the output: in at
        most `PAST_BUDGET_SHARE` of *cost*, for a value slower to pickle
        than its statement is worth is not one its store keeps."""
        if run.skip_cache or not run.outputs:
            return contextlib.nullcontext()
        user_ns = self.shell.user_ns
        # ``x = f(...)``: the entry refers to the call's, whose store has made
        # its bytes already. Kept again, a 150 MB Bunch was copied for nothing.
        referred = self._calls.referred_result(run.code)

        def stored(value: Any) -> bool:
            if id(value) == referred:
                return False
            return any(user_ns.get(name, _ABSENT) is value for name in run.outputs)

        def others(_value: Any) -> list[Any]:
            found = [user_ns[name] for name in run.outputs if name in user_ns]
            return [*found, *echo]

        past = None
        if cost > value_hash.CHANGE_CHECK_BUDGET_S:
            past = memory_backend.room_past_budget(attribute_or(self.cash_instance, "backend", None))
        return stored_pickle.keeping(stored, others, past, cost * PAST_BUDGET_SHARE)

    def _refuse_unrestorable_outputs(
        self, run: StatementRun, captured_vars: dict[str, Any], echo: tuple[Any, ...] = (), cost: float = 0.0
    ) -> dict[str, Any] | None:
        """Skip-cache *run* when one of its output values cannot be stored and
        restored faithfully (:func:`unrestorable_output_reason`).

        The value a statement echoes is held by its entry too: `sns.heatmap(df)`
        echoes an Axes, and copying that into the RAM tier revives a second
        figure in pyplot's registry, which becomes the current one.

        The statement's own echo, in *echo* and in its metrics row, is cash's
        reference, not another holder: `clf.fit(X, y)` echoes `clf` itself.
        A fitted estimator (``run.est_fit``) is checked like any output: the
        variables holding it, or its steps and parameters, are stored with it.
        """
        if self._refused_again(run):
            return None
        holders: dict[str, Any] | None = None if is_control_body(run.code) else {}
        # The check may not take longer than the statement is worth: a hit
        # saves `cost`, and finding the holders of a loop variable that is
        # an element of a list of 40,000 sessions took 6 s after a 0.1 s loop.
        # Under ``@cash:persist`` the user has said it is worth more.
        budget = store_share_budget(cost, run.force_persist)
        if holders is not None and not run.memo_changes and self._given_up_again(run, captured_vars):
            run.share_unchecked = True
            run.share_gave_up = None
            reason = _cut_short_why("finding which other variables hold objects of its outputs", budget)
            self._note_share_refusal(run, reason)
            run.skip_cache = True
            run.metrics.setdefault("uncacheable_reasons", []).append(reason)
            return None
        found: dict[str, Any] | None = None
        gave_up: list[GaveUp] = []
        anchors: dict[str, Any] = {}
        anchor_links: set[str] = set()
        anchor_holds: dict[str, list[str]] = {}
        # The variables whose data a numpy view in the outputs sits on, held
        # as anchors for a restore to build the views on again.
        homes: dict[int, str] = {}
        memory: set[str] = set()
        # The outputs the holders found share an object with.
        owners: set[str] = set()
        outputs = run.outputs
        # The answers it put into helper memos are stored with the outputs:
        # walked with them, out of the memos while the walk runs.
        lift = (
            helper_memos.lifted(run.helper_memos, run.memo_changes, self.shell.user_ns)
            if run.memo_changes
            else contextlib.nullcontext()
        )
        try:
            with walk_budget(budget), lift:
                cash_held = [
                    *self._calls.held_call_results(),
                    echo,
                    run.metrics,
                    *self._mutations.digests.held(),
                    *self._digest_carry.held(),
                ]
                if run.memo_changes:
                    # Bound in the outputs' own dict for the walk, and held
                    # by nothing else (a copy of the dict, or a local here,
                    # would be one more holder); taken out again below.
                    outputs = run.outputs | {MEMO_ANSWERS_NAME}
                    captured_vars[MEMO_ANSWERS_NAME] = helper_memos.change_answers(run.memo_changes)
                    cash_held.extend(helper_memos.held_by_cash())
                    # The pairs the entry stores, which hold the answers too.
                    cash_held.extend(helper_memos.change_holders(run.memo_changes))
                # Whether the outputs' values passed on their own: the
                # retry with anchors does not read them again (an identity
                # and alias check of a frame of two million records, a
                # second a statement, student_8).
                values_passed: list[bool] = []
                # The variables the check asked about as anchors, none taken
                # (`_anchors_could_help`).
                asked: list[str] = []
                reason = unrestorable_output_reason(
                    outputs,
                    captured_vars,
                    self.shell.user_ns,
                    cash_held=cash_held,
                    shell=self.shell,
                    holders=holders,
                    gave_up=gave_up,
                    inputs=run.inputs,
                    restored_into=run.metrics.get("stored_in_place") or (),
                    values_passed=values_passed,
                    shared_owners=owners,
                    homes=homes,
                    identity_known=None if run.memo_changes else run.identity_verdicts,
                    anchorable=_asking(asked),
                )
                anchorable = _remembered(self._anchorable(run))
                if (
                    reason is not None
                    and holders is not None
                    and values_passed
                    and _anchors_could_help(asked, anchorable)
                ):
                    # Not when a value refused on its own: the retry checks
                    # the same values, and is refused the same (a list of
                    # 1.3 million Timedeltas was walked twice for it).
                    # Anchors only where holders alone refuse: an anchor binds
                    # the live object only while its digest is the one stored,
                    # which a holder restored with the outputs never needs
                    # (a restored ColumnTransformer can digest apart from the
                    # one it was stored from, and the entry would miss).
                    retry_holders: dict[str, Any] = {}
                    retry_gave_up: list[GaveUp] = []
                    retry_owners: set[str] = set()
                    retry = unrestorable_output_reason(
                        outputs,
                        captured_vars,
                        self.shell.user_ns,
                        cash_held=cash_held,
                        shell=self.shell,
                        holders=retry_holders,
                        gave_up=retry_gave_up,
                        inputs=run.inputs,
                        restored_into=run.metrics.get("stored_in_place") or (),
                        anchorable=anchorable,
                        anchors=anchors,
                        anchor_links=anchor_links,
                        values_passed=values_passed,
                        shared_owners=retry_owners,
                        homes=homes,
                    )
                    if retry is None and anchors:
                        reason, holders, gave_up, owners = None, retry_holders, retry_gave_up, retry_owners
                    else:
                        anchors.clear()
                        anchor_links.clear()
                if reason is None and homes:
                    reason = self._anchor_homes(run, homes, anchors, memory, holders or {})
                if reason is None and echo:
                    reason = identity_coupled_reason("the value it echoes", echo[0])
                if reason is None:
                    reason = self._lazy_frame_refusal(run, captured_vars)
                if reason is None and run.memo_changes and (holders or anchors):
                    reason = MEMO_ANSWER_HELD_REASON
                    self._warn_memo_answer_held(run)
                    holders = {} if holders is not None else None
                    anchors.clear()
                    anchor_links.clear()
                if reason is None and holders:
                    found = dict(holders)
                    run.share_owners = frozenset(owners & run.outputs)
                    reason = self._take_holders(run, captured_vars, holders)
                    if reason is None:
                        reason = self._holder_memory_apart(captured_vars, run.outputs, holders)
                if reason is None and anchors:
                    user_ns = self.shell.user_ns
                    anchor_holds = {
                        name: sorted(anchors_held(user_ns[name], anchors))
                        for name in anchor_links - set(anchors)
                        if name in user_ns
                    }
        except WalkBudgetExceeded:
            run.share_unchecked = True
            reason = _cut_short_why("finding which other variables hold objects of its outputs", budget)
        finally:
            captured_vars.pop(MEMO_ANSWERS_NAME, None)
        if reason is None and anchors:
            session = self.tracking_state.current_session_hashes
            run.anchors = {
                name: MEMORY_HOME if name in memory else self._view_anchor_digest(run, name) or session[name]
                for name in anchors
            }
            run.anchor_links = anchor_links | set(anchors)
            run.anchor_holds = anchor_holds
            # Within the share check's budget: past it, refused.
            with walk_budget(budget):
                reason = self._anchor_memory_apart(run, captured_vars, anchors, found or {})
            if reason is not None:
                run.anchors, run.anchor_links, run.anchor_holds = {}, set(), {}
        if reason is None and found is not None:
            return found
        # Gave up on a holder that is not a variable: the variables it found
        # all the same are linked (`_holders_of`), and asking again would
        # cost the check twice.
        run.share_gave_up = gave_up[0] if gave_up else None
        self._note_share_refusal(run, reason)
        if isinstance(reason, IdentityHeld):
            self._warn_identity_held(run, reason)
            if reason.kind == ID_KIND and reason.name not in run.value_keyed_outputs:
                self._spells_ids.add(run.source_hash)
        if reason is not None:
            run.skip_cache = True
            run.metrics.setdefault("uncacheable_reasons", []).append(reason)
            return None
        return holders

    def _share_names(self, run: StatementRun, captured_vars: dict[str, Any]) -> list[str]:
        """*run*'s outputs the share check looks into: neither the kernel's
        machinery, nor a plain value, nor what pyplot's registry holds
        (`_holders_of`)."""
        value_types = VALUE_TYPES + library_value_types()
        return [
            name
            for name in run.outputs
            if name in captured_vars
            and not self._kernel_object(captured_vars[name])
            and not is_value(captured_vars[name], value_types)
            and not holds_artists(captured_vars[name])
        ]

    def _given_up_again(self, run: StatementRun, captured_vars: dict[str, Any], names: list[str] | None = None) -> bool:
        """Whether the share check gives up on *run*'s outputs (*names*) as
        it last did for the same objects, without walking them
        (`ShareGiveUps`): ``df['n'] = ...`` on a frame sharing every list
        of a list of 40,000 sessions (``df = pd.DataFrame(logs)``) walked
        the identity, alias and share checks for a second a statement to
        give up again. The variables holding its objects are still looked
        for from the outputs up, as after any give-up (`_holders_of`)."""
        if not run.share_giveups_live:
            return False
        if names is None:
            names = self._share_names(run, captured_vars)
        return self._share_giveups.hit(
            run.share_giveups_live,
            {name: captured_vars[name] for name in names},
            self.shell.user_ns,
            bound_names(run.tree) or () if run.tree is not None else (),
            run.outputs,
        )

    #: Most statements `_share_refused` remembers, and the most runs one is
    #: refused in a row without the check.
    _SHARE_REFUSED_MAX = 256
    _SHARE_REFUSED_BACKOFF = 64

    def _refused_again(self, run: StatementRun) -> bool:
        """Refuse *run* as the share check refused it last time, without the
        check, when its key is that run's: the same code over the same
        inputs makes the same outputs, which the same variables hold. A
        loop variable left on an item of a list of 200,000 records paid the
        walk on every run to be refused again. Asked again after 1, 2, 4,
        ... such runs (up to `_SHARE_REFUSED_BACKOFF`), since a holder
        outside the inputs may have gone; a refusal it skips costs a store,
        never a wrong value."""
        entry = self._share_refused.get(run.cache_key) if run.cache_key else None
        if entry is None:
            return False
        reason, unchecked, left, _backoff = entry
        if left <= 0:
            return False
        entry[2] = left - 1
        run.share_unchecked = unchecked
        run.skip_cache = True
        run.metrics.setdefault("uncacheable_reasons", []).append(reason)
        return True

    def _note_share_refusal(self, run: StatementRun, reason: str | None) -> None:
        """Remember the share check's verdict on *run* for `_refused_again`."""
        if not run.cache_key:
            return
        refused = self._share_refused
        if reason is None:
            refused.pop(run.cache_key, None)
            return
        entry = refused.get(run.cache_key)
        backoff = 1 if entry is None else min(entry[3] * 2, self._SHARE_REFUSED_BACKOFF)
        if entry is None and len(refused) >= self._SHARE_REFUSED_MAX:
            refused.pop(next(iter(refused)))
        refused[run.cache_key] = [reason, run.share_unchecked, backoff, backoff]

    def _lazy_frame_refusal(self, run: StatementRun, captured_vars: dict[str, Any]) -> str | None:
        """A polars LazyFrame built over its inputs' data (``pl.LazyFrame({'a':
        arr})``) is not stored: a restored copy would not see the next write
        to ``arr`` (`lazy_frame_sources`)."""
        user_ns = self.shell.user_ns
        for name in sorted(run.outputs):
            if name in captured_vars:
                sources = lazy_frame_sources([captured_vars[name]], run.inputs - {name}, user_ns)
                if sources:
                    return (
                        f"Live-alias object '{name}' (a LazyFrame over {', '.join(sorted(sources))}); "
                        "re-derived from live data, not cached."
                    )
        return None

    def _route_pyplot_draws(self, run: StatementRun) -> None:
        """Take the names bound to pyplot's current figure and axes for
        changed by *run* when it drew through pyplot (`pyplot_draw_names`):
        outputs whose lineage folds in the one they had, so it moves with the
        statement's code, as ``ax.plot(...)`` moves ``ax``'s. Recorded for the
        simulation (``TrackingState.pyplot_draw_outputs``). A loop or branch
        body is left to its structure (``update_lineage_after_execution``).
        """
        if is_control_body(run.code):
            return
        names = pyplot_draw_names(run.tree, self.shell.user_ns)
        self._records.note_pyplot_draws(run.source_hash, names)
        if not names:
            return
        # Outputs, and inputs too, so their new lineage folds in the one
        # they had and the simulation chains the draws of a figure in order.
        run.outputs = run.outputs | names
        run.inputs = run.inputs | names
        run.pyplot_drawn = names
        if not run.skip_cache:
            run.skip_cache = True
            run.metrics["uncacheable_reasons"].append(
                f"Draws through pyplot on: {', '.join(sorted(names))} (statement re-executes)"
            )

    def _note_class_changes(self, run: StatementRun, classes: set[str]) -> None:
        """Note that *run* changed *classes* in place, and forget the
        changers of the classes it binds afresh (``class SBox: ...``)
        (``TrackingState.class_changed_by``)."""
        changers = self.tracking_state.class_changed_by
        for name in bound_names(run.tree) or ():
            changers.pop(name, None)
        for name in classes:
            changers.setdefault(name, set()).add(run.source_hash)

    def _record_shared_object_edges(
        self,
        run: StatementRun,
        captured_vars: dict[str, Any],
        holders: dict[str, Any] | None,
        echo: tuple[Any, ...] = (),
        cost: float = 0.0,
        fallback_floor: float = SHARE_FALLBACK_FLOOR_S,
        held: tuple[Any, ...] = (),
    ) -> None:
        """Record an edge between each output and every other variable bound
        to its object, holding it or held in it (`record_shared_object_edges`),
        so a later change through one name moves the other's lineage too.

        *holders* is what the share check of a stored statement found
        already (`_refuse_unrestorable_outputs`); for any other statement --
        one that re-executes every run, like ``raw.append(x)`` -- the same
        check (`share_group`) is asked here, within the same time budget.
        When its budget ran out, the variables are looked for from the
        outputs up (`referring_names`); when that is cut short too, some may
        be missing, and the NOTEBOOK-SHARE-UNCHECKED warning says so. A
        holder that is not a variable (a closure, a library's registry, a
        function's defaults) links no variable itself, but the variables
        found beside it are linked (`GaveUp`). The arrays a numpy view among
        the outputs sits on are linked too (`view_base_names`): a count of
        the view does not show them. A loop or branch body is
        left to its structure, which moves what it changed when it ends
        (``update_lineage_after_execution``).
        """
        if is_control_body(run.code):
            return
        outputs = [
            name for name in run.outputs if name in captured_vars and not self._kernel_object(captured_vars[name])
        ]
        if not outputs:
            return
        complete = True
        if holders is not None:
            # Each holder with the outputs it shares an object with, not with
            # every output: ``for sid, (uid, actions) in enumerate(data):
            # rows.append((uid, sid))`` found ``data`` holding ``actions``,
            # and linking ``rows`` to it too moved ``data`` on with every
            # append -- so the next cell took the frame built from ``rows``
            # for one built on an older ``data`` and rebuilt both.
            sharing = outputs if run.share_owners is None else [o for o in outputs if o in run.share_owners]
            homes = memory_homes(run.anchors)
            links = [(sharing, set(holders)), (outputs, set(run.anchor_links) - homes)]
            link_memory_homes(self.tracking_state.derivation_edges, homes & set(run.anchor_links), outputs)
        else:
            homes = set()
            links, complete = self._holders_of(run, outputs, captured_vars, echo, cost, fallback_floor, held)
        bases, bases_complete = self._view_bases_of(outputs, captured_vars, cost, run.inputs)
        # The data the entry's read-only views sit on is linked one way, above.
        links += [(owners, names - homes) for owners, names in bases]
        complete = complete and bases_complete
        for owners, names in links:
            record_shared_object_edges(self.tracking_state.derivation_edges, owners, names)
        if not complete:
            self._warn_share_unchecked(run, outputs, cost)
        # What the same check asked again finds the same, while nothing runs:
        # a structure ending right after it (`record_structure_share_edges`).
        # Not after a check that took the holders a stored statement's check
        # found (*holders*), nor after held objects were set aside (*held*).
        if not (complete and holders is None and not held):
            self._share_checked = None
            return
        covered = frozenset((name, id(captured_vars[name])) for name in outputs)
        before = self._share_checked
        if before is not None and before[0] == self._statements_started:
            covered |= before[1]
        self._share_checked = (self._statements_started, covered)

    def _kernel_object(self, value: Any) -> bool:
        """Whether *value* is the kernel's own machinery: the shell
        (``ip = get_ipython()``), or an object of IPython's or ipykernel's. It
        holds the whole session, user namespace included, so the share check
        ran out of time on it and warned NOTEBOOK-SHARE-UNCHECKED on a
        harmless line; no cell's data is changed in place through it."""
        if value is self.shell:
            return True
        module = attribute_or(type(value), "__module__", None) or ""
        return module.partition(".")[0] in _KERNEL_PACKAGES

    def _link_inputs_kept_by(self, run: StatementRun, echo: tuple[Any, ...] = (), cost: float = 0.0) -> None:
        """Link each variable *run* handed to code with what that code now
        keeps it in, among the names *run* changed in place.

        ``K.hold(data["meta"])`` leaves a class attribute of ``K``, or a
        global of a module of the user's, holding a part of ``data``; the
        share check of the outputs looks down from ``K`` and
        never finds it (a class or a module is no part of a value). Looked
        for from ``data`` up, the holder is found (`share_group`), and
        ``K.bump(5)`` changing it later moves ``data`` as a change through
        an alias does (`bump_derived_lineages`). Only a holder the statement
        changed is linked: one that read ``data`` and kept nothing links
        nothing.

        The class the list is on can be one the statement names nowhere: a
        base class (``Sub().hold`` appending to ``Base.held``), a metaclass
        (``type(type(self)).reg``), or the class of an object it reaches
        through a list (``boxes[0].hold``). So a class with state of its own
        that the changed classes, or the objects the statement calls a
        method through, derive from is asked too (`_classes_with_state`),
        and the class the statement changed is linked beside the one that
        holds the value: a change through either reaches it.
        """
        if is_control_body(run.code):
            return
        user_ns = self.shell.user_ns
        # A class or a module: an object of the user's, or a list, is looked
        # down into by the outputs' own check already.
        # Changed in place, not bound: a class a method changed through its
        # object (``type(self).held.append(d)`` in ``sbox.hold(d)``) is an
        # output the statement does not read by name.
        bound = bound_names(run.tree)
        changed = {
            name
            for name in run.outputs
            if (name in run.inputs or (bound is not None and name not in bound))
            and name in user_ns
            and instance_of(user_ns[name], (type, types.ModuleType))
        }
        self._note_class_changes(run, {name for name in changed if instance_of(user_ns[name], type)})
        # A module it set state on through a function it calls, named
        # nowhere in its text (``sbox.hold(d)`` calling ``reg.register(d)``):
        # what it keeps there moves with the module.
        state_modules = (
            {
                name
                for name, value in list(user_ns.items())
                if instance_of(value, types.ModuleType) and attribute_or(value, "__name__", None) in run.state_modules
            }
            if run.state_modules
            else set()
        )
        changed |= state_modules
        value_types = VALUE_TYPES + library_value_types()
        # A class it defines keeps what its body was handed
        # (``class A(Base): meta = data['meta']``), and the classes it
        # derives from whose state its creation changed (``Base.registry``,
        # appended to by ``__init_subclass__``) keep the class.
        defined = {
            name for name in set(bound or ()) & run.outputs if name in user_ns and instance_of(user_ns[name], type)
        }
        before = run.class_state_before or {}
        registering = {
            name
            for name in before
            if name in user_ns
            and name not in defined
            and name not in run.class_state_spare
            and _class_state(user_ns[name]) != before[name]
        }
        changed |= defined | registering
        around, unread = _classes_with_state(
            [user_ns[name] for name in changed if instance_of(user_ns[name], type)]
            + ([user_ns[name] for name in run.inputs if name in user_ns] if _calls_a_method(run.tree) else []),
            user_ns,
            value_types,
        )
        before = run.class_state_before
        stateful = (
            [
                name
                for name, value in list(user_ns.items())
                if instance_of(value, type)
                and name not in around
                and _has_class_state(value, value_types)
                # One whose state the statement left as it was keeps nothing
                # new: ``knn.get_feature_names_out()`` on an object holding
                # an array of strings linked it to every estimator class
                # the notebook imported, and the next in-place change of a
                # list holding it moved every pipeline and search on.
                and (before is None or before.get(name) is None or _class_state(value) != before[name])
            ]
            if unread
            else []
        )
        if stateful:
            # Past the items read, any class with state may be the one the
            # call reached and left what it was handed on: each moves it on,
            # and a hit would not put it there.
            around.update((name, set()) for name in stateful)
            if not run.skip_cache:
                run.skip_cache = True
                run.metrics["uncacheable_reasons"].append(
                    "Calls a method while it reads a list or dict too big or too deep for cash to read which "
                    "classes it holds (statement re-executes)"
                )
            self._warn_classes_unread(run)
        if not changed and not around:
            return
        before = run.class_state_before
        if (
            not changed
            and not stateful
            and before is not None
            and all(before.get(name) is not None and _class_state(user_ns[name]) == before[name] for name in around)
        ):
            # No class it reaches keeps anything new (``objs[0].value()``):
            # what they hold, an earlier statement put there and linked.
            return
        handed = [
            name
            for name in sorted(run.inputs - run.outputs)
            if name in user_ns
            and not instance_of(user_ns[name], (type, types.ModuleType, types.FunctionType))
            and not is_value(user_ns[name], value_types)
        ]
        if not handed:
            return
        history, named = output_history(user_ns, self.shell)
        hidden = attribute_or(self.shell, "user_ns_hidden", None) or {}
        cash_held = [*self._calls.held_call_results(), echo, run.metrics, *history]
        gave_up = GaveUp()
        budget = store_share_budget(cost, run.force_persist)
        try:
            with walk_budget(budget):
                share_group(
                    handed,
                    user_ns,
                    user_ns,
                    cash_held,
                    named,
                    foreign=lambda name: name in hidden or is_history_name(name),
                    gave_up=gave_up,
                )
        except WalkBudgetExceeded:
            # Out of time, or not known (`shared_objects._TRAVERSE_LOOPS`): a
            # holder not found would go unlinked, and its later change would
            # serve what was stored. The statement is not stored, as when the
            # share check of its outputs runs out.
            run.share_unchecked = True
            run.skip_cache = True
            run.metrics.setdefault("uncacheable_reasons", []).append(
                _cut_short_why("finding what keeps the variables it hands to code", budget)
            )
            self._warn_share_unchecked(run, handed, cost)
            gave_up.complete = False
        if not gave_up.complete:
            # Cut short, or given up past a holder it could not climb, the
            # search hands back what its last pass found, not a holder its
            # quick pass found first; and whether it runs out depends on the
            # machine's speed. Each handed variable is linked to each class
            # the statement changed: a later change through one moves it on,
            # held there or not, and a reader runs again.
            gave_up.add(handed, changed | set(around))
        edges = self.tracking_state.derivation_edges
        for owners, holders in gave_up.links:
            kept_by = set(holders) & (changed | set(around))
            if kept_by:
                unnamed = sorted(kept_by - run.outputs)
                kept_by |= {origin for name in kept_by for origin in around.get(name, ()) if origin in changed}
                if kept_by & defined:
                    kept_by |= registering
                record_shared_object_edges(edges, set(owners) & set(handed), kept_by)
                before = run.class_state_before
                # Kept by an earlier statement (``Model.instances.append(self)``
                # in ``__init__``), the value is no part of what this one did.
                unnamed = [
                    name
                    for name in unnamed
                    if before is None or before.get(name) is None or _class_state(user_ns[name]) != before[name]
                ]
                self._note_class_changes(
                    run, {name for name in set(unnamed) | (kept_by & changed) if instance_of(user_ns.get(name), type)}
                )
                if unnamed and not run.skip_cache:
                    # A hit restores the outputs and nothing else: what it
                    # put on a class it does not name would be missing.
                    run.skip_cache = True
                    run.metrics["uncacheable_reasons"].append(
                        f"Keeps a value on the class {', '.join(unnamed)}, which it changes without naming it "
                        "(statement re-executes)"
                    )
        if gave_up.modules & run.state_modules:
            # A global of a module the statement set state on holds it: the
            # names through which it did (``Pt`` of ``Pt.hold(...)``) stand
            # for the module, as they do for its rebuild.
            record_shared_object_edges(edges, handed, (run.state_names | state_modules) & changed)

    def record_structure_share_edges(
        self,
        code: str,
        names: Iterable[str],
        cost: float = 0.0,
        static: Mapping[str, set[str]] | None = None,
        held: tuple[Any, ...] = (),
        nothing_ran: bool = False,
    ) -> None:
        """Link the variables *names* a control structure changed or bound to
        every other variable they share an object with, as a statement's own
        outputs are (`_record_shared_object_edges`).

        A body statement records no edge (it runs once per pass, and the
        simulation treats the structure as one statement), so ``for name, rows
        in pairs: splits[name] = rows`` left ``splits`` unlinked from the
        lists it holds, and a later change of ``train_rows`` inside a block
        did not move it. Asked once when the structure ends, within the share
        check's budget for *cost*, the fallback search included: a structure
        that ran 10 ms is not made to take a second. Cut short,
        NOTEBOOK-SHARE-UNCHECKED says so. *held* is what cash holds of the
        structure (a loop's iterable). *static* links each loop target to
        the variables whose items it takes, without a check.

        *nothing_ran*: no code of the structure's ran since its last
        statement or structure ended (an ``if``'s branch, a structure run as
        one statement). A name the check that ended it asked of the same
        object, finding every holder, is not asked again: the same objects
        held by the same things. An extraction in a ``with`` under an
        ``if`` walked the 20,000 members of its ``TarFile`` three times.
        """
        user_ns = self.shell.user_ns
        value_types = VALUE_TYPES + library_value_types()
        edges = self.tracking_state.derivation_edges
        for target, roots in (static or {}).items():
            if target in user_ns and not is_value(user_ns[target], value_types):
                record_shared_object_edges(edges, [target], [root for root in roots if root in user_ns])
        captured = {name: user_ns[name] for name in names if name in user_ns}
        checked = self._share_checked
        if not nothing_ran:
            # Its own code may have run since (a loop's last ``next``, a
            # ``with``'s exit): no check before stands for what follows.
            self._share_checked = checked = None
        elif not held and checked is not None and checked[0] == self._statements_started:
            captured = {name: value for name, value in captured.items() if (name, id(value)) not in checked[1]}
        if not captured:
            return
        run = StatementRun(code=code, source_hash=statement_source_hash(code))
        run.outputs = set(captured)
        # Its checks look into the values a level at a time, once for all of
        # them, as a statement's do: a loop's list of 1.5 million parsed rows
        # was read four times over, 2.7 s.
        with _plain_data.one_look(captured):
            self._record_shared_object_edges(run, captured, None, (), cost, fallback_floor=0.0, held=held)
        del captured

    def _holders_of(
        self,
        run: StatementRun,
        outputs: list[str],
        captured_vars: dict[str, Any],
        echo: tuple[Any, ...],
        cost: float,
        fallback_floor: float = SHARE_FALLBACK_FLOOR_S,
        held: tuple[Any, ...] = (),
    ) -> tuple[list[tuple[Iterable[str], set[str]]], bool]:
        """``(links, complete)``: the variables holding an object of *outputs*
        too, or held in one, as ``(owners, holders)`` pairs (`GaveUp.links`
        when the check gave up on a holder that is not a variable). Keeps no
        output value in a local: the check counts references."""
        value_types = VALUE_TYPES + library_value_types()
        # A figure or axes is held by pyplot's registry, which the check
        # gives up on; how a figure's axes reach it is a derivation edge of
        # its own (`detect_derivation_edges`).
        names = [
            name
            for name in outputs
            if not is_value(captured_vars.get(name), value_types) and not holds_artists(captured_vars.get(name))
        ]
        if not names:
            return [], True
        user_ns = self.shell.user_ns
        history, named = output_history(user_ns, self.shell)
        hidden = attribute_or(self.shell, "user_ns_hidden", None) or {}
        # *held* are containers cash holds itself (a loop's iterable), each
        # one counted as such whatever else refers to it.
        cash_held = [
            *self._calls.held_call_results(),
            echo,
            run.metrics,
            *history,
            *held,
            *self._mutations.digests.held(),
            *self._digest_carry.held(),
        ]

        def foreign(name: str) -> bool:
            return name in hidden or is_history_name(name)

        def cut_short(links: list) -> list:
            # Cut short: an output may hold what any value the statement read
            # holds (``head = points[:1000]``, ``list(points)``), and unlinked,
            # a write through it left a cached read of the input below
            # answering with the old content. Linked to each of them, such a
            # write moves it on: a needless miss at worst (`_view_bases_of`).
            read = {
                other
                for other in run.inputs
                if other in user_ns
                and other not in names
                and not foreign(other)
                and not is_value(user_ns[other], value_types)
            }
            if not read:
                return links
            # Unless an output is shown to share no object with anything but
            # the names bound to it (`held_only_by_names`): the counts a loop
            # fills (``trans_count[i, j] += 1``) hold no part of the sessions
            # it read, and linked to them, each run of the loop moved the
            # sessions on and the cell below rebuilt them. A value it read
            # shown so holds no part of an output either, unless an output
            # is bound to it: ``time_intervals``, a list of tuples of numbers
            # a loop over the sessions read and checked as a group of its
            # own, was linked to the loop's ``actions``, and its next
            # ``append`` moved the sessions on. One read of the heap for all.
            proven = names_holding_alone([*names, *sorted(read)], user_ns, [captured_vars, *cash_held])
            read = {other for other in read if other not in proven or not proven[other].isdisjoint(outputs)}
            alone = {name: proven[name] for name in names if name in proven}
            if not alone:
                return [*links, (outputs, read)]
            kept = [(frozenset(owners) - set(alone), holders) for owners, holders in links]
            kept = [(owners, holders) for owners, holders in kept if owners and holders]
            kept += [([name], set(bound) - {name}) for name, bound in alone.items() if set(bound) - {name}]
            rest = [name for name in outputs if name not in alone]
            return [*kept, (rest, read)] if rest else kept

        budget = share_check_budget(cost)

        def by_owner(links: list) -> list:
            # A round of the check links every output it found held to every
            # variable holding one of them: ``train_dl`` and ``test_dl``
            # handed to one loop were each linked to both datasets, and a
            # change taken through ``train_dl`` moved ``test_data``. One
            # holder is no proof either: a loop's ``model``, held by
            # ``models``, and ``y_train``, the base of a view, went as one
            # link, and each fit that changed ``models`` moved ``y_train``,
            # so a cell reading only the data ran the loop again. Asked
            # of each output alone, the check names the variables sharing
            # an object with it; when it cannot say, within the same budget,
            # the round's links stand. The same holds for the links found
            # beside a holder that is not a variable.
            coarse = [link for link in links if len(link[0]) > 1]
            if not coarse:
                return links
            owners = sorted(set().union(*(set(link[0]) for link in coarse)))
            fine: list = []
            try:
                for owner in owners:
                    own = GaveUp()
                    # Its links whether or not the owner could be stored
                    # alone: a variable holding it is found all the same.
                    share_group([owner], captured_vars, user_ns, cash_held, named, foreign=foreign, gave_up=own)
                    if not own.complete:
                        return links
                    fine += own.links
            except WalkBudgetExceeded:
                return links
            return [link for link in links if len(link[0]) <= 1] + fine

        def widened(links: list) -> list:
            # Each link's owners and every output sharing an object with
            # them (`owners_sharing`); all of them when that is cut short.
            try:
                with walk_budget(budget):
                    return owners_sharing(links, {name: captured_vars[name] for name in names})
            except WalkBudgetExceeded:
                return [(frozenset(names) | owners, holders) for owners, holders in links]

        if run.share_gave_up is not None:
            links, complete = widened(list(run.share_gave_up.links)), run.share_gave_up.complete
            return (links if complete else cut_short(links)), complete
        timed_out = run.share_unchecked or self._given_up_again(run, captured_vars, names)
        if not timed_out:
            self._share_giveups.forget(names)
            try:
                gave_up = GaveUp()
                with walk_budget(budget):
                    # The holders it returns are dropped at once: kept in a
                    # local, each of their objects had one reference more,
                    # and `by_owner` asking the check again of one owner
                    # found it held by something no variable is and
                    # searched the heap for it.
                    shared = share_group(
                        names, captured_vars, user_ns, cash_held, named, foreign=foreign, gave_up=gave_up
                    )[1]
                if not shared:
                    # Each name with the holders found for it, not every
                    # output with every holder: a block checks many names.
                    return by_owner(list(gave_up.links)), True
                # A holder that is not a variable (a library's cache, a
                # closure, a function's defaults): the variables found beside
                # it, not a search from the outputs up, which would climb
                # through the library until its budget ran out.
                links = widened(by_owner(list(gave_up.links)))
                return (links if gave_up.complete else cut_short(links)), gave_up.complete
            except WalkBudgetExceeded:
                timed_out = True
        found_names, complete = referring_names(
            [captured_vars[name] for name in names],
            user_ns,
            max(budget, self._fallback_seconds(run, fallback_floor)),
            skip_name=lambda name: foreign(name) or name in names,
            ignore=[captured_vars, run.metrics, echo, *cash_held],
        )
        if len(names) == 1 and found_names:
            # Taken again for the same objects (`ShareGiveUps`).
            self._share_giveups.note(
                names[0], captured_vars[names[0]], {name: user_ns[name] for name in found_names if name in user_ns}
            )
        elif len(names) == 1 and not complete:
            # Cut short before it found them again: the holders the last
            # give-up found still stand, as long as nothing else moved.
            self._share_giveups.keep(names[0], captured_vars[names[0]])
        else:
            self._share_giveups.forget(names)
        links = [(outputs, found_names)]
        # The search up finds what holds the outputs, not what they hold:
        # ``box = Box(BIG)`` with ``box`` holding ``BIG`` in a pandas object
        # was left unlinked when the check ran out of time, and a change to
        # ``BIG`` served ``box.total()`` from before. What the statement read
        # is linked too, as when the search is cut short.
        return (links if complete and not timed_out else cut_short(links)), complete

    def _fallback_seconds(self, run: StatementRun, fallback_floor: float) -> float:
        """How long the search from the outputs up (`referring_names`) may
        take: *fallback_floor*, or less when *run*'s analysis budget has
        less left (`analysis_budget`). The share check is the last of the
        analyses of a statement and draws on the same budget: a search that
        gives up says so (NOTEBOOK-SHARE-UNCHECKED), as one past its floor
        does."""
        left = self._budget_left(run)
        if left is None:
            return fallback_floor
        return min(fallback_floor, left.seconds)

    def _view_bases_of(
        self, outputs: list[str], captured_vars: dict[str, Any], cost: float, inputs: Collection[str] = frozenset()
    ) -> tuple[list[tuple[Iterable[str], set[str]]], bool]:
        """``(links, complete)``: each output with the variables bound to an
        array a numpy view in it sits on (`view_base_names`), or whose data
        shares memory with it across libraries (`borrowed_memory_names`:
        ``s = pl.Series(arr)``; for a polars LazyFrame, the *inputs* it may
        keep its data in, `lazy_frame_sources`), within the share check's
        budget. Those it holds only read-only views of are linked one way
        here (`read_only_view_homes`), whether or not the statement is
        stored."""
        if loaded_module("numpy") is None:
            return [], True
        user_ns = self.shell.user_ns
        hidden = attribute_or(self.shell, "user_ns_hidden", None) or {}
        links: list[tuple[Iterable[str], set[str]]] = []

        def skip_name(other: str) -> bool:
            return other in hidden or is_history_name(other)

        done = 0
        try:
            with walk_budget(share_check_budget(cost)):
                for name in outputs:
                    try:
                        found = view_base_names([captured_vars[name]], user_ns, skip_name=skip_name)
                    except ViewBasesCutShort as cut:
                        # What it found before the budget ran out stays linked.
                        if cut.names - {name}:
                            links.append(([name], cut.names - {name}))
                        raise
                    found |= borrowed_memory_names(
                        [captured_vars[name]], user_ns, skip_name=skip_name, containers=inputs
                    )
                    found |= lazy_frame_sources([captured_vars[name]], inputs, user_ns)
                    found.discard(name)
                    # Data the output holds only read-only views of is
                    # linked one way: a write to ``y`` reaches the fitted
                    # model holding ``y.to_numpy()``, nothing reaches back.
                    one_way = read_only_view_homes(captured_vars[name], user_ns, inputs) & found if found else set()
                    if one_way:
                        link_memory_homes(self.tracking_state.derivation_edges, one_way, [name])
                    if found - one_way:
                        links.append(([name], found - one_way))
                    done += 1
        except WalkBudgetExceeded:
            # Out of time: an output not looked at may sit on the memory of
            # any value the statement read (``s = pl.Series(arr)`` on a busy
            # machine), and unlinked, a write to it left what was cached from
            # the output answering with the old data. Linked to each of them,
            # such a write moves it on: a needless miss at worst.
            readable = {
                other
                for other in inputs
                if other in user_ns and not skip_name(other) and _may_hold_memory(user_ns[other])
            }
            for name in outputs[done:]:
                if readable - {name}:
                    links.append(([name], readable - {name}))
            return links, False
        return links, True

    def _unlink_what_shares_nothing(self, run: StatementRun, cost: float = 0.0) -> None:
        """Drop the edges of the closures and the notebook's objects *run*
        called through to what they share nothing with any more.

        ``draw, rebind = make(BIG)`` links both to ``BIG``; ``rebind([0])``
        then rebinds the cell they share, and binds no name, so the edges
        stayed, and ``BIG.append(...)`` moved ``draw`` on and re-ran its
        readers. Each edge of such a name to a container, a function or an
        object of the notebook's is asked again (`holds_part_of`), within the
        share check's budget; any other kind of partner (a class, a frame) is
        left linked, as is everything once the budget is spent. The dropped
        edges go into the statement's share record (`unlink`).
        """
        if run.tree is None or is_control_body(run.code):
            return
        self.unlink_what_shares_nothing(run.tree, cost)

    def unlink_what_shares_nothing(self, tree: ast.AST, cost: float = 0.0) -> None:
        """`_unlink_what_shares_nothing` for the statement parsed as *tree*: a
        loop or a branch asks once it has run as a whole, as its body's
        statements do not (``for f in [rebind]: f([0])``)."""
        user_ns = self.shell.user_ns
        edges = self.tracking_state.derivation_edges
        bound = bound_names(tree) or set()
        called: set[str] = set()
        for node in walk_tree(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and _a_closure(user_ns.get(func.id)):
                called.add(func.id)
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if _notebook_object(user_ns.get(func.value.id)):
                    called.add(func.value.id)
        # The closures of the same factory share their cells: ``draw``
        # holds ``BIG`` through the cell ``rebind`` rebound.
        cells = {id(cell) for name in called if _a_closure(user_ns.get(name)) for cell in user_ns[name].__closure__}
        if cells:
            called |= {
                name
                for name, value in list(user_ns.items())
                if _a_closure(value) and any(id(cell) in cells for cell in value.__closure__)
            }
        partners: dict[str, set[str]] = {}
        for src, targets in edges.items():
            for dst in targets:
                if src in called:
                    partners.setdefault(src, set()).add(dst)
                if dst in called:
                    partners.setdefault(dst, set()).add(src)
        if not partners.keys() - bound:
            return
        value_types = VALUE_TYPES + library_value_types()
        try:
            with walk_budget(share_check_budget(cost)):
                for name in sorted(partners.keys() - bound):
                    for partner in sorted(partners[name] - bound):
                        value, other = user_ns.get(name, _ABSENT), user_ns.get(partner, _ABSENT)
                        if other is _ABSENT or value is _ABSENT or not _rechecked_partner(other):
                            continue
                        check_walk_budget()
                        if holds_part_of(value, [other]) or holds_part_of(other, [value]):
                            continue
                        # Neither holds part of the other as far as it reads:
                        # dropped only when it reads all of both.
                        if _read_through(value, value_types) and _read_through(other, value_types):
                            unlink(edges, name, partner)
        except WalkBudgetExceeded:
            pass  # what is left unasked stays linked

    def _class_states_around(self, run: StatementRun) -> dict[str, tuple | None] | None:
        """Before *run* executes: the state of each class with state its
        method calls can reach (`_classes_with_state`, `_class_state`), for
        `_link_inputs_kept_by` to tell a class it changed from one it found
        already keeping a value. A class it defines can change the classes
        it derives from too (``__init_subclass__`` registering it): theirs
        are taken as well. None when it calls no method and defines no class."""
        if run.tree is None or is_control_body(run.code):
            return None
        user_ns = self.shell.user_ns
        bases = _defined_class_bases(run.tree, user_ns)
        if not bases and not _calls_a_method(run.tree):
            return None
        value_types = VALUE_TYPES + library_value_types()
        around, unread = _classes_with_state(
            [user_ns[name] for name in run.inputs if name in user_ns] if _calls_a_method(run.tree) else [],
            user_ns,
            value_types,
        )
        # Each, an empty ``registry = []`` too: what the new class's
        # creation puts there is not known before it runs.
        named = {id(value): name for name, value in user_ns.items() if instance_of(value, type)}
        derived = {named[id(cls)] for base in bases for cls in class_mro(base) if id(cls) in named}
        if unread:
            # Past the items read, any class with state may be the one the
            # call reaches (`_link_inputs_kept_by`): each one's state now,
            # to tell the classes it changed from those it left alone.
            around.update((name, set()) for name in named.values() if _has_class_state(user_ns[name], value_types))
        elif run.walked & run.inputs:
            # A loop changing the items it walks may leave them holding more
            # than the read reaches (``for est in estimators: est.fit(X, y)``:
            # two unfitted forests before, two hundred trees after), so the
            # read gives up only afterwards: without each state taken now,
            # every class with state of the notebook read as one it may have
            # changed. Compared only if that read gives up.
            spare = {
                name
                for name in named.values()
                if name not in around and name not in derived and _has_class_state(user_ns[name], value_types)
            }
            run.class_state_spare = frozenset(spare)
            around.update((name, set()) for name in spare)
        return {name: _class_state(user_ns[name]) for name in set(around) | derived}

    def _warn_classes_unread(self, run: StatementRun) -> None:
        """Warn, once per statement, that it runs every time because the
        classes its method calls reach could not all be read
        (``NOTEBOOK-SHARE-UNCHECKED``)."""
        if run.source_hash in self._share_unchecked_warned:
            return
        self._share_unchecked_warned.add(run.source_hash)
        what = (
            f"`{run.code.strip().splitlines()[0][:80]}` calls a method and reads a list or dict holding more "
            "objects, or more levels, than cash reads, so it cannot tell which class may keep what it hands on. "
            "It runs every time instead of being served."
        )
        fix = "nothing, if it is fast enough; otherwise call the method on the object by a name of its own."
        log_diagnostic(logger, "NOTEBOOK-SHARE-UNCHECKED", what, fix)
        from cash.notebook.ipython.cell_count import running_cell_count  # the ipython package imports this one

        location = ("<cash>", running_cell_count(self.shell))
        warn_diagnostic(CashWarning, "NOTEBOOK-SHARE-UNCHECKED", what, fix, location=location)

    def _forget_holders_of_replaced_classes(self, run: StatementRun, cost: float = 0.0) -> None:
        """Forget the lineage of every variable holding an object of a class
        *run* defined anew (`forget_variable`).

        ``boxes['s'] = SBox()`` holds an object of the ``SBox`` the class
        cell made before it ran again; the new class has the old one's
        lineage, so the cell that built ``boxes`` would be skipped, and
        ``boxes['s'].hold(d)`` would add to the old class's list while
        ``SBox.held`` stays empty, where a run from the top makes the object
        of the new class. Without a lineage, the cell building it runs again
        and what reads it runs uncached until it does. When the climb to the
        variables is cut short (`referring_names`), every variable that holds
        an object is forgotten, and NOTEBOOK-SHARE-UNCHECKED says why.
        """
        user_ns = self.shell.user_ns
        replaced = [cls for name, cls in run.classes_before.items() if user_ns.get(name) is not cls]
        run.classes_before = {}
        if not replaced:
            return
        # IPython's own names (``Out``, ``_12``, ``get_ipython``) are not
        # looked at, nor is the climb taken through its output history: a
        # displayed object is held there, and from there the climb went on
        # through the shell until it ran out of time, every time (E16's
        # ``class Runs``). Forgetting them rebuilds nothing.
        history, named_history = output_history(user_ns, self.shell)
        hidden = attribute_or(self.shell, "user_ns_hidden", None) or {}
        missing = object()

        def skip_name(name: str) -> bool:
            value = user_ns.get(name)
            return instance_of(value, type) or hidden.get(name, missing) is value or is_history_name(name)

        complete = not heap_unreadable()
        names: set[str] = set()
        # Searched for once, each search of the heap taking as long as a
        # level of the climb, and kept until the walk is done: an id of an
        # object let go may be another's by then.
        instances: list[Any] | None = None
        if complete:
            try:
                instances = _instances_of(replaced)
                if not instances:
                    return
                names, complete = referring_names(
                    instances,
                    user_ns,
                    share_check_budget(cost),
                    skip_name=skip_name,
                    ignore=[
                        replaced,
                        run.metrics,
                        *memory_backend.held_entries(attribute_or(self.cash_instance, "backend", None)),
                        *history,
                        hidden,
                        *(mapping for mapping, _name in named_history),
                    ],
                )
            except Exception:  # fails closed: an object of the user's raised: as if cut short
                logger.debug("[CLASS] holder search failed", exc_info=True)
                names, complete = set(), False
        if not complete:
            # Down from the variables instead, every one of them at once.
            try:
                if instances is None:
                    instances = _instances_of(replaced)
                down = names_reaching(set(map(id, instances)), user_ns, skip_name=skip_name)
            except Exception:  # fails closed: an object of the user's raised: as if cut short
                logger.debug("[CLASS] holder walk failed", exc_info=True)
                down = None
            if down is not None:
                names, complete = down, True
        instances = None
        if not complete:
            value_types = VALUE_TYPES + library_value_types()
            names = {
                name
                for name, value in list(user_ns.items())
                if not name.startswith("_")
                and not is_value(value, value_types)
                and not instance_of(value, (type, types.ModuleType, types.FunctionType))
            }
            self._warn_holders_unfound(run, sorted(class_name(cls) for cls in replaced), cost)
        for name in names:
            self.forget_variable(name)

    def check_served_writes(self, code: str | None = None) -> None:
        """Warn NOTEBOOK-SERVED-VIEW when a write since the last check left
        an array of a served table behind (`ServedFrameWrites`): after the
        statement *code* ran, and with None at the end of a cell."""
        from cash.notebook.ipython.cell_count import running_cell_count  # the ipython package imports this one

        self._served_writes.check(self.shell.user_ns, code, ("<cash>", running_cell_count(self.shell)))

    def end_cell_served_writes(self) -> None:
        """The cell's last `check_served_writes`; later writes, made between
        cells or with cash off, warn where they are made."""
        try:
            self.check_served_writes()
        finally:
            self._served_writes.cell_ends()

    def _warn_holders_unfound(self, run: StatementRun, classes: list[str], cost: float) -> None:
        """Warn (``NOTEBOOK-SHARE-UNCHECKED``) that the variables holding an
        object of a class defined anew were not all found, so every variable
        holding an object is rebuilt."""
        if run.source_hash in self._share_unchecked_warned:
            return
        self._share_unchecked_warned.add(run.source_hash)
        listed = ", ".join(f"'{name}'" for name in classes)
        if heap_unreadable():
            within = f": Python {_PYTHON} with asyncio loaded cannot read what holds an object"
        else:
            within = f" within {share_check_budget(cost):.1f}s"
        what = (
            f"cash could not find every variable holding an object of the class {listed} defined before this "
            f"cell ran again{within}. The cells that build any variable holding an object re-run, as they "
            "would in a run from the top."
        )
        fix = "nothing to do; re-run the cells that make objects of the class right after it if they are slow."
        log_diagnostic(logger, "NOTEBOOK-SHARE-UNCHECKED", what, fix)
        from cash.notebook.ipython.cell_count import running_cell_count  # the ipython package imports this one

        location = ("<cash>", running_cell_count(self.shell))
        warn_diagnostic(CashWarning, "NOTEBOOK-SHARE-UNCHECKED", what, fix, location=location)

    def _warn_memo_unread(self, run: StatementRun, did: str) -> None:
        """Warn, once per statement, that it runs every time because a
        helper memo it filled or read holds more answers than cash checks
        (``NOTEBOOK-MEMO-UNREAD``): only the badge said so, and the cell
        was just slow. *did*: what it did to which memo, as `helper_memos.used`
        words it (``"fills the helper memo f, which holds 5,000 answers"``)."""
        if run.source_hash in self._memo_unread_warned:
            return
        self._memo_unread_warned.add(run.source_hash)
        what = (
            f"this statement {did}; cash checks a memo of up to "
            f"{helper_memos.MAX_KEYED:,} answers, so this statement runs every time."
        )
        fix = (
            f"keep the memo smaller (functools.lru_cache(maxsize={helper_memos.MAX_KEYED}) or less), "
            "or cache the helper with @cash.cache instead of functools."
        )
        log_diagnostic(logger, "NOTEBOOK-MEMO-UNREAD", what, fix)
        from cash.notebook.ipython.cell_count import running_cell_count  # the ipython package imports this one

        location = ("<cash>", running_cell_count(self.shell))
        warn_diagnostic(CashWarning, "NOTEBOOK-MEMO-UNREAD", what, fix, location=location)

    def _warn_memo_answer_held(self, run: StatementRun) -> None:
        """Warn, once per statement, that it runs every time because an answer
        it put into a helper memo is held outside what its entry stores
        (``NOTEBOOK-MEMO-SHARED``): served, the memo would get a copy, and a
        change through that holder would not reach it."""
        if run.source_hash in self._memo_unread_warned:
            return
        self._memo_unread_warned.add(run.source_hash)
        what = (
            "this statement filled a functools.cache memo with an answer that another variable or object "
            "holds too; cash would put a copy into the memo, so this statement runs every time."
        )
        fix = "return a new object from the memoised helper, or copy the answer before keeping it elsewhere."
        log_diagnostic(logger, "NOTEBOOK-MEMO-SHARED", what, fix)
        from cash.notebook.ipython.cell_count import running_cell_count  # the ipython package imports this one

        location = ("<cash>", running_cell_count(self.shell))
        warn_diagnostic(CashWarning, "NOTEBOOK-MEMO-SHARED", what, fix, location=location)

    def _warn_callable_unread(self, run: StatementRun, why: str) -> None:
        """Warn, once per statement, that it runs every time because a
        callable it calls or hands over cannot be read (``NOTEBOOK-CALLABLE-UNREAD``)."""
        if run.source_hash in self._callable_unread_warned:
            return
        self._callable_unread_warned.add(run.source_hash)
        what = f"this statement runs every time, uncached: {why}, so what it changes is unknown."
        fix = "hand over a function defined in the notebook or in a module, by its name, so cash can read its source."
        log_diagnostic(logger, "NOTEBOOK-CALLABLE-UNREAD", what, fix)
        from cash.notebook.ipython.cell_count import running_cell_count  # the ipython package imports this one

        location = ("<cash>", running_cell_count(self.shell))
        warn_diagnostic(CashWarning, "NOTEBOOK-CALLABLE-UNREAD", what, fix, location=location)

    def _warn_share_unchecked(self, run: StatementRun, outputs: list[str], cost: float) -> None:
        """Warn, once per statement, that the variables sharing an object
        with *outputs* may not all be known (``NOTEBOOK-SHARE-UNCHECKED``)."""
        if run.source_hash in self._share_unchecked_warned or run.source_hash in self._callable_unread_warned:
            return
        self._share_unchecked_warned.add(run.source_hash)
        listed = ", ".join(f"'{name}'" for name in sorted(outputs))
        if heap_unreadable():
            within = f": Python {_PYTHON} with asyncio loaded cannot read what holds an object"
            upgrade = " Python 3.12.6 or later reads it."
        else:
            within, upgrade = f" within {share_check_budget(cost):.1f}s", ""
        what = (
            f"cash could not find every other variable that holds an object of {listed} or is held in "
            f"one{within}. A later change made in place through such a variable may not re-run the cells "
            f"that read {listed}, or the other way round."
        )
        fix = (
            "if a later cell changes these objects in place through another name, rebind instead "
            f"(x = x + [v]) or re-run the cells that read them yourself.{upgrade}"
        )
        log_diagnostic(logger, "NOTEBOOK-SHARE-UNCHECKED", what, fix)
        # At the cell, as cash's other notebook warnings are: with no
        # location the nearest frame outside cash is ipykernel's, and it
        # read ``ipkernel.py:460``.
        from cash.notebook.ipython.cell_count import running_cell_count  # the ipython package imports this one

        location = ("<cash>", running_cell_count(self.shell))
        warn_diagnostic(CashWarning, "NOTEBOOK-SHARE-UNCHECKED", what, fix, location=location)

    def _warn_scalar_copies(self, run: StatementRun) -> None:
        """*run* set the first attribute on a pandas scalar this session,
        after an entry stored while they were values was restored: a value
        restored then may hold a copy of the object, which the attribute
        does not reach until it runs again (``NOTEBOOK-SHARE-UNCHECKED``),
        named here. From here on, such entries run."""
        restored = sorted(self._restored_scalar_values)
        names = ", ".join(f"'{name}'" for name in restored[:5]) + (
            f" and {len(restored) - 5} more" if len(restored) > 5 else ""
        )
        what = (
            f"{names}, restored earlier in this session, may hold a copy of the pandas Timestamp, Timedelta, "
            "Period, NaT or NA this statement set an attribute on, and so not show that attribute."
        )
        fix = "run the notebook again from the top (Run All), which puts it right."
        log_diagnostic(logger, "NOTEBOOK-SHARE-UNCHECKED", what, fix)
        from cash.notebook.ipython.cell_count import running_cell_count  # the ipython package imports this one

        location = ("<cash>", running_cell_count(self.shell))
        warn_diagnostic(CashWarning, "NOTEBOOK-SHARE-UNCHECKED", what, fix, location=location)

    def _warn_identity_held(self, run: StatementRun, held: IdentityHeld) -> None:
        """Warn, once per statement, that a value it binds finds another
        object by identity, so it re-runs (``NOTEBOOK-IDENTITY-HELD``)."""
        if run.source_hash in self._identity_held_warned:
            return
        self._identity_held_warned.add(run.source_hash)
        what = held.what or (
            f"'{held.name}' holds {held.kind} of an object it does not hold itself. Restored from the cache, "
            "it would find another object, or none, so this statement runs every time instead."
        )
        fix = (
            "keep the object itself rather than a weak reference or its id(), or build the registry in the "
            "cell that builds the objects it points at."
        )
        log_diagnostic(logger, "NOTEBOOK-IDENTITY-HELD", what, fix)
        from cash.notebook.ipython.cell_count import running_cell_count  # the ipython package imports this one

        location = ("<cash>", running_cell_count(self.shell))
        warn_diagnostic(CashWarning, "NOTEBOOK-IDENTITY-HELD", what, fix, location=location)

    def _move_what_reducers_wrote(self, run: StatementRun) -> None:
        """Move on the variables a reducer of the user's could have written,
        when one that writes ran in a pickle of cash's while *run*'s
        statement was processed (`reducer_writes`): ``__reduce__`` doing
        ``df.at[3, 'o'] = ...`` changes ``df``, which no statement named,
        and a reader of ``df`` below would be served what it read before.
        Each moves to a lineage carrying its content now, so a reader
        misses when the write changed it and hits when it did not. Every
        variable moves when the code's reach cannot be read. Warned
        (``NOTEBOOK-REDUCE-WROTE``), naming the class."""
        refused = reducer_writes.refused_since(run.reducer_mark)
        # Read before the refusal's warning moves the mark on: a reducer a
        # ``@cash.cache`` call ran (`kept_state.reducers_run`) wrote all the
        # same, in the statement whose own pickle refused it.
        found = reducer_writes.writers(run.reducer_mark)
        user_ns = self.shell.user_ns
        names = reducer_writes.reach(found, user_ns) if found else set()
        if names is not None and not names:
            # It writes nothing of the notebook's (`reducer_writes.writes_into`).
            if refused:
                self._warn_reducer_refused(run, refused)
            run.reducer_mark = reducer_writes.runs_now()
            return
        # It ran and wrote, so the warning below says what it changed; that
        # the statement's own pickle refused it (a ``@cash.cache`` call's
        # ran it) is the same statement not stored.
        lineages = self.tracking_state.variable_lineage
        moved = set(lineages) if names is None else names
        moved = {name for name in moved if name in lineages and name in user_ns}
        for name in sorted(moved):
            value = user_ns[name]
            try:
                content = no_cache_value_digest(value)
            except Exception:  # noqa: BLE001 - fails closed: a value that cannot be read moves to one of its own
                content = "fresh:" + secrets.token_hex(16)
            lineage = hashlib.sha256(f"reduce-wrote:{lineages[name]}:{content}".encode()).hexdigest()
            self.tracking_state.lineage.record(name, lineage, value=value)
            # Its session hash follows: the value now is the one a later cell
            # starts from (`StaleValueGuard`).
            self.lineage_builder.note_content_hash(self.tracking_state, name, value, lineage)
        if moved:
            self.lineage_builder.replay_derivation_bumps(self.tracking_state, moved, set(), code=run.code)
        # What the reads above ran is this statement's too, and moved nothing more.
        run.reducer_mark = reducer_writes.runs_now()
        classes = ", ".join(sorted({writer.name for writer in found}))
        what = (
            f"cash pickled a value of {classes} to hash or store it, and its own "
            f"__reduce__ or __getstate__ changes other values: "
            + ("every variable" if names is None else ", ".join(sorted(moved)) or "nothing tracked")
            + " counted as changed, and the statement was not stored"
        )
        fix = (
            "Have the class's __reduce__ / __getstate__ only read: change other "
            "values in the statement that needs them instead"
        )
        warn_diagnostic(CashWarning, "NOTEBOOK-REDUCE-WROTE", what, fix)

    @staticmethod
    def _warn_reducer_refused(run: StatementRun, classes: list[str]) -> None:
        """Warn that cash did not run the writing reducers of *classes*
        (`reducer_writes.refuses`), so *run*'s statement was not stored."""
        run.reducer_mark = reducer_writes.runs_now()
        what = (
            f"a value of {', '.join(dict.fromkeys(classes))} has a __reduce__ or __getstate__ that changes "
            "other values, so cash did not pickle it: the statement was not stored, and runs again next time"
        )
        fix = (
            "Have the class's __reduce__ / __getstate__ only read: change other "
            "values in the statement that needs them instead"
        )
        warn_diagnostic(CashWarning, "NOTEBOOK-REDUCE-WROTE", what, fix)

    def _move_holders(self, run: StatementRun, metadata: StatementCacheMetadata | None) -> set[str]:
        """Move on the lineages of the variables *metadata*'s entry stores
        with its outputs (`held_lineage`), as a hit of it does, once the entry
        holds them; and record that for the simulation (``held_with``).

        Only for an entry with its value: the simulation moves them on where
        it sees the entry, and a metadata-only record carries none, nor is it
        kept by every backend. And only when the run changed their object in
        place (``holders_moved``): ``report = {'totals': totals}`` leaves
        ``totals`` as it was, and moving it would change the key of the very
        statement that reads it, on every run. A run that moves none leaves
        them where they are, as it always did, and the record says so: the
        entry another run left may still name some.
        """
        cache_key = run.cache_key
        holders = None
        if metadata is not None and metadata.storage and not metadata.metadata_only and metadata.holders_moved:
            holders = metadata.holders
        if holders or run.entry_holders or cache_key in self.tracking_state.held_with:
            self.tracking_state.held_with[cache_key] = dict(holders or {})
        if not holders:
            return set()
        for name in run.holders_unchanged & set(holders):
            keep_held_lineage(name, holders[name], cache_key)
        for name, before in holders.items():
            # One this run saw change moves on, whatever an earlier run of
            # the statement saw (a kept alias). One it has no digest of moves
            # as the simulation moves it, by the alias: else whether it moved
            # turned on whether the digests finished in time.
            apply_held_var(
                self.tracking_state,
                name,
                self.shell.user_ns.get(name),
                held_lineage(name, before, cache_key, resolve=name not in run.holders_changed),
                compute_hash=self.compute_hash,
            )
        return set(holders)

    def _anchor_homes(
        self,
        run: StatementRun,
        homes: dict[int, str],
        anchors: dict[str, Any],
        memory: set[str],
        holders: Mapping[str, Any],
    ) -> str | None:
        """Hold *homes*, the variables whose data a numpy view in *run*'s
        outputs sits on, as anchors: the entry stores where each view sits
        (`memory_home`), and a hit builds it on the live data again when the
        bytes there are the ones stored (`MEMORY_HOME`). *memory* gets the
        ones that are no anchor of their own. The refusal when the statement
        bound or changed one, or it is stored with the outputs (*holders*):
        a copy then, which the views would not sit on."""
        user_ns = self.shell.user_ns
        names = set(homes.values())
        for name in sorted(names):
            if name in run.outputs or name in holders or name not in run.inputs or name not in user_ns:
                return (
                    f"Live-alias object: an output holds a view of '{name}', which the statement "
                    "changed; re-derived from live base, not cached."
                )
        for name in names - set(anchors):
            anchors[name] = user_ns[name]
            memory.add(name)
        return None

    def _anchorable(self, run: StatementRun) -> Callable[[str], bool]:
        """Whether a variable holding an object of *run*'s outputs can be
        their anchor (`share_group`): not an output, and with the content it
        had when its lineage was last recorded, by a content digest a restore
        can check again (`anchors`)."""
        session = self.tracking_state.current_session_hashes
        lineage = self.tracking_state.variable_lineage
        user_ns = self.shell.user_ns

        def anchorable(name: str) -> bool:
            if name in run.outputs or name not in user_ns:
                return False
            before = session.get(name)
            if before is None:
                return False
            if before == lineage.get(name):
                return self._view_anchor_digest(run, name) is not None
            digests = anchor_digests({name: user_ns[name]}, self.compute_hash)
            return digests is not None and digests[name] == before

        return anchorable

    def _anchor_memory_apart(
        self, run: StatementRun, captured_vars: dict[str, Any], anchors: Mapping[str, Any], holders: Mapping[str, Any]
    ) -> str | None:
        """The refusal when a restore of *run*'s outputs would not give back
        an array anchor (`_view_anchor_digest`) everywhere they hold its
        memory (`array_memory_held_apart`): a k-d tree in a
        ``KNeighborsClassifier`` keeps the data it was fitted on, beside
        ``_fit_X``, which is the anchor. Asked once per refusal streak, as
        the share check is (`_refused_again`)."""
        arrays = {name: obj for name, obj in anchors.items() if run.view_anchor_digests.get(name)}
        if not arrays:
            return None
        values = {name: captured_vars[name] for name in run.outputs if name in captured_vars}
        values.update(holders)
        name = array_memory_held_apart(values, anchors, homes=[name for name in anchors if name in run.inputs])
        if name is None:
            return None
        return (
            f"Live-alias object: an output holds the memory of '{name}' in a part a restore would copy "
            "or could not rebuild around it; re-derived from live base, not cached."
        )

    @staticmethod
    def _holder_memory_apart(
        captured_vars: dict[str, Any], outputs: Iterable[str], holders: Mapping[str, Any]
    ) -> str | None:
        """The refusal when a numpy array a variable holds, stored with the
        outputs as their holder (`_take_holders`), has its memory held in a
        part of them a pickle round trip copies or cash cannot read: as
        for an anchor (`_anchor_memory_apart`). ``model = M().fit(X)``
        keeping ``X`` and a ``cKDTree(X)`` over it: restored together,
        ``model.X_`` is ``X`` again, but the tree sits on a copy, and a
        write to ``X`` no longer reaches it. (Where the tree holds a view
        of ``X``, ``X`` is an anchor and asked so; where it holds ``X``
        itself, as some SciPy builds do, ``X`` was a holder, and served.)"""
        arrays = {name: obj for name, obj in holders.items() if class_name(type(obj)) == "ndarray"}
        if not arrays:
            return None
        values = {name: captured_vars[name] for name in outputs if name in captured_vars}
        name = array_memory_held_apart(values, arrays)
        if name is None:
            return None
        return (
            f"Live-alias object: an output holds the memory of '{name}' in a part a restore would copy "
            "or could not rebuild around it; re-derived from live base, not cached."
        )

    def _view_anchor_digest(self, run: StatementRun, name: str) -> str | None:
        """The digest of *name*'s content when it can be an anchor checked by
        it (`array_digest`): one of *run*'s inputs, a numpy view whose
        lineage stands for its content (its session hash), which the key
        holds. A variable holding an output's object that way is stored as
        an anchor, never with the outputs: a copy of ``X_train = X[:10000]``
        would not sit on ``X``, and a write to either would not reach the
        other. None for any other variable."""
        if name in run.view_anchor_digests:
            return run.view_anchor_digests[name]
        if name not in run.inputs:
            return None
        value = self.shell.user_ns.get(name)
        if attribute_or(value, "base", None) is None:
            return None
        tracking = self.tracking_state
        if tracking.current_session_hashes.get(name) != tracking.variable_lineage.get(name):
            return None
        # Taken once a store, and timed: a hit takes it again to check the
        # anchor, which the store weighs with the restore (`_refusal`).
        start = _perf_counter()
        digest = run.view_anchor_digests[name] = array_digest(value)
        run.view_anchor_seconds[name] = _perf_counter() - start
        return digest

    def _holder_digests(self, run: StatementRun) -> dict[str, str]:
        """Before *run* executes: the in-place-edit digest of each variable
        known to share an object with what it may change in place -- an
        output or receiver bound before it (``bound_before``), by the edges
        the share checks recorded (``shared_object_partners``) -- for
        `_unchanged_holders` to compare with after.

        Not a variable holding the very object the statement may change
        (`_holds_one_of`): that one moves with it. Each object digested once
        (``b = a``). Within `_holder_digest_budget` in all: one not digested
        by then is left out, and moves on as a holder as before. A variable
        no edge links is not looked for: it moves.

        A digest the statement before took after it ran stands for one taken
        now, when nothing can have run between (`DigestCarry`).
        """
        try:
            return self._take_holder_digests(run)
        finally:
            self._digest_carry.end_before()

    def _take_holder_digests(self, run: StatementRun) -> dict[str, str]:
        self._costly_digests.begin()
        if not run.bound_before or self.compute_hash is None:
            return {}
        edges = self.tracking_state.derivation_edges
        lineage = self.tracking_state.variable_lineage
        user_ns = self.shell.user_ns
        names: set[str] = set()
        for name in run.bound_before:
            names |= shared_object_partners(edges, name)
        present = sorted(name for name in names - run.outputs if name in user_ns)
        if not present:
            return {}
        changed = {run.bound_before[name] for name in run.bound_before if name in user_ns}
        digests: dict[str, str] = {}
        by_object: dict[int, str | None] = {}
        run.holder_digest_budget = self._holder_digest_budget(run)
        deadline = _perf_counter() + run.holder_digest_budget
        for name in present:
            value = user_ns[name]
            try:
                if not _may_hold_memory(value) or _changed_by_rebinding_only(value) or _holds_one_of(value, changed):
                    continue
            except Exception:  # noqa: BLE001 - fails closed: a value whose attribute lookups raise: not digested, it moves
                continue
            # Known to run out of time for this object at this lineage: it
            # moves on, as after a digest that ran out (`CostlyDigests`);
            # the digest of a list of 40,000 sessions held by a frame was
            # read past its budget and thrown away each statement.
            if self._costly_digests.known(name, value, lineage.get(name)):
                continue
            if id(value) not in by_object and (carried := self._digest_carry.before(name, value, lineage.get(name))):
                by_object[id(value)] = carried
            if id(value) not in by_object:
                # Remembered only for the first object read, which had the
                # whole budget: not for one left with what others did not use.
                first = not by_object
                out_of_time: list[bool] = []
                by_object[id(value)] = _bounded_fingerprint(
                    value, self.compute_hash, deadline - _perf_counter(), out_of_time
                )
                if out_of_time and first:
                    self._costly_digests.note(name, value)
            digest = by_object[id(value)]
            if digest is not None:
                digests[name] = digest
        return digests

    def _holder_digest_budget(self, run: StatementRun) -> float:
        """Seconds the digests of *run*'s possible holders may take, each
        way: `HOLDER_DIGEST_FACTOR` of what the statement last took, between
        `HOLDER_DIGEST_FLOOR_S` and `HOLDER_DIGEST_BUDGET_S` (an 11 s
        ensemble fit may spend 1 s on the forests it holds; a 0.02 s
        assignment, 0.1 s)."""
        expected = self._expected_run_time(run.code) or 0.0
        return min(HOLDER_DIGEST_BUDGET_S, max(HOLDER_DIGEST_FLOOR_S, HOLDER_DIGEST_FACTOR * expected))

    def _unchanged_holders(self, run: StatementRun, holders: dict[str, Any]) -> set[str]:
        """The *holders* the statement left as they were: it changed the
        object they share with an output elsewhere (``pre.fit_transform(X)``
        fits ``pre``, not the ``cat_pipeline`` it holds; ``VotingClassifier.fit``
        fits clones of the estimators it holds).

        Known by a content digest only: the in-place-edit digest taken just
        before the statement ran (``holder_digests``) and again now, each
        way within `_holder_digest_budget`; or the session digest of the
        content their lineage was recorded with. A lineage standing in for a
        big value's content, an identity digest, or a digest not finished in
        time says nothing: the holder moves on, as the simulation moves it.

        Those a digest saw change go to ``run.holders_changed``."""
        unchanged, changed = self._digested_unchanged(run, holders)
        session = self.tracking_state.current_session_hashes
        lineage = self.tracking_state.variable_lineage
        for name, value in holders.items():
            if name in unchanged:
                continue
            before = session.get(name)
            if before is None or before == lineage.get(name) or self.compute_hash is None:
                continue
            try:
                after = value_hash.budgeted_hash(value, self.compute_hash)
            except Exception:  # noqa: BLE001 - fails closed: a value that cannot be read moves on
                continue
            if after is None or value_hash.is_identity_fallback_hash(value, after):
                continue
            if after == before:
                unchanged.add(name)
                changed.discard(name)
            else:
                changed.add(name)
        run.holders_changed = changed - unchanged
        return unchanged

    def _compare_partner_digests(self, run: StatementRun) -> None:
        """Compare each variable *run* digested before it ran
        (`_holder_digests`) and the share check did not already
        (`_unchanged_holders`) with its digest now, within the same budget:
        one left as it was keeps its lineage through the bump of its edges
        (``kept``), one changed moves on (``moved_on``).

        Whether or not the statement is stored. Only a stored one compared
        them, so a share check out of time, which leaves the statement
        unstored, moved every partner on: ``vote.fit(X, y)`` refused for
        it linked ``vote`` with ``X`` and ``y`` (it may hold what it read),
        its next run moved them through that link, and the cell below
        rebuilt everything built on ``X`` -- where a check in time found
        nothing holding them and moved none."""
        if not run.holder_digests:
            return
        user_ns = self.shell.user_ns
        seen = run.holders_unchanged | run.holders_changed
        rest = {name: user_ns[name] for name in run.holder_digests if name in user_ns and name not in seen}
        if not rest:
            return
        unchanged, changed = self._digested_unchanged(run, rest)
        run.holders_unchanged = run.holders_unchanged | unchanged
        run.holders_changed = run.holders_changed | changed

    def _digested_unchanged(self, run: StatementRun, holders: dict[str, Any]) -> tuple[set[str], set[str]]:
        """``(unchanged, changed)``: the *holders* whose in-place-edit digest
        is, or is not, the one taken before *run* executed
        (`_holder_digests`), within the same budget. One not digested both
        times is in neither."""
        if not run.holder_digests or self.compute_hash is None:
            return set(), set()
        carry = self._digest_carry
        if not run.carrying_after:
            # Once per statement: its first look after it ran.
            run.carrying_after = True
            carry.begin_after(self.shell.user_ns, self._thread_reach.still_running())
        unchanged: set[str] = set()
        changed: set[str] = set()
        by_object: dict[int, str | None] = {}
        deadline = _perf_counter() + run.holder_digest_budget
        for name in sorted(holders):
            before = run.holder_digests.get(name)
            if before is None:
                continue
            value = holders[name]
            if id(value) not in by_object:
                by_object[id(value)] = _bounded_fingerprint(value, self.compute_hash, deadline - _perf_counter())
            after = by_object[id(value)]
            if after is not None:
                carry.note_after(name, value, after)
            if after == before:
                unchanged.add(name)
            elif after is not None:
                changed.add(name)
        return unchanged, changed

    def _take_holders(self, run: StatementRun, captured_vars: dict[str, Any], holders: dict[str, Any]) -> str | None:
        """Store *holders*, the variables holding an output's object too, with
        *run*'s outputs (`share_group`); why not, when one has no lineage to
        check a later hit against.

        Not for a loop or branch body (``holders`` is None there): the
        simulation treats the structure as one statement, as it does for
        in-place mutations (`MutationRouting._classify`), and could not move
        a holder's lineage on per body statement.
        """
        lineage = self.tracking_state.variable_lineage
        unknown = sorted(name for name in holders if name not in lineage)
        if unknown:
            names = ", ".join(f"'{n}'" for n in unknown)
            return (
                f"{names} also holds an object of this statement's outputs and has no lineage to check "
                f"a restore against, so the statement re-runs every time"
            )
        run.holders = {name: lineage[name] for name in holders}
        # Only an output that shares an object with them can move them: the
        # list a loop appends to beside a target taken from ``data`` holds
        # nothing of ``data``. Nor does a loop target's object say anything:
        # it is whichever element the last pass took, the same one again
        # when the loop runs again over the same ``data``, which read as
        # ``data`` changed in place on every run of the loop. Nor does that
        # of a name the loop binds anew on each pass and changes in no way
        # (``actions = session['actions']``): bound to the last session's
        # list again, it read as ``sessions`` changed by a loop that only
        # counts what it holds.
        sharing = run.outputs if run.share_owners is None else run.share_owners
        targets = _loop_targets(run.tree) | rebound_only(
            run.tree, self.shell.user_ns, self.tracking_state.variable_lineage
        )
        run.moves_holders = any(
            id(captured_vars[name]) == run.bound_before.get(name)
            for name in sharing
            if name in captured_vars and name not in targets
        )
        if run.moves_holders:
            run.holders_unchanged = self._unchanged_holders(run, holders)
        # By where they hold the outputs' objects, when every place can be
        # set again (`holder_patches`): stored whole, `data` brought along
        # every other frame it holds into each entry. Not after a loop: the
        # objects its target took on earlier passes are not outputs, so a
        # patch would put back the last one and lose what the loop did to the
        # rest (``for r in rows: normalize(r)``).
        patches = None
        if not _is_loop(run.tree):
            patches = holder_patches(
                holders, {name: captured_vars[name] for name in run.outputs if name in captured_vars}
            )
        captured_vars.update(patches if patches is not None else holders)
        return None

    def _writes_through_user_code(self, run: StatementRun) -> bool:
        """Whether the upstream replay takes *run* for a file writer through
        a function of the user's (``FileWriterScheduler._is_file_writer``)
        though no write was seen as it ran: a helper handed to a timer or a
        thread writes after the statement returns (``threading.Timer(1.0,
        save)``). Recorded as run all the same, or the replay took it for an
        edited writer and fired it again before every cell below. Asked only
        of a statement that is not stored, as such a writer never is."""
        if not run.skip_cache or "(" not in run.code:
            return False
        try:
            return statement_calls_user_writer(run.code, self.shell.user_ns, run.tree, appends=False) is not None
        except Exception:  # noqa: BLE001 - fails closed: unjudged: not recorded, so the replay runs it again
            _log_once("could not tell whether %r writes a file through a function of yours", run.code)
            return False

    def _record_file_effects(self, run: StatementRun, execution: StatementExecution) -> None:
        """Record the files *run* wrote and read, for the upstream simulation
        and for a reader after a restart."""
        code = run.code
        # Record executed file-WRITING statements by code text:
        # writes have no variable edge, so the upstream simulation needs this
        # to tell an edited/new writer from one that already ran.
        # A write the code does not spell (``save_chart(kind)``, whose savefig
        # is in the helper) counts too: it was observed (``write_observer``).
        written = self._records.user_written_paths(execution.written_paths)
        if written:
            note_own_writes(self.tracking_state, written, execution.written_lstats)
        try:
            if (
                written
                or any(e.kind == "file_write" for e in run.analysis.side_effects)
                or self._writes_through_user_code(run)
            ):
                self.tracking_state.executed_write_stmt_codes.add(code)
                self.tracking_state.executed_write_input_lineages[code] = run.entry_lineages
                self.tracking_state.executed_write_input_files[code] = self.tracking_state.files_read_into(
                    run.inputs or ()
                )
                if written and keeps_a_write(written, None, execution.appended_paths):
                    self.tracking_state.observed_writer_codes.add(code)
                else:
                    self.tracking_state.observed_writer_codes.discard(code)
                # Persist write provenance so a post-restart isolated reader can
                # tell an already-on-disk writer effect (skip it) from a stale
                # one (re-fire it): ``executed_write_stmt_codes`` is empty after
                # a restart. Not for a loop body statement: the simulation sees
                # the loop, which records its own (ControlStructureProcessor).
                if not is_control_body(code):
                    self._records.persist_write_provenance(code, run.inputs, run.tree, written)
        except AttributeError:
            pass
        if execution.accessed_files:
            self._records.persist_read_provenance(code, execution.accessed_files)
        try:
            self.tracking_state.file_round_trips.after_run(
                run.display_code or code,
                run.source_hash,
                read=execution.accessed_files,
                written=written - execution.appended_paths,
                stale_file=run.stale_file,
                inputs=run.inputs,
                outputs=run.outputs,
                cost=execution.cost,
            )
        except Exception:  # fails closed: a hint never breaks a statement
            logger.log(
                HINT_ERROR_LEVEL,
                "%s could not check %r for a file round trip",
                _LOG_PROCESSOR,
                code[:80],
                exc_info=True,
            )

    def _note_per_item_rerun(self, run: StatementRun, execution: StatementExecution) -> None:
        """Fingerprint the inputs made of rows of a costly statement that was
        just computed, and say so when it ran over mostly unchanged rows
        (``CACHE-PER-ITEM-RERUN``). Advice only."""
        seconds = execution.wall_time - execution.tax
        if seconds < PER_ITEM_MIN_COST_S:
            return
        if is_control_body(run.code):
            # Not checked (the loop owns its body's inputs), but its time
            # pays towards the session's hashing budget.
            self.tracking_state.per_item_reruns.credit(seconds)
            return
        try:
            skip = run.outputs | run.analysis.all_mutated_vars | run.in_place
            user_ns = self.shell.user_ns
            values = {name: user_ns[name] for name in run.inputs - skip if name in user_ns}
            records = self._records
            self.tracking_state.per_item_reruns.after_run(
                run.display_code or run.code,
                run.source_hash,
                values=values,
                lineages=run.entry_lineages,
                seconds=seconds,
                load=records.recorded_row_blocks,
                save=records.persist_row_blocks,
            )
        except Exception:  # fails closed: a hint never breaks a statement
            logger.log(
                HINT_ERROR_LEVEL,
                "%s could not check %r for a per-item rerun",
                _LOG_PROCESSOR,
                run.code[:80],
                exc_info=True,
            )

    def _miss_guarded(self, run: StatementRun, execution: StatementExecution, captured_vars: dict[str, Any]) -> bool:
        """Whether the perpetual-miss guard keeps *run*'s value from being written.

        This statement's key has churned for ``GUARD_AFTER_CONSECUTIVE_CHURN_MISSES``
        runs with zero hits, so serialising it again buys nothing. Routed
        through the SAME metadata-only path as the size-aware skip rather than
        through ``skip_cache``: output lineages must still persist for the
        upstream simulation, and only the value payload is the wasted cost.
        ``force_persist`` (``# @cash:persist`` / ``%cash_persist``) wins -- a
        user who explicitly asks for persistence gets it; the guard is a
        default, not a veto.
        """
        return (
            not run.skip_cache
            and not run.force_persist
            and not self._miss_guard.should_serialise(run.source_hash)
            and not self._store.write_is_cheap(run.outputs, captured_vars, execution.store_cost)
        )

    def _key_a_newly_seen_draw(self, run: StatementRun) -> None:
        """Give *run* the key the next run builds when its execution revealed
        a hidden draw from a seeded RNG module for the first time.

        Its key was built without that module's RNG variable, which the next
        run's key reads (``key_hidden_reads``), so storing the value under it
        would only miss on the next run. The key is built again now with the
        variable: it is the next run's key when everything the first key read
        is as it was (that key, built again now, comes out the same) and the
        statement spells no seed of its own (a seed moves the variable after
        the key read it). Otherwise the write is skipped once
        (:meth:`_skip_a_newly_seen_draw`).
        """
        randomness = self._randomness
        if not randomness.draw_newly_seen or hidden_lineage_writes(run.code) or randomness.helper_seeds(run.code):
            return
        code = run.code
        try:
            effects = statement_effects(
                code,
                run.tree,
                namespace=self.shell.user_ns,
                resolve_source=self.resolve_live_function_source,
                control_body=is_control_body(code),
            )
            inputs = set(effects.inputs) | key_hidden_reads(code, self.tracking_state)
            learnt = {rng_virtual_var(module) for module in randomness.newly_seen_draws}
            outputs = set(effects.outputs)
            before = self._key(code, inputs - learnt, outputs, run.occurrence_index, record=False).cache_key
            if before != run.cache_key:
                return
            next_key = self._key(code, inputs, outputs, run.occurrence_index, record=not run.skip_cache).cache_key
        except Exception:  # fails closed
            logger.debug("%s Could not key %s with its hidden draw", _LOG_PROCESSOR, code[:80], exc_info=True)
            return
        # The streams it drew from move on from the next run's key, as the
        # simulation moves them (`_advance_rng`), stored or not.
        run.rng_advance_key = next_key
        if run.skip_cache:
            return
        run.cache_key = next_key
        run.metrics["cache_key"] = run.cache_key
        randomness.draw_newly_seen = False

    def _skip_a_newly_seen_draw(self, run: StatementRun) -> None:
        """Skip-cache *run* once when its execution revealed a hidden RNG draw
        and :meth:`_key_a_newly_seen_draw` could not key it as the next run will.

        Its key was built without its RNG variable. Writing it creates an
        entry that a later run rebuilds and matches forever: after a kernel
        restart the ledger is empty, the same epoch-free key comes back, and
        the value computed under the OLD seed is restored -- silently, with a
        green badge. Persisting the ledger cannot fix that, because the key is
        consulted before any metadata is read.

        So the write is skipped exactly once. The value is correct for this
        run and is used normally; the next run builds the RNG-aware key,
        misses, and stores under it. Self-healing, one extra recompute per
        statement.
        """
        if self._randomness.draws_unplaced() and not run.skip_cache:
            # RANDOM-STREAM-UNRESTORED said so: drawn from where the stream
            # stood, not where a run from the top has it.
            run.skip_cache = True
            return
        if self._randomness.draw_newly_seen and not run.skip_cache:
            run.skip_cache = True
            run.unkept_why = (
                "it drew from a random stream its key named only once it had run, so it was stored under neither key"
            )
            logger.debug(
                "%s Not storing %s: hidden RNG draw discovered after its key was built; next run keys it correctly",
                _LOG_ANNOTATION,
                run.source_hash[:12],
            )

    def _note_unstored(self, run: StatementRun, storage: Iterable[str], cost: float) -> None:
        """Note why *run*, which took *cost* seconds, left no entry on disk
        (`UnstoredNotes`), or withdraw the note when there is nothing to say
        (stored on disk; too quick to matter; never stored by design, as an
        import): after a restart its miss says so."""
        if not run.cache_key:
            return
        why: str | None = None
        on_disk = any(s != "RAM" for s in storage)
        if on_disk or cost < COMPUTE_FLOOR_S:
            pass
        elif run.skip_cache:
            reasons = run.metrics.get("uncacheable_reasons") or ()
            why = str(reasons[0]) if reasons else None
        elif storage:
            why = MEMORY_ONLY
        else:
            why = run.metrics.get("skipped_reason")
        self._unstored.note(run.cache_key, why, version_slot(run.source_hash, run.outputs))

    def _report_saved(self, run: StatementRun, saved_metadata: StatementCacheMetadata | None) -> None:
        """Copy what the store decided into *run*'s metrics for the badge."""
        if not saved_metadata:
            return
        metrics = run.metrics
        if saved_metadata.storage is not None:
            metrics["storage"] = saved_metadata.storage
        if saved_metadata.skipped_reason is not None:
            metrics["skipped_reason"] = saved_metadata.skipped_reason
            if saved_metadata.skipped_reason == GUARD_SKIP_REASON:
                # What kept changing the key.
                cause = self._miss_guard.cause(run.source_hash)
                if cause:
                    metrics["guard_cause"] = cause
        for k in COST_MODEL_KEYS:
            value = getattr(saved_metadata, k)
            if value is not None:
                metrics[k] = value

    def resolve_live_function_source(self, name: str) -> str | None:
        """The source of the function *name* is bound to in the user namespace now."""
        return live_function_source(name, self.shell.user_ns)

    def _check_callable_stateful(self, name: str) -> bool:
        """Return True if *name* resolves to a @stateful callable; continue-safe for known-pure.

        A dotted *name* (``helpers.announce``) is followed through modules
        only, never through an object: reading an attribute of an object could
        run a property.
        """
        if is_known_pure(name, self.shell.user_ns):
            return False
        func_obj = resolve_dotted_name(name, self.shell.user_ns) if "." in name else self.shell.user_ns.get(name)
        return func_obj is not None and is_stateful(func_obj)

    def _check_redundant_import(self, run: StatementRun) -> ProcessResult | None:
        """Detect redundant (already-imported) import statements.

        Returns the completed metrics when the import is genuinely redundant,
        else ``None``. An import that must run (a module recently reloaded, or
        a name that does not yet hold what the import binds) sets
        ``run.skip_cache``: an import runs, it is never stored.
        """
        code, tree = run.code, run.tree
        try:
            tree_check = tree if tree is not None else ast.parse(code.strip())
            import_names = redundant_import_names(tree_check)
            if not import_names:
                return None

            source_module_names = import_source_modules(tree_check)
            has_reloaded = bool((import_names | source_module_names) & self.recently_reloaded_modules)
            # Present is not enough: the name must hold what the import would
            # bind. `import array` then `from array import array` found `array`
            # present and skipped, leaving the module where the class belongs.
            all_present = all(name in self.shell.user_ns for name in import_names) and import_bindings_hold(
                tree_check, self.shell.user_ns
            )

            if has_reloaded:
                self.recently_reloaded_modules -= source_module_names
                logger.debug(
                    "%s Import involves recently-reloaded module, disabling cache for: %s",
                    _LOG_OPTIMIZATION,
                    code.strip(),
                )
                run.skip_cache = True
                run.metrics["miss_reason"] = "an import of a module reloaded since it last ran: it runs again"
                return None

            if not all_present:
                # An import runs, it is never stored. Re-running one whose
                # module is loaded costs microseconds, and restoring one after
                # a restart imports the module anyway to unpickle what it
                # binds -- while a stored import hands back the objects it
                # bound THEN: `from helper import summary` restored after an
                # edit to helper.py put the pre-edit function back.
                run.skip_cache = True
                run.metrics["miss_reason"] = IMPORT_REASON
                return None
            if all_present:
                logger.debug("%s SKIPPING redundant import: %s", _LOG_OPTIMIZATION, code.strip())
                run.metrics["status"] = CacheStatus.SKIPPED
                run.metrics["total_time"] = _perf_counter() - run.process_start
                self._update_state_tracking(
                    code,
                    ExecutionResult(success=True, skipped=True),
                    run.inputs,
                    run.outputs,
                    set(),
                    run.source_hash,
                    run.cache_key,
                    tree=tree,
                    occurrence_index=run.occurrence_index,
                )
                return run.metrics

        except (ImportError, AttributeError, SyntaxError) as e:
            logger.debug("%s Error checking imports: %s", _LOG_OPTIMIZATION, e)

        return None

    def _forget_file_answers_if_it_wrote(self, code: str, execution: StatementExecution) -> None:
        """Drop the cell's kept file answers, the freshness checker's
        (``CacheFreshnessChecker.forget_file_answers``) and the upstream
        check's (``forget_file_state_this_run``), when the statement that just
        ran may have changed a file: it was seen writing one (through Python,
        or in C by the native file hook), it ran something whose writes no
        event reports (another process, SQLite: `unseen_writer`), it calls
        C code through ctypes, cash's static writer check says it writes (its
        own text, or a user function it calls -- which covers writes made in
        C, like pyarrow's), or it failed part-way. Answers taken before the write are not answers
        for what is checked after it.

        Every executed statement dropped them at first, and a label loop
        (``ax.annotate`` per topic, reading a frame built from 10,000
        documents) re-checked all of them 52 times in one cell.
        """
        tracker = execution.file_tracker
        wrote = (
            bool(execution.written_paths)
            or execution.unseen_writer is not None
            or (tracker is not None and bool(tracker.touched_dirs or tracker.created_files))
            or not attribute_or(execution.result, "success", False)
        )
        if not wrote:
            try:
                wrote = (
                    statement_writes_files(code)
                    or statement_calls_user_writer(code, self.shell.user_ns) is not None
                    or statement_calls_through_ctypes(code, self.shell.user_ns) is not None
                )
            except Exception:  # noqa: BLE001 - fails closed: when unsure, check files again
                wrote = True
        if wrote:
            self._freshness.forget_file_answers(file_state_epoch())
            forget_file_state_this_run()

    def _update_state_tracking(
        self,
        code: str,
        result: Any,
        inputs: set[str],
        outputs: set[str],
        accessed_files: set[str],
        source_hash: str,
        cache_key: str,
        tree: ast.Module | None = None,
        occurrence_index: int = 0,
    ) -> None:
        """Update lineage and variable tracking."""
        self.lineage_builder.capture_and_track_variables(
            self.tracking_state,
            outputs,
            inputs,
            code,
            source_hash,
            cache_key=cache_key,
            accessed_files=accessed_files,
            tree=tree,
            occurrence_index=occurrence_index,
        )

    def _analyze_and_hash(
        self, code: str, occurrence_index: int = 0, tree: ast.Module | None = None
    ) -> tuple[StatementEffects, str, str, float, float]:
        """Analyze *code* and compute its cache key.

        Returns ``(effects, source_hash, cache_key, analysis_time, hash_time)``.
        The key comes from the unified ``compute_cache_key``, the effects from
        :func:`~cash.analysis.mutation_effects.statement_effects` -- the same
        two functions the upstream simulation uses, with the live namespace as
        the source of called functions.

        Args:
            code: Python source code to analyze.
            occurrence_index: Index for disambiguating duplicate code blocks.
            tree: ``ast.parse(code.strip())``, or None when that fails.
        Raises:
            CacheKeyComputationError: If the cache key cannot be computed.
        """
        t1 = _perf_counter()
        effects = statement_effects(
            code,
            tree,
            namespace=self.shell.user_ns,
            resolve_source=self.resolve_live_function_source,
            control_body=is_control_body(code),
        )
        inputs, outputs = set(effects.inputs), set(effects.outputs)
        self._records.log_statement_reads(code, inputs)
        analysis_time = _perf_counter() - t1

        t2 = _perf_counter()

        # A draw READS its module's hidden RNG variable; fold it into the key so a
        # re-seed re-keys the draw. Only the LOCAL key-input set gets it
        # -- the returned ``inputs`` stays clean, so cacheability/mutation never
        # see a phantom variable. Its lineage ALSO reaches the draw's OUTPUT
        # lineage (via capture_and_track_variables, which reads the same helper),
        # so a seed change propagates to everything cached downstream.
        # ...plus the modules a PRIOR run observed this statement drawing from
        # without saying so in its AST (``model.fit()``). Without this the
        # virtual RNG variable has no reader here, so an upstream re-seed cannot
        # propagate and the statement's consumers keep hitting.
        key_inputs = inputs | key_hidden_reads(code, self.tracking_state)

        try:
            cache_key, source_hash, _, functions, modules = self._key(code, key_inputs, outputs, occurrence_index)
        except Exception as exc:
            raise CacheKeyComputationError(f"Failed to compute cache key for: {code[:80]!r}") from exc
        # For the miss reason only (`LastRuns`).
        self._key_parts = KeyParts(frozenset(functions), frozenset(modules), occurrence_index)

        self._randomness.record_seeds(code, cache_key)
        self._module_state_unread = self._record_module_state_writes(code)

        hash_time = _perf_counter() - t2
        return effects, source_hash, cache_key, analysis_time, hash_time

    def _key(
        self, code: str, key_inputs: set[str], outputs: set[str], occurrence_index: int, *, record: bool = True
    ) -> CacheKeyResult:
        """The runtime's key for *code* with *key_inputs*, read now. *record*
        records what the environment reads in it held (``record_reads``);
        without it nothing is recorded."""
        return compute_cache_key(
            code,
            key_inputs,
            ctx=CacheKeyContext(
                variable_lineage=self.tracking_state.variable_lineage,
                user_ns=self.shell.user_ns,
                function_tracker=self.function_tracker,
                compute_hash_fn=self.compute_hash,
                reads=self.tracking_state.reads if record else None,
                record_reads=record,
                traced=True,
            ),
            outputs=outputs,
            occurrence_index=occurrence_index,
        )

    def _record_module_state_writes(self, code: str) -> BaseException | None:
        """Note *code* as a statement that sets state on a local module, so a
        reload of the module knows its state is to be rebuilt
        (``ModuleInvalidator``). Run again, it moves to the end: the order is
        the one the kernel last ran them in. Returns the error when the
        modules could not be told: the statement is then not stored, so a
        reload has no entry of it to serve in place of the state."""
        try:
            modules = module_state_writes(code, self.shell.user_ns)
        except Exception as exc:  # noqa: BLE001 - fails closed: handed to the caller, which refuses the store
            return exc
        for module in modules:
            writers = self.tracking_state.module_state_writers.setdefault(module, [])
            if code in writers:
                writers.remove(code)
            writers.append(code)
        return None

    def _handle_execution_error(self, result: Any, silent: bool) -> bool | None:
        if not silent:
            raise result.error from None
        logger.debug("[SILENT] Error in statement: %s", result.error)
        return False


def reads_open_handle(names: Iterable[str], user_ns: Mapping[str, Any]) -> list[str]:
    """The *names* bound to a file open for reading, or to something that
    reaches one (`reaches_read_handle`)."""
    return sorted(name for name in names if reaches_read_handle(user_ns.get(name)))


def _open_stream(value: Any) -> bool:
    """Is *value* a file or stream that can still be read or written?"""
    if not instance_of(value, io.IOBase):
        return False
    try:
        return not value.closed
    except Exception:  # noqa: BLE001 - fails closed: a handle that cannot say is taken as open
        return True


def _deleted_names(tree: ast.Module | None) -> list[str]:
    """The names the top-level ``del`` statements of *tree* unbind."""
    if tree is None:
        return []
    return sorted(
        {
            target.id
            for node in tree.body
            if isinstance(node, ast.Delete)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
    )


def _bare_call_receivers(tree: ast.Module) -> set[str]:
    """The names the bare method calls of *tree* are made on: ``lst`` in
    ``lst.append(5)`` and in ``box.items[0].add(x)``."""
    found: set[str] = set()
    for node in tree.body:
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
            continue
        root = node.value.func
        if not isinstance(root, ast.Attribute):
            continue
        while isinstance(root, (ast.Attribute, ast.Subscript)):
            root = root.value
        if isinstance(root, ast.Name):
            found.add(root.id)
    return found


def _loop_targets(tree: ast.AST | None) -> frozenset[str]:
    """The names the ``for`` loops of *tree*, a statement's parse, bind
    their elements to."""
    if tree is None:
        return frozenset()
    return frozenset(
        name.id
        for node in walk_tree(tree)
        if isinstance(node, (ast.For, ast.AsyncFor))
        for name in walk_tree(node.target)
        if isinstance(name, ast.Name)
    )


def _is_loop(tree: ast.AST | None) -> bool:
    """Whether *tree*, a statement's parse, is a ``for`` or ``while`` loop."""
    body = attribute_or(tree, "body", None)
    node = body[0] if isinstance(body, list) and len(body) == 1 else tree
    return isinstance(node, (ast.For, ast.AsyncFor, ast.While))


def _work_label(functions: list[Any]) -> str:
    """What a statement left running in a thread, for a message."""
    fn = functions[0] if functions else None
    while isinstance(fn, functools.partial):
        fn = fn.func
    name = attribute_or(fn, "__qualname__", None) or attribute_or(fn, "__name__", None)
    return f"the thread running {name}()" if name else "a thread"


def _process_label(process: Any) -> str:
    """A child process a statement left running, for a message."""
    try:
        command = " ".join(process.cmdline())[:80]
    except Exception:  # noqa: BLE001 - fails closed: gone, or not readable
        command = ""
    return f"the process '{command}'" if command else "a process"
