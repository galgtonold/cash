"""Unified cache key computation for statement-level caching.

Single source of truth for all cache key generation. Every call site
(runtime, simulation, virtual restore, skip checks) MUST delegate here.
See ``copilot-instructions.md`` for the full architectural invariant.
"""

from __future__ import annotations

import ast
import builtins
import dis
import functools
import hashlib
import importlib
import logging
import secrets
import sys
import types
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol, runtime_checkable

from cash._memo import CODE_OBJECTS, NOTEBOOK_STATEMENTS, LruMemo
from cash._paths import is_pseudo_filename
from cash._user_attrs import attribute_or, has_attribute, instance_of
from cash.analysis.bytecode import argvals, imports_of
from cash.analysis.unloaded_modules import module_file
from cash.install_paths import is_user_path
from cash.notebook.lineage_store import resolve_lineage
from cash.source_norm import exact_source_digest, unparse_without_docstrings
from cash.tracking.function_tracker import is_local_module
from cash.tracking.randomness import rng_carrier_kind

from .._type_memo import class_dict
from ..effects import environment_parts_component
from ..string_lookups import (
    code_looks_up_by_string,
    code_lookups_traceable,
    statement_looks_up_by_string,
    statement_lookups_traceable,
)
from .held_functions import held_notebook_code, held_notebook_code_at
from .held_modules import held_data_part, held_module_parts
from .installed_code import installed_code_parts
from .lineage_formula import (
    bound_names,
    def_time_names,
    forward_helper,
    function_identity,
    is_cash_instrumentation,
    is_module_like,
    module_read_lineage,
    read_module_source_hash,
    unread_routine_in,
)
from .recorded_reads import ReadRecord, choose, read_parts, watch

logger = logging.getLogger(__name__)

__all__ = [
    "CacheKeyContext",
    "CacheKeyResult",
    "VirtualCallable",
    "body_imports_of",
    "compute_cache_key",
    "control_outcome_key",
    "import_body_modules",
    "imported_since",
    "remember_body_imports",
    "unloaded_body_imports",
    "statement_source_hash",
    "write_provenance_key",
    "note_read_provenance_written",
    "read_provenance_key",
    "read_provenance_writes",
]


@functools.lru_cache(maxsize=NOTEBOOK_STATEMENTS)
def statement_source_hash(code: str) -> str:
    """The code half of a statement's cache key and of its outputs' lineage.

    ``sha256`` of *code* with its function and class docstrings removed (see
    ``unparse_without_docstrings``). Statements reach here as ``ast.unparse`` text, which
    has already dropped comments; this drops the other kind of prose, so
    rewording the docstring of a function defined in a cell does not re-run
    everything that calls it.

    Every place that recomputes this digest -- the simulator's projections,
    the upstream checker, the mismatch classifier's executed-hash lookup --
    must call this, not ``sha256(code)``, or the two sides stop agreeing for
    any statement that carries a docstring.

    Memoised by the text, which alone decides it: the upstream check asks it
    of every statement above the cell on every cell run.
    """
    return hashlib.sha256(unparse_without_docstrings(code).encode("utf-8")).hexdigest()


def write_provenance_key(code: str) -> str:
    """Backend key for a file-writer's output-provenance record.

    Derived from the writer statement's source ALONE (not its input lineages),
    so an edited writer maps to a different key and never matches a stale
    record, while an unchanged writer resolves to the same key across a kernel
    restart. Namespaced under ``writeprov:`` so it can never collide with a
    ``stmt:`` cache entry.
    """
    return "writeprov:" + hashlib.sha256(code.encode("utf-8")).hexdigest()


def read_provenance_key(code: str) -> str:
    """Backend key for the files a statement READ when it last ran.

    The companion of :func:`write_provenance_key`. After a kernel restart the
    session's record of what each statement read is gone, and a reader static
    analysis cannot resolve (``pd.read_csv(f)`` over a glob result) made the
    whole read set unknown -- so the reconstruction scope gate re-fired every
    writer, dragging in the expensive producers of their payloads.
    """
    return "readprov:" + hashlib.sha256(code.encode("utf-8")).hexdigest()


#: How many read-provenance records this process has written: a reader that
#: remembers which statements have none asks again once it moves.
_read_provenance_writes = 0


def note_read_provenance_written() -> None:
    """A read-provenance record was just written (`read_provenance_key`)."""
    global _read_provenance_writes
    _read_provenance_writes += 1


def read_provenance_writes() -> int:
    """How many read-provenance records this process has written."""
    return _read_provenance_writes


def import_bindings_key(code: str) -> str:
    """Backend key for what a ``from X import Y`` statement bound when it last ran.

    After a restart the simulation meets ``from statsmodels... import
    ExponentialSmoothing`` before the import has run again, with the module
    not loaded: it took the name for a module, and had no source digest for
    the class -- which the runtime folds into the lineage of every statement
    that reads it, a ``def`` included. The def's lineage disagreed, and so did
    every statement calling it.
    """
    return "impbind:" + hashlib.sha256(code.encode("utf-8")).hexdigest()


def mutation_verdict_key(source_hash: str) -> str:
    """Backend key for which receivers a bare method call was observed to mutate.

    ``TrackingState.mutation_verdicts`` holds it for the session, and the
    upstream simulation reads it to reproduce the runtime's decision. After a
    restart it was gone, the simulation fell back to "an unknown method
    mutates its receiver", and ``PACK.mkdir(exist_ok=True)`` bumped ``PACK``'s
    lineage where the runtime never had -- so nothing built from ``PACK``
    restored.
    """
    return "mutverdict:" + source_hash


def module_state_key(source_hash: str) -> str:
    """Backend key for the local modules a statement set state on when it last ran.

    ``TrackingState.module_state_outputs`` holds it for the session. After a
    restart the simulation meets ``mylib.configure(5)`` with ``mylib`` not
    loaded: it reads as a call of a module function, which changes nothing,
    so ``mylib`` kept the import's lineage, and a cell reading it ran on the
    file's ``K`` where the notebook had set another.
    """
    return "modstate:" + source_hash


def statement_effects_key(source_hash: str) -> str:
    """Backend key for what a statement's runs were seen to change besides
    the names its text binds (``effects_record.EffectsRecord``): the
    notebook's variables it changed through what it called, and what of the
    process (the environment, the working directory, a registry).

    ``TrackingState.effects_records`` holds it for the session. After a
    restart the objects that told the runtime are gone: ``f(4)`` reads as a
    call of a name bound to nothing, ``setup()`` doing ``os.environ["MODE"]
    = "b"`` as a call of a function not defined yet, and a cell run alone
    read the list without the item, in the environment the shell started
    the kernel with.
    """
    return "effects:" + source_hash


def pyplot_draws_key(source_hash: str) -> str:
    """Backend key for the names a statement changed by drawing through
    pyplot when it last ran.

    ``TrackingState.pyplot_draw_outputs`` holds it for the session. After a
    restart pyplot holds no figure, so ``plt.plot(...)`` drew on nothing the
    simulation could name, and running only a cell that reads ``fig``
    rebuilt an empty figure.
    """
    return "pyplotdraw:" + source_hash


def share_edges_key(source_hash: str) -> str:
    """Backend key for the edges a statement linked when it last ran.

    ``TrackingState.share_edge_records`` holds it for the session; the
    upstream simulation replays it where the statement stands. The edges
    themselves live in memory: after a restart nothing said that ``y = x``
    made ``y.append(2)`` a change of ``x``, and running only ``print(x)``
    rebuilt ``x`` without it.
    """
    return "shareedges:" + source_hash


def row_blocks_key(source_hash: str) -> str:
    """Backend key for the block fingerprints of a costly statement's inputs
    when it last ran (``CACHE-PER-ITEM-RERUN``).

    ``TrackingState.per_item_reruns`` holds them for the session. Kept with
    the statement's other records so that the run after new data arrived
    compares with the last one, though a restart or a shell command came
    between. Advice only: never part of a key.
    """
    return "rowblocks:" + source_hash


def carrier_advances_key(source_hash: str) -> str:
    """Backend key for which generators a statement drew from when it last ran.

    ``TrackingState.carrier_advances`` holds it for the session; the upstream
    simulation reads it to move each generator's lineage on as the runtime
    did. A cheap draw (``x0 = rng.normal()``) is never stored, so after a
    restart nothing else says it drew: the simulation left ``rng`` where the
    fresh generator has it, and an isolated re-run of a later draw rebuilt
    ``rng`` without the draw above it and started from the wrong position.
    """
    return "rngdraw:" + source_hash


def control_outcome_key(code: str) -> str:
    """Backend key for what a top-level loop left behind when it last ran.

    ``TrackingState.control_outcomes`` holds it for the session: the lineages
    a loop left, which the runtime derives from the VALUES it built and the
    simulation cannot derive from code. After a restart that record was
    gone, the simulation's loop lineages disagreed with the entries the
    runtime wrote, and nothing downstream of a loop restored.
    Written only
    for a loop that cannot have done anything else (see
    ``ControlStructureProcessor._persistable_callees``).
    """
    return "ctrlout:" + exact_source_digest(code)


class VirtualCallable(NamedTuple):
    """A notebook function the simulation has seen defined but the kernel has not.

    After a restart the upstream simulation meets ``summary = score(raw)``
    before ``def score`` has run again, so ``score`` is not in ``user_ns`` --
    and the two key components that come from the live function, its source
    digest and the globals its code reads (:func:`called_function_dependencies`),
    went missing from the simulated key. It never matched the entry the
    runtime wrote, so nothing that calls a notebook function restored after a
    restart; each one was re-run, and everything it needed with it.

    Both are derivable from the ``def`` statement: the runtime compiles
    ``ast.unparse(node)``, which is also what ``inspect.getsource`` returns
    for it. Keyed by lineage AND name (:func:`virtual_callable_key`): by
    lineage so a notebook that defines ``score`` twice pairs each call with
    the definition above it, and by name because one ``from m import f, g``
    gives both names the same lineage.
    """

    source_hash: str
    code: types.CodeType


def virtual_callable_key(lineage: str, name: str) -> str:
    """Where :class:`VirtualCallable` entries live: the binding's lineage, and its name."""
    return f"{lineage}:{name}"


@runtime_checkable
class FunctionTrackerProtocol(Protocol):
    """Protocol for objects that can provide function source hashes."""

    def get_function_source_hash(self, func: Any) -> str | None:
        """Return the source hash for a callable, or None if unavailable."""
        ...


@dataclass
class CacheKeyContext:
    """Groups the environment state needed for cache key computation.

    This reduces the parameter count of ``compute_cache_key`` by bundling
    lineage state, namespace and trackers into one object.
    Parameters that change per-call (code, inputs, outputs, occurrence_index)
    remain as direct arguments to ``compute_cache_key``.
    """

    variable_lineage: Mapping[str, str]
    user_ns: Mapping[str, Any]
    function_tracker: FunctionTrackerProtocol | None = None
    virtual_lineage: dict[str, str] | None = None
    virtual_modules: set[str] | None = None
    compute_hash_fn: Callable[[object], str] | None = None
    #: Simulation only: lineage -> :class:`VirtualCallable`, for a function
    #: named as an input that is not live in ``user_ns``. The runtime never
    #: sets it, so its keys are unchanged.
    virtual_callables: Mapping[str, VirtualCallable] | None = None
    #: ``TrackingState.reads``: what the environment and the data of the
    #: user's modules a statement reads held when the runtime keyed it, and
    #: what changed them since (:func:`_recorded_reads_component`). None: read
    #: them now.
    reads: ReadRecord | None = None
    #: The runtime's own key for a statement it is about to run: they are
    #: read now and recorded. Every other key (the simulation's, a restore's)
    #: takes what the runtime recorded where the notebook itself changed them.
    record_reads: bool = False
    #: Whether a statement's text is one of the notebook's cells: a change it
    #: made is the notebook's own (``recorded_reads.choose``). None: none is.
    in_notebook: Callable[[str], bool] | None = None
    #: Whether a statement's text stands above the one keyed, in the
    #: simulation's walk from the top: a change it made is what a run from
    #: the top reads there (``recorded_reads.choose``). None: none does.
    made_above: Callable[[str], bool] | None = None
    #: The runtime's own key for a statement it runs recorded: one that looks
    #: names up by a string its trace follows (`lookups_followed`) is keyed
    #: as any other, and served only once its trace is checked. Every other
    #: key of it (the simulation's, a restore's) matches nothing.
    traced: bool = False


class _CacheKeyFields(NamedTuple):
    """The five parts of a :class:`CacheKeyResult`, unpacked as a tuple."""

    cache_key: str
    """Final ``stmt:xxxx`` cache key string."""

    source_hash: str
    """SHA-256 hex digest of the statement code."""

    input_hashes: list[str]
    """Ordered lineage hashes for non-module inputs."""

    func_source_hashes: list[str]
    """``['var:hash', ...]`` for function source dependencies."""

    module_source_hashes: list[str]
    """``['var:hash', ...]`` for tracked module dependencies."""


class CacheKeyResult(_CacheKeyFields):
    """Result of :func:`compute_cache_key`: its five parts, and whether the
    key could name what the statement depends on."""

    #: True when the key was made to match no entry, as it cannot name what
    #: the code reaches (a holder too large to walk, a name looked up by a
    #: string): storing under it only fills the disk.
    matches_nothing: bool = False


class VirtualNamespace(NamedTuple):
    """What the simulation knows about names the kernel does not hold yet.

    Passed to :func:`called_function_dependencies` so a callee that is only a
    simulated ``def`` (:class:`VirtualCallable`) is walked like a live one:
    its code, which of the names it reads are modules, and their lineages at
    the call's position.
    """

    code_for: Callable[[str], types.CodeType | None]
    is_module: Callable[[str], bool]
    lineage_of: Callable[[str], str | None]


def virtual_namespace(
    callables: Mapping[str, VirtualCallable],
    virtual_lineage: Mapping[str, str],
    variable_lineage: Mapping[str, str],
    virtual_modules: set[str],
) -> VirtualNamespace:
    """The simulation's answers, a name's simulated lineage first."""

    def lineage_of(name: str) -> str | None:
        return virtual_lineage.get(name) or variable_lineage.get(name)

    def code_for(name: str) -> types.CodeType | None:
        found = callables.get(virtual_callable_key(lineage_of(name) or "", name))
        return found.code if found is not None else None

    return VirtualNamespace(code_for, virtual_modules.__contains__, lineage_of)


def key_lineage(name: str, lineage: str, variable_lineage: Mapping[str, str]) -> str:
    """What *name*, with *lineage*, contributes to a key: a notebook
    function by its identity (``lineage_formula.function_identity``), its
    code and what its ``def`` evaluated. The globals its body reads are
    keyed as they are at the call (:func:`called_function_dependencies`),
    so a restart that re-runs the ``def`` over a global edited since its last
    run reproduces the key.

    Not where the simulation holds another lineage for the function than
    the kernel does: the ``def`` would run again over a global the
    simulation changed and the kernel has not (an edited cell above, not
    run yet), which only the function's lineage carries. That key then
    misses, and what was built on the function is rebuilt.
    """
    if variable_lineage.get(name, lineage) != lineage:
        return lineage
    return function_identity(lineage)


def called_function_dependencies(
    inputs: Iterable[str],
    user_ns: Mapping[str, Any],
    variable_lineage: Mapping[str, str],
    virtual: VirtualNamespace | None = None,
    simulated: Mapping[str, str] | None = None,
    keyed: bool = True,
    unfollowed: set[str] | None = None,
    by_string: set[str] | None = None,
    module_classes: dict[int, type] | None = None,
    by_string_traced: set[str] | None = None,
    body_imports: set[str] | None = None,
    written: Collection[str] = (),
) -> list[str]:
    """``"name:lineage"`` components for the globals a called function reaches for.

    A statement's inputs name the functions it CALLS; they do not name what those
    functions touch when they run. Python resolves a function's globals at CALL
    time, so ``r = a(3)`` genuinely depends on every global ``a`` reads — and the
    ordinary input-lineage path cannot supply them, because it is built when
    ``def a`` executes and only sees names bound ABOVE it. A callee defined BELOW
    the caller is therefore invisible to the call site.

    Walks ``__code__.co_names`` transitively, with a ``seen`` guard so mutual
    recursion terminates. ``co_names`` also carries attribute names (``.sqrt``);
    those simply resolve to nothing and contribute a constant, so they add noise
    to the key but never spurious invalidation.

    A missing name is recorded as ``ABSENT`` rather than skipped, and that is the
    load-bearing half: it is what makes DELETING a callee change the key. Without
    it the call site keeps its entry and cash serves a cached value for code that
    would now raise ``NameError`` — a masked error rather than a stale value.

    *virtual* (simulation only) stands in for a callee that is not in
    ``user_ns``. When one is used, every name is answered by the simulation --
    the runtime's key was built with all of them live, at that position.

    *simulated* (simulation only) is the simulation's lineage at the call. A
    random generator the callees draw from is answered from it: its lineage
    moves on with every statement that draws from it (``carrier_advances``),
    so the one recorded now is where the generator stands after the
    statements below the call, not at it. The runtime keyed the call with
    the lineage it had then, which is the simulated one.

    *keyed* False gives each global's lineage itself rather than what it
    contributes to a key (`key_lineage`): for a caller that keeps them as
    lineages (``SimulatedCallables.callee_lineages``), which the key built
    from them maps then. A function's identity kept as its lineage found no
    simulated ``def`` under it, so its body went unwalked and the key missed.

    A name that does not name a function but holds one -- ``fns = [make]``,
    a dict of builders, a partial, an object of a notebook class, a
    function kept as another's default -- is walked into the code it holds
    (`held_functions.held_notebook_code`): ``fns[0](3)`` reads what ``make``
    reads. A name whose value is too large to walk to the end is added to
    *unfollowed*, when given, whatever *keyed* says: which names cannot be
    followed does not depend on how their lineages are reported.

    A name whose code reaches the notebook's names through a string
    (``globals()['make']``, ``eval('make(3)')``: `string_lookups`) is added
    to *by_string*, when given: which function the string names is known
    only when the code runs, so what it reads is in no key. And to
    *by_string_traced* too, when given, when every such lookup is one a trace
    follows (`string_lookups.code_lookups_traceable`).

    The classes of the user's modules the walked values hold (an object of
    ``mylib.Order`` in a list: `held_functions.Held.module_classes`) are
    added to *module_classes*, when given.

    The modules the walked code imports as it runs (``from um3 import
    scale`` in a function's body) are added to *body_imports*, when given
    (`_body_import_parts`): a module's function and class are followed
    into the code of their module they reach (`_module_body_imports`).

    *written* (simulation only) names the globals the statement itself
    changes (a callee's ``K.append(x)``). Each is answered from *simulated*:
    once the statement ran, the lineage recorded now is the one its run
    left, while the runtime keyed the call with the lineage before it,
    which is the simulated one. Keyed with the one after, the simulation
    found none of what the run recorded under its key (the files it read),
    took the files its inputs were built from instead, and ran the call
    again before the cell below: its effect happened twice.
    """
    seen: set[str] = set()
    stack = [name for name in inputs]
    referenced: set[str] = set()
    attribute_only: set[str] = set()
    used_virtual = False
    # What a name held when the statement ran is remembered for the lineage
    # it had then (`held_notebook_code_at`): the simulation asks for that
    # one, not for what the name holds now. ``preprocessing =
    # ColumnTransformer([... cluster_simil ...])`` below ``housing_prepared
    # = preprocessing.fit_transform(housing)`` gave the name a notebook
    # class the value the statement ran on never held, so the simulation
    # keyed it with that class's code, never found its entry, and every
    # lineage built from it differed from the run's.
    codes: dict[str, list[types.CodeType]] = {}
    #: ids of the code reached only through what a name holds, not named.
    held_only: set[int] = set()

    def codes_of(name: str) -> list[types.CodeType]:
        nonlocal used_virtual
        if name in codes:
            return codes[name]
        found = _held_codes(name, user_ns, variable_lineage, unfollowed, module_classes, simulated)
        own = attribute_or(user_ns.get(name), "__code__")
        held_only.update(id(code) for code in _nested_codes_of(c for c in found if c is not own))
        if not found and virtual is not None and name not in user_ns:
            code_obj = virtual.code_for(name)
            used_virtual = used_virtual or code_obj is not None
            found = [code_obj] if code_obj is not None else []
        codes[name] = found
        if by_string is not None and _looks_up_by_string(found, own, user_ns.get(name), user_ns):
            by_string.add(name)
            if by_string_traced is not None and not _looks_up_by_string(
                found, own, user_ns.get(name), user_ns, untraceable_only=True
            ):
                by_string_traced.add(name)
        return found

    def is_module(ref: str) -> bool:
        if instance_of(user_ns.get(ref), types.ModuleType):
            return True
        return virtual is not None and ref not in user_ns and virtual.is_module(ref)

    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        if (body_imports is not None or by_string is not None) and not _module_body_imports(
            user_ns.get(name), user_ns, body_imports if body_imports is not None else set()
        ):
            # A relative import whose package cannot be told: which module
            # it imports is known only when it runs (``KEY-UNTRACKABLE-DEP``).
            if by_string is not None:
                by_string.add(name)
        # The function's nested code too: a generator expression, a lambda or an
        # inner function reads its globals at call time as the body does.
        for code_obj in _nested_codes_of(codes_of(name)):
            if body_imports is not None:
                body_imports.update(_imported_by(code_obj) - {_UNKNOWN_PACKAGE})
            attrs = _attribute_only_names(code_obj)
            held = id(code_obj) in held_only
            for ref in code_obj.co_names:
                if ref in seen or ref in ("get_ipython", "__builtins__"):
                    continue
                # Held code adds only the globals it reads: an attribute
                # name keys a constant, and the simulation, which cannot
                # see what a name not run yet holds, keys none.
                if held and ref in attrs:
                    continue
                # Builtins are constant. Modules carry their own key component,
                # which is decided below: an attribute name is kept whatever it names.
                if not has_attribute(builtins, ref):
                    referenced.add(ref)
                if ref in attrs:
                    attribute_only.add(ref)
                    continue
                stack.append(ref)

    referenced -= set(inputs)
    # A name the callees use ONLY as an attribute (``m.forecast(h)``) reads no
    # global, so it keeps the constant it always contributed -- even when a
    # notebook variable shares it. ``forecast = run_forecast(...)`` keyed
    # ``forecast:ABSENT`` before its first run and ``forecast:<lineage>``
    # after, so the simulation never found the entry and re-ran it.
    attribute_only -= {
        ref for name in seen for code_obj in _nested_codes_of(codes_of(name)) for ref in _global_names(code_obj)
    }
    # So is a module that shares an attribute's name: ``np.random`` keyed
    # ``random:ABSENT`` until ``import random`` bound the module, and then
    # dropped the component, so the call missed once.
    referenced = {ref for ref in referenced if ref in attribute_only or not is_module(ref)}

    def as_keyed(ref: str, found: str) -> str:
        return key_lineage(ref, found, variable_lineage) if keyed else found

    if used_virtual:

        def lineage(ref: str) -> str:
            return as_keyed(ref, virtual.lineage_of(ref) or "ABSENT")
    else:

        def lineage(ref: str) -> str:
            if simulated and ref in simulated:
                if rng_carrier_kind(user_ns.get(ref)) is not None:
                    return simulated[ref]
                if ref in written:
                    return as_keyed(ref, simulated[ref])
                # A helper defined below the function, as the simulation
                # bound it: the function's own lineage does not carry it
                # (`lineage_formula.def_time_names`).
                if forward_helper(ref, user_ns):
                    return as_keyed(ref, simulated[ref])
            return as_keyed(ref, variable_lineage.get(ref, "ABSENT"))

    return sorted(f"{ref}:{'ABSENT' if ref in attribute_only else lineage(ref)}" for ref in referenced)


def _looks_up_by_string(
    codes: Iterable[types.CodeType],
    own: types.CodeType | None,
    value: Any,
    user_ns: Mapping[str, Any],
    *,
    untraceable_only: bool = False,
) -> bool:
    """Does any of *codes*, what a name holding *value* runs, look the
    notebook's names up by a string? *own* is *value*'s own code, read only
    when it is the user's; the rest is notebook code it holds. With
    *untraceable_only*, only a lookup a trace cannot follow counts."""
    for code in codes:
        namespace = _users_own_globals(value, user_ns) if code is own else user_ns
        if namespace is not None and code_looks_up_by_string(code, namespace):
            if not untraceable_only or not code_lookups_traceable(code, namespace):
                return True
    return False


def lookups_followed(code: str, by_string: set[str], traced: set[str], user_ns: Mapping[str, Any]) -> bool:
    """Does the trace of the statement *code* follow every lookup by a string
    in *by_string* (`string_lookups`): traces on, and each
    lookup's value called at once? Its run is then keyed as any other, and
    served only when the trace is checked."""
    from ..decorator import code_trace

    if not by_string or not code_trace.on():
        return False
    for name in by_string:
        if name == THE_STATEMENT:
            if not statement_lookups_traceable(code, user_ns):
                return False
        elif name not in traced:
            return False
    return True


def _users_own_globals(fn: Any, user_ns: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """*fn*'s globals when it is the user's own code: defined in a cell, or
    in a module of their own (``from mylib import via``, whose
    ``globals()[name]`` finds what a cell set as ``mylib.K``). None for a
    library's function imported by name: it is walked for the notebook
    globals it names, but what it looks up by a string is its own
    library's business (``namedtuple`` reads its caller's ``f_globals``)."""
    namespace = attribute_or(fn, "__globals__", None)
    if namespace is user_ns:
        return namespace
    if not isinstance(namespace, dict):
        return None
    module = sys.modules.get(namespace.get("__name__"))  # type: ignore[arg-type]
    return namespace if module is not None and is_local_module(module) else None


def called_function_globals(
    inputs: Iterable[str],
    user_ns: Mapping[str, Any],
    virtual: VirtualNamespace | None = None,
    keep_modules: bool = False,
    variable_lineage: Mapping[str, str] | None = None,
) -> set[str]:
    """Notebook names the functions named in *inputs* read when called.

    The names behind :func:`called_function_dependencies`, for a caller that
    needs the names themselves -- the re-execution planner, which must know
    that ``save_png(kind, path)`` depends on the ``scores`` its body plots.
    Transitive through called user functions, and through nested code
    (comprehensions, inner functions). Builtins are left out, and modules
    unless *keep_modules* (they are not walked into either way).

    *virtual* stands in for a function not in ``user_ns`` (simulation only).
    *variable_lineage*, when given, lets the walk into what a name holds
    (`held_functions`) be remembered for the name's lineage.
    """
    seen: set[str] = set()
    stack = list(inputs)
    found: set[str] = set()
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        code_objs: list[Any] = _held_codes(name, user_ns, variable_lineage, None)
        if not code_objs and virtual is not None and name not in user_ns:
            code_objs = [virtual.code_for(name)]
        while code_objs:
            code_obj = code_objs.pop()
            if code_obj is None:
                continue
            code_objs.extend(c for c in code_obj.co_consts if isinstance(c, types.CodeType))
            for ref in _global_names(code_obj):
                if ref in ("get_ipython", "__builtins__") or has_attribute(builtins, ref):
                    continue
                if instance_of(user_ns.get(ref), types.ModuleType) or (
                    virtual is not None and ref not in user_ns and virtual.is_module(ref)
                ):
                    if keep_modules:
                        found.add(ref)
                    continue
                found.add(ref)
                stack.append(ref)
    return found - set(inputs)


_ATTRIBUTE_OPS = frozenset(
    {
        "LOAD_ATTR",
        "LOAD_METHOD",
        "STORE_ATTR",
        "DELETE_ATTR",
        "LOAD_SUPER_ATTR",
    }
)


#: Opcodes whose argument indexes ``co_names``.
_NAME_OPS = frozenset(dis.hasname)

#: The names of `_NAME_OPS` that read a variable, not an attribute.
_GLOBAL_NAME_OPS = frozenset(dis.opname[op] for op in _NAME_OPS if op < len(dis.opname)) - _ATTRIBUTE_OPS

#: code object -> its global names. A code object never changes, and a call
#: made per element of a comprehension disassembled its callee every time:
#: 1,470 walks for 355 calls, a quarter of what caching them cost.
_GLOBAL_NAMES_MEMO: LruMemo[Any, frozenset[str]] = LruMemo(CODE_OBJECTS)


def _global_names(code_obj: Any) -> frozenset[str]:
    """``co_names`` entries *code_obj* uses as something other than an attribute.

    Only instructions whose argument IS a ``co_names`` entry count. A string
    constant or a local that merely equals one (``hasattr(o, "u")`` beside
    ``o.u``) is not a global read.
    """
    if code_obj is None:
        return frozenset()
    try:
        found = _GLOBAL_NAMES_MEMO.get(code_obj)
    except TypeError:
        found = None
    if found is not None:
        return found
    try:
        found = frozenset(name for name in argvals(code_obj, _GLOBAL_NAME_OPS) if isinstance(name, str))
    except (TypeError, ValueError):
        return frozenset(code_obj.co_names)  # unknown: treat every name as a global
    try:
        _GLOBAL_NAMES_MEMO[code_obj] = found
    except TypeError:
        pass
    return found


def _held_codes(
    name: str,
    user_ns: Mapping[str, Any],
    variable_lineage: Mapping[str, str] | None,
    unfollowed: set[str] | None,
    module_classes: dict[int, type] | None = None,
    simulated: Mapping[str, str] | None = None,
) -> list[types.CodeType]:
    """The code *name*'s value runs when called, and the code of the
    notebook functions it holds (`held_notebook_code`). A function of a
    module is walked by its own code, as it always was. The classes of the
    user's modules the value holds go into *module_classes*, when given.

    *simulated* (simulation only) is the lineage the statement saw: when
    it is not the one the name has now, what the value that had it held
    is answered from the walk made then (`held_notebook_code_at`)."""
    if name not in user_ns:
        return []
    value = user_ns.get(name)
    found: list[types.CodeType] = []
    code_obj = attribute_or(value, "__code__")
    if code_obj is not None:
        found.append(code_obj)
    lineage = variable_lineage.get(name) if variable_lineage is not None else None
    then = simulated.get(name) if simulated else None
    try:
        held = held_notebook_code_at(then, user_ns) if then and then != lineage else None
        if held is None:
            held = held_notebook_code(value, user_ns, lineage)
    except Exception:  # fails closed: an object that cannot be walked is not followed
        logger.debug("[CACHE_KEY] Could not walk %r for the functions it holds", name, exc_info=True)
        if unfollowed is not None:
            unfollowed.add(name)
        return found
    if not held.complete and unfollowed is not None:
        unfollowed.add(name)
    if module_classes is not None:
        for cls in held.module_classes:
            module_classes.setdefault(id(cls), cls)
    found.extend(code for code in held.codes if code is not code_obj)
    return found


#: What `UnkeyedReach.by_string` names the statement itself by.
THE_STATEMENT = "<the statement>"


class UnkeyedReach(NamedTuple):
    """What a statement reaches that its key cannot name: whatever key it
    gets matches no entry (`compute_cache_key`), so it runs uncached."""

    #: Names, among its inputs and the globals their callees read, whose
    #: value holds too much to find every notebook function in it.
    unfollowed: set[str]
    #: Functions among them whose code reaches the notebook's names through
    #: a string, and `THE_STATEMENT` when the statement does itself
    #: (`string_lookups`): which function the string names, and what it
    #: reads, is known only when the code runs.
    by_string: set[str]
    #: The user's modules whose classes' objects the statement reaches
    #: (`held_module_parts`) but whose code cash cannot name: their file
    #: cannot be read.
    unkeyed_modules: set[str]
    #: Whether its trace follows every lookup in *by_string*
    #: (`lookups_followed`): it is keyed, and served on its trace.
    followed: bool = False


def unkeyed_reach(
    code: str, inputs: Iterable[str], user_ns: Mapping[str, Any], variable_lineage: Mapping[str, str]
) -> UnkeyedReach:
    """:class:`UnkeyedReach` of the statement *code* reading *inputs*, in one walk."""
    reach = UnkeyedReach(set(), {THE_STATEMENT} if statement_looks_up_by_string(code, user_ns) else set(), set())
    classes: dict[int, type] = {}
    traced: set[str] = set()
    called_function_dependencies(
        sorted(inputs),
        user_ns,
        variable_lineage,
        unfollowed=reach.unfollowed,
        by_string=reach.by_string,
        module_classes=classes,
        by_string_traced=traced,
    )
    if classes:
        reach.unkeyed_modules.update(held_module_parts(classes.values())[1])
    if lookups_followed(code, reach.by_string, traced, user_ns):
        reach = reach._replace(followed=True)
    return reach


def _nested_codes_of(code_objs: Iterable[types.CodeType]) -> list[types.CodeType]:
    """Every code object in *code_objs* and nested in them, at any depth."""
    found: list[types.CodeType] = []
    for code_obj in code_objs:
        found.extend(_nested_codes(code_obj))
    return found


def _nested_codes(code_obj: types.CodeType | None) -> list[types.CodeType]:
    """*code_obj* and every code object nested in it, at any depth."""
    found: list[types.CodeType] = []
    stack = [code_obj] if code_obj is not None else []
    while stack:
        current = stack.pop()
        if type(current) is not types.CodeType:
            continue  # what an object's ``__getattr__`` gave for ``__code__``
        found.append(current)
        stack.extend(c for c in current.co_consts if isinstance(c, types.CodeType))
    return found


def _attribute_only_names(code_obj: Any) -> set[str]:
    return set(code_obj.co_names) - _global_names(code_obj)


@dataclass
class _KeyParts:
    """The per-input components a key is built from, filled one input at a time."""

    input_hashes: list[str] = field(default_factory=list)
    func_source_hashes: list[str] = field(default_factory=list)
    module_source_hashes: list[str] = field(default_factory=list)


def _process_input_var(var_name: str, ctx: CacheKeyContext, parts: _KeyParts, code: str | None = None) -> None:
    """Add *var_name*'s contribution to *parts*: its lineage, and the source
    hash of the function or module it names."""
    user_ns = ctx.user_ns
    variable_lineage = ctx.variable_lineage
    function_tracker = ctx.function_tracker
    virtual_callables = ctx.virtual_callables
    val = user_ns.get(var_name)

    if is_cash_instrumentation(val):
        # cash's own shim over a builtin. Contribute nothing -- exactly as this
        # name would if cash were not installed.
        return

    if is_module_like(var_name, val, ctx.virtual_modules or set()):
        # Narrowed to the names the statement reads when that is safe; see
        # `lineage_formula.module_read_lineage`, which the output lineage on
        # both engines calls too, so all three agree.
        narrowed = module_read_lineage(function_tracker, var_name, val, code)
        if narrowed is not None:
            parts.module_source_hashes.append(f"{var_name}:{narrowed}")
            return
        # Where the simulation has the module at this statement, that: a
        # statement that set state on it moved its lineage, and the runtime
        # keyed this one with the lineage the module had when it ran.
        lineage = (ctx.virtual_lineage or {}).get(var_name) or variable_lineage.get(var_name)
        if lineage:
            parts.module_source_hashes.append(f"{var_name}:{lineage}")
            logger.debug("[CACHE_KEY] Module component for %r: %.12s...", var_name, lineage)
        return

    lineage = resolve_lineage(
        var_name,
        variable_lineage,
        value=val,
        virtual=ctx.virtual_lineage or {},
        compute_hash_fn=ctx.compute_hash_fn,
    )
    if lineage:
        parts.input_hashes.append(key_lineage(var_name, lineage, variable_lineage))
        logger.debug("[CACHE_KEY] Input %r resolved to: %.16s...", var_name, lineage)

    if val is None and lineage and virtual_callables and var_name not in user_ns:
        virtual = virtual_callables.get(virtual_callable_key(lineage, var_name))
        if virtual is not None:
            parts.func_source_hashes.append(f"{var_name}:{virtual.source_hash}")
        return

    if val is not None and callable(val) and not isinstance(val, type) and function_tracker is not None:
        try:
            func_hash = function_tracker.get_function_source_hash(val)
            if func_hash is not None:
                parts.func_source_hashes.append(f"{var_name}:{func_hash}")
                logger.debug("[CACHE_KEY] Func component for %r: %.12s...", var_name, func_hash)
        except (AttributeError, TypeError, ValueError, OSError) as exc:
            logger.debug("[CACHE_KEY] Failed to get function source hash for '%s': %s", var_name, exc)


def _collect_output_module_hashes(
    outputs: set[str],
    code: str,
    variable_lineage: dict[str, str],
    user_ns: Mapping[str, Any],
) -> list[str]:
    """Return ``["out:var:hash", ...]`` entries for output variables that are modules.

    Handles three output shapes:
    * ``import trackmod``               → output is a ModuleType
    * ``from X import Y`` (callable)    → output is a callable from a tracked module
    * ``from X import Y`` (non-callable)→ parse AST to find the source module
    """
    hashes: list[str] = []
    bound = bound_names(code)
    for out_var in sorted(outputs):
        # Only a name the statement binds: ``mylib.K = 7`` or
        # ``mylib.LOG.append(x)`` changes the module in place, and the
        # runtime routes it into the outputs only after keying it.
        if out_var not in variable_lineage or (bound is not None and out_var not in bound):
            continue
        val = user_ns.get(out_var)
        if instance_of(val, types.ModuleType):
            hashes.append(f"out:{out_var}:{variable_lineage[out_var]}")
            logger.debug("[CACHE_KEY] Output module lineage for %r: %.12s...", out_var, variable_lineage[out_var])
        elif callable(val):
            obj_module = attribute_or(val, "__module__", None)
            if obj_module and obj_module in variable_lineage:
                hashes.append(f"from_out:{out_var}:{obj_module}:{variable_lineage[obj_module]}")
                logger.debug(
                    "[CACHE_KEY] from-import output module lineage for %r (module %r): %.12s...",
                    out_var,
                    obj_module,
                    variable_lineage[obj_module],
                )
        else:
            # Non-callable from-import: parse AST to find source module
            entry = _from_import_constant_hash(out_var, code, variable_lineage)
            if entry:
                hashes.append(entry)
    return hashes


def _from_import_constant_hash(
    out_var: str,
    code: str,
    variable_lineage: dict[str, str],
) -> str | None:
    """Return a lineage hash entry for a ``from X import Y`` where Y is a non-callable constant."""
    try:
        tree = ast.parse(code.strip())
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    imported_name = alias.asname or alias.name
                    if imported_name == out_var:
                        from_mod = node.module
                        if from_mod in variable_lineage:
                            logger.debug(
                                "[CACHE_KEY] from-import constant output lineage for %r (module %r): %.12s...",
                                out_var,
                                from_mod,
                                variable_lineage[from_mod],
                            )
                            return f"from_out:{out_var}:{from_mod}:{variable_lineage[from_mod]}"
                        break
    except SyntaxError:
        pass
    return None


def _joined(hashes: list[str]) -> str:
    """``":"`` and the sorted *hashes* joined by ``":"``; empty for none."""
    return ":" + ":".join(sorted(hashes)) if hashes else ""


def _callee_deps(
    sorted_inputs: list[str],
    ctx: CacheKeyContext,
    unfollowed: set[str] | None = None,
    by_string: set[str] | None = None,
    module_classes: dict[int, type] | None = None,
    by_string_traced: set[str] | None = None,
    written: Collection[str] = (),
) -> list[str]:
    """The key component for the globals the called functions reach for.

    Those are read at CALL time, including any bound BELOW this statement,
    which the input-lineage path structurally cannot see, because it is
    built when the ``def`` runs and only looks upward. Empty when there are
    none, so a statement that calls no user-defined function keeps a
    byte-identical key.
    """
    virtual = (
        virtual_namespace(
            ctx.virtual_callables,
            ctx.virtual_lineage or {},
            ctx.variable_lineage,
            ctx.virtual_modules or set(),
        )
        if ctx.virtual_callables
        else None
    )
    imported: set[str] = set()
    deps = called_function_dependencies(
        sorted_inputs,
        ctx.user_ns,
        ctx.variable_lineage,
        virtual,
        simulated=ctx.virtual_lineage,
        unfollowed=unfollowed,
        by_string=by_string,
        module_classes=module_classes,
        by_string_traced=by_string_traced,
        body_imports=imported,
        written=written,
    )
    return deps + _body_import_parts(imported) if imported else deps


#: ``code object -> the modules its own instructions import``.
_IMPORTED_BY: LruMemo[tuple[types.CodeType, object], frozenset[str]] = LruMemo(CODE_OBJECTS)


def _imported_by(code: types.CodeType, package: str | None | object = None) -> frozenset[str]:
    """The modules *code* imports when it runs, by their full names: a
    relative one (``from .helper import scale``, ``from . import helper2``)
    resolved against *package*, or the package of the loaded module whose
    file *code* is in when none is given, and each name ``from pkg import
    x`` takes as ``pkg.x`` too, which may be a submodule. `_UNKNOWN_PACKAGE`
    stands for a relative one whose package cannot be told."""
    if package is None:
        package = _UNREAD_PACKAGE
    found = _IMPORTED_BY.get((code, package))
    if found is None:
        found = _IMPORTED_BY[(code, package)] = frozenset(_imports_of(code, package))
    return found


#: What `_imported_by` gives for a relative import whose package is unknown.
_UNKNOWN_PACKAGE = "<unknown package>"


def _imports_of(code: types.CodeType, package: str | None | object) -> Iterator[str]:
    for level, name, fromlist in imports_of(code):
        if level > 0:
            if package is _UNREAD_PACKAGE:
                package = _package_of(code.co_filename)
            if not package:
                yield _UNKNOWN_PACKAGE
                continue
            base = package.rsplit(".", level - 1)[0] if level > 1 else package  # type: ignore[union-attr]
            name = f"{base}.{name}" if name else base
        if name:
            yield name
            for item in fromlist:
                if item != "*":
                    yield f"{name}.{item}"


_UNREAD_PACKAGE = object()

#: How many functions of the user's modules `_module_body_imports` follows.
_MODULE_FUNCTIONS_FOLLOWED = 256


def _module_body_imports(value: Any, user_ns: Mapping[str, Any], found: set[str]) -> bool:
    """Add to *found* the modules a function or class of the user's modules
    imports as it runs, in its body and in the code of its module it calls
    (`_imported_by`), and say whether every relative one's package is known.

    The notebook's walk resolves names in the notebook: ``K().run(vals)`` in
    a module's ``g`` names a ``K`` the notebook does not hold, so ``from
    .helper import scale`` in ``K.run`` was in no key and an edited and
    reloaded ``helper`` served the old result. Each function's names are
    resolved in its own globals here, and a relative import against their
    ``__package__``: the module may be gone from ``sys.modules``
    (``del sys.modules["pkg.api"]``), where its file can no longer name it.
    """
    complete = True
    seen: set[int] = set()
    pending = [value]
    while pending and len(seen) < _MODULE_FUNCTIONS_FOLLOWED:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if issubclass(type(current), type):
            if _in_users_module(attribute_or(current, "__module__", None)):
                pending.extend(_members_of(current))
            continue
        if type(current) is not types.FunctionType:
            continue
        namespace = current.__globals__
        filename = current.__code__.co_filename or ""
        if namespace is user_ns or is_pseudo_filename(filename) or not is_user_path(filename):
            # The notebook's own code is walked by the caller; a library's
            # is followed no further, as a library's state is not keyed.
            continue
        package = namespace.get("__package__") or None
        for code in _nested_codes(current.__code__):
            imported = _imported_by(code, package if package is not None else _UNREAD_PACKAGE)
            complete = complete and _UNKNOWN_PACKAGE not in imported
            found.update(imported - {_UNKNOWN_PACKAGE})
            for ref in code.co_names:
                held = namespace.get(ref)
                if type(held) is types.FunctionType or issubclass(type(held), type):
                    pending.append(held)
                elif held is not None and attribute_or(type(held), "__module__", None) not in _PLAIN_MODULES:
                    # An object of a class of the user's (``INST = K()``,
                    # then ``INST.run(vals)``): its methods run.
                    pending.append(type(held))
    return complete


#: Modules whose objects' classes the walk need not look at.
_PLAIN_MODULES = frozenset({"builtins", "types", "typing", "collections", "functools"})


def _in_users_module(name: Any) -> bool:
    """Is the module named *name* loaded from a file of the user's?"""
    module = sys.modules.get(name) if isinstance(name, str) else None
    filename = attribute_or(module, "__file__", None) if module is not None else None
    return isinstance(filename, str) and is_user_path(filename)


def _members_of(cls: type) -> list[Any]:
    """The functions a class body holds: its methods, those a static or
    class method wraps and a property's accessors."""
    members: list[Any] = []
    try:
        held = list(class_dict(cls).values())
    except Exception:  # noqa: BLE001 - fails open: a metaclass that answers no lookup: its methods are not followed
        return members
    for member in held:
        if type(member) in (staticmethod, classmethod):
            member = member.__func__
        if type(member) is property:
            members.extend(f for f in (member.fget, member.fset, member.fdel) if f is not None)
        elif type(member) is types.FunctionType:
            members.append(member)
    return members


def _package_of(filename: str) -> str | None:
    """The package of the loaded module whose file is *filename*."""
    for module in list(sys.modules.values()):
        if attribute_or(module, "__file__", None) == filename:
            return attribute_or(module, "__package__", None) or None
    return None


def _body_import_parts(modules: Iterable[str]) -> list[str]:
    """A component for each module of the user's a called function imports
    in its body: what its file holds now. ``from um3 import scale`` binds a
    local no global lineage follows, so ``um3.py`` edited and reloaded
    (``importlib.reload``) served the call what the old ``scale`` returned.
    By its file, found without importing it, so a key built before the
    first call, after it and in the simulation agree."""
    parts = []
    for name in sorted(modules):
        path = module_file(name)
        if not path or not path.endswith(".py") or not is_local_module(types.SimpleNamespace(__file__=path)):
            continue
        parts.append(f"bodyimport:{name}:{read_module_source_hash(path) or 'unread'}")
    return parts


def _recorded_reads_component(
    code: str, ctx: CacheKeyContext, statement: str, held_code: bool = False, by_code: bool = False
) -> tuple[str, str]:
    """What the environment reads in *code* return and what the data of the
    user's modules it reads holds (``recorded_reads.read_parts``), for its key.

    Read now for the runtime's own key, and recorded under *statement* (the
    rest of the key, less the globals the called functions read). Any other key -- the simulation's above all -- runs
    where the environment and the modules hold what the whole notebook left
    in them, so an ``os.environ["MODE"] = "b"`` or a ``mylib.K = 7`` in a
    cell below a reader would re-key the reader and send it to run again: a
    value a statement of the notebook changed is taken from the record. One
    changed outside the notebook's cells is read now
    (``recorded_reads.choose``).

    With *by_code*, a statement's key, the runtime's reads are also kept by
    the statement's text (``ReadRecord.read_by_code``), for the upstream
    check's plan and its NOTEBOOK-SETTING-ABOVE.

    With *held_code*, a call's key, also which function each module
    attribute it reaches holds now (``ReadParts.code_at``): within one
    statement the module keeps its lineage, so ``m.get = two`` in a callee
    left the next call keyed as the one that read ``one``, and served it.

    Returns the component and, apart, its environment part.
    """
    record = ctx.reads
    live = read_parts(code, ctx.user_ns, held_code)
    held = live.code_at
    taken = live
    if record is not None:
        digest = hashlib.sha256(statement.encode("utf-8")).hexdigest()
        if ctx.record_reads:
            record.seen[digest] = live
            if by_code and (live.env or live.mod):
                record.read_by_code[code] = live
            elif by_code:
                record.read_by_code.pop(code, None)
            watch(live, record)
        else:
            recorded = record.seen.get(digest)
            if recorded is not None:
                taken = choose(recorded, live, record.writes, ctx.in_notebook, ctx.made_above)
    return taken.component() + held, environment_parts_component(taken.env)


def compute_cache_key(
    code: str,
    inputs: set[str],
    *,
    ctx: CacheKeyContext,
    outputs: set[str] | None = None,
    occurrence_index: int = 0,
    namespace: str = "stmt",
) -> CacheKeyResult:
    """Compute the cache key for a statement.

    This is THE canonical function for building cache keys. Every call site
    in the codebase must delegate here so that the key structure never
    diverges.

    Parameters
    ----------
    code : str
        The source code of the statement.
    inputs : set[str]
        Variable names detected as inputs by CodeAnalyzer.
    ctx : CacheKeyContext
        Bundles environment state (lineage, namespace, trackers).
    outputs : set[str], optional
        Variable names detected as outputs by CodeAnalyzer. Used for import
        statements where the OUTPUT is a module — the module's lineage is
        included in the cache key so that re-importing after a module reload
        produces a different key.
    occurrence_index : int, optional
        Zero-based occurrence index for duplicate statements within a cell.
        When the same statement appears multiple times (e.g., ``c.increment()``
        repeated 3 times), each occurrence gets a unique index (0, 1, 2) to
        ensure distinct cache keys. Defaults to 0 (first occurrence).
    namespace : str, optional
        Key-space prefix. ``"stmt"`` (default) for statements; ``"call"`` for
        sub-statement call units. Namespacing rather than a second builder
        keeps every key built in this one function: one place computes
        the combined hash, and the prefix only decides which space it lands
        in. ``write_provenance_key``'s ``writeprov:`` is the same pattern.

    Returns
    -------
    tuple of (cache_key, source_hash, input_hashes, func_source_hashes, module_source_hashes)
        - cache_key: The final ``stmt:xxxx`` cache key string.
        - source_hash: SHA-256 of the code.
        - input_hashes: Ordered list of input lineage hashes (excluding modules).
        - func_source_hashes: List of ``"var:hash"`` strings for function sources.
        - module_source_hashes: List of ``"var:hash"`` strings for tracked modules.
    """
    source_hash = statement_source_hash(code)

    parts = _KeyParts()
    sorted_inputs = sorted(inputs)
    for var_name in sorted_inputs:
        if var_name in ("get_ipython", "__builtins__"):
            continue
        _process_input_var(var_name, ctx, parts, code=code)
    input_hashes = parts.input_hashes
    func_source_hashes = parts.func_source_hashes
    module_source_hashes = parts.module_source_hashes

    # For import statements, also include source hashes for OUTPUT modules.
    # When `import trackmod` is re-executed after module reload, the cache key
    # must differ from the pre-reload key. Otherwise the backend cache returns
    # the old module object even though importlib already reloaded it.
    if outputs:
        module_source_hashes.extend(_collect_output_module_hashes(outputs, code, ctx.variable_lineage, ctx.user_ns))
    func_component = _joined(func_source_hashes)
    module_component = _joined(module_source_hashes)

    # Include occurrence index so duplicate statements within a cell get
    # distinct keys (first occurrence is ``occ0``).
    occurrence_component = f":occ{occurrence_index}"
    unfollowed: set[str] = set()
    by_string: set[str] = {THE_STATEMENT} if statement_looks_up_by_string(code, ctx.user_ns) else set()
    module_classes: dict[int, type] = {}
    traced: set[str] = set()
    # A ``def`` walks none of the helpers defined below it that its body
    # calls (`def_time_names`): bound on the next Run All and not on the
    # first, what their code names (``tree.get``) gave the function another
    # lineage there. A key reading the function walks them at the call.
    callee_deps = _callee_deps(
        sorted(def_time_names(code, inputs, ctx.user_ns, ctx.virtual_modules or (), ctx.virtual_lineage or ())),
        ctx,
        unfollowed,
        by_string,
        module_classes,
        traced,
        # The simulation's outputs include the globals a callee writes
        # (`StatementLineage`), keyed as they stood before the statement.
        written=outputs or () if ctx.virtual_lineage is not None else (),
    )
    followed = ctx.traced and lookups_followed(code, by_string, traced, ctx.user_ns)
    # The code of the user's modules whose classes' objects the inputs hold
    # (``orders = pickle.load(f)`` of ``mylib.Order`` objects): no lineage
    # of the inputs need pass through the module, yet ``o.total()`` runs its
    # code. With the callees' globals, so the outputs' lineage carries it
    # too (``recorded_reads_lineage_component``). None when they hold none.
    held_modules, unkeyed_modules = held_module_parts(module_classes.values()) if module_classes else ([], set())
    callee_deps.extend(held_modules)
    # And the data of those modules their methods read: a cell's
    # ``mylib.K = 7`` leaves the files as they were.
    held_data = held_data_part(module_classes.values(), ctx.user_ns) if module_classes else None
    if held_data:
        callee_deps.append(held_data)
    callee_globals = f":callees:{':'.join(callee_deps)}" if callee_deps else ""
    callee_component = ""
    if unfollowed:
        # A value too large to find every notebook function in: what those
        # functions read is not in the key, so no key may match it. The
        # runtime runs the statement uncached and says why
        # (``unkeyed_reach``).
        callee_component += f":unfollowed:{','.join(sorted(unfollowed))}:{secrets.token_hex(16)}"
    if by_string and followed:
        # What the string found is in the trace of the run, checked before
        # it is served (``lookups_followed``).
        callee_component += f":by-string-traced:{','.join(sorted(by_string))}"
    elif by_string:
        # Code reaching a function by a name spelled at run time: what that
        # function reads is not in the key either (``unkeyed_reach``).
        callee_component += f":by-string:{','.join(sorted(by_string))}:{secrets.token_hex(16)}"
    if unkeyed_modules:
        # A module of the user's whose file cannot be read: what its
        # classes' methods run is in no key (``unkeyed_reach``).
        callee_component += f":unkeyed-modules:{','.join(sorted(unkeyed_modules))}:{secrets.token_hex(16)}"
    # Code the notebook installed on a library class (a pandas accessor, a
    # patched method) that the statement reaches by attribute. Empty when
    # there is none, so every other key is unchanged.
    installed = installed_code_parts(code, sorted_inputs, ctx.user_ns, ctx.variable_lineage)
    if installed:
        callee_component += ":" + ":".join(installed)

    combined_hash_str = (
        f"{source_hash}:{':'.join(input_hashes)}{func_component}{module_component}"
        f"{occurrence_component}{callee_globals}{callee_component}"
    )
    unmatched = bool(unfollowed or (by_string and not followed) or unkeyed_modules)
    # What the environment reads in the statement return and the data of the
    # user's modules it reads hold: a new value is a new entry. Last, and only
    # when there is some, so every other key is unchanged. Recorded under the
    # rest of the key less the callees' globals: the simulation keys those
    # with the lineages the kernel holds now, which a cell below moved on
    # (``C["t"].append(1)`` under ``a = mode() + rated(5)``, ``rated``
    # reading ``C``), so it never found the record and keyed the reader with
    # the environment as the whole notebook left it.
    reads, environment = _recorded_reads_component(
        code,
        ctx,
        f"{namespace}:{source_hash}:{':'.join(input_hashes)}{func_component}{module_component}"
        f"{occurrence_component}{callee_component}",
        held_code=namespace == "call",
        by_code=namespace == "stmt",
    )
    combined_hash_str += reads
    # A routine at a module's attribute the call reads that could not be
    # digested: what the call runs is not in the key (`held_code_at_digest`).
    unread_routine = namespace == "call" and unread_routine_in(reads)
    combined_hash = hashlib.sha256(combined_hash_str.encode("utf-8")).hexdigest()
    cache_key = f"{namespace}:{combined_hash}"
    if unmatched:
        stable = f"{source_hash}:{':'.join(input_hashes)}{occurrence_component}"
        _remember_draw_key(cache_key, f"{namespace}:draw:" + hashlib.sha256(stable.encode("utf-8")).hexdigest())
    elif (
        callee_deps
        and namespace == "stmt"
        and ctx.reads is not None
        and ctx.virtual_lineage is not None
        and not ctx.record_reads
    ):
        # The simulation's key: a draw moves the stream by the key the
        # statement's last run had, with the callees' globals that run was
        # keyed with, as its outputs' lineage carries them
        # (``recorded_reads_lineage_component``). Keyed as the kernel holds
        # them now, which a statement below changed in place (``CFG['k'] =
        # 0`` under ``t = [add(6), next(stream)]``), the stream came out at
        # another lineage than the run left it at, and the cell below had
        # the drawing statement run again.
        last_run = ctx.reads.callees_by_code.get(code)
        if last_run is not None and list(last_run) != callee_deps:
            ran_callees = f":callees:{':'.join(last_run)}" if last_run else ""
            ran = (
                f"{source_hash}:{':'.join(input_hashes)}{func_component}{module_component}"
                f"{occurrence_component}{ran_callees}{callee_component}{reads}"
            )
            _remember_draw_key(cache_key, f"{namespace}:" + hashlib.sha256(ran.encode("utf-8")).hexdigest())
    elif ctx.record_reads:
        # The runtime's own key moves the stream by itself, whatever a
        # simulation that built the same key noted above.
        _DRAW_KEYS.pop(cache_key, None)
    if ctx.reads is not None:
        if reads:
            ctx.reads.by_key[cache_key] = reads
        if environment:
            ctx.reads.environment_by_key[cache_key] = environment
        if callee_deps:
            # The globals the callees read are in the key, so they belong in
            # what the outputs carry below: ``CFG["round"] = 1`` re-keys
            # ``res = summarize(raw)``, and ``report = render(res)`` must
            # miss too (``recorded_reads_lineage_component``).
            ctx.reads.callees[cache_key] = tuple(callee_deps)
        if ctx.record_reads and namespace == "stmt":
            # What the runtime keyed this statement's callee globals with,
            # for the simulation: it keys them with the lineages the
            # kernel holds NOW, which later cells moved on (a log a
            # function below appends to), so its key, and the lineage
            # built from it, would differ from what the run recorded.
            ctx.reads.callees_by_code[code] = tuple(callee_deps)

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "[CACHE_KEY] Code: %.80s... | source_hash: %.12s... | input_hashes: %s | func: %s | module: %s | "
            "cache_key: %.30s...",
            code,
            source_hash,
            [h[:12] + "..." for h in input_hashes],
            func_component[:30] or "(none)",
            module_component[:30] or "(none)",
            cache_key,
        )

    result = CacheKeyResult(cache_key, source_hash, input_hashes, func_source_hashes, module_source_hashes)
    body_imported = [part.split(":")[1] for part in callee_deps if part.startswith("bodyimport:")]
    if body_imported:
        remember_body_imports(cache_key, body_imported)
    if unmatched or unread_routine:
        result.matches_nothing = True
    return result


#: The modules of the user's a statement's or call's callees import in their
#: body (`_body_import_parts`), by its key, most recent last.
_BODY_IMPORTS: dict[str, tuple[str, ...]] = {}
_BODY_IMPORTS_MAX = 4096


def remember_body_imports(cache_key: str, modules: Iterable[str]) -> None:
    """Note that the run keyed *cache_key* imports *modules* in a callee's body."""
    _BODY_IMPORTS[cache_key] = tuple(modules)
    if len(_BODY_IMPORTS) > _BODY_IMPORTS_MAX:
        del _BODY_IMPORTS[next(iter(_BODY_IMPORTS))]


def body_imports_of(cache_key: str) -> tuple[str, ...]:
    """The modules the run keyed *cache_key* imports in a callee's body."""
    return _BODY_IMPORTS.get(cache_key, ())


def unloaded_body_imports(cache_key: str) -> tuple[str, ...]:
    """The modules the callees of the run keyed *cache_key* may import in
    their body that are not loaded yet: those its run may import."""
    return tuple(name for name in _BODY_IMPORTS.get(cache_key, ()) if name not in sys.modules)


def imported_since(unloaded: Iterable[str]) -> list[str] | None:
    """Those of *unloaded* (`unloaded_body_imports`) loaded now: what the
    run imported. Not the list its code names: ``from .noisy import scale``
    on a branch that did not run imports nothing."""
    return [name for name in unloaded if name in sys.modules] or None


def import_body_modules(modules: Iterable[str] | None) -> None:
    """Import those of *modules*, the modules a run imported in its callees'
    bodies (`imported_since`), that are not loaded, as the run did: a hit
    served after a restart left ``pkg.helper`` unimported, and
    ``importlib.reload(sys.modules["pkg.helper"])`` in a cell below raised
    the ``KeyError`` plain Python does not."""
    for name in modules or ():
        if name in sys.modules:
            continue
        try:
            importlib.import_module(name)
        except Exception:  # fails closed
            logger.debug("[CACHE_KEY] Could not import %s for a hit", name, exc_info=True)


#: The key a draw moves a generator or stream by (`draw_key`), for each key
#: built to match no entry, most recent last.
_DRAW_KEYS: dict[str, str] = {}
_DRAW_KEYS_MAX = 4096


def _remember_draw_key(cache_key: str, stable: str) -> None:
    _DRAW_KEYS[cache_key] = stable
    if len(_DRAW_KEYS) > _DRAW_KEYS_MAX:
        del _DRAW_KEYS[next(iter(_DRAW_KEYS))]


def draw_key(cache_key: str) -> str:
    """The key a draw of the statement keyed *cache_key* moves what it drew
    from by: *cache_key* itself, but for a key built to match no entry
    (code reaching a name by a string, ``NS = next(NSS)(globals())``),
    whose random part differs on every build. Then its source and inputs'
    lineages, which the runtime and the simulation read alike: the moved
    ``NSS`` came out at another lineage in each, and the simulation ran the
    draw again."""
    return _DRAW_KEYS.get(cache_key, cache_key)
