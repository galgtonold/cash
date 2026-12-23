"""The runtime merge layer for the cacheability decision.

``cacheability.py`` owns the pure-AST half (``StatementAnalysis``).  This
module owns the **merge**: it combines that AST analysis with the user
annotation, the ``@stateful`` registry, the forbidden-function scan, and
the variable-lineage state into one verdict.

The merge has five reason-sources.  The first that triggers wins; later
sources are not consulted, which keeps the per-statement hot path short.

Reason-source order (deterministic):

1. ``@cash:no-cache`` annotation
2. Calls the forbidden-function scan refuses: the clock, a fresh id, ``input``
3. ``@stateful`` function calls, and calls into user code that writes files
4. In-place mutations + side effects (from ``StatementAnalysis``)
5. Input variable missing lineage

``# @cash:assume-safe`` on the statement waives the side effects -- a call
into user code that writes files (3) and the side effects of (4) -- and
nothing else: a hit skips them, which is what the user has said is fine (a
POST that only runs a query, say). What the clock or ``input`` return (2) is
not a side effect but a value, and a hit would replay the first one.

The function takes the runtime hooks (purity lookup, forbidden scan) as
callables so this module does not have to import ``purity`` or
``analysis``.  That keeps the dependency picture in this file honest:
every input the decision reads is in the signature.

The "should this input be skipped for lineage-check purposes?" predicate
is inlined as ``is_lineage_exempt`` — it's purely a property of the
value (module type, private callable, etc.) and has no production
override, so no hook indirection is justified.
"""

from __future__ import annotations

import ast
import collections
import logging
import sys
import types
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from cash import _plain_data
from cash._user_attrs import builtin_items
from cash.analysis.analysis_budget import ANALYSIS_BUDGET_REASON, AnalysisBudgetExceeded
from cash.analysis.annotations import CacheAnnotation
from cash.analysis.ast_util import called_dotted_names, parse_cached
from cash.analysis.cacheability import StatementAnalysis
from cash.analysis.namespace_effects import statement_user_pyplot_call, statement_user_writer_call
from cash.analysis.purity_report import UNSEEN_SOURCE_READ
from cash.diagnostics import warn_diagnostic
from cash.exceptions import CashCacheIneffectiveWarning, CashImpurityWarning
from cash.value_types import BUILTIN_NAMES, mro_kind

from .._type_memo import class_name
from .._user_attrs import has_attribute, plain_getattr

logger = logging.getLogger(__name__)

__all__ = [
    "CacheabilityVerdict",
    "analysis_failed",
    "cacheability_verdict",
    "decide_cacheability",
    "identity_coupled_reason",
    "receiver_is_identity_coupled",
    "unreadable_called",
]

# --- Identity-coupled library objects ---------------------------
#
# Some objects are only *correct* while they ARE the object a library global
# points at.  pyplot keeps a process-wide registry of the "current figure"
# (``matplotlib._pylab_helpers.Gcf``); ``plt.savefig()`` / ``plt.title()`` /
# ``plt.show()`` act on whatever that registry says is current — NOT on the
# user's variable.
#
# Caching such an object is actively harmful.  The RAM tier deep-copies every
# value it stores (``InMemoryBackend._safe_deep_copy``).  ``Figure.__getstate__``
# records that the figure was registered with pyplot, so ``Figure.__setstate__``
# on the COPY calls ``Gcf._set_new_active_manager`` and makes *the cache's
# private snapshot* the current figure.  From then on the user draws on their
# own figure while ``plt.savefig()`` writes the snapshot — a blank image, on the
# FIRST run, with no error.  Deep-copying a bare Axes does the same thing: it
# drags its ``.figure`` along.
#
# The trade is entirely one-sided — a Figure costs ~0.04s to build — so there is
# no scenario in which caching one pays for the risk.  Refuse outright.
#
# DETECTION: matplotlib is an OPTIONAL dependency, so this path must never
# import it (shipped an unimportable package exactly that way). We walk
# the MRO and compare ``module.qualname`` STRINGS, which imports nothing.  We
# match the BASE classes, not the leaf: ``Axes3D`` lives in ``mpl_toolkits`` but
# inherits ``_AxesBase``, and a user subclass leafs in ``__main__``.  Matching
# the bases also keeps this precise — ``Line2D`` is an ``Artist`` but is not
# identity-coupled, so it stays cacheable.
_IDENTITY_COUPLED_BASES: Mapping[str, str] = {
    "matplotlib.figure.FigureBase": "matplotlib Figure",  # Figure, SubFigure
    "matplotlib.axes._base._AxesBase": "matplotlib Axes",  # Axes + every projection
}

# ``fig, axes = plt.subplots(2, 2)`` binds ``axes`` to a numpy object-array of
# Axes, ``plt.subplot_mosaic(...)`` returns ``dict[str, Axes]``, and a function
# may return ``{"mean": ..., "fig": fig}``: a top-level type check alone would
# cache the Figure inside. So the check walks every item of every builtin
# container (and of object-dtype numpy arrays) at every depth. A skipped item
# would be a cached Figure, so there is no count or depth limit; the walk is
# iterative with an ``id()`` seen set, which makes it cycle-safe. Numeric numpy
# arrays and plain scalars are skipped by type, since they cannot hold an Axes.
_SCAN_CONTAINERS: tuple[type, ...] = (list, tuple, set, frozenset, collections.deque)
_SCALAR_TYPES: frozenset[type] = frozenset({int, float, complex, bool, str, bytes, type(None)})

_SKIP_INPUT_NAMES: frozenset[str] = frozenset({"get_ipython", "__builtins__", "print", "__name__", "__doc__"})


def is_lineage_exempt(var_name: str, val: Any) -> bool:
    """Return True if *val* is a kind of input that never needs lineage tracking.

    Modules, ``get_ipython``, and bound / private callables (whose source
    is captured by other means) are exempt.  Used by ``has_missing_lineage``
    to decide whether absence of a lineage entry is a cacheability blocker.
    """
    if issubclass(type(val), types.ModuleType) or var_name == "get_ipython":
        return True
    return bool(callable(val) and (var_name.startswith("_") or has_attribute(val, "__self__")))


#: The modules that define the classes above: a value cannot be an instance of
#: one before its module is imported.
_COUPLED_MODULES: tuple[str, ...] = tuple(base.rpartition(".")[0] for base in _IDENTITY_COUPLED_BASES)


def _coupled_classes_loaded() -> bool:
    """Whether any module defining an identity-coupled class is imported."""
    return any(name in sys.modules for name in _COUPLED_MODULES)


def scans_containers() -> bool:
    """Whether `identity_coupled_reason` looks inside a container (it asks
    `_plain_data.is_tree` of one first): only once a module defining an
    identity-coupled class is imported."""
    return _coupled_classes_loaded()


def _coupled_kind(value: Any) -> str | None:
    """Return the friendly name if *value* is itself identity-coupled, else None."""
    return mro_kind(value, _IDENTITY_COUPLED_BASES, ("matplotlib",))


_EXHAUSTED = object()


def _container_items(value: Any) -> Any:
    """The items a container can hold a coupled object in, or None for a leaf."""
    if type(value) is dict:
        return (*value.keys(), *value.values())
    if type(value) in _SCAN_CONTAINERS:
        return value
    if issubclass(type(value), (dict, *_SCAN_CONTAINERS)):
        # A subclass's own methods may raise: what the builtin type holds.
        # By the real type: a proxy that only claims to be one is not opened.
        return builtin_items(value)
    if (
        plain_getattr(type(value), "__module__", None) == "numpy"
        and getattr(getattr(value, "dtype", None), "kind", "") == "O"
    ):
        return value.flat
    return None


def _coupled_kind_in_container(value: Any) -> str | None:
    """Return the friendly name if a container holds a coupled object at any depth.

    Walks list/tuple/set/frozenset/deque, ``dict`` keys and values, and
    object-dtype numpy arrays, item by item and level by level, so
    ``rows = list(axes)`` (a list of ndarrays of Axes) and a figure as the
    ninth entry of a result dict are both found. Each container is visited
    once (an ``id()`` seen set), which keeps a self-referential container
    from looping.
    """
    root_items = _container_items(value)
    if root_items is None:
        return None
    # Nothing to find when no module that defines a coupled class is loaded:
    # an instance needs its class. And plain data holds no object at all,
    # which a level-at-a-time look at the types answers without visiting each
    # item in Python: a parsed log of two million pairs took 19 s to walk, once
    # for every statement that named it.
    if not _coupled_classes_loaded():
        return None
    from cash.notebook.shared_objects import object_free_leaves

    if _plain_data.is_tree(value, object_free_leaves()):
        return None
    seen = {id(value)}
    # Types already found to be neither coupled nor a container: whether an
    # item is either is a question of its type, but for an array, whose dtype
    # decides. A list of 1.7 million numpy timedeltas asked it of each item:
    # 3.6 s for a ``plt.hist(deltas)`` plain Python ran in 4.5 s.
    leaves = set(_SCALAR_TYPES)
    stack = [iter(root_items)]
    while stack:
        item = next(stack[-1], _EXHAUSTED)
        if item is _EXHAUSTED:
            stack.pop()
            continue
        item_type = type(item)
        if item_type in leaves:
            continue
        kind = _coupled_kind(item)
        if kind is not None:
            return kind
        if id(item) in seen:
            continue
        items = _container_items(item)
        if items is not None:
            seen.add(id(item))
            stack.append(iter(items))
        elif item_type.__name__ != "ndarray":
            leaves.add(item_type)
    return None


def identity_coupled_reason(var_name: str, value: Any) -> str | None:
    """Return an ``uncacheable_reasons`` string if *value* must never be cached.

    ``None`` means "no objection".  See ``_IDENTITY_COUPLED_BASES`` for why
    these objects are refused.  This is a *value* check, so it runs
    after execution — the object does not exist yet when
    :func:`decide_cacheability` runs on a first run.
    """
    kind = _coupled_kind(value) or _coupled_kind_in_container(value)
    if kind is None:
        return None
    return (
        f"Identity-coupled object '{var_name}' ({kind}); caching it would "
        "detach pyplot's current figure from yours and make plt.savefig() "
        "write a blank image."
    )


def receiver_is_identity_coupled(value: Any) -> bool:
    """True when *value* is a live matplotlib Figure/Axes (or a container of them).

    A method call on such a receiver DRAWS on the figure — it adds artists or
    sets Axes state — regardless of what it *returns*.  ``ax.hist(...)`` returns a
    ``(counts, bins, BarContainer)`` data tuple yet mutates the Axes exactly like
    ``ax.plot(...)`` returns a ``Line2D``; keying the mutation decision on the
    RECEIVER (this predicate) rather than the return type is what tells
    ``ax.hist()`` (Axes -> in-place draw) apart from ``df.hist()`` (DataFrame ->
    genuinely receiver-pure, must not bump ``df``).

    Reuses the identity-coupled scan (direct value + full container
    walk for the ``fig, axes = plt.subplots(2, 2)`` object-array spelling), so it
    imports no matplotlib and covers subclasses/projections.
    """
    return bool(_coupled_kind(value) or _coupled_kind_in_container(value))


#: Failures already reported, so a statement that runs every time does not
#: repeat the same warning.
_REPORTED_FAILURES: set[tuple[str, str]] = set()


def analysis_failed(check: str, exc: BaseException, *, fix: str | None = None) -> str:
    """The uncacheable reason for a safety *check* that raised, warned once.

    A check whose job is to stop caching cannot answer "nothing found" when it
    crashed: the statement it could not judge runs uncached instead. One
    stopped by the statement's analysis budget (`analysis_budget`) did not
    crash: it is the budget's reason, with no warning.
    """
    if isinstance(exc, AnalysisBudgetExceeded):
        return ANALYSIS_BUDGET_REASON
    reason = f"cash could not {check} ({class_name(type(exc))}: {exc}), so the statement runs uncached"
    logger.debug("analysis failed: %s", reason, exc_info=exc)
    key = (check, class_name(type(exc)))
    if key not in _REPORTED_FAILURES:
        _REPORTED_FAILURES.add(key)
        try:
            warn_diagnostic(
                CashCacheIneffectiveWarning,
                "NOTEBOOK-ANALYSIS-FAILED",
                f"{reason}.",
                fix or "nothing to change in your code; please report the error so the check can handle it.",
            )
        except Exception:
            logger.debug("could not warn about a failed analysis", exc_info=True)
    return reason


class CacheabilityVerdict(NamedTuple):
    """:func:`cacheability_verdict`'s answer."""

    cacheable: bool
    reasons: list[str]
    #: Refused because what the statement binds can differ between two runs
    #: with the same key: it reads the clock or makes a fresh id, calls a
    #: ``@stateful`` function, or reads pyplot's current figure through a
    #: helper. It runs every time, and its outputs carry their value in their
    #: lineage, as a ``# @cash:no-cache`` statement's do, so what is cached
    #: below is keyed on the value this run gave.
    varies: bool = False
    #: Cacheable only if it does not touch pyplot when it runs: it calls a
    #: helper of the user's that can (``plot_tour`` behind ``run(...,
    #: plot=False)``), and the caller asked for that to be seen as it runs
    #: (*pyplot_seen_as_it_runs*). The reason to give when it does.
    unless_it_draws: str | None = None


def decide_cacheability(**kwargs: Any) -> tuple[bool, list[str]]:
    """Return ``(cacheable, reasons)`` for a statement: see
    :func:`cacheability_verdict`, which takes the same arguments."""
    verdict = cacheability_verdict(**kwargs)
    return verdict.cacheable, verdict.reasons


def cacheability_verdict(
    *,
    code: str,
    tree: ast.Module | None,
    inputs: set[str],
    outputs: set[str],
    annotation: CacheAnnotation | None,
    analysis: StatementAnalysis,
    user_ns: Mapping[str, Any],
    variable_lineage: Mapping[str, str],
    is_stateful_call: Callable[[str], bool],
    scan_forbidden: Callable[[str, Mapping[str, Any], ast.Module | None], list[str]],
    pyplot_seen_as_it_runs: bool = False,
) -> CacheabilityVerdict:
    """Return the verdict ``(cacheable, reasons, varies)`` for a statement.

    ``cacheable`` is ``True`` only when *all* reason-sources are silent.
    ``reasons`` is the list of human-readable strings that populate
    ``metrics['uncacheable_reasons']``.  An empty list means "cacheable."

    With *pyplot_seen_as_it_runs* (the caller records which code runs), a
    helper that can reach pyplot does not refuse the statement on its own:
    the verdict is cacheable with ``unless_it_draws`` set, and the caller
    refuses it after the run when pyplot's code ran. Refused for another
    reason, it is refused as before, for the helper.
    """
    if annotation is not None and annotation.no_cache:
        return CacheabilityVerdict(False, ["@cash:no-cache annotation"])
    waived = bool(getattr(annotation, "assume_safe", False))

    try:
        forbidden = scan_forbidden(code, user_ns, tree)
    except Exception as exc:  # noqa: BLE001 - an unjudged statement is not a pure one
        return CacheabilityVerdict(False, [analysis_failed("scan the statement for calls it must not cache", exc)])
    if forbidden:
        return CacheabilityVerdict(False, list(forbidden), varies=True)
    try:
        unread = _unanalysed_callee_reason(code, user_ns, waived)
    except Exception as exc:  # noqa: BLE001 - an unjudged statement is not a pure one
        return CacheabilityVerdict(False, [analysis_failed("check the functions the statement calls", exc)])
    if unread:
        # What it read is unknown, so its value may differ from run to run.
        return CacheabilityVerdict(False, [unread], varies=True)
    if not waived:
        try:
            ambient = _helper_ambient_reasons(code, user_ns)
        except Exception as exc:  # noqa: BLE001 - an unjudged statement is not a pure one
            return CacheabilityVerdict(False, [analysis_failed("check the functions the statement calls", exc)])
        if ambient:
            return CacheabilityVerdict(False, ambient, varies=True)

    try:
        # Bare names first, then ``helpers.announce(...)`` -- how a @stateful
        # function is called once it moves into a module; *is_stateful_call*
        # resolves a dotted spelling through modules only.
        for name in (
            *analysis.called_names,
            *sorted(called_dotted_names(tree if tree is not None else parse_cached(code))),
        ):
            if is_stateful_call(name):
                return CacheabilityVerdict(False, ["Calls @stateful function"], varies=True)
        # Every spelling of the call: ``save(...)``, and ``helpers.save(...)``
        # through a project module -- how a function reaches the notebook
        # after it moves into a module. Offered only bare names, the module
        # spelling was stored and a later run restored it without the write.
        found = None if waived else statement_user_writer_call(code, user_ns, tree)
        if found:
            name, writer = found
            return CacheabilityVerdict(
                False,
                [
                    f"Calls {name}(), which writes files ({writer}): a cache hit would skip the write "
                    "(# @cash:assume-safe caches it anyway)"
                ],
            )
        # A helper reading pyplot's current figure (``len(plt.gca().lines)``)
        # is display, as ``plt.gca()`` in the statement is: no key holds the
        # figure it reads.
        drawn = None if waived else statement_user_pyplot_call(code, user_ns, tree)
        drawn_reason = None
        if drawn:
            name, user = drawn
            drawn_reason = (
                f"Calls {name}(), which reads or changes pyplot's current figure through {user}: it runs every time"
            )
            if not pyplot_seen_as_it_runs:
                return CacheabilityVerdict(False, [drawn_reason], varies=True)
    except Exception as exc:  # noqa: BLE001 - an unjudged statement is not a pure one
        return CacheabilityVerdict(False, [analysis_failed("check the functions the statement calls", exc)])

    ast_reasons = analysis.skip_reasons(outputs, side_effects=not waived)
    if ast_reasons or has_missing_lineage(inputs, user_ns, variable_lineage):
        if drawn_reason is not None:
            return CacheabilityVerdict(False, [drawn_reason], varies=True)
        if ast_reasons:
            return CacheabilityVerdict(False, ast_reasons)
        return CacheabilityVerdict(False, ["Input variable missing lineage"])

    return CacheabilityVerdict(True, [], unless_it_draws=drawn_reason)


#: The fix line for a callee the analysis could not read, whose code is keyed.
_WAIVE_UNREAD_CALLEE = (
    "nothing to change in your code; please report the error so the check can handle it. If the function "
    "reads no clock and no fresh id, `# @cash:assume-safe` on the statement, or on the function's `def` "
    "line, caches the statement anyway: its code and the code it calls are still in the key."
)
#: The fix line where the waiver cannot help.
_UNSEEN_CALLEE = (
    "please report the error. `# @cash:assume-safe` does not cache this statement: a waiver accepts what "
    "the function reads, and here cash cannot see the function's code to tell when it changes."
)


def _unanalysed_callee_reason(code: str, user_ns: Mapping[str, Any], waived: bool = False) -> str | None:
    """Why *code* runs uncached when a function of the user's it calls
    cannot be analysed (`unanalysed_callees`), or None when it may be cached.

    What that function reads from the environment or the clock is unknown,
    and keyed without it a changed variable would be served the old result.
    NOTEBOOK-ANALYSIS-FAILED says so once per kind of failure.

    ``# @cash:assume-safe`` on the statement (*waived*), or on the ``def``
    line of each such function, accepts those reads, as it accepts a clock
    read cash named: the statement is cached. Its code is in the key by
    another path -- the functions the statement reaches are found from
    their bytecode (`reached_user_code`), a function defined in a cell is
    keyed by the lineage of its name and one of a local module by the
    module's source. Not where that path has nothing to read
    (`unkeyed_code`): the waiver cannot cover code cash cannot see.
    """
    from cash.notebook.lineage_formula import unanalysed_callees, unkeyed_code

    refused = None
    for fn, exc in unanalysed_callees(code, user_ns):
        name = plain_getattr(fn, "__qualname__", plain_getattr(fn, "__name__", "a function"))
        unseen = unkeyed_code(fn, user_ns)
        if unseen:
            return analysis_failed(
                f"read {name}(), which the statement calls, and cannot tell when its code changes ({unseen})",
                exc,
                fix=_UNSEEN_CALLEE,
            )
        if waived or refused is not None:
            continue
        if _def_line_waived(fn):
            continue
        refused = analysis_failed(
            f"read what {name}(), which the statement calls, reads from the environment",
            exc,
            fix=_WAIVE_UNREAD_CALLEE,
        )
    return refused


def _def_line_waived(fn: Any) -> bool:
    """Is ``# @cash:assume-safe`` on *fn*'s ``def`` line, or alone on the
    line above it? Read from the function's source, wherever it was
    defined: a module's file or a cell."""
    from cash.analysis.annotations import line_assumes_safe
    from cash.exceptions import SOURCE_RETRIEVAL_ERRORS
    from cash.source_reading import getsource

    try:
        lines = getsource(fn).splitlines()
    except SOURCE_RETRIEVAL_ERRORS:
        return False
    above = ""
    for line in lines:
        text = line.lstrip()
        if text.startswith(("def ", "async def ")):
            return line_assumes_safe(line) or (above.startswith("#") and line_assumes_safe(above))
        above = text
    return False


#: (function's code, read) pairs already warned about this session.
_AMBIENT_WARNED: set[tuple[int, str]] = set()


def _helper_ambient_reasons(code: str, user_ns: Mapping[str, Any]) -> list[str]:
    """Why *code* runs every time: a function of the user's it calls reads
    the clock, a fresh UUID or random bytes (`helper_ambient_reads`). Cached,
    the first value came back on every run without a word; KEY-AMBIENT-READ
    says so once per function and read."""
    from cash.notebook.lineage_formula import helper_ambient_reads

    found = helper_ambient_reads(code, user_ns)
    if any(issue.description.startswith(UNSEEN_SOURCE_READ) for _, issue in found) and unreadable_called(code, user_ns):
        # The statement calls a function with no text that may change or
        # read what no key holds: the check for those refuses it and says
        # which (NOTEBOOK-UNSEEN-WRITES), and the call cache's gate refuses
        # such a call on its own (`call_site_is_cacheable`). Said here too,
        # it would be said twice.
        found = [(fn, issue) for fn, issue in found if not issue.description.startswith(UNSEEN_SOURCE_READ)]
    reasons = []
    for fn, issue in found:
        name = plain_getattr(fn, "__qualname__", plain_getattr(fn, "__name__", "a function"))
        read = issue.description.partition(" - ")[0]
        via = f"{name}()"
        reasons.append(f"Runs {via}, which reads {read}: a cached result would freeze it, so it runs every time")
        mark = (id(plain_getattr(fn, "__code__", fn)), f"{issue.where}:{read}")
        if mark in _AMBIENT_WARNED:
            continue
        _AMBIENT_WARNED.add(mark)
        warn_diagnostic(
            CashImpurityWarning,
            code="KEY-AMBIENT-READ",
            what=(
                f"this statement runs {via}, which reads {read}. That value is not in "
                f"the cache key, so a cached result would return the first one on every run: "
                f"the statement runs every time instead."
            ),
            fix=_ambient_fix(read),
        )
    return reasons


def _ambient_fix(read: str) -> str:
    """The fix for KEY-AMBIENT-READ, with an example of the read it names:
    a clock example told a statement reading the environment nothing."""
    waive = "or mark the line `# @cash:assume-safe` to cache the first value on purpose."
    if read.startswith(UNSEEN_SOURCE_READ):
        return f"define the function with `def` in a cell or a module, so cash can read what it reads, {waive}"
    if "environ" in read or "getenv" in read:
        return (
            'read each variable by its name (os.environ.get("NAME")), or pass the values in '
            f'as arguments (run(cfg=os.environ.get("CFG"))), so the call can be cached, {waive}'
        )
    return f"pass the value in as an argument (stamp(x, now=time.time())) so the call can be cached, {waive}"


def unreadable_called(code: str, user_ns: Mapping[str, Any]) -> bool:
    """Does *code* call a function whose text cannot be read and that may
    change or read what no key holds (`unreadable_changers`)? The statement
    processor refuses such a statement with its own message, and the call
    cache's gate such a call (`call_site_is_cacheable`): the verdict here
    leaves the read out for them."""
    from cash.analysis.ast_util import called_names, handed_names
    from cash.notebook.statement.unseen_writes import called_methods, unreadable_changers

    tree = parse_cached(code)
    if tree is None:
        return False
    return bool(unreadable_changers(called_names(tree) | handed_names(tree) | called_methods(tree), user_ns))


def has_missing_lineage(
    inputs: set[str],
    user_ns: Mapping[str, Any],
    variable_lineage: Mapping[str, str],
) -> bool:
    """Return True if any input variable lacks tracked lineage."""
    for var_name in inputs:
        if var_name in _SKIP_INPUT_NAMES or var_name in BUILTIN_NAMES:
            continue
        if var_name not in user_ns:
            return True
        if var_name not in variable_lineage:
            val = user_ns[var_name]
            if not is_lineage_exempt(var_name, val):
                return True
    return False
