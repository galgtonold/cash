"""The function ``@cash.cache`` hands back: the caching wrapper, the stats
layer around it, and the API it carries (``cache_info``, ``cache_clear``,
``explain``)."""

from __future__ import annotations

import dataclasses
import functools
import inspect
import os
import sys
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .. import phase_times
from .._active import ACTIVE_CONFIG
from ..kept_state import reducers_run
from . import hit_memo
from .cached_function import new_stats
from .call_state import CACHE_MISS, CALL_ENTRY, enter_cached_call, exit_cached_call, result_held
from .script_pickling import expose_script_function, refuse_pickling_by_value

if TYPE_CHECKING:
    from ..backends import CacheBackend
    from ..config.schema import CashConfig
    from .backend_slot import BackendSlot
    from .cached_function import CachedFunction
    from .explain import CacheExplanation, Explainer
    from .maintenance import Maintenance
    from .registry import FunctionRegistry
    from .reporting import Notices
    from .rng import RngWatch
    from .runtime import CallRunner, KeyBuilder


def _backend_cache_dir(backend: CacheBackend | None) -> str | None:
    """The directory *backend* keeps entries in -- its disk tier's, if tiered."""
    directory = backend.local_dir if backend is not None else None
    return os.path.abspath(directory) if directory else None


def _count(stats: dict[str, Any], slot: list) -> None:
    """Add the entry THIS call logged to *stats*, if it logged one: a call
    that raised before its lookup, or went through uncounted, leaves it
    empty."""
    call = slot[0]
    if call is None:
        return
    if call["cache_hit"]:
        stats["hits"] += 1
        stats["total_time_saved"] += call.get("time_saved", 0.0)
        stats["lookup_seconds"] += call.get("execution_time", 0.0)
    else:
        stats["misses"] += 1
        stats["miss_overhead_seconds"] += call.get("cash_seconds") or 0.0
        missed = call["miss_reason"]
        stats["miss_reasons"][missed.kind] += 1
        if missed.changed:
            stats["changed"][missed.changed] += 1
        if call.get("not_stored"):
            stats["not_stored"][call["not_stored"]] += 1
        elif call.get("not_persisted"):
            stats["not_persisted"][call["not_persisted"]] += 1


class Wrappers:
    """Builds the wrapped function for one `Cash` instance.

    *config* and *locking* are read on every call, not once: a setting
    changed after decoration (``disable``, ``use_locking``) applies to the
    next call.

    What a wrapper closes over reaches the instance's collaborators through
    this object, so pickling a wrapper by value meets `__reduce__` first and
    says what to do instead of reporting a lock.
    """

    def __init__(
        self,
        config: Callable[[], CashConfig],
        locking: Callable[[], bool],
        registry: FunctionRegistry,
        backend_slot: BackendSlot,
        keys: KeyBuilder,
        runner: CallRunner,
        rng: RngWatch,
        explainer: Explainer,
        maintenance: Maintenance,
        notices: Notices,
    ) -> None:
        self._config = config
        self._locking = locking
        self._registry = registry
        self._backend_slot = backend_slot
        self._keys = keys
        self._runner = runner
        self._rng = rng
        self._explainer = explainer
        self._maintenance = maintenance
        self._notices = notices

    def __reduce__(self):
        """Refused like `Cash`'s own (`refuse_pickling_by_value`)."""
        refuse_pickling_by_value()

    def wrap(self, cf: CachedFunction) -> Callable:
        """The function ``@cash.cache`` returns for *cf*."""
        stats_wrapper = _with_defaults_of(cf.func, self._with_stats(cf, self.caching_wrapper(cf)))
        self._attach_api(cf, stats_wrapper)
        return stats_wrapper

    def caching_wrapper(self, spec: CachedFunction) -> Callable:
        """Build and return the caching wrapper for *spec*, sync or async.

        One wrapper for both: everything before and after the body is the
        same sync code (`CallRunner.lookup`, `CallRunner.body_scope`,
        `CallRunner.finish_miss`), and the two variants differ only in whether
        they await the body, so they cannot drift apart.
        """
        if inspect.iscoroutinefunction(spec.func):
            return self._async_caching_wrapper(spec)
        return self._sync_caching_wrapper(spec)

    def _async_caching_wrapper(self, spec: CachedFunction) -> Callable:
        """The caching wrapper of a coroutine function: the body is awaited."""
        func = spec.func
        runner = self._runner
        locking = self._locking

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            with reducers_run():
                call = runner.lookup(spec, args, kwargs, async_body=True)
            if call.outcome is not CACHE_MISS:
                # A result the key path produced by calling `func` itself
                # (no key) is a coroutine here: await it before handing back.
                if inspect.iscoroutine(call.outcome):
                    return await call.outcome
                return call.outcome

            async def compute() -> Any:
                with runner.body_scope(spec, call) as run:
                    # call.args: a ``key=`` call's iterators are copies (`split_for_key`).
                    run.res = await func(*call.args, **call.kwargs)
                    run.res_held = result_held(run)
                with reducers_run():
                    return runner.finish_miss(spec, call, run)

            if not locking():
                return await compute()
            return await runner.single_flight(spec, call, compute)

        return async_wrapper

    def _sync_caching_wrapper(self, spec: CachedFunction) -> Callable:
        """The caching wrapper of a plain function."""
        func = spec.func
        runner = self._runner
        locking = self._locking

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Its key, its hits and its store run the reducers of the
            # user's: the notebook refuses one only for its own statements.
            with reducers_run():
                call = runner.lookup(spec, args, kwargs, async_body=False)
                if call.outcome is not CACHE_MISS:
                    return call.outcome

                def compute() -> Any:
                    with runner.body_scope(spec, call) as run:
                        # call.args: a ``key=`` call's iterators are copies (`split_for_key`).
                        run.res = func(*call.args, **call.kwargs)
                        run.res_held = result_held(run)
                    return runner.finish_miss(spec, call, run)

                if locking():
                    return runner.compute_with_lock(spec, call, compute)
                return compute()

        return wrapper

    def _with_stats(self, cf: CachedFunction, wrapper: Callable) -> Callable:
        """Wrap *wrapper* with hit/miss stat tracking.

        Dispatches on whether *func* is a coroutine function so the stats
        update (from the entry `CallLog.log` left in this call's
        `CALL_ENTRY` slot) happens AFTER the await for async, and
        synchronously otherwise.
        """
        func, func_name, allow_random = cf.func, cf.name, cf.allow_random
        # Read through `cf` by the end-of-run summary too.
        stats = cf.stats
        warn_unseeded = self._rng.warn_unseeded_estimator_result
        phases = cf.phase_record = phase_times.record_for(func, func_name)

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def stats_wrapper(*args: Any, **kwargs: Any) -> Any:
                settings = self._config()
                if settings.disable:
                    stats["bypassed"] += 1
                    return await func(*args, **kwargs)
                token = ACTIVE_CONFIG.set(settings)
                slot: list = [None]
                slot_token = CALL_ENTRY.set(slot)
                pt = phase_times.new() if phase_times.ON else None
                pt_token = phase_times.CURRENT.set(pt) if pt is not None else None
                enter_cached_call()
                try:
                    result = await wrapper(*args, **kwargs)
                finally:
                    exit_cached_call()
                    if pt_token is not None:
                        phase_times.CURRENT.reset(pt_token)
                        phases.commit(pt, phase_times.outcome_of(slot[0], pt))
                    CALL_ENTRY.reset(slot_token)
                    ACTIVE_CONFIG.reset(token)
                    _count(stats, slot)
                    if slot[0] is None or not slot[0]["cache_hit"]:
                        hit_memo.forget(cf.hit_state)
                warn_unseeded(func_name, result, allow_random)
                return result

            return stats_wrapper

        fast_call = hit_memo.fast_call
        missed = hit_memo.MISS
        forget = hit_memo.forget
        fast_state = cf.hit_state = hit_memo.new_state()

        @functools.wraps(func)
        def sync_stats_wrapper(*args: Any, **kwargs: Any) -> Any:
            pt = phase_times.new() if phase_times.ON else None
            if fast_state is not None:
                # A call met before, while nothing its key reads has moved
                # (`hit_memo`): served without building the key again.
                if pt is None:
                    result = fast_call(fast_state, args, kwargs)
                    if result is not missed:
                        return result
                else:
                    # The copy a fast hit hands out (`InMemoryBackend.get`:
                    # the kept copy proved unheld, or a new one) is timed
                    # as its ``read.decode``, as an ordinary hit's is.
                    window = phase_times.open_window(pt, phase_times.FAST_PROBE)
                    try:
                        result = fast_call(fast_state, args, kwargs)
                    finally:
                        phase_times.close_window(pt, window)
                    if result is not missed:
                        phases.commit(pt, "fast_hit")
                        return result
                if fast_state[hit_memo.S_ACC].pending:
                    cf.hit_memo.flush()
            settings = self._config()
            # Before anything else: disabled means the function, and
            # nothing of cash's -- no key, no analysis, no lookup, no store.
            if settings.disable:
                stats["bypassed"] += 1
                return func(*args, **kwargs)
            # This instance's settings for the checks the call makes; see
            # ACTIVE_CONFIG.
            token = ACTIVE_CONFIG.set(settings)
            slot: list = [None]
            slot_token = CALL_ENTRY.set(slot)
            pt_token = phase_times.CURRENT.set(pt) if pt is not None else None
            enter_cached_call()
            try:
                result = wrapper(*args, **kwargs)
            finally:
                exit_cached_call()
                if pt_token is not None:
                    phase_times.CURRENT.reset(pt_token)
                    phases.commit(pt, phase_times.outcome_of(slot[0], pt))
                CALL_ENTRY.reset(slot_token)
                ACTIVE_CONFIG.reset(token)
                _count(stats, slot)
                if slot[0] is None or not slot[0]["cache_hit"]:
                    # A miss stores, learns and may evict: none of this
                    # function's remembered hits, nor its callers', is
                    # served until it is met again (`hit_memo.forget`).
                    forget(fast_state)
            warn_unseeded(func_name, result, allow_random)
            return result

        return sync_stats_wrapper

    def _attach_api(self, cf: CachedFunction, stats_wrapper: Callable) -> None:
        """Give *stats_wrapper* its introspection API and the markers the
        rest of cash reads off a cached function.

        * ``cache_info()`` - hit/miss stats plus a rolling list of recent
          warnings emitted for this function.
        * ``cache_clear()`` - drop backend entries, reset stats, drop the
          warning log + dedup marks so re-warnings can fire.
        * ``explain(*args, **kwargs)`` - return a `CacheExplanation`
          for that specific call (sync, even on async wrappers).
        """
        func, func_name = cf.func, cf.name
        stats_wrapper.cache_info = self._cache_info(cf)
        stats_wrapper.cache_clear = self._cache_clear(cf)
        stats_wrapper.explain = self._explain(cf)
        stats_wrapper.__wrapped__ = func
        # The defaults of *func* it was made with (`_with_defaults_of`); on
        # a Python that cannot make a function with keyword-only defaults,
        # those are set here.
        held = getattr(func, "__kwdefaults__", None)
        if held is not None and stats_wrapper.__kwdefaults__ is not held:
            stats_wrapper.__kwdefaults__ = held
        # Marker so the purity analyzer treats a call to this wrapper as a
        # dependency-graph edge rather than recursing into cash's own wrapper
        # machinery. functools.wraps copies __module__, which would
        # otherwise make the wrapper look like same-package user code.
        stats_wrapper._cash_cached = True
        # What a caller's memo drops its hits by (`hit_memo.forget`).
        hit_memo.own_state(stats_wrapper, cf.hit_state)
        # Declared TTL, exposed so the notebook statement cache can see it. A
        # ``ttl=0`` function must recompute every call; without this the
        # statement ``x = f()`` gets cached with no TTL under %cash_on and
        # freezes the value the decorator promised to refresh.
        stats_wrapper._cash_declared_ttl = cf.ttl
        # What a call depends on besides its arguments, built by THIS instance
        # for THIS function object, and the TTL it refreshes at: how a cached
        # function reached without an edge in the caller's own registry (on
        # another instance, passed in, held in a table, or still held after a
        # reload) reaches the caller's key.
        stats_wrapper._cash_state = lambda: self._keys.callee_state(cf)
        stats_wrapper._cash_effective_ttl = lambda: self._registry.effective_ttl(func_name, cf.ttl)
        # Its resolvers, for a resolver call pickled by reference to this
        # function (`dynamic_sources.Resolution`): a lambda does not pickle.
        stats_wrapper._cash_dynamic_depends_on = cf.dynamic_depends_on
        expose_script_function(func, stats_wrapper)
        cf.wrapper = stats_wrapper

    def _cache_info(self, cf: CachedFunction) -> Callable[[], dict[str, Any]]:
        """*cf*'s ``cache_info``."""
        stats = cf.stats

        def cache_info() -> dict[str, Any]:
            """Return this function's hit and miss counts and recent warnings.

            Returns:
                A dict with ``hits``, ``misses``, ``hit_rate``,
                ``total_time_saved`` (seconds), ``miss_reasons`` (count per
                reason), ``changed`` (for the "code or state changed"
                misses, count per what changed: ``"helper ticks._parse
                changed"``), ``warnings`` (the last 20, each with
                ``category``, ``code``, ``message`` and ``timestamp``) and
                ``phase_times`` (where the calls' time went, by outcome and
                phase; empty unless ``CASH_PHASE_TIMES=1``, see
                `cash.phase_times`).
            """
            if cf.hit_memo is not None:
                cf.hit_memo.flush()
            total = stats["hits"] + stats["misses"]
            hit_rate = stats["hits"] / total if total > 0 else 0.0
            warnings_log = self._notices.log_of(cf)
            return {
                "hits": stats["hits"],
                "misses": stats["misses"],
                "hit_rate": hit_rate,
                "total_time_saved": stats["total_time_saved"],
                "miss_reasons": {str(kind): n for kind, n in stats["miss_reasons"].items()},
                "changed": dict(stats["changed"]),
                "warnings": warnings_log,
                # Per "<outcome>.<phase>": count, total, median, max seconds;
                # empty unless CASH_PHASE_TIMES is on (`cash.phase_times`).
                "phase_times": cf.phase_record.summary() if cf.phase_record is not None else {},
            }

        return cache_info

    def _cache_clear(self, cf: CachedFunction) -> Callable[[], None]:
        """*cf*'s ``cache_clear``."""
        stats = cf.stats

        def cache_clear() -> None:
            """Delete this function's cache entries and reset its statistics
            and warning log, so its warnings are shown again."""
            if cf.hit_memo is not None:
                cf.hit_memo.flush()
            stats.update(new_stats())
            if cf.phase_record is not None:
                cf.phase_record.clear()
            self._maintenance.delete_function_entries(cf.name)
            self._notices.forget(cf)

        return cache_clear

    def _explain(self, cf: CachedFunction) -> Callable[..., CacheExplanation]:
        """*cf*'s ``explain``."""

        def explain(*args: Any, **kwargs: Any) -> CacheExplanation:
            """Return a `CacheExplanation` of whether a call with these
            arguments would hit, and why. Runs nothing and changes nothing."""
            token = ACTIVE_CONFIG.set(self._config())
            try:
                explanation = self._explainer.explain(cf, args, kwargs)
            finally:
                ACTIVE_CONFIG.reset(token)
            return dataclasses.replace(explanation, cache_dir=_backend_cache_dir(self._backend_slot.backend))

        return explain


#: Can a function be made with its keyword-only defaults (Python 3.13+)?
_MAKES_KWDEFAULTS = sys.version_info >= (3, 13)
#: Are a function's annotations made when first read (Python 3.14+)?
_LAZY_ANNOTATIONS = sys.version_info >= (3, 14)


def _with_defaults_of(func: Callable, wrapper: Callable) -> Callable:
    """*wrapper* made again with *func*'s defaults, or *wrapper* itself
    when *func* has none.

    `functools.wraps` copies no defaults, so the wrapper's own were None,
    while `inspect.signature` (which follows ``__wrapped__``) reports
    *func*'s. A decorator over this one that copies the defaults off what it
    wraps (networkx's ``_dispatchable``) built a function that required
    every argument. The wrapper takes ``*args, **kwargs`` only, so they
    change nothing about its call.

    Made with them rather than given them after: setting any function's
    defaults moves the C extension's world epoch, which every remembered
    hit, state segment and class watch checks. Decorating a function with
    defaults for the first time (NiMARE's kernel ``_transform``, wrapped
    inside the first fit) threw all of them away, a dozen class watches of
    its ``Dataset`` included. A function being made tells no watcher."""
    defaults = getattr(func, "__defaults__", None)
    kwdefaults = getattr(func, "__kwdefaults__", None) if _MAKES_KWDEFAULTS else None
    if defaults is None and kwdefaults is None:
        return wrapper
    extra = (kwdefaults,) if kwdefaults is not None else ()
    made = types.FunctionType(
        wrapper.__code__, wrapper.__globals__, wrapper.__name__, defaults, wrapper.__closure__, *extra
    )
    made.__qualname__ = wrapper.__qualname__
    made.__module__ = wrapper.__module__
    made.__doc__ = wrapper.__doc__
    # From Python 3.14 what makes the annotations is copied (PEP 649):
    # reading them evaluates them, and one naming a class imported only
    # under ``TYPE_CHECKING`` raised `NameError` here.
    annotate = getattr(wrapper, "__annotate__", None) if _LAZY_ANNOTATIONS else None
    if annotate is not None:
        made.__annotate__ = annotate
    else:
        made.__annotations__ = wrapper.__annotations__
    if hasattr(wrapper, "__type_params__"):
        made.__type_params__ = wrapper.__type_params__
    made.__dict__.update(wrapper.__dict__)
    return made
