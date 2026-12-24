"""Traces: record which code a unit ran, and verify that trace before the
unit's entry is served again.

On by default (``sys.monitoring``); ``CASH_TRACE=0`` turns it off. Off, nothing here is loaded beyond this module, and the hooks
in the statement processor and the call unit cost one attribute read each.

No key changes, and an entry whose trace says something it ran changed is
not served: the statement or call runs again (``stale_suspect`` below).
``CASH_SHADOW=1`` adds the diagnosis this started as (shadow mode). Beside the key, each
statement and cached call that runs and is stored gets a *trace*: the user
code that ran (``recorder``), turned into verify items (``items``). On each
lookup the stored traces are checked again, and:

* the key hits but its trace says something it ran changed:
  ``stale_suspect`` (the entry served may be stale);
* the key misses but an earlier trace of the same statement (or of the
  same call with the same arguments) says nothing changed, and that entry is
  still stored: ``missed_reuse``.

Disagreements go to ``<cache dir>/shadow/log.jsonl`` (``CASH_SHADOW_LOG``
moves it), traces to ``<cache dir>/shadow/traces.jsonl`` so a restarted
kernel can verify the entries an earlier one stored, and a summary to
``%cash_status`` (``"shadow"``) and to stderr at exit. A trace with a
marker the recorder cannot account for (a thread still running, worker
processes, a resumed generator, a jitted function, a lookup by string, a
lost monitoring tool id) gives no verdict and is counted as unusable.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import dataclasses
import functools
import json
import os
import sys
import threading
import time
import types
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from cash._user_attrs import attribute_or, instance_of

from ..._type_memo import class_module, class_qualname
from ...backends.cache_dir import SHADOW_DIRNAME
from ...tracking.process_registries import register_atexit, unregister_atexit

__all__ = ["SHADOW", "Shadow", "disable", "enable", "requested", "status"]

_ENV = "CASH_SHADOW"
_LOG_ENV = "CASH_SHADOW_LOG"
#: Traces kept per statement (per call and arguments): the newest keys.
_PER_GROUP = 4
#: Lines past which a traces file mostly of replaced traces is rewritten.
_COMPACT_AT = 2000
_TEXT = 300
#: Markers that make a trace give no verdict.
UNUSABLE = frozenset(
    {
        "thread_alive",
        "process_pool",
        "generator_resumed",
        "tool_conflict",
        "trace_failed",
        "string_lookup",
        "jit",
        "memo",
        "handed_iterable",
        "call_hit_untraced",
    }
)

#: Where a module was loaded from, not what it computes: a file it reads
#: beside itself is the file tracker's to check.
_WHERE_INSTALLED = frozenset({"__file__", "__cached__", "__spec__", "__loader__", "__path__"})

SHADOW: Shadow | None = None
_REASON: str | None = None


def diagnosing() -> bool:
    """``CASH_SHADOW=1``: log disagreements, check misses against earlier
    traces, and report at exit."""
    return os.environ.get(_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def requested() -> bool:
    from ...decorator import code_trace

    return diagnosing() or code_trace.on()


def _interned(item: tuple, table: dict[tuple, tuple]) -> tuple:
    got = table.get(item)
    if got is None:
        table[item] = got = item
    return got


class _Snap:
    """The notebook's state as a unit began: lineages and bound names."""

    __slots__ = ("lineage", "names")

    def __init__(self, lineage: Mapping[str, str], names: Iterable[str]) -> None:
        self.lineage = dict(lineage)
        self.names = frozenset(names)


class Shadow:
    def __init__(self) -> None:
        from ...decorator import code_trace

        # The one the decorator's traced calls use: a process has one.
        self.recorder = code_trace.recorder_or_reason()
        self.ok = self.recorder.tool is not None
        self.reason = self.recorder.reason
        self.diagnose = diagnosing()
        self.dir: str | None = None
        self._backend: Any = None
        self.notebook: dict | None = None
        self.notebook_name = "__main__"
        self.lineage: Mapping[str, str] = {}
        #: key -> trace; group -> keys, newest last.
        self.traces: dict[str, dict] = {}
        self.groups: dict[str, collections.OrderedDict] = {}
        self._items: dict[tuple, tuple] = {}
        #: A ``"lib"`` item's JSON -> its items (`_library_now`).
        self._lib_parsed: dict[str, list[tuple]] = {}
        self._call_groups: collections.OrderedDict[str, tuple[str, frozenset]] = collections.OrderedDict()
        self._loaded = False
        self._log = None
        self._trace_file = None
        self._lock = threading.Lock()
        self.counts: collections.Counter[str] = collections.Counter()
        self.markers: collections.Counter[str] = collections.Counter()
        self.spent = 0.0
        self.started = time.process_time()

    # -- wiring -----------------------------------------------------------
    def attach(self, user_ns: dict, lineage: Mapping[str, str], backend: Any) -> None:
        if backend is not self._backend or user_ns is not self.notebook:
            # Another cache or another notebook: traces of this one's own.
            self._backend = backend
            self.traces.clear()
            self.groups.clear()
            self._call_groups.clear()
            self._loaded = False
            self.dir = None
            if self._trace_file is not None:
                self._trace_file.close()
                self._trace_file = None
            if self._log is not None and not os.environ.get(_LOG_ENV):
                self._log.close()
                self._log = None
        if self.recorder.notebook_ns is not user_ns:
            self.recorder.notebook_ns = user_ns
            self.recorder.reclassify()
        self.notebook = user_ns
        name = user_ns.get("__name__")
        self.notebook_name = name if isinstance(name, str) else "__main__"
        from ...tracking import trace_items as items

        items.NOTEBOOK[0] = self.notebook_name
        if self.recorder.notebook_name != self.notebook_name:
            self.recorder.notebook_name = self.notebook_name
            self.recorder.reclassify()
        self.lineage = lineage
        if self.dir is None:
            # The traces live beside the entries they vouch for, in the
            # cache's own folder, or nowhere: a cache with no folder of its
            # own keeps them in memory. ``local_dir`` is a property; called,
            # it raised, and every notebook's traces went to one
            # ``<tempdir>/shadow`` shared by every cache, project and Python
            # on the machine. A trace another process wrote there under the
            # same key (the same statement in another notebook, another
            # environment, a kernel with other library settings) then
            # decided whether this one's entry was served: a restart's hit
            # came and went with what other processes had run.
            try:
                base = backend.local_dir
            except Exception:  # noqa: BLE001 - a backend that cannot say: no folder
                base = None
            self.dir = os.path.join(base, SHADOW_DIRNAME) if isinstance(base, str) and base else None

    def _ensure_loaded(self) -> None:
        if self._loaded or self.dir is None:
            return
        contextvars.Context().run(self._load)

    def _load(self) -> None:
        self._loaded = True
        path = os.path.join(self.dir, "traces.jsonl")
        if not os.path.exists(path):
            return
        me = os.getpid()
        lines = 0
        try:
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    lines += 1
                    try:
                        t = json.loads(line)
                    except ValueError:
                        continue
                    if not t.get("disk") and t.get("pid") != me:
                        continue
                    t["items"] = tuple(_interned(tuple(i), self._items) for i in t["items"])
                    self._keep(t)
        except OSError:
            return
        self.counts["traces_loaded"] = len(self.traces)
        if lines > _COMPACT_AT and lines > 4 * len(self.traces):
            self._compact(path)

    def _compact(self, path: str) -> None:
        """Rewrite the traces file with the traces kept: it is appended to
        on every store, and read whole by every new kernel."""
        tmp = f"{path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                for t in self.traces.values():
                    fh.write(json.dumps({**t, "items": [list(i) for i in t["items"]]}, default=str) + "\n")
            os.replace(tmp, path)
            self.counts["traces_compacted"] += 1
        except OSError:
            with contextlib.suppress(OSError):
                os.remove(tmp)

    def _keep(self, trace: dict) -> None:
        key, group = trace["k"], trace["g"]
        self.traces[key] = trace
        keys = self.groups.setdefault(group, collections.OrderedDict())
        keys.pop(key, None)
        keys[key] = None
        while len(keys) > _PER_GROUP:
            old, _ = keys.popitem(last=False)
            if self.traces.get(old, {}).get("g") == group:
                self.traces.pop(old, None)

    def _write(self, name: str, row: dict) -> None:
        # In an empty context: cash's own observers (the file tracker, the
        # write observer) look for their collectors in context variables, so
        # a statement does not see these writes as its own.
        contextvars.Context().run(self._write_now, name, row)

    def _write_now(self, name: str, row: dict) -> None:
        if self.dir is None and not (name == "log" and os.environ.get(_LOG_ENV)):
            return
        try:
            with self._lock:
                if name == "log":
                    if self._log is None:
                        path = os.environ.get(_LOG_ENV) or os.path.join(self.dir, "log.jsonl")
                        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                        self._log = open(path, "a", encoding="utf-8")
                    fh = self._log
                else:
                    if self._trace_file is None:
                        os.makedirs(self.dir, exist_ok=True)
                        self._trace_file = open(os.path.join(self.dir, "traces.jsonl"), "a", encoding="utf-8")
                    fh = self._trace_file
                if name == "log" and "PYTEST_CURRENT_TEST" in os.environ:
                    row = {**row, "test": os.environ["PYTEST_CURRENT_TEST"].split(" ")[0]}
                fh.write(json.dumps(row, default=str) + "\n")
                fh.flush()
        except OSError:
            self.counts["write_failed"] += 1

    # -- units ------------------------------------------------------------
    def begin(self, kind: str):
        """Start recording a unit; None when the tool could not be had."""
        if not self.ok:
            return None
        t = time.perf_counter()
        unit = self.recorder.begin(kind)
        if self.notebook is not None:
            unit.snap = _Snap(self.lineage, self.notebook)
        self.spent += time.perf_counter() - t
        return unit

    def end(self, unit) -> None:
        if unit is not None:
            t = time.perf_counter()
            self.recorder.end(unit)
            self.spent += time.perf_counter() - t

    def current(self):
        stack = self.recorder.stack
        return stack[-1] if stack else None

    # -- items ------------------------------------------------------------
    def _global_digest(self, module: str, name: str, ns: Mapping[str, Any] | None, snap: _Snap | None) -> str:
        from ...tracking.trace_items import value_digest

        if ns is None:
            return "missing"
        if module == self.notebook_name and ns is self.notebook:
            if instance_of(ns.get(name), (types.ModuleType, types.FunctionType, type)):
                # By what it is: a module by name (what of it ran is
                # checked by items of its own; its lineage moves with any
                # edit to it, used or not), a function by its code,
                # defaults and closure, a class by what it holds.
                return value_digest(ns[name])
            lineage = snap.lineage if snap is not None else self.lineage
            got = lineage.get(name)
            if got is not None:
                return "L:" + str(got)
            if snap is not None and name not in snap.names:
                return "absent"
        if name not in ns:
            return "absent"
        return value_digest(ns[name])

    def _holder(self, code: types.CodeType, spaces: Iterable[tuple[str, Mapping[str, Any]]], ran: Iterable[Any] = ()):
        """The global holding a function whose code is *code*. One decorator's
        wrappers share their code (``compute_a`` and ``compute_b``, both made
        by ``@passes_through``): the holder taken is the one whose functions
        include the most of what else *ran*, the function the wrapper called,
        and the first one found otherwise. Taking the first, ``compute_b``'s
        call was checked against ``compute_a`` and ran again every time."""
        from ...tracking.trace_items import candidates

        ran = set(ran)
        best, best_score = None, -1
        for module, ns in spaces:
            try:
                pairs = list(ns.items())
            except Exception:  # noqa: BLE001 - a namespace that cannot be listed is skipped
                continue
            for name, value in pairs:
                if isinstance(name, str) and not name.startswith("__") and callable(value):
                    codes = {c.__code__ for c in candidates(value)}
                    if code in codes:
                        score = len(codes & ran)
                        if score > best_score:
                            best, best_score = (module, name), score
        if best is not None:
            return best
        # Or a class attribute: a function set on a class after it was made
        # (``Vec.__add__ = lambda self, o: 10``) has no name of its own to
        # find it again by, and its edit went unseen.
        for module, ns in spaces:
            try:
                pairs = list(ns.items())
            except Exception:  # noqa: BLE001 - a namespace that cannot be listed is skipped
                continue
            for name, value in pairs:
                if not isinstance(name, str) or name.startswith("__") or not instance_of(value, type):
                    continue
                try:
                    members = list(type.__dict__["__dict__"].__get__(value).items())
                except Exception:  # noqa: BLE001 - a class whose dict cannot be read is skipped
                    continue
                for attr, member in members:
                    if instance_of(member, (staticmethod, classmethod)):
                        member = member.__func__
                    if instance_of(member, types.FunctionType) and member.__code__ is code:
                        return module, f"{name}.{attr}"
        return None

    def build(self, unit, inputs: Iterable[str] = ()) -> tuple[tuple, set[str], set[str]]:
        """The verify items of a finished *unit*, its markers and notes."""
        from ...tracking.trace_items import call_starts

        with call_starts(unit.cells):
            return self._build(unit, inputs)

    def _build(self, unit, inputs: Iterable[str]) -> tuple[tuple, set[str], set[str]]:
        from ...install_paths import is_user_code_module
        from ...jit_functions import jit_python_function
        from ...string_lookups import code_looks_up_by_string
        from ...tracking.trace_items import class_digest, name_table

        inputs = [n for n in inputs if isinstance(n, str) and not n.startswith("__cash")]
        markers = set(unit.markers)
        notes = set(unit.notes)
        snap = unit.snap
        found_items: dict[tuple, str] = {}
        nb, nbn = self.notebook or {}, self.notebook_name

        def add(item: tuple, digest: str) -> None:
            found_items.setdefault(item, digest)

        # What the statement itself binds: its outputs, keyed by its own
        # source, never inputs to check (a class it defines, a function).
        defined: set[str] = set()
        for code, (g, _module) in unit.codes.items():
            if code.co_qualname == "<module>" and g is nb:
                defined |= name_table(code).stores
        defined -= set(inputs)

        def own(module: str, qualname: str) -> bool:
            return module == nbn and qualname.split(".", 1)[0] in defined

        def user_class(cls: Any) -> bool:
            if not isinstance(cls, type):
                return False
            if class_module(cls) == nbn:
                return True
            mod = sys.modules.get(class_module(cls) or "")
            return mod is not None and is_user_code_module(mod)

        def add_class(cls: type) -> None:
            q = class_qualname(cls)
            if own(class_module(cls), q):
                return
            if "<locals>" in q:
                add(("gap", class_module(cls), q), "local class")
                return
            add(("class", class_module(cls), q), class_digest(cls))

        # A lambda or function made inside code that ran (the statement's
        # own ``df.apply(lambda r: ...)``) is part of that code's text: the
        # statement's key or that code's digest holds it.
        inside: set[types.CodeType] = set()
        pending = list(unit.codes)
        while pending:
            for const in pending.pop().co_consts:
                if isinstance(const, types.CodeType) and const not in inside:
                    inside.add(const)
                    pending.append(const)
        for code, (g, module) in list(unit.codes.items()):
            qn = code.co_qualname
            table = name_table(code)
            optimized = bool(code.co_flags & 0x1)
            try:
                if code_looks_up_by_string(code, g) and not self._followed(code, g, unit, nb):
                    markers.add("string_lookup")
            except Exception:  # noqa: BLE001 - a check that fails leaves the trace usable as is
                pass
            if qn == "<module>":
                if not (module == nbn and g is nb):
                    add(("gap", module, qn), "module body")
                    mod = sys.modules.get(module)
                    if mod is not None and is_user_code_module(mod):
                        # First imported inside the unit (``from .helper
                        # import scale`` in a function's body): a later
                        # process that has not imported it yet is checked
                        # with it imported, as the unit's own import would,
                        # when its file is the one that ran.
                        from ...decorator.code_trace import first_import_digest

                        add(("first_import", module), first_import_digest(module) or "unreadable")
            elif optimized and not own(module, qn):
                self._code_items(code, g, module, add, add_class, user_class, unit.codes, inside)
            recv = unit.receivers.get(code)
            if recv is not None and user_class(recv):
                add_class(recv)
            ns: Mapping[str, Any] | None = nb if (module == nbn and g is nb) else g
            reads = table.reads if optimized else table.reads - table.stores
            for name in reads:
                if not isinstance(name, str) or name.startswith("__cash"):
                    continue
                if (module == nbn and name in defined) or name in _WHERE_INSTALLED:
                    continue
                add(("global", module, name), self._global_digest(module, name, ns, snap))
                value = ns.get(name) if ns is not None else None
                if value is None:
                    continue
                if value is os.environ or value is os.getenv:
                    add(("environ", "", ""), _environ_digest())
                if jit_python_function(value) is not None:
                    markers.add("jit")
                if issubclass(type(value), types.ModuleType):
                    for chain in table.chains:
                        head, _, rest = chain.partition(".")
                        if head != name:
                            continue
                        if value is os and rest.split(".", 1)[0] in ("environ", "getenv"):
                            add(("environ", "", ""), _environ_digest())
                        elif is_user_code_module(value):
                            add(("attr", module, chain), self._attr_digest(module, chain))
        # What code looking names up by a string called: by the names that
        # hold it, where the string could have found it (`_followed`).
        for fn, g in attribute_or(unit, "callees", {}).values():
            for module, ns in ((nbn, nb), (g.get("__name__"), g)):
                if not isinstance(module, str) or (ns is not nb and module == nbn):
                    continue
                try:
                    names = [n for n, v in list(ns.items()) if v is fn]
                except Exception:  # noqa: BLE001 - a namespace that cannot be listed holds nothing found
                    names = []
                for name in names:
                    if not isinstance(name, str) or name.startswith("__") or (ns is nb and name in defined):
                        continue
                    add(("global", module, name), self._global_digest(module, name, ns, snap if ns is nb else None))
        for name in inputs:
            add(("global", nbn, name), self._global_digest(nbn, name, nb, snap))
        lib = self._library_item(unit, nbn)
        if lib is not None:
            add(lib, _LIB_HELD)
        out = [_interned((*k, v), self._items) for k, v in found_items.items()]
        out.extend(unit.extra)
        return tuple(dict.fromkeys(out)), markers, notes

    @staticmethod
    def _library_item(unit, nbn: str) -> tuple | None:
        """``("lib", items)``: the library settings the code *unit* ran read,
        as it first read them (`library_reads.build`, as for a traced
        ``@cash.cache`` call), *items* their JSON; None when it read none.
        A statement reaching a library through a name it imported or a
        method (``StandardScaler().fit_transform(X)``) has no lineage that
        a setting (``sklearn.set_config``) moves: these are checked before
        its entry is served (`_now`). Names of the notebook's own are its
        lineages' to follow, and left out, and so is a setting the run
        itself changed (`library_reads.build`'s *changed_kept*): the first
        use of a library in a process fills its registries as it imports
        (torch's ``torch.library._defs``), and a statement checked on what
        it first read ran again on its next run. A read that cannot be
        compared (a ``ContextVar`` holding an object) leaves the trace
        without it."""
        from ...decorator import code_trace, library_reads

        if attribute_or(unit, "lib_first", None) is None:
            return None
        found, _why = library_reads.build(
            code_trace.library_codes(unit),
            unit.lib_items,
            unit.lib_cells,
            unit.lib_keys,
            unit.lib_first,
            {**unit.receivers, **unit.lib_receivers},
            changed_kept=False,
            late=unit.lib_late,
        )
        found = [list(item) for item in found or () if item[1] != nbn]
        if not found:
            return None
        return ("lib", json.dumps(found))

    def _library_now(self, text: str) -> str:
        """`_LIB_HELD` while every library setting of a ``"lib"`` item
        holds the value it was stored under; else which one moved."""
        from ...decorator import library_reads

        items = self._lib_parsed.get(text)
        if items is None:
            if len(self._lib_parsed) > 4096:
                self._lib_parsed.clear()
            # One list per text: `library_reads.changed` keeps its checks
            # of a list, and what each matched last, by the list's identity.
            items = self._lib_parsed[text] = [tuple(item) for item in json.loads(text)]
        moved = library_reads.changed(items)
        return _LIB_HELD if moved is None else moved

    def _followed(self, code: types.CodeType, g: Mapping[str, Any], unit, nb: Mapping[str, Any]) -> bool:
        """Does the trace follow *code*'s lookups by a string: what it called
        recorded (`code_trace._Recorder.by_string`), and each lookup's value
        called at once? A statement's own code is the processor's to judge
        (``cache_key.lookups_followed``): the unit says so."""
        from ...string_lookups import code_lookups_traceable

        if code not in attribute_or(self.recorder, "by_string", ()):
            return False
        if code.co_name == "<module>":
            return g is nb and attribute_or(unit, "lookups_followed", False)
        return code_lookups_traceable(code, g)

    def _code_items(self, code, g, module, add, add_class, user_class, ran=(), inside=frozenset()) -> None:
        """The items naming *code*, a function or method that ran: by its
        qualified name, or through the global holding it; and the class it
        was found on, with that class's subclasses."""
        from ...tracking.trace_items import code_digest, namespace_of, resolve, value_digest

        nb, nbn = self.notebook or {}, self.notebook_name
        qn = code.co_qualname
        rc, fn, owner = resolve(module, qn, nb, nbn)
        found = rc is not None
        held = None
        # Code found by its name but not as the function itself (nested:
        # ``mkd.<locals>.<lambda>``) has no defaults to read there: the
        # holders give them. ``mkd(55)`` set in place of ``mkd(77)`` binds
        # through a default (``lambda xs, b=v: b``), and was served 77.
        bound = type(fn) is types.FunctionType and fn.__code__ is code
        if not found or code.co_freevars or not bound:
            holders = [self._holder(code, [(module, g), (nbn, nb)], ran), *_library_holders(code, nb)]
            # And some steps down in a library module's global
            # (``statistics._reg = [mkd(77)]``): ``mkd(55)`` set in its place
            # was served 77, also beside ``statistics.mean = mkd(77)``.
            holders.append(_in_a_value(code, _library_spaces(nb), private=True))
            for hmod, hname in dict.fromkeys(h for h in holders if h is not None):
                held = hmod, hname
                hns = namespace_of(hmod, nb, nbn)
                add(
                    ("held", hmod, hname, qn),
                    _held_digest(hns, hname, value_digest) if hns is not None else "missing",
                )
        if found:
            add(("code", module, qn), code_digest(code) + _defaults(fn, code, value_digest))
            if code.co_freevars and held is None:
                add(("gap", module, qn + "#closure"), "closure not held by a global")
        elif held is None:
            # Code a library wrote for a class (``@dataclass``'s ``__init__``)
            # changes with the class's own text, which the trace holds.
            from ..statement.unseen_writes import library_made

            if code in inside:
                kind = "inside"
            elif library_made(code, g):
                kind = "library-made"
            else:
                holder = _in_a_value(code, [(module, g), (nbn, nb)])
                if holder is not None:
                    # Held in a list, a dict or an object a global holds
                    # (``aggs = {'a': lambda s: s.max()}``): the entry is
                    # served while that global's digest is the same. The
                    # code alone vouched for the function before, and a
                    # lambda held as a default whose own defaults were set
                    # again (``f.__defaults__ = (77,)``) was served stale.
                    hmod, hname = holder
                    hns = namespace_of(hmod, nb, nbn)
                    add(
                        ("held", hmod, hname, qn),
                        _held_digest(hns, hname, value_digest) if hns is not None else "missing",
                    )
                    kind = "in a value"
                else:
                    kind = "unresolved"
            add(("gap", module, qn), kind)
        if isinstance(owner, type) and user_class(owner):
            add_class(owner)
            try:
                subs = type.__subclasses__(owner)[:16]
            except TypeError:
                subs = []
            for sub in subs:
                if user_class(sub):
                    add_class(sub)

    def _attr_digest(self, module: str, chain: str) -> str:
        from ...tracking.trace_items import inspect_getattr, namespace_of, value_digest

        ns = namespace_of(module, self.notebook or {}, self.notebook_name)
        parts = chain.split(".")
        if ns is None or parts[0] not in ns:
            return "missing"
        obj = ns[parts[0]]
        for p in parts[1:]:
            if not issubclass(type(obj), types.ModuleType):
                break
            try:
                obj = inspect_getattr(obj, p)
            except AttributeError:
                return "absent"
        return value_digest(obj)

    # -- verification -----------------------------------------------------
    def _now(self, item: tuple, memo: dict) -> str | None:
        """What *item*'s digest is now; None for a gap."""
        got = memo.get(item[:-1], _UNSET)
        if got is not _UNSET:
            return got
        from ...tracking.trace_items import (
            class_digest,
            code_digest,
            inspect_getattr,
            namespace_of,
            resolve,
            value_digest,
        )

        kind = item[0]
        nb, nbn = self.notebook or {}, self.notebook_name
        now: str | None
        if kind == "code":
            rc, fn, _ = resolve(item[1], item[2], nb, nbn)
            now = "missing" if rc is None else code_digest(rc) + _defaults(fn, rc, value_digest)
        elif kind == "held":
            ns = namespace_of(item[1], nb, nbn)
            now = "missing" if ns is None else _held_digest(ns, item[2], value_digest)
        elif kind == "class":
            ns = namespace_of(item[1], nb, nbn)
            obj: Any = None
            if ns is not None:
                parts = item[2].split(".")
                obj = ns.get(parts[0])
                for p in parts[1:]:
                    try:
                        obj = inspect_getattr(obj, p)
                    except AttributeError:
                        obj = None
                        break
            now = class_digest(obj) if isinstance(obj, type) else "missing"
        elif kind == "global":
            ns = namespace_of(item[1], nb, nbn)
            now = self._global_digest(item[1], item[2], ns, None)
        elif kind == "attr":
            now = self._attr_digest(item[1], item[2])
        elif kind == "environ":
            now = _environ_digest()
        elif kind == "first_import":
            from ...decorator.code_trace import first_import_digest

            now = first_import_digest(item[1], item[-1]) or "unreadable"
        elif kind == "lib":
            now = self._library_now(item[1])
        else:
            now = None
        memo[item[:-1]] = now
        return now

    def verify(self, trace: dict, memo: dict) -> dict:
        changed = []
        opaque = gaps = 0
        # The modules the unit first imported before the code in them: one
        # not loaded is imported by its check (`first_import_digest`).
        for item in sorted(trace["items"], key=lambda item: item[0] != "first_import"):
            now = self._now(item, memo)
            if now is None:
                gaps += 1
                if item[0] == "gap" and item[-1] == "unresolved":
                    # Code that ran and that nothing here can find again:
                    # whether it changed cannot be told, so the trace
                    # does not vouch for the entry.
                    changed.append([*item[:-1], "unresolved", "unresolved"])
                continue
            was = item[-1]
            if was.startswith("opaque:"):
                opaque += 1
            if now != was:
                changed.append([*item[:-1], was, now])
        return {"changed": changed, "opaque": opaque, "gaps": gaps}

    def _usable(self, trace: dict) -> bool:
        return not (set(trace.get("markers", ())) & UNUSABLE)

    def check(
        self,
        kind: str,
        key: str,
        group: str,
        found: bool,
        code: str,
        peek: Callable[[str], Any] | None,
    ) -> dict | None:
        """Verify the traces for a lookup of *key* in *group*: the verdict to
        log once the outcome is known (`resolve`)."""
        t = time.perf_counter()
        try:
            self._ensure_loaded()
            memo: dict = {}
            pending: dict = {"kind": kind, "key": key, "group": group, "code": code[:_TEXT], "found": found}
            if not found and not self.diagnose:
                # Whether an earlier trace would have served it is a
                # question for the diagnosis alone.
                pending["miss"] = "unchecked"
                return pending
            if found:
                trace = self.traces.get(key)
                if trace is None:
                    pending["hit"] = "no_trace"
                elif not self._usable(trace):
                    pending["hit"] = "unusable"
                    pending["markers"] = sorted(trace.get("markers", ()))
                else:
                    v = self.verify(trace, memo)
                    pending["hit"] = "stale_suspect" if v["changed"] else "agree"
                    pending["verify"] = v
                    pending["trace_code"] = trace.get("code")
            else:
                keys = [k for k in self.groups.get(group, ()) if k != key]
                pending["miss"] = "no_candidates" if not keys else "agree"
                unusable = 0
                for k in reversed(keys):
                    trace = self.traces.get(k)
                    if trace is None:
                        continue
                    if not self._usable(trace):
                        unusable += 1
                        continue
                    v = self.verify(trace, memo)
                    if v["changed"]:
                        continue
                    present = None
                    if peek is not None:
                        try:
                            present = peek(k) is not None
                        except Exception:  # noqa: BLE001 - an entry that cannot be peeked counts as gone
                            present = None
                    pending["miss"] = "missed_reuse" if present is not False else "missed_reuse_evicted"
                    pending["trace_key"] = k
                    pending["verify"] = v
                    break
                if unusable and pending["miss"] == "agree" and unusable == len(keys):
                    pending["miss"] = "unusable"
            return pending
        except Exception as exc:  # noqa: BLE001 - never break the user's run
            self.counts["errors"] += 1
            self._write("log", {"event": "shadow_error", "where": "check", "error": repr(exc)})
            return None
        finally:
            self.spent += time.perf_counter() - t

    def resolve(self, pending: dict | None, served: bool) -> None:
        """Compare the verdict *pending* with today's outcome and log a
        disagreement."""
        if pending is None:
            return
        kind = pending["kind"]
        if served:
            verdict = pending.get("hit", "no_trace")
        elif pending["found"]:
            verdict = "found_not_served"
        else:
            verdict = pending.get("miss", "no_candidates")
        if not served and pending.get("hit") == "stale_suspect":
            verdict = "rerun"
        self.counts[f"{kind}:{'hit' if served else 'miss'}:{verdict}"] += 1
        if self.diagnose and verdict in ("stale_suspect", "rerun", "missed_reuse", "missed_reuse_evicted"):
            row = {
                "event": verdict,
                "unit": kind,
                "code": pending["code"],
                "key": pending["key"][:24],
                "pid": os.getpid(),
                "t": time.time(),
            }
            if "trace_key" in pending:
                row["trace_key"] = pending["trace_key"][:24]
            v = pending.get("verify") or {}
            row["changed"] = v.get("changed", [])[:12]
            row["n_changed"] = len(v.get("changed", []))
            row["opaque"] = v.get("opaque", 0)
            row["gaps"] = v.get("gaps", 0)
            self._write("log", row)

    def store(self, kind: str, key: str, group: str, code: str, unit, inputs: Iterable[str], disk: bool) -> None:
        """Keep the trace of *unit*, which ran and was stored under *key*."""
        if unit is None:
            return
        t = time.perf_counter()
        try:
            items, markers, notes = self.build(unit, inputs)
            trace = {
                "k": key,
                "g": group,
                "kind": kind,
                "code": code[:_TEXT],
                "items": items,
                "markers": sorted(markers),
                "notes": sorted(notes),
                "disk": disk,
                "pid": os.getpid(),
            }
            self._ensure_loaded()
            self._keep(trace)
            self.counts[f"{kind}:traces"] += 1
            for m in markers:
                self.markers[m] += 1
            if markers & UNUSABLE:
                self._write(
                    "log", {"event": "trace_unusable", "unit": kind, "code": code[:_TEXT], "markers": sorted(markers)}
                )
            self._write("traces", trace)
        except Exception as exc:  # noqa: BLE001 - never break the user's run
            self.counts["errors"] += 1
            self._write("log", {"event": "shadow_error", "where": "store", "error": repr(exc)})
        finally:
            self.spent += time.perf_counter() - t

    # -- statements -------------------------------------------------------
    def statement_lookup(self, proc: Any, run: Any, found: bool) -> None:
        """Before a statement is served or runs: verify its traces."""
        try:
            self.attach(proc.shell.user_ns, proc.tracking_state.variable_lineage, proc.cash_instance.backend)
        except Exception:  # noqa: BLE001 - shadow never breaks a statement
            return
        if run.skip_cache or not run.cache_key:
            return
        backend = proc.cash_instance.backend
        run.shadow = self.check(
            "stmt", run.cache_key, _stmt_group(run), found, run.code, attribute_or(backend, "peek_metadata", None)
        )

    def unseen_writes(self, key: str, outputs: Any) -> bool:
        """Whether the trace stored with the entry *key* holds a function
        that changes something *outputs* leave out (`unseen_writes`): an
        entry stored before that was refused, served, would drop it."""
        from ...tracking.trace_items import namespace_of, resolve
        from ..statement.unseen_writes import unseen_writers

        trace = self.traces.get(key)
        if not trace:
            return False
        nb, nbn = self.notebook or {}, self.notebook_name
        codes: dict[Any, tuple[dict, str]] = {}
        for item in trace.get("items") or ():
            if not item or item[0] != "code":
                continue
            try:
                code, _fn, _owner = resolve(item[1], item[2], nb, nbn)
                globals_ = namespace_of(item[1], nb, nbn)
            except Exception:  # noqa: BLE001 - shadow never breaks a statement
                continue
            if code is not None and isinstance(globals_, dict):
                codes[code] = (globals_, item[1])
        try:
            return bool(codes) and bool(unseen_writers(codes, (), outputs, nb))
        except Exception:  # noqa: BLE001 - shadow never breaks a statement
            return False

    def entry_stale(self, key: str) -> bool:
        """Does the trace kept with the entry *key* name code that changed
        since it was stored (`verify`)? Asked where an entry is restored
        without a lookup's check (`stale`): the check of the cells above a
        reader. Code only, and only code defined now: the namespace is as the
        simulation finds it, before the cells above run, so a value the trace
        read, or a function not defined yet, can differ from what the entry
        was built from without anything having changed."""
        try:
            self._ensure_loaded()
            trace = self.traces.get(key)
            if trace is None or not self._usable(trace):
                return False
            code = {"items": [item for item in trace.get("items") or () if item and item[0] == "code"]}
            # Code not defined yet (after a restart, the cells above have not
            # run) is the simulation's to follow, not a change.
            return any(
                change[-1] != "missing" or self._bound(change[1], change[2])
                for change in self.verify(code, {})["changed"]
            )
        except Exception:  # noqa: BLE001 - shadow never breaks a statement
            return False

    def _bound(self, module: str, qualname: str) -> bool:
        """Is the name *qualname* starts with bound in *module* now: code of
        it not found is then code that changed (``f.__code__`` swapped), not
        code not defined yet."""
        from ...tracking.trace_items import namespace_of

        ns = namespace_of(module, self.notebook or {}, self.notebook_name)
        return isinstance(ns, dict) and qualname.split(".", 1)[0] in ns

    def changed_since_traced(self, key: str) -> bool:
        """Did code the unit *key* ran when it was last stored change since,
        or can its trace not tell? Asked on a miss: an entry cleared or
        never stored again leaves the trace, and a rerun under the same key
        may bind a new value (`StatementRun.key_blind`)."""
        try:
            self._ensure_loaded()
            trace = self.traces.get(key)
            if trace is None:
                return False
            return not self._usable(trace) or bool(self.verify(trace, {})["changed"])
        except Exception:  # noqa: BLE001 - shadow never breaks a statement
            return True

    @staticmethod
    def agreed(pending: dict | None) -> bool:
        """Did the check before a lookup (`check`) find the entry's trace,
        usable, with nothing it names changed?"""
        return pending is not None and pending.get("hit") == "agree"

    @staticmethod
    def stale(pending: dict | None) -> bool:
        """Does the check before a lookup (`check`) say the entry found is
        stale: something its unit ran changed since it was stored?"""
        return pending is not None and pending.get("hit") == "stale_suspect"

    @staticmethod
    def stale_reason(pending: dict | None) -> str:
        """Why the check before a lookup found the entry stale (`stale`), for
        the badge: what of the code it ran changed, or cannot be found again.
        A refused entry with no reason left the user guessing why a slow
        statement ran again."""
        changes = ((pending or {}).get("verify") or {}).get("changed") or []
        if not changes:
            return "code it ran when it was stored changed since"
        # Code before what it reads: an edited function also changes the
        # global that names it.
        first = min(changes, key=lambda change: change[0] not in ("code", "class", "gap"))
        kind, where, now = first[0], ".".join(str(part) for part in first[1:-2]), first[-1]
        named = f" ({where})" if where else ""
        if kind == "gap" or now == "unresolved":
            why = f"code it ran when it was stored{named} cannot be found now, so whether it changed cannot be told"
        elif kind in ("code", "class") and now == "missing":
            why = f"code it ran when it was stored{named} was replaced or is gone"
        elif kind in ("code", "class"):
            why = f"code it ran changed since it was stored{named}"
        elif kind == "environ":
            why = "an environment variable the code it ran reads changed since it was stored"
        elif kind == "lib":
            # As a traced ``@cash.cache`` call's miss says it.
            return f"{now}, a library setting the run read, changed" + (
                f" (+{len(changes) - 1} more)" if len(changes) > 1 else ""
            )
        else:
            why = f"a value the code it ran reads changed since it was stored{named}"
        more = f" (+{len(changes) - 1} more)" if len(changes) > 1 else ""
        return why + more

    def statement_served(self, run: Any, done: Mapping[str, Any]) -> None:
        from ..cache_status import CacheStatus

        served = CacheStatus.parse(done.get("status")) is CacheStatus.RESTORED
        self.resolve(run.shadow, served)
        run.shadow = None

    def statement_finished(self, run: Any, unit, metrics: Mapping[str, Any]) -> None:
        from ..cache_status import CacheStatus

        self.resolve(run.shadow, False)
        run.shadow = None
        if unit is None or run.skip_cache or not run.cache_key:
            return
        if CacheStatus.parse(metrics.get("status")) is not CacheStatus.COMPUTED:
            return
        storage = metrics.get("storage") or ()
        if not storage:
            self.counts["stmt:not_stored"] += 1
            return
        if run.memo_used:
            unit.markers.add("memo")
        if run.handed_iterable:
            unit.markers.add("handed_iterable")
        self.store(
            "stmt",
            run.cache_key,
            _stmt_group(run),
            run.code,
            unit,
            run.inputs,
            disk=any(s != "RAM" for s in storage),
        )

    # -- cached calls -----------------------------------------------------
    def note_call(self, key: str, site: Any, parts: Iterable[Any], by_content: Iterable[str] = ()) -> None:
        """What a call's key was built from, beside the code: its group.
        *by_content* are the names it is keyed on by value, in *parts*: no
        input of its trace by lineage."""
        import hashlib

        h = hashlib.blake2b(digest_size=12)
        h.update(repr((site.source, site.occurrence_index, attribute_or(site, "stmt_identity", None))).encode())
        for p in parts:
            h.update(b"|" + repr(sorted(p.items()) if isinstance(p, Mapping) else p).encode())
        self._call_groups[key] = ("call:" + h.hexdigest(), frozenset(by_content))
        while len(self._call_groups) > 4096:
            self._call_groups.popitem(last=False)

    def call_lookup(self, key: str, site: Any, hit: bool, peek: Callable[[str], Any] | None) -> bool:
        """Check a call's entry before it is served: False when its trace
        says it is stale, and the call runs again."""
        noted = self._call_groups.get(key)
        if noted is None:
            return hit
        pending = self.check("call", key, noted[0], hit, site.source, peek)
        if hit and self.stale(pending):
            self.resolve(pending, False)
            return False
        self.resolve(pending, hit)
        if hit:
            unit = self.current()
            if unit is not None:
                trace = self.traces.get(key)
                if trace is None:
                    unit.markers.add("call_hit_untraced")
                else:
                    unit.extra.extend(trace["items"])
                    unit.markers.update(trace.get("markers", ()))
        return hit

    def call_finished(self, key: str, site: Any, unit, stored: bool, disk: bool) -> None:
        noted = self._call_groups.get(key)
        if unit is None or noted is None or not stored:
            return
        group, by_content = noted
        inputs = [n for n in site.free_names if n not in by_content]
        self.store("call", key, group, site.source, unit, inputs, disk)

    # -- reporting --------------------------------------------------------
    def summary(self) -> dict:
        c = self.counts
        disagree = {
            k: v for k, v in c.items() if k.endswith((":stale_suspect", ":missed_reuse", ":missed_reuse_evicted"))
        }
        return {
            "on": self.ok,
            "reason": self.reason,
            "log": os.environ.get(_LOG_ENV) or (os.path.join(self.dir, "log.jsonl") if self.dir else None),
            "counts": dict(sorted(c.items())),
            "disagreements": disagree,
            "markers": dict(self.markers),
            "shadow_seconds": round(self.spent, 4),
            "restarts": self.recorder.restarts,
            "other_tools": self.recorder.other_tools() if self.ok else {},
        }

    def report_at_exit(self) -> None:
        try:
            s = self.summary()
            if os.environ.get(_LOG_ENV):
                self._write("log", {"event": "summary", "pid": os.getpid(), **s})
            if self.dir is not None:
                os.makedirs(self.dir, exist_ok=True)
                with open(os.path.join(self.dir, f"summary-{os.getpid()}.json"), "w", encoding="utf-8") as fh:
                    json.dump(s, fh, indent=1, default=str)
            n = sum(s["disagreements"].values())
            print(
                f"cash shadow: {n} disagreement(s) {s['disagreements']}, "
                f"{sum(v for k, v in s['counts'].items() if k.endswith(':traces'))} trace(s), "
                f"{s['shadow_seconds']}s; log {s['log']}",
                file=sys.stderr,
            )
        except Exception:  # noqa: BLE001 - the exit summary is best effort
            pass


_UNSET = object()
#: The digest of a ``"lib"`` item whose settings all hold (`Shadow._library_now`).
_LIB_HELD = "held"


def _defaults(fn: Any, code: Any, value_digest: Callable[[Any], str]) -> str:
    if type(fn) is types.FunctionType and fn.__code__ is code and (fn.__defaults__ or fn.__kwdefaults__):
        return "/" + value_digest((fn.__defaults__, fn.__kwdefaults__))
    return ""


def _environ_digest() -> str:
    from ...tracking.trace_items import value_digest

    return value_digest(sorted(os.environ.items()))


#: How many items `_in_a_value` looks at, all globals together.
_IN_A_VALUE_AT = 5_000


#: How deep `_in_a_value` looks: ``pipe.steps[0][1].func`` of a pipeline
#: in a global is five steps down.
_IN_A_VALUE_DEPTH = 6


def _in_a_value(
    code: types.CodeType, spaces: Iterable[tuple[str | None, Mapping[str, Any]]], private: bool = False
) -> tuple[str | None, str] | None:
    """``(module, name)`` of the global of *spaces* that holds a function of
    *code* some steps down: an item of a list, tuple or dict, an attribute
    of an object, a member of a class of the user's (a
    ``cached_property``'s function, a ``default_factory``), a default or a
    closure cell of a function (a decorator's wrapper without
    ``functools.wraps``), or what a method holder or ``partial`` wraps. None
    when none does. The global's digest holds that function: its code, its
    defaults and its closure. With *private*, globals named with a leading
    underscore too (a library's ``_registry``)."""
    from ...tracking.trace_items import is_user_type

    looked = 0
    seen: set[int] = set()
    pending: list[tuple[Any, int, tuple[str | None, str]]] = []
    modules: set[Any] = set()

    def users(cls: type) -> bool:
        # A class made in one of *spaces*, or in a module of the user's.
        return type.__dict__["__module__"].__get__(cls) in modules or is_user_type(cls)

    for module, ns in spaces:
        modules.add(attribute_or(ns, "get", dict().get)("__name__"))
        try:
            pending.extend(
                (v, 0, (module, k))
                for k, v in list(ns.items())
                if isinstance(k, str) and not k.startswith("__") and (private or not k.startswith("_"))
            )
        except Exception:  # noqa: BLE001 - a namespace that cannot be listed
            continue
    while pending and looked < _IN_A_VALUE_AT:
        value, depth, root = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        looked += 1
        kind = type(value)
        if kind is types.FunctionType and value.__code__ is code and depth:
            return root
        if depth >= _IN_A_VALUE_DEPTH or kind in (str, bytes) or issubclass(kind, types.ModuleType):
            continue
        try:
            items = _held_parts(value, kind, users)
        except Exception:  # noqa: BLE001 - a value that cannot be looked into
            continue
        pending.extend((item, depth + 1, root) for item in items[:1000])
    return None


def _held_parts(value: Any, kind: type, users: Callable[[type], bool]) -> list:
    """What *value* holds that `_in_a_value` looks at, read without asking
    it (no ``__getattr__`` or property of the user's runs)."""
    if kind is types.FunctionType:
        parts = [*(value.__defaults__ or ()), *(value.__kwdefaults__ or {}).values()]
        for cell in value.__closure__ or ():
            with contextlib.suppress(ValueError):
                parts.append(cell.cell_contents)
        return parts + list(value.__dict__.values())
    if kind is list or kind is tuple:
        return list(value[:1000])
    if kind is dict:
        return list(value.values())[:1000]
    if kind is staticmethod or kind is classmethod:
        return [value.__func__]
    if kind is property:
        return [value.fget, value.fset, value.fdel]
    if kind is functools.partial:
        return [value.func, *value.args, *value.keywords.values()]
    if kind is dataclasses.Field:
        return [value.default, value.default_factory]
    if issubclass(kind, type):
        if not users(value):
            return []
        return list(type.__dict__["__dict__"].__get__(value).values())
    # Not ``value.__dict__``: no ``__getattr__`` of the user's runs. A
    # ``cached_property`` holds its function there too.
    own = object.__getattribute__(value, "__dict__")
    return list(own.values())[:1000] if type(own) is dict else []


def _library_holders(code: types.CodeType, notebook: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(module, name)`` of each global of a library module, one the
    notebook imported, that holds a function of *code*: a patch
    (``statistics.mean = mk(99)``, ``= user.__defaults__[0]``), as is or in
    a ``partial`` or method holder. Their digests hold the function's
    defaults and closure, which the code alone does not: ``mk(77)`` set in
    its place was served what ``mk(99)`` gave. Every one, not the first:
    which of ``mean = mk(99)`` and ``median = mk(77)`` ran, the trace does
    not say, and taking ``mean`` vouched for ``median``."""
    return [
        (name, attr)
        for name, own in _library_spaces(notebook)
        for attr, value in list(own.items())
        if isinstance(attr, str) and _wraps_code(value, code)
    ]


def _library_spaces(notebook: Mapping[str, Any]) -> list[tuple[str, dict]]:
    """``(name, globals)`` of each module the notebook imported, as
    ``sys.modules`` has it, other than the notebook's own."""
    try:
        values = list(notebook.values())
    except Exception:  # noqa: BLE001 - a namespace that cannot be listed
        return []
    seen: set[int] = set()
    spaces: list[tuple[str, dict]] = []
    for module in values:
        if not issubclass(type(module), types.ModuleType) or id(module) in seen:
            continue
        seen.add(id(module))
        own = attribute_or(module, "__dict__", None)
        name = attribute_or(module, "__name__", None)
        if not isinstance(own, dict) or own is notebook or not isinstance(name, str):
            continue
        if sys.modules.get(name) is not module:
            continue
        spaces.append((name, own))
    return spaces


def _wraps_code(value: Any, code: types.CodeType) -> bool:
    """Is *value* a function of *code*, or a ``partial``, staticmethod or
    classmethod of one? Read by exact type: nothing of the value's runs."""
    kind = type(value)
    if kind is functools.partial:
        value = value.func
    elif kind is staticmethod or kind is classmethod:
        value = value.__func__
    return type(value) is types.FunctionType and value.__code__ is code


def _held_digest(ns: Mapping[str, Any], name: str, value_digest: Callable[[Any], str]) -> str:
    """The digest of what the global *name* of *ns* holds, or of the class
    attribute ``Class.attr`` it names (`Shadow._holder`), read from the
    class's own dict."""
    if "." not in name:
        return value_digest(ns[name]) if name in ns else "absent"
    owner, attr = name.split(".", 1)
    cls = ns.get(owner)
    if not isinstance(cls, type):
        return "absent"
    try:
        member = type.__dict__["__dict__"].__get__(cls).get(attr, _UNSET)
    except Exception:  # noqa: BLE001 - a class whose dict cannot be read
        return "missing"
    if member is _UNSET:
        return "absent"
    if instance_of(member, (staticmethod, classmethod)):
        member = member.__func__
    return value_digest(member)


def _stmt_group(run: Any) -> str:
    return f"stmt:{run.source_hash}:{run.occurrence_index}"


def enable() -> Shadow | None:
    """Turn shadow mode on in this process (``CASH_SHADOW=1`` does it at import)."""
    global SHADOW, _REASON
    if SHADOW is not None:
        return SHADOW
    shadow = Shadow()
    if not shadow.ok:
        _REASON = shadow.reason
        return None
    SHADOW = shadow
    if shadow.diagnose:
        register_atexit(shadow.report_at_exit)
    return shadow


def disable() -> None:
    """Turn shadow mode off. The recorder stays: traced calls use it too."""
    global SHADOW
    shadow, SHADOW = SHADOW, None
    if shadow is not None:
        shadow.recorder.notebook_ns = None
        if shadow.diagnose:
            unregister_atexit(shadow.report_at_exit)
        for fh in (shadow._log, shadow._trace_file):
            if fh is not None:
                fh.close()


def status() -> dict | None:
    """The summary for ``%cash_status``; None unless ``CASH_SHADOW=1``."""
    if not diagnosing():
        return None
    if SHADOW is not None:
        return SHADOW.summary()
    if requested():
        return {"on": False, "reason": _REASON}
    return None


# The diagnosis from import, as before; traces alone from the notebook's
# start (`CashMagics`), so a script that never runs a cell installs nothing.
if diagnosing():
    enable()
