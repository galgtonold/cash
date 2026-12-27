"""What a statement read from outside the notebook's variables, as it ran.

A statement reading the environment (``os.environ["MODE"]``) or the data of
one of the user's modules (``mylib.K``, through a function of the module) is
keyed on the values it read. The runtime reads them when it keys the
statement and records them (:class:`ReadParts`); the upstream simulation,
which runs where the environment and the modules hold what the whole notebook
left in them, takes a value from that record rather than live when the
difference is the notebook's own doing: ``os.environ["MODE"] = "b"`` in a
cell below the reader must not re-key the reader. A change made outside the
notebook's cells -- by the shell that started the kernel, a launcher, a
debugger, an edit of the module's file -- is the live value, and is seen.

The runtime tells the two apart by watching the values the records hold
around every statement it runs (:func:`snapshot`, :func:`note_writes`): the
last statement that changed one, and what it left. A live value equal to
what a statement of the notebook left is the notebook's doing; any other is
not. Every statement, not only one whose text spells a change: a function
it calls (``setmode("b")``, ``mylib.configure()``), a magic (``%env``,
``%cd``) or ``importlib.reload(mylib)`` changes them as surely.
"""

from __future__ import annotations

import hashlib
import sys
import types
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from typing import Any, NamedTuple

from .. import _weak
from .._memo import CODE_OBJECTS, LruMemo
from .._type_memo import class_dict
from .._user_attrs import attribute_or
from ..analysis.ast_util import parse_cached
from ..effects import environment_digests, environment_entry_digest, environment_parts_component
from ..sizing import estimate_object_size
from .callee_reach import (
    local_module_data_imported,
    module_state_writes,
    names_read,
    notebook_module,
    reached_user_code,
)
from .lineage_formula import (
    UNHASHABLE,
    held_code_component,
    module_data_digest,
    module_data_parts_component,
    statement_environment_reads,
)

__all__ = [
    "ReadParts",
    "ReadRecord",
    "Write",
    "changed_since_read",
    "choose",
    "imported_data_component",
    "imported_data_moved",
    "note_writes",
    "REBOUND",
    "outside_changes",
    "watched_module_data",
    "read_parts",
    "one_reading",
    "snapshot",
    "take_known_as_read",
    "watch",
]

#: ``"env"`` for an environment read, ``"mod"`` for module data.
_ENV = "env"
_MOD = "mod"


class ReadParts(NamedTuple):
    """``(label, digest)`` of each environment read and each piece of module
    data a statement reads, in the order its key folds them."""

    env: tuple[tuple[str, str], ...] = ()
    mod: tuple[tuple[str, str], ...] = ()
    #: `held_code_component` of the routines found at modules' attributes:
    #: for a call's key only (`compute_cache_key`), not recorded or watched.
    code_at: str = ""

    def component(self) -> str:
        """The key component: what ``compute_cache_key`` appends."""
        return environment_parts_component(self.env) + module_data_parts_component(self.mod)


class Write(NamedTuple):
    """The last change the runtime saw to a watched value."""

    digest: str
    code: str


@dataclass
class ReadRecord:
    """The runtime's record of what statements read and what changed it
    (``TrackingState.reads``)."""

    #: sha256 of a statement's key without these reads -> what it read when
    #: the runtime last keyed it.
    seen: dict[str, ReadParts] = field(default_factory=dict)
    #: A full key -> the component it folded, for its outputs' lineage.
    by_key: dict[str, str] = field(default_factory=dict)
    #: A full key -> the environment part of that component alone: what a
    #: ``def`` keyed so gives its function's identity
    #: (``lineage_formula.note_function_identity``), so the simulation takes
    #: the value the runtime read where the notebook itself changed it.
    environment_by_key: dict[str, str] = field(default_factory=dict)
    #: A full key -> the ``name:lineage`` of each global its called
    #: functions reached for (``cache_key._callee_deps``), for its outputs'
    #: lineage.
    callees: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: A statement's text -> the ``callees`` its last run was keyed with,
    #: which the simulation reads in place of its own (``compute_cache_key``).
    callees_by_code: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: A statement's text -> what it read when the runtime last keyed it, for
    #: one that reads the environment or a module's data: the upstream check
    #: re-runs a statement only where it would read what it read then
    #: (`changed_since_read`), and warns of one a statement above it changed
    #: since (`repair_notices.settings_changed_above`).
    read_by_code: dict[str, ReadParts] = field(default_factory=dict)
    #: ``(kind, label)`` of every value a record holds: what :func:`snapshot` watches.
    watched: set[tuple[str, str]] = field(default_factory=set)
    #: ``kind:label`` -> the last change the runtime saw a statement make to it.
    writes: dict[str, Write] = field(default_factory=dict)
    #: ``(kind, label)`` -> its digest when the runtime or the upstream check
    #: last read it: a different digest now, not the one a statement of the
    #: notebook left, was made outside the notebook's cells
    #: (:func:`outside_changes`).
    known: dict[tuple[str, str], str] = field(default_factory=dict)
    #: ``(kind, label)`` of module data -> the object its ``known`` digest
    #: was taken of, by weak reference where it takes one: what tells a
    #: value rebound since from one that may only have changed in place
    #: (:func:`outside_changes`'s *module_data* ``"rebound"``).
    objects: dict[tuple[str, str], Any] = field(default_factory=dict)

    def clear(self) -> None:
        """Forget every record, in place: the components hold this object
        (``TrackingState.reset_session_state``)."""
        for f in fields(self):
            getattr(self, f.name).clear()

    def __len__(self) -> int:
        return sum(len(getattr(self, f.name)) for f in fields(self))


def read_parts(code: str, user_ns: Mapping[str, Any] | None, held_code: bool = False) -> ReadParts:
    """What the environment reads and the module data in *code* hold now;
    with *held_code*, a call's key, the routines at modules' attributes too
    (``code_at``), which no other key reads and which may hold big objects."""
    if not code or not user_ns:
        return ReadParts()
    # One reach for both: a keyed call builds this for every call.
    reach = reached_user_code(code, user_ns)
    env = tuple(environment_digests(statement_environment_reads(code, user_ns, reach)))
    mod = tuple((label, _data_digest(label, value)) for label, value in reach.data)
    return ReadParts(env, mod, held_code_component(reach) if held_code else "")


def imported_data_component(
    record: ReadRecord | None,
    code: str,
    name: str,
    *,
    as_run: bool,
    in_notebook: Callable[[str], bool] | None = None,
    made_above: Callable[[str], bool] | None = None,
) -> str:
    """The lineage component of *name* that ``from mylib import CONFIG``
    (*code*) binds to a local module's data: what the module holds there,
    ``:from_data:mylib.CONFIG=digest``; empty for any other name.

    The import binds what the module holds when it runs, and a cell may
    have changed that in place since the file was read (``CONFIG['k'] =
    i`` below it): a second Run All imports the changed dict. On the
    file's source alone, ``CONFIG`` came out of that import with the
    lineage it had the first time, and what reads it was served the first
    run's entries.

    The runtime (*as_run*) reads the data as the import bound it and records
    it, watched like any module data a statement read. The simulation,
    keying the import again where cells below it may have changed the data
    since, takes the recorded digest where a statement of the notebook left
    the data as it is now (:func:`choose`), and the live one where it changed
    outside the notebook's cells. Its name's own: the import's other names
    (``from mylib import CONFIG, helper``) do not move with it.
    """
    for bound, label, value in local_module_data_imported(code):
        if bound != name:
            continue
        live = ReadParts(mod=((label, _data_digest(label, value)),))
        taken = live
        if record is not None:
            key = _imported_data_key(code, name)
            if as_run:
                record.seen[key] = live
                watch(live, record)
            else:
                recorded = record.seen.get(key)
                if recorded is not None:
                    taken = choose(recorded, live, record.writes, in_notebook, made_above)
        label, digest = taken.mod[0]
        return f":from_data:{label}={digest}"
    return ""


def _imported_data_key(code: str, name: str) -> str:
    """Where `imported_data_component` records what *name* bound."""
    return hashlib.sha256(f"from_data:{name}:{code}".encode("utf-8")).hexdigest()


def imported_data_moved(record: ReadRecord | None, code: str, name: str) -> bool:
    """Whether what ``from mylib import CONFIG`` (*code*) would bind to
    *name* now differs from what the runtime recorded it binding: the
    lineage *name* carries then speaks for other data."""
    recorded = record.seen.get(_imported_data_key(code, name)) if record is not None else None
    if recorded is None:
        return False
    for bound, label, value in local_module_data_imported(code):
        if bound == name:
            return recorded.mod != ((label, _data_digest(label, value)),)
    return True


def watch(parts: ReadParts, record: ReadRecord) -> None:
    """Watch what *parts* read, as they read it: called right after
    `read_parts`, with the module data still bound to the objects it
    hashed."""
    for kind, pairs in ((_ENV, parts.env), (_MOD, parts.mod)):
        for label, digest in pairs:
            record.watched.add((kind, label))
            record.known[(kind, label)] = digest
            if kind == _MOD:
                present, value = _module_value(label)
                if present:
                    record.objects[(kind, label)] = _reference(value)


#: The digests of module data taken inside `one_reading`, by the id of the
#: object hashed: ``id -> (object, digest)``. Empty outside it.
_READING: list[dict[int, tuple[Any, str]]] = []


@contextmanager
def one_reading() -> Iterator[None]:
    """Hash each piece of module data at most once inside the block.

    For a stretch where no code of the notebook runs -- the upstream
    simulation: its look for outside changes and the keys of the statements
    it simulates read the same table, and each read hashed all of it (three
    times 0.25 s for a 256 MB one, in the cell after its reader). Outside
    the block every read hashes again, as code may have changed the data in
    place since."""
    _READING.append(_READING[-1] if _READING else {})
    try:
        yield
    finally:
        _READING.pop()


def take_known_as_read(record: ReadRecord) -> None:
    """Inside `one_reading`: module data still bound to the object its
    known digest was taken of reads as that digest, unhashed, unless it was
    hashed in the block already.

    For a cell that the data reaches only through what a reader built, or
    not at all (`outside_changes` with *module_data* `REBOUND` or ``False``):
    the statements the simulation keys again take the view the look for
    outside changes took -- a change made in place to data it did not hash
    is left to a cell that reads it -- rather than hash a table to find out
    what that look chose not to."""
    if not _READING:
        return
    memo = _READING[-1]
    for key, reference in list(record.objects.items()):
        known = record.known.get(key)
        if key[0] != _MOD or known is None or known.startswith(UNHASHABLE):
            continue
        present, value = _module_value(key[1])
        if present and _same_object(reference, value):
            # Already hashed in the block (a small value the look for
            # outside changes took): that digest stands.
            memo.setdefault(id(value), (value, known))


def _data_digest(label: str, value: Any) -> str:
    """`module_data_digest` of *value*, taken once per object inside
    `one_reading`."""
    if not _READING:
        return module_data_digest(label, value)
    memo = _READING[-1]
    held = memo.get(id(value))
    if held is not None and held[0] is value:
        return held[1]
    digest = module_data_digest(label, value)
    if not digest.startswith(UNHASHABLE):
        # Held, so its id is not reused inside the block.
        memo[id(value)] = (value, digest)
    return digest


#: `outside_changes`'s *module_data* for a caller that only derives from
#: what read the data: a value rebound to another object is looked at, and
#: a big one still the same object is not hashed (`_left_to_readers`).
REBOUND = "rebound"

#: Module data at least this big, by `estimate_object_size`, is not hashed
#: to look for a change made to it in place before a cell that only derives
#: from its reader: a 256 MB table cost 0.25 s before each such cell. Below
#: it, hashing costs a few milliseconds and is still done.
_HASHED_IN_PLACE_BELOW = 4 * 1024 * 1024


def outside_changes(
    record: ReadRecord, in_notebook: Callable[[str], bool] | None = None, *, module_data: bool | str = True
) -> bool:
    """Whether a watched value changed since the runtime last read it,
    other than as a statement of the notebook left it, so outside the
    notebook's cells; and take the new values as known.

    Module data is hashed in full to be compared (an 80 MB table: 0.2 s), so
    a caller that cannot be reached by it passes *module_data* ``False`` and
    leaves it out, and one that only derives from a statement that read it
    passes `REBOUND`: a value of the module bound to another object since
    its digest was taken (``mylib.K = 5``, ``mylib.TABLE = load()``) is
    looked at, and so is a small one still bound to that object; a big one
    is not hashed (`_left_to_readers`) -- a change made to it in place is
    left to a cell that reads the data itself. What is not looked at stays
    known as it was, so the next full look still sees the change.
    """
    changed = False
    for key in record.watched:
        if key[0] == _MOD:
            if not module_data:
                continue
            present, value = _module_value(key[1])
            if module_data == REBOUND and present and _left_to_readers(record.objects.get(key), value):
                continue
        digest = _current(*key)
        if record.known.get(key) != digest and not digest.startswith(UNHASHABLE):
            write = record.writes.get(f"{key[0]}:{key[1]}")
            ours = write is not None and write.digest == digest and in_notebook is not None and in_notebook(write.code)
            changed = changed or not ours
        record.known[key] = digest
        if key[0] == _MOD:
            if present:
                record.objects[key] = _reference(value)
            else:
                record.objects.pop(key, None)
    return changed


def _left_to_readers(reference: Any, value: Any) -> bool:
    """Whether *value*, the module data now, is the object *reference*
    (`_reference`) was taken of, and too big to hash for an in-place change
    before a cell that does not read it (`_HASHED_IN_PLACE_BELOW`)."""
    if not _same_object(reference, value) or _immutable(value):
        return False
    try:
        return estimate_object_size(value) >= _HASHED_IN_PLACE_BELOW
    except Exception:  # noqa: BLE001 - sizing arbitrary user data: hash it
        return False


def _reference(value: Any) -> Any:
    """What `_same_object` asks of: a weak reference to *value*, or, for a
    value that takes none (a list, a dict), a one-item tuple holding it --
    kept alive, its id cannot be reused by another object."""
    try:
        return _weak.ref(value)
    except TypeError:
        return (value,)


def _same_object(reference: Any, value: Any) -> bool:
    """Whether *reference* (`_reference`) is to *value* itself."""
    if reference is None:
        return False
    if isinstance(reference, tuple):
        return reference[0] is value
    return reference() is value


def watched_module_data(record: ReadRecord) -> frozenset[str]:
    """The labels of the module data the record watches (``mylib.K``)."""
    return frozenset(label for kind, label in record.watched if kind == _MOD)


def snapshot(
    watched: Iterable[tuple[str, str]], code: str | None = None, user_ns: Mapping[str, Any] | None = None
) -> dict[tuple[str, str], str]:
    """The current digest of each watched value a statement may change,
    before it runs: the environment and the module constants whatever the
    statement is (cheap to read, see `_current`), and module data that can
    change in place only when the statement *code* reaches its module
    (`may_change_module_data`). That data is hashed in full: watched around
    every statement, a 128 MB table read once by ``v = helpers.score(3)``
    cost 0.7 s around every later ``x = 1``. *code* None, or not Python (a
    magic: ``%run``, ``%autoreload``): all of it."""
    if code is not None and ("get_ipython()" in code or parse_cached(code) is None):
        code = None
    found: dict[tuple[str, str], str] = {}
    reached: frozenset[str] | None = None
    for kind, label in watched:
        if kind == _MOD and code is not None:
            present, value = _module_value(label)
            if present and not _immutable(value):
                if reached is None:
                    reached = may_change_module_data(code, user_ns)
                if _reached_name(label) not in reached and not _named_in(code, user_ns, value):
                    continue
        found[(kind, label)] = _current(kind, label)
    return found


def _reached_name(label: str) -> str | None:
    """The name `may_change_module_data` gives the module *label* lives in:
    a made module's own name for a ``@m.v`` label (`module_state_writes`
    names it so)."""
    name = _module_of(label)
    if name is not None and name.startswith("@"):
        return attribute_or(_loaded_module(name), "__name__", None)
    return name


def may_change_module_data(code: str, user_ns: Mapping[str, Any] | None) -> frozenset[str]:
    """The local modules whose data running *code* can change: the ones it
    reaches (`reached_user_code`: their functions, the functions of the
    user's it calls, the module objects it names -- ``mylib.K = 7``,
    ``importlib.reload(mylib)``, ``vars(mylib)["K"] = 7``) and those it sets
    state on (`module_state_writes`)."""
    try:
        return reached_user_code(code, user_ns).modules | module_state_writes(code, user_ns)
    except Exception:  # noqa: BLE001 - when unsure, every module may change
        return frozenset(
            name for name, module in list(sys.modules.items()) if issubclass(type(module), types.ModuleType)
        )


def _named_in(code: str, user_ns: Mapping[str, Any] | None, value: Any) -> bool:
    """Whether *code* names a variable bound to *value* itself (``arr =
    mylib.DATA`` above, ``arr[0] = 5`` here)."""
    if not user_ns:
        return False
    try:
        return any(user_ns.get(name) is value for name, _attrs in names_read(code))
    except Exception:  # noqa: BLE001 - when unsure, it may
        return True


def note_writes(before: Mapping[tuple[str, str], str], code: str, record: ReadRecord) -> None:
    """Record, for each value in *before* that *code* changed, what it left."""
    for (kind, label), digest in before.items():
        after = _current(kind, label)
        if after != digest and not (after.startswith(UNHASHABLE) and digest.startswith(UNHASHABLE)):
            record.writes[f"{kind}:{label}"] = Write(after, code)


def choose(
    recorded: ReadParts,
    live: ReadParts,
    writes: Mapping[str, Write] | None,
    in_notebook: Callable[[str], bool] | None,
    made_above: Callable[[str], bool] | None = None,
) -> ReadParts:
    """The values a key not made by the runtime takes: each one *live* as a
    rule, the *recorded* one where the difference is the notebook's own doing
    -- the live value is what a statement of the notebook left -- or cannot
    be told (a value that cannot be hashed).

    Not where the statement that left the live value stands above the one
    keyed (*made_above*, the simulation's walk so far): a run from the top
    reads that value there. Clicked ``os.environ['M'] = '9'`` with ``def
    mode()``, then ``x = [mode()]``, then ``os.environ['M'] = '1'`` above
    it, then ``x.append(5)``: keyed on the recorded ``'9'``, ``x`` matched
    and the cell gave ``[9, 5]``, where Run All gives ``[1, 5]``; keyed on
    the live value, the check re-runs the reader. A setting below the
    reader is not yet walked, so the reader keeps what it read."""

    def pick(kind: str, rec: tuple[tuple[str, str], ...], now: tuple[tuple[str, str], ...]):
        seen = dict(rec)
        chosen = []
        for label, digest in now:
            old = seen.get(label)
            if (
                old is not None
                and old != digest
                and _keep_recorded(kind, label, old, digest, writes, in_notebook)
                and not _made_above(kind, label, writes, made_above)
            ):
                digest = old
            chosen.append((label, digest))
        return tuple(chosen)

    return ReadParts(pick(_ENV, recorded.env, live.env), pick(_MOD, recorded.mod, live.mod))


def changed_since_read(
    recorded: ReadParts,
    live: ReadParts,
    writes: Mapping[str, Write] | None,
    in_notebook: Callable[[str], bool] | None,
) -> tuple[str, Write] | None:
    """The first environment read *live* holds that a statement of the
    notebook changed since a statement read *recorded*, as ``(label, the
    change)``; None when none was. A key the simulation builds takes the
    recorded value there (:func:`choose`), and the statement, run again,
    reads the new one: what it gives is not what the simulation took it for.

    Not module data: a statement reaches it through every function and
    class of the module it hands over, called or not (``pickle.dump([m.Order]
    + rows, f)`` reaches what ``Order``'s methods read), so a change to it
    says much less about what a re-run gives."""
    if in_notebook is None or not writes:
        return None
    seen = dict(recorded.env)
    for label, digest in live.env:
        old = seen.get(label)
        if old is None or old == digest:
            continue
        write = writes.get(f"{_ENV}:{label}")
        if write is not None and write.digest == digest and in_notebook(write.code):
            return label, write
    return None


def _made_above(
    kind: str, label: str, writes: Mapping[str, Write] | None, made_above: Callable[[str], bool] | None
) -> bool:
    """Whether the last change to *label* was made by a statement above the
    one being keyed (*made_above*)."""
    if made_above is None:
        return False
    write = (writes or {}).get(f"{kind}:{label}")
    return write is not None and made_above(write.code)


def _keep_recorded(
    kind: str,
    label: str,
    old: str,
    now: str,
    writes: Mapping[str, Write] | None,
    in_notebook: Callable[[str], bool] | None,
) -> bool:
    if old.startswith(UNHASHABLE) and now.startswith(UNHASHABLE):
        return True
    write = (writes or {}).get(f"{kind}:{label}")
    return write is not None and write.digest == now and in_notebook is not None and in_notebook(write.code)


def _current(kind: str, label: str) -> str:
    if kind == _ENV:
        return environment_entry_digest(label)
    found, value = _module_value(label)
    if not found:
        return "missing"
    if not _immutable(value):
        return _data_digest(label, value)
    # Watched around every statement: a constant the module still holds is
    # not hashed again. The value is held, so its id is not reused.
    held = _IMMUTABLE_DIGESTS.get(id(value))
    if held is None or held[0] is not value:
        held = _IMMUTABLE_DIGESTS[id(value)] = (value, module_data_digest(label, value))
    return held[1]


#: id(value) -> (value, digest) of the immutable module data :func:`_current` read.
_IMMUTABLE_DIGESTS: LruMemo[int, tuple[Any, str]] = LruMemo(CODE_OBJECTS)


def _immutable(value: Any) -> bool:
    """A number, string or bytes, or a tuple or frozenset of them."""
    if isinstance(value, (bool, int, float, complex, str, bytes)):
        return True
    return isinstance(value, (tuple, frozenset)) and all(_immutable(item) for item in value)


def _module_of(label: str) -> str | None:
    """The loaded module the module-data *label* lives in."""
    parts = label.split(".")
    for end in range(len(parts) - 1, 0, -1):
        name = ".".join(parts[:end])
        if issubclass(type(_loaded_module(name)), types.ModuleType):
            return name
    return None


def _loaded_module(name: str) -> Any:
    """The module *name*: loaded, or, for ``@path``, the one made as the
    notebook ran that the notebook's *path* is bound to (`notebook_module`)."""
    if name.startswith("@"):
        return notebook_module(name[1:])
    return sys.modules.get(name)


def _module_value(label: str) -> tuple[bool, Any]:
    """``(found, value)`` of the module data at *label* now."""
    name = _module_of(label)
    if name is None:
        return False, None
    obj: Any = _loaded_module(name)
    for attr in label[len(name) + 1 :].split("."):
        kind = type(obj)
        namespace = (
            vars(obj) if issubclass(kind, types.ModuleType) else class_dict(obj) if issubclass(kind, type) else None
        )
        if namespace is None or attr not in namespace:
            return False, None
        obj = namespace[attr]
    return True, obj
