"""How a call's arguments become the args segment of its key."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import gc
import hashlib
import inspect
import itertools
import logging
import operator
import pickle
import sys
import threading
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .. import _cash_views, _pandas_compat, _plain_data, _weak, kept_state, value_watch
from .._clock import perf_counter as _perf_counter
from .._memo import ARGUMENTS, FRAMES, LruMemo
from .._type_memo import TypeMemo, class_dict, class_module, class_name, class_qualname, type_key
from .._user_attrs import from_family, instance_of, named_attr, plain_getattr
from ..backends.frame_sharing import is_pin
from ..bare_instances import NAMELESS_FIX, NamelessInstanceError, is_bare, may_be_bare, name_of
from ..canonical_form import (
    NOT_HOOKED,
    ContentHashing,
    TooDeepValueError,
    canonical_bytes,
    canonical_call_bytes,
    canonical_marker_bytes,
    field_rows_only,
    index_digest,
    register_plain_hook,
    stable_key_repr,
)
from ..content_hashers import (
    BUILTIN_CONTENT,
    ColumnPieces,
    builtin_family_of,
    builtin_hash,
    column_pieces,
    immutable_items,
    immutable_labels,
    is_native_panic,
    polars_signature,
    set_frame_reader,
    set_piece_source,
)
from ..exceptions import CashCacheIneffectiveWarning
from ..jit_functions import is_jit_type, jit_options, jit_python_function
from ..lineage_tag import own_tag, tags_trusted
from ..unnamed_code import write_user_functions_when
from ..value_types import BUILTIN_CONTAINERS, CODELESS_PRIMS, IMMUTABLE_PRIMS, writable_types
from .cash_key import cash_key_method, cash_key_method_of_type, type_name

if TYPE_CHECKING:
    from .cached_function import CachedFunction
    from .cash_key import KeyCheck
    from .frozen import FrozenResults
    from .reporting import Notices

logger = logging.getLogger(__name__)

#: A census taken while one cache key is built, shared by the code fold and the
#: argument hash so a big argument is looked at once (`plain_census`). None
#: outside a key build: after the body has run, an argument may have changed.
PLAIN_CENSUS = threading.local()


def plain_census(value: Any) -> tuple[str, Any, dict] | None:
    """What kind of plain data *value* is, memoized for the key build in progress.

    ``("plain", value, shared)`` for lists and tuples of primitives
    (`_plain_data.is_plain`), ``("plain_aliased", (value, repeats), shared)``
    for such data holding one list more than once (`_plain_data.aliases`),
    ``("plain_numpy", (value, repeats), shared)`` for plain data with numpy
    scalars among its leaves, ``("dict_rows", (keys, rows[, repeats]), shared)``
    for a list of dicts sharing their keys (`_plain_data.dict_rows`),
    ``("tree", (value, repeats), shared)`` for other JSON-like data
    (`_plain_data.tree_levels`), None for anything else. *shared* locates
    the containers inside that another argument could also hold
    (`_plain_data.sharing`).
    """
    memo = getattr(PLAIN_CENSUS, "memo", None)
    if memo is not None:
        hit = memo.get(id(value))
        if hit is not None and hit[0] is value:
            return hit[1]
    found: tuple[str, Any, dict] | None = None
    shape = _plain_data.sharing(value)
    if shape is not None:
        repeats, shared, numpy = shape
        if numpy:
            found = ("plain_numpy", (value, repeats), shared)
        else:
            found = ("plain_aliased", (value, repeats), shared) if repeats else ("plain", value, shared)
    else:
        rows = _plain_data.dict_rows_unchecked(value)
        if rows is not None:
            # A row's values are held by its dict and by its tuple in *rows*.
            shape = _plain_data.sharing(rows[1], held_twice_at=1)
            if shape is not None and not shape[2]:
                repeats, shared, _numpy = shape
                shared.update(_plain_data.shared_rows(value))
                found = ("dict_rows", (*rows, repeats) if repeats else rows, shared)
            # Its tuples reference every value: held here, they would make
            # each one look shared to the next census.
            del rows
        if found is None:
            shape = _plain_data.sharing(value, tree=True)
            if shape is not None:
                found = ("tree", (value, shape[0]), shape[1])
    if memo is not None:
        memo[id(value)] = (value, found)
    return found


def plain_key_part(value: Any) -> Any:
    """*value*, or -- for plain data -- a marker holding the digest of its content.

    Each plain argument is keyed by its content on its own, pickled without the
    memo (`_plain_data.pickle_unshared`), so one small dict beside two million
    rows does not send the rows down the general path. With the C extension,
    the marker a value got before comes back without a census or a pickle
    while the watchers prove the value unchanged (`value_watch.digest`).
    """
    if type(value) not in _plain_data.TREE_NODES:
        return value
    if value_watch.WATCHING:
        return value_watch.digest(value, _plain_key_part, value_watch.KIND_PLAIN_KEY, _is_marker)
    return _plain_key_part(value)


def _is_marker(value: Any, part: Any) -> bool:
    """Is *part* a marker for *value* (one the watchers may hand back), not
    *value* itself, which the walk keys instead?"""
    return part is not value


def is_plain_data(value: Any) -> bool:
    """Is *value* plain or JSON-like data (`plain_census`)? Answered from
    the marker the watchers kept for it when they prove it unchanged."""
    if value_watch.WATCHING and value_watch.peek(value, value_watch.KIND_PLAIN_KEY) is not None:
        if value_watch.VERIFY and plain_census(value) is None:
            raise value_watch.WatchMismatch(f"a watched {class_name(type(value))} kept as plain data is not plain")
        return True
    return plain_census(value) is not None


def _plain_key_part(value: Any) -> Any:
    """`plain_key_part`, read from the value."""
    census = plain_census(value)
    if census is None:
        return value
    kind, data, _shared = census
    if kind == "plain_numpy":
        h = hashlib.sha256(_plain_data.level_key_bytes(data[0]))
        h.update(pickle.dumps(data[1], protocol=4))
        return (f"__cash_{kind}__", h.hexdigest())
    return (f"__cash_{kind}__", hashlib.sha256(_plain_data.pickle_unshared(data)).hexdigest())


def shared_across(values: list, keyed: list, walked: dict) -> tuple:
    """Where one writable container is reachable from two arguments.

    ``((argument, level, position), where it was first met)`` per repeat:
    a container held by two arguments changes in both when written, where
    two equal copies change in one, so the two calls key apart. Plain and
    JSON-like arguments are keyed by digests of their own content, so their
    shared containers come from the census (`plain_census`), and are
    compared with each other, with every argument itself, and with what
    the canonical walk of the other arguments met (*walked*, its ``_seen``).
    *keyed* is what each of *values* is keyed as (`hash_payload`'s digests).
    """
    if sum(type(value) not in IMMUTABLE_PRIMS for value in values) < 2:
        # One argument that can hold a container, or none: nothing it holds
        # is held by another argument, and what the walk met is only the
        # key's own form (markers and atoms), never inside it. Its census
        # need not be taken here (`value_watch` may have spared the rest).
        return ()
    first: dict[int, tuple] = {}
    found: list = []
    writable = writable_types()
    for i, (value, digest) in enumerate(zip(values, keyed)):
        census = plain_census(value) if digest is value and type(value) in _plain_data.TREE_NODES else None
        spots = [(id(value), (i, -2, 0))] if isinstance(value, writable) else []
        if census is not None:
            spots.extend((oid, (i, *where)) for oid, where in census[2].items())
        for oid, where in spots:
            earlier = first.get(oid)
            if earlier is not None:
                found.append((where, earlier))
                continue
            first[oid] = where
            # Keyed apart from the walk -- by its census, or by a digest of
            # its own (an array, a frame) -- an argument the walk met
            # inside another (``f(arr, Rec(arr))``) is held by both.
            met = walked.get(oid) if census is not None or digest is not value else None
            if met is not None:
                found.append((where, ("walked", met[0])))
    return tuple(found)


#: Values whose identity is code plus what it captures. A hasher registered for
#: one of these types covers every such value in the process, and the obvious
#: one -- by name -- gives every closure one factory makes the same identity.
#: `ArgHasher.first_unhashable_arg` found only built-in-typed arguments.
NO_SUSPECT = object()


CODE_VALUE_TYPES = (types.FunctionType, types.MethodType, functools.partial)


#: Set while the arguments of a call are hashed (`ArgHasher.hash_call_payload`):
#: there the code-argument fold keys every function the arguments carry, so a
#: lambda or a closure stands by its name (`code_value_stand_in`). Elsewhere
#: (a helper's defaults, a global's value) nothing else keys its code.
_CALL_ARGUMENTS = contextvars.ContextVar("cash_call_arguments", default=False)


def code_value_stand_in(value: Any) -> tuple | None:
    """What a lambda or a closure of the user's stands for in a call's
    arguments' payload, or None for any other value, or outside one.

    Pickle writes a function by its module and name, and finds neither for
    ``lambda d: d * 2`` or the ``g`` that ``make(3)`` returns: such an
    argument made the call run uncached. Its identity is its code, what that
    code reads and what it captured, all of which the code-argument fold
    puts in the key (`CodeArgs.carrier_parts`); here it stands by name. A
    library's closure is not the user's code and keeps failing, so the call
    runs uncached with KEY-UNHASHABLE-ARG."""
    if not _CALL_ARGUMENTS.get() or type(value) is not types.FunctionType or _pickles_by_reference(value):
        return None
    from .code_args import defined_in_user_code  # it imports this module

    if not defined_in_user_code(value):
        return None
    return ("__cash_code_value__", plain_getattr(value, "__module__", None), plain_getattr(value, "__qualname__", None))


def _user_function_in_arguments(fn: types.FunctionType) -> bool:
    """Is *fn*, a function of the user's no name finds, inside a call's
    arguments, where the code-argument fold keys it (`code_value_stand_in`)?
    Then a key pickle writes it as what defines it (`unnamed_code`)."""
    if not _CALL_ARGUMENTS.get():
        return False
    from .code_args import defined_in_user_code  # it imports this module

    return defined_in_user_code(fn)


write_user_functions_when(_user_function_in_arguments)


def _pickles_by_reference(fn: types.FunctionType) -> bool:
    """*fn* is found again by its module and qualified name, as pickle looks it up."""
    target: Any = sys.modules.get(plain_getattr(fn, "__module__", None) or "")
    for part in (plain_getattr(fn, "__qualname__", "") or "").split("."):
        if target is None or part.startswith("<"):
            return False
        target = named_attr(target, part, None)
    return target is fn


#: The fix for an unhashable code value. It must NOT suggest
#: `register_hasher(function, ...)`: following that advice is how a second
#: closure got the first one's result.
CODE_ARG_FIX = (
    "pass a module-level function in its place, and give the values it "
    "captures to the cached function as plain arguments, where they reach the "
    "key. Do not register a hasher for function: every closure one factory "
    "makes shares a name, so a hasher keyed on it hands one closure's result "
    "to another. See decorator-limitations.md, 'Code you pass as an "
    "argument'."
)


def unhashable_arg_fix(value: Any, type_name: str, attribute: str | None = None) -> str:
    """The fix line for an argument of *type_name* that could not be hashed;
    *attribute* is the one of its attributes found to be the reason."""
    if instance_of(value, CODE_VALUE_TYPES):
        return CODE_ARG_FIX
    if is_bare(value):
        return NAMELESS_FIX
    if cash_key_method(value) is not None:
        return (
            f"fix {type_name}.__cash_key__(): it must return a value cash can hash, such as a "
            f"string, a number or a tuple of them, and must not raise."
        )
    if attribute is not None:
        top = attribute.partition(".")[0]
        state = plain_getattr(value, "__dict__", None)
        others = [name for name in state if name != top and name.isidentifier()] if type(state) is dict else []
        kept = ", ".join(f"self.{name}" for name in others[:4]) + (", ..." if len(others) > 4 else "")
        example = (
            f", such as `def __cash_key__(self): return ({kept}{',' if len(others) == 1 else ''})`" if others else ""
        )
        return (
            f"if {type_name} is your own class, give it a __cash_key__(self) method that returns what "
            f"identifies an instance and leaves `{top}` out{example}; otherwise register a hasher with "
            f"cash.register_hasher({type_name}, ...), or pass the argument by a hashable value."
        )
    return (
        f"if {type_name} is your own class, give it a __cash_key__(self) method that returns what "
        f"identifies an instance; otherwise register a hasher with cash.register_hasher({type_name}, ...), "
        f"or pass the argument by a hashable value."
    )


#: What `ArgHasher._nested_hasher` does with a value of a type: nothing, key
#: it by its class's ``__cash_key__``, or key it as a JIT-compiled function.
#: Decided once per type: it is asked of every non-primitive value a key walk
#: meets.
_PASS = "pass"
_KEYED = "keyed"
_JIT = "jit"
_BARE = "bare"
_HOOK_KINDS: TypeMemo[str] = TypeMemo()


def _hook_kind(t: type) -> str:
    kind = _HOOK_KINDS.get(type_key(t))
    if kind is not None:
        return kind
    if t in BUILTIN_CONTAINERS or issubclass(t, (type, types.ModuleType, *CODE_VALUE_TYPES)):
        kind = _PASS
    elif is_jit_type(t):
        kind = _JIT
    else:
        kind = _KEYED if cash_key_method_of_type(t) is not None else _BARE if may_be_bare(t) else _PASS
    return _HOOK_KINDS.put(t, kind)


#: How deep ``__cash_key__`` may nest (a key naming an object with its own
#: key); past it, the keys are taken to loop.
_CASH_KEY_MAX_DEPTH = 32
_CASH_KEY_DEPTH = threading.local()


#: Who wrote a value's ``_cash_lineage_hash``, in ``_cash_lineage_src``. Only the
#: notebook's statement layer keeps the tag current as the value changes, so
#: only its tag stands in for the value's content (see `ArgHasher.hash_payload`).
LINEAGE_SRC_STATEMENT = "statement"
LINEAGE_SRC_DECORATOR = "decorator"
#: Written for a function decorated ``frozen=True``: the user's promise that the
#: result is not modified afterwards, trusted like the statement layer's tag and
#: audited now and then (`FrozenResults.audit`).
LINEAGE_SRC_FROZEN = "frozen"


_COW_PANDAS: bool | None = None


#: The costliest argument of the key most recently hashed on this thread:
#: ``(label, seconds, type name, producer, pandas without copy-on-write)``.
#: A description, never the value: a reference here would keep a large
#: argument alive after its caller dropped it.
ARG_COST = threading.local()


def is_cow_pandas(value: Any) -> bool:
    """Is *value* a pandas DataFrame/Series under copy-on-write, of a
    pandas the frame memo may be used with?

    Copy-on-write is the only mode in pandas 3 and opt-in before. Checked
    without importing pandas: a pandas object means it is already loaded.
    The first frame met decides for the process
    (`cash._pandas_compat.frame_memo_usable`): a pandas newer than the
    newest one tested, or one on which the memo misses a write in the
    start-up check, is treated as one without copy-on-write, so every
    frame is hashed each time.
    """
    global _COW_PANDAS
    t = type(value)
    if class_name(t) not in ("DataFrame", "Series") or not from_family(t, "pandas"):
        return False
    if _COW_PANDAS is None:
        # The mode first: the verdict below is kept for the process, and a
        # pandas 2 program met first without copy-on-write may turn it on.
        if not _pandas_compat.copy_on_write():
            _COW_PANDAS = False
            return False
        usable = _pandas_compat.frame_memo_usable(_probe_remember, _probe_vouched)
        if _pandas_compat.frame_memo_state() is None:
            return usable  # this thread is running the start-up check
        _PROBE_MEMO.clear()
        _COW_PANDAS = usable
    return _COW_PANDAS


def _probe_remember(frame: Any) -> bool:
    """Store *frame* in the start-up check's own memo (`_PROBE_MEMO`), as
    `FrameDigests.hash_frame` would after reading it."""
    memo = _probe_memo()
    memo.store(frame, "probe", exposure_mark())
    return id(frame) in memo


def _probe_vouched(frame: Any) -> bool:
    return _probe_memo().lookup(frame) is not None


def _probe_memo() -> FrameDigests:
    if not _PROBE_MEMO:
        _PROBE_MEMO.append(FrameDigests(64))
    return _PROBE_MEMO[0]


#: The memo the start-up check of pandas stores its small frames in, while
#: it runs; emptied when the verdict is in.
_PROBE_MEMO: list = []


def frame_memoable(value: Any) -> bool:
    """Can the copy-on-write memo check *value* instead of reading it
    (`ArgHasher._memo_content_digest`)? A pandas frame under copy-on-write
    whose blocks pandas alone can write (`frame_borrows_its_data`).

    A handle recorded and dropped since does not count: it costs the memo a
    fresh hash, and how a walk keys an object holding the frame must not
    change because ``.values`` was read once."""
    if not is_cow_pandas(value):
        return False
    try:
        return not frame_borrows_its_data(value, since=sys.maxsize)
    except Exception:  # noqa: BLE001 - fails closed: a pandas internals change: no memo
        return False


def frame_signature(obj: Any) -> tuple:
    """What must stay the same for a pandas object's content hash to hold.

    Under copy-on-write, a frame whose data another frame also references
    cannot be written in place: every write path (``loc``/``iloc``/``at``,
    column assignment, ``inplace=True`` methods, ``update``, ``insert``,
    ``pop``) first gives the written frame NEW block arrays, and writes
    through ``.values`` / ``to_numpy()`` raise (the arrays are read-only).
    So the identities of the block arrays, the manager and the axes are an
    exact change signal. The
    axis NAMES are compared by value, because ``df.index.name = ...``
    renames the same Index object and the content hash includes them; so
    are the axes' ``freq``, ``attrs`` and the duplicate-labels flag, which
    the hash also holds and which are set on the same objects.

    Two ways around copy-on-write are closed separately. An Arrow-backed
    array (pandas 3's strings, in a column or an axis) is written by
    swapping the Arrow array it holds, so that array's identity is in the
    signature, as are a categorical's codes and categories
    (`_array_signature`). Every other array is written in place through a
    handle pandas hands out, which is recorded (`watch_array_handles`), or
    is not memoised at all (`frame_borrows_its_data`).
    """
    mgr = _pandas_compat.manager(obj)
    blocks = tuple(_array_signature(block.values) for block in mgr.blocks)
    attrs = pickle.dumps(stable_key_repr(obj.attrs, BUILTIN_CONTENT), protocol=4) if obj.attrs else None
    index = (id(obj.index), _axis_arrays_signature(obj.index), tuple(obj.index.names))
    index += (repr(getattr(obj.index, "freq", None)), attrs, obj.flags.allows_duplicate_labels)
    if hasattr(obj, "columns"):
        columns = (id(obj.columns), _axis_arrays_signature(obj.columns), tuple(obj.columns.names))
        columns += (repr(getattr(obj.columns, "freq", None)),)
        return (id(mgr), blocks, *columns, *index)
    return (id(mgr), blocks, *index, obj.name)


def _axis_arrays_signature(axis: Any) -> tuple:
    return tuple(_array_signature(values) for values in _axis_arrays(axis))


def _array_signature(values: Any) -> tuple:
    """The identities a block's or an axis's array keeps its data in.

    A categorical's are its codes and its dtype, whose categories the
    content hash reads: by value, ``ordered``, and the identities of the
    categories and the arrays they keep (`_axis_arrays_signature`). A
    changed category (``rename_categories``, ``add_categories``,
    ``set_categories``) is a new dtype on a new categorical; the memo's
    shallow copy holds the old ones, so no new one can take their ids.
    """
    signature: tuple = (id(values), id(_pandas_compat.arrow_data(values)))
    dtype = getattr(values, "dtype", None)
    if class_name(type(dtype)) == "CategoricalDtype":
        categories = dtype.categories
        signature += (
            id(_pandas_compat.inner_ndarray(values)),
            id(dtype),
            dtype.ordered,
            id(categories),
            _axis_arrays_signature(categories),
        )
    return signature


def _axis_arrays(axis: Any) -> list:
    """The arrays an axis keeps its labels in; a ``RangeIndex`` keeps none
    (and its ``_data`` would build one)."""
    kind = class_name(type(axis))
    if kind == "RangeIndex":
        return []
    if kind == "MultiIndex":
        return _pandas_compat.multi_index_arrays(axis)
    return [_pandas_compat.index_data(axis)]


def frame_borrows_its_data(
    obj: Any, held: Any = None, since: int = 0, lists: list | None = None, kept: _KeptLists | None = None
) -> bool:
    """Whether *obj*'s data sits in memory something outside pandas may write.

    The memo trusts copy-on-write: while the memo's shallow copy *held*
    shares the blocks, every write through pandas gives *obj* new arrays,
    which `frame_signature` sees. Copy-on-write only governs pandas' own
    objects. An ndarray the frame was built over with ``copy=False`` (or as
    ``index=arr``, which pandas does not copy), or a view of the ndarray a
    block is a view of, is written straight past it: same blocks, changed
    data. The memo answered 10.0 where the frame really summed to 109.0.

    So every array *obj*'s blocks and axes keep their data in, and every
    array those are views of (up to the ndarray that owns the memory), must
    be referenced only by pandas: by a block or an axis of *obj*, of *held*,
    or of another pandas object copy-on-write tracks as sharing them
    (``df.assign(...)``, ``df[cols]``, ``df["c"]``, ``df.reset_index()``),
    or by one of those arrays' views. ``sys.getrefcount`` says how many
    references an array has; any it has beyond those is someone else's
    handle and the frame is hashed afresh. A reference counted as pandas'
    that is not would let a handle through, so each one counted is a
    reference known to exist: an attribute, a list slot, a view's ``base``.

    Memory an ndarray does not own at the end of the chain -- an Arrow
    buffer (``read_parquet``), a memory map, a Python buffer -- can be
    shared in ways no reference count shows, and so can an extension array
    other than dates, durations, Arrow strings and categoricals (a nullable
    array is handed out writable by ``.values``). Such frames are hashed on
    every call. The same goes for a frame some of whose memory a handle has
    reached (`watch_array_handles`) since its content was hashed (*since*,
    an `exposure_mark`), and for a check that cannot run (a pandas
    internals change).

    A categorical's codes are an ndarray, vouched for as a block's is, and
    its categories an Index, vouched for as an axis is. The categorical
    itself, which ``.values`` hands out writable, and its codes are reached
    only through handles that are recorded (`watch_array_handles`); under a
    pandas where they cannot all be, a categorical is not vouched for.

    Called when the memo stores a frame, as well as when it is looked up:
    a caller's array written and then dropped between two calls leaves no
    reference to find at the second.

    A block of Python objects is vouched for only when its items cannot
    change: immutable scalars. With *lists*, a block whose items are all
    lists of immutable scalars (``groupby(...).agg(list)``) is let through
    too, and its lists are appended to *lists*: what they hold can change
    in place, which no reference count shows, so the caller checks them
    item by item against a copy (`FrameDigests`). A list in *kept*, the
    copies, is not read again for what its items are: the check finds the
    same objects in it or fails. So is a block of tuples of immutable
    scalars (``explode`` of a column of ``(action, time)`` records,
    `_immutable_records`), which nothing can change but a write to the
    block: its array is appended to *lists*, and one in *kept* is not read
    again.
    """
    if -1 in _EXPOSED:
        return True
    try:
        found = _frame_memory(obj, held, lists, kept)
        if found is None:
            return True
        arrays, pandas_refs = found
        if _EXPOSED and any(_EXPOSED.get(id(array), _NOT_EXPOSED)[1] > since for array in arrays):
            return True
        baseline = _refcount_baseline()
        return any(
            extra - _cash_views.held(array) != baseline
            for array, extra in zip(arrays, _refs_beyond(arrays, pandas_refs))
        )
    except Exception:  # noqa: BLE001 - fails closed: a pandas internals change: re-hash, the safe answer
        return True


def _frame_memory(
    obj: Any, held: Any, lists: list | None = None, kept: _KeptLists | None = None
) -> tuple[list, dict[int, int]] | None:
    """``(arrays, {id(array): references pandas holds})`` for everything
    *obj* keeps its data in, or ``None`` when some of it cannot be vouched
    for (see `frame_borrows_its_data`).

    A function of its own so that none of its locals is left pointing at an
    array when the references are counted.
    """
    import numpy as np
    import pandas as pd

    FrozenList = _pandas_compat.internal("FrozenList")

    date_arrays = (pd.arrays.DatetimeArray, pd.arrays.TimedeltaArray)
    # Strings held as Python objects (pandas 3 without pyarrow, or
    # ``storage="python"``) are a numpy array of them too; its items are
    # immutable ``str`` or a missing value, which pandas checks on every write.
    string_array = pd.arrays.StringArray
    numpy_wrapper = pd.arrays.NumpyExtensionArray
    categorical = pd.Categorical
    holders: dict[int, Any] = {}
    todo: list = []
    caches: set[int] = set()
    #: The reference lists already walked. Every view of an index (each
    #: Series built over one ``DatetimeIndex``, each result of an operation
    #: on them) shares its index's list; walking it again for each view held
    #: made the walk quadratic: 100 live Series over one index took 10,000
    #: steps a frame, and a ``pvlib`` call over five of them spent most of
    #: its cash time here.
    walked: set[int] = set()
    #: The object arrays whose items were vouched for (`_object_view`).
    vouched: set[tuple] = set()

    def hold(holder: Any) -> None:
        if id(holder) not in holders:
            holders[id(holder)] = holder
            todo.append(holder)

    for frame in (obj, held) if held is not None else (obj,):
        for block in _pandas_compat.blocks(frame):
            hold(block)
        hold(frame.index)
        if hasattr(frame, "columns"):
            hold(frame.columns)

    arrays: list = []
    pandas_refs: dict[int, int] = {}

    def reference(array: Any, wrapper: bool = False) -> bool:
        """Count one reference pandas holds to *array*, then the ones it
        holds itself; False when some of that memory cannot be vouched for.
        With *wrapper*, *array* may also be the thin wrapper ``Index.array``
        puts around a numpy-backed index's labels."""
        while True:
            key = id(array)
            if key in pandas_refs:
                pandas_refs[key] += 1
                return True
            if _pandas_compat.arrow_data(array) is not None:
                # Immutable; a write swaps the Arrow array, which the
                # signature sees. Only strings: a numeric Arrow array can
                # be a zero-copy view of an ndarray someone else writes.
                return _is_arrow_string(_pandas_compat.arrow_data(array).type)
            pandas_refs[key] = 1
            arrays.append(array)
            if isinstance(array, date_arrays) or type(array) is string_array:
                array = _pandas_compat.inner_ndarray(array)
            elif wrapper and type(array) is numpy_wrapper:
                array = _pandas_compat.inner_ndarray(array)
            elif type(array) is categorical and _categoricals_watched():
                # A categorical keeps its values as codes in an ndarray and
                # its labels in the categories, an Index its dtype holds:
                # that Index is vouched for as an axis is.
                hold(array.categories)
                array = _pandas_compat.inner_ndarray(array)
            elif type(array) is not np.ndarray:
                return False
            elif array.base is None:
                return bool(array.flags.owndata)
            elif type(array.base) is np.ndarray:
                array = array.base
            else:
                return False

    block_type = pd.core.internals.blocks.Block
    while todo:
        holder = todo.pop()
        if isinstance(holder, block_type):
            values = holder.values
            if type(values) is np.ndarray and values.dtype == object and not immutable_items(values):
                # Python objects change in place: `s[0].append(...)`
                if lists is None:
                    return None
                if _object_view(values) not in vouched:
                    if not (_lists_of_immutables(values, lists, kept) or _immutable_records(values, lists, kept)):
                        return None
                    # The shallow copy's block views the same items: read once.
                    vouched.add(_object_view(values))
            if not reference(values):
                return None
            shared = _pandas_compat.sharers(_pandas_compat.block_refs(holder))
        elif isinstance(holder, pd.MultiIndex):
            for level in _pandas_compat.multi_index_levels(holder):
                hold(level)
            hold(_pandas_compat.multi_index_codes(holder))  # a list indexes made by ``_view`` share
            shared = (
                _pandas_compat.sharers(_pandas_compat.index_refs(holder))
                if _pandas_compat.index_refs(holder) is not None
                else ()
            )
            _hold_cached_indexes(holder, hold, pd)
        elif isinstance(holder, pd.RangeIndex):
            continue
        elif type(holder) is FrozenList:
            if not all(reference(codes) for codes in holder):
                return None
            continue
        elif class_module(type(holder)) == _pandas_compat.INDEX_ENGINE_MODULE:
            if not reference(holder.values):
                return None
            continue
        elif isinstance(holder, pd.Index):
            values = _pandas_compat.index_data(holder)
            if type(values) is np.ndarray and values.dtype == object and not immutable_labels(values):
                return None  # labels that are Python objects change in place too
            if not reference(values):
                return None
            cache = _pandas_compat.index_cache(holder)
            handed = cache.get("array")
            if handed is not None and id(cache) not in caches:
                # ``Index.array`` keeps what it hands out in the cache: the
                # labels' own array, or (pandas 3.1) a read-only view of it.
                # The cache is pandas' reference; each hand-out to a caller
                # is recorded (`watch_array_handles`), and a caller still
                # holding one is a reference more. Indexes made by ``_view``
                # share the cache, so it is counted once.
                caches.add(id(cache))
                if not reference(handed, wrapper=True):
                    return None
            engine = cache.get("_engine")
            if engine is not None:
                # pandas' lookup table for the labels; indexes made from this
                # one by ``_view`` share it, so it is counted once, as a holder.
                hold(engine)
            shared = (
                _pandas_compat.sharers(_pandas_compat.index_refs(holder))
                if _pandas_compat.index_refs(holder) is not None
                else ()
            )
            _hold_cached_indexes(holder, hold, pd)
        else:
            return None
        if id(shared) in walked:
            continue
        walked.add(id(shared))
        for ref in shared:
            other = ref()
            if other is not None and not is_pin(other):  # the RAM tier's mark on a frozen block
                hold(other)
    return arrays, pandas_refs


def _object_view(values: Any) -> tuple:
    """Which items the object ndarray *values* shows: the array that owns
    the memory, by id, and where in it *values* starts and how it steps.
    A frame's block and its shallow copy's are two views of the same items;
    the caller holds *values*, so the owner's id stays its own."""
    import numpy as np

    owner = values
    while type(owner.base) is np.ndarray:
        owner = owner.base
    return id(owner), values.__array_interface__["data"][0], values.shape, values.strides


def _lists_of_immutables(values: Any, lists: list, kept: _KeptLists | None = None) -> bool:
    """Whether every item of the object array *values* is a list of
    immutable scalars of exact types no attribute can be set on, or pandas
    dates with none set (`_scalars_of_no_state`); each one is appended to
    *lists*. One in *kept* is taken as one.

    The items of all the lists are checked together, in one pass over them
    at C speed: a column of 300,000 one-item lists asked pandas' C type
    inference once per list, and a notebook statement that looked at such
    a frame spent seconds on it (`_KeptLists`)."""
    items = values.ravel(order="K").tolist()
    if not items or set(map(type, items)) != {list}:
        return False
    fresh = items
    if kept:
        known = kept.by_key.__contains__
        unknown = next(itertools.filterfalse(known, map(id, items)), None)
        fresh = [] if unknown is None else [item for item in items if not known(id(item))]
    if fresh and not _scalars_of_no_state(list(itertools.chain.from_iterable(fresh))):
        return False
    lists.extend(items)
    return True


class _KeptLists:
    """What `FrameDigests.store` keeps of the lists and blocks of records a
    frame's object blocks hold (`frame_borrows_its_data`), to tell at a
    lookup that none of them changed (`_lists_unchanged`).

    By key (``id`` of a list, `_Records.key` of a block): None for a list,
    the block itself (by a weak reference) for a block. For the lists,
    together and in one order: their ids, their lengths, every item they
    held, flat, and the pandas dates and missing values among those
    (`_stateful_of`). Kept flat so that a check is a few passes at C speed,
    not a Python call per list: per-list copies made storing a frame of
    300,000 one-item lists cost seconds, and checking them as much again.

    The lists themselves are not held, as a block of records is not: a
    reference of cash's to each would read, to the notebook's checks that
    count references, as another variable holding every list of the frame
    (each statement on a frame with a column of lists gave up finding
    which, and re-ran). The entry's shallow copy holds the arrays that
    hold them; and a list met later under a kept id is taken only when it
    holds the very items kept, which is all its digest reads."""

    __slots__ = ("by_key", "flat", "ids", "lengths", "records", "stateful")

    def __init__(self, noted: list) -> None:
        records = [items for items in noted if type(items) is _Records] if _Records in set(map(type, noted)) else []
        plain = [items for items in noted if type(items) is list] if records else noted
        lists = list(dict(zip(map(id, plain), plain)).values())
        self.ids = list(map(id, lists))
        by_key: dict[int, Any] = dict.fromkeys(self.ids)
        by_key.update((items.key, items) for items in records)
        self.by_key = by_key
        self.records = list({items.key: items for items in records}.values())
        self.lengths = list(map(len, lists))
        self.flat = tuple(itertools.chain.from_iterable(lists))
        self.stateful = _stateful_of(self.flat) if self.flat else []

    def __bool__(self) -> bool:
        return bool(self.by_key)

    def __contains__(self, key: object) -> bool:
        return key in self.by_key

    def get(self, key: int) -> Any:
        return self.by_key.get(key)


class _Records:
    """A block of records `_immutable_records` let through, as `FrameDigests`
    keeps it: by its id and a weak reference, so that no reference cash
    holds counts as someone's handle on the array."""

    __slots__ = ("array", "key")

    def __init__(self, values: Any) -> None:
        self.key = id(values)
        self.array = _weak.ref(values)


def _immutable_records(values: Any, lists: list, kept: _KeptLists | None = None) -> bool:
    """Whether every item of the object array *values* is a tuple of
    immutable scalars of exact types no attribute can be set on, or such a
    scalar itself: nothing but a write to the array, which copy-on-write
    and the reference counts guard, can change what it holds. The array is
    noted in *lists* (`_Records`), once; one in *kept* is taken as one
    without being read again. A pandas date in a tuple can take an
    attribute, which the key reads, so a block holding one is not let
    through.

    The array that owns the memory is the one read and noted: the shallow
    copy's block is a view of the frame's, which holds no other items."""
    import numpy as np

    while type(values.base) is np.ndarray:
        values = values.base
    if values.dtype != object:
        return False
    key = id(values)
    if any(type(noted) is _Records and noted.key == key for noted in lists):
        return True  # the same array, met through the shallow copy
    known = kept.get(key) if kept else None
    if type(known) is _Records and known.array() is values:
        lists.append(known)
        return True
    items = values.ravel(order="K").tolist()
    plain, _stateful = _plain_scalar_types()
    kinds = set(map(type, items))
    if not items or tuple not in kinds or not kinds <= plain | {tuple}:
        return False
    tuples = (
        items
        if kinds == {tuple}
        else list(itertools.compress(items, map(operator.is_, map(type, items), itertools.repeat(tuple))))
    )
    leaves = list(itertools.chain.from_iterable(tuples))
    del items, tuples
    kinds = set(map(type, leaves))
    if not kinds <= plain:
        return False
    zoned, zones = _plain_zones()
    if not kinds.isdisjoint(zoned):
        dates = itertools.compress(leaves, map(zoned.__contains__, map(type, leaves)))
        if not set(map(type, map(_TZINFO, dates))) <= zones:
            return False
    try:
        lists.append(_Records(values))
    except TypeError:  # no weak reference to it: read every time
        return False
    return True


def _scalars_of_no_state(items: list) -> bool:
    """Whether each of *items* is of an exact type that holds nothing but
    its value, or a pandas date or missing value with no attribute set on
    it: the key reads what is set (``t.tag = 1``), so a list of them is
    unchanged only while that is nothing (`_lists_unchanged`). A subclass
    of ``int`` or ``datetime`` holds its attributes too, and so does a
    time zone of the user's own (``tz.h = 5``): a date is trusted only with
    no zone or one of the standard library's (`_plain_zones`)."""
    plain, stateful = _plain_scalar_types()
    kinds = set(map(type, items))
    if not kinds <= plain | stateful:
        return False
    zoned, zones = _plain_zones()
    if not kinds.isdisjoint(zoned):
        dates = itertools.compress(items, map(zoned.__contains__, map(type, items)))
        if not set(map(type, map(_TZINFO, dates))) <= zones:
            return False
    return kinds.isdisjoint(stateful) or not any(map(_OWN_STATE, _stateful_of(items)))


_TZINFO = operator.attrgetter("tzinfo")


@functools.cache
def _plain_zones() -> tuple[frozenset[type], frozenset[type]]:
    """The scalar types that carry a time zone, and the types of zone that
    hold nothing a later write can change: none, ``datetime.timezone`` and
    ``zoneinfo.ZoneInfo``."""
    import datetime
    import zoneinfo

    import pandas as pd

    return (
        frozenset((datetime.datetime, datetime.time, pd.Timestamp)),
        frozenset((type(None), datetime.timezone, zoneinfo.ZoneInfo)),
    )


def _stateful_of(items: list) -> list:
    """The pandas dates and missing values of *items*, which can carry
    attributes (`_plain_scalar_types`)."""
    _, stateful = _plain_scalar_types()
    return list(itertools.compress(items, map(stateful.__contains__, map(type, items))))


#: What is set on an object: None when nothing is. ``object.__getstate__``
#: reads it without making the dict reading ``__dict__`` makes.
_OWN_STATE = object.__getstate__


@functools.cache
def _plain_scalar_types() -> tuple[frozenset[type], frozenset[type]]:
    """The exact scalar types no attribute can be set on, and the pandas
    ones that take attributes (dates, ``NaT``, ``NA``)."""
    import datetime
    import decimal

    import numpy as np
    import pandas as pd

    plain = {int, float, complex, bool, str, bytes, type(None), decimal.Decimal}
    plain |= {datetime.datetime, datetime.date, datetime.time, datetime.timedelta}
    numpy_kinds = (np.number, np.bool_, np.datetime64, np.timedelta64, np.str_, np.bytes_)
    plain |= {kind for kind in np.sctypeDict.values() if issubclass(kind, numpy_kinds)}
    stateful = {pd.Timestamp, pd.Timedelta, type(pd.NaT), type(pd.NA)}
    return frozenset(plain), frozenset(stateful)


def _hold_cached_indexes(index: Any, hold: Callable, pd: Any) -> None:
    """Indexes pandas keeps in *index*'s cache (a MultiIndex's ``levels``)
    hold its arrays too."""
    for cached in _pandas_compat.index_cache(index).values():
        for item in cached if isinstance(cached, (list, tuple)) else (cached,):
            if isinstance(item, pd.Index):
                hold(item)


def _is_arrow_string(arrow_type: Any) -> bool:
    import pyarrow as pa

    kinds = (pa.types.is_string, pa.types.is_large_string, getattr(pa.types, "is_string_view", None))
    return any(kind is not None and kind(arrow_type) for kind in kinds)


def _refs_beyond(arrays: list, pandas_refs: dict[int, int]) -> list[int]:
    """``sys.getrefcount`` of each of *arrays* less the references pandas
    holds; `_refcount_baseline` for an array nothing else references."""
    return [sys.getrefcount(array) - pandas_refs[id(array)] for array in arrays]


def _refcount_baseline() -> int:
    """What `_refs_beyond` reads for an array only its list holds.

    Measured rather than written down: what ``sys.getrefcount`` counts
    besides the holders varies across Python versions (3.14 counts one
    fewer), and a baseline one too high lets a caller's array through
    as the frame's own -- the stale answer this check exists to stop.
    """
    global _REFCOUNT_BASELINE
    baseline = _REFCOUNT_BASELINE
    if baseline is None:
        import numpy as np

        probe = [np.empty(1)]
        baseline = _REFCOUNT_BASELINE = _refs_beyond(probe, {id(probe[0]): 0})[0]
    return baseline


#: See ``_refcount_baseline``.
_REFCOUNT_BASELINE: int | None = None


#: ``id -> (weak reference, exposure number)`` for every array a handle
#: has reached since the frame memo started (`watch_array_handles`), with
#: the number of the latest handle that reached it.
_EXPOSED: dict[int, tuple[Any, int]] = {}
_NOT_EXPOSED = (None, 0)
#: How many handles have been recorded (`exposure_mark`).
_EXPOSURES = [0]


def exposure_mark() -> int:
    """The number of the latest handle recorded: a frame hashed after it is
    unaffected by every handle up to it, if no handle is still alive."""
    return _EXPOSURES[0]


def watch_array_handles() -> None:
    """Record each handle pandas gives out to the memory it keeps, through
    which that memory can be written. Done once, when the frame memo first
    stores a frame: until then nothing relies on a frame staying unwritten.

    ``.array`` (of a Series or an Index), ``pd.array(s, copy=False)`` and a
    date index's ``asi8`` are the public handles to a numpy-backed array
    pandas keeps: ``s.array[0] = 100.0`` writes into the block while its
    identity stays, so the memo's content hash would no longer describe the
    frame. So does ``pd.Index(df["a"]).array[0] = 100.0``, since the index
    shares the column's memory. The handle is usually gone by the next
    call, so the only trace is the one left here. pandas calls ``.array``
    itself only in ``to_numpy()`` of an extension array (text held as
    Python strings), which can hand out that array's own memory, so that
    is recorded too; cash reads such text past it (`library_parts`). An
    index keeps what ``.array`` gave in its cache, a reference
    `frame_borrows_its_data` counts as pandas'. pandas reads ``asi8``
    (``resample``, ``rolling``), so that one is recorded only when code
    outside pandas asks for it.

    The read-only views ``.values``, ``to_numpy()`` and ``np.asarray`` give
    of a numpy-backed column or index are handles too: numpy lets
    ``arr.flags.writeable = True`` make one writable again (the block under
    it is), which is the usual answer to pandas' "assignment destination is
    read-only". pandas reads these itself all the time, so they are recorded
    only when code outside pandas and cash asks. A writable array one of
    them returns is recorded as well: it is a copy, which no frame keeps,
    or the array pandas keeps itself (``np.asarray`` of a numeric index
    under pandas 3.1; strings held as Python objects, which ``.values``
    hands out as they are).

    A categorical column is reached the same ways: ``.values`` and
    ``.array`` hand out the categorical pandas keeps, ``Categorical.codes``
    and ``CategoricalIndex.codes`` a read-only view of its codes, and
    ``pd.Categorical(s, copy=False)`` a new categorical over them
    (`_watch_categorical_constructor`).

    A recorded handle that is dropped leaves its write, if any, in the
    frame; it costs the frame one fresh hash (*since* in
    `frame_borrows_its_data`), not the memo for good. One still alive keeps
    a reference that `frame_borrows_its_data` counts.
    """
    global _WATCHING
    if _WATCHING:
        return
    import pandas as pd

    whose = {"every": False, "outside": True, "view": _READ_ONLY_VIEW}
    codes_watched = 0
    for owner, name, reads in _pandas_compat.HANDLE_ACCESSORS:
        cls = _pandas_compat.owner_class(pd, owner)
        outside_only = whose[reads]
        original = class_dict(cls).get(name)
        if type(original) is types.FunctionType:  # a method: wrapped as it is
            setattr(cls, name, _noting(original, outside_only))
            continue
        if isinstance(original, property) and original.fget is not None:
            getter = original.fget
        elif hasattr(original, "__get__"):  # Index.array: a cached property
            getter = functools.partial(_get_through, original)
        else:
            continue
        setattr(cls, name, property(_noting(getter, outside_only), doc=original.__doc__))
        if name == "codes":
            codes_watched += 1
    _watch_callback_handouts()
    original_array = pd.array
    noting_array = _noting(original_array, False)

    @functools.wraps(original_array)
    def array(*args: Any, **kwargs: Any) -> Any:
        copy = kwargs.get("copy", args[2] if len(args) > 2 else True)
        return (original_array if copy else noting_array)(*args, **kwargs)

    pd.array = array
    # A categorical is vouched for only once each handle to its codes is
    # recorded (`_frame_memory`): a pandas whose ``codes`` or constructor
    # is not what is wrapped here gets its categoricals read every time.
    _CATEGORICALS_WATCHED[0] = _watch_categorical_constructor(pd) and codes_watched == 2
    _WATCHING = True


def _watch_categorical_constructor(pd: Any) -> bool:
    """Record a categorical built with ``copy=False``: over a column's
    categorical (``pd.Categorical(df["c"], copy=False)``) it shares the
    column's codes, and a write to it (``cat[0] = "b"``) lands in the
    frame, through no accessor `watch_array_handles` records."""
    categorical = pd.Categorical
    original = categorical.__dict__.get("__init__")
    if type(original) is not types.FunctionType:
        return False
    try:
        # Where ``copy`` sits among the positional arguments after ``self``
        # (pandas 2 has ``fastpath`` before it).
        at = list(inspect.signature(original).parameters).index("copy") - 1
    except ValueError:
        return False

    @functools.wraps(original)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        if kwargs.get("copy", args[at] if len(args) > at else True):
            return
        if sys._getframe(1).f_globals.get("__name__", "").startswith(("pandas.", "cash.")):
            return  # pandas' own, which it hands out only through what is recorded
        try:
            _note_exposed(self)
        except Exception:  # noqa: BLE001 - fails closed: recording must never break the user's call
            _EXPOSED[-1] = (None, sys.maxsize)

    categorical.__init__ = __init__
    return True


_WATCHING = False
#: Whether every handle to a categorical's codes is recorded
#: (`watch_array_handles`), so that `_frame_memory` may vouch for one.
_CATEGORICALS_WATCHED = [False]


def _categoricals_watched() -> bool:
    """Are the handles to a categorical's codes recorded? Starts recording
    them on the first categorical met, so that whether a frame holding one
    is checked (`frame_memoable`) does not change once the memo stores a
    frame: that decides how a key walk keys an object holding it."""
    if not _WATCHING:
        watch_array_handles()
    return _CATEGORICALS_WATCHED[0]


#: Set while a pandas method that hands its data to the user's callable
#: runs (`_watch_callback_handouts`): a read-only view pandas takes there
#: itself can end up in the user's hands, so `_noting` records it too.
_HANDING_OUT: contextvars.ContextVar[bool] = contextvars.ContextVar("cash_pandas_handing_out", default=False)

#: The digests the notebook took of the arguments of the call a statement is
#: (`cash.handed_digests`), while that call's key is built.
HANDED_DIGESTS: contextvars.ContextVar[Any] = contextvars.ContextVar("cash_handed_digests", default=None)

#: The `CallPolarsDigests` of the call whose key is built, or whose
#: arguments are checked after its body, on this context.
CALL_POLARS: contextvars.ContextVar[Any] = contextvars.ContextVar("cash_call_polars", default=None)

#: ``{id(argument): (argument, kind, part)}`` for the call whose key is being
#: built (set by the decorator around its key build): what each list or
#: tuple argument was keyed by, so the check after the body compares against
#: the content the key holds, not the content when the body began. *kind* is
#: KIND_PLAIN_KEY with the digest marker, or KIND_WALKED with the token, which
#: is there only when no arm came between the walk and the tag.
KEYED_PARTS: contextvars.ContextVar[dict | None] = contextvars.ContextVar("cash_keyed_parts", default=None)


class ContentKeyed:
    """Which arguments of a call the key holds by their whole content (set
    by the decorator around its key build, in `CONTENT_KEYED`): a content
    digest of their own, or their content walked into the payload with no
    hook standing in for anything in it. A hit's key match then says such
    an argument holds what it held when the entry was stored, which is what
    an entry stored with the state a call left it in needs
    (`CallRunner.arguments_before`). An argument keyed by ``__cash_key__``,
    a registered hasher, a lineage tag, a frozen result's digest or code's
    stand-in is not one: its key part is not what it holds."""

    __slots__ = ("armed", "digested", "hooked", "indexes", "parts", "tagged", "walked")

    def __init__(self) -> None:
        #: Set while the key hashes the call's arguments, and only then:
        #: a value hashed for another part of the key is not noted.
        self.armed = False
        #: ``{id(argument): argument}`` keyed by a content digest of its own.
        self.digested: dict[int, Any] = {}
        #: ``{id(argument): that digest}``, for the snapshot a miss takes
        #: before its body (`ArgHasher.argument_digest`).
        self.parts: dict[int, Any] = {}
        #: ``{id(index): (index, digest)}`` of the pandas indexes the payload
        #: walk read (`canonical_form.WALKED_INDEXES`), for the same snapshot.
        self.indexes: dict[int, tuple] = {}
        #: ``{id(argument): argument}`` walked into the payload as it is.
        self.walked: dict[int, Any] = {}
        #: The walk keyed something by a hook (`ArgHasher._nested_hasher`):
        #: a walked argument may hold it, so none counts.
        self.hooked = False
        #: ``{id(argument): argument}`` keyed by the notebook statement's
        #: lineage tag (`ArgHasher.key_part`, step 7 or 10): a frozen
        #: result, or one whose content cannot be keyed. The tag says which
        #: statements made the value, so a key match says it holds what it
        #: held when the entry was stored, as for `covers`. But the tag does
        #: not move while the call runs, so the check after the body hashes
        #: the arguments by their content (`content_only`).
        self.tagged: dict[int, Any] = {}

    def covers(self, value: Any) -> bool:
        """Is *value* one of the call's arguments, keyed by all it holds?"""
        if self.digested.get(id(value)) is value:
            return True
        return not self.hooked and self.walked.get(id(value)) is value

    def holds(self, value: Any) -> bool:
        """Does a key match say *value* is in the state the entry was stored
        from: keyed by all it holds (`covers`), or by its statement tag?"""
        return self.covers(value) or self.tagged.get(id(value)) is value


#: The `ContentKeyed` of the call whose key is being built, or None.
CONTENT_KEYED: contextvars.ContextVar[ContentKeyed | None] = contextvars.ContextVar("cash_content_keyed", default=None)


#: How an argument's key part stands for it (`ArgHasher.key_part`).
_NOT_CONTENT, _DIGESTED, _WALKED, _TAGGED = 0, 1, 2, 3

#: Set while the arguments are hashed for the in-place-change check of a
#: call one of whose arguments the key holds by its statement tag
#: (`content_only`): no tag stands for a value's content then.
_CONTENT_ONLY: contextvars.ContextVar[bool] = contextvars.ContextVar("cash_content_only", default=False)

#: Set while the arguments are hashed again because their content could
#: not be keyed (`ArgHasher.hash_payload`): an argument a notebook
#: statement tagged then stands by its tag instead of its walked content.
_TAG_STANDS_IN: contextvars.ContextVar[bool] = contextvars.ContextVar("cash_tag_stands_in", default=False)

#: What the payload walk raises on an argument it cannot key by content.
_UNWALKABLE = (TypeError, pickle.PicklingError, AttributeError, OverflowError)


@contextlib.contextmanager
def content_only(active: bool = True):
    """Hash arguments by what they hold, not by a notebook statement's
    lineage tag, while *active*. The tag stays put while a cached call runs,
    so a body that sets ``s.mean_`` hashes ``s`` alike before and after it
    by the tag; by its content, the change shows (`ContentKeyed.tagged`)."""
    if not active:
        yield
        return
    token = _CONTENT_ONLY.set(True)
    try:
        yield
    finally:
        _CONTENT_ONLY.reset(token)


#: ``{id(value): (value, digest)}`` of the content digests read while a
#: `quiet_digests` window is open, or None outside one.
_QUIET_DIGESTS: contextvars.ContextVar[dict | None] = contextvars.ContextVar("cash_quiet_digests", default=None)


@contextlib.contextmanager
def quiet_digests():
    """Read each frame, array or table once while cash alone runs.

    Opened around steps of one call that hash the same arguments more than
    once with no user code between them: after the body, the arguments
    with the attributes it bound put back (`attribute_replay`) and then as
    the body left them (`PurityChecks.check_argument_mutation`). Nothing
    writes into an array between those hashes, so the second reads the
    digest the first took instead of every byte again: an estimator
    holding 7,500 small arrays paid for each of them twice. Each value is
    held while the window is open, so no other object takes its id. Never
    open across a body or any other user code: an array the body writes
    into must be read again."""
    if _QUIET_DIGESTS.get() is not None:
        yield
        return
    token = _QUIET_DIGESTS.set({})
    try:
        yield
    finally:
        _QUIET_DIGESTS.reset(token)


def _hooked(stand_in: Any) -> Any:
    """*stand_in*, a hook's answer for a value inside an argument, noted in
    `CONTENT_KEYED`: no walked argument of this call counts as keyed by its
    content."""
    content = CONTENT_KEYED.get()
    if content is not None and content.armed:
        content.hooked = True
    return stand_in


class WatchedSince:
    """A plain list's identity snapshot in `KEYED_PARTS` while the watchers
    track it: the arm it had before its key's walk (*gen*). The check before
    the body takes the snapshot, which stands for the content the key holds
    when the arm is still that one and the watchers still give the key's
    digest -- no write since, by any thread or any code -- and a hit, which
    runs no check, takes none."""

    __slots__ = ("gen",)

    def __init__(self, gen: int) -> None:
        self.gen = gen


#: A tuple of these alone has nothing a call could change (`identity_snapshot`).
_PRIM_SET = frozenset(IMMUTABLE_PRIMS)


def _may_hold_a_list(value: tuple) -> bool:
    """Can *value* hold a list, at any depth below tuples (what an identity
    snapshot of it compares, `_plain_data.identity_snapshot`)? Not when the
    collector stopped tracking it: CPython untracks a tuple once it holds
    only objects it does not track, and it always tracks a list. Asked of
    every key build, hits included, so a tuple of a million numbers is not
    read item by item each time (25 ms) once a collection has seen it."""
    return gc.is_tracked(value) and not _PRIM_SET.issuperset(map(type, value))


def _with_copies(form: tuple, rows: dict[int, tuple[list, list]]) -> tuple:
    """*form* with each list of *rows* (``id -> (list, copy)``) replaced by
    its copy."""
    parts, kwarg_parts = form
    return (
        tuple(rows[id(p)][1] if id(p) in rows else p for p in parts),
        {k: rows[id(p)][1] if id(p) in rows else p for k, p in kwarg_parts.items()},
    )


#: A polars argument at least this big (`estimated_size`) is remembered by
#: `CallPolarsDigests`; a smaller one is read again.
_CALL_POLARS_MIN_BYTES = 1 << 20


class CallPolarsDigests:
    """The digests a call's key took of its big polars arguments, for the
    in-place-change check after its body while each one's
    `polars_signature` holds.

    The check read every argument again after the body: ``clean(raw)``
    hashed the 4.2M-row ``raw`` twice per miss, 0.7 s each. A ``clone()``
    of each is held from the moment it is hashed, so that any write through
    polars gives the argument new buffers at new addresses, and its
    signature is taken once the call is known to be a miss (`sign`): a hit
    pays the clone alone. A write past polars, into a numpy array a frame
    was built over without a copy, is not seen -- as within a notebook
    statement, whose checks around a call reuse its digest the same way
    (``ArgFingerprints``).
    """

    __slots__ = ("_entries", "_signed")

    def __init__(self) -> None:
        #: ``id -> [value, clone, digest, signature]``.
        self._entries: dict[int, list] = {}
        self._signed = False

    def digest(self, value: Any) -> str | None:
        """`builtin_hash` of the polars *value*, from the key's read of it
        while nothing can have changed it."""
        entry = self._entries.get(id(value))
        if entry is not None and entry[0] is value:
            if not self._signed:
                return entry[2]
            signature = entry[3]
            if signature is not None and polars_signature(value) == signature:
                return entry[2]
        digest = builtin_hash(value)
        if digest is not None and not self._signed and _big_polars(value):
            try:
                held = value.clone()
            except Exception:  # noqa: BLE001 - fails closed: polars refused: read again after the body
                return digest
            self._entries[id(value)] = [value, held, digest, None]
        return digest

    def sign(self) -> None:
        """The call is a miss and its body is next: what each argument
        remembered is vouched for from here on by its signature."""
        self._signed = True
        for entry in self._entries.values():
            entry[3] = polars_signature(entry[0])


@contextlib.contextmanager
def call_polars(digests: CallPolarsDigests | None):
    """*digests* in `CALL_POLARS` while it lasts."""
    token = CALL_POLARS.set(digests)
    try:
        yield
    finally:
        CALL_POLARS.reset(token)


def _big_polars(value: Any) -> bool:
    try:
        return value.estimated_size() >= _CALL_POLARS_MIN_BYTES
    except Exception:  # noqa: BLE001 - fails closed: a LazyFrame, or polars refused
        return False


def _watch_callback_handouts() -> None:
    """Record the memory pandas hands to a user's callable.

    ``df.apply(f, raw=True)`` gives ``f`` read-only views of the frame's
    columns that pandas took itself, so `_noting` skipped them as pandas'
    own reads; ``col.flags.writeable = True`` then wrote into the frame
    under the memo. ``df.pipe(pd.DataFrame.to_numpy)`` and a groupby's
    ``apply`` / ``agg`` / ``transform`` can hand one out the same way: while
    they run, `_HANDING_OUT` makes `_noting` record those views as well.

    ``rolling(...).apply(f, raw=True)`` and ``expanding()`` give ``f``
    WRITABLE windows straight into the column, through no accessor: the
    object's whole memory is recorded before it runs, as is a raw
    ``df.apply``'s. Either costs the frame one fresh hash on its next
    call, not the memo for good; nothing changes for code that does not
    call these.
    """
    import pandas as pd

    for owner, name, raw_at in _pandas_compat.CALLBACK_METHODS:
        try:
            cls = _pandas_compat.owner_class(pd, owner)
        except ImportError:  # pragma: no cover - a pandas without rolling windows
            continue
        original = class_dict(cls).get(name)
        if type(original) is types.FunctionType:
            setattr(cls, name, _handing_out(original, raw_at))


def _handing_out(method: Callable, raw_at: int | None) -> Callable:
    """*method* run under `_HANDING_OUT`; with *raw_at* (where ``raw``
    sits among the positional arguments after ``self``), only when ``raw``
    is true, and then the object's memory is recorded first."""

    @functools.wraps(method)
    def handing_out(self: Any, *args: Any, **kwargs: Any) -> Any:
        if raw_at is not None:
            raw = kwargs.get("raw", args[raw_at] if len(args) > raw_at else False)
            if not raw:
                return method(self, *args, **kwargs)
            try:
                for obj in (self, getattr(self, "obj", None), getattr(self, "_selected_obj", None)):
                    _note_frame_memory(obj)
            except Exception:  # noqa: BLE001 - fails closed: recording must never break the user's call
                _EXPOSED[-1] = (None, sys.maxsize)
        if _HANDING_OUT.get():
            return method(self, *args, **kwargs)
        token = _HANDING_OUT.set(True)
        try:
            return method(self, *args, **kwargs)
        finally:
            _HANDING_OUT.reset(token)

    return handing_out


def _note_frame_memory(obj: Any) -> None:
    """Record every block array of a pandas *obj* (`_note_exposed`)."""
    mgr = _pandas_compat.manager_or_none(obj)
    if mgr is None or not is_cow_pandas(obj):
        return
    for block in mgr.blocks:
        _note_exposed(block.values)


def _get_through(descriptor: Any, instance: Any) -> Any:
    return descriptor.__get__(instance, type(instance))


#: `_noting`'s *outside_only* for a read-only view (`watch_array_handles`).
_READ_ONLY_VIEW = "read-only view"


def _noting(accessor: Callable, outside_only: bool | str) -> Callable:
    @functools.wraps(accessor)
    def noting(*args: Any, **kwargs: Any) -> Any:
        handle = accessor(*args, **kwargs)
        if outside_only:
            caller = sys._getframe(1).f_globals.get("__name__", "")
            if caller.startswith("pandas.") and not _HANDING_OUT.get():
                return handle
            if outside_only is _READ_ONLY_VIEW:
                flags = getattr(handle, "flags", None)
                if caller.startswith("cash."):
                    return handle  # cash's own read
                if flags is None and not _handed_out_as_kept(handle):
                    return handle  # an extension array the memo never vouches for
                # A writable ndarray is a copy, which shares nothing with a
                # frame and is recorded for nothing, or the very array pandas
                # keeps: ``np.asarray(df.index)`` of a numeric index (pandas
                # 3.1), which a write through it changes under the memo.
        try:
            _note_exposed(handle)
        except Exception:  # noqa: BLE001 - fails closed: recording must never break the user's read
            _EXPOSED[-1] = (None, sys.maxsize)  # unknown: treat every memoised frame as written
        return handle

    return noting


def _handed_out_as_kept(handle: Any) -> bool:
    """Is *handle* an extension array the memo vouches for that ``.values``
    hands out as the very array pandas keeps, writable: strings held as
    Python objects (`_held_string_array`), or a categorical
    (``s.values[0] = "b"`` writes the column's codes)?"""
    return _held_string_array(handle) or _is_categorical(handle)


def _is_categorical(handle: Any) -> bool:
    t = type(handle)
    return t.__name__ == "Categorical" and from_family(t, "pandas")


def _held_string_array(handle: Any) -> bool:
    """Is *handle* pandas' array of strings held as Python objects? A
    column's or an index's ``.values`` hands out that very array, writable
    (``s.values[0] = "x"`` writes into the frame), not a read-only view."""
    t = type(handle)
    return t.__name__ == "StringArray" and from_family(t, "pandas")


def _note_exposed(handle: Any) -> None:
    """Record the arrays a writable *handle* reaches (`_memory_of`)."""
    _EXPOSURES[0] += 1
    number = _EXPOSURES[0]
    for part in _memory_of(handle):
        key = id(part)
        known = _EXPOSED.get(key)
        if known is not None:
            _EXPOSED[key] = (known[0], number)
            continue
        try:
            _EXPOSED[key] = (_weak.ref(part, lambda _ref, key=key: _EXPOSED.pop(key, None)), number)
        except TypeError:
            _EXPOSED[key] = (part, number)


def _memory_of(value: Any) -> list:
    """*value*, the array inside an extension array, and every array those
    are views of: whatever a write through *value* can land in."""
    found = [value]
    inner = _pandas_compat.inner_ndarray(value, None)
    if inner is not None:
        found.append(inner)
    views = []
    for part in found:
        base = getattr(part, "base", None)
        while base is not None and len(views) < 64:
            views.append(base)
            base = getattr(base, "base", None)
    return found + views


#: Types whose code must not participate in any cache key. Process-wide,
#: not per-instance: a marker is a property of the type, and a user who
#: marks it once should not have to repeat it per Cash instance.
#:
#: Holds STRONG references deliberately, so a registered class can never
#: be garbage collected. Considered and rejected a WeakSet: opaque types
#: are registered by hand, at import time, in the tens at most for any
#: real user -- not generated in volume -- so the leak this trades away
#: has no realistic scale to bite at. A WeakSet would also silently
#: un-register a type the moment nothing else references it, which is
#: the opposite of "mark it once and forget about it."
OPAQUE_TYPES: set = set()


def mark_opaque(*types_: type) -> None:
    """Exclude *types_* from code-surface hashing: what ``cash.opaque`` records."""
    OPAQUE_TYPES.update(types_)


def is_opaque(obj: Any) -> bool:
    """True when *obj* -- a class, or an instance of one -- must not have
    its code hashed into a cache key.

    The type itself must be in ``OPAQUE_TYPES`` (``cash.opaque``); a
    subclass of an opaque class is not covered. It may carry its own
    freshly-written methods the user actively edits, and inheriting the
    mark would silently exempt that code from ever invalidating the cache.
    A subclass that wants the same treatment is marked itself (pinned by
    ``test_a_subclass_of_an_opaque_class_does_not_inherit_opacity``).

    Never raises: a metaclass that defines
    ``__eq__`` without ``__hash__`` makes the CLASS ITSELF unhashable
    (Python's data-model default, not just its instances), so
    ``target in OPAQUE_TYPES`` can raise ``TypeError`` on a real,
    if unusual, class shape. An opacity check must not be the thing
    that breaks an otherwise-cacheable call.
    """
    try:
        if instance_of(obj, functools.partial):
            # A partial is the function it wraps plus arguments, both of
            # which are keyed. Declaring `functools.partial` opaque would
            # silence EVERY partial in the process, including ones over code
            # the user then edits.
            return False
        target = obj if isinstance(obj, type) else type(obj)
        return target in OPAQUE_TYPES
    except Exception as e:  # noqa: BLE001 - fails closed: opacity check must never break a call
        logger.debug("[CORE] opacity check failed for %r: %s", obj, e)
        return False


def _rough_size(labelled: tuple[str, Any]) -> int:
    """How big an argument looks, to pick the one a key's time is charged
    to. Never raises: a scipy sparse matrix defines ``__len__`` only to
    raise, and that TypeError, out of a description, made every sparse
    argument unhashable."""
    value = labelled[1]
    try:
        return len(value)
    except Exception:  # noqa: BLE001 - fails closed: no length: its size will do
        try:
            return sys.getsizeof(value)
        except Exception:  # noqa: BLE001 - fails closed: a size is only a guess; none will do
            return 0


def _raise_panic_as_unhashable(exc: BaseException) -> None:
    """Raise a native library's panic as the TypeError of an unhashable value
    (see `ArgHasher.hash_payload`); return for anything else."""
    if is_native_panic(exc):
        raise TypeError(f"hashing an argument panicked inside a native library: {exc}") from exc


#: `ArgHasher.normalize_call_args` without a signature: the name's own.
_BY_NAME: Any = object()


class _CostliestArg:
    """The argument of one payload that took longest to hash: its label,
    seconds, type name, the cached function that produced it, and whether
    it is a pandas frame without copy-on-write (`ARG_COST`)."""

    def __init__(self, frozen: FrozenResults) -> None:
        self._frozen = frozen
        self.costliest: tuple | None = None

    def timed(self, label: str, value: Any, hash_one: Callable[[Any], Any]) -> Any:
        """``hash_one(value)``, timed and kept when it is the costliest yet."""
        t0 = _perf_counter()
        digest = hash_one(value)
        seconds = _perf_counter() - t0
        if self.costliest is None or seconds > self.costliest[1]:
            producer = own_tag(value, "_cash_lineage_producer")
            if producer is None and self._frozen.arrays and id(value) in self._frozen.arrays:
                producer = self._frozen.arrays[id(value)][1]
            if producer is None and self._frozen.containers and id(value) in self._frozen.containers:
                producer = self._frozen.containers[id(value)][1]
            old_pandas = (
                class_name(type(value)) in ("DataFrame", "Series")
                and from_family(type(value), "pandas")
                and not is_cow_pandas(value)
                # Not a pandas the start-up check switched the memo off for:
                # that one is told once, and pandas 3 is no fix for it.
                and not (_pandas_compat.frame_memo_state() or (False, ""))[1]
            )
            self.costliest = (label, seconds, class_name(type(value)), producer, old_pandas)
        return digest

    def charge_payload(self, raw: list[tuple[str, Any]], seconds: float) -> None:
        """Charge the payload walk's *seconds* to the largest of the *raw*
        arguments (those that went into the payload as they are)."""
        if self.costliest is None or seconds > self.costliest[1]:
            label, value = max(raw, key=_rough_size)
            producer = own_tag(value, "_cash_lineage_producer")
            if producer is None and self._frozen.containers and id(value) in self._frozen.containers:
                producer = self._frozen.containers[id(value)][1]
            self.costliest = (label, seconds, class_name(type(value)), producer, False)


class FrameDigests:
    """The pandas copy-on-write memo: ``id(frame) -> (weakref, shallow copy,
    signature, content hash, exposure mark)``.

    One per process (`FRAME_DIGESTS`), shared by the decorator's argument
    hash and the notebook's value hash (`cow_frame_digest`): a frame a
    notebook loop hands to a cached function on every iteration is read
    once, not once per call and once more per check around it. The digest
    is `builtin_hash`'s, a function of the content alone, so whoever
    computed it, it holds while `lookup` finds the frame unchanged.
    """

    def __init__(self, maxsize: int) -> None:
        self._entries: LruMemo[int, tuple] = LruMemo(maxsize)
        #: ``column memory key -> ids`` of the frames, latest first, whose
        #: entries keep the bytes that column folds into a digest
        #: (`ColumnPieces`): a loop's frames share the column with the frame
        #: they were made from, and outlive one another. Ids whose entry is
        #: gone are skipped, and dropped once there are many.
        self._columns: dict[tuple, tuple[int, ...]] = {}
        #: The size of ``_columns`` from which its dead ids are dropped
        #: next (`_prune_columns`).
        self._prune_at = _COLUMNS_PER_FRAME * maxsize
        #: ``(id, entry)`` of the last frame `lookup` found changed, for the
        #: `hash_frame` that follows to take the pieces of the columns whose
        #: memory it kept (`_memory_kept`); taken, or replaced, at once.
        self._changed: tuple[int, tuple] | None = None

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._columns.clear()
        self._prune_at = _COLUMNS_PER_FRAME * self._entries.maxsize
        self._changed = None

    def _prune_columns(self) -> None:
        """Drop from ``_columns`` the ids of frames whose entries are gone,
        once it has grown to ``_prune_at``; then not again before it has
        doubled. The walk reads the whole table, so it must not run on
        every store: the columns of frames that are alive stay, and while
        they were more than a fixed limit -- one frame of 20,000 columns,
        or 300 of 60 -- every new frame hashed walked all of them again,
        44 ms for a one-row frame that takes 1."""
        columns = self._columns
        if len(columns) < self._prune_at:
            return
        live = self._entries
        for column, owners in list(columns.items()):
            kept = tuple(owner for owner in owners if owner in live)
            if kept:
                columns[column] = kept
            else:
                del columns[column]
        self._prune_at = max(_COLUMNS_PER_FRAME * live.maxsize, 2 * len(columns))

    def forget_moved_lists(self, obj: Any) -> None:
        """Drop *obj*'s entry when its shallow copy holds a block of lists
        that *obj* no longer holds: one written or reordered in place since
        it was hashed (``df.sort_values(..., inplace=True)``). The new block
        holds the same lists, and the copy's old one holds each of them once
        more: a reference of cash's that reads, to a count of who holds a
        list (the notebook's share check), as another holder of every list
        of the frame. Such a column's memory is gone from *obj*, so none of
        its digest is reused anyway; the other columns are read again at
        the next hash."""
        changed = self._changed
        entries = [self._entries.peek(id(obj))]
        if changed is not None and changed[0] == id(obj):
            entries.append(changed[1])
        for entry in entries:
            if entry is None or entry[0]() is not obj or not entry[6] or not entry[6].ids:
                continue
            try:
                moved = not object_blocks(entry[1]) <= object_blocks(obj)
            except Exception:  # noqa: BLE001 - fails closed: a pandas internals change: the memo is only a speedup
                moved = True
            if moved:
                self.forget(obj)
                return

    def forget(self, obj: Any) -> None:
        """Drop *obj*'s entry, and with it the shallow copy that holds its
        blocks: while it is held, pandas copies a block before writing it,
        which a write the caller makes without cash does not
        (`rewrite_in_place.before_call`)."""
        self._entries.pop(id(obj), None)
        if self._changed is not None and self._changed[0] == id(obj):
            self._changed = None

    def hash_frame(self, obj: Any) -> str | None:
        """`builtin_hash` of *obj*, a pandas frame under copy-on-write, kept
        for it (`store`).

        A column whose memory a frame in the memo holds, and that frame is
        still unchanged (`lookup`), adds the bytes it added to that frame's
        digest without being read: ``h = matches.assign(p=...)`` reads only
        ``p`` when ``matches`` was hashed. The digest is the one a full read
        gives. A frame the memo cannot vouch for is read in full.
        """
        since = exposure_mark()
        changed, self._changed = self._changed, None
        pieces = _FramePieces(self, changed if changed is not None and changed[0] == id(obj) else None)
        del changed
        previous = column_pieces(pieces)
        try:
            digest = builtin_hash(obj)
        finally:
            column_pieces(previous)
            pieces.forget_changed()  # its copy's references are not the frame's own
        if digest is not None:
            self.store(obj, digest, since, pieces.noted)
        return digest

    def column_piece(
        self, key: tuple, checked: dict[int, bool], changed: tuple[int, tuple] | None = None
    ) -> bytes | None:
        """The bytes the column of memory *key* folds into a digest, from a
        frame in the memo that is unchanged now, or from *changed*, the
        entry `lookup` dropped for the frame being hashed, when the memory
        it read that column from is unchanged (`_memory_kept`); *checked*
        keeps which frames were looked at during one hash."""
        for owner in self._columns.get(key, ()):
            entry = self._entries.peek(owner)
            if entry is None:
                if changed is None or changed[0] != owner:
                    continue
                entry = changed[1]
            valid = checked.get(owner)
            if valid is None:
                frame = entry[0]()
                valid = checked[owner] = frame is not None and (
                    self.lookup(frame) is not None or _memory_kept(frame, entry)
                )
            if valid:
                piece = entry[5].get(key)
                if piece is not None:
                    return piece
        return None

    def lookup(self, obj: Any) -> str | None:
        """The content hash recorded for *obj*, if *obj* has not changed since."""
        entries = self._entries
        entry = entries.get(id(obj))
        if entry is None:
            return None
        wref, held, signature, content_hash, since, _pieces, kept = entry
        self._changed = None
        lists: list = []
        if frame_borrows_its_data(obj, held, since, lists if kept else None, kept):
            entries.pop(id(obj), None)
            return None
        try:
            if wref() is obj:
                if frame_signature(obj) == signature and _lists_unchanged(lists, kept):
                    return content_hash
                # Changed through pandas: the columns it has not written
                # may still be the memory the entry read (`hash_frame`).
                self._changed = (id(obj), entry)
        except Exception:  # noqa: BLE001 - fails closed: a pandas internals change: just re-hash
            pass
        entries.pop(id(obj), None)
        return None

    def pieces_of(self, obj: Any) -> _KnownPieces:
        """What each column of *obj* folds into a digest, by the column's
        memory (`ColumnPieces`): from *obj*'s own entry while *obj* is
        unchanged since it was hashed, else from another frame in the memo
        that holds the same memory and is unchanged (``df.assign(...)``
        shares its columns with ``df``). Nothing is read or hashed here."""
        own = None
        if self._entries.peek(id(obj)) is not None and self.lookup(obj) is not None:
            entry = self._entries.peek(id(obj))
            own = entry[5] if entry is not None else None
        return _KnownPieces(self, own)

    def store(self, obj: Any, content_hash: str, since: int, pieces: dict[tuple, bytes] | None = None) -> None:
        """Remember *obj*'s content hash, and hold a shallow copy of it.

        *since* is the `exposure_mark` taken before the content was hashed:
        a handle recorded up to it no longer matters once it is gone.

        The shallow copy shares the data and is what makes the signature
        exact: while cash references the blocks, pandas must copy before any
        write. Cost: the first in-place write to each block afterwards copies
        that block, once. The entry, copy included, goes when *obj* is
        collected, or when the memo drops it to make room.

        Nothing is stored for a frame whose data something outside pandas
        can write (`frame_borrows_its_data`): a caller could write through
        its array and drop it before the next call, leaving nothing to see.

        *pieces* are the bytes each of its columns folded into the digest,
        by the column's memory (`hash_frame`): another frame sharing that
        memory reuses them while this entry holds.
        """
        try:
            watch_array_handles()
            held = obj.copy(deep=False)
            lists: list = []
            if frame_borrows_its_data(obj, held, since, lists):
                return
            # What each list of a block of lists held when the content was
            # hashed, which no copy-on-write guards (`_lists_unchanged`).
            # A block of records (`_immutable_records`) is kept as itself:
            # nothing in it can change but through a write to it.
            kept = _KeptLists(lists)
            signature = frame_signature(obj)
            entries = self._entries
            key = id(obj)
            wref = _weak.ref(obj, lambda _ref, key=key, entries=entries: entries.pop(key, None))
        except Exception:  # noqa: BLE001 - fails closed: the memo is a speedup; hash every time
            return
        self._entries[key] = (wref, held, signature, content_hash, since, pieces or {}, kept)
        if pieces:
            columns = self._columns
            self._prune_columns()
            for column in pieces:
                owners = columns.get(column, ())
                alive = (owner for owner in owners if owner != key and owner in self._entries)
                columns[column] = (key, *alive)[:_COLUMN_OWNERS]


def object_blocks(frame: Any) -> set[int]:
    """The ids of the arrays that own the memory of *frame*'s object blocks."""
    import numpy as np

    owners = set()
    for block in _pandas_compat.blocks(frame):
        values = block.values
        if type(values) is np.ndarray and values.dtype == object:
            while type(values.base) is np.ndarray:
                values = values.base
            owners.add(id(values))
    return owners


def _memory_kept(frame: Any, entry: tuple) -> bool:
    """Whether the memory *entry*'s columns were read from is unchanged,
    though *frame*, its owner, has changed since (``df["n"] = 2``): the
    entry's pieces (`ColumnPieces`) still hold for it.

    The entry's shallow copy has kept that memory alive and made every
    write through pandas copy first, so a column written since has memory
    of its own, under a key of its own. What copy-on-write does not see is
    checked as for an unchanged frame: no handle outside pandas on any
    array of *frame* or of the copy (`frame_borrows_its_data`), and each
    list and block of records kept for the entry still there and the same
    (`_lists_unchanged`). A block *frame* has gained is not the entry's:
    its columns have no piece in it.

    Reading the frame afresh instead re-read every unchanged column of
    two million records after ``df["n"] = 2`` (student_8)."""
    held, since, kept = entry[1], entry[4], entry[6]
    lists: list = []
    try:
        if frame_borrows_its_data(frame, held, since, lists if kept else None, kept):
            return False
        return _lists_unchanged(lists, kept, gained=True)
    except Exception:  # noqa: BLE001 - fails closed: a pandas internals change: read the column
        return False


def _lists_unchanged(lists: list, kept: _KeptLists, gained: bool = False) -> bool:
    """Whether *lists*, the lists a frame's blocks of lists hold now, are
    the ones *kept* when its content was hashed, each still holding the
    same objects, which are immutable (`_lists_of_immutables`), the dates
    among them still with no attribute set: then what they hold is
    unchanged. The same objects, not equal ones: an item
    swapped for an equal one is caught too, as the read would give the
    same bytes either way.

    With *gained*, *lists* may also hold lists and blocks the frame has
    gained since, which are not checked: every one *kept* must still be
    among them.

    Each check is a pass at C speed over all the lists together
    (`_KeptLists`)."""
    # By id. *kept* does not hold its lists: a list found under a kept id
    # is taken for it only when it holds the very items kept, below.
    plain = not kept.records and _Records not in set(map(type, lists))
    now = dict(zip(map(id, lists), lists)) if plain else {id(items): items for items in lists if type(items) is list}
    found = now.keys() if plain else now.keys() | {items.key for items in lists if type(items) is _Records}
    if (not found >= kept.by_key.keys()) if gained else found != kept.by_key.keys():
        return False
    if not plain:
        # A block of records, the very array (`_immutable_records`).
        now = {items.key: items for items in lists if type(items) is _Records}
        for known in kept.records:
            items = now.get(known.key)
            if items is None or known.array() is not items.array():
                return False
    # Each list as long as it was, holding the same objects.
    held = list(map(now.__getitem__, kept.ids))
    if list(map(len, held)) != kept.lengths:
        return False
    if not all(map(operator.is_, itertools.chain.from_iterable(held), kept.flat)):
        return False
    # An attribute set on a date one holds since (``t.tag = 2``).
    return not any(map(_OWN_STATE, kept.stateful))


class _KnownPieces:
    """`FrameDigests.pieces_of`: ``get(column memory key)``, the piece or None."""

    __slots__ = ("_checked", "_memo", "_own")

    def __init__(self, memo: FrameDigests, own: dict[tuple, bytes] | None) -> None:
        self._memo = memo
        self._own = own
        self._checked: dict[int, bool] = {}

    def get(self, key: tuple) -> bytes | None:
        if self._own is not None:
            piece = self._own.get(key)
            if piece is not None:
                return piece
        return self._memo.column_piece(key, self._checked)


#: Frames remembered per shared column (`FrameDigests._columns`).
_COLUMN_OWNERS = 4

#: Columns per remembered frame the table of shared columns may hold before
#: the ids of dropped frames are first cleared from it
#: (`FrameDigests._prune_columns`).
_COLUMNS_PER_FRAME = 64


class _FramePieces(ColumnPieces):
    """`ColumnPieces` for one `FrameDigests.hash_frame`: found in the memo,
    and noted for the frame being hashed."""

    __slots__ = ("_changed", "_checked", "_memo", "noted")

    def __init__(self, memo: FrameDigests, changed: tuple[int, tuple] | None = None) -> None:
        self._memo = memo
        self._changed = changed
        self._checked: dict[int, bool] = {}
        self.noted: dict[tuple, bytes] = {}

    def forget_changed(self) -> None:
        self._changed = None

    def find(self, key: tuple) -> bytes | None:
        piece = self._memo.column_piece(key, self._checked, self._changed)
        if piece is not None:
            self.noted[key] = piece
        return piece

    def note(self, key: tuple, piece: bytes) -> None:
        self.noted[key] = piece


#: The process's copy-on-write frame memo (`FrameDigests`).
FRAME_DIGESTS = FrameDigests(FRAMES)
set_piece_source(FRAME_DIGESTS.pieces_of)


def cow_frame_digest(value: Any) -> str | None:
    """`builtin_hash` of a pandas frame or series under copy-on-write,
    through `FRAME_DIGESTS`: read once, then checked, not read, while it
    stays unchanged. None for any other value, and when hashing fails."""
    if not is_cow_pandas(value):
        return None
    digest = FRAME_DIGESTS.lookup(value)
    if digest is not None:
        return digest
    return FRAME_DIGESTS.hash_frame(value)


set_frame_reader(cow_frame_digest)


class ArgHasher:
    """Canonical arguments and their content hashes, with the memos that keep
    re-hashing an unchanged argument cheap."""

    def __init__(
        self,
        cached: dict[str, CachedFunction],
        frozen: FrozenResults,
        notices: Notices,
        key_check: KeyCheck | None = None,
    ) -> None:
        self._cached = cached
        #: Checks each ``__cash_key__`` against the content it names, in the
        #: background (`KeyCheck`); None checks nothing.
        self.key_check = key_check
        self._frozen = frozen
        self._notices = notices
        # id(arg) -> (weakref, lineage_hash, content_hash). Lets a repeated call
        # with the SAME unmutated argument skip re-hashing a possibly-huge
        # input; `hash_payload` validates each read (weakref identity +
        # lineage).
        self._memo: LruMemo[int, tuple] = LruMemo(ARGUMENTS)
        # The pandas copy-on-write memo, one per process (`FRAME_DIGESTS`):
        # the notebook's value hash reads the same frames.
        self._frame_memo = FRAME_DIGESTS
        #: type -> (callable(value) -> str, source hash), from
        #: ``cash.register_hasher``. The source hash is part of the argument
        #: hash, so editing a hasher's body invalidates what it keyed.
        self.type_hashers: dict[type, tuple[Callable[[Any], str], str]] = {}
        #: The same, for ``register_hasher(..., override=True)``: consulted
        #: BEFORE cash's own content hashers. Separate so the hot path skips
        #: the question with one empty check.
        self.override_hashers: dict[type, tuple[Callable[[Any], str], str]] = {}
        #: How a key walk reads a frame, array or table inside an argument:
        #: through the copy-on-write memo (`_memo_content_digest`).
        self._content = ContentHashing(
            builtin_family_of, self._memo_content_digest, frame_memoable, plain_arrays=_QUIET_DIGESTS.get
        )

    def register_hasher(self, type_: type, hasher_fn: Callable[[Any], str], src_hash: str, *, override: bool) -> None:
        """Make *hasher_fn* the identity of *type_* values, replacing any earlier one."""
        from . import hit_memo

        hit_memo.bump()
        # One type, one registration: re-registering must not leave the
        # previous entry behind in the other registry, still winning.
        self.type_hashers.pop(type_, None)
        self.override_hashers.pop(type_, None)
        if override:
            self.override_hashers[type_] = (hasher_fn, src_hash)
        else:
            self.type_hashers[type_] = (hasher_fn, src_hash)
        # A memoized hash was produced by whichever hasher was in effect
        # before; drop them so the new registration is not shadowed for
        # objects already seen.
        self._memo.clear()
        self._frame_memo.clear()

    def keys_by_registration(self, value: Any) -> bool:
        """Is *value* keyed by a hasher the user registered, rather than by
        what it holds?

        Not for code (a function, a method, a partial, a class): its code is
        what it is, and a hasher registered for ``types.FunctionType`` must
        not take every function's body out of the key.
        """
        if isinstance(value, (type, *CODE_VALUE_TYPES)):
            return False
        if cash_key_method(value) is not None:
            return True
        if not (self.override_hashers or self.type_hashers):
            return False
        try:
            return any(
                isinstance(value, type_)
                for registry in (self.override_hashers, self.type_hashers)
                for type_ in registry
            )
        except Exception:  # noqa: BLE001 - fails closed: a lookup must never break a call
            return False

    def keys_by_registration_only(self, value: Any) -> bool:
        """Is *value* keyed by a hasher registered for its type (not by
        ``__cash_key__``)?"""
        try:
            return any(
                isinstance(value, type_)
                for registry in (self.override_hashers, self.type_hashers)
                for type_ in registry
            )
        except Exception:  # noqa: BLE001 - fails closed: a lookup must never break a call
            return False

    def warn_unhashable_args(
        self, func_name: str, args: tuple, kwargs: dict, cause: BaseException | None = None
    ) -> None:
        """KEY-UNHASHABLE-ARG, naming the argument when one can be singled out.

        *cause* is what hashing the arguments raised, when known: a value
        nested deeper than pickle follows is said to be that, not unhashable
        for want of a hasher.
        """
        if isinstance(cause, TooDeepValueError):
            self._notices.warn_once(
                CashCacheIneffectiveWarning,
                func_name,
                "<too deep>",
                f"@cash.cache on {func_name}: an argument is nested too deeply to key (deeper than pickle "
                "follows, such as a long linked list), so this call and every call like it does not cache.",
                code="KEY-UNHASHABLE-ARG",
                fix=(
                    "pass a flatter value, or give its class a __cash_key__(self) method returning what "
                    "identifies it (a version, an id, a digest of its content)."
                ),
            )
            return
        if isinstance(cause, NamelessInstanceError):
            kind = class_qualname(type(cause.value))
            self._notices.warn_once(
                CashCacheIneffectiveWarning,
                func_name,
                "<nameless>",
                f"@cash.cache on {func_name}: an argument is, or holds, an instance of {kind} that holds nothing "
                "and that no module-level name or class attribute holds, so nothing tells it from another one "
                "and this call and every call like it does not cache.",
                code="KEY-UNHASHABLE-ARG",
                fix=NAMELESS_FIX,
            )
            return
        arg_type_name = self.first_unhashable_arg_type(args, kwargs)
        if arg_type_name == "<unknown>":
            which = (
                "an argument could not be hashed, and cash cannot say which -- the value is nested inside a container"
            )
            suggestion = (
                "find the nested value, then register a hasher for its "
                "type with cash.register_hasher(SomeType, ...) or pass "
                "something hashable in its place."
            )
        else:
            which = f"an argument of type {arg_type_name} could not be hashed"
            suspect = self.first_unhashable_arg(args, kwargs)
            attribute = None
            # Looked for once per function and type: the walk hashes each
            # attribute, and this runs on every call that cannot be keyed.
            if not self._notices.has_warned(
                (CashCacheIneffectiveWarning, func_name, arg_type_name, "KEY-UNHASHABLE-ARG")
            ):
                # By name where the call binds to the signature (a key
                # build that failed early hands the call as it was written).
                named = self.normalize_call_args(func_name, args, kwargs)[1]
                parameter = next((name for name, value in named.items() if value is suspect), None)
                if parameter is not None:
                    which = f"the argument `{parameter}`, of type {arg_type_name}, could not be hashed"
                found = self.unhashable_attribute(suspect)
                if found is not None:
                    attribute, held = found
                    which += f": its attribute `{attribute}` ({class_qualname(type(held))}) cannot be hashed"
            suggestion = unhashable_arg_fix(suspect, arg_type_name, attribute)
        self._notices.warn_once(
            CashCacheIneffectiveWarning,
            func_name,
            arg_type_name,
            f"@cash.cache on {func_name}: {which}, so this call and every call like it does not cache.",
            code="KEY-UNHASHABLE-ARG",
            fix=suggestion,
        )

    def warn_key_build_failed(self, func_name: str, args: tuple, kwargs: dict, e: Exception) -> None:
        """KEY-BUILD-FAILED: a step of the key build raised where it did not expect to."""
        arg_type_name = self.first_unhashable_arg_type(args, kwargs)
        if arg_type_name == "<unknown>":
            hint = (
                "check the function's arguments -- cash could not identify "
                "the offending type; if the exception does not belong to "
                "your code, report it as a bug with the traceback."
            )
        elif isinstance(self.first_unhashable_arg(args, kwargs), CODE_VALUE_TYPES):
            hint = CODE_ARG_FIX
        else:
            hint = (
                f"register a hasher with "
                f"cash.register_hasher({arg_type_name}, ...) if "
                f"{arg_type_name} is the unhashable argument."
            )
        self._notices.warn_once(
            CashCacheIneffectiveWarning,
            func_name,
            arg_type_name,
            f"@cash.cache on {func_name}: cache-key generation raised "
            f"{class_name(type(e))} ({e}) somewhere it did not anticipate, so "
            f"this call does not cache.",
            code="KEY-BUILD-FAILED",
            fix=hint,
        )

    def first_unhashable_arg_type(self, args: tuple, kwargs: dict) -> str:
        """Return the qualname of the argument that could not be hashed, or '<unknown>'.

        Used to attribute CashCacheIneffectiveWarning to a concrete type name
        so the user knows which register_hasher() call to add. See
        `ArgHasher.first_unhashable_arg` for how the argument is found.
        """
        suspect = self.first_unhashable_arg(args, kwargs)
        return "<unknown>" if suspect is NO_SUSPECT else class_qualname(type(suspect))

    def first_unhashable_arg(self, args: tuple, kwargs: dict) -> Any:
        """The argument that could not be hashed, or ``NO_SUSPECT``.

        Each candidate is hashed ALONE and the first that fails is named, so
        ``score(df, lambda d: d * 2)`` blames the lambda, not the DataFrame
        (whose hasher cash rejects, and which with override=True would re-key
        every DataFrame function). This runs only on the failure path. Strings,
        numbers, None and built-in containers are skipped: a scalar always
        hashes, and a container holding the culprit is reported as "nested",
        which says more than naming the list. When no single candidate fails
        on its own, the first non-built-in is the best remaining guess.
        """
        # A class is neither: ``isinstance`` would ask it for its
        # ``__class__``, which a metaclass's hook of the user's answers.
        candidates = [
            a
            for a in (*args, *kwargs.values())
            if issubclass(type(a), type) or not isinstance(a, IMMUTABLE_PRIMS + BUILTIN_CONTAINERS)
        ]
        for candidate in candidates:
            try:
                self.hash_payload((candidate,), {})
            except Exception:  # noqa: BLE001 - fails closed: exactly what we are looking for
                return candidate
        return candidates[0] if candidates else NO_SUSPECT

    def unhashable_attribute(self, value: Any, depth: int = 3) -> tuple[str, Any] | None:
        """The first attribute of *value* that cannot be hashed on its own,
        as ``(dotted name, the value held)``, or None.

        For the warning only: an object with one lock, client or logger
        among its attributes is the common unhashable argument, and the
        user has to know which attribute to leave out of ``__cash_key__``.
        Reads the instance's ``__dict__`` and nothing else (no property, no
        ``__getattr__`` of the user's runs), and follows an attribute that
        is itself such an object, *depth* levels at most.
        """
        state = plain_getattr(value, "__dict__", None)
        if type(state) is not dict or instance_of(value, (type, types.ModuleType, *CODE_VALUE_TYPES)):
            return None
        for name, held in list(state.items()):
            if type(name) is not str or type(held) in IMMUTABLE_PRIMS:
                continue
            try:
                self.hash_payload((held,), {})
            except Exception:  # noqa: BLE001 - fails closed: only names the attribute in a warning
                deeper = self.unhashable_attribute(held, depth - 1) if depth > 1 else None
                return (f"{name}.{deeper[0]}", deeper[1]) if deeper is not None else (name, held)
        return None

    def normalize_call_args(
        self,
        func_name: str,
        args: tuple,
        kwargs: dict,
        signature: Any = _BY_NAME,
    ) -> tuple[tuple, dict]:
        """Bind ``(args, kwargs)`` to the function signature and apply defaults.

        Collapses logically-identical calls written in different forms - ``f(1)``
        vs ``f(1, y=10)`` (the default) vs ``f(x=1, y=10)``, and kwargs in any
        order - to one canonical argument shape so they share a cache key
        instead of producing wasteful misses.

        Best-effort: any introspection or bind failure (builtins with no
        signature, ``*args`` calls that don't match, deliberately mismatched
        calls) returns the inputs unchanged, so behavior never regresses.
        """
        # Read once per decoration: a notebook cell re-run with an edited
        # default gets a new `CachedFunction`, and with it the new signature.
        # The key build passes its own wrapper's *signature*: the name's slot
        # holds the function decorated last under it.
        if signature is _BY_NAME:
            cf = self._cached.get(func_name)
            signature = cf.signature if cf is not None else None
        sig = signature
        if sig is None:
            return args, kwargs
        try:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
        except TypeError:
            # The call doesn't match the signature (the function itself would
            # raise when invoked). Leave the raw form untouched.
            return args, kwargs
        # ``bound.arguments`` is ordered by parameter definition, so the result
        # is canonical regardless of how the caller wrote the call. Re-express
        # named params as kwargs; keep *args positional. ``**kwargs`` keeps the
        # caller's order: it is a dict the body can read the order of
        # (``pd.DataFrame(kwargs)``, ``dict(**kwargs)`` forwarded), like a dict
        # argument. (We only build a payload to hash, so routing named params
        # through kwargs is purely for determinism.)
        canon_args: list[Any] = []
        canon_kwargs: dict[str, Any] = {}
        for name, param in sig.parameters.items():
            if name not in bound.arguments:
                continue
            val = bound.arguments[name]
            if param.kind is inspect.Parameter.VAR_POSITIONAL:
                canon_args.extend(val)
            elif param.kind is inspect.Parameter.VAR_KEYWORD:
                # Under its own name: a `**kwargs` entry may be named like a
                # parameter (`def request(url, /, **params)` called as
                # `request("/a", url="x")`), and both are inputs.
                for k in val:
                    canon_kwargs[f"{name}:{k}"] = val[k]
            else:
                canon_kwargs[name] = val
        return tuple(canon_args), canon_kwargs

    def _memo_arg_hash(self, arg: Any, lineage: str, content_hash: str) -> None:
        """Record ``id(arg) -> (weakref, lineage, content_hash)`` for the session.
        Values that cannot be weak-referenced are skipped (they simply keep
        full-hashing).
        """
        try:
            wref = _weak.ref(arg)
        except TypeError:
            return
        self._memo[id(arg)] = (wref, lineage, content_hash)

    def _frame_memo_lookup(self, obj: Any) -> str | None:
        """The content hash recorded for *obj*, if *obj* has not changed since."""
        return self._frame_memo.lookup(obj)

    def _frame_memo_store(self, obj: Any, content_hash: str, since: int) -> None:
        """Remember *obj*'s content hash (`FrameDigests.store`)."""
        self._frame_memo.store(obj, content_hash, since)

    def cash_key_hash(self, value: Any, method: Callable) -> str:
        """*value*'s identity from its class's ``__cash_key__``.

        The returned value is hashed like an argument of its own, so it may be
        a string, a tuple, a frame or another object with a key. The class's
        name goes in, so two classes returning the same id key apart, and so
        does the method's code, so editing it invalidates what it keyed.
        """
        from .function_identity import hash_callable_source

        name = type_name(value)
        depth = getattr(_CASH_KEY_DEPTH, "n", 0)
        if depth >= _CASH_KEY_MAX_DEPTH:
            raise TypeError(f"{name}.__cash_key__() keys on objects whose keys lead back to it")
        _CASH_KEY_DEPTH.n = depth + 1
        try:
            try:
                identity = method(value)
            except Exception as exc:  # reported as an unhashable argument
                raise TypeError(f"{name}.__cash_key__() raised {class_name(type(exc))}: {exc}") from exc
            if identity is value:
                raise TypeError(f"{name}.__cash_key__() returned the object itself")
            digest = self.hash_payload((identity,), {})
        finally:
            _CASH_KEY_DEPTH.n = depth
        src = hash_callable_source(method)
        key_id = hashlib.sha256(f"{name}:{src}:{digest}".encode("utf-8")).hexdigest()
        if self.key_check is not None:
            self.key_check.note(value, key_id, method)
        return f"__cash_key__:{key_id}"

    def _nested_hasher(self, value: Any) -> Any:
        """A value's stand-in inside an argument, or `NOT_HOOKED`.

        A registered hasher's identity first (the top level's order; a
        ``Store`` inside a list was pickled instead, which failed on the lock
        it holds), then the class's ``__cash_key__``. Asked of every
        non-primitive value a key walk meets, so what a type is gets decided
        once per type (`_hook_kind`). A stand-in it gives is noted in
        `CONTENT_KEYED` (`_hooked`).
        """
        if self.override_hashers or self.type_hashers:
            for registry in (self.override_hashers, self.type_hashers):
                for type_, (hasher_fn, src_hash) in registry.items():
                    if isinstance(value, type_):
                        return _hooked(("__cash_hashed__", f"{src_hash}:{hasher_fn(value)}"))
        if type(value) is types.FunctionType:
            stand_in = code_value_stand_in(value)
            if stand_in is not None:
                return _hooked(stand_in)
        kind = _hook_kind(type(value))
        if kind is _KEYED:
            return _hooked(("__cash_hashed__", self.cash_key_hash(value, cash_key_method(value))))
        if kind is _JIT:
            # numba's `@njit`: by the name of the function it compiles, as a
            # function is, and its compile options. The code itself is the
            # code-argument fold's (`CodeArgs`), and the compiler's state
            # beside it (ctypes pointers, type contexts) is no input.
            compiled = jit_python_function(value)
            if compiled is not None:
                return _hooked(("__cash_jit__", f"{compiled.__module__}.{compiled.__qualname__}", jit_options(value)))
        if kind is _BARE and is_bare(value):
            # ``DROP = object()``: nothing in it to read, so it is keyed by
            # the name that holds it, as a function is. One no name holds
            # is refused as an argument (`key_part`); deeper, in a list or
            # in the state of an object that keeps a private one, it is
            # pickled as it was.
            name = name_of(value, patient=False)
            if name is not None:
                return _hooked(("__cash_named__", name))
        return NOT_HOOKED

    def _memo_content_digest(self, value: Any) -> str | None:
        """`builtin_hash` for a frame, array or table inside an argument,
        through the copy-on-write memo when it is a pandas frame: an
        unchanged frame inside an object or a list is checked, not read
        again (``ContentHashing.digest`` of the key walk). Inside a
        `quiet_digests` window, a value read once is not read again."""
        quiet = _QUIET_DIGESTS.get()
        if quiet is not None:
            held = quiet.get(id(value))
            if held is not None and held[0] is value:
                return held[1]
        if is_cow_pandas(value):
            digest = self._frame_memo_lookup(value)
            if digest is None:
                digest = self._frame_memo.hash_frame(value)
        else:
            digest = builtin_hash(value)
        if quiet is not None and digest is not None:
            quiet[id(value)] = (value, digest)
        return digest

    def plain_value_digest(self, value: Any) -> str | None:
        """``hash_payload((value,), {})`` for plain or JSON-like data
        (`plain_key_part`), without the general walk around it; None for
        any other value.

        The same digest: such a value is keyed by the digest of its content
        alone, holds no hook's value, and alone shares nothing with another
        argument.
        """
        if self.override_hashers or self.type_hashers or self._frozen.arrays or self._frozen.containers:
            return None
        if type(value) not in _plain_data.TREE_NODES:
            return None
        marker = plain_key_part(value)
        if marker is value:
            return None
        return hashlib.sha256(canonical_marker_bytes(marker)).hexdigest()

    def hash_call_payload(self, args: tuple, kwargs: dict) -> str:
        """`hash_payload` of a call's arguments, whose code the code-argument
        fold keys (`CodeArgs.fold_code_args`): a lambda or a closure of the
        user's among them stands by its name (`code_value_stand_in`)."""
        token = _CALL_ARGUMENTS.set(True)
        try:
            return self.hash_payload(args, kwargs)
        finally:
            _CALL_ARGUMENTS.reset(token)

    def hash_payload(self, args: tuple, kwargs: dict) -> str:
        """Hash one concrete ``(args, kwargs)`` form. May raise on unpicklable
        values; the caller decides whether to retry with a different form.

        A panic out of a Rust extension while hashing (polars raises one on
        values it cannot hash) is a ``BaseException``: it passed every
        handler on the way out and ended the user's call. It is raised as the
        ``TypeError`` of an unhashable argument instead, so the call runs
        uncached with KEY-UNHASHABLE-ARG.

        An object pickled by reference (a logger) is keyed with its state
        (`kept_state.folding_by_reference`): ``level_of(cfg)`` keyed on the
        logger's name alone was served the level it read before
        ``log.setLevel(10)``.
        """
        with kept_state.folding_by_reference():
            try:
                return self._hash_payload(args, kwargs)
            except _UNWALKABLE:
                if _TAG_STANDS_IN.get() or not any(
                    self._trusted_lineage(a) is not None for a in itertools.chain(args, kwargs.values())
                ):
                    raise
            # An argument a notebook statement tagged whose content cannot
            # be keyed (it holds a lock, an open handle) stands by its tag.
            token = _TAG_STANDS_IN.set(True)
            try:
                return self._hash_payload(args, kwargs)
            finally:
                _TAG_STANDS_IN.reset(token)

    def _hash_payload(self, args: tuple, kwargs: dict) -> str:
        """`hash_payload`, its state folded."""
        if not (self.override_hashers or self.type_hashers or self._frozen.arrays or self._frozen.containers):
            # Every argument a number, a string, None: the canonical bytes
            # built directly, the same ones the walk below makes (a
            # tenth of its cost, which is most of a small-argument hit).
            fast = canonical_call_bytes(args, kwargs)
            if fast is not None:
                ARG_COST.last = None
                return hashlib.sha256(fast).hexdigest()
        # Timed per argument -- two clock reads each -- so that a
        # CACHE-NET-LOSS verdict can name the argument that costs the time.
        cost = _CostliestArg(self._frozen)
        content = CONTENT_KEYED.get()
        hash_one = (
            self.arg_hash if content is None or not content.armed else functools.partial(self._noted_arg_hash, content)
        )
        try:
            hashed_args = tuple(cost.timed(f"#{i}", a, hash_one) for i, a in enumerate(args))
            hashed_kwargs = {k: cost.timed(k, v, hash_one) for k, v in kwargs.items()}
        except BaseException as exc:
            _raise_panic_as_unhashable(exc)
            raise
        # An argument with no hasher of its own goes into the payload AS IS,
        # and its cost is the walk and the pickle below, not the lookup timed
        # above -- so CACHE-NET-LOSS named a 2M-row list as taking "about 0ms
        # to hash". The payload's time is charged to the largest
        # such argument.
        raw = [
            (label, value)
            for (label, value), digest in zip(
                [(f"#{i}", a) for i, a in enumerate(args)] + list(kwargs.items()),
                list(hashed_args) + list(hashed_kwargs.values()),
            )
            if digest is value and type(value) not in CODELESS_PRIMS
        ]
        payload_t0 = _perf_counter()
        args_bytes = self._payload_bytes(args, kwargs, hashed_args, hashed_kwargs)
        if raw:
            cost.charge_payload(raw, _perf_counter() - payload_t0)
        ARG_COST.last = cost.costliest
        return hashlib.sha256(args_bytes).hexdigest()

    def argument_digest(self, value: Any, content: ContentKeyed | None = None) -> str:
        """A digest of the argument *value* alone, for telling which argument
        a call changed (`PurityChecks.argument_snapshot`): compared only with
        another this gives for the same parameter.

        A value the key holds by a content digest of its own, or a pandas
        index, is named by that digest: taken from *content*, the call's key
        build, when it is this very object, instead of reading it once more
        before the body (a year of minutes as a ``DatetimeIndex`` was read
        three times per miss: the key, here, and the check after the body).
        Anything else is `hash_payload` of it alone.
        """
        if content is not None and content.digested.get(id(value)) is value:
            part = content.parts.get(id(value))
            if isinstance(part, str):
                return "digest:" + part
        walked = content.indexes.get(id(value)) if content is not None else None
        if walked is not None and walked[0] is value:
            return "index:" + walked[1]
        digest = index_digest(value)
        if digest is not None:
            return "index:" + digest
        part, kind = self.key_part(value)
        if kind == _DIGESTED and isinstance(part, str):
            return "digest:" + part
        return self.hash_payload((value,), {})

    def _noted_arg_hash(self, content: ContentKeyed, arg: Any) -> Any:
        """`arg_hash` of *arg*, noting in *content* when it stands for all
        *arg* holds."""
        part, kind = self.key_part(arg)
        if kind == _DIGESTED:
            content.digested[id(arg)] = arg
            content.parts[id(arg)] = part
        elif kind == _WALKED:
            content.walked[id(arg)] = arg
        elif kind == _TAGGED:
            content.tagged[id(arg)] = arg
            # Walked in the attempt the tag replaced (`hash_payload`).
            content.walked.pop(id(arg), None)
        return part

    def _payload_bytes(self, args: tuple, kwargs: dict, hashed_args: tuple, hashed_kwargs: dict) -> bytes:
        """The canonical bytes of the hashed arguments (`canonical_bytes`).

        One canonical form: sets in a stable order, every container tagged
        with its type, a container met twice marked. Plain and JSON-like data
        is keyed by a digest of each argument on its own, so a container two
        arguments share is marked here (`shared_across`).
        """
        try:
            keyed = KEYED_PARTS.get()
            # What each plain list or tuple holds, as identities, before its
            # walk: the check after the body compares with these, so a write
            # by another thread from here on shows, whichever threads are
            # alive by then (`PurityChecks.argument_identities`). For one the
            # watchers track, its arm: the check takes the snapshot when no
            # write came since, and a hit takes none.
            before: dict[int, Any] | None = None
            if keyed is not None:
                before = {}
                for v in (*hashed_args, *hashed_kwargs.values()):
                    if type(v) is list or (type(v) is tuple and _may_hold_a_list(v)):
                        armed = value_watch.gen(v) if value_watch.WATCHING else None
                        before[id(v)] = WatchedSince(armed) if armed is not None else _plain_data.identity_snapshot(v)
            # A list, not ``map``: a StopIteration raised inside ``map`` ends
            # it early, and the arguments after it would leave the key.
            parts = [plain_key_part(a) for a in hashed_args]
            kwarg_parts = {k: plain_key_part(v) for k, v in hashed_kwargs.items()}
            form: tuple = (tuple(parts), kwarg_parts)
            pairs = list(zip([*parts, *kwarg_parts.values()], [*hashed_args, *hashed_kwargs.values()]))
            walked_from = (
                {id(v): value_watch.gen(v) for p, v in pairs if p is v and type(v) in _plain_data.TREE_NODES}
                if keyed is not None and value_watch.WATCHING
                else None
            )
            # A list of records is walked as a copy taken here: what the walk
            # reads is then one content, which its token is filed for only if
            # the list still holds it after the tag. Walking the list itself,
            # another thread, or code of the user's the walk runs, could swap
            # an item in and back during the walk, and the token went to a key
            # of content the list never held after.
            rows: dict[int, tuple[list, list]] = {}
            if walked_from is not None:
                for p, v in pairs:
                    if p is v and type(v) is list and v:
                        copy = list(v)
                        if field_rows_only(copy):
                            rows[id(v)] = (v, copy)
            walked: dict = {}

            def outside() -> dict[int, tuple]:
                # The plain arguments, keyed by their own digests, and the
                # containers inside them, as `shared_across` locates them;
                # and the arrays and frames keyed by their content.
                spots: dict[int, tuple] = {}
                parts = [*form[0], *form[1].values()]
                family = self._content.family
                hashed = [*hashed_args, *hashed_kwargs.values()]
                for i, (p, v, arg) in enumerate(zip(parts, hashed, [*args, *kwargs.values()])):
                    if type(v) in _plain_data.TREE_NODES:
                        census = plain_census(v) if p is not v else None
                        if census is not None:
                            spots[id(v)] = (i, -2, 0)
                            spots.update((oid, (i, *where)) for oid, where in census[2].items())
                    elif v is not arg and family(type(arg)) is not None:
                        spots[id(arg)] = (i, -2, 0)
                return spots

            if rows:
                args_bytes = canonical_bytes(
                    _with_copies(form, rows), self._content, hook=self._nested_hasher, seen=walked, outside=outside
                )
                if any(id(v) in walked for v, _copy in rows.values()):
                    # The list itself met elsewhere in the key (``f(rows,
                    # [rows])``): its copy would key as another list. Walked
                    # as it is, with no token for it.
                    walked.clear()
                    walked_from = {key: gen for key, gen in walked_from.items() if key not in rows}
                    rows = {}
                    args_bytes = canonical_bytes(
                        form, self._content, hook=self._nested_hasher, seen=walked, outside=outside
                    )
                else:
                    for v, copy in rows.values():
                        met = walked.pop(id(copy), None)
                        if met is not None:
                            # Where the walk met the list, for `shared_across`.
                            walked[id(v)] = (met[0], v)
            else:
                args_bytes = canonical_bytes(
                    form, self._content, hook=self._nested_hasher, seen=walked, outside=outside
                )
            shared = shared_across([*args, *kwargs.values()], [*hashed_args, *hashed_kwargs.values()], walked)
            if shared:
                args_bytes += pickle.dumps(("__cash_shared__", shared), protocol=4)
        except BaseException as exc:
            _raise_panic_as_unhashable(exc)
            raise
        if value_watch.WATCHING and not (self.override_hashers or self.type_hashers):
            # A list of records walked into the key as it is: a token of its
            # own, so the fast hit path can serve the next call with it
            # while the watchers prove it unchanged. Not with a registered
            # hasher, whose code the walk ran and no watcher sees.
            for part, value in pairs:
                if part is value and type(value) in _plain_data.TREE_NODES:
                    value_watch.tag(value)
                    if walked_from is not None:
                        # The token stands for the walked content only when
                        # the value was armed, and not armed again, from
                        # before the walk to after the tag: an arm by
                        # another thread in between files a token for
                        # content this key may not hold.
                        armed = walked_from.get(id(value))
                        token = value_watch.peek(value, value_watch.KIND_WALKED)
                        copy = rows[id(value)][1] if id(value) in rows else None
                        if (
                            armed is not None
                            and token is not None
                            and value_watch.gen(value) == armed
                            and (copy is None or (len(copy) == len(value) and all(map(operator.is_, value, copy))))
                        ):
                            keyed[id(value)] = (value, value_watch.KIND_WALKED, token)
        if keyed is not None:
            for part, value in pairs:
                if part is not value and type(value) in _plain_data.TREE_NODES:
                    keyed[id(value)] = (
                        value,
                        value_watch.KIND_PLAIN_KEY,
                        part,
                        before.get(id(value)) if before is not None else None,
                    )
        return args_bytes

    def arg_hash(self, arg: Any) -> Any:
        """One argument's key part. The first step that answers wins:

        1. The class's ``__cash_key__``, unless a registered hasher
           covers the type: the user said what identifies the value,
           and that holds across restarts.
        2. A frozen array or container (``frozen=True`` results): its
           audited digest, without reading the content again; for an
           array, the digest stored with its entry when it has one.
        3. The content digest memoised for this very object, while its
           statement or frozen lineage tag is unchanged (`_memo`): a
           within-session speedup that returns the content digest, never
           the tag. The decorator's own tags are not trusted here, since
           nothing moves them when the object is mutated.
        4. A hasher registered with ``override=True``: the user's
           identity beats reading the content. Then a frozen result's
           content digest stored with its entry
           (`FrozenResults.carry_digest`).
        5. A pandas copy-on-write frame's memoised digest, checked
           exactly (`_frame_memo_lookup`).
        6. A builtin content hasher (pandas, numpy, polars, pyarrow,
           ...): byte-stable across processes, so a persisted entry
           survives a restart where a session tag would not.
        7. A frozen result's lineage tag, while it passes its audit.
        8. A hasher registered for the type.
        9. The value itself, which the payload walk pickles, as it is
           outside a notebook.
        10. The statement lineage tag, only when the walk cannot key the
           arguments' content (`hash_payload`). The tag says which
           statements made the value, not what it holds: keyed by it, an
           ``Est()`` built in one cell missed the entry an equal ``Est()``
           from another cell (or another turn of a loop) had stored.
        """
        return self.key_part(arg)[0]

    def key_part(self, arg: Any) -> tuple[Any, int]:
        """`arg_hash` of *arg*, and how it stands for *arg*: `_DIGESTED`, a
        digest of all it holds, read now or kept for this very object by an
        exact check; `_WALKED`, the value itself, for the payload walk; or
        `_TAGGED`, a notebook statement's lineage tag (or the digest kept
        for this object while that tag holds); `_NOT_CONTENT`, anything
        else (`ContentKeyed`)."""
        method = cash_key_method(arg)
        if method is not None and not (
            (self.override_hashers or self.type_hashers) and self.keys_by_registration_only(arg)
        ):
            return self.cash_key_hash(arg, method), _NOT_CONTENT
        if (
            _CALL_ARGUMENTS.get()
            and _hook_kind(type(arg)) is _BARE
            and is_bare(arg)
            and not self.keys_by_registration(arg)
        ):
            # An ``object()`` handed over that no name holds: nothing tells
            # it from the next one, so no key (`bare_instances`). Only as
            # an argument of the call: one a module's data or a closure
            # holds (``REG.entry = Entry()``) is found through its holder,
            # and is keyed as it was.
            if name_of(arg) is None:
                raise NamelessInstanceError(arg)
        lineage = self._trusted_lineage(arg)
        frozen_hash = self._frozen_digest(arg)
        if frozen_hash is not None:
            return frozen_hash, _NOT_CONTENT
        if lineage is not None:
            entry = self._memo.get(id(arg))
            if entry is not None:
                wref, memo_lineage, content_hash = entry
                if memo_lineage == lineage and wref() is arg:
                    # Trusted by its tag, not read: not counted as its content.
                    return content_hash, _TAGGED
        # Overriding hashers, ahead of everything cash would do itself.
        # The user has said their identity for this type beats content
        # hashing, which is the only way to stop re-reading a 800MB array
        # on every call. Guarded by the emptiness check so the ordinary
        # case pays one dict truth test, not a loop. Ahead of the frame
        # memo too: that memo is the process's (`FRAME_DIGESTS`), filled by
        # the notebook's value hash as well, so it holds content digests of
        # frames this hasher claims.
        if self.override_hashers:
            for type_, (hasher_fn, src_hash) in self.override_hashers.items():
                if isinstance(arg, type_):
                    return f"{src_hash}:{hasher_fn(arg)}", _NOT_CONTENT
        # A frozen result's content hash, taken when it was stored and
        # brought back with it (`FrozenResults.carry_digest`): the same
        # digest `builtin_hash` would give, without reading every byte.
        if lineage is not None:
            carried = self._frozen.carried_digest(arg, lineage)
            if carried is not None:
                self._memo_arg_hash(arg, lineage, carried)
                return carried, _NOT_CONTENT

        # pandas >= 3 copy-on-write: an exact "has this frame changed?"
        # check instead of a trusted tag. See `_frame_memo_lookup`. Asked
        # for a tagged frame too, which is not stored here: a statement's
        # output was hashed for its lineage, and a loop handing it to a
        # cached call read all of it again on the call's first use.
        cow = is_cow_pandas(arg)
        frame_memo = lineage is None and cow
        if cow:
            content_hash = self._frame_memo_lookup(arg)
            if content_hash is not None:
                if lineage is not None:
                    self._memo_arg_hash(arg, lineage, content_hash)
                return content_hash, _DIGESTED

        since = exposure_mark()
        content_digest = None
        handed = HANDED_DIGESTS.get()
        if handed is not None and builtin_family_of(type(arg)) is not None:
            # The statement's own fingerprint of this very object, taken
            # with only names read since (`cash.handed_digests`): the same
            # `builtin_hash` a second read of every byte would give.
            content_digest = handed.digest(arg)
        if content_digest is None:
            call_polars = CALL_POLARS.get()
            if call_polars is not None and builtin_family_of(type(arg)) == "polars":
                content_digest = call_polars.digest(arg)
            elif frame_memo:
                # Read into the memo, which stores it: a column or row
                # labels an unchanged frame there shares (seven series over
                # one index) add the bytes they added to its digest unread.
                content_digest = self._frame_memo.hash_frame(arg)
                if content_digest is not None:
                    return content_digest, _DIGESTED
            else:
                content_digest = builtin_hash(arg)
        if content_digest is not None:
            if lineage is not None:
                self._memo_arg_hash(arg, lineage, content_digest)
            elif frame_memo:
                self._frame_memo_store(arg, content_digest, since)
            return content_digest, _DIGESTED
        # A frozen result's tag, audited above (`_trusted_lineage`): it
        # stands for the result its entry holds, which is not read again.
        # Kept ahead of registered hashers, which would read it.
        if lineage is not None and own_tag(arg, "_cash_lineage_src") == LINEAGE_SRC_FROZEN:
            return lineage, _TAGGED
        for type_, (hasher_fn, src_hash) in self.type_hashers.items():
            if isinstance(arg, type_):
                # Embed the hasher source hash so that changing the
                # hasher's body invalidates dependent cache entries
                # even when the hasher's output coincidentally matches.
                return f"{src_hash}:{hasher_fn(arg)}", _NOT_CONTENT
        stand_in = code_value_stand_in(arg)
        if stand_in is not None:
            return stand_in, _NOT_CONTENT
        if lineage is not None and _TAG_STANDS_IN.get():
            return lineage, _TAGGED
        return arg, _WALKED

    def _trusted_lineage(self, arg: Any) -> str | None:
        """*arg*'s own lineage tag, when it is one the key may trust: a
        statement's, unless code cash does not watch is running
        (`tags_untrusted`), or a frozen result's that still passes its audit.

        The instance's OWN tag: one inherited from a tagged class made
        every instance key alike (see cash.lineage_tag).
        """
        if _CONTENT_ONLY.get():
            return None
        lineage = own_tag(arg)
        if lineage is not None:
            src = own_tag(arg, "_cash_lineage_src")
            if src == LINEAGE_SRC_FROZEN:
                if not self._frozen.audit(arg):
                    lineage = None
            elif src != LINEAGE_SRC_STATEMENT or not tags_trusted():
                lineage = None
        return lineage

    def _frozen_digest(self, arg: Any) -> str | None:
        """The audited digest of *arg* when it is a frozen array or container."""
        if self._frozen.arrays and id(arg) in self._frozen.arrays:
            frozen_hash = self._frozen.array_hash(arg)
            if frozen_hash is not None:
                return frozen_hash
        if self._frozen.containers and id(arg) in self._frozen.containers:
            frozen_hash = self._frozen.container_hash(arg)
            if frozen_hash is not None:
                return frozen_hash
        return None

    def serialize_args(
        self,
        func_name: str,
        args: tuple,
        kwargs: dict,
        normalized: tuple[tuple, dict] | None = None,
        failure: list | None = None,
    ) -> str | None:
        """Hash the arguments, canonicalised.

        *normalized* lets a caller that has ALREADY canonicalised pass the
        result in rather than have it recomputed. That is not an optimisation:
        the code channel (`CodeArgs.fold_code_args`) and this value channel must key
        off the SAME bound arguments, or `f()` and `f(<the default>)` -- the
        same logical call -- disagree in one channel and split into two cache
        entries. One canonicalisation, shared, is the only way that invariant
        holds by construction rather than by two call sites staying in step.
        *failure*, when given, gets what hashing raised when this returns None.
        """
        if normalized is None:
            normalized = self.normalize_call_args(func_name, args, kwargs)
        try:
            return self.hash_call_payload(*normalized)
        except (TypeError, pickle.PicklingError, AttributeError, OverflowError) as e:
            # Normalization can fold a default value into the payload (so
            # f(1) keys identically to f(1, y=<default>)). If that default is
            # unpicklable it must not make a call that hashed fine before stop
            # caching - retry with the raw, un-normalized form first.
            if normalized[0] is not args or normalized[1] is not kwargs:
                try:
                    return self.hash_call_payload(args, kwargs)
                except (TypeError, pickle.PicklingError, AttributeError, OverflowError):
                    pass
            # Pickle failure here is surfaced via CashCacheIneffectiveWarning in
            # KeyBuilder.resolve (which sees the None return). Keep this log at
            # debug level so it's available when explicitly enabled but doesn't
            # double-warn.
            logger.debug("Could not serialize arguments for %s: %s", func_name, e)
            if failure is not None:
                failure.append(e)
            return None

    def note_arg_cost(self, func_name: str, unkeyed: bool = False) -> None:
        """Keep the costliest argument to hash seen for *func_name*.

        Only its description is kept -- parameter, type, seconds, the cached
        function that produced it, and *unkeyed*: ``key=`` replaced it in the
        key, so it was hashed only for the in-place-change check -- never the
        value, which may be large.
        """
        cost = getattr(ARG_COST, "last", None)
        ARG_COST.last = None
        if cost is None:
            return
        label, seconds, type_name, producer, old_pandas = cost
        cf = self._cached.get(func_name)
        if cf is None or (cf.arg_cost is not None and cf.arg_cost[2] >= seconds):
            return
        cf.arg_cost = (label, type_name, seconds, producer, old_pandas, unkeyed)


def _passes_plain(hasher: ArgHasher) -> bool:
    """Does *hasher*'s `ArgHasher._nested_hasher` pass every exact dict,
    list, tuple and numpy array? With no hasher registered: their types
    have no ``__cash_key__``, are no JIT function, no function."""
    return not (hasher.override_hashers or hasher.type_hashers)


register_plain_hook(ArgHasher._nested_hasher, _passes_plain)
