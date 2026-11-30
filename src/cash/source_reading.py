"""Reading the code that runs: source files, and a function's or class's
source lines, read where no file tracker sees them and memoised per file
version.

`getsource` and `getsourcelines` are ``inspect``'s, read once per object and
file version; `own_source` does not follow a wrapper's ``__wrapped__``.
`read_code_file` reads a module's bytes for cash's own use, untracked.
Every memo here is keyed on a file's version (`file_version`: mtime, size,
change time, inode) and only once the file has settled (`stat_has_settled`):
a same-size edit inside one mtime tick keeps that stat. ``linecache``, which
``inspect`` reads source from, compares the mtime and size alone, so its
entry for a file is checked against that version too (`refresh_linecache`).
"""

from __future__ import annotations

import ast
import hashlib
import importlib.machinery
import inspect
import io
import linecache
import os
import re
import sys
import threading
import time
import types

from . import source_reads
from ._memo import CODE_OBJECTS, MODULE_ANALYSES, LruMemo
from ._type_memo import class_dict, class_qualname, module_of_class
from ._user_attrs import hooked_class, instance_of, own_dict, plain_getattr, plain_hasattr, unwrapped
from ._user_attrs import module_file as _module_file
from .tracking.tracker_context import untracked

__all__ = [
    "SETTLED_SECONDS",
    "block_defines",
    "code_file_digest",
    "code_has_no_module",
    "code_is_where_it_says",
    "defining_file",
    "file_version",
    "getsource",
    "getsourcefile",
    "getsourcelines",
    "own_source",
    "read_code_file",
    "read_code_text",
    "refresh_linecache",
    "relocated_source_lines",
    "settled_source_version",
    "source_version_unchanged",
    "stat_has_settled",
    "wrapper_layers",
]

#: How long a file must have been left alone before something read from it is
#: memoised on its version (`file_version`). See `stat_has_settled`.
SETTLED_SECONDS = 2.0

#: Does ``st_ctime`` move with every write and ``utime``? Not on Windows,
#: where it is the creation time.
_HAS_CHANGE_TIME = os.name != "nt"


def file_version(st: os.stat_result) -> tuple[int, int, int, int]:
    """``(mtime_ns, size, ctime_ns, inode)``: what a memo of something read
    from a file compares with the file now.

    The mtime and size alone do not move with every save: ``os.utime``,
    ``cp -p``, ``tar`` and ``rsync -t`` put the mtime back, and a same-size
    edit (``x * 1`` -> ``x * 2``) restored that way kept both -- a module
    reloaded in the same process ran the new code while its source, digest
    and analysis were the memoised old text's, and a cached call in it was
    served the old code's result. On POSIX the change time moves with every
    write and every ``utime``; a save by rename moves the inode.
    """
    return (st.st_mtime_ns, st.st_size, st.st_ctime_ns, st.st_ino)


def stat_has_settled(st: object) -> bool:
    """True when the file *st* describes may be memoised on its stat.

    A memo keyed on ``(mtime, size)`` cannot see an edit that keeps both, and
    a same-size edit moments after the last one can: the mtime moves in
    ticks -- ~15.6 ms on Windows, whole seconds on HFS+ and ext3, two on FAT
    -- so two saves inside one tick share it. The module digests served the
    first save's code for the second that way, and five tests that rewrite a
    file straight after reading it failed intermittently on Windows CI.

    Git's "racy git" rule, applied when the entry is made: a file whose mtime
    is within a tick of now may still be written again without the stat
    moving, so it is read every time; one untouched for longer than the
    coarsest tick cannot be, so what was read from it holds until the stat
    moves. Ask BEFORE reading the file, so an edit the read missed cannot be
    one that kept the stat. Costs a re-read for a couple of seconds after
    each save. (``file_dep_snapshot`` holds its input digests to the same
    rule, over a longer window.)
    """
    now = time.time()
    if now - st.st_mtime <= SETTLED_SECONDS:
        return False
    # A save that put the mtime back still moved the change time, now: the
    # same tick holds for it.
    return not _HAS_CHANGE_TIME or now - st.st_ctime > SETTLED_SECONDS


#: ``path -> (the linecache entry, file_version)`` for a file whose
#: ``linecache`` entry was found to hold its text (or was absent, so the next
#: read loads it) while the file had settled: until the version moves, the
#: entry is the file's. See `refresh_linecache`.
_LINECACHE_CHECKED: LruMemo[str, tuple[tuple | None, tuple[int, int, int, int]]] = LruMemo(MODULE_ANALYSES)


def refresh_linecache(path: str, st: os.stat_result | None = None) -> None:
    """Drop ``linecache``'s entry for the file at *path* unless it is known to
    hold the file's text as it is now.

    ``linecache.checkcache`` (which ``inspect`` asks before reading source)
    keeps an entry while the file's mtime and size are unchanged, so a
    same-size edit that put the mtime back -- or landed in the mtime's tick --
    kept the old lines: plain ``inspect.getsource`` of a reloaded function
    answers the previous save, and cash keyed the new code by that text, the
    old code's key, and served its result. The racy-git rule again: an entry
    seen once the file had settled (`stat_has_settled`) holds until the
    file's version (`file_version`) moves; an entry for a file that has not
    settled, or not seen at that version before, is dropped, so the next
    read loads the file as it is now. One stat per call; a read of the file
    once per process, and once per call for two seconds after a save.
    Entries ``linecache`` holds in memory (a notebook cell, ``exec`` source,
    a loader's lazy entry) are left alone.
    """
    entry = linecache.cache.get(path)
    if entry is not None and (len(entry) != 4 or entry[1] is None):
        return
    if st is None:
        try:
            with untracked():
                st = os.stat(path)
        except OSError:
            return
    version = file_version(st)
    seen = _LINECACHE_CHECKED.get(path)
    if seen is not None and seen[1] == version:
        if seen[0] is entry:
            return
        if seen[0] is None:
            # Absent at this version, so loaded at it since: the file's text.
            _LINECACHE_CHECKED[path] = (entry, version)
            return
    if entry is not None:
        linecache.cache.pop(path, None)
    if stat_has_settled(st):
        _LINECACHE_CHECKED[path] = (None, version)
    else:
        _LINECACHE_CHECKED.pop(path, None)


def read_code_file(path: str) -> bytes:
    """The bytes of the code file at *path*, read where no file tracker sees it.

    Cash reads a module to key or check the code that runs, not as data that
    code reads. Through ``open`` the read was recorded by whatever statement or
    cached call was running (the tracker patches ``open``), so the module
    became a raw-bytes input and a comment added to it re-ran the work. The
    memos in front of these reads hid it once a file had settled; for two
    seconds after a save (`stat_has_settled`) every key re-read the file.
    The tracker sees every Python-level open, ``io.FileIO`` included, so the
    read runs :class:`untracked`.
    """
    source_reads.note_file(path)
    with untracked(), io.FileIO(path, "rb") as fh:
        return fh.readall()


#: path -> (file_version, `code_file_digest`) for a file digested once it
#: had settled.
_FILE_DIGESTS: LruMemo[str, tuple[tuple[int, int, int, int], str]] = LruMemo(MODULE_ANALYSES)


def code_file_digest(path: str) -> str:
    """The digest of the bytes of the code file at *path* (blake2b, 20
    bytes, hex), read as `read_code_file` reads it: once per file version
    (`file_version`) once the file has settled (`stat_has_settled`, asked
    of the stat taken before the read), as the module texts of
    `loaded_code` are kept. Still a digest of what the file holds: a save
    moves the version, and a file read while it may still be written is
    read again next time. Only where the change time moves with every
    write; on Windows the file is read every time. Raises `OSError`.

    The stored analysis of each cached function checks every file it read
    against its digest when it is loaded, and the functions of one
    process share most of those files: each load read them all again."""
    with untracked():
        st = os.stat(path)
    version = file_version(st)
    held = _FILE_DIGESTS.get(path)
    if held is not None and held[0] == version:
        source_reads.note_file(path)
        return held[1]
    digest = hashlib.blake2b(read_code_file(path), digest_size=20).hexdigest()
    if _HAS_CHANGE_TIME and stat_has_settled(st):
        _FILE_DIGESTS[path] = (version, digest)
    return digest


def read_code_text(path: str) -> str:
    """:func:`read_code_file` as UTF-8 text, newlines translated as text-mode ``open`` does."""
    return read_code_file(path).decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


#: `getsourcelines` answers: (path, *file_version, what) -> (lines, first line).
_SOURCE_LINES: LruMemo[tuple, tuple[tuple[str, ...], int]] = LruMemo(CODE_OBJECTS)
#: `getsource` answers, under the same key: the block's text, joined once
#: per object and file version instead of on every read.
_SOURCE_TEXT: LruMemo[tuple, str] = LruMemo(CODE_OBJECTS)
#: The same for code whose source ``linecache`` holds in memory (a notebook
#: cell): (path, what) -> (the linecache entry read, lines, first line).
_HELD_LINES: LruMemo[tuple, tuple[tuple, tuple[str, ...], int]] = LruMemo(CODE_OBJECTS)
#: Where each class in a file starts, from one parse per file version:
#: (path, *file_version) -> {qualname: 0-based line}. Few entries: one is
#: needed while a file's classes are read, and each holds a whole file's map.
_CLASS_STARTS: LruMemo[tuple[str, int, int, int, int], dict[str, int]] = LruMemo(64)
#: ``inspect.findsource`` finds a class by parsing its whole file (before
#: 3.13, where it reads ``__firstlineno__``): a 3000-line module took ~50 ms
#: per call, and the analysis asks about a class several times.
_CLASS_SOURCE_PARSES_FILE = sys.version_info < (3, 13) and hasattr(inspect, "_ClassFinder")


def _source_target(obj: object) -> tuple | None:
    """What decides *obj*'s source within its file, or None to not memoise:
    the first line for code, the qualified name for a class. Asked of the
    real type: an object passing for one by its ``__class__`` has none of
    their parts, and is not memoised."""
    if type(obj) is types.MethodType:
        obj = obj.__func__
    if type(obj) is types.FunctionType:
        obj = obj.__code__
    if type(obj) is types.CodeType:
        return ("code", obj.co_firstlineno)
    if issubclass(type(obj), type):
        return ("class", class_qualname(obj), class_dict(obj).get("__firstlineno__"))
    return None


def _disk_backed(path: str) -> bool:
    """Is what ``linecache`` gives for *path* the file on disk? Not for an
    entry put there by hand (a notebook cell, ``exec`` source: no mtime) or
    by a module loader: those can change while the file does not."""
    entry = linecache.cache.get(path)
    return entry is None or (len(entry) == 4 and entry[1] is not None)


def getsourcelines(obj: object) -> tuple[list[str], int]:
    """``inspect.getsourcelines``, read once per object and file version.

    The analysis and the key read the same functions' source many times in a
    cold process, and each read re-checked the file and re-tokenised the
    block. Memoised on the file's version (`file_version`) once it has settled
    (`stat_has_settled`), for files ``linecache`` reads from disk only; any
    other case asks ``inspect`` every time. Raises what it raises.

    A function's text is the definition of THAT function, or nothing
    (`OSError`): ``inspect`` reads whatever block starts at the line its code
    names, and code compiled from other text than its file's -- IPython's
    ``%autoreload`` compiles each edited function alone and swaps it into the
    old object, so its first line is 1 (or 2) of the module, and a decorated
    one carries the decorator's file -- read as ``import cash``. Every edit of
    that function then had the same text, and the key never moved again
    (`relocated_source_lines` finds where the code is defined instead).
    """
    return _lines_and_key(obj)[:2]


def _lines_and_key(obj: object) -> tuple[list[str], int, tuple | None]:
    """`getsourcelines`, and the key its lines were served from or kept
    under (`_SOURCE_LINES`) -- None when they were not, so `getsource`
    keeps its text only where the lines themselves are kept: code read
    through ``linecache``'s in-memory entry, or found in another file than
    the one this object's key names (`relocated_source_lines`), answers
    from what that entry or that file holds and is read again."""
    with untracked():
        obj = unwrapped(obj)
        _note_read(obj)
        lines, first, key = _inspect_source_lines(obj)
        code = _code_of(obj)
        if code is not None and not block_defines(lines, code):
            moved = relocated_source_lines(obj, code)
            if moved is None:
                raise OSError(f"could not find the definition of {code.co_name}: its code was compiled from other text")
            source_reads.note_file(moved[2])
            return moved[0], moved[1], None
        return lines, first, key


def _note_read(obj: object) -> None:
    """Tell a walk recording what it reads (`source_reads`) that it reads
    *obj*'s source: a module's is its whole file."""
    if instance_of(obj, types.ModuleType):
        source_reads.note_file(plain_getattr(obj, "__file__", None))
    else:
        source_reads.note_object(obj)


def _code_of(obj: object) -> types.CodeType | None:
    """The code object *obj* runs as a function, or None."""
    # By the real type: ``inspect`` asks for ``__class__``, which a
    # metaclass's hook of the user's answers for a class.
    if instance_of(obj, types.MethodType):
        obj = obj.__func__
    if instance_of(obj, types.FunctionType):
        obj = obj.__code__
    return obj if type(obj) is types.CodeType else None


_DEF_LINE = re.compile(r"[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+(\w+)")


def block_defines(lines: list[str] | tuple[str, ...], code: types.CodeType) -> bool:
    """Is *lines* (a block ``inspect`` read) the definition of *code*? Its
    first ``def`` (or ``class``) line names it, with nothing but decorators,
    comments and blank lines above it; a lambda's block holds a ``lambda``;
    a comprehension or a module is not checked. Microseconds: the
    decorators above the ``def`` are all it reads past."""
    name = code.co_name
    if name == "<lambda>":
        return any("lambda" in line for line in lines)
    if name.startswith("<"):
        return True
    in_decorators = False
    for line in lines:
        found = _DEF_LINE.match(line)
        if found is not None:
            return found.group(1) == name
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if text.startswith("@"):
            in_decorators = True
        elif not in_decorators:
            # A block that opens with other code is not a definition, however
            # far down a ``def`` follows: before 3.13 ``inspect`` reads such a
            # block to the end of the module's top-level code.
            return False
    return False


def _candidate_files(obj: object, code: types.CodeType) -> list[str]:
    """Where *code*'s definition can be: the file it names, then the file of
    the module whose namespace it runs in (``%autoreload`` compiles a
    decorated function under the decorator's file)."""
    paths = [code.co_filename]
    func = plain_getattr(obj, "__func__", obj)
    namespace = plain_getattr(func, "__globals__", None)
    module_file = namespace.get("__file__") if isinstance(namespace, dict) else None
    if not isinstance(module_file, str):
        module = sys.modules.get(plain_getattr(func, "__module__", None) or "")
        module_file = _module_file(module)
    if isinstance(module_file, str) and module_file not in paths:
        paths.append(module_file)
    return [path for path in paths if path and path.endswith((".py", ".pyw"))]


def _qualnames(obj: object, code: types.CodeType) -> list[str]:
    """The qualified names *code* may be defined under: the function's own
    (``%autoreload`` compiles a method inside a stand-in class, which its
    code's qualname then names), then its code's."""
    names: list[str] = []
    func = plain_getattr(obj, "__func__", obj)
    for name in (plain_getattr(func, "__qualname__", None), getattr(code, "co_qualname", None)):
        if isinstance(name, str) and name not in names:
            names.append(name)
    return names


def relocated_source_lines(obj: object, code: types.CodeType) -> tuple[list[str], int, str] | None:
    """``(lines, first line, path)`` of the definition whose compiled code is
    *code*'s, found by name in the files it can come from
    (`_candidate_files`), or None when no file holds it."""
    from .loaded_code import relocated_definition  # loaded_code reads files through this module

    found = relocated_definition(code, _qualnames(obj, code), _candidate_files(obj, code))
    if found is None:
        return None
    path, first, lines = found
    return inspect.getblock(list(lines[first - 1 :])), first, path


def code_is_where_it_says(code: types.CodeType) -> bool:
    """Does the block at *code*'s file and first line define it? True when
    that cannot be read (the caller's own checks then apply)."""
    try:
        with untracked():
            lines, _first, _key = _inspect_source_lines(code)
    except Exception:  # noqa: BLE001 - fails open: no block to compare: the caller's own checks decide
        return True
    return block_defines(lines, code)


def defining_file(fn: object) -> str | None:
    """The file *fn*'s own code is defined in (not following ``__wrapped__``):
    its ``co_filename``, unless that holds other text at its line and the
    definition is found elsewhere (`relocated_source_lines`); None when it is
    found nowhere."""
    code = _code_of(fn)
    if code is None:
        return None
    if code_is_where_it_says(code):
        return code.co_filename
    with untracked():
        moved = relocated_source_lines(fn, code)
    return moved[2] if moved is not None else None


def _inspect_source_lines(obj: object) -> tuple[list[str], int, tuple | None]:
    """`getsourcelines` as ``inspect`` answers it, memoised: the block at the
    line the code names, whatever it defines. The third value is the key the
    lines are kept under, or None where they are not kept at all."""
    target = _source_target(obj)
    if target is not None and target[0] == "code":
        held = _held_source_lines(obj, target)
        if held is not None:
            return (*held, None)
    version = settled_source_version(obj) if target is not None else None
    if version is None:
        return (*_getsourcelines(obj), None)
    key = (*version, target)
    hit = _SOURCE_LINES.get(key)
    if hit is not None:
        return list(hit[0]), hit[1], key
    if target[0] == "class" and _CLASS_SOURCE_PARSES_FILE:
        lines, first = _class_source_lines(obj, version)
    else:
        lines, first = _kept_block(obj, version, target)
    if not source_version_unchanged(version):
        return lines, first, None
    _SOURCE_LINES[key] = (tuple(lines), first)
    return lines, first, key


#: (path, *file_version) -> (the ``linecache`` entry digested, the digest of
#: its lines): each file's text digested once per process and version.
_LINE_DIGESTS: LruMemo[tuple, tuple[tuple, str]] = LruMemo(MODULE_ANALYSES)


def _block_start(lines: list[str], target: tuple) -> int | None:
    """The 0-based line ``inspect`` cuts *target*'s block from in *lines*,
    when that follows from *target* and *lines* alone: a code object's
    first line (walked back to its ``def`` before 3.13, as ``findsource``
    walks it), a class's ``__firstlineno__``. None otherwise."""
    if target[0] == "code":
        lnum = target[1] - 1
        if _WALKS_BACK_TO_DEF and 0 <= lnum < len(lines):
            while lnum > 0 and not _FINDSOURCE_DEF_LINE.match(lines[lnum]):
                lnum -= 1
    elif target[0] == "class" and not _CLASS_SOURCE_PARSES_FILE and type(target[2]) is int:
        lnum = target[2] - 1
    else:
        return None
    return lnum if 0 <= lnum < len(lines) else None


def _kept_block(obj: object, version: tuple[str, int, int, int, int], target: tuple) -> tuple[list[str], int]:
    """`_getsourcelines` (*obj*), whose source is in the settled file at
    *version* (`settled_source_version`), with the length of its block kept
    across processes (`text_store`): ``inspect.getblock`` tokenises the
    block to find where it ends, ~0.1 ms a function, and a fresh process's
    first calls read the text of every helper their keys and analyses
    reach -- some 400 for a few of nilearn's functions, each process.

    The block is a function of the file's text and where it starts
    (`_block_start`), so its length is kept under a digest of the very
    lines ``linecache`` holds for the file -- the ones ``inspect`` cuts it
    from -- and the start. It is kept only when ``inspect``'s answer, worked
    out here, is that many lines of those lines from that start, read from
    that same ``linecache`` entry; anything else is worked out as before."""
    path = version[0]
    lines = linecache.getlines(path)
    entry = linecache.cache.get(path)
    start = _block_start(lines, target) if lines else None
    if start is None or entry is None or len(entry) != 4 or entry[2] is not lines:
        return _getsourcelines(obj)
    held = _LINE_DIGESTS.get(version)
    if held is not None and held[0] is entry:
        digest = held[1]
    else:
        import hashlib

        text = "".join(lines).encode("utf-8", "surrogatepass")
        digest = hashlib.blake2b(text, digest_size=20).hexdigest()
        _LINE_DIGESTS[version] = (entry, digest)

    def compute() -> tuple[list[str], int, bool]:
        found, first = _getsourcelines(obj)
        same = linecache.cache.get(path) is entry and first == start + 1 and found == lines[start : start + len(found)]
        return found, first, same

    def encode(answer: tuple[list[str], int, bool]) -> int:
        if not answer[2]:
            raise ValueError("not cut from the lines digested")
        return len(answer[0])

    def decode(n: object) -> tuple[list[str], int, bool]:
        if type(n) is not int or not 0 < n <= len(lines) - start:
            raise ValueError("not a block of these lines")
        return lines[start : start + n], start + 1, True

    from .analysis import text_store

    found, first, _ = text_store.kept("source-block", digest, repr(target), compute, encode, decode)
    return found, first


def _getsourcelines(obj: object) -> tuple[list[str], int]:
    """``inspect.getsourcelines``; for a code object compiled from a source
    file on disk, read without ``inspect.getmodule``.

    A code object names no module, so ``getmodule`` resolves the file of
    every module loaded since it last looked (``realpath`` each, ~640 in an
    IPython kernel): 105 ms of the first cell using ``open``, IPython's
    ``_modified_open``. The module only gives ``linecache`` a loader to ask
    when the file cannot be read, and a file on disk is read from disk: the
    same lines, and the same block cut from them as ``inspect`` cuts it.
    Anything else asks ``inspect``.
    """
    if type(obj) is types.CodeType:
        found = _code_source_lines_on_disk(obj)
        if found is not None:
            return found
        if _compiled_from_no_file(obj):
            raise OSError("could not get source code")
        name = obj.co_filename
        if not (name.startswith("<") and name.endswith(">")) and getsourcefile(obj) is None:
            # What ``inspect.findsource`` raises when no source file is
            # found, found without its walk over every module.
            raise OSError("source code not available")
    elif type(obj) is types.FunctionType and _compiled_from_no_file(obj.__code__):
        # A dataclass's generated method, read on every watch of its class
        # (`class_memo`): the same answer, without ``inspect`` looking.
        raise OSError("could not get source code")
    elif issubclass(type(obj), types.ModuleType):
        path = _module_file(obj)
        if isinstance(path, str) and path.endswith((".py", ".pyw")):
            refresh_linecache(path)
    elif hooked_class(obj):
        if "__firstlineno__" in class_dict(obj):
            return _hooked_class_source_lines(obj)  # type: ignore[arg-type]
        # Before Python 3.13 a class names no first line: found by its
        # qualified name in its module's file, as ``inspect`` finds it, but
        # with the module read by ``type``, not asked of the class.
        version = settled_source_version(obj)
        if version is None:
            module = sys.modules.get(module_of_class(obj) or "")
            path = _module_file(module) if module is not None else None
            if not isinstance(path, str):
                raise OSError("could not get source code")
            version = (path, 0, 0, 0, 0)
        return _class_source_lines(obj, version)
    return inspect.getsourcelines(obj)  # type: ignore[arg-type]


def _hooked_class_source_lines(cls: type) -> tuple[list[str], int]:
    """``inspect.getsourcelines(cls)`` for a class whose metaclass hooks its
    lookups, read through ``type``'s own descriptors: ``inspect`` asks the
    class for its ``__module__`` and ``__class__``, which the hook answers.
    The same steps ``inspect.findsource`` takes for a class: its module's
    source file, its lines through ``linecache``, and the block from its
    ``__firstlineno__``."""
    name = module_of_class(cls)
    module = sys.modules.get(name) if type(name) is str else None
    if module is None or not _module_file(module):
        if name == "__main__":
            raise OSError("source code not available")
        raise TypeError(f"{class_qualname(cls)} is a built-in class")
    file = inspect.getsourcefile(module)
    if file:
        linecache.checkcache(file)
    else:
        file = inspect.getfile(module)
        if not (file.startswith("<") and file.endswith(">")):
            raise OSError("source code not available")
    lines = linecache.getlines(file, vars(module))
    if not lines:
        raise OSError("could not get source code")
    first = class_dict(cls).get("__firstlineno__")
    if type(first) is not int or not 0 < first <= len(lines):
        raise OSError("lineno is out of bounds")
    return inspect.getblock(lines[first - 1 :]), first


def _compiled_from_no_file(code: types.CodeType) -> bool:
    """Is *code* compiled from text no file holds and ``linecache`` does not
    hold either -- a dataclass's generated methods, ``exec`` source? Then
    ``inspect`` finds no source for it (``OSError``) and no file to name,
    but only after ``getmodule`` resolved the file of every loaded module
    (``realpath`` each): with scikit-learn and scipy loaded, 1,700 modules
    and 20,000 ``stat`` calls on the first key of every script run that
    hands a cached function a dataclass. The name in angle brackets is
    what ``inspect`` lets through, and no module's file is such a name."""
    filename = code.co_filename
    if not (filename.startswith("<") and filename.endswith(">")) or filename in linecache.cache:
        return False
    with untracked():
        return not os.path.exists(filename)


def getsourcefile(obj: object) -> str | None:
    """``inspect.getsourcefile`` (*obj*), without ``inspect.getmodule``'s
    walk over every loaded module where that walk is proved to find none.

    A code object names no module, so for one whose file does not exist
    (a Cython function's ``.pyx``, named relative to where it was built)
    ``getsourcefile`` asks ``getmodule``, which resolves the file of every
    module loaded since it last looked (a ``realpath`` each): 48-72 ms on
    the first hit of each process that reached hdbscan's metrics. Its
    answer is None there unless a loaded module's file is that name
    (`_no_module_has_file`), and then ``getsourcefile`` answers None too.
    Anything else, and any doubt, asks ``inspect``."""
    if type(obj) is types.CodeType and os.name != "nt":
        filename = _name_getmodule_is_asked(obj)
        if filename is not None and _no_module_has_file(filename):
            return None
    return inspect.getsourcefile(obj)  # type: ignore[arg-type]


def code_has_no_module(code: types.CodeType) -> bool:
    """Is ``inspect.getmodule`` (*code*) proved to be None, without its walk
    over every loaded module (`_no_module_has_file`)?"""
    if os.name == "nt":
        return False
    filename = _name_getmodule_is_asked(code)
    return filename == code.co_filename and _no_module_has_file(filename)


#: What ``inspect.getsourcefile`` maps to a source name, and what it
#: answers None for before it looks for a module.
_BYTECODE_SUFFIXES = tuple(
    importlib.machinery.DEBUG_BYTECODE_SUFFIXES + importlib.machinery.OPTIMIZED_BYTECODE_SUFFIXES
)
_NO_SOURCE_SUFFIXES = (*importlib.machinery.EXTENSION_SUFFIXES, ".fwork")


def _name_getmodule_is_asked(code: types.CodeType) -> str | None:
    """The name ``inspect.getsourcefile`` (*code*) asks ``getmodule``
    about, the same steps before it: None when it answers without one."""
    filename = code.co_filename
    if filename.endswith(_BYTECODE_SUFFIXES):
        filename = os.path.splitext(filename)[0] + importlib.machinery.SOURCE_SUFFIXES[0]
    elif filename.endswith(_NO_SOURCE_SUFFIXES):
        return None
    if filename in linecache.cache or os.path.exists(filename):
        return None
    return filename


def _no_module_has_file(filename: str) -> bool:
    """Would ``inspect.getmodule`` (code, *filename*) find no module? True
    only when that is proved, without a ``realpath`` of every module.

    ``getmodule`` answers a module whose absolute file, or that file's
    ``realpath``, is *filename*'s absolute name (or one its memo maps that
    name to: then it is asked). The last part of that file's name is its
    ``__file__``'s, its suffix aside (``getsourcefile`` swaps a bytecode
    suffix for ``.py``), unless the file is a symbolic link, which
    ``realpath`` follows, or a name that ``abspath`` folds (``..``). So
    only the modules indexed under *filename*'s stem, and those links
    (`_module_files`), are resolved as ``getmodule`` resolves them."""
    known = inspect.modulesbyfile
    file = os.path.normcase(os.path.abspath(filename))
    if filename in known or file in known:
        return False
    with _MODULE_FILES_LOCK:
        index = _module_files()
        if index is None:
            return False
        stem = os.path.basename(file).split(".", 1)[0]
        names = [*index.by_stem.get(stem, ()), *index.followed]
    for name in names:
        module = sys.modules.get(name)
        if module is None:
            continue
        try:
            found = inspect.getabsfile(module)
        except Exception:  # noqa: BLE001 - fails closed: inspect is asked, and raises the same
            return False
        if found == file or os.path.realpath(found) == file:
            return False
    return True


class _ModuleFiles:
    """Each loaded module's file as `_no_module_has_file` last saw it, by
    the stem of its name, kept up as ``inspect`` keeps its own: a module
    is looked at again only when its ``__file__`` changed."""

    __slots__ = ("by_stem", "files", "followed", "stems")

    def __init__(self) -> None:
        self.files: dict[str, object] = {}
        self.stems: dict[str, str | None] = {}
        self.by_stem: dict[str, set[str]] = {}
        #: Modules whose file is a symbolic link or a name ``abspath``
        #: folds: resolved whatever name is asked about.
        self.followed: set[str] = set()


_MODULE_FILES = _ModuleFiles()
_MODULE_FILES_LOCK = threading.Lock()
_NOT_SEEN = object()


def _module_files() -> _ModuleFiles | None:
    """`_MODULE_FILES`, brought up to ``sys.modules`` now; None where a
    module's file is one ``getmodule`` would raise for (a ``__file__`` that
    is not a string, or one that became None) or ``inspect`` keeps no memo
    to skip one by. Lock held."""
    mapped = getattr(inspect, "_filesbymodname", None)
    if type(mapped) is not dict:
        return None
    index = _MODULE_FILES
    for name, module in list(sys.modules.items()):
        if not isinstance(module, types.ModuleType) or not hasattr(module, "__file__"):
            continue
        path = module.__file__
        seen = index.files.get(name, _NOT_SEEN)
        if seen is path or (type(path) is str and seen == path):
            continue
        if path is None and mapped.get(name) is None:
            # A namespace package: ``getmodule`` skips it too.
            _forget_module_file(index, name)
            index.files[name] = None
            continue
        if type(path) is not str:
            return None
        _forget_module_file(index, name)
        index.files[name] = path
        base = os.path.basename(path)
        source = os.path.splitext(path)[0] + ".py" if path.endswith(_BYTECODE_SUFFIXES) else path
        if base in ("", ".", "..") or os.path.islink(path) or (source != path and os.path.islink(source)):
            index.followed.add(name)
            index.stems[name] = None
            continue
        stem = os.path.normcase(base).split(".", 1)[0]
        index.stems[name] = stem
        index.by_stem.setdefault(stem, set()).add(name)
    return index


def _forget_module_file(index: _ModuleFiles, name: str) -> None:
    stem = index.stems.pop(name, None)
    if stem is not None:
        index.by_stem.get(stem, set()).discard(name)
    index.followed.discard(name)


#: The line ``inspect.findsource`` walks a code object's first line back to
#: before 3.13 (from Python 3.10-3.12's ``inspect``).
_FINDSOURCE_DEF_LINE = re.compile(r"^(\s*def\s)|(\s*async\s+def\s)|(.*(?<!\w)lambda(:|\s))|^(\s*@)")
_WALKS_BACK_TO_DEF = sys.version_info < (3, 13)


def _code_source_lines_on_disk(code: types.CodeType) -> tuple[list[str], int] | None:
    """`_getsourcelines` of *code* from its ``.py`` file on disk, as
    ``inspect.getsourcelines`` answers it; None where that is not plainly so."""
    filename = code.co_filename
    if not filename.endswith(".py") or not os.path.isabs(filename):
        return None
    try:
        st = os.stat(filename)
    except OSError:
        return None
    refresh_linecache(filename, st)
    linecache.checkcache(filename)
    lines = linecache.getlines(filename)
    lnum = code.co_firstlineno - 1
    if not lines or lnum < 0 or lnum >= len(lines):
        return None
    if _WALKS_BACK_TO_DEF:
        while lnum > 0 and not _FINDSOURCE_DEF_LINE.match(lines[lnum]):
            lnum -= 1
    return inspect.getblock(lines[lnum:]), lnum + 1


def _held_source_lines(obj: object, target: tuple) -> tuple[list[str], int] | None:
    """`getsourcelines` for code whose file ``linecache`` holds in memory --
    a notebook cell, ``exec`` source -- memoised on that entry; None for
    code read from a file on disk, or not held at all.

    Such an entry is replaced, never changed, when its source changes, and
    ``inspect`` reads the lines from it and the first line from the code
    alone: the same entry gives the same answer. Each read paid a failing
    ``os.stat`` and re-tokenised the block, ~0.2 ms, and the upstream check
    asks it of every cell's functions on every cell: 13 ms a cell by cell
    300 of a notebook.
    """
    code = obj.__code__ if inspect.isfunction(obj) else (obj.__func__.__code__ if inspect.ismethod(obj) else obj)
    if not inspect.iscode(code):
        return None
    path = code.co_filename
    entry = linecache.cache.get(path)
    if entry is None or len(entry) != 4 or entry[1] is not None:
        return None
    key = (path, target)
    hit = _HELD_LINES.get(key)
    if hit is not None and hit[0] is entry:
        return list(hit[1]), hit[2]
    lines, first = inspect.getsourcelines(obj)  # type: ignore[arg-type]
    if linecache.cache.get(path) is entry:
        # The entry itself is kept: an id compared after it was freed could
        # be a new entry's.
        _HELD_LINES[key] = (entry, tuple(lines), first)
    return lines, first


def settled_source_version(obj: object) -> tuple[str, int, int, int, int] | None:
    """``(path, *file_version)`` of the file *obj*'s source is read from, when
    what is read from it may be memoised on that: the file is on disk, has
    settled (`stat_has_settled`), and ``linecache`` reads it from disk. None
    otherwise. Check `source_version_unchanged` after reading, before storing.
    Whenever the file is found, its ``linecache`` entry is checked against it
    (`refresh_linecache`), so what ``inspect`` reads next is its text now.
    """
    # Untracked: ``getsourcefile`` asks ``os.path.exists`` of the name the
    # code was compiled under, and networkx numbers its decorators' names by
    # a process-wide count -- recorded as the running statement's absent
    # file, its lineage changed with each restart.
    if type(obj) is types.CodeType and _compiled_from_no_file(obj):
        return None
    if hooked_class(obj):
        # ``inspect`` asks a class for its ``__module__``: its module's
        # file, the one ``getfile`` hands back for a class, read by ``type``.
        module = sys.modules.get(module_of_class(obj) or "")
        if module is None:
            return None
        obj = module
    with untracked():
        path = _plain_source_file(obj)
        if path is None:
            try:
                path = getsourcefile(obj)
            except TypeError:
                return None
            if path is None:
                return None
        try:
            st = os.stat(path)
        except OSError:
            return None
    refresh_linecache(path, st)
    if not stat_has_settled(st) or not _disk_backed(path):
        return None
    return (path, *file_version(st))


def _plain_source_file(obj: object) -> str | None:
    """``inspect.getsourcefile`` (*obj*) for a function, method or code
    object compiled from a ``.py`` file, or None to ask ``inspect``: its
    ``co_filename``, which ``getsourcefile`` hands back as it is when the
    file exists -- and when it does not, no stat of it follows. The key and
    analysis of a fresh process ask this of every helper, several times:
    ``inspect`` tests the name against every bytecode and extension
    suffix and stats it before the stat that follows."""
    if type(obj) is types.MethodType:
        obj = obj.__func__
    if type(obj) is types.FunctionType:
        obj = obj.__code__
    if type(obj) is not types.CodeType:
        return None
    filename = obj.co_filename
    return filename if filename.endswith(".py") else None


def source_version_unchanged(version: tuple[str, int, int, int, int]) -> bool:
    """Is the file still at *version*? A memo stores what it read only then."""
    path = version[0]
    try:
        with untracked():
            st = os.stat(path)
    except OSError:
        return False
    return (path, *file_version(st)) == version and _disk_backed(path)


def getsource(obj: object) -> str:
    """``inspect.getsource`` through `getsourcelines`'s memo, with the text
    itself kept (`_SOURCE_TEXT`) under the same key.

    The key and the analysis of a fresh process read the same helper's text
    a dozen times -- its key digest, its guard in the report store, the
    names its signature and its decorators read, its body's imports and the
    globals it may change -- and each read copied the block's lines out of
    the memo, joined them and checked again that the block defines what it
    says: 3,500 reads over the first calls of nilearn's cached functions in
    one process, all but ~300 of them a block already read. Kept under
    the file's settled version, as the lines are, so an edit
    (`stat_has_settled`, `file_version`) is read again; where the lines
    themselves are not kept -- a notebook cell's in-memory ``linecache``
    entry, code found in another file than its own -- neither is the
    text."""
    with untracked():
        try:
            inner = unwrapped(obj)
        except ValueError:  # a ``__wrapped__`` chain that loops: as `getsourcelines`
            inner = None
        if inner is not None:
            key = _text_key(inner)
            if key is not None:
                text = _SOURCE_TEXT.get(key)
                if text is not None:
                    _note_read(inner)
                    return text
    lines, _first, kept_under = _lines_and_key(obj)
    text = "".join(lines)
    if kept_under is not None:
        _SOURCE_TEXT[kept_under] = text
    return text


def _text_key(obj: object) -> tuple | None:
    """The key *obj*'s block is kept under (`_SOURCE_LINES`), without
    reading it: its target in its file and the file's settled version. None
    where nothing is kept, and for code read from a ``linecache`` entry
    held in memory (`_held_source_lines`), whose file is not on disk and
    has no settled version. Called untracked, as `_inspect_source_lines`
    builds the same key."""
    target = _source_target(obj)
    if target is None:
        return None
    version = settled_source_version(obj)
    return None if version is None else (*version, target)


def _class_source_lines(cls: object, version: tuple[str, int, int, int, int]) -> tuple[list[str], int]:
    """``inspect.getsourcelines`` for a class, with the file parsed once per
    version for all its classes rather than once per question."""
    path = version[0]
    linecache.checkcache(path)
    if hooked_class(cls):
        # ``inspect.getmodule`` asks a class for its ``__module__``.
        module = sys.modules.get(module_of_class(cls) or "")
    else:
        module = inspect.getmodule(cls, path)
    lines = linecache.getlines(path, module.__dict__) if module else linecache.getlines(path)
    if not lines:
        raise OSError("could not get source code")
    starts = _CLASS_STARTS.get(version)
    if starts is None:
        starts = _class_starts(ast.parse("".join(lines)))
        if source_version_unchanged(version):
            _CLASS_STARTS[version] = starts
    first = starts.get(class_qualname(cls))  # type: ignore[attr-defined]
    if first is None:
        raise OSError("could not find class definition")
    return inspect.getblock(lines[first:]), first + 1


def _class_starts(tree: ast.AST) -> dict[str, int]:
    """Each class's qualified name -> the 0-based line its source starts on
    (its first decorator), the first definition in walk order winning: what
    ``inspect``'s ``_ClassFinder`` answers, for every class at once."""
    starts: dict[str, int] = {}
    stack: list[str] = []

    def visit_children(node: ast.AST) -> None:
        # A class or function is a statement: no expression holds one.
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, ast.expr):
                visit(child)

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stack.extend((node.name, "<locals>"))
            visit_children(node)
            del stack[-2:]
        elif isinstance(node, ast.ClassDef):
            stack.append(node.name)
            line = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            starts.setdefault(".".join(stack), line - 1)
            visit_children(node)
            stack.pop()
        else:
            visit_children(node)

    visit(tree)
    return starts


def own_source(fn: object) -> str:
    """``inspect.getsource``, without following ``__wrapped__`` for a function.

    ``getsource`` unwraps, so for a ``functools.wraps`` wrapper it returned
    the WRAPPED function's text. Keyed by that, every function one decorator
    wraps shares the wrapper's code object and was keyed by whichever wrapped
    body was read first; analysed by it, the wrapper's own body was never
    read. Reading the code object gives each half its own
    text; whoever needs the wrapped half reaches it through ``__wrapped__``.
    Raises what ``inspect.getsource`` raises (`SOURCE_RETRIEVAL_ERRORS`).
    """
    if type(fn) is types.FunctionType and plain_hasattr(fn, "__wrapped__"):
        return getsource(fn.__code__)
    return getsource(fn)


def wrapper_layers(fn: object) -> list[object]:
    """*fn* and each function under it a ``functools.wraps`` wrapper names
    by ``__wrapped__``, outermost first, each once.

    Calling a wrapper runs its own body and the wrapped function's, so what
    the call does is what every layer does: a ``counted`` decorator's
    ``calls[fn.__name__] += 1`` as much as the wrapped body. ``inspect``'s
    ``unwrap`` and ``getsource`` jump to the innermost layer; read each
    layer with `own_source`."""
    layers = [fn]
    seen = {id(fn)}
    current = fn
    while True:
        # Read from the object's own ``__dict__``, where ``functools.wraps``
        # puts it: no ``__getattr__`` runs, and a mock's made-up attributes
        # do not lead on forever.
        own = own_dict(current, subclasses=True)
        if own is None:
            return layers
        current = dict.get(own, "__wrapped__")
        if current is None or id(current) in seen:
            return layers
        seen.add(id(current))
        layers.append(current)
