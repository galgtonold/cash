"""Module globals a cached function reads that its module changes.

A global that some function in the module reassigns or mutates can differ
between two calls with the same arguments, while the cached result stays the
first one. `mutable_global_reads` reports each such read; a global nothing
writes (a constant, a dispatch table) is not reported.
"""

from __future__ import annotations

import ast
import functools
import inspect
import logging
import textwrap
from collections.abc import Callable
from typing import Any

from .. import source_reads
from .._memo import MODULE_ANALYSES, LruMemo
from .._user_attrs import plain_getattr
from ..exceptions import SOURCE_RETRIEVAL_ERRORS
from ..source_reading import settled_source_version, source_version_unchanged
from ..value_types import BUILTIN_NAMES
from . import scan_store
from .ast_util import walk_tree
from .callee_effects import module_function_global_changes, scope_locals
from .purity_report import ISSUE_MUTABLE_GLOBAL, PurityIssue

logger = logging.getLogger(__name__)


def _imported_module_names(tree: ast.AST) -> frozenset[str]:
    """Names bound by a plain ``import x`` / ``import x as y`` in *tree*.

    ``import os.path`` binds ``os``, so the top-level segment is what counts.
    """
    names: set[str] = set()
    for node in walk_tree(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
    return frozenset(names)


def module_modified_globals(module: Any) -> frozenset[str]:
    """Module-global names that are reassigned/mutated somewhere in *module*.

    Empty when the source can't be read, so nothing is flagged on incomplete
    information. The scan is memoised on the source text, so a module edited
    under a running process is scanned again; and, once its file has settled,
    on the file's version, so each helper the walk meets in a big module does
    not read and hash the whole file again to find the scan it already did.
    """
    # What a stored report that read this checks again (`report_store`).
    source_reads.note_scan(plain_getattr(module, "__name__", None))
    version = settled_source_version(module)
    if version is not None:
        hit = _MODULE_MUTATIONS.get(version)
        if hit is not None:
            return hit
    try:
        source = inspect.getsource(module)
    except SOURCE_RETRIEVAL_ERRORS:
        return frozenset()
    path = version[0] if version is not None else (plain_getattr(module, "__file__", None) or module.__name__)
    modified = scan_store.scan("modified_globals", path, source, _scan_modified_globals)
    if version is not None and source_version_unchanged(version):
        _MODULE_MUTATIONS[version] = modified
    return modified


#: `module_modified_globals` per module file version: (path, *file_version).
_MODULE_MUTATIONS: LruMemo[tuple[str, int, int, int, int], frozenset[str]] = LruMemo(MODULE_ANALYSES)


@functools.lru_cache(maxsize=256)
def modified_globals_in_source(source: str) -> frozenset[str]:
    return _scan_modified_globals(source) or frozenset()


@functools.lru_cache(maxsize=256)
def _scan_modified_globals(source: str) -> frozenset[str] | None:
    """`modified_globals_in_source`, or None when the scan gave up on the
    recursion limit, which is not the text's doing (`scan_store`)."""
    try:
        tree = ast.parse(textwrap.dedent(source))
    except (SyntaxError, ValueError):
        return frozenset()
    # Changes made by code at module level run once, at import, before any
    # cached function is called, so a registry filled at import reads as
    # constant; only function bodies count. A function that only ever runs
    # at import (a decorator body) still counts: a false flag is a warning, a
    # missed one a stale cache. A method call on a plainly imported module
    # (``requests.post``) calls a function and does not change the module;
    # ``from config import SETTINGS`` binds an object, which still counts.
    try:
        return module_function_global_changes(tree, _imported_module_names(tree))
    except RecursionError:
        logger.debug("global-mutation scan gave up on a deeply nested module")
        return None


def mutable_global_reads(
    func: Callable[..., Any],
    func_def: ast.AST,
    qualname: str,
    read_names: dict[str, None],
    locals_: frozenset[str] | None = None,
) -> list[PurityIssue]:
    """An issue for each module global *func* reads that is reassigned or
    mutated elsewhere in its module - the result would go stale when that
    global changes. Reads of never-written globals (constants, dispatch
    tables) are not flagged."""
    if not read_names:
        return []
    module = inspect.getmodule(func)
    if module is None:
        return []
    modified = module_modified_globals(module)
    if not modified:
        return []
    module_ns = plain_getattr(func, "__globals__", None) or {}
    if locals_ is None:
        locals_ = scope_locals(func_def)
    freevars = set(getattr(plain_getattr(func, "__code__", None), "co_freevars", ()) or ())
    own_name = plain_getattr(func, "__name__", None)
    candidates = (read_names.keys() & modified) - locals_ - freevars - BUILTIN_NAMES
    names = [name for name in sorted(candidates) if name != own_name and name in module_ns]
    if not names:
        return []
    where_named = _lines_naming(func_def, frozenset(names))
    issues = []
    for name in names:
        description = (
            f"reads module global {name!r} that is reassigned or mutated "
            f"elsewhere - cached results won't reflect changes to it; pass "
            f"it as an argument or declare it via depends_on"
        )
        # One finding per line that names it, so a waiver on that line
        # covers that line; the global stays reported until every line
        # that reads or changes it is waived. None found (it reached the
        # read names some other way): one finding about the whole body.
        for line, statement_line in where_named.get(name, [(0, 0)]):
            issues.append(
                PurityIssue(
                    kind=ISSUE_MUTABLE_GLOBAL,
                    description=description,
                    where=qualname,
                    line=line,
                    subject=name,
                    waiver_line=statement_line if statement_line != line else 0,
                )
            )
    return issues


def _lines_naming(func_def: ast.AST, names: frozenset[str]) -> dict[str, list[tuple[int, int]]]:
    """For each of *names*, the lines of *func_def*'s body that name it, in
    order, each with the opening line of the statement holding it (where a
    ``# @cash:assume-safe`` on a statement spanning lines sits)."""
    body = getattr(func_def, "body", None)
    if not isinstance(body, list):
        return {}
    found: dict[str, dict[int, int]] = {}
    stack: list[tuple[ast.AST, int]] = [(node, node.lineno) for node in body]
    while stack:
        node, opening = stack.pop()
        if isinstance(node, ast.stmt):
            opening = node.lineno
        elif isinstance(node, ast.Name) and node.id in names:
            found.setdefault(node.id, {}).setdefault(node.lineno, opening)
        stack.extend((child, opening) for child in ast.iter_child_nodes(node))
    return {name: sorted(lines.items()) for name, lines in found.items()}
