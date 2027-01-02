"""What a called function does to its arguments and to the globals it closes over.

Pure AST over the callee's source, which the caller supplies through a
``resolve_source`` callback (``name -> source or None``); nothing here reads a
namespace.
"""

from __future__ import annotations

import ast
import copy
import functools
import textwrap
from collections.abc import Callable, Iterable

from cash.builtin_calls import HOLD_NOTHING_HANDED

from ..exceptions import SOURCE_RETRIEVAL_ERRORS
from .analysis_budget import check_analysis_budget
from .ast_util import CallScope, called_names, handed_names, parse_cached, plain_statement, walk_tree
from .mutations import MUTATING_METHODS, MutationVisitor, iter_store_targets
from .scope_model import scope_model

__all__ = [
    "all_param_names",
    "handed_or_called_on",
    "positional_param_names",
    "resolve_function_def",
    "params_mutated_in_function",
    "CallArgTargets",
    "argument_roots",
    "loop_target_parts",
    "read_by_helpers",
    "call_arg_targets",
    "iterated_sources",
    "statement_calls",
    "function_arg_mutations",
    "scope_locals",
    "free_vars_mutated_in_function",
    "module_function_global_changes",
    "parse_function_source",
    "source_global_mutations",
    "source_called_names",
    "source_global_rebinds",
    "callee_global_mutations",
    "stateful_self_functions",
    "partial_arg_mutations",
    "mutating_partials",
    "reduce_free_mutations",
    "factory_body_scope",
    "stateful_closure_vars",
    "bound_lambda_def",
    "closure_call_changes",
    "source_free_changes",
]


def positional_param_names(func: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Ordered positional parameter names (posonly + normal), excluding *args."""
    return [a.arg for a in (*func.args.posonlyargs, *func.args.args)]


def all_param_names(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Every parameter name (posonly + normal + kwonly + *args + **kwargs)."""
    params = {
        a.arg
        for a in (
            *func.args.posonlyargs,
            *func.args.args,
            *func.args.kwonlyargs,
        )
    }
    if func.args.vararg:
        params.add(func.args.vararg.arg)
    if func.args.kwarg:
        params.add(func.args.kwarg.arg)
    return params


def _params_mutated_via_nested_calls(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    params: set[str],
    resolve_source,
    seen: frozenset[str],
) -> set[str]:
    """Params of *func* mutated only by being passed to another resolvable call.

    For each ``Name`` call in the body, resolve the callee, find which of ITS
    params it mutates (through its own calls too), and map those back to any
    of *func*'s params passed at the matching position / keyword.

    The callees are read once each and settled together (`_callee_mutations`):
    walking them path by path re-read a shared helper once per path, and a
    library reached through ``from sympy import *`` has enough of them that
    ``factor(e)`` was analysed for minutes.
    """
    callee_muts = _callee_mutations(func, resolve_source, seen)
    return _passed_mutated(func, params, callee_muts)


def _passed_mutated(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    params: set[str] | frozenset[str],
    callee_muts: dict[str, tuple[list[str], frozenset[str]]],
) -> set[str]:
    """*params* of *func* handed to a callee at a slot it mutates."""
    out: set[str] = set()
    for node in statement_calls(func):
        if not isinstance(node.func, ast.Name) or node.func.id not in callee_muts:
            continue
        pos_params, mutated = callee_muts[node.func.id]
        if not mutated:
            continue
        for i, arg in enumerate(node.args):
            if isinstance(arg, ast.Name) and arg.id in params and i < len(pos_params) and pos_params[i] in mutated:
                out.add(arg.id)
        for kw in node.keywords:
            if kw.arg and isinstance(kw.value, ast.Name) and kw.value.id in params and kw.arg in mutated:
                out.add(kw.value.id)
    return out


def _callee_mutations(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    resolve_source,
    seen: frozenset[str],
) -> dict[str, tuple[list[str], frozenset[str]]]:
    """Every function *func* reaches through ``Name`` calls, by name, with its
    positional params and the params it mutates, its own calls included.

    Each callee is read once, then the mutations are carried from callee to
    caller until nothing changes: the sets only grow and are bounded by the
    params, so this ends, and a cycle (``a`` calls ``b`` calls ``a``) finds
    every mutation either makes. *seen* are names never followed: the caller
    being analysed, which it reached by name.
    """
    defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    pending = [func]
    while pending:
        check_analysis_budget()
        current = pending.pop()
        for node in statement_calls(current):
            if not isinstance(node.func, ast.Name):
                continue
            name = node.func.id
            if name in seen or name in defs:
                continue
            callee = resolve_function_def(name, resolve_source)
            if callee is None:
                continue
            defs[name] = callee
            pending.append(callee)
    direct = {name: _direct_param_mutations(fdef) for name, fdef in defs.items()}
    mutated = dict(direct)
    changed = True
    while changed:
        changed = False
        table = {name: (positional_param_names(fdef), mutated[name]) for name, fdef in defs.items()}
        for name, fdef in defs.items():
            found = mutated[name] | _passed_mutated(fdef, all_param_names(fdef), table)
            if found != mutated[name]:
                mutated[name] = frozenset(found)
                changed = True
    return {name: (positional_param_names(fdef), mutated[name]) for name, fdef in defs.items()}


def _direct_param_mutations(func: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[str]:
    """The params *func*'s own body mutates in place, not through a call."""
    params = all_param_names(func)
    if not params:
        return frozenset()
    visitor = _RunningMutationVisitor()
    for stmt in func.body:
        visitor.visit(stmt)
    return frozenset({m.variable for m in visitor.mutations} & params)


def resolve_function_def(name, resolve_source):
    """Parse *name*'s source via *resolve_source* into a FunctionDef, or None."""
    if resolve_source is None:
        return None
    source = resolve_source(name)
    if not source:
        return None
    return _parse_function_def(source)


@functools.lru_cache(maxsize=8192)
def _parse_function_def(source: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """*source*'s first statement when it is a ``def``. Memoised: every
    statement that calls a helper asks what the helper does to its
    arguments, and the trees are only read. One tree per text, kept for
    thousands of texts: the answers about a tree are kept by the tree
    (`namespace_effects._HANDOFFS`), and a chain of 400 functions parsed
    into new trees past a 256-entry cache missed each of them, every run."""
    try:
        parsed = ast.parse(textwrap.dedent(source))
    except (SyntaxError, ValueError):
        return None
    if parsed.body and isinstance(parsed.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return parsed.body[0]
    return None


class _RunningMutationVisitor(MutationVisitor):
    """The mutations a function body makes as it runs: not those of a
    ``def``, ``lambda`` or ``class`` it builds, which run when that is
    called, if ever. ``make(store)`` returning ``lambda v: store.append(v)``
    leaves ``store`` as it was."""

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return None

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return None

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return None

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return None


def params_mutated_in_function(
    func: ast.FunctionDef | ast.AsyncFunctionDef,
    resolve_source=None,
    seen: frozenset[str] = frozenset(),
) -> frozenset[str]:
    """Parameter names a function body mutates IN PLACE.

     A parameter counts as mutated when the body performs an in-place mutation on
     it — subscript/attribute assignment, augmented assignment, a mutating method
     call, ``out=`` kwarg, or ``del`` — i.e. the same signals as
     :attr:`StatementAnalysis.all_mutated_vars`. Plain reassignment (``x = ...``)
     rebinds a local and does NOT mutate the caller's object, so it does not count.

     Used (with :func:`function_arg_mutations`) to attribute an argument mutation
     back to the caller's variable: ``def f(x): x.append(1)`` plus ``f(data)``
     means ``data`` is mutated in place, so it must reset on isolated re-run.

     When *resolve_source* is given (a ``name -> source`` lookup), the analysis is
     interprocedural: a parameter mutated only via a further resolvable call
     (``def outer(y): inner(y)`` where ``inner`` mutates its arg) is also detected
    . *seen* guards against mutual / self recursion. Without
     *resolve_source* the analysis is one level deep (the original
     behaviour).
    """
    params = all_param_names(func)
    if not params:
        return frozenset()
    mutated = set(_direct_param_mutations(func))
    if resolve_source is not None:
        mutated |= _params_mutated_via_nested_calls(func, params, resolve_source, seen)
    return frozenset(mutated)


#: A call's arguments as the caller's variables: per positional slot, then
#: per keyword, the names whose objects the argument hands over.
CallArgTargets = tuple[str, tuple[frozenset[str], ...], tuple[tuple[str, frozenset[str]], ...]]

#: Nodes whose calls run later, or never, not when the statement runs.
_DEFERRED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def handed_or_called_on(tree: ast.AST) -> set[str]:
    """Every variable *tree* hands to a call or calls a method on, the roots
    of each (``f(s.d)`` hands over ``s``): what a callee that cannot be read
    may have changed."""
    iterated = iterated_sources(tree)
    names: set[str] = set()
    for call in statement_calls(tree):
        for arg in [*call.args, *(kw.value for kw in call.keywords)]:
            names |= argument_roots(arg, iterated)
        if isinstance(call.func, ast.Attribute):
            names |= argument_roots(call.func.value, iterated)
    return names


def statement_calls(tree: ast.AST | None, *, control_bodies: bool = True) -> list[ast.Call]:
    """Every call *tree* makes as it runs, nested ones and the ones in an
    assignment or a comprehension included: not the calls in a ``def``, a
    ``class`` or a ``lambda``. Without *control_bodies*, not the ones in the
    body of a loop or a branch either."""
    out: list[ast.Call] = []
    if tree is None or plain_statement(tree):
        return out

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Call):
            out.append(node)
        for field, value in ast.iter_fields(node):
            if not control_bodies and isinstance(node, _CONTROL_NODES) and field in _CONTROL_BODIES:
                continue
            for child in value if isinstance(value, list) else (value,):
                if isinstance(child, ast.AST) and not isinstance(child, _DEFERRED_SCOPES):
                    visit(child)

    visit(tree)
    return out


_CONTROL_NODES = (ast.For, ast.AsyncFor, ast.While, ast.If, ast.With, ast.AsyncWith, ast.Try)
_CONTROL_BODIES = frozenset({"body", "orelse", "finalbody", "handlers"})


def iterated_sources(tree: ast.AST | None) -> dict[str, frozenset[str]]:
    """Loop and comprehension targets of *tree*, each with the variables its
    values come out of: ``d`` in ``for d in ds`` or ``[f(d) for d in ds]``
    is an element of ``ds``, and a change to ``d`` in place is a change to
    what ``ds`` holds. ``for i, d in enumerate(ds)`` and ``for k, v in
    cfg.items()`` lead to ``ds`` and ``cfg``. A ``for`` target is a variable
    itself and is among them; a comprehension's is not."""
    if tree is None:
        return {}
    sources: dict[str, set[str]] = {}
    loop_targets: set[str] = set()
    for node in walk_tree(tree):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            for part, values in loop_target_parts(node.target, node.iter):
                roots = _iterable_roots(values) if values is not None else set()
                for target in walk_tree(part):
                    if isinstance(target, ast.Name):
                        sources.setdefault(target.id, set()).update(roots)
                        if not isinstance(node, ast.comprehension):
                            loop_targets.add(target.id)
    resolved: dict[str, frozenset[str]] = {}
    for name in sources:
        # A nested loop over a row of the outer one: `for row in rows for x in row`.
        roots: set[str] = {name} if name in loop_targets else set()
        seen = {name}
        pending = list(sources[name])
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if current in sources:
                pending.extend(sources[current])
                if current in loop_targets:
                    roots.add(current)
            else:
                roots.add(current)
        resolved[name] = frozenset(roots)
    return resolved


def loop_target_parts(target: ast.expr, iterable: ast.expr) -> list[tuple[ast.expr, ast.expr | None]]:
    """Each part of a loop's *target* with the expression its values come
    out of: for ``for g, ax in zip(range(3), axes)`` ``g`` from
    ``range(3)`` and ``ax`` from ``axes``; for ``for i, d in
    enumerate(ds)`` ``i`` from none (a count) and ``d`` from ``ds``. Any
    other target, whole, from all of *iterable*."""
    if (
        isinstance(target, ast.Tuple)
        and isinstance(iterable, ast.Call)
        and isinstance(iterable.func, ast.Name)
        and not iterable.keywords
        and not any(isinstance(item, ast.Starred) for item in (*target.elts, *iterable.args))
    ):
        if iterable.func.id == "zip" and len(target.elts) == len(iterable.args):
            return list(zip(target.elts, iterable.args))
        if iterable.func.id == "enumerate" and len(target.elts) == 2 and len(iterable.args) == 1:
            return [(target.elts[0], None), (target.elts[1], iterable.args[0])]
    return [(target, iterable)]


def _iterable_roots(expr: ast.AST) -> set[str]:
    """The variables the values of *expr*, a loop's iterable, come out of:
    every name it reads, but the functions it calls (``enumerate``, ``zip``)."""
    called = {id(n.func) for n in walk_tree(expr) if isinstance(n, ast.Call)}
    return {n.id for n in walk_tree(expr) if isinstance(n, ast.Name) and id(n) not in called}


def argument_roots(arg: ast.AST, iterated: dict[str, frozenset[str]]) -> frozenset[str]:
    """The variables whose objects *arg*, an argument of a call, hands over:
    ``x``; the ``s`` of ``s.d`` or ``s["d"]`` (the callee gets a part of
    it); for a loop or comprehension target, the variables it iterates
    (*iterated*, see :func:`iterated_sources`); for a list, tuple, set or
    dict written in the call, what each of its items hands over:
    ``reduce(lambda acc, p: setattr(p, 'x', -3), [points[7]], None)`` hands
    the callee an item of ``points``. For any other expression, every
    variable inside it: a shallow copy hands the same items
    (``f(x.copy())``, ``list(x)``, ``zip(x, y)``, ``d.values()``, ``[] +
    [x]``). Nothing for a literal, text or a truth value (``f([1, 2])``,
    ``f(f"{kind}.png")``)."""
    node = arg.value if isinstance(arg, ast.Starred) else arg
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return frozenset().union(*(argument_roots(item, iterated) for item in node.elts))
    if isinstance(node, ast.Dict):
        items = [item for item in (*node.keys, *node.values) if item is not None]
        return frozenset().union(*(argument_roots(item, iterated) for item in items))
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    if isinstance(node, ast.Name):
        return iterated.get(node.id, frozenset({node.id}))
    if isinstance(node, _NEW_VALUES):
        return frozenset()
    # What `_names_inside` finds is read where no comprehension of *node*
    # binds it: a variable of the notebook's, or of a loop around the call.
    return frozenset().union(*(iterated.get(name, frozenset()) | {name} for name in _names_inside(node)))


def read_by_helpers(arg: ast.AST, function_source: Callable[[str], str | None]) -> set[str]:
    """The globals a function of the user's called in *arg* reads
    (*function_source* gives its source): what it returns may be an object
    one of them holds, handed on as a call's own argument is (``reduce(f,
    [pick(7)], None)`` with ``def pick(i): return points[i]``). Followed
    through the functions of the user's it reads in turn (``get`` calling
    ``pick``), for a lambda (``lpick = lambda i: points[i]``) and for a
    function called by an attribute (``ns.pick(7)``) when *function_source*
    knows the dotted name: one level only, and ``points`` was not watched."""
    found: set[str] = set()
    todo: list[str] = []
    for sub in walk_tree(arg):
        if isinstance(sub, ast.Call):
            name = _dotted(sub.func)
            if name is not None:
                todo.append(name)
    seen: set[str] = set()
    while todo and len(seen) < _HELPERS_FOLLOWED:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        try:
            source = function_source(name)
        except Exception:  # noqa: BLE001 - an unreadable source: nothing known it reads
            source = None
        if not source:
            continue
        for node in _helper_nodes(source):
            local = scope_locals(node)
            reads = {n.id for n in walk_tree(node) if isinstance(n, ast.Name) and n.id not in local}
            found |= reads
            todo.extend(reads - seen)
    return found


#: How many functions `read_by_helpers` reads, a chain and its branches together.
_HELPERS_FOLLOWED = 64


def _dotted(func: ast.expr) -> str | None:
    """``pick`` or ``ns.pick`` for a call of that name, else None."""
    parts: list[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name):
        return None
    parts.append(func.id)
    return ".".join(reversed(parts))


def _helper_nodes(source: str) -> list[ast.AST]:
    """The ``def`` *source* starts with, else every lambda in it (the line
    ``lpick = lambda i: points[i]`` a lambda's source is)."""
    fdef = _parse_function_def(source)
    if fdef is not None:
        return [fdef]
    text = textwrap.dedent(source)
    try:
        parsed = ast.parse(text)
    except (SyntaxError, ValueError):
        parsed = _lambda_on_its_line(text)
    if parsed is None:
        return []
    return [n for n in walk_tree(parsed) if isinstance(n, ast.Lambda)]


def _lambda_on_its_line(text: str) -> ast.AST | None:
    """The lambda a line holds that does not parse alone (``"pick": lambda
    i: points[i],`` inside a dict): from ``lambda`` to the longest end that
    parses."""
    start = text.find("lambda")
    if start < 0:
        return None
    tail = text[start:].rstrip()
    for end in range(len(tail), max(len(tail) - 64, 0), -1):
        try:
            return ast.parse(tail[:end], mode="eval")
        except (SyntaxError, ValueError):
            continue
    return None


#: Expressions whose value holds nothing of what they read: text, a truth
#: value, a constant (``f(f"{kind}.png")``, ``f(a == b)``).
_NEW_VALUES = (ast.Constant, ast.JoinedStr, ast.Compare, ast.UnaryOp)


#: Builtins that hand back a new number, text or truth value: nothing they
#: are given is in it (``write(str(scores))``).
_SCALAR_BUILTINS = HOLD_NOTHING_HANDED


def _names_inside(node: ast.AST) -> set[str]:
    """The variables expression *node* reads: not a name a comprehension
    or a lambda in it binds, where it binds it (``[p for p in E] + [p]``
    reads the outer ``p``), nor a called name (``list`` in ``list(x)``),
    nor what goes into a new scalar (`_SCALAR_BUILTINS`, `_NEW_VALUES`). A
    name a walrus binds reads what its value reads, wherever the walrus
    sits (``[q] if (q := points[7]) is not None else []``)."""
    walrus = {sub.target.id: sub.value for sub in walk_tree(node) if isinstance(sub, ast.NamedExpr)}
    found: set[str] = set()

    def visit(sub: ast.AST, bound: frozenset[str]) -> None:
        if isinstance(sub, _NEW_VALUES) or (
            isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in _SCALAR_BUILTINS
        ):
            return
        if isinstance(sub, ast.Name):
            if isinstance(sub.ctx, ast.Load) and sub.id not in bound and sub.id not in walrus:
                found.add(sub.id)
            return
        if isinstance(sub, ast.NamedExpr):
            visit(sub.value, bound)
            return
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
            for child in (*sub.args, *sub.keywords):
                visit(child, bound)
            return
        if isinstance(sub, ast.Lambda):
            args = sub.args
            names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
            names |= {a.arg for a in (args.vararg, args.kwarg) if a is not None}
            for default in (*args.defaults, *(d for d in args.kw_defaults if d is not None)):
                visit(default, bound)
            visit(sub.body, bound | names)
            return
        if isinstance(sub, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            inner = bound
            for index, gen in enumerate(sub.generators):
                visit(gen.iter, bound if index == 0 else inner)
                inner = inner | {n.id for n in walk_tree(gen.target) if isinstance(n, ast.Name)}
                for test in gen.ifs:
                    visit(test, inner)
            for part in (sub.key, sub.value) if isinstance(sub, ast.DictComp) else (sub.elt,):
                visit(part, inner)
            return
        for child in ast.iter_child_nodes(sub):
            visit(child, bound)

    visit(node, frozenset())
    for value in walrus.values():
        visit(value, frozenset())
    return found


def call_arg_targets(tree: ast.Module | None) -> frozenset[CallArgTargets]:
    """Calls to a NAME anywhere in *tree*, with the variables each argument hands over.

    Returns ``(func_name, positional, keywords)`` per call:

    * ``positional`` — per positional argument, the variables it hands over
      (:func:`argument_roots`); empty for a literal or an expression. After a
      ``*args`` the positions are unknown, so no slot follows it.
    * ``keywords`` — ``(param_name, variables)`` per keyword argument.

    A bare call (``add(data)``) and a call whose result is kept (``r =
    add(data)``, ``print(add(data))``, ``[add(d) for d in ds]``) alike: a
    helper that changes its argument and returns a summary changes it as
    much as one that returns nothing. Method calls (``obj.m(x)``) are left
    to the method-receiver path, and calls inside a ``def`` or a ``lambda``
    run later, if at all. Not the calls in a loop's or a branch's body: the
    runtime runs those one statement at a time, each read on its own, and
    the control structure owns what its body changes.
    """
    if tree is None or plain_statement(tree):
        return frozenset()
    iterated = iterated_sources(tree)
    out: set[CallArgTargets] = set()
    for call in statement_calls(tree, control_bodies=False):
        if not isinstance(call.func, ast.Name):
            continue
        positional: list[frozenset[str]] = []
        for a in call.args:
            if isinstance(a, ast.Starred):
                break
            positional.append(argument_roots(a, iterated))
        keywords = tuple(
            (kw.arg, roots)
            for kw in call.keywords
            if kw.arg is not None and (roots := argument_roots(kw.value, iterated))
        )
        out.add((call.func.id, tuple(positional), keywords))
    return frozenset(out)


def function_arg_mutations(tree: ast.Module | None, resolve_source) -> frozenset[str]:
    """Caller variables mutated in place by being passed to a user-defined
    function that mutates the corresponding parameter.

    *resolve_source* maps a function name to its source string (or ``None`` if it
    is not a resolvable user-defined function — a builtin, C function, lambda, or
    unknown name). For each call in *tree* (:func:`call_arg_targets`: bare or
    not) the function body is parsed, its mutated parameters are found via
    :func:`params_mutated_in_function` (interprocedurally — a param mutated
    only through a further resolvable call is detected too), and each is
    mapped back to the variables the call's positional / keyword argument
    hands over.
    """
    if tree is None:
        return frozenset()
    out: set[str] = set()
    for func_name, positional, keywords in call_arg_targets(tree):
        fdef = resolve_function_def(func_name, resolve_source)
        if fdef is None:
            # ``put = lambda b, x: b.append(x)``: a lambda's source is the
            # line binding it, read as the ``def`` it stands for.
            source = resolve_source(func_name) if func_name.isidentifier() else None
            fdef = bound_lambda_def(source) if source else None
        if fdef is None:
            continue
        mutated_params = params_mutated_in_function(fdef, resolve_source, frozenset({func_name}))
        if not mutated_params:
            continue
        pos_params = positional_param_names(fdef)
        for i, arg_vars in enumerate(positional):
            if i < len(pos_params) and pos_params[i] in mutated_params:
                out.update(arg_vars)
        for param, arg_vars in keywords:
            if param in mutated_params:
                out.update(arg_vars)
        # A mutable default it changes, where the call leaves it to the
        # default (``def collect(x, acc=[])``): the function's own object.
        if func_name.isidentifier():
            passed = {pos_params[i] for i in range(min(len(positional), len(pos_params)))}
            passed |= {param for param, _vars in keywords}
            if any(param not in passed for param in _mutable_default_params(fdef) & mutated_params):
                out.add(func_name)
    return frozenset(out)


@functools.lru_cache(maxsize=4096)
def bound_lambda_def(source: str) -> ast.FunctionDef | None:
    """The ``def`` the statement *source* stands for when it binds a lambda
    to a name (``put = lambda x: bag.append(x)`` as ``def put(x): return
    bag.append(x)``), else None. A lambda's source, as ``inspect`` and the
    notebook's text give it, is that line: read as a ``def``, what it does to
    what it is handed is read as a function's is. Memoised; only read."""
    try:
        parsed = ast.parse(textwrap.dedent(source))
    except (SyntaxError, ValueError, RecursionError):
        return None
    if len(parsed.body) != 1:
        return None
    node = parsed.body[0]
    if not (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Lambda)
    ):
        return None
    fdef = ast.FunctionDef(
        name=node.targets[0].id,
        args=node.value.args,
        body=[ast.Return(node.value.body)],
        decorator_list=[],
        returns=None,
        type_params=[],
    )
    return ast.fix_missing_locations(ast.copy_location(fdef, node))


def closure_call_changes(call_source: str, resolve_source) -> frozenset[str]:
    """What a call of the function the factory call *call_source* returned
    changes: ``put = mk(bag)`` with ``def mk(b): return lambda x:
    b.append(x)``, then ``put(3)``, changes ``bag``.

    The functions and lambdas the factory defines are read for what they
    change of the factory's parameters, in place or by handing one to a
    function of the user's that changes it (`function_arg_mutations`), each
    mapped back to the variables the call hands it (`argument_roots`), and
    for the globals they change, themselves or through what they call
    (`callee_global_mutations`). Empty when *call_source* is no call of a
    name *resolve_source* gives a ``def`` for."""
    parsed = parse_cached(call_source)
    if parsed is None or len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.Expr):
        return frozenset()
    call = parsed.body[0].value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)):
        return frozenset()
    factory = resolve_function_def(call.func.id, resolve_source)
    if factory is None:
        return frozenset()
    params = all_param_names(factory)
    local = scope_locals(factory)
    changed: set[str] = set()
    for node in walk_tree(factory):
        if node is not factory and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            changed |= _free_changes(node, resolve_source)
    out = set(changed - local)
    by_position = positional_param_names(factory)
    for i, arg in enumerate(call.args):
        if isinstance(arg, ast.Starred):
            # Past a ``*args`` the positions are unknown: each parameter may be it.
            if changed & params:
                out |= argument_roots(arg, {})
            continue
        param = by_position[i] if i < len(by_position) else (factory.args.vararg.arg if factory.args.vararg else None)
        if param in changed:
            out |= argument_roots(arg, {})
    for kw in call.keywords:
        param = kw.arg if kw.arg in params else (factory.args.kwarg.arg if factory.args.kwarg else None)
        if param in changed or (kw.arg is None and changed & params):
            out |= argument_roots(kw.value, {})
    return frozenset(out)


def source_free_changes(source: str, resolve_source) -> frozenset[str]:
    """The free names a call of the function *source* defines changes: in
    place, or by handing one to a function of the user's that changes it,
    or in a function it calls (`_free_changes`). For a lambda's source (the
    line it is on), what the lambdas there change. A closure's free names
    are its cells: ``lambda x: grow(b, x)`` changes ``b``."""
    found: set[str] = set()
    for node in _helper_nodes(source):
        found |= _free_changes(node, resolve_source)
    return frozenset(found)


def _free_changes(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, resolve_source) -> set[str]:
    """The free names a call of *node* changes: in place
    (`free_vars_mutated_in_function`), by handing one to a function of the
    user's that changes that parameter (`function_arg_mutations`), and the
    globals the functions it calls change (`callee_global_mutations`)."""
    body = ast.Module(body=list(node.body) if isinstance(node.body, list) else [ast.Expr(node.body)], type_ignores=[])
    changed = set(free_vars_mutated_in_function(node))
    changed |= function_arg_mutations(body, resolve_source)
    changed |= callee_global_mutations(body, resolve_source)
    return changed - scope_locals(node)


def _mutable_default_params(fdef: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """The parameters whose default is not a constant (``acc=[]``)."""
    args = fdef.args
    positional = [*args.posonlyargs, *args.args]
    pairs = list(zip(positional[len(positional) - len(args.defaults) :], args.defaults))
    pairs += [(arg, default) for arg, default in zip(args.kwonlyargs, args.kw_defaults) if default is not None]
    return {arg.arg for arg, default in pairs if not isinstance(default, ast.Constant)}


def _collect_bound_names(target: ast.AST, out: set[str]) -> None:
    """Names bound by an assignment target (``Name`` / nested tuple/list)."""
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
        for el in ast.iter_child_nodes(target):
            _collect_bound_names(el, out)


_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def scope_locals(scope_node: ast.AST) -> frozenset[str]:
    """Names local to a function (or class body) scope: parameters plus the
    names it binds, minus any declared ``global``/``nonlocal``.

    Every binding form counts (``=``, annotated and augmented assignment,
    ``:=``, ``for`` and ``with`` targets, ``except ... as``, imports, and the
    names of nested ``def``/``class``), because Python makes each of them
    local to the whole scope. Nested scopes are not entered.
    """
    args = getattr(scope_node, "args", None)
    locs: set[str] = set()
    decl: set[str] = set()
    if args is not None:
        for a in args.posonlyargs + args.args + args.kwonlyargs:
            locs.add(a.arg)
        if args.vararg:
            locs.add(args.vararg.arg)
        if args.kwarg:
            locs.add(args.kwarg.arg)
    body = getattr(scope_node, "body", [])
    # A lambda's body is a single expression, not a statement list.
    stack = list(body) if isinstance(body, list) else [body]
    while stack:
        n = stack.pop()
        if isinstance(n, _NESTED_SCOPES):
            if not isinstance(n, ast.Lambda):
                locs.add(n.name)
            continue  # separate scope
        if isinstance(n, (ast.Global, ast.Nonlocal)):
            decl.update(n.names)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                _collect_bound_names(t, locs)
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            if isinstance(n.target, ast.Name):
                locs.add(n.target.id)
        elif isinstance(n, (ast.For, ast.AsyncFor)):
            _collect_bound_names(n.target, locs)
        elif isinstance(n, (ast.With, ast.AsyncWith)):
            for item in n.items:
                if item.optional_vars:
                    _collect_bound_names(item.optional_vars, locs)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            locs.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for al in n.names:
                locs.add(al.asname or al.name.split(".")[0])
        stack.extend(ast.iter_child_nodes(n))
    return frozenset(locs - decl)


#: Mutation kinds that come from a method call on the receiver.
_METHOD_MUTATION_KINDS = frozenset({"method_call", "inplace_kwarg"})


class _ScopeMutations(MutationVisitor):
    """:class:`MutationVisitor` over ONE scope.

    Nested functions, lambdas and classes are collected in ``nested`` rather
    than entered; what runs in this scope when they are defined (decorators,
    defaults, bases) is visited. A comprehension's own loop variables are its
    locals, so a mutation of one is dropped. ``stored`` collects every name
    rebound or deleted here, ``declared`` the ``global``/``nonlocal`` names.
    """

    def __init__(self) -> None:
        super().__init__()
        self.nested: list[ast.AST] = []
        self.stored: set[str] = set()
        self.declared: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for expr in (*node.decorator_list, *node.args.defaults, *(d for d in node.args.kw_defaults if d)):
            self.visit(expr)
        self.nested.append(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expr in (*node.args.defaults, *(d for d in node.args.kw_defaults if d)):
            self.visit(expr)
        self.nested.append(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expr in (*node.decorator_list, *node.bases, *(k.value for k in node.keywords)):
            self.visit(expr)
        self.nested.append(node)

    def _visit_comprehension(self, node: ast.AST) -> None:
        inner = _ScopeMutations()
        inner.generic_visit(node)
        targets: set[str] = set()
        for gen in node.generators:  # type: ignore[attr-defined]
            _collect_bound_names(gen.target, targets)
        self.mutations.extend(m for m in inner.mutations if m.variable not in targets)
        self.nested.extend(inner.nested)
        self.stored |= inner.stored - targets

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _visit_comprehension

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.stored.add(node.id)

    def visit_Global(self, node: ast.Global) -> None:
        self.declared.update(node.names)

    visit_Nonlocal = visit_Global


def _scope_free_changes(scope: ast.AST, module_names: frozenset[str]) -> set[str]:
    visitor = _ScopeMutations()
    body = scope.body  # type: ignore[attr-defined]
    for stmt in body if isinstance(body, list) else [body]:
        visitor.visit(stmt)
    own = scope_locals(scope)
    changed = {
        m.variable for m in visitor.mutations if not (m.kind in _METHOD_MUTATION_KINDS and m.variable in module_names)
    }
    changed = (changed - own) | (visitor.declared & visitor.stored)
    # A function's free names include those of the functions it defines,
    # unless they are its own locals. A class body is not an enclosing scope
    # for its methods, so its locals do not hide theirs.
    hides = frozenset() if isinstance(scope, ast.ClassDef) else own
    for nested in visitor.nested:
        changed |= _scope_free_changes(nested, module_names) - hides
    return changed


def free_vars_mutated_in_function(
    func: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    *,
    module_names: frozenset[str] = frozenset(),
) -> frozenset[str]:
    """Free names calling *func* changes: the one answer to "which globals
    does this function change".

    A name counts when the body (or a function it defines) changes it in
    place -- a mutating method (``append``, ``popitem``, ``setdefault``, a
    pandas ``inplace=True`` call), a subscript or attribute store, ``+=``,
    ``del x[k]``, a numpy ``out=`` -- or rebinds it under ``global`` /
    ``nonlocal``, and the name is not local to the scope that does it. The
    scope model is Python's: a parameter, any binding (loop and ``with``
    targets, annotated assignments included) or a comprehension variable is
    local, so ``for r in rows: r.append(1)`` changes no global.

    *module_names* are names bound to imported modules: a method call on one
    (``requests.post``) calls a function, it does not change the module.

    The decorator's module scan, the notebook's callee analysis and the call
    units all read this, so they cannot disagree on what a write is.
    """
    return frozenset(_scope_free_changes(func, module_names))


def module_function_global_changes(tree: ast.Module, module_names: frozenset[str] = frozenset()) -> frozenset[str]:
    """Module globals changed by any function or lambda defined in *tree*.

    Code at module level (a class body included) runs once, at import, so
    what it changes is not counted; every function body, at any depth, is.
    """
    out: set[str] = set()
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                out |= free_vars_mutated_in_function(child, module_names=module_names)
            else:
                stack.append(child)
    return frozenset(out)


def parse_function_source(source: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    try:
        parsed = ast.parse(textwrap.dedent(source))
    except (SyntaxError, ValueError, RecursionError):
        return None
    node = parsed.body[0] if parsed.body else None
    return node if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else None


@functools.lru_cache(maxsize=4096)
def source_global_mutations(source: str) -> frozenset[str]:
    """Globals the function defined by *source* itself changes
    (:func:`free_vars_mutated_in_function`).

    For a lambda's source, the line it is on (``return lambda: xs.pop()``),
    what the lambdas there change: no ``def`` to read, so ``xs`` was not
    captured, and a second call was served the item the first one popped.
    Empty for anything else. The verdict is purely syntactic (no namespace
    is consulted), so memoising on the source text is sound.
    """
    node = parse_function_source(source)
    nodes = [node] if node is not None else _helper_nodes(source)
    try:
        return frozenset().union(*(free_vars_mutated_in_function(n) for n in nodes))
    except RecursionError:
        return frozenset()


@functools.lru_cache(maxsize=4096)
def writes_a_module_it_imports(source: str) -> bool:
    """Whether the function defined by *source* imports a module itself and
    changes it: ``import cnt`` then ``cnt.k += 1``. The name is the
    function's own, so :func:`source_global_mutations` does not see it, yet
    the module is shared state a skipped call would leave as it was."""
    node = parse_function_source(source)
    if node is None:
        return False
    imported = {
        (alias.asname or alias.name).split(".")[0]
        for sub in walk_tree(node)
        if isinstance(sub, (ast.Import, ast.ImportFrom))
        for alias in sub.names
        if isinstance(sub, ast.Import) or alias.asname or alias.name != "*"
    }
    if not imported:
        return False
    for sub in walk_tree(node):
        targets: list[ast.expr] = []
        if isinstance(sub, (ast.Assign, ast.Delete)):
            targets = list(sub.targets)
        elif isinstance(sub, (ast.AugAssign, ast.AnnAssign)):
            targets = [sub.target]
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in MUTATING_METHODS:
            targets = [sub.func.value]
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in ("setattr", "delattr"):
            targets = sub.args[:1]
        for target in targets:
            for part in iter_store_targets(target) if not isinstance(sub, ast.Call) else [target]:
                root = part
                depth = 0
                while isinstance(root, (ast.Attribute, ast.Subscript)):
                    root = root.value
                    depth += 1
                if isinstance(root, ast.Name) and root.id in imported and (depth or isinstance(sub, ast.Call)):
                    return True
    return False


@functools.lru_cache(maxsize=4096)
def source_global_rebinds(source: str) -> frozenset[str]:
    """Names the function defined by *source* binds or deletes under a
    ``global`` declaration, at any depth. Empty for anything that is not a
    single function definition."""
    node = parse_function_source(source)
    if node is None:
        return frozenset()
    # Which scope declares the name and which binds it is the scope model's
    # answer: an import, a ``def``, a loop target or a ``match`` capture
    # under ``global`` binds it like an assignment does.
    return frozenset(
        name for scope in scope_model(node).scopes for name in scope.stores if name in scope.declared_global
    )


@functools.lru_cache(maxsize=4096)
def source_called_names(source: str) -> frozenset[str]:
    """Free names the function defined by *source* calls as ``name(...)`` or
    hands to a call as an argument (``map(f, rows)``).

    A name the function binds itself (a parameter, a local) is not a call to
    another module-level function, so it is left out.

    For a lambda's source, the line it is on (``put = lambda x: grow(x)``),
    what the lambdas there call, as :func:`source_global_mutations` reads
    what they change: else ``grow`` appending to a global was not followed,
    and ``put(3)`` was taken for a call that changes nothing.
    """
    node = parse_function_source(source)
    if node is None:
        found: set[str] = set()
        for fn in _helper_nodes(source):
            found |= (called_names(fn) | handed_names(fn)) - scope_locals(fn)
        return frozenset(found)
    run = called_function(node)
    return (called_names(run) | handed_names(run)) - scope_locals(node)


def called_function(node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
    """*node* as a call of the function runs it: without the decorators
    above it. They ran once, with the ``def``; a call of ``closure`` does
    not call the ``register`` standing above ``def closure`` again, so a
    function is not taken to change what its decorator changed."""
    if not node.decorator_list:
        return node
    run = copy.copy(node)
    run.decorator_list = []
    return run


def callee_global_mutations(
    tree: ast.AST | None,
    resolve_source,
    *,
    scope: CallScope = "all",
    extra_sources: Iterable[str] = (),
) -> frozenset[str]:
    """Globals mutated in place by the functions *tree* calls by name, or hands
    to a call as an argument (``s.apply(f)``, ``map(f, rows)``): the callee
    calls it, so a hit that skips the statement would skip its writes too.
    *extra_sources* are the sources of more functions the statement calls,
    found some other way (`handed_callables`: ``s.apply(ops['dbl'])``); they
    count as callees too.

    *resolve_source* maps a called name to its source (or None when it is not a
    user function); each resolved callee contributes
    :func:`source_global_mutations`. *scope* picks the calls (see
    :data:`~cash.analysis.ast_util.CallScope`). A caller holding the namespace
    narrows the result with
    :func:`~cash.analysis.namespace_effects.capturable_globals`.

    The callees' own callees count too, at any depth (``outer()`` calling
    ``inner()``, which appends to ``LOG``), as for parameter mutations: a
    hit skips the whole call, so every write inside it must be known.

    Any other error from *resolve_source* propagates: not knowing what a
    callee writes is not the same as knowing it writes nothing.

    The statement path asks with ``scope="no_control_bodies"``: a loop or
    branch is one unit to the upstream simulation and to the accumulator
    machinery, so a write in its body belongs to the control structure, not to
    one body statement (claiming it per statement makes the planner replay
    only the last writer). The upstream checker asks with ``scope="all"``: its
    idempotent-rerun reset acts per cell and must cover everything the cell
    writes, including through a loop.
    """
    out: set[str] = set()
    seen: set[str] = set()
    pending = list(called_names(tree, scope) | handed_names(tree, scope))
    for source in extra_sources:
        out |= source_global_mutations(source)
        pending.extend(source_called_names(source))
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        try:
            source = resolve_source(name)
        except SOURCE_RETRIEVAL_ERRORS:
            continue  # no source: a builtin or C function, which changes no global of ours
        if source:
            out |= source_global_mutations(source)
            pending.extend(source_called_names(source))
    return frozenset(out)


_MUTABLE_LITERAL_CALLS = frozenset({"list", "dict", "set"})


def _is_mutable_default(node: ast.expr) -> bool:
    """True if *node* is a mutable literal default (``[]``, ``{}``, ``set()``)."""
    if isinstance(node, (ast.List, ast.Dict, ast.Set)):
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _MUTABLE_LITERAL_CALLS
        and not node.args
    )


_MEMOIZER_DECORATORS = frozenset({"lru_cache", "cache"})


def _is_memoizer_decorator(dec: ast.expr) -> bool:
    """True for a ``functools`` memoizer decorator — ``@lru_cache`` / ``@cache``,
    bare or called (``@lru_cache(maxsize=None)``), plain or dotted
    (``@functools.lru_cache``)."""
    node = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(node, ast.Name):
        return node.id in _MEMOIZER_DECORATORS
    if isinstance(node, ast.Attribute):
        return node.attr in _MEMOIZER_DECORATORS
    return False


def _function_mutates_own_object(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True if calling *func* mutates state carried on the function OBJECT itself
    (part B), which persists across calls and must be reset by re-running
    the ``def``:

    * a **mutable default argument** the body mutates in place
      (``def collect(x, acc=[]): acc.append(x)``);
    * an assignment to a **function attribute**
      (``def tick(): tick.count = getattr(tick, 'count', 0) + 1``);
    * a **functools memoizer** (``@lru_cache`` / ``@cache``) — the cache persists
      across calls, so a re-run reuses memoised results and its body's
      side effects (a free-var append) no longer fire; re-running the ``def``
      recreates an empty cache.
    """
    if any(_is_memoizer_decorator(d) for d in func.decorator_list):
        return True
    fname = func.name
    for node in walk_tree(func):
        target = node.target if isinstance(node, ast.AugAssign) else None
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == fname:
                    return True
        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == fname:
            return True

    mutated = params_mutated_in_function(func)
    if mutated:
        pos = list(func.args.posonlyargs) + list(func.args.args)
        defs = func.args.defaults
        if defs:
            for param, default in zip(pos[-len(defs) :], defs):
                if param.arg in mutated and _is_mutable_default(default):
                    return True
        for kw, default in zip(func.args.kwonlyargs, func.args.kw_defaults):
            if default is not None and kw.arg in mutated and _is_mutable_default(default):
                return True
    return False


def stateful_self_functions(tree: ast.Module | None, resolve_source) -> frozenset[str]:
    """Called functions that carry mutable state on their own object (B).

    For each function called in the cell (captured or bare) whose source
    resolves, return its name if calling it mutates state on the function object
    (a mutated mutable default arg, or a function-attribute assignment). The
    checker force-resets these so their ``def`` re-runs and recreates fresh state
    on an isolated re-run, instead of the default / attribute accumulating.
    A function handed to a call by name (``map(tag, xs)``) is called too.
    """
    if tree is None:
        return frozenset()
    out: set[str] = set()
    for name in called_names(tree) | handed_names(tree):
        fdef = resolve_function_def(name, resolve_source)
        if fdef is not None and _function_mutates_own_object(fdef):
            out.add(name)
    return frozenset(out)


def partial_arg_mutations(tree: ast.Module | None, resolve_partial, resolve_source) -> frozenset[str]:
    """Vars mutated through a called ``functools.partial`` binding.

    *resolve_partial* maps a name to ``(target_func_name, [bound_arg_vars])`` for a
    ``p = partial(f, x, y)`` binding, or ``None``. For each partial called in the
    cell, the target ``f``'s in-place param mutations are mapped to the bound
    positional args (``partial(push, shared)`` + ``p('a')`` mutates ``shared``
    because ``push`` mutates its first param), and ``f``'s free/global mutations
    are attributed too (``partial(tick, 1)`` where ``tick`` mutates ``counter``).
    """
    if tree is None:
        return frozenset()
    out: set[str] = set()
    for name in called_names(tree):
        binding = resolve_partial(name)
        if binding is None:
            continue
        f_name, bound_args = binding
        fdef = resolve_function_def(f_name, resolve_source)
        if fdef is None:
            continue
        mutated_params = params_mutated_in_function(fdef)
        pos_params = positional_param_names(fdef)
        for i, arg in enumerate(bound_args):
            if arg and i < len(pos_params) and pos_params[i] in mutated_params:
                out.add(arg)
        out |= free_vars_mutated_in_function(fdef)
    return frozenset(out)


def mutating_partials(tree: ast.Module | None, resolve_partial, resolve_source) -> frozenset[str]:
    """Partial vars called in the cell that bind a MUTATED positional arg.

    ``p = partial(push, shared)`` captures the ``shared`` LIST OBJECT, so resetting
    the ``shared`` name to a fresh list does not help — ``p`` still appends to the
    old object. These partials must be re-created (their ``def`` re-run) so they
    re-bind to the reset arg. A partial whose target mutates only a FREE/global var
    is NOT included: a global is resolved dynamically, so resetting it suffices.
    """
    if tree is None:
        return frozenset()
    out: set[str] = set()
    for name in called_names(tree):
        binding = resolve_partial(name)
        if binding is None:
            continue
        f_name, bound_args = binding
        fdef = resolve_function_def(f_name, resolve_source)
        if fdef is None:
            continue
        mutated_params = params_mutated_in_function(fdef)
        pos_params = positional_param_names(fdef)
        for i, arg in enumerate(bound_args):
            if arg and i < len(pos_params) and pos_params[i] in mutated_params:
                out.add(name)
                break
    return frozenset(out)


def reduce_free_mutations(tree: ast.Module | None, resolve_source) -> frozenset[str]:
    """Free/global vars mutated by a function passed to ``functools.reduce``.

    ``reduce(combine, [1, 2, 3], 0)`` invokes ``combine`` once per element; if
    ``combine`` mutates a free variable (``log.append(b)``) that mutation happens,
    so the free var must reset on isolated re-run.
    """
    if tree is None:
        return frozenset()
    out: set[str] = set()
    for node in walk_tree(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        is_reduce = (isinstance(fn, ast.Name) and fn.id == "reduce") or (
            isinstance(fn, ast.Attribute) and fn.attr == "reduce"
        )
        if is_reduce and node.args and isinstance(node.args[0], ast.Name):
            fdef = resolve_function_def(node.args[0].id, resolve_source)
            if fdef is not None:
                out |= free_vars_mutated_in_function(fdef)
    return frozenset(out)


def factory_body_scope(factory: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Names bound in the factory's OWN scope: its params + names assigned at its
    direct body level (the locals a returned closure captures)."""
    scope = all_param_names(factory)
    for stmt in factory.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                for leaf in iter_store_targets(tgt):
                    if isinstance(leaf, ast.Name):
                        scope.add(leaf.id)
        elif isinstance(stmt, (ast.AugAssign, ast.AnnAssign)) and isinstance(stmt.target, ast.Name):
            scope.add(stmt.target.id)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope.add(stmt.name)
    return scope


def _factory_returns_stateful_closure(factory: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True if *factory* defines an inner function that mutates a variable
    captured from the factory's own scope (a ``nonlocal`` cell or a factory-local
    container). Such a closure carries state that persists across calls of the
    returned function and is only reset by re-running the factory (B).
    """
    factory_scope = factory_body_scope(factory)
    for node in walk_tree(factory):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not factory:
            if free_vars_mutated_in_function(node) & factory_scope:
                return True
    return False


def stateful_closure_vars(tree: ast.Module | None, resolve_var_factory) -> frozenset[str]:
    """Closure variables called in the cell that carry mutable captured state
    (B). *resolve_var_factory* maps a name to the ``FunctionDef`` of the
    factory it was assigned from (``c = make_counter()`` → ``make_counter``'s
    def), or ``None``. A name is flagged when its factory returns a closure that
    mutates factory-local state, so the checker force-resets it and its producer
    (``c = make_counter()``) re-runs to recreate the fresh closure.
    """
    if tree is None:
        return frozenset()
    out: set[str] = set()
    for name in called_names(tree):
        factory = resolve_var_factory(name)
        if factory is not None and _factory_returns_stateful_closure(factory):
            out.add(name)
    return frozenset(out)
