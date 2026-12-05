# The decorator path: how `@cash.cache` decides

!!! info "Applies to: decorator"
    Scripts, services and libraries that use `@cash.cache`, and anyone asking why a call hit or missed.

Every call to a decorated function takes the same route:

```mermaid
flowchart TD
    A["Call f(args)"] --> B{"Key built?"}
    B -->|No| W["Warn, run uncached"]
    B -->|Yes| C{"Entry<br/>stored?"}
    C -->|No| D["Run the body,<br/>store the result"]
    C -->|Yes| E{"ttl expired?"}
    E -->|Yes| D
    E -->|No| F{"Files<br/>unchanged?"}
    F -->|No| D
    F -->|Yes| G["Return the<br/>stored value"]
```

The rest of this page explains each box, and
[when there is no key](#when-there-is-no-key) lists why a key can fail to
build. For the parameters (`ttl=`, `file_depends_on=`, `depends_on=`,
`assume_safe=` and the rest), see the [decorator guide](../decorator.md).

## The key

<!-- claim: cash/decorator/runtime.py:decorator_key @58733f82, cash/decorator/function_identity.py:func_key @51af5d25 -->
A key has four parts, joined by colons: `function:state:dynamic:args`.

| Part | What it holds |
|---|---|
| `function` | The module-qualified name, such as `pipeline.train`. A function in the script you ran is named as an import would name its file, so `python model.py` and `import model` share entries, as do `python pkg/model.py` and `import pkg.model` when `pkg` is a package. A REPL or `python -c` keeps `__main__`. |
| `state` | The function's code and everything it reads that is not an argument ([below](#what-goes-into-the-state)). |
| `dynamic` | What the `dynamic_depends_on=` resolvers returned for this call; empty without them. |
| `args` | The arguments, hashed by content ([below](#how-arguments-are-hashed)). With `ignore=` or `cash.Ignore`, all but the ignored ones; with `key=`, what the key function returns ([below](#when-you-choose-the-arguments)). |

## What goes into the state

<!-- claim: cash/decorator/runtime.py:KeyBuilder.build @89847a2a, cash/dependency_state.py:DependencyStateHasher.compute @1738c84b, cash/decorator/closure_fold.py:HelperIdentity._captures_of @0036405f, cash/decorator/global_values.py:GlobalValues.code_ref_part @b57d3588, cash/decorator/code_args.py:CodeArgs._installed_code @22036f9e, cash/jit_functions.py:jit_options @0603176f -->
The state starts from source code and then folds in, on every call, each input
that can change the result without changing an argument:

| Folded in | Detail |
|---|---|
| The function's source | Parsed and rendered back (`ast.unparse`) without docstrings (code that reads one at run time, through `__doc__` or `inspect.getdoc`, keys the docstrings it reaches as data), so comments, blank lines, indentation, quote style, trailing commas, redundant parentheses and line breaks do not count: running `ruff format` or `black` keeps the cache. `# @cash:` directives count, except the waivers: a `# @cash:assume-safe` comment and a `with cash.assume_safe():` wrapper (not the code inside it) are dropped, so adding or removing one keeps the cache. A function with no readable source (`python -c`, a `python - <<EOF` heredoc, `exec`) is keyed by its bytecode, and its helpers and globals are found from the names that bytecode looks up. |
| Helpers it calls | Followed transitively through your own modules (an editable install counts) and the package the cached function itself is in, wherever it is installed; any other installed package is where it stops, your team's own included when it is installed without `-e`. A function of a compiled extension built in your project (`build_ext --inplace`) is keyed by the content of its built file; a Cython function is keyed instead by the Cython code it can reach (its own block, the functions and classes it names, the module header and directives, the `.pxd`/`.pxi` files and the build configuration), so an edit to another function of the same `.pyx` does not re-run it. With `cdef extern`, extra `sources` or compile flags, or a `.pyx` newer than the build, the built file is keyed; a file newer than the build whose content (a build configuration's without its metadata) is what it was when cash last saw that same build with every file older than it is not a reason to, so a version bump an incremental build skips keeps the key. A numba-compiled function (`@njit`, `@jit`, `@vectorize`, `@guvectorize`, `@cfunc`, `@stencil`) is keyed as the Python function it compiles, followed like any other helper, plus the options it was compiled with (`fastmath`, `error_model`, `parallel`, its `locals` types, a declared signature or layout, a stencil's mode and options, but not `cache`), whether it is called by name, through its module, held in a global or passed as an argument. `depends_on=` adds more. |
| Classes its code reaches | Classes it constructs, names or annotates, transitively. For a cached method: the class-level code and constants it reaches. For every class of yours it reaches (also as `module.Class`, or through an instance): its class attributes, re-read on every call (an Enum's member values, a namedtuple's fields and defaults), and the module globals its functions read, inherited methods, properties and `__init__` included. A class attribute the class's own code writes (a counter, a registry) is state, not an input, and is left out. |
| Module globals it reads | Data globals read by the function or a helper: a threshold, a config dict, and an attribute read through a module however it is spelled (`conf.RATE`, `pkg.conf.RATE`, `m = pkg.conf; m.RATE`). Modules, functions and classes are tracked as code instead. A name bound to a module (`FFTLIB = numpy.fft`), read directly, through a helper that returns it, as `settings.BACKEND`, from a closure, a function attribute or a table, is keyed by the module's import name (plus its file for a module not importable by that name), so switching it to `scipy.fft` recomputes; a lazily loaded module keys the same before and after it loads. A name bound to a class or to a library or builtin function (`DTYPE = np.float32`, `AGG = sum`, `E = ValueError`), read directly, as `settings.AGG` or from a closure, is also keyed by what it names, so changing it to `np.float64` or `max`, in the file or while the program runs, recomputes. So is a function or a class of yours held inside a data global, a class attribute, a closure or a `functools.partial`, in a dict, a list or an object's attribute (`CFG = {"b": Box(lambda x: x + 1)}`, `REG = {"double": Double}`): editing it recomputes. |
| Closures, defaults, a bound method's instance | The values a closure captured, the cached function's own and those of a helper a factory made (`score = make_scorer(weights)` over an array, a data frame or a model it calls methods on); a captured module: its name and the code of the functions and classes read from it. Parameter defaults by value (a function default also by the globals it reads: `fn=lambda v: v + K`), data stored on a function (`scale.k`), and the `self` of `cash.cache(obj.method)`. |
| What a callable was built with | The arguments of a `functools.partial`, a factory closure's values, an `operator.itemgetter` key, the attributes of your class's callable instance, a bound method's instance, a function's defaults and the data stored on it (`scale.k`), and what a `functools.wraps` or `functools.lru_cache` wrapper wraps. One rule reads all of it, to any depth (a closure over a closure, a partial of a bound method, a list of them), wherever the callable is held: passed as an argument, alone or inside a list, dict or object; captured by the cached function, by a helper or by a decorator; a module global or an entry of a table; a parameter default; or itself passed to `cash.cache`. State the callable changes itself is left out, so that it does not move the key on every call: an attribute its own code assigns (`wrapper.calls += 1`), a captured dict it fills, and the instance behind a method that only collects output (`results.append`, `log.info`). A value among these that cannot be hashed makes the call run uncached with [KEY-UNHASHABLE-CAPTURE](../warnings.md#key-unhashable-capture); where the callable is a module global, the value is left out, the call is still cached and [KEY-UNHASHABLE-GLOBAL](../warnings.md#key-unhashable-global) says so. |
| Code passed as an argument | A class or function passed in is keyed by its code, not its name, so editing a schema class you pass recomputes. A decorated function is keyed by the function and every layer its decorators wrap, and a class or function by the code of the classes and functions its code names, transitively. So is one held in an argument or a data global, however deep: an instance's attribute, a list of steps, a transformer inside a library pipeline (a library object is only searched for your code; its own state is not keyed this way, and loggers, streams, threads and locks are not searched). So is code your project installs on a library class and the function reaches by name: a pandas accessor (`register_dataframe_accessor`, `register_series_accessor`), a polars namespace, a function patched onto the class (`pd.DataFrame.report = report`), and the globals that code reads. On pandas' and polars' frame, series, index and expression classes it is keyed wherever the frame comes from (an argument, a list or object holding one, a subclass, a frame read in the body); on another library's class, when an argument is of that class. A value a [registered hasher](../tutorials/feature-guides/custom-hashers.md) keys is not searched. What that code reads is keyed as the function's own reads are: the globals it and its helpers read, and what the callables it calls were built with. |
| The `key=` function | Its code, the code it calls and the globals that code reads, as for code passed as an argument ([below](#when-you-choose-the-arguments)). |
| Files named in `file_depends_on=` | The names only; their content is checked on lookup ([Files](#files)). |
| Environment reads | A digest of each `os.getenv("NAME")`, `os.environ["NAME"]`, `"NAME" in os.environ` or working-directory (`os.getcwd()`, `Path.cwd()`, `os.path.abspath(p)`) value the function, its helpers or the cached functions it calls read with the name written out. A new value is a new entry. |
| The random seed | For a function seen drawing from the global `random` or `numpy.random` stream: which seed is in force. In a notebook that is the seeding statement. In a script it is where the seeded stream stands at the call, for a `random.seed()` or `np.random.seed()` made at any time before it, by the caller too (module level, or an outer function before it calls this one), and before `import cash` too: numpy's stream shows a seed set before cash watched it, and for `random` cash reads the lines of the script (or the notebook cells) that ran before `import cash`. Re-seeding recomputes, and two draws in a row under one seed are two entries. |

<!-- claim: cash/decorator/globals_fold.py:GlobalsFold.fold_read_globals @cb57665a -->
Two limits. A global that cannot be hashed (a live connection, an object
holding a lock) is left
out with a [`KEY-UNHASHABLE-GLOBAL`](../warnings.md#key-unhashable-global)
warning.
<!-- claim: cash/decorator/global_values.py:GlobalValues.carried_global_hash @7c01ff48, cash/decorator/global_values.py:GlobalValues.carried_state_digest @c837fc0f -->
So is what a callable global carries: for `GET_OBJECT = s3.get_object`,
`PLOT = ax.plot` or `SUBMIT = pool.submit` the object the method is bound to
cannot be hashed, so the call is keyed by the method's name alone and the
warning names what was left out. And reachability is static: code picked at run time, from a dict or
through `getattr`, is not in the key. The call is
cached on a record of the code it ran, checked before each hit; where that
record cannot be checked it runs uncached with a
[`KEY-UNTRACKABLE-DEP`](../warnings.md#key-untrackable-dep) warning. Name such
code with `depends_on=[...]` to key it directly.

<!-- claim: cash/decorator/key_values.py:SYNC_TYPES @fe64ee04, cash/decorator/hit_memo.py:_LOCK_TYPES @41307b73 -->
Locks carry no data: cash assumes a `threading.Lock()` or `threading.RLock()`
holds nothing a result is computed from. One that a global, a capture, a
default or a class attribute holds is keyed by its type alone, so holding
it, or swapping it for another lock of its type, changes no key. Rebinding
the name or attribute is still noticed, as any rebinding is, and the state
a key reads is still remembered across calls that reach a lock
([A hit met again](#a-hit-met-again)). A lock inside a value cash pickles
(an object holding one as an attribute) still leaves that value unhashable.

A library's settings are not in the key: a library is keyed by its
installed version. Each call records, as its body
runs, the settings the code it ran read: an attribute chain from a module
global that ends on plain data (`sc.settings.n_jobs`, also through a
property of a settings class's metaclass; pandas' options; through a
`threading.local`, as the calling thread sees it: sklearn's `set_config` and
`config_context` dict, and a thread that has not set it yet reading as
sklearn's defaults), the value of a `ContextVar` (NumPy's print options, one of
yours), NumPy's error handling, `decimal`'s context and the locale, what a
getter of a process setting answers (`sys.getrecursionlimit()`, the count
`atexit._ncallbacks()` gives, `socket.getdefaulttimeout()`,
`gc.get_threshold()`, `threading.stack_size()`, a signal handler, a resource
limit, the umask, the time zone `time.strftime` and `time.localtime` answer
by), an object the body finds by a lookup as it runs, with its state
(`logging.getLogger("app")`, which a later `setLevel` changes, or
`logging.root`: what a call of your code returns, or a module attribute it
reads, when it pickles as the lookup that finds it), and an attribute of a
library's class a method of it reads off `self` or `cls` (`Model.scale = 5`
set by your script before the call): an atom, an enum member or a tuple of
them (a list, dict or set on a class is left out, most often a cache its
methods fill). The entry keeps
them, and a lookup in any process serves it only while each reads the same
(a miss says `library setting changed`). Each is kept as the call first
read it: a cached function served inside the call brings its settings too,
except one the call had read itself before and then changed around it
(sklearn's `_fit_context`, which runs a `fit` inside
`config_context(skip_parameter_validation=True)` and puts it back), which
is checked on the value the call entered with. What library code hands
back to cash itself is not something the body found: a nested cached call
entered from inside a `with` block runs through the same
`contextlib` `__enter__` the body did. A body that is itself a library's
function (`cash.cache(lib.f)`) finds what its callees return as a body of
your own does. A `ContextVar` holding something
other than plain data, an object found by a lookup that cannot be read, or the
umask where it cannot be read without setting it cannot be compared, and the
call runs uncached with a
[`KEY-LIBRARY-STATE-UNREAD`](../warnings.md#key-library-state-unread)
warning. Not seen: a setting held as an object or a function (a formatter
callback), one read through a method (`options.get("x")`), and anything with `CASH_TRACE=0` or in a
coroutine function, whose bodies are not recorded; the first such call
stored says so once per process, whatever its code calls (a library reached
through an argument, as in `df.to_string()`, is named nowhere in it), with a
[`KEY-LIBRARY-STATE-UNSEEN`](../warnings.md#key-library-state-unseen) warning.

<!-- claim: cash/decorator/rng.py:RngWatch.fold_rng_epoch @ce63bf83 -->
An unseeded draw is not a change. The first value is stored and returned on
every later call, with a [`RANDOM-UNSEEDED`](../warnings.md#random-unseeded)
warning; `allow_random=True` accepts that on purpose.

## How arguments are hashed

<!-- claim: cash/decorator/arg_hashing.py:ArgHasher.hash_payload @105c020f, cash/decorator/arg_hashing.py:ArgHasher._nested_hasher @d8a24e36 -->
Each argument is fingerprinted by the first rule that applies:

1. A hasher you registered with `cash.register_hasher(T, fn, override=True)`.
2. The value's
   [`__cash_key__`](../tutorials/feature-guides/custom-hashers.md#cash-key)
   method, when its class has one and no hasher is registered for it: what it
   returns, with the class's name and the method's code.
3. A built-in content hasher: pandas, geopandas, numpy, polars, pyarrow,
   modin, dask and scipy.sparse values are hashed by content
   ([the table](cache-keys-and-lineage.md#hashing-values)). An xarray array
   or dataset, a pandas index and a pint quantity are keyed by content too,
   inside the canonical form.
4. An identity tag cash keeps current, such as the one a `frozen=True`
   cached function puts on its result.
5. A hasher you registered without `override=True`.
6. For a lambda or a closure of yours, which pickle cannot write, its name;
   its code, the globals that code reads and the values its closure captured
   are keyed with the state, as code passed as an argument.
7. For an `object()` or an instance of an empty marker class (a flag value
   such as `MISSING = object()`), the name of the module global or class
   attribute that holds it. Such a value holds nothing to read, and code
   tells two of them apart with `is`, so pickled they would key alike. One
   that no name holds, passed as an argument, makes the call run uncached
   with [KEY-UNHASHABLE-ARG](../warnings.md#key-unhashable-arg); deeper, in
   a list or in the state of another object (a private `self._token =
   object()`), it is pickled as before, alike with any other. A class with
   methods of its own is not a marker: its instances key by their class and
   state.
8. The pickled value, in one canonical form: sets in sorted order, every
   container tagged with its type. The numbers in a set (and tuples of
   them) also key by the order they iterate in, where that is not their
   sorted order, since `list(s)` and `s.pop()` read it; strings key alike in
   any order, as `PYTHONHASHSEED` picks theirs per process.

In a notebook, a value a statement bound to a name is keyed by these same
rules, so an equal object made in another cell shares the entry. Only when
step 8 cannot pickle it (it holds a lock, say) does the lineage tag of the
statement that made it stand in for it.

<!-- claim: cash/kept_state.py:chooses_its_state @2d177a27, cash/kept_state.py:left_out_attrs @fea60e7c -->
A class of yours whose own `__getstate__`, `__reduce__` or `__reduce_ex__`,
or a reducer registered for it with `copyreg.pickle`, leaves instance
attributes out of what it pickles (a precision, a device, a lock) is keyed
with those attributes too, since its methods may still read them. That holds
for attributes in `__slots__` and for one saved under its name with another
value (a portable default in place of the live setting). One that cannot be
pickled, such as a lock, is keyed by its type; one that holds the object
leaving it out is keyed by its content, as pickle stores the cycle. A
library's class is keyed by what it pickles.

<!-- claim: cash/kept_state.py:logger_state @37d45541, cash/kept_state.py:_handler_state @bebe7d1f, cash/kept_state.py:_stream_key @8b5b191e, cash/kept_state.py:_held_key @65285c6c, cash/kept_state.py:_formatter_state @84fd1c86, cash/tracking/reference_states.py:_describe @c8b61130, cash/kept_state.py:_own_attrs @64878fb5, cash/kept_state.py:_reduce_by_reference_for_key @62e37a1b, cash/kept_state.py:stands_by_reference @930b26cd -->
An object that pickles by reference, by its name or by a call that looks it
up (a logger pickles as `getLogger(name)`), is keyed with the attributes it
holds, as a pickle by value would hold them, in an argument and in a global
the function reads: `log.setLevel(10)`, or
`logging.getLogger("app").setLevel(10)` anywhere, changes the key of a call
given a value holding `log`. One that cannot be pickled, such as a handler
holding a lock, is keyed by its type, as above. An object its class holds
under the same name (every logger's one manager, which holds every logger in
the process) is the class's, and left out. A cache the object fills as it
is read is part of its state, except a standard library logger's: it is
keyed by what its output follows (its name, level, parent, `propagate`,
`disabled`, filters and handlers, and `logging.disable`'s setting), and
the levels it notes as enabled when it logs are left out, so a call that
logs changes no key. Nor is the `_cache` dict a pandas object's `cache_readonly` properties
fill as they are read: a pandas 2 Index notes its lookup engine there on
the first column read, which keyed would change the key of a value holding a
frame whenever a call read a column of it. A standard library handler is keyed by its level,
formatter, filters and the file it writes to, by its name; a stream with no
name (an `io.StringIO`) by the very object, through a token new in each
session, so `handler.setStream(buf)` changes the key and an entry keyed on
one is not served after a restart. A handler or formatter of a class
defined elsewhere is keyed by its plain values (level, format, file name),
the code it holds by its type, and each other object it holds as that very
object: one set to write elsewhere changes the key, records it gathers do
not. A handler that holds
each record it handles (a `MemoryHandler`'s buffer, a `QueueHandler`'s
queue) changes the logger with every record logged: a call that logs to it
runs every time, and the reason given names the handler. A subclass of `logging.Logger` defined elsewhere is keyed
by all its attributes.
Functions, classes, modules and bound methods are pickled by name with
nothing of their own to add; their code and attributes are keyed where they
are read.

Inside a list, tuple, set or dict argument, a value a registered hasher, a
`__cash_key__` or a built-in content hasher covers is hashed by it too;
everything else is pickled, a lambda or a closure of yours keyed as at the top
level. A numba-compiled function is keyed by the name of
the function it compiles and its compile options, as a function is by its
name; the code of either is keyed with the state, as code passed as an
argument.

<!-- claim: cash/canonical_form.py:holds_content_data @05164cfb, cash/decorator/arg_hashing.py:ArgHasher._memo_content_digest @482746c6 -->
An object that holds frames, arrays or tables, directly or in a list, tuple or
dict attribute, is keyed part by part rather than pickled whole: each frame
by its content, the rest as pickle would store it. That happens when it holds
a frame cash can check for changes (below) or an array, frame or table of
1 MiB or more; an object holding only small ones, such as a fitted
scikit-learn model, is pickled whole, which is faster. Under pandas 3, a frame
cash has already hashed is checked for changes instead of read again, so a
repeat call on an unchanged object costs milliseconds however large its
frames are, also when other frames share its data, and a new frame made from
one (`df.assign(p=...)`) reads only its new columns. A frame whose memory can
be written without pandas noticing is read in full every time: one built with
`copy=False` (or `index=`) over a numpy array you still hold, one from
`read_parquet` (its memory belongs to Arrow), and one with nullable columns.
A categorical column is checked like any other; one you wrote through an
array pandas handed you (`s.values`, `s.array`, `pd.Categorical(s,
copy=False)`) is read again on the next call.

<!-- claim: cash/canonical_form.py:_object_steps @83b03d05, cash/canonical_form.py:SORTED_SET_MIN == 256 -->
A frozenset of 256 or more numbers, strings and bytes is put in its sorted
order once and recognised after that for as long as it exists, so a repeat
call with a big frozenset costs milliseconds; a set, or a frozenset holding
anything else, is sorted on every call.

Content comes before any in-memory tag, so a stored entry is still found after
a restart. Equal values share a key, but the type counts: `[1, 2]` and
`(1, 2)`, or `0.5` and `np.float64(0.5)`, are separate entries. So does a
dict's order, which code can read (`pd.DataFrame(d)` orders its columns by
it): `{"a": 1, "b": 2}` and `{"b": 2, "a": 1}` are separate entries, and so
are `**kwargs` passed in two orders. Named arguments share a key in any order.
One list held twice is not two equal lists either: `[[0] * 3] * 3` repeats
one row, and a write to it shows in every row, so it keys apart from a
3x3 grid of separate rows. The same goes for a list, dict, set or array
that two arguments, or two records of one argument, share. Which strings,
dates or numbers are one object never matters: they cannot be written into,
so a config parsed from JSON hits the equal one written as literals.
[Custom hashers](../tutorials/feature-guides/custom-hashers.md) covers
registration.

## When you choose the arguments

<!-- claim: cash/decorator/runtime.py:KeyBuilder.build @89847a2a, cash/decorator/arg_key.py:keyed_arguments @2ce02f52 -->
`ignore=`, a `cash.Ignore` annotation and `key=` change only the `args` part.
The call is first bound to the signature with its defaults filled in. Ignored
parameters are then dropped; a key function is called with the bound
arguments, and its return value is hashed by the rules above as the one
argument. The code the arguments carry (a class or function passed in, the
methods of a parameter object) goes into `state` from the real arguments
under `key=`, and from what the key function returned on top; under
`ignore=`, from the parameters that are left. A call that does not bind to the signature
keeps every argument.

<!-- claim: cash/decorator/runtime.py:KeyBuilder._fold_key_function @525ac2db -->
The key function itself goes into `state`, as a function passed as an
argument does: its code, the code it calls and the globals that code reads,
and what it holds: the values it captured, its defaults, or a callable
object's state.
The argument-mutation check after a miss still hashes every argument, and
the entry records that hash, so `explain()` can say when a hit was matched by
`key=` or ignored parameters. The contract is in the
[decorator guide](../decorator.md#leaving-arguments-out-of-the-key).

## When there is no key

<!-- claim: cash/decorator/runtime.py:KeyBuilder.resolve @3e7101e2 -->
If any part of the key cannot be built, the call runs uncached and cash warns.
It never caches under a partial key. The usual causes:

- an argument that cannot be hashed, such as a generator or a lock, or one
  nested too deeply to key, such as a very long linked list
  ([`KEY-UNHASHABLE-ARG`](../warnings.md#key-unhashable-arg));
- a parameter default that cannot be hashed
  ([`KEY-UNHASHABLE-DEFAULT`](../warnings.md#key-unhashable-default));
- a `key=` function that raised
  ([`KEY-FUNCTION-RAISED`](../warnings.md#key-function-raised));
- a registered hasher that read an iterator argument, leaving the body an
  emptied one (a `key=` function reads a copy of it, and a generator is
  read once into a copy for the hasher and one for the body, so the body
  gets every item)
  ([`KEY-ITERATOR-CONSUMED`](../warnings.md#key-iterator-consumed));
- any other failure while building the key
  ([`KEY-BUILD-FAILED`](../warnings.md#key-build-failed)).

A call that hands the function one of your functions that changes state when
called also runs uncached, before any key is built: a hit would skip that
change ([`IMPURE-HANDED-CALLABLE`](../warnings.md#impure-handed-callable)).

## Files

<!-- claim: cash/decorator/file_deps.py:FileDeps.fold_declared_files @3db80a70, cash/tracking/file_dep_snapshot.py:file_dep_is_fresh @627feb62 -->
A file the body reads through a tracked reader, and every file named in
`file_depends_on=`, is recorded with its content hash when the entry is
written. Before a stored value is returned, each file is checked; if one
changed, the call recomputes and the entry is rewritten. Which readers are
tracked, and how the check works, is under
[what counts as a change](invalidation.md#what-counts-as-a-change).

File content is checked, not keyed, so each call has one entry. Switching a
data file between two versions recomputes on every switch, while switching
code between two versions hits, because code is in the key. A URL given to
`file_depends_on=` is treated as a missing local file; use
[`RemoteFileDataSource`](../tutorials/feature-guides/custom-file-sources.md)
for remote files.

## Side effects

On the first call, the decorator reads the function's source. It warns about
side effects and still caches:

- a file write, a POST or a database write warns
  [`IMPURE-SIDE-EFFECTS`](../warnings.md#impure-side-effects), and a hit
  skips the effect;
- a network or database read warns
  [`KEY-NETWORK-READ`](../warnings.md#key-network-read), which `ttl=`
  silences;
- a clock read or a fresh UUID warns
  [`KEY-AMBIENT-READ`](../warnings.md#key-ambient-read).

<!-- claim: cash/decorator/runtime.py:CallRunner._refuse_registries @631605a3, cash/tracking/process_registries.py:changed @bd470262, cash/tracking/process_registries.py:waive_since @d2426c38, cash/effect_observer.py:EffectObserver.open_waiver @e8019660 -->
While a miss runs, cash also compares the settings the process keeps
outside any variable, such as NumPy's error handling and print options, a logger's
level, handlers or filters, the warnings filters and how warnings are shown,
the interpreter's hooks and `sys.setrecursionlimit`, `sys.path`, `atexit`
and `signal` handlers, `copyreg`, the working directory, the environment,
matplotlib's `rcParams`, `decimal`'s context, the day `calendar` starts a
week on (`calendar.setfirstweekday`) and the local time zone (`time.tzset`).
A call that changed one is not
stored, and the function runs every time from then on, with an
[`IMPURE-OBSERVED-EFFECTS`](../warnings.md#impure-observed-effects) warning:
a hit, or a new process, would leave the setting unmade.

<!-- claim: cash/tracking/process_registries.py:changed_by @4e1146d2, cash/decorator/runtime.py:CallRunner._refuse_registries @631605a3 -->
While other threads are running, cash first asks which thread made the
change. A write to the environment, `atexit.register`, `codecs.register` or
`sys.addaudithook` is counted per thread: one made by another thread is not
the call's, and the call is stored. The other settings do not show who
changed them, so the first such call is only left unstored
([`STORE-STATE-CHANGED`](../warnings.md#store-state-changed)); a change
during the next call that runs the function too counts as the function's
([Threads and processes](../tutorials/feature-guides/thread-safety.md#what-threads-share-and-what-each-call-keeps)).

<!-- claim: cash/decorator/class_writes.py:candidates @2e821727, cash/decorator/class_writes.py:changed @b243ace2 -->
It also reads what each of your classes the call can reach binds (those
in the module globals and closures of the functions it runs, and the
classes of its arguments). A call that bound one of their attributes to
another object (`Cfg.items = Cfg.items + [x]`, `Cfg.count += 1`, an equal
new list), bound a new one or deleted one is not stored, with an
[`IMPURE-SCOPE-MUTATION`](../warnings.md#impure-scope-mutation) warning:
plain Python leaves the class holding the new binding, a hit would not.
Dunder names (`__slotnames__`, which `copy` caches on a class) are left out.

The waivers that accept a file write accept such a change too, with the
same reach. `# @cash:assume-safe` on a line waives the changes that line
makes, including in the functions it calls. On the `def` line it waives
every change the function makes. A `with cash.assume_safe():` block waives
the changes made while it runs. The call is then stored, and a hit skips
the change. A change made outside every waiver still keeps the call from
being stored, and so does a waiver around the call of the cached function:
a waiver is the function's own word, written in its code or a helper's.
`@cash.cache(assume_safe=True)` waives every change the function makes. In
a notebook, `# @cash:assume-safe` on the statement that changes a process
setting caches it
([what gets cached](../notebook_caching_api.md#what-gets-cached)).

<!-- claim: cash/decorator/runtime.py:CallRunner._carries_waiver @be3d8620, cash/effect_observer.py:WaiverTrace.begin @1b84d2c0 -->
A comment on a line, or on the `def` line of a helper, is seen as the line
runs: a miss of a function whose code, or a helper's that cash follows,
carries the comment runs those functions under `sys.settrace` on its
thread, alongside any trace function already set. A helper cash does not
follow (one picked at run time) may run untraced, so a comment inside it
may not waive a process setting; a comment on the line that calls it, or a
`with cash.assume_safe():` block around the call, does.

<!-- claim: cash/decorator/purity_checks.py:PurityChecks.surface_purity @045afef4 -->
One case is not cached: a body that picks code from a run-time value
(`eval`, `exec`, `getattr(obj, name)()`, `importlib.import_module`) runs
uncached with [`KEY-UNTRACKABLE-DEP`](../warnings.md#key-untrackable-dep),
because cash cannot tell when that code changes. A lookup by
name (`getattr`, `import_module`, `__import__`) is the exception: the call is
keyed as usual, its body runs under `sys.monitoring`, and the entry keeps a
record of the functions that ran and what each lookup found, which is checked
again before a hit is served. So does a call to a helper
-- or a class -- that `exec` or `eval` built from a string into a namespace
of no module (`ns = {}; exec(open("rules.txt").read(), ns)`): its text is
data the program read, not a source file. One the cached function captures
in a closure is keyed by its compiled code instead.
The [decorator guide](../decorator.md#side-effects) covers
`assume_safe`, the `# @cash:assume-safe` line marker and the
`with cash.assume_safe():` block.

## Storing and returning

<!-- claim: cash/decorator/store.py:ResultStore.store @68588b08 -->
A result is written to the RAM tier and to disk, however cheap it was (a big
one to disk alone, and one holding 1 MiB or more of arrays to disk first and
to the RAM tier on its first hit), unless a tier's size cap refuses it or a source it depends on cannot be pickled or
recorded; see
[where results are stored](../decorator.md#where-results-are-stored). A hit returns a copy rebuilt from the
stored bytes, not the object the first call returned, and it does not replay
the body's `print` output. A `frozen=True` function's hit hands back the
object the last hit returned while it is proved unchanged
([`frozen=`](../decorator.md#frozen-and-large-arguments)).

In a notebook, a statement that calls a decorated function shows that call's
hits and misses on the statement's badge; see
[the notebook path](notebook-path.md#decorated-functions-inside-a-cell).

## A hit met again

With the C extension, cash remembers each hit it serves and serves the same
call again without building the key: about <!-- docnum:cc_cash_small_hit -->0.96 µs<!-- /docnum -->
instead of about <!-- docnum:cc_cash_small_first_hit -->609 µs<!-- /docnum -->
([measured](../benchmarks.md#per-call-of-a-decorated-function)). It does so only while nothing the key reads has
changed, which the interpreter's watchers report as it happens: the
function's code, defaults and closure, the globals, classes and helpers it
reads, a list or dict argument edited in place, cash's settings and
registrations, and the stored entry itself. A `ttl` and the files the
function read are checked on every call, as on any hit. `cache_info()`, the
call log and the warnings count such a hit like any other.

A call is keyed in full, as above, when:

- an argument is not a number (a NumPy number such as `np.int64(3)`
  counts), string, bytes, `None`, a tuple, or a small list or dict of
  these, nor a large list or dict the extension already watches;
- what the key reads holds a value no watcher covers: a list or set global,
  an instance of your own class, a random generator, an environment variable,
  a data source;
- the function is `async`, or uses `key=`, `ignore=` (or `cash.Ignore`), `dynamic_depends_on=`,
  `file_depends_on=` or a seeded random generator;
- it runs inside another cached call or a tracked notebook statement;
- it missed since it was last met, or a cached function it calls did.

Set `CASH_HITPATH=0` in the environment to turn this off.
`CASH_HITPATH_VERIFY=1` builds the key behind every such hit as well and
raises if the two differ; it exists to test cash itself.

A call keyed in full still reuses part of the work: the code segment of the
key (the function's code, its helpers' and cached callees', the globals,
captures and defaults they read) is remembered per function and reused while
the same watchers show nothing it reads moved and cash's own state it reads
(registrations, pins, learned mutations, settings) is unchanged. That holds
for a function with ignored parameters or a `key=` function too, as the
segment reads no argument; the `key=` function runs, and its code and the
globals it reads are folded, on every call. A segment
that read the random seed state or an environment variable is not
remembered. Which installed libraries the call reaches, and their
versions, are remembered with a segment and served with it, and worked out
again once a module is imported, replaced or reloaded.
<!-- claim: cash/decorator/key_values.py:left_out_whole @78b8afc2, cash/decorator/hit_memo.py:_Scan.global_value @db3de99d -->
A global the key leaves out because its object holds a lock among its
attributes ([above](#what-goes-into-the-state)) is watched only for what
keeps it out: which object the name holds, its class and its attributes.
Of what those attributes hold, only the code the key's own walk finds in
the object (a function kept in a list or a `threading.local`) is followed:
the walk runs again before every reuse, and a segment whose found code
changed, or whose code or the globals it reads moved, is folded again.
Data the object holds is not looked into, as the key reads none of it, and
the [`KEY-UNHASHABLE-GLOBAL`](../warnings.md#key-unhashable-global)
warning stands for a reused segment as for a fresh one. Not while a hasher
is registered, which may read what the object holds. `CASH_STATE_MEMO=0` turns this off; `CASH_STATE_MEMO_VERIFY=1`
(or `CASH_HITPATH_VERIFY=1`) folds the segment again behind every reuse and
raises if the two differ.

The same watchers stand behind what a class folds to: the code an
argument's class carries and what that code reads, and the digest of a class
a call's trace names. Each is remembered per class while nothing the class
holds or reaches moved; data the watchers cannot see (an instance held in a
class attribute) is read whole again before each reuse. A class whose code
reads data bound to a variable of `__main__` (a notebook's or a script's
namespace) that only such a read could watch is folded every time instead:
the memo would hold that data, and the notebook, which counts a variable's
holders before it stores a statement that changes it, would count the memo
as one. `CASH_CLASS_MEMO=0` turns this off; `CASH_CLASS_MEMO_VERIFY=1` folds again behind every reuse.

## Related

- [`@cash.cache` guide](../decorator.md): every parameter, with examples.
- [Knowing when to recompute](invalidation.md): which changes make a call
  recompute.
- [Where your cache lives](storage.md): where results are written and how
  much is kept.
- [Seeing what cash did](inspecting.md): `explain()` and `cache_info()` for a
  call.
