# Knowing when to recompute

!!! info "Applies to: both paths"
    Anyone who wants to know which changes make cash recompute, and how it notices them.

cash recomputes when something it tracks has changed since the result was
stored. This page lists what it tracks and how it checks. What it does not
see is listed per path:
[Known limitations of `@cash.cache`](../decorator-limitations.md) for the
decorator, [Writing cache-safe cells](../known-limitations.md) for notebooks.

## What counts as a change

=== "Decorator"

    A call recomputes when any of these changed:

    - **Its code:** the function's source, the helpers and classes it reaches,
      the module globals it or its helpers read, captured values and defaults.
      [What goes into the state](decorator-path.md#what-goes-into-the-state)
      has the full list.
    - **Its arguments**, compared by content.
    - **A file it read**, or a file named in `file_depends_on=`
      ([files](#files), below).
    - **An environment variable it reads** by name, or the working directory
      it reads (`os.getcwd()`, `Path.cwd()`, or `os.path.abspath` /
      `Path.resolve()` on a path that may be relative).
    - **The random seed in force**, for a function that draws from a global
      random stream.
    <!-- claim: cash/decorator/library_reads.py:fingerprint @9946acbe, cash/decorator/warning_state.py:holds @5f6685de, cash/kept_state.py:logger_state @37d45541 -->
    - **A library setting the call read**:
      `sklearn.set_config(...)`, `pd.set_option(...)`, `np.seterr(...)`, a
      `ContextVar`, an attribute your program set on a library's class
      ([details](decorator-path.md#what-goes-into-the-state)).
    - **The warnings filters and display hooks**, for a call that warned
      when it ran. A call that never warned is served under any filters.
    - **A logger held by an argument or a global it reads**, by its level,
      handlers and filters. A call that only logs changes nothing.
    - **Its age**, when `ttl=` is set and the entry is older.

=== "Notebook"

    A statement recomputes when any of these changed:

    <!-- claim: cash/notebook/held_modules.py:held_module_parts @ce3d3076, cash/notebook/held_modules.py:held_data_part @7f1477b6, cash/notebook/held_functions.py:held_notebook_code @8761da44, cash/notebook/ipython/autoreload_hook.py:in_place_reload @1a058feb -->
    - **Its source.**
    - **An input's lineage**, which changes whenever anything upstream of that
      input changed ([below](#lineage-propagation)).
    - **A function or local module it calls.** An imported module of yours
      (outside the standard library, `site-packages` and
      [`--target` folders](../decorator-limitations.md#code-in-installed-packages)) is tracked as soon
      as a cell imports it (a cell that also loads an extension, such as
      `%load_ext autoreload` / `import mylib`, included), and cash reloads it
      in the kernel when you edit it. With `%autoreload` on, its reloads run
      before the cell, as in a plain kernel, and a module it reloads (one
      `%aimport` loaded too) counts as edited. A module cash has just
      reloaded is not reloaded a second time, and cash reloads it the way
      `%autoreload` does: an object made before the edit runs the edited
      methods and stays an instance of the module's class. Editing one function in a
      module re-runs only what uses that function. A statement that calls
      into objects of a class of your module uses the module however the
      objects were made: `[o.total() for o in orders]` after
      `orders = pickle.load(f)` runs again when `Order.total`, or a function
      of the module it calls, is edited, and when a cell changes the module's
      data those methods read (`mylib.K = 7`, `mylib.Order.scale = 7`). A reload puts the file's values back for what cells set on
      the module (`mylib.K = k`, `mylib.set_k(k)`, `mylib.CACHE.append(x)`;
      the same through a name holding what the module holds, such as
      `CONFIG["k"] = k` after `from mylib import CONFIG` or `cfg["k"] = k`
      after `cfg = mylib.CONFIG`; a bare decorator such as `@mylib.register`;
      an import of a module of yours that registers itself into it; a method
      of its class that stores on the class, such as `cls.k = k` or
      `type(self).k = k`). cash treats the module as a variable those statements changed in
      place, and the next cell you run rebuilds it from them as it
      rebuilds any variable: in notebook order, each with the inputs it had
      (the `k` it read, even if a later cell rebound `k`; a draw from the
      generator state it drew from). After a kernel restart a cell run on
      its own rebuilds it the same way. A setting is one whose code says so
      (`global K` in a function it calls) or one seen setting it when it
      ran (`globals()[name] = v`); cash keeps which statements those are for
      the next kernel. What `from mylib import ...` took from the module
      (`from_k`, `CFG`) sees its state too, so a cell reading `from_k(2)`
      is rebuilt with the settings above it. When no name in the notebook
      sees the module (it is set through another module), or cash cannot
      find the notebook, it warns instead
      ([`NOTEBOOK-RELOAD-STATE`](../warnings.md#notebook-reload-state)).
    - **The environment and the working directory, after a kernel
      restart.** A restart puts the environment variables and the working
      directory back as the kernel started with them. A statement above the
      cell that changed them when it ran (`os.environ["MODE"] = "b"`,
      `os.chdir(d)`, itself or in a function of yours it calls, defined in a
      cell or a module) runs again before a cell you run on its own, in
      notebook order. One you edited and have not run yet does not.
    - **A global that a called function reads**, even one bound below the
      statement.
    <!-- claim: cash/notebook/recorded_reads.py:imported_data_component @7e6ef452 -->
    - **The data of a local module it reads**, directly or through the
      module's functions and their helpers, a decorated function's body
      and the methods of your classes (`model.predict(2)`): `mylib.K = 7`,
      `mylib.CONFIG["k"] = 7` or `mylib.set_k(7)` in a cell above re-runs
      `mylib.from_k(10)`. A name a `from mylib import CONFIG` binds is
      that data too: a Run All after a cell changed `CONFIG["k"]` imports
      the changed dict, as a plain kernel does, and what reads `CONFIG`
      runs again. A function or an object of your class kept in that
      data (`mylib.REG["a"] = a`, `mylib.set_handler(H())`) counts by its
      code too, so editing its body re-runs the reader. A global that a
      function the statement calls changes itself (a counter) is left out,
      so the statement still caches.
    - **A file it or an input read** ([files](#files), below).
    - **An environment variable it reads** by name, in its own text or in a
      function or method of yours it calls, defined in a cell or a module.
    <!-- claim: cash/tracking/reference_states.py:changed @1949e458, cash/notebook/statement/processor.py:StatementProcessor._note_reference_states @2ffa23c8, cash/tracking/reference_states.py:for_call @0002ceab, cash/tracking/lookups_seen.py:_on_call @c61001a7, cash/tracking/lookups_seen.py:_note_reads @6a644eeb, cash/tracking/lookups_seen.py:_note_globals @77198b83, cash/tracking/lookups_seen.py:_warn_unseen_once @9e53c78b -->
    - **An object that pickles by reference** (by its name, as a logger
      pickles as `getLogger(name)`) held by a value it reads, or by a global
      a function it calls reads, or by a value it reads was made from. Its
      name finds it from anywhere, so `logging.getLogger("app").setLevel(10)`,
      in a cell or in a function, changes it without naming a variable. So is one it finds as it runs: one a call made
      by its code, or by a function of yours, returns, alone or inside a
      container or plain object (`logging.getLogger("app").level`,
      `lib.settings()["log"].level`), and one its code reads through a
      module: an attribute of the module (`logging.root`), of a class or an
      object it holds, or what a dict, list or tuple held there holds, at
      any depth (`logging.Logger.manager.loggerDict`,
      `mod.CFG["a"]["log"].level`). Where code decides what such
      an attribute is, it is followed: a property, method or
      `__getattr__` of yours reading an object or class a module holds has
      what that object or class holds looked through, and a library's
      property has what it returns checked; a chain going on past what
      compiled code decides runs every time. Where this cannot be watched,
      [NOTEBOOK-LOOKUPS-UNSEEN](../warnings.md#notebook-lookups-unseen)
      says so once
      ([what is not seen](../known-limitations.md#an-object-found-by-a-lookup-cash-does-not-see)).
      The entry keeps each such
      object's state as the statement found it, and is served only while
      each is the same; so is a call the call cache keeps. A statement or a
      kept call that changed one runs again the next time, as a hit could
      not change it again.
      <!-- claim: cash/kept_state.py:logger_state @37d45541, cash/kept_state.py:_handler_state @bebe7d1f, cash/kept_state.py:buffering_handlers @5989c5c5, cash/kept_state.py:_reduce_by_reference_for_key @62e37a1b -->
      A standard library logger's state is what its output follows: its
      name, level, parent, `propagate`, `disabled`, handlers (each with
      its level, formatter, filters and the file or stream it writes to,
      a stream with no name as that very object, so one set to write
      elsewhere changes the logger) and filters, and
      `logging.disable`'s setting. The levels it finds enabled as it logs
      are left out, so a statement that only logged changed nothing: run
      again, it is served. A logger whose handler holds each record (a
      `MemoryHandler`, a `QueueHandler`) changes with every record: a
      statement logging to it runs every time, and its reason names the
      handler.
    <!-- claim: cash/tracking/lookups_seen.py:_note_settings @9b2a8c7a, cash/tracking/lookups_seen.py:SETTINGS_MAPPINGS @aff05a26, cash/tracking/lookups_seen.py:noted @4c3f9627, cash/tracking/reference_states.py:for_call @0002ceab -->
    - **matplotlib's `rcParams`**, when its code, or a function of yours it
      calls, reads it through a module (`plt.rcParams["font.size"]`,
      `matplotlib.rcParams.get(...)`): the entry
      keeps its state as the statement found it, and is served only while
      it holds the same, however another cell set it
      (`plt.rcParams["font.size"] = 7`). So is the entry of a call of that
      function cash stores on its own: it holds what the statement around
      it noted, as the call began.
    <!-- claim: cash/notebook/shadow/__init__.py:Shadow._library_item @beac3c5b, cash/notebook/shadow/__init__.py:Shadow._library_now @3296947c -->
    - **A library setting its run read**:
      `sklearn.set_config(...)` or a `sklearn.config_context(...)` around
      it, `pd.set_option(...)`, `np.seterr(...)`, a `ContextVar`, an
      attribute your program set on a library's class. A setting changes no
      lineage of a name the statement reads, so
      `Y = StandardScaler().fit_transform(X)` or `s = df.to_string()` would
      keep its key; cash records the settings the library code it ran read,
      as for a `@cash.cache` call, and serves the entry only while each
      holds the value it was stored under. The badge says which one
      changed. A setting it did not read changes nothing, and neither does
      one the statement changed itself as it ran. Before Python
      3.12, or with `CASH_TRACE=0`,
      [KEY-LIBRARY-STATE-UNSEEN](../warnings.md#key-library-state-unseen)
      says once that these are not checked.
    - **Its age**, when a `ttl` applies. A statement that calls a
      `@cash.cache` function with a shorter `ttl` takes that shorter one.
    - **An in-place change** to a variable it reads
      ([below](#mutation-bumps-the-receivers-lineage)).

    <!-- claim: cash/tracking/function_tracker.py:FunctionTracker.check_and_reload_changed_modules @e28aabed, cash/notebook/ipython/cell_executor.py:CellExecutor._raise_failed_reload @c7525897 -->
    If an edited module no longer loads (a syntax error, or an error in its
    top-level code), the kernel still holds its old code, so cash runs
    nothing on it: every cell you run fails with the error a fresh import of
    the file gives, file and line included, until the module loads again.
    Only a cell of cash magics (such as `%cash_off`) and `!` shell commands
    still runs.

### Files

<!-- claim: cash/tracking/reader_patches.py:FileDependencyRegistry._initialize_defaults @30862715, cash/tracking/read_events.py:_is_read_mode @238e2cb8, cash/tracking/read_events.py:_os_open_reads @176ff7de, cash/tracking/read_events.py:_on_listing @218e8bfc -->
cash records a file when your code reads it through one of these:

| Library | Readers |
|---|---|
| built-in | `open()` in a read mode (`'r'`, `'rb'`, `'r+'`, `'a+'`), `os.open` with `O_RDONLY` (or `O_RDWR` without `O_APPEND`, `O_CREAT` or `O_TRUNC`), and `pathlib.Path.read_text()`, `read_bytes()`, `open()` |
| pandas | every `read_*` function |
| polars | `read_csv`, `read_parquet`, `read_json`, `read_ndjson`, `read_ipc`, `read_avro`, `read_excel`, and `scan_csv`, `scan_parquet`, `scan_ipc`, `scan_ndjson` |
| pyarrow | `csv.read_csv`, `csv.open_csv`, `parquet.read_table`, `parquet.read_pandas`, `parquet.ParquetFile`, `feather.read_table`, `feather.read_feather`, `json.read_json`, `orc.read_table`, `dataset.dataset`, `memory_map`, `input_stream`, `ipc.open_file`, `ipc.open_stream` |
| numpy | `load`, `loadtxt`, `genfromtxt`, `fromfile`, `memmap` |
| soundfile | `read`, `blocks`, `info`, and `SoundFile` opened to read (`'r'`, `'r+'`) |
| HDF5, netCDF, rasters | `h5py.File` and `tables.open_file` opened to read (`'r'`, `'r+'`, `'a'`), `rasterio.open` in a read mode, xarray's `open_dataset`, `open_dataarray`, `load_dataset`, `load_dataarray` and `open_mfdataset` |
| C libraries | on Linux and Windows, any file a C, C++ or Rust library opens itself through the C library (the [native file hook](../known-limitations.md#reads-through-a-loader-cash-cannot-see), on by default). Without the hook (macOS), `cv2.imread`, `netCDF4.Dataset`, DuckDB's file readers and GDAL through pyogrio, fiona or `osgeo.gdal` are not recorded: the call or statement warns [KEY-NATIVE-READ-UNSEEN](../warnings.md#key-native-read-unseen) and runs every time |
| others | `joblib.load`, `pickle.load` and `json.load` of an opened file, `sqlite3.connect` (a path or a `file:` URI; for a database in WAL mode, its `-wal` file too), and a library that opens your file with Python's `open()`, such as Pillow's `Image.open`, `openpyxl.load_workbook` or `scipy.io.wavfile.read` |
| directories | `glob.glob`, `glob.iglob`, `os.listdir`, `os.scandir`, and what lists through them: `Path.glob`, `rglob`, `iterdir`, `os.walk`, `Path.walk`. The directory, so a new or removed file counts |
| datasets | a directory, a glob or a list given to one of the readers above: every file in it (names starting with `.` or `_` aside), under linked sub-folders too, and each directory, so an edited or a new file counts |
| file metadata | `Path.stat`, `os.stat`, `os.lstat`, `os.path.getsize`, `getmtime`, `getctime` and the `stat()` of an `os.scandir` entry, called from your code rather than from a library's: the file, by content |
| existence checks | `os.path.exists`, `isfile`, `isdir`, `lexists`, `os.access`, and `Path.exists`, `is_file`, `is_dir`, and an `open`, `os.stat`, `os.lstat`, `getsize`, `getmtime`, `os.listdir` or `os.scandir` that fails because the path is not there: a path that was not there counts once it appears, whoever looked for it, and one your code found (a flag file, an output folder) counts once it is gone |

A reader counts however a script or a module of your code names it:
`pq.read_table(...)`, `from pyarrow.parquet import read_table`, or an alias
such as `reader = pl.read_csv`, also in a notebook cell, imported before
`%cash_on`, or from the submodule that defines it (`from polars.io.parquet
import read_parquet`). Wrapped in `functools.partial`, only the module spelling
(`pq.read_table(...)`) is seen.

<!-- claim: cash/tracking/file_tracker.py:FileAccessTracker.get_accessed_files @5c8d904e -->
A file opened for writing only (`'w'`, `'x'`) is not a dependency. A file
the code creates (or one in a folder it makes) and then reads counts only if
it is still there when the function or statement ends, with its content at
that moment: a scratch file it removes is not a dependency, a file it
downloaded and keeps is.

A library that opens the file in its own compiled code, not through Python's
`open()`, and is not in the table above, is not seen: editing the file keeps
the old result, with no warning. For a file read that way, name it with
`file_depends_on=` on the decorator, or see
[custom file sources](../tutorials/feature-guides/custom-file-sources.md).

<!-- claim: cash/tracking/file_dep_snapshot.py:file_dep_is_fresh @627feb62, cash/tracking/file_dep_snapshot.py:_note_settled @ec6408ac -->
When the result is stored, each file is recorded with its size, modification
time and a content hash. Before the result is reused:

1. A different size means changed.
2. If the size, the modification time (to the nanosecond), the file's identity
   and, on Linux and macOS, the inode change time all match, and the file had
   been left alone for ten seconds before it was hashed, it is unchanged and
   is not read.
3. Otherwise the content hash decides. A bare `touch` does not count as a
   change; a same-size edit within the same second does. A file hashed
   within ten seconds of being written is read once more after it has
   settled; when nothing moved, that check counts as its hash for step 2
   from then on, in later processes too.

A file that was read but cannot be stat'ed when the result is stored (a
permission error, a name the file system rejects) is recorded as never fresh:
the call recomputes each time rather than lose the dependency.

<!-- claim: cash/tracking/file_tracker.py:FileAccessTracker._digest_now @4364ed7d, cash/tracking/pending_digest.py:settle_before_write @e76c92c9, cash/tracking/file_tracker.py:BACKGROUND_DIGEST_MIN_BYTES == 4194304, cash/tracking/file_dep_snapshot.py:_remembered_digest @7327a95f -->
A file of 4 MiB or more that the function reads itself is hashed beside it:
the hash starts when the function opens the file, runs while it reads and
computes, and is waited for before the result is stored, or before anything
in the process opens the file to write. A file that had settled before it
was hashed has its hash kept in the cache directory under its size,
timestamps and identity, so a new process does not read it again while
those are unchanged.

Every file is hashed in full, whatever its size. The one edit the checks
miss is on Windows: a same-size write that puts the old modification time
back, or a write through `np.memmap` made in a process without cash, which
moves no timestamp (a file mapped to write where cash runs is read at every
check). See
[an edit that keeps the size and timestamps](../known-limitations.md#an-edit-that-keeps-the-size-and-timestamps).

In a notebook, a statement is checked against the files it read itself and
the files its inputs were built from, so a changed CSV invalidates the whole
chain that read it.

<!-- claim: cash/tracking/file_watch.py:FileWatch.current @2cd31e7a, cash/tracking/file_watch.py:FileWatch.record @158d090d, cash/notebook/run_memo.py:stats_this_run @24fad834, cash/tracking/file_watch.py:_VolumeChanges.add @bbc71473, cash/tracking/file_watch.py:status_line @05f76dc5 -->
In a notebook, cash also asks the operating system to report changes to each
folder holding a file it checked (inotify on Linux; on Windows one
`ReadDirectoryChangesW` per drive, from its root, so no folder of yours is
held open and you can rename or move any of them while the kernel runs).
Before each cell it takes the changes reported so far, and a
file whose folder reported nothing since its last check is not checked
again, nor is a path that was not there (one Python's imports looked for):
the cell below a read of thousands of photos does not look at each
photo before every cell. Any change in the folder (a write, a new, deleted or
renamed file, new attributes) makes cash check that folder's files again,
and so does a lost notification, or a folder whose path now leads somewhere
else. Files cash cannot rely on the notifications for are checked before
every cell as described above: on macOS, on a network drive or another
file system without local notifications, through a symbolic link, with a
second hard link, and past 8,192 watched folders. Set
`CASH_FILE_WATCH=0` to check every file before every cell. `cash info`
(`File watch`) and `%cash_status` (`file_watch`) say whether the watch is
on, and if not, why. What the
notifications miss is listed under
[a change no folder reports](../known-limitations.md#a-change-no-folder-reports).

## In a notebook

### Lineage propagation

Each variable's lineage hash encodes everything that fed into it
([the lineage chain](cache-keys-and-lineage.md#the-lineage-chain)). So if
`raw` changes, `clean`, `features` and `model`, built from it, all get new
lineages and miss, however many cells separate them.

<div class="cash-invalidation-playground" markdown="1">

| Cell | If you change `raw` | If you change `features` |
|---|---|---|
| `raw = pd.read_csv('data.csv')` | recompute | cache hit |
| `clean = raw.dropna()` | recompute | cache hit |
| `features = engineer(clean)` | recompute | recompute |
| `model = train(features)` | recompute | recompute |

</div>

### Upstream simulation

<!-- claim: cash/notebook/upstream/checker.py:UpstreamChecker.check_and_reexecute @d785b999, cash/notebook/upstream/simulator.py:NotebookSimulator.simulate_upstream @c003b00e -->
You edit cell 1, then run cell 3 directly. Before cell 3 runs, cash reads the
notebook's current cells and *simulates* the cells above: it computes, from
their code alone and without running them, the lineage each statement would
produce, and compares it with the lineage from the last real run. Statements
whose lineage differs run again; a value that matches is used as it is, and one
missing from memory is restored from the cache. A name a shell command or a
magic binds is the exception: cash runs a `%time`, `%timeit` or `%prun` line
again, since it runs Python, but never any other magic, so it keeps the value
the name has and warns ([A name a magic binds](../known-limitations.md#a-name-a-magic-binds)).
So is what a cell that raised part way left: cash keeps it, and what was built
from it, as they are, and warns
([NOTEBOOK-FAILED-CELL](../warnings.md#notebook-failed-cell)).
So is a value that shares an object with a module a statement above put it
into (`holder.items = sessions`): a rebuild would not reach the object the
module holds, so cash keeps the value, and the module, as they are.

Only what the cell you run depends on is considered. A stale chart or export
above it that it does not read stays as it is. A statement that writes a file
counts as needed when something the cell depends on reads that file, even
through a helper or a loop over a list of paths. After a kernel restart, a
statement above that changed the environment or the working directory when it
ran runs again too, whatever the cell reads.

### Finding your notebook

<!-- claim: cash/notebook/server_discovery.py:NotebookCellReaders.read @9011fcb8, cash/notebook/server_discovery.py:get_notebook_path @387d0034, cash/notebook/server_discovery.py:_collect_running_servers @1cd179a1, cash/notebook/server_discovery.py:_search_servers_for_notebook @630038cc -->
To simulate, cash needs the notebook's current cells. It tries, in order:
cells pushed by cash's JupyterLab extension before each run, Colab's
frontend, and VS Code's unsaved-changes backup. All three see edits you have
not saved. Otherwise it reads the saved `.ipynb`. VS Code tells the kernel
which file that is; elsewhere cash asks the running Jupyter server
(JupyterLab, Jupyter Notebook or JupyterHub) which notebook this kernel
belongs to, also when the kernel runs in an environment of its own. See
[editing without saving](../known-limitations.md#editing-without-saving).

If none of these works (a plain IPython shell, for example), upstream checking
is off for the session and cash says so once
([`NOTEBOOK-NOT-FOUND`](../warnings.md#notebook-not-found)). Each cell still
uses its own code and inputs. cash never guesses the notebook from the files
on disk.

### Mutation bumps the receiver's lineage

<!-- claim: cash/analysis/mutation_effects.py:classify_receivers @3854a76b -->
`items.append(x)` assigns nothing, but it changes `items`. When cash decides a
method call changed its receiver, the receiver gets a new lineage from that
statement, so everything built from it downstream misses. How cash decides
which calls change their receiver is under
[the mutation problem](safety.md#the-mutation-problem).

### Randomness: re-seeding invalidates the draws below it

<!-- claim: cash/tracking/randomness/lineage.py:hidden_lineage_writes @4b64944a -->
Three rules keep random draws right when you edit a seed:

- **A seed is an input.** A `seed()` call sets a hidden lineage variable that
  every later draw from that module reads, so a re-seed changes the draw's key
  and everything built from it. Each draw moves that variable on, so a change
  in how many numbers a draw above takes, or in the order of the draws, changes
  the keys of the draws below it too.
- **A restored draw restores the generator.** A cached draw also stores the
  generator state it left behind, and restores it only while the same seed is
  in force.
- **A re-run draw starts from the right place.** If a draw re-runs because an
  ordinary input changed, cash first puts the generator where it would be in a
  top-to-bottom run.

!!! warning "An unseeded draw is usually frozen, not redrawn"
    A re-run of an unseeded draw gives the same number: a cached draw comes
    back from the cache, and a cheap one from the `random`, `numpy.random` or
    `torch` stream repeats because the stream is rewound. A cheap draw from a
    generator held in a variable (`rng = np.random.default_rng()`) is not
    rewound and changes on every run. `# @cash:allow-random` only silences the
    warning; `# @cash:no-cache` on a line of its own makes the statement draw
    fresh every run. See [Randomness](../known-limitations.md#randomness).

## Related

- [Cache keys and lineage](cache-keys-and-lineage.md): the parts of a key that
  a change moves.
- [Known limitations of `@cash.cache`](../decorator-limitations.md):
  changes the decorator does not see.
- [Writing cache-safe cells](../known-limitations.md): changes a notebook does
  not see, with fixes.
- [Reading the badge](../badges.md#why-did-this-run-again): how the badge says
  why a statement ran again.
