# A model of the disk cache

`Store.tla` describes what several processes do to one cache folder at once:
write an entry and the pack of its large buffers, remove an entry, remove a
pack nobody needs, rewrite a pack that is mostly dead, and write an access
time back. There is no lock between processes, so the code relies on the
order of single file operations. TLC, the TLA+ model checker, tries every
order of them for a few processes and keys.

It checks the design, not the code. Each step of the model names the function
it stands for, and a change to that function needs the same change here.

## Running it

It needs Java and `tla2tools.jar` from the
[TLA+ releases](https://github.com/tlaplus/tlaplus/releases):

```bash
cd formal/store
java -cp tla2tools.jar tlc2.TLC -deadlock -config removal.cfg Store.tla
```

After an edit of the algorithm, translate it first:
`java -cp tla2tools.jar pcal.trans -nocfg Store.tla`.

## What it says

Each check has two processes, two keys that share a chunk, and one operation
per process. It takes about ten seconds.

| Config | Checks | Result |
|---|---|---|
| `now.cfg` | a value is never served with another write's metadata | holds |
| `removal.cfg` | a removed entry does not come back, when a removal does not wait | fails |
| `removal_waits.cfg` | both, as the code does it: a removal waits for the rewrites under way and then removes once more | holds |
| `lost.cfg` | what was stored can be read | fails, and costs only a recomputation |

**A removal has to wait.** A process rewriting a pack takes an entry
away for a moment (`_swap_if_same`). A removal in another process in that
moment finds no file, and then the entry is put back. So
`FileBackend.delete` waits until no pack is claimed and looks once more.
Waiting only when there was no file is not enough: another process may have
written the entry again meanwhile.

**A stored entry can lose its pack.** A process that reads the folder after
another has touched a pack, but before that one's entry is there, takes the
pack for unused. The entry is then a miss, never a wrong value.

## What is left out

- A process that stops is one that takes no more steps, so a crash at any
  point is covered. What cleans up after it is not: the sweep of old temp
  files, orphaned packs and claims. In the model a claim of a dead process is
  waited for forever; the code stops after `REWRITE_LIMIT`.
- Reading. A reader checks each chunk against its entry's checksum, so a
  pack that is gone or changed is a miss.
- `clear()`, which removes the chunk folder too, file systems without hard
  links, and Windows, where an open file cannot be removed.
- File times are taken to be exact and to grow with every touch. A file
  system with coarse times is not covered.
