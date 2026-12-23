------------------------------- MODULE Store -------------------------------
(* The disk cache folder as several processes use it at once: entries,     *)
(* the packs their big buffers are kept in, and the rewrite of a pack that  *)
(* is mostly dead. There is no lock between processes: the protocol rests   *)
(* on atomic renames, exclusive creates, hard links and file times. Each    *)
(* label below is one file operation, so every interleaving of them is      *)
(* tried. A process that stops at any label is a killed process: whatever   *)
(* an invariant says of every state, it says of every crash.                *)
(*                                                                          *)
(* What each part models is named in brackets: [file: function] under       *)
(* src/cash/backends/. README.md says what is left out.                     *)
EXTENDS Naturals, FiniteSets, Sequences, TLC

CONSTANTS Procs,    \* the processes
          Keys,     \* cache keys, one entry file each
          Needs,    \* key -> the chunks its value is made of
          Start,    \* the keys stored, in one pack, before anything runs
          MaxOps,   \* how many operations each process does
          Ops,      \* which: a subset of {"write", "remove", "flush"}
          WaitForClaims  \* TRUE: a removal waits for the rewrites under
                         \* way and then looks for the entry again

Chunks == UNION {Needs[k] : k \in Keys}
Packs == (SUBSET Chunks) \ {{}}
None == "none"

(* A file is an inode: a rename moves a name, and whoever has the old file  *)
(* open goes on writing to the old inode.                                   *)
StartPack == UNION {Needs[k] : k \in Start}
Entry(id, places) == [meta |-> id, payload |-> id, whole |-> TRUE, places |-> places]
StartKeys == CHOOSE s \in [1..Cardinality(Start) -> Start] : \A a, b \in DOMAIN s : a # b => s[a] # s[b]

(* --algorithm Store
variables
  inode = [i \in 1..Cardinality(Start) |-> Entry(i, [c \in Needs[StartKeys[i]] |-> StartPack])],
  entry = [k \in Keys |-> IF k \in Start THEN CHOOSE i \in DOMAIN StartKeys : StartKeys[i] = k ELSE 0],
  \* pack -> its mtime, 0 when there is no such file
  pack = [p \in Packs |-> IF Start # {} /\ p = StartPack THEN 1 ELSE 0],
  claim = {},
  claims = 0,  \* how many were ever made: the mtime of the packs' folder
  clock = 1,
  writes = Cardinality(Start),
  \* Only for the properties: the ids written before a remove that has
  \* finished, none of which may come back, and those written so far by key.
  gone = {},
  past = [k \in Keys |-> IF k \in Start THEN {CHOOSE i \in DOMAIN StartKeys : StartKeys[i] = k} ELSE {}],
  \* key -> the id of the entry last put there and not removed since, 0: none
  latest = [k \in Keys |-> IF k \in Start THEN CHOOSE i \in DOMAIN StartKeys : StartKeys[i] = k ELSE 0];

define
  Readable(k) == entry[k] # 0 /\ inode[entry[k]].whole
  Dangling(k) == Readable(k) /\ \E c \in DOMAIN inode[entry[k]].places : pack[inode[entry[k]].places[c]] = 0
  (* A value is never served under another write's metadata.               *)
  NeverMixed == \A k \in Keys : Readable(k) => inode[entry[k]].meta = inode[entry[k]].payload
  (* With every process finished, what was stored and not removed can be  *)
  (* read. A miss is never wrong, so breaking this costs a recomputation. *)
  NothingLost == (\A p \in Procs : pc[p] = "Done") => \A k \in Keys : latest[k] # 0 => Readable(k) /\ ~Dangling(k)
end define;

macro tick() begin clock := clock + 1; end macro;

process proc \in Procs
variables
  ops = 0, key = None, id = 0,
  indexed = 0,                          \* when it read the folder, 0: not yet
  held = [x \in Keys |-> <<>>],         \* key -> its chunks' places, as this process knows
  known = <<>>,                         \* chunk -> pack
  own = [p \in Packs |-> 0],            \* pack -> its mtime as this process left it
  pending = {},                         \* packs a write in flight will hold
  places = <<>>, fresh = {}, before = {}, todo = {}, victim = {},
  old = {}, new = {}, live = {}, tell = {}, seen = 0, aside = 0, made = 0, doomed = {}, first = TRUE, seenClaims = 0, moved = FALSE,
  target = "Op";
begin
Op:
  while ops < MaxOps do
    ops := ops + 1;
    either await "write" \in Ops; with x \in Keys do key := x; end with;
    or await "remove" \in Ops; with x \in Keys do key := x; end with; goto Remove;
    or await "flush" \in Ops; with x \in Keys do key := x; end with; goto FlushRead;
    end either;

  \* ---- a write [file_backend: _write_cache_files] ----
  Index: \* [chunk_store: ensure_index]
    if indexed = 0 then
      tick();
      indexed := clock;
      held := [x \in Keys |-> IF Readable(x) THEN inode[entry[x]].places ELSE <<>>];
      known := [c \in UNION {DOMAIN inode[entry[x]].places : x \in {y \in Keys : Readable(y)}} |->
                  inode[entry[CHOOSE x \in Keys : Readable(x) /\ c \in DOMAIN inode[entry[x]].places]].places[c]];
    end if;
  Put: \* [chunk_store: put_all, _hold_stored]: a stored chunk's pack is touched
    places := <<>>; fresh := Needs[key];
  Touch:
    while \E c \in fresh : c \in DOMAIN known do
      with c \in {CHOOSE c \in fresh : c \in DOMAIN known} do
        if pack[known[c]] # 0 then
          tick();
          pack[known[c]] := clock; own[known[c]] := clock;
          pending := pending \cup {known[c]};
          places := places @@ (c :> known[c]);
          fresh := fresh \ {c};
        else \* [_forget]
          known := [x \in {y \in DOMAIN known : known[y] # known[c]} |-> known[x]];
        end if;
      end with;
    end while;
  Pack: \* [chunk_store: _write_pack]: a temp file renamed into place
    if fresh # {} then
      tick();
      pack[fresh] := clock; own[fresh] := clock;
      pending := pending \cup {fresh};
      places := places @@ [c \in fresh |-> fresh];
      known := [c \in fresh |-> fresh] @@ known;
    end if;
  Create: \* [file_backend: _write_new_in_place]: exclusive, the header last
    writes := writes + 1; id := writes;
    if entry[key] = 0 then
      inode := Append(inode, [Entry(id, places) EXCEPT !.whole = FALSE]);
      made := Len(inode); entry[key] := Len(inode);
      Header: inode[made].whole := TRUE;
              past[key] := past[key] \cup {id};
              if entry[key] = made then latest[key] := id; end if;
    else \* [_atomic_write]
      Replace:
        inode := Append(inode, Entry(id, places));
        past[key] := past[key] \cup {id};
        entry[key] := Len(inode); latest[key] := id;
    end if;
  Commit: \* [chunk_store: commit]
    before := {held[key][c] : c \in DOMAIN held[key]};
    held[key] := places;
    pending := {};
    todo := before \ {places[c] : c \in DOMAIN places};
    old := before \cup {places[c] : c \in DOMAIN places};
    target := "Compact"; goto Drop;

  \* ---- a removal [file_eviction: remove_path] ----
  Remove:
    before := IF held[key] # <<>> THEN {held[key][c] : c \in DOMAIN held[key]}
              ELSE IF Readable(key) THEN {inode[entry[key]].places[c] : c \in DOMAIN inode[entry[key]].places} ELSE {};
  Unlink:
    \* Of the key, also while a rewrite holds its entry aside. A write that
    \* lands during a second look counts as after the removal.
    if first then doomed := past[key]; first := FALSE; end if;
    entry[key] := 0; latest[key] := 0;
    if ~WaitForClaims then goto Release; end if;
  Wait: \* [chunk_store: wait_for_rewrites]
    await claim = {}; seenClaims := claims;
  Look:
    if entry[key] # 0 then goto Unlink; end if;
  Still: \* a rewrite begun since then may have had the entry aside
    if claims # seenClaims then goto Wait; end if;
  Release:
    gone := gone \cup doomed; doomed := {}; first := TRUE;
    held[key] := <<>>; todo := before; old := before; target := "Compact";

  \* ---- removing packs nothing holds [chunk_store: _drop] ----
  Drop:
    if todo # {} /\ indexed = 0 then
      tick();
      indexed := clock;
      held := [x \in Keys |-> IF Readable(x) THEN inode[entry[x]].places ELSE <<>>];
    end if;
  DropOne:
    while todo # {} do
      victim := CHOOSE p \in todo : TRUE;
      todo := todo \ {victim};
      if /\ \A x \in Keys : \A c \in DOMAIN held[x] : held[x][c] # victim
         /\ victim \notin pending
         /\ pack[victim] # 0
         /\ ~(pack[victim] > indexed /\ pack[victim] # own[victim])
      then DropFile: pack[victim] := 0;
           known := [c \in {x \in DOMAIN known : known[x] # victim} |-> known[c]];
      end if;
    end while;
    if target = "Op" then goto Again; end if;

  \* ---- rewriting a mostly dead pack [chunk_store: _compact_one] ----
  Compact:
    target := "Op";
    with candidates = {p \in old : /\ p \notin claim /\ p \notin pending
                                   /\ \E x \in Keys : \E c \in DOMAIN held[x] : held[x][c] = p
                                   /\ {c \in Chunks : \E x \in Keys : c \in DOMAIN held[x] /\ held[x][c] = p} # p} do
      if candidates = {} then goto Again;
      else
        old := CHOOSE p \in candidates : TRUE;
        live := {c \in Chunks : \E x \in Keys : c \in DOMAIN held[x] /\ held[x][c] = old};
        tell := {x \in Keys : \E c \in DOMAIN held[x] : held[x][c] = old};
        claim := claim \cup {old}; claims := claims + 1;
      end if;
    end with;
  CompactRead: \* every holder can be told, and the old pack is there
    if \/ pack[old] = 0
       \/ \E x \in tell : ~Readable(x) \/ \A c \in DOMAIN inode[entry[x]].places : inode[entry[x]].places[c] # old
    then claim := claim \ {old}; goto Again;
    end if;
  NewPack:
    new := live; moved := FALSE;
    tick();
    pack[new] := clock; own[new] := clock; pending := pending \cup {new};
    known := [c \in live |-> new] @@ known;

  Repoint: \* [chunk_store: _repoint, _swap_if_same]
    while tell # {} do
      key := CHOOSE x \in tell : TRUE;
      tell := tell \ {key};
      if ~Readable(key) \/ \A c \in DOMAIN inode[entry[key]].places : inode[entry[key]].places[c] # old then goto Repoint; end if;
    Copy: \* the entry's file as the rewrite read it
      if entry[key] = 0 then goto Repoint;
      else
        seen := inode[entry[key]].payload;
        inode := Append(inode, [inode[entry[key]] EXCEPT !.places =
          [c \in DOMAIN inode[entry[key]].places |->
             IF inode[entry[key]].places[c] = old THEN new ELSE inode[entry[key]].places[c]]]);
        made := Len(inode);
      end if;
    Aside: \* os.replace(path, aside)
      if entry[key] = 0 then goto Repoint;
      else aside := entry[key]; entry[key] := 0;
      end if;
    Same: \* identity_at(aside) != identity: another write's entry, put back
      if ~inode[aside].whole \/ inode[aside].payload # seen then
        PutBack: if entry[key] = 0 then entry[key] := aside; end if;
                 goto Repoint;
      end if;
    Link: \* _link_if_absent(new, path)
      if entry[key] = 0 then
        entry[key] := made; moved := TRUE; held[key] := inode[made].places;
      end if;
    end while;
  Unclaim:
    pending := pending \ {new};
    claim := claim \ {old};
    todo := IF moved THEN {old} ELSE {new};
    target := "Op"; goto Drop;

  \* ---- writing an access stamp back [entry_format: update_metadata_in_place] ----
  FlushRead: \* what the process remembers of it, from an earlier read
    if ~Readable(key) then goto Again; else id := inode[entry[key]].payload; end if;
  FlushOpen: \* the file it opens to write into, whatever is there by now
    if entry[key] = 0 then goto Again; else made := entry[key]; end if;
  FlushCheck: \* entry_identity(previous) != expected
    if ~inode[made].whole \/ inode[made].payload # id then goto Again; end if;
  FlushWrite: \* through the open file, so to that inode
    inode[made].meta := id;
  Again: skip;
  end while;
end process;
end algorithm; *)
\* BEGIN TRANSLATION
VARIABLES inode, entry, pack, claim, claims, clock, writes, gone, past, 
          latest, pc

(* define statement *)
Readable(k) == entry[k] # 0 /\ inode[entry[k]].whole
Dangling(k) == Readable(k) /\ \E c \in DOMAIN inode[entry[k]].places : pack[inode[entry[k]].places[c]] = 0

NeverMixed == \A k \in Keys : Readable(k) => inode[entry[k]].meta = inode[entry[k]].payload


NothingLost == (\A p \in Procs : pc[p] = "Done") => \A k \in Keys : latest[k] # 0 => Readable(k) /\ ~Dangling(k)

VARIABLES ops, key, id, indexed, held, known, own, pending, places, fresh, 
          before, todo, victim, old, new, live, tell, seen, aside, made, 
          doomed, first, seenClaims, moved, target

vars == << inode, entry, pack, claim, claims, clock, writes, gone, past, 
           latest, pc, ops, key, id, indexed, held, known, own, pending, 
           places, fresh, before, todo, victim, old, new, live, tell, seen, 
           aside, made, doomed, first, seenClaims, moved, target >>

ProcSet == (Procs)

Init == (* Global variables *)
        /\ inode = [i \in 1..Cardinality(Start) |-> Entry(i, [c \in Needs[StartKeys[i]] |-> StartPack])]
        /\ entry = [k \in Keys |-> IF k \in Start THEN CHOOSE i \in DOMAIN StartKeys : StartKeys[i] = k ELSE 0]
        /\ pack = [p \in Packs |-> IF Start # {} /\ p = StartPack THEN 1 ELSE 0]
        /\ claim = {}
        /\ claims = 0
        /\ clock = 1
        /\ writes = Cardinality(Start)
        /\ gone = {}
        /\ past = [k \in Keys |-> IF k \in Start THEN {CHOOSE i \in DOMAIN StartKeys : StartKeys[i] = k} ELSE {}]
        /\ latest = [k \in Keys |-> IF k \in Start THEN CHOOSE i \in DOMAIN StartKeys : StartKeys[i] = k ELSE 0]
        (* Process proc *)
        /\ ops = [self \in Procs |-> 0]
        /\ key = [self \in Procs |-> None]
        /\ id = [self \in Procs |-> 0]
        /\ indexed = [self \in Procs |-> 0]
        /\ held = [self \in Procs |-> [x \in Keys |-> <<>>]]
        /\ known = [self \in Procs |-> <<>>]
        /\ own = [self \in Procs |-> [p \in Packs |-> 0]]
        /\ pending = [self \in Procs |-> {}]
        /\ places = [self \in Procs |-> <<>>]
        /\ fresh = [self \in Procs |-> {}]
        /\ before = [self \in Procs |-> {}]
        /\ todo = [self \in Procs |-> {}]
        /\ victim = [self \in Procs |-> {}]
        /\ old = [self \in Procs |-> {}]
        /\ new = [self \in Procs |-> {}]
        /\ live = [self \in Procs |-> {}]
        /\ tell = [self \in Procs |-> {}]
        /\ seen = [self \in Procs |-> 0]
        /\ aside = [self \in Procs |-> 0]
        /\ made = [self \in Procs |-> 0]
        /\ doomed = [self \in Procs |-> {}]
        /\ first = [self \in Procs |-> TRUE]
        /\ seenClaims = [self \in Procs |-> 0]
        /\ moved = [self \in Procs |-> FALSE]
        /\ target = [self \in Procs |-> "Op"]
        /\ pc = [self \in ProcSet |-> "Op"]

Op(self) == /\ pc[self] = "Op"
            /\ IF ops[self] < MaxOps
                  THEN /\ ops' = [ops EXCEPT ![self] = ops[self] + 1]
                       /\ \/ /\ "write" \in Ops
                             /\ \E x \in Keys:
                                  key' = [key EXCEPT ![self] = x]
                             /\ pc' = [pc EXCEPT ![self] = "Index"]
                          \/ /\ "remove" \in Ops
                             /\ \E x \in Keys:
                                  key' = [key EXCEPT ![self] = x]
                             /\ pc' = [pc EXCEPT ![self] = "Remove"]
                          \/ /\ "flush" \in Ops
                             /\ \E x \in Keys:
                                  key' = [key EXCEPT ![self] = x]
                             /\ pc' = [pc EXCEPT ![self] = "FlushRead"]
                  ELSE /\ pc' = [pc EXCEPT ![self] = "Done"]
                       /\ UNCHANGED << ops, key >>
            /\ UNCHANGED << inode, entry, pack, claim, claims, clock, writes, 
                            gone, past, latest, id, indexed, held, known, own, 
                            pending, places, fresh, before, todo, victim, old, 
                            new, live, tell, seen, aside, made, doomed, first, 
                            seenClaims, moved, target >>

Index(self) == /\ pc[self] = "Index"
               /\ IF indexed[self] = 0
                     THEN /\ clock' = clock + 1
                          /\ indexed' = [indexed EXCEPT ![self] = clock']
                          /\ held' = [held EXCEPT ![self] = [x \in Keys |-> IF Readable(x) THEN inode[entry[x]].places ELSE <<>>]]
                          /\ known' = [known EXCEPT ![self] = [c \in UNION {DOMAIN inode[entry[x]].places : x \in {y \in Keys : Readable(y)}} |->
                                                                 inode[entry[CHOOSE x \in Keys : Readable(x) /\ c \in DOMAIN inode[entry[x]].places]].places[c]]]
                     ELSE /\ TRUE
                          /\ UNCHANGED << clock, indexed, held, known >>
               /\ pc' = [pc EXCEPT ![self] = "Put"]
               /\ UNCHANGED << inode, entry, pack, claim, claims, writes, gone, 
                               past, latest, ops, key, id, own, pending, 
                               places, fresh, before, todo, victim, old, new, 
                               live, tell, seen, aside, made, doomed, first, 
                               seenClaims, moved, target >>

Put(self) == /\ pc[self] = "Put"
             /\ places' = [places EXCEPT ![self] = <<>>]
             /\ fresh' = [fresh EXCEPT ![self] = Needs[key[self]]]
             /\ pc' = [pc EXCEPT ![self] = "Touch"]
             /\ UNCHANGED << inode, entry, pack, claim, claims, clock, writes, 
                             gone, past, latest, ops, key, id, indexed, held, 
                             known, own, pending, before, todo, victim, old, 
                             new, live, tell, seen, aside, made, doomed, first, 
                             seenClaims, moved, target >>

Touch(self) == /\ pc[self] = "Touch"
               /\ IF \E c \in fresh[self] : c \in DOMAIN known[self]
                     THEN /\ \E c \in {CHOOSE c \in fresh[self] : c \in DOMAIN known[self]}:
                               IF pack[known[self][c]] # 0
                                  THEN /\ clock' = clock + 1
                                       /\ pack' = [pack EXCEPT ![known[self][c]] = clock']
                                       /\ own' = [own EXCEPT ![self][known[self][c]] = clock']
                                       /\ pending' = [pending EXCEPT ![self] = pending[self] \cup {known[self][c]}]
                                       /\ places' = [places EXCEPT ![self] = places[self] @@ (c :> known[self][c])]
                                       /\ fresh' = [fresh EXCEPT ![self] = fresh[self] \ {c}]
                                       /\ known' = known
                                  ELSE /\ known' = [known EXCEPT ![self] = [x \in {y \in DOMAIN known[self] : known[self][y] # known[self][c]} |-> known[self][x]]]
                                       /\ UNCHANGED << pack, clock, own, 
                                                       pending, places, fresh >>
                          /\ pc' = [pc EXCEPT ![self] = "Touch"]
                     ELSE /\ pc' = [pc EXCEPT ![self] = "Pack"]
                          /\ UNCHANGED << pack, clock, known, own, pending, 
                                          places, fresh >>
               /\ UNCHANGED << inode, entry, claim, claims, writes, gone, past, 
                               latest, ops, key, id, indexed, held, before, 
                               todo, victim, old, new, live, tell, seen, aside, 
                               made, doomed, first, seenClaims, moved, target >>

Pack(self) == /\ pc[self] = "Pack"
              /\ IF fresh[self] # {}
                    THEN /\ clock' = clock + 1
                         /\ pack' = [pack EXCEPT ![fresh[self]] = clock']
                         /\ own' = [own EXCEPT ![self][fresh[self]] = clock']
                         /\ pending' = [pending EXCEPT ![self] = pending[self] \cup {fresh[self]}]
                         /\ places' = [places EXCEPT ![self] = places[self] @@ [c \in fresh[self] |-> fresh[self]]]
                         /\ known' = [known EXCEPT ![self] = [c \in fresh[self] |-> fresh[self]] @@ known[self]]
                    ELSE /\ TRUE
                         /\ UNCHANGED << pack, clock, known, own, pending, 
                                         places >>
              /\ pc' = [pc EXCEPT ![self] = "Create"]
              /\ UNCHANGED << inode, entry, claim, claims, writes, gone, past, 
                              latest, ops, key, id, indexed, held, fresh, 
                              before, todo, victim, old, new, live, tell, seen, 
                              aside, made, doomed, first, seenClaims, moved, 
                              target >>

Create(self) == /\ pc[self] = "Create"
                /\ writes' = writes + 1
                /\ id' = [id EXCEPT ![self] = writes']
                /\ IF entry[key[self]] = 0
                      THEN /\ inode' = Append(inode, [Entry(id'[self], places[self]) EXCEPT !.whole = FALSE])
                           /\ made' = [made EXCEPT ![self] = Len(inode')]
                           /\ entry' = [entry EXCEPT ![key[self]] = Len(inode')]
                           /\ pc' = [pc EXCEPT ![self] = "Header"]
                      ELSE /\ pc' = [pc EXCEPT ![self] = "Replace"]
                           /\ UNCHANGED << inode, entry, made >>
                /\ UNCHANGED << pack, claim, claims, clock, gone, past, latest, 
                                ops, key, indexed, held, known, own, pending, 
                                places, fresh, before, todo, victim, old, new, 
                                live, tell, seen, aside, doomed, first, 
                                seenClaims, moved, target >>

Header(self) == /\ pc[self] = "Header"
                /\ inode' = [inode EXCEPT ![made[self]].whole = TRUE]
                /\ past' = [past EXCEPT ![key[self]] = past[key[self]] \cup {id[self]}]
                /\ IF entry[key[self]] = made[self]
                      THEN /\ latest' = [latest EXCEPT ![key[self]] = id[self]]
                      ELSE /\ TRUE
                           /\ UNCHANGED latest
                /\ pc' = [pc EXCEPT ![self] = "Commit"]
                /\ UNCHANGED << entry, pack, claim, claims, clock, writes, 
                                gone, ops, key, id, indexed, held, known, own, 
                                pending, places, fresh, before, todo, victim, 
                                old, new, live, tell, seen, aside, made, 
                                doomed, first, seenClaims, moved, target >>

Replace(self) == /\ pc[self] = "Replace"
                 /\ inode' = Append(inode, Entry(id[self], places[self]))
                 /\ past' = [past EXCEPT ![key[self]] = past[key[self]] \cup {id[self]}]
                 /\ entry' = [entry EXCEPT ![key[self]] = Len(inode')]
                 /\ latest' = [latest EXCEPT ![key[self]] = id[self]]
                 /\ pc' = [pc EXCEPT ![self] = "Commit"]
                 /\ UNCHANGED << pack, claim, claims, clock, writes, gone, ops, 
                                 key, id, indexed, held, known, own, pending, 
                                 places, fresh, before, todo, victim, old, new, 
                                 live, tell, seen, aside, made, doomed, first, 
                                 seenClaims, moved, target >>

Commit(self) == /\ pc[self] = "Commit"
                /\ before' = [before EXCEPT ![self] = {held[self][key[self]][c] : c \in DOMAIN held[self][key[self]]}]
                /\ held' = [held EXCEPT ![self][key[self]] = places[self]]
                /\ pending' = [pending EXCEPT ![self] = {}]
                /\ todo' = [todo EXCEPT ![self] = before'[self] \ {places[self][c] : c \in DOMAIN places[self]}]
                /\ old' = [old EXCEPT ![self] = before'[self] \cup {places[self][c] : c \in DOMAIN places[self]}]
                /\ target' = [target EXCEPT ![self] = "Compact"]
                /\ pc' = [pc EXCEPT ![self] = "Drop"]
                /\ UNCHANGED << inode, entry, pack, claim, claims, clock, 
                                writes, gone, past, latest, ops, key, id, 
                                indexed, known, own, places, fresh, victim, 
                                new, live, tell, seen, aside, made, doomed, 
                                first, seenClaims, moved >>

Remove(self) == /\ pc[self] = "Remove"
                /\ before' = [before EXCEPT ![self] = IF held[self][key[self]] # <<>> THEN {held[self][key[self]][c] : c \in DOMAIN held[self][key[self]]}
                                                      ELSE IF Readable(key[self]) THEN {inode[entry[key[self]]].places[c] : c \in DOMAIN inode[entry[key[self]]].places} ELSE {}]
                /\ pc' = [pc EXCEPT ![self] = "Unlink"]
                /\ UNCHANGED << inode, entry, pack, claim, claims, clock, 
                                writes, gone, past, latest, ops, key, id, 
                                indexed, held, known, own, pending, places, 
                                fresh, todo, victim, old, new, live, tell, 
                                seen, aside, made, doomed, first, seenClaims, 
                                moved, target >>

Unlink(self) == /\ pc[self] = "Unlink"
                /\ IF first[self]
                      THEN /\ doomed' = [doomed EXCEPT ![self] = past[key[self]]]
                           /\ first' = [first EXCEPT ![self] = FALSE]
                      ELSE /\ TRUE
                           /\ UNCHANGED << doomed, first >>
                /\ entry' = [entry EXCEPT ![key[self]] = 0]
                /\ latest' = [latest EXCEPT ![key[self]] = 0]
                /\ IF ~WaitForClaims
                      THEN /\ pc' = [pc EXCEPT ![self] = "Release"]
                      ELSE /\ pc' = [pc EXCEPT ![self] = "Wait"]
                /\ UNCHANGED << inode, pack, claim, claims, clock, writes, 
                                gone, past, ops, key, id, indexed, held, known, 
                                own, pending, places, fresh, before, todo, 
                                victim, old, new, live, tell, seen, aside, 
                                made, seenClaims, moved, target >>

Wait(self) == /\ pc[self] = "Wait"
              /\ claim = {}
              /\ seenClaims' = [seenClaims EXCEPT ![self] = claims]
              /\ pc' = [pc EXCEPT ![self] = "Look"]
              /\ UNCHANGED << inode, entry, pack, claim, claims, clock, writes, 
                              gone, past, latest, ops, key, id, indexed, held, 
                              known, own, pending, places, fresh, before, todo, 
                              victim, old, new, live, tell, seen, aside, made, 
                              doomed, first, moved, target >>

Look(self) == /\ pc[self] = "Look"
              /\ IF entry[key[self]] # 0
                    THEN /\ pc' = [pc EXCEPT ![self] = "Unlink"]
                    ELSE /\ pc' = [pc EXCEPT ![self] = "Still"]
              /\ UNCHANGED << inode, entry, pack, claim, claims, clock, writes, 
                              gone, past, latest, ops, key, id, indexed, held, 
                              known, own, pending, places, fresh, before, todo, 
                              victim, old, new, live, tell, seen, aside, made, 
                              doomed, first, seenClaims, moved, target >>

Still(self) == /\ pc[self] = "Still"
               /\ IF claims # seenClaims[self]
                     THEN /\ pc' = [pc EXCEPT ![self] = "Wait"]
                     ELSE /\ pc' = [pc EXCEPT ![self] = "Release"]
               /\ UNCHANGED << inode, entry, pack, claim, claims, clock, 
                               writes, gone, past, latest, ops, key, id, 
                               indexed, held, known, own, pending, places, 
                               fresh, before, todo, victim, old, new, live, 
                               tell, seen, aside, made, doomed, first, 
                               seenClaims, moved, target >>

Release(self) == /\ pc[self] = "Release"
                 /\ gone' = (gone \cup doomed[self])
                 /\ doomed' = [doomed EXCEPT ![self] = {}]
                 /\ first' = [first EXCEPT ![self] = TRUE]
                 /\ held' = [held EXCEPT ![self][key[self]] = <<>>]
                 /\ todo' = [todo EXCEPT ![self] = before[self]]
                 /\ old' = [old EXCEPT ![self] = before[self]]
                 /\ target' = [target EXCEPT ![self] = "Compact"]
                 /\ pc' = [pc EXCEPT ![self] = "Drop"]
                 /\ UNCHANGED << inode, entry, pack, claim, claims, clock, 
                                 writes, past, latest, ops, key, id, indexed, 
                                 known, own, pending, places, fresh, before, 
                                 victim, new, live, tell, seen, aside, made, 
                                 seenClaims, moved >>

Drop(self) == /\ pc[self] = "Drop"
              /\ IF todo[self] # {} /\ indexed[self] = 0
                    THEN /\ clock' = clock + 1
                         /\ indexed' = [indexed EXCEPT ![self] = clock']
                         /\ held' = [held EXCEPT ![self] = [x \in Keys |-> IF Readable(x) THEN inode[entry[x]].places ELSE <<>>]]
                    ELSE /\ TRUE
                         /\ UNCHANGED << clock, indexed, held >>
              /\ pc' = [pc EXCEPT ![self] = "DropOne"]
              /\ UNCHANGED << inode, entry, pack, claim, claims, writes, gone, 
                              past, latest, ops, key, id, known, own, pending, 
                              places, fresh, before, todo, victim, old, new, 
                              live, tell, seen, aside, made, doomed, first, 
                              seenClaims, moved, target >>

DropOne(self) == /\ pc[self] = "DropOne"
                 /\ IF todo[self] # {}
                       THEN /\ victim' = [victim EXCEPT ![self] = CHOOSE p \in todo[self] : TRUE]
                            /\ todo' = [todo EXCEPT ![self] = todo[self] \ {victim'[self]}]
                            /\ IF /\ \A x \in Keys : \A c \in DOMAIN held[self][x] : held[self][x][c] # victim'[self]
                                  /\ victim'[self] \notin pending[self]
                                  /\ pack[victim'[self]] # 0
                                  /\ ~(pack[victim'[self]] > indexed[self] /\ pack[victim'[self]] # own[self][victim'[self]])
                                  THEN /\ pc' = [pc EXCEPT ![self] = "DropFile"]
                                  ELSE /\ pc' = [pc EXCEPT ![self] = "DropOne"]
                       ELSE /\ IF target[self] = "Op"
                                  THEN /\ pc' = [pc EXCEPT ![self] = "Again"]
                                  ELSE /\ pc' = [pc EXCEPT ![self] = "Compact"]
                            /\ UNCHANGED << todo, victim >>
                 /\ UNCHANGED << inode, entry, pack, claim, claims, clock, 
                                 writes, gone, past, latest, ops, key, id, 
                                 indexed, held, known, own, pending, places, 
                                 fresh, before, old, new, live, tell, seen, 
                                 aside, made, doomed, first, seenClaims, moved, 
                                 target >>

DropFile(self) == /\ pc[self] = "DropFile"
                  /\ pack' = [pack EXCEPT ![victim[self]] = 0]
                  /\ known' = [known EXCEPT ![self] = [c \in {x \in DOMAIN known[self] : known[self][x] # victim[self]} |-> known[self][c]]]
                  /\ pc' = [pc EXCEPT ![self] = "DropOne"]
                  /\ UNCHANGED << inode, entry, claim, claims, clock, writes, 
                                  gone, past, latest, ops, key, id, indexed, 
                                  held, own, pending, places, fresh, before, 
                                  todo, victim, old, new, live, tell, seen, 
                                  aside, made, doomed, first, seenClaims, 
                                  moved, target >>

Compact(self) == /\ pc[self] = "Compact"
                 /\ target' = [target EXCEPT ![self] = "Op"]
                 /\ LET candidates == {p \in old[self] : /\ p \notin claim /\ p \notin pending[self]
                                                         /\ \E x \in Keys : \E c \in DOMAIN held[self][x] : held[self][x][c] = p
                                                         /\ {c \in Chunks : \E x \in Keys : c \in DOMAIN held[self][x] /\ held[self][x][c] = p} # p} IN
                      IF candidates = {}
                         THEN /\ pc' = [pc EXCEPT ![self] = "Again"]
                              /\ UNCHANGED << claim, claims, old, live, tell >>
                         ELSE /\ old' = [old EXCEPT ![self] = CHOOSE p \in candidates : TRUE]
                              /\ live' = [live EXCEPT ![self] = {c \in Chunks : \E x \in Keys : c \in DOMAIN held[self][x] /\ held[self][x][c] = old'[self]}]
                              /\ tell' = [tell EXCEPT ![self] = {x \in Keys : \E c \in DOMAIN held[self][x] : held[self][x][c] = old'[self]}]
                              /\ claim' = (claim \cup {old'[self]})
                              /\ claims' = claims + 1
                              /\ pc' = [pc EXCEPT ![self] = "CompactRead"]
                 /\ UNCHANGED << inode, entry, pack, clock, writes, gone, past, 
                                 latest, ops, key, id, indexed, held, known, 
                                 own, pending, places, fresh, before, todo, 
                                 victim, new, seen, aside, made, doomed, first, 
                                 seenClaims, moved >>

CompactRead(self) == /\ pc[self] = "CompactRead"
                     /\ IF \/ pack[old[self]] = 0
                           \/ \E x \in tell[self] : ~Readable(x) \/ \A c \in DOMAIN inode[entry[x]].places : inode[entry[x]].places[c] # old[self]
                           THEN /\ claim' = claim \ {old[self]}
                                /\ pc' = [pc EXCEPT ![self] = "Again"]
                           ELSE /\ pc' = [pc EXCEPT ![self] = "NewPack"]
                                /\ claim' = claim
                     /\ UNCHANGED << inode, entry, pack, claims, clock, writes, 
                                     gone, past, latest, ops, key, id, indexed, 
                                     held, known, own, pending, places, fresh, 
                                     before, todo, victim, old, new, live, 
                                     tell, seen, aside, made, doomed, first, 
                                     seenClaims, moved, target >>

NewPack(self) == /\ pc[self] = "NewPack"
                 /\ new' = [new EXCEPT ![self] = live[self]]
                 /\ moved' = [moved EXCEPT ![self] = FALSE]
                 /\ clock' = clock + 1
                 /\ pack' = [pack EXCEPT ![new'[self]] = clock']
                 /\ own' = [own EXCEPT ![self][new'[self]] = clock']
                 /\ pending' = [pending EXCEPT ![self] = pending[self] \cup {new'[self]}]
                 /\ known' = [known EXCEPT ![self] = [c \in live[self] |-> new'[self]] @@ known[self]]
                 /\ pc' = [pc EXCEPT ![self] = "Repoint"]
                 /\ UNCHANGED << inode, entry, claim, claims, writes, gone, 
                                 past, latest, ops, key, id, indexed, held, 
                                 places, fresh, before, todo, victim, old, 
                                 live, tell, seen, aside, made, doomed, first, 
                                 seenClaims, target >>

Repoint(self) == /\ pc[self] = "Repoint"
                 /\ IF tell[self] # {}
                       THEN /\ key' = [key EXCEPT ![self] = CHOOSE x \in tell[self] : TRUE]
                            /\ tell' = [tell EXCEPT ![self] = tell[self] \ {key'[self]}]
                            /\ IF ~Readable(key'[self]) \/ \A c \in DOMAIN inode[entry[key'[self]]].places : inode[entry[key'[self]]].places[c] # old[self]
                                  THEN /\ pc' = [pc EXCEPT ![self] = "Repoint"]
                                  ELSE /\ pc' = [pc EXCEPT ![self] = "Copy"]
                       ELSE /\ pc' = [pc EXCEPT ![self] = "Unclaim"]
                            /\ UNCHANGED << key, tell >>
                 /\ UNCHANGED << inode, entry, pack, claim, claims, clock, 
                                 writes, gone, past, latest, ops, id, indexed, 
                                 held, known, own, pending, places, fresh, 
                                 before, todo, victim, old, new, live, seen, 
                                 aside, made, doomed, first, seenClaims, moved, 
                                 target >>

Copy(self) == /\ pc[self] = "Copy"
              /\ IF entry[key[self]] = 0
                    THEN /\ pc' = [pc EXCEPT ![self] = "Repoint"]
                         /\ UNCHANGED << inode, seen, made >>
                    ELSE /\ seen' = [seen EXCEPT ![self] = inode[entry[key[self]]].payload]
                         /\ inode' =        Append(inode, [inode[entry[key[self]]] EXCEPT !.places =
                                     [c \in DOMAIN inode[entry[key[self]]].places |->
                                        IF inode[entry[key[self]]].places[c] = old[self] THEN new[self] ELSE inode[entry[key[self]]].places[c]]])
                         /\ made' = [made EXCEPT ![self] = Len(inode')]
                         /\ pc' = [pc EXCEPT ![self] = "Aside"]
              /\ UNCHANGED << entry, pack, claim, claims, clock, writes, gone, 
                              past, latest, ops, key, id, indexed, held, known, 
                              own, pending, places, fresh, before, todo, 
                              victim, old, new, live, tell, aside, doomed, 
                              first, seenClaims, moved, target >>

Aside(self) == /\ pc[self] = "Aside"
               /\ IF entry[key[self]] = 0
                     THEN /\ pc' = [pc EXCEPT ![self] = "Repoint"]
                          /\ UNCHANGED << entry, aside >>
                     ELSE /\ aside' = [aside EXCEPT ![self] = entry[key[self]]]
                          /\ entry' = [entry EXCEPT ![key[self]] = 0]
                          /\ pc' = [pc EXCEPT ![self] = "Same"]
               /\ UNCHANGED << inode, pack, claim, claims, clock, writes, gone, 
                               past, latest, ops, key, id, indexed, held, 
                               known, own, pending, places, fresh, before, 
                               todo, victim, old, new, live, tell, seen, made, 
                               doomed, first, seenClaims, moved, target >>

Same(self) == /\ pc[self] = "Same"
              /\ IF ~inode[aside[self]].whole \/ inode[aside[self]].payload # seen[self]
                    THEN /\ pc' = [pc EXCEPT ![self] = "PutBack"]
                    ELSE /\ pc' = [pc EXCEPT ![self] = "Link"]
              /\ UNCHANGED << inode, entry, pack, claim, claims, clock, writes, 
                              gone, past, latest, ops, key, id, indexed, held, 
                              known, own, pending, places, fresh, before, todo, 
                              victim, old, new, live, tell, seen, aside, made, 
                              doomed, first, seenClaims, moved, target >>

PutBack(self) == /\ pc[self] = "PutBack"
                 /\ IF entry[key[self]] = 0
                       THEN /\ entry' = [entry EXCEPT ![key[self]] = aside[self]]
                       ELSE /\ TRUE
                            /\ entry' = entry
                 /\ pc' = [pc EXCEPT ![self] = "Repoint"]
                 /\ UNCHANGED << inode, pack, claim, claims, clock, writes, 
                                 gone, past, latest, ops, key, id, indexed, 
                                 held, known, own, pending, places, fresh, 
                                 before, todo, victim, old, new, live, tell, 
                                 seen, aside, made, doomed, first, seenClaims, 
                                 moved, target >>

Link(self) == /\ pc[self] = "Link"
              /\ IF entry[key[self]] = 0
                    THEN /\ entry' = [entry EXCEPT ![key[self]] = made[self]]
                         /\ moved' = [moved EXCEPT ![self] = TRUE]
                         /\ held' = [held EXCEPT ![self][key[self]] = inode[made[self]].places]
                    ELSE /\ TRUE
                         /\ UNCHANGED << entry, held, moved >>
              /\ pc' = [pc EXCEPT ![self] = "Repoint"]
              /\ UNCHANGED << inode, pack, claim, claims, clock, writes, gone, 
                              past, latest, ops, key, id, indexed, known, own, 
                              pending, places, fresh, before, todo, victim, 
                              old, new, live, tell, seen, aside, made, doomed, 
                              first, seenClaims, target >>

Unclaim(self) == /\ pc[self] = "Unclaim"
                 /\ pending' = [pending EXCEPT ![self] = pending[self] \ {new[self]}]
                 /\ claim' = claim \ {old[self]}
                 /\ todo' = [todo EXCEPT ![self] = IF moved[self] THEN {old[self]} ELSE {new[self]}]
                 /\ target' = [target EXCEPT ![self] = "Op"]
                 /\ pc' = [pc EXCEPT ![self] = "Drop"]
                 /\ UNCHANGED << inode, entry, pack, claims, clock, writes, 
                                 gone, past, latest, ops, key, id, indexed, 
                                 held, known, own, places, fresh, before, 
                                 victim, old, new, live, tell, seen, aside, 
                                 made, doomed, first, seenClaims, moved >>

FlushRead(self) == /\ pc[self] = "FlushRead"
                   /\ IF ~Readable(key[self])
                         THEN /\ pc' = [pc EXCEPT ![self] = "Again"]
                              /\ id' = id
                         ELSE /\ id' = [id EXCEPT ![self] = inode[entry[key[self]]].payload]
                              /\ pc' = [pc EXCEPT ![self] = "FlushOpen"]
                   /\ UNCHANGED << inode, entry, pack, claim, claims, clock, 
                                   writes, gone, past, latest, ops, key, 
                                   indexed, held, known, own, pending, places, 
                                   fresh, before, todo, victim, old, new, live, 
                                   tell, seen, aside, made, doomed, first, 
                                   seenClaims, moved, target >>

FlushOpen(self) == /\ pc[self] = "FlushOpen"
                   /\ IF entry[key[self]] = 0
                         THEN /\ pc' = [pc EXCEPT ![self] = "Again"]
                              /\ made' = made
                         ELSE /\ made' = [made EXCEPT ![self] = entry[key[self]]]
                              /\ pc' = [pc EXCEPT ![self] = "FlushCheck"]
                   /\ UNCHANGED << inode, entry, pack, claim, claims, clock, 
                                   writes, gone, past, latest, ops, key, id, 
                                   indexed, held, known, own, pending, places, 
                                   fresh, before, todo, victim, old, new, live, 
                                   tell, seen, aside, doomed, first, 
                                   seenClaims, moved, target >>

FlushCheck(self) == /\ pc[self] = "FlushCheck"
                    /\ IF ~inode[made[self]].whole \/ inode[made[self]].payload # id[self]
                          THEN /\ pc' = [pc EXCEPT ![self] = "Again"]
                          ELSE /\ pc' = [pc EXCEPT ![self] = "FlushWrite"]
                    /\ UNCHANGED << inode, entry, pack, claim, claims, clock, 
                                    writes, gone, past, latest, ops, key, id, 
                                    indexed, held, known, own, pending, places, 
                                    fresh, before, todo, victim, old, new, 
                                    live, tell, seen, aside, made, doomed, 
                                    first, seenClaims, moved, target >>

FlushWrite(self) == /\ pc[self] = "FlushWrite"
                    /\ inode' = [inode EXCEPT ![made[self]].meta = id[self]]
                    /\ pc' = [pc EXCEPT ![self] = "Again"]
                    /\ UNCHANGED << entry, pack, claim, claims, clock, writes, 
                                    gone, past, latest, ops, key, id, indexed, 
                                    held, known, own, pending, places, fresh, 
                                    before, todo, victim, old, new, live, tell, 
                                    seen, aside, made, doomed, first, 
                                    seenClaims, moved, target >>

Again(self) == /\ pc[self] = "Again"
               /\ TRUE
               /\ pc' = [pc EXCEPT ![self] = "Op"]
               /\ UNCHANGED << inode, entry, pack, claim, claims, clock, 
                               writes, gone, past, latest, ops, key, id, 
                               indexed, held, known, own, pending, places, 
                               fresh, before, todo, victim, old, new, live, 
                               tell, seen, aside, made, doomed, first, 
                               seenClaims, moved, target >>

proc(self) == Op(self) \/ Index(self) \/ Put(self) \/ Touch(self)
                 \/ Pack(self) \/ Create(self) \/ Header(self)
                 \/ Replace(self) \/ Commit(self) \/ Remove(self)
                 \/ Unlink(self) \/ Wait(self) \/ Look(self) \/ Still(self)
                 \/ Release(self) \/ Drop(self) \/ DropOne(self)
                 \/ DropFile(self) \/ Compact(self) \/ CompactRead(self)
                 \/ NewPack(self) \/ Repoint(self) \/ Copy(self)
                 \/ Aside(self) \/ Same(self) \/ PutBack(self)
                 \/ Link(self) \/ Unclaim(self) \/ FlushRead(self)
                 \/ FlushOpen(self) \/ FlushCheck(self) \/ FlushWrite(self)
                 \/ Again(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in Procs: proc(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION

(* A removed entry does not come back, unless a removal still under way is   *)
(* about to take it away again. One replaced by a write may: it is an answer *)
(* under the same key.                                                       *)
NeverBack == \A k \in Keys :
  Readable(k) /\ inode[entry[k]].payload \in gone =>
    \E p \in Procs : key[p] = k /\ pc[p] \in {"Unlink", "Wait", "Look", "Still"}

(* The two shapes the checks use: keys sharing a chunk, and keys with one each. *)
NeedsShared == [x \in Keys |-> {x, "shared"}]
NeedsOwn == [x \in Keys |-> {x}]
=============================================================================
