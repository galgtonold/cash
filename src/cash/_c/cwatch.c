/*
 * cash._cwatch: "provably unchanged" signals for values cash hashes.
 *
 * The module never computes a digest. cash computes every digest in Python,
 * exactly as without this module; this module only answers, for a value
 * cash hashed before, "nothing its digest depends on has changed since",
 * and then hands back that earlier digest. Anything it cannot prove is
 * answered "unknown", and cash hashes as it always did.
 *
 * How it proves it
 *   arm(value) walks the value once (in C, no Python code runs) and records
 *   what pickling it reads:
 *     - every exact dict: watched with a dict watcher (an event on it marks
 *       the value dirty);
 *     - every exact list and set: a snapshot of its item pointers, compared
 *       when the value is checked (there are no list watchers);
 *     - every instance of a plain class (a class cash's Python side
 *       accepted, `set_type_verdict`): its type, its __dict__ object (itself
 *       a watched dict) and its slot values. A class whose keyed pickle
 *       leaves its cached views out (`views_of`) may gain one later: a
 *       new str key in such an instance's __dict__ is held as "a view,
 *       perhaps" rather than a change, and the next arm keeps the digest
 *       when the walk finds every such key a view (networkx fills
 *       G.edges, G.degree, ... on first use, and each first use of one
 *       had the whole graph hashed again);
 *     - every class and function the pickle names: the type's version tag
 *       (with a type watcher), and the names pickle looks it up by
 *       (sys.modules[module], module.__dict__[name]) as watched dict keys;
 *     - copyreg.dispatch_table[type] and copyreg's extension registry as
 *       watched keys;
 *     - tuples, frozensets and atoms (None, bool, int, float, str, bytes,
 *       and a naive datetime, date, time or timedelta) are immutable:
 *       walked through, not recorded. A datetime's class is named by the
 *       pickle: how it is found by name, and copyreg.dispatch_table at it,
 *       are recorded as a plain class's are.
 *   A value holding anything else (an array, a C object, a class with its
 *   own pickling, ...) is not armed.
 *
 * The table
 *   - roots: one per armed value, keyed by address. A root holds the digest
 *     cash computed per consumer kind, with the root version it was computed
 *     at (per-consumer versions), its snapshot records, its watched nodes,
 *     and what keeps its identity provable (the value is a dict whose
 *     DEALLOCATED event drops the root; or a weak reference; or an
 *     "anchor": a namespace slot that has held it since it was armed).
 *   - watched nodes: 16 bytes (address, root, chain link), indexed by
 *     address in one open-addressing table; one node per (object, root).
 *     A dict event marks each root holding the dict dirty, stopping at a
 *     root that is already dirty (linear). Keyed nodes (24 bytes) carry a
 *     key: only an event on that key (or a clear) counts.
 *   - snapshot records: words in one array per root, in walk order
 *     (preorder), so a check stops at the first changed container before
 *     reading anything that container held.
 *
 * Memory policy: values are armed only on their second check (`check`
 * reports first sight), only above `min_bytes` of estimated content, and
 * the whole table stays under `budget` bytes, evicting the roots with the
 * least hashing time saved per byte (aged by how long ago they were
 * checked). A root that keeps changing between checks is dropped and its
 * address skipped for a growing while, as long as the object lives (see
 * "sightings").
 *
 * Threads: built for the GIL. On a free-threaded build the module imports
 * but reports USABLE = False (phase 1: the fast path is off there).
 * Re-entrance (a finalizer calling back into cash while this module runs
 * Python's allocator) is refused with BUSY; callbacks only set flags.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <structmember.h>
#include <datetime.h>
#include <stdint.h>
#include <string.h>

#include "cwalk.h"

#define CWATCH_API_VERSION 11
#define CWATCH_VERSION "0.1.0"

#if PY_VERSION_HEX < 0x030C0000
#error "cash._cwatch needs CPython 3.12 or later (dict/type/function watchers)"
#endif

#ifdef Py_GIL_DISABLED
#define CWATCH_USABLE 0
#else
#define CWATCH_USABLE 1
#endif

#if CWATCH_USABLE

/* ------------------------------------------------------------ constants */
#define NONE32 0xFFFFFFFFu
#define TOMB32 0xFFFFFFFEu
#define KBIT 0x80000000u     /* node index: keyed pool */
#define DEADBIT 0x80000000u  /* node root field: object gone */
#define NKINDS 6

/* check() answers besides a digest */
enum { ST_FIRST = 0, ST_ARM = 1, ST_SKIP = 2, ST_BUSY = 3, ST_OFF = 4 };
/* arm() answers */
enum {
    A_ARMED = 0, A_ALREADY = 1, A_NEED_TYPE = 2, A_INELIGIBLE = 3, A_TOO_SMALL = 4,
    A_NO_ANCHOR = 5, A_OVER_BUDGET = 6, A_BUSY = 7, A_ERROR = 8,
    A_KEPT = 9    /* re-armed with the digests it had: only views were added since */
};
/* snapshot record kinds */
enum { R_LIST = 1, R_SET = 2, R_INST = 3, R_FUNC = 4, R_TYPE = 5, R_VIEW = 6, R_TUPLE = 7, R_FSET = 8 };
/* on a list's, tuple's, set's or instance's record: it holds printed atoms */
#define R_PRINTS 0x80

/* ------------------------------------------------------------ globals */
typedef struct { uintptr_t addr; uint32_t root; uint32_t next; } WNode;
typedef struct { WNode n; PyObject *key; /* borrowed: the root holds it in refs */ } KNode;

/* what an atom a record holds reads as (`atom_print`) */
enum { AK_FLOAT = 1, AK_INT = 2, AK_NEGINT = 3, AK_STR = 4, AK_BYTES = 5, AK_DELTA = 6, AK_DATETIME = 7 };
/* a print with two words more in `ext` */
#define AK_EXT(k) ((k) >= AK_STR && (k) <= AK_DELTA)

typedef struct {
    uintptr_t addr;
    PyObject *wref;              /* weak reference to the value, or NULL */
    uint32_t *nodes; uint32_t nnodes, capnodes;
    uintptr_t *snap; size_t nsnap, capsnap;
    PyObject **refs; uint32_t nrefs, caprefs;
    /* the prints of the atoms its records hold, in the records' order
       (`record_item`): a kind and a word each, and two more words for a
       str or bytes */
    uint8_t *akind; uint64_t *afp; uint32_t natoms, capatoms;
    uint64_t *aext; uint32_t next, capext;
    PyObject *dg[NKINDS]; uint32_t dgver[NKINDS];
    uint32_t version;
    uint64_t gen;                /* `arm_gen` when last armed: never handed out twice */
    uint8_t used, dirty, gone, anchored;
    uint8_t viewonly;            /* dirty only by str keys added to `vown` dicts, all in `pk_*` */
    uintptr_t *vown; uint32_t nvown, capvown;   /* instance dicts of classes with views */
    uintptr_t *pk_addr; PyObject **pk_key; uint32_t npk, cappk;   /* those keys: owned refs */
    uint32_t streak;             /* re-arms since the last reuse */
    uint64_t last_used;
    double hash_s;               /* seconds one hash of it took */
    uint64_t reuses;
    size_t bytes;                /* table bytes it holds */
    size_t content;              /* estimated content bytes */
} Root;

static WNode *wn = NULL; static uint32_t nwn = 0, capwn = 0, wfree = NONE32, wlive = 0;
static KNode *kn = NULL; static uint32_t nkn = 0, capkn = 0, kfree = NONE32, klive = 0;
/* the node index: a slot holds a chain's first node and 32 bits of its
   address's hash, so a probe or a rehash reads the node only when those
   match. Without them each probe read a node at random: arming a million
   records' two million dicts spent 0.6 s there, mostly waiting on memory. */
typedef struct { uint32_t idx; uint32_t h; } HSlot;
static HSlot *ht = NULL; static size_t ht_cap = 0, ht_used = 0, ht_tomb = 0;

static Root *roots = NULL; static uint32_t nroots = 0, caproots = 0, rfree = NONE32, rlive = 0;
static uint32_t *rht = NULL; static size_t rht_cap = 0, rht_used = 0, rht_tomb = 0;

static int dict_wid = -1, type_wid = -1, func_wid = -1;
static int world_unwatchable_dict(PyObject *o);
static int sight_watches(uintptr_t a);
static void sight_dict_gone(uintptr_t a);
static int busy = 0;
static int any_gone = 0;
static uint64_t tick = 0;
/* one more at every arm of any root, so a root's `gen` names one armed
   content in this process: a version restarts when a root is freed */
static uint64_t arm_gen = 0;

/* settings */
static size_t budget = (size_t)256 << 20;
static size_t min_bytes = 64 << 10;
static int enabled = 1;

/* references handed in by configure() */
static PyObject *dispatch_table = NULL;    /* copyreg.dispatch_table */
static PyObject *ext_registry = NULL;      /* copyreg._extension_registry */
static PyObject *cached_property_type = NULL;
static PyObject *views_of = NULL;   /* obj -> frozenset of the view attributes its key leaves out, or None */

/* interned names */
static PyObject *s_module, *s_getstate, *s_reduce, *s_reduce_ex, *s_dot;

/* counters */
static unsigned long long c_checks, c_hits, c_first, c_arms, c_commits, c_events, c_dirty_marks,
    c_evicted, c_dropped_streak, c_too_small, c_ineligible, c_no_anchor, c_over_budget, c_busy,
    c_verify_fail, c_type_events, c_func_events, c_swept, c_view_adds, c_view_kept;

/* ------------------------------------------------------------ hashing */
static inline size_t hmix(uintptr_t p) {
    uint64_t x = (uint64_t)p;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return (size_t)x;
}

/* Asks for memory a few steps before it is read: a walk or a clear of a
   value of millions of objects reads the node index and the objects at
   random, and waiting on each miss in turn was most of their time. */
#define PREFETCH_AT 3
#if defined(__GNUC__) || defined(__clang__)
#define PREFETCH(p, w) __builtin_prefetch((p), (w))
#else
#define PREFETCH(p, w) ((void)0)
#endif

static inline WNode *NODE(uint32_t i) { return (i & KBIT) ? &kn[i & ~KBIT].n : &wn[i]; }

/* ------------------------------------------------------------ node index */
static inline uint32_t htag(uintptr_t addr) { return (uint32_t)(hmix(addr) >> 32); }

static long ht_slot(uintptr_t addr) {
    if (!ht_cap) return -1;
    uint32_t h = htag(addr);
    size_t m = ht_cap - 1, i = h & m;
    for (;;) {
        uint32_t v = ht[i].idx;
        if (v == NONE32) return -1;
        if (v != TOMB32 && ht[i].h == h && NODE(v)->addr == addr) return (long)i;
        i = (i + 1) & m;
    }
}

static int ht_grow(void) {
    size_t oc = ht_cap, nc = oc ? oc : 1024;
    while ((ht_used + 1) * 2 > nc) nc *= 2;
    if (nc == oc && ht_tomb == 0) nc *= 2;
    HSlot *old = ht;
    HSlot *nh = malloc(nc * sizeof *nh);
    if (!nh) { PyErr_NoMemory(); return -1; }
    memset(nh, 0xFF, nc * sizeof *nh);
    for (size_t j = 0; j < oc; j++) {
        uint32_t v = old[j].idx;
        if (v == NONE32 || v == TOMB32) continue;
        size_t m = nc - 1, i = old[j].h & m;
        while (nh[i].idx != NONE32) i = (i + 1) & m;
        nh[i] = old[j];
    }
    free(old); ht = nh; ht_cap = nc; ht_tomb = 0;
    return 0;
}

static int ht_add(uint32_t idx) {
    WNode *n = NODE(idx);
    long s = ht_slot(n->addr);
    if (s >= 0) { n->next = ht[s].idx; ht[s].idx = idx; return 0; }
    if ((ht_used + ht_tomb + 1) * 2 > ht_cap) { if (ht_grow() < 0) return -1; }
    uint32_t h = htag(n->addr);
    size_t m = ht_cap - 1, i = h & m;
    while (ht[i].idx != NONE32 && ht[i].idx != TOMB32) i = (i + 1) & m;
    if (ht[i].idx == TOMB32) ht_tomb--;
    ht[i].idx = idx; ht[i].h = h; n->next = NONE32; ht_used++;
    return 0;
}

/* unlink idx from its chain; returns 1 when no live node is left for the address */
static int ht_remove(uint32_t idx) {
    WNode *n = NODE(idx);
    long s = ht_slot(n->addr);
    if (s < 0) return 1;
    uint32_t *link = &ht[s].idx;
    while (*link != NONE32 && *link != idx) link = &NODE(*link)->next;
    if (*link == idx) *link = n->next;
    if (ht[s].idx == NONE32) { ht[s].idx = TOMB32; ht_used--; ht_tomb++; return 1; }
    for (uint32_t j = ht[s].idx; j != NONE32; j = NODE(j)->next)
        if (!(NODE(j)->root & DEADBIT)) return 0;
    return 1;
}

static int64_t node_new(uintptr_t addr, uint32_t root, PyObject *key) {
    uint32_t idx;
    if (key) {
        if (kfree != NONE32) { idx = kfree; kfree = kn[idx].n.next; }
        else {
            if (nkn == capkn) {
                uint32_t nc = capkn ? capkn * 2 : 256;
                KNode *p = realloc(kn, (size_t)nc * sizeof *p);
                if (!p) { PyErr_NoMemory(); return -1; }
                kn = p; capkn = nc;
            }
            idx = nkn++;
        }
        kn[idx].key = key; kn[idx].n.addr = addr; kn[idx].n.root = root; kn[idx].n.next = NONE32;
        klive++;
        idx |= KBIT;
    } else {
        if (wfree != NONE32) { idx = wfree; wfree = wn[idx].next; }
        else {
            if (nwn == capwn) {
                uint32_t nc = capwn ? capwn * 2 : 4096;
                if (nc >= KBIT) { PyErr_NoMemory(); return -1; }
                WNode *p = realloc(wn, (size_t)nc * sizeof *p);
                if (!p) { PyErr_NoMemory(); return -1; }
                wn = p; capwn = nc;
            }
            idx = nwn++;
        }
        wn[idx].addr = addr; wn[idx].root = root; wn[idx].next = NONE32;
        wlive++;
    }
    if (ht_add(idx) < 0) return -1;
    return (int64_t)idx;
}

static void node_release(uint32_t idx) {
    if (idx & KBIT) {
        uint32_t k = idx & ~KBIT;
        kn[k].key = NULL; kn[k].n.addr = 0; kn[k].n.next = kfree; kfree = k; klive--;
    } else {
        wn[idx].addr = 0; wn[idx].next = wfree; wfree = idx; wlive--;
    }
}

/* ------------------------------------------------------------ roots index */
static long rht_find(uintptr_t addr) {
    if (!rht_cap) return -1;
    size_t m = rht_cap - 1, i = hmix(addr) & m;
    for (;;) {
        uint32_t v = rht[i];
        if (v == NONE32) return -1;
        if (v != TOMB32 && roots[v].addr == addr) return (long)v;
        i = (i + 1) & m;
    }
}

static int rht_grow(void) {
    size_t oc = rht_cap, nc = oc ? oc : 256;
    while ((rht_used + 1) * 2 > nc) nc *= 2;
    if (nc == oc && rht_tomb == 0) nc *= 2;
    uint32_t *nh = malloc(nc * sizeof *nh);
    if (!nh) { PyErr_NoMemory(); return -1; }
    memset(nh, 0xFF, nc * sizeof *nh);
    for (size_t j = 0; j < oc; j++) {
        uint32_t v = rht[j];
        if (v == NONE32 || v == TOMB32) continue;
        size_t m = nc - 1, i = hmix(roots[v].addr) & m;
        while (nh[i] != NONE32) i = (i + 1) & m;
        nh[i] = v;
    }
    free(rht); rht = nh; rht_cap = nc; rht_tomb = 0;
    return 0;
}

static int rht_add(uint32_t r) {
    if ((rht_used + rht_tomb + 1) * 2 > rht_cap) { if (rht_grow() < 0) return -1; }
    size_t m = rht_cap - 1, i = hmix(roots[r].addr) & m;
    while (rht[i] != NONE32 && rht[i] != TOMB32) i = (i + 1) & m;
    if (rht[i] == TOMB32) rht_tomb--;
    rht[i] = r; rht_used++;
    return 0;
}

static void rht_remove(uint32_t r) {
    if (!rht_cap) return;
    size_t m = rht_cap - 1, i = hmix(roots[r].addr) & m;
    for (;;) {
        uint32_t v = rht[i];
        if (v == NONE32) return;
        if (v == r) { rht[i] = TOMB32; rht_used--; rht_tomb++; return; }
        i = (i + 1) & m;
    }
}

static size_t root_bytes(Root *R) {
    return sizeof(Root) + (size_t)R->capnodes * 4 + R->capsnap * sizeof(uintptr_t) +
           (size_t)R->caprefs * sizeof(PyObject *) + (size_t)R->capvown * sizeof(uintptr_t) +
           (size_t)R->cappk * (sizeof(uintptr_t) + sizeof(PyObject *)) +
           (size_t)R->capatoms * (1 + sizeof(uint64_t)) + (size_t)R->capext * sizeof(uint64_t);
}

static size_t table_bytes_total = 0;   /* sum of roots' bytes */

/* a walked root's records and prints, shrunk to what they hold: they grew
   by doubling, and the slack counted against the budget (up to half of a
   2-million-record value's table) */
static void root_trim(Root *R) {
    if (R->nsnap && R->nsnap < R->capsnap) {
        uintptr_t *p = realloc(R->snap, R->nsnap * sizeof *p);
        if (p) { R->snap = p; R->capsnap = R->nsnap; }
    }
    if (R->natoms && R->natoms < R->capatoms) {
        uint8_t *pk = realloc(R->akind, R->natoms);
        if (pk) R->akind = pk;
        uint64_t *pf = realloc(R->afp, (size_t)R->natoms * sizeof *pf);
        if (pf) R->afp = pf;
        R->capatoms = R->natoms;   /* each array holds at least that many, shrunk or not */
    }
    if (R->next && R->next < R->capext) {
        uint64_t *p = realloc(R->aext, (size_t)R->next * sizeof *p);
        if (p) { R->aext = p; R->capext = R->next; }
    }
}

static size_t index_bytes(void) {
    return ht_cap * sizeof(HSlot) + rht_cap * 4 + (size_t)capwn * sizeof(WNode) + (size_t)capkn * sizeof(KNode) +
           (size_t)caproots * sizeof(Root);
}

/* free everything a root holds except its slot; unwatches what nobody else watches */
static void root_clear(Root *R) {
    for (uint32_t j = 0; j < R->nnodes; j++) {
        if (j + PREFETCH_AT < R->nnodes && ht_cap) {
            uintptr_t ahead = NODE(R->nodes[j + PREFETCH_AT])->addr;
            PREFETCH(&ht[htag(ahead) & (ht_cap - 1)], 1);
            PREFETCH((void *)ahead, 0);
        }
        uint32_t idx = R->nodes[j];
        WNode *n = NODE(idx);
        int dead = (n->root & DEADBIT) != 0;
        int last = ht_remove(idx);
        if (last && !dead && !(idx & KBIT)) {
            /* a dict or a type: (functions have one global watcher) */
            PyObject *o = (PyObject *)n->addr;
            if (PyDict_Check(o) && !world_unwatchable_dict(o) && !sight_watches(n->addr)) {
                if (PyDict_Unwatch(dict_wid, o) < 0) PyErr_Clear();
            }
        } else if (last && !dead && (idx & KBIT)) {
            PyObject *o = (PyObject *)n->addr;
            if (!world_unwatchable_dict(o) && !sight_watches(n->addr) && PyDict_Unwatch(dict_wid, o) < 0) PyErr_Clear();
        }
        node_release(idx);
    }
    R->nnodes = 0;
    R->nsnap = 0;
    for (uint32_t j = 0; j < R->nrefs; j++) Py_XDECREF(R->refs[j]);
    R->nrefs = 0;
    R->natoms = 0;
    R->next = 0;
    for (int k = 0; k < NKINDS; k++) { Py_CLEAR(R->dg[k]); R->dgver[k] = 0; }
    Py_CLEAR(R->wref);
    R->anchored = 0;
    R->nvown = 0;
    for (uint32_t j = 0; j < R->npk; j++) Py_DECREF(R->pk_key[j]);
    R->npk = 0;
    R->viewonly = 0;
}

static void root_free(uint32_t r) {
    Root *R = &roots[r];
    table_bytes_total -= R->bytes;
    root_clear(R);
    free(R->snap); free(R->nodes); free(R->refs); free(R->akind); free(R->afp); free(R->aext); free(R->vown); free(R->pk_addr); free(R->pk_key);
    rht_remove(r);
    memset(R, 0, sizeof *R);
    R->addr = 0; R->used = 0;
    R->version = 0;
    R->streak = rfree;   /* free-list link */
    rfree = r; rlive--;
}

static long root_new(uintptr_t addr) {
    uint32_t r;
    if (rfree != NONE32) { r = rfree; rfree = roots[r].streak; }
    else {
        if (nroots == caproots) {
            uint32_t nc = caproots ? caproots * 2 : 64;
            Root *p = realloc(roots, (size_t)nc * sizeof *p);
            if (!p) { PyErr_NoMemory(); return -1; }
            roots = p; caproots = nc;
        }
        r = nroots++;
    }
    Root *R = &roots[r];
    memset(R, 0, sizeof *R);
    R->addr = addr; R->used = 1;
    if (rht_add(r) < 0) { R->used = 0; R->streak = rfree; rfree = r; return -1; }
    rlive++;
    R->bytes = root_bytes(R);
    table_bytes_total += R->bytes;
    return (long)r;
}

static inline void mark_dirty(uint32_t r) {
    roots[r].viewonly = 0;
    if (!roots[r].dirty) { roots[r].dirty = 1; c_dirty_marks++; }
}

static int root_owns_views(Root *R, uintptr_t d) {
    for (uint32_t j = 0; j < R->nvown; j++) if (R->vown[j] == d) return 1;
    return 0;
}

/* a str key added to a `vown` dict of root r: held as a possible view (and
   the root dirty) when nothing else has changed; 0 when it is a change */
static int view_add(uint32_t r, uintptr_t d, PyObject *key) {
    Root *R = &roots[r];
    if (R->dirty && !R->viewonly) return 0;
    if (R->npk == R->cappk) {
        uint32_t nc = R->cappk ? R->cappk * 2 : 4;
        if (nc > 64) return 0;
        uintptr_t *pa = realloc(R->pk_addr, (size_t)nc * sizeof *pa);
        if (!pa) return 0;
        R->pk_addr = pa;
        PyObject **pk = realloc(R->pk_key, (size_t)nc * sizeof *pk);
        if (!pk) return 0;
        R->pk_key = pk; R->cappk = nc;
    }
    R->pk_addr[R->npk] = d;
    R->pk_key[R->npk++] = Py_NewRef(key);
    if (!R->dirty) { R->dirty = 1; R->viewonly = 1; }
    c_view_adds++;
    return 1;
}


/* ------------------------------------------------------------ world epoch (decorator hit path)
 * The decorator's fast hit path (cash/decorator/hit_memo.py) keeps a
 * call's result while nothing its key's state segment reads has changed.
 * What that is, the Python side scans once (the code a cached function
 * runs, the globals, closures, defaults and classes it reaches) and hands
 * here to watch. Any change to any of it moves `world_epoch`:
 *   - a world dict (module globals, builtins, sys.modules, os.environ, a
 *     plain dict the code reads): any event, except a rebinding of a str
 *     key that no scanned code names (not in `world_names`) where neither
 *     the old nor the new value is callable or a module (or the name is
 *     quiet: `world_quiet`), and a key set to the object it holds. A loop variable
 *     of a script's top level is rebound on every iteration; the code a
 *     key reads is not. A dict marked UNKEYED counts every event.
 *   - a world type: any type watcher event (tags are assigned when it is
 *     added, and the Python side compares them on every fast hit too).
 *   - any function: any change of its code, defaults or kw-defaults.
 * `cash_epoch` is moved by cash's Python side (`bump_cash`) after anything
 * that is not a plain hit (a miss, a cleared cache, a new registration). */
static uint64_t world_epoch = 1, cash_epoch = 1;
static unsigned long long c_world_bumps, c_world_ignored, c_fast_hits, c_fast_misses;
#define WD_KEYED 1u
#define WD_UNKEYED 2u
/* A world type's `live` tag stands for its `canon` one: the tag it had
 * before cash's own writes to it (see `expect`), which a memo holds. */
/* A world type's `name`, `qualname`, `bases`, `mro` and `meta` are the ones
 * it had when watched: the names held (strong), the rest by address only.
 * Its MRO holds the type itself, and its bases and metaclass may be classes
 * a cell defined: held, they kept a class redefined since alive, listed in
 * its base's ``__subclasses__()`` as plain Python no longer lists it. The
 * addresses are only compared, never read: while a memo checks a type it
 * holds the type, which holds these; a new tuple or metaclass is made
 * before the old one goes, and the change is a type event.
 * With its dict watched (`world_watch_type`) they are what a lookup on it
 * reads, so a memo checks them, not the type's
 * version tag: every write to a class takes a new tag, CPython gives a class
 * at most 1,000, and cash writes its reader wrappers to `threading.Thread`
 * twice per miss -- after ~500 misses the class had no tag left and no memo
 * reading it ever served again. Setting ``__name__`` or ``__qualname__``
 * writes no dict and CPython tells no type watcher of it either. */
typedef struct {
    uintptr_t addr; unsigned flags;
    PyObject *name, *qualname, *bases, *mro, *meta;
} WEnt;
static WEnt *wds = NULL; static size_t wds_cap = 0, wds_used = 0, wds_tomb = 0;  /* world dicts */
static WEnt *wts = NULL; static size_t wts_cap = 0, wts_used = 0, wts_tomb = 0;  /* world types */
static PyObject *world_names = NULL;   /* set of str */
#define WTOMB ((uintptr_t)1)

static WEnt *went_find(WEnt *tab, size_t cap, uintptr_t a) {
    if (!cap) return NULL;
    size_t m = cap - 1, i = hmix(a) & m;
    for (;;) {
        WEnt *e = &tab[i];
        if (e->addr == 0) return NULL;
        if (e->addr == a) return e;
        i = (i + 1) & m;
    }
}

static int went_add(WEnt **tabp, size_t *capp, size_t *usedp, size_t *tombp, uintptr_t a, unsigned flags) {
    WEnt *e = went_find(*tabp, *capp, a);
    if (e) { e->flags |= flags; return 0; }
    if ((*usedp + *tombp + 1) * 2 > *capp) {
        size_t oc = *capp, nc = oc ? oc : 256;
        while ((*usedp + 1) * 4 > nc) nc *= 2;
        WEnt *nt = calloc(nc, sizeof *nt);
        if (!nt) { PyErr_NoMemory(); return -1; }
        for (size_t j = 0; j < oc; j++) {
            WEnt *o = &(*tabp)[j];
            if (o->addr == 0 || o->addr == WTOMB) continue;
            size_t m = nc - 1, i = hmix(o->addr) & m;
            while (nt[i].addr) i = (i + 1) & m;
            nt[i] = *o;
        }
        free(*tabp); *tabp = nt; *capp = nc; *tombp = 0;
    }
    size_t m = *capp - 1, i = hmix(a) & m;
    while ((*tabp)[i].addr && (*tabp)[i].addr != WTOMB) i = (i + 1) & m;
    if ((*tabp)[i].addr == WTOMB) (*tombp)--;
    (*tabp)[i].addr = a; (*tabp)[i].flags = flags;
    (*tabp)[i].name = (*tabp)[i].qualname = (*tabp)[i].bases = (*tabp)[i].mro = (*tabp)[i].meta = NULL; (*usedp)++;
    return 0;
}

/* ``id(dict) -> set of str``: names of a world dict that hold a callable
 * no key finds by name (`world_quiet`): the warnings module's display hooks,
 * which pandas swaps for a recorder and back around every `align`. Still a
 * change when scanned code names them (`world_names`). */
static PyObject *world_quiet = NULL;

static int world_quiet_name(PyObject *d, PyObject *key) {
    if (world_quiet == NULL) return 0;
    PyObject *at = PyLong_FromVoidPtr(d);
    if (!at) { PyErr_Clear(); return 0; }
    PyObject *names = PyDict_GetItemWithError(world_quiet, at);   /* borrowed; int key: no Python code */
    Py_DECREF(at);
    if (!names) { PyErr_Clear(); return 0; }
    int r = PySet_Contains(names, key);   /* str: no Python code */
    if (r < 0) { PyErr_Clear(); return 0; }
    return r;
}

/* `core_epoch` moves with every change but a scoped name's (below): what
 * the hit memo's state compares, besides the scoped names it reads. */
static uint64_t core_epoch = 1;
/* The latest moves of `world_epoch`, each with the namespace it was a
 * plain rebinding in, or 0 for any other change (`world_moved_only_in`):
 * a memo whose world reads no such namespace still holds across them. */
#define WRING 1024
static uint64_t wring_epoch[WRING];
static uintptr_t wring_dict[WRING];
static inline void wring_note(uintptr_t d) {
    wring_epoch[world_epoch % WRING] = world_epoch;
    wring_dict[world_epoch % WRING] = d;
}
/* The same for the moves of `core_epoch` (`core_moved_only_in`): what the
 * state memo compares (a scoped name's change moves `world_epoch` alone). */
static uint64_t cring_epoch[WRING];
static uintptr_t cring_dict[WRING];
static inline void cring_note(uintptr_t d) {
    cring_epoch[core_epoch % WRING] = core_epoch;
    cring_dict[core_epoch % WRING] = d;
}
static inline void world_bump(void) { world_epoch++; core_epoch++; c_world_bumps++; wring_note(0); cring_note(0); }
/* A key of the keyed namespace d named by scanned code, rebound, added or
 * deleted, neither the old nor the new value a callable or a module. */
static inline void world_bump_in(PyObject *d) {
    world_epoch++; core_epoch++; c_world_bumps++; wring_note((uintptr_t)d); cring_note((uintptr_t)d);
}

/* Scoped names (`world_scope`): keys of world dicts that libraries set and
 * put back around nearly every call -- ``warnings.filters`` and the display
 * hooks around each ``warnings.catch_warnings`` (pandas runs one in
 * ``DataFrame.to_string``), ``sys.stderr`` around each
 * ``contextlib.redirect_stderr``. Once any scanned code named one, each such
 * write moved the world, and no cached function in the process was served
 * from its fast path again. A change to a scoped name that scanned code
 * names (and that is not a callable's or a module's change, unless quiet)
 * moves `world_epoch` (every other memo compares it) and the name's own
 * epoch, not `core_epoch`: a hit memo keeps ``(name, epoch)`` among its
 * cells for the scoped names its scan met (`scoped_cells`), and `still_held`
 * compares them.
 *
 * A write that puts back what the latest change of that name replaced, in
 * the same dict, with no other change since (`core_epoch` the same, the
 * name's changes undone last-in first-out) brings the name's epoch back to
 * the one it had: the name is as it was. Each change is pushed with the
 * value it replaced, held so its address is not another object's later.
 * Every other change takes a fresh epoch, never one used before. */
#define SCOPED_MAX 8
#define SCOPED_DEPTH 64
typedef struct { uintptr_t dict; PyObject *old; uint64_t prev, core; } SPush;
static struct {
    PyObject *name;   /* strong */
    uint64_t epoch;
    int depth;
    SPush stack[SCOPED_DEPTH];
} scoped[SCOPED_MAX];
static int nscoped = 0;
static uint64_t scoped_fresh = 1;
static unsigned long long c_scoped_moves, c_scoped_restores;

static int str_equal(PyObject *a, PyObject *b);

static int scoped_index(PyObject *key) {
    for (int i = 0; i < nscoped; i++)
        if (scoped[i].name == key) return i;
    for (int i = 0; i < nscoped; i++)
        if (str_equal(scoped[i].name, key)) return i;
    return -1;
}

static void scoped_change(int i, PyObject *d, PyObject *old, PyObject *nv) {
    world_epoch++;   /* the total: what every other memo compares */
    wring_note((uintptr_t)d);
    c_scoped_moves++;
    int depth = scoped[i].depth;
    if (depth > 0) {
        SPush *t = &scoped[i].stack[depth - 1];
        if (t->dict == (uintptr_t)d && t->old == nv) {
            int restored = t->core == core_epoch;
            uint64_t prev = t->prev;
            scoped[i].depth--;
            /* old is nv: the writer holds it and the dict is about to, so
             * this frees nothing (and runs no Python code) */
            Py_XDECREF(t->old);
            t->old = NULL;
            if (restored) { scoped[i].epoch = prev; c_scoped_restores++; return; }
            scoped[i].epoch = ++scoped_fresh;
            return;
        }
    }
    if (depth < SCOPED_DEPTH) {
        SPush *t = &scoped[i].stack[depth];
        t->dict = (uintptr_t)d; t->old = Py_XNewRef(old); t->prev = scoped[i].epoch; t->core = core_epoch;
        scoped[i].depth = depth + 1;
    } else {
        /* not pushed: no change below it may be undone into an epoch */
        for (int j = 0; j < depth; j++) scoped[i].stack[j].core = 0;
    }
    scoped[i].epoch = ++scoped_fresh;
}

/* d is freed: another dict may come at its address */
static void scoped_forget(PyObject *d) {
    for (int i = 0; i < nscoped; i++)
        for (int j = 0; j < scoped[i].depth; j++)
            if (scoped[i].stack[j].dict == (uintptr_t)d) scoped[i].stack[j].core = 0;
}

/* (name, epoch) of a scoped name still that epoch? (`still_held`) */
static int scoped_holds(PyObject *name, PyObject *held);

static inline int codeish(PyObject *o) { return o != NULL && (PyCallable_Check(o) || PyModule_Check(o)); }

/* The one attribute cash is setting right now (`io_watch.Patches`, which
 * installs its reader wrappers and puts the originals back around every
 * miss): the owner, the dict the set writes, the name, the value being set
 * (NULL: the name is being deleted) and the thread setting it. That one
 * write, on that thread, is no change for a key (keys look through cash's
 * wrappers); any other write meanwhile, by this thread or another, still
 * moves the epoch. Armed by `expect_set` right before the write and cleared
 * by `expect_clear` right after.
 *
 * A type event carries no attribute, so one on the armed thread for the
 * owner or a subclass is passed over; the classes it reached are noted, and
 * once the write is made the owner must hold the value expected and each
 * class the bases and MRO it was watched with (a change to those writes no
 * dict), or the epoch moves. A memo checks a class by what it was watched
 * with (WEnt), not by its version tag, so cash's own writes spend none. */
#define EXPECT_SEEN 16
static struct {
    PyThreadState *ts;   /* NULL: nothing armed */
    PyObject *owner, *dict, *name, *value;   /* strong; value NULL for a delete */
    int nseen;
    PyTypeObject *seen[EXPECT_SEEN];   /* the world types its type events reached */
} expect;

static void expect_settle(void) {
    if (!expect.nseen) return;
    PyObject *now = PyDict_GetItemWithError(expect.dict, expect.name);   /* borrowed */
    if (!now && PyErr_Occurred()) PyErr_Clear();
    if (now != expect.value) { world_bump(); return; }   /* not what cash set: a change */
    for (int i = 0; i < expect.nseen; i++) {
        PyTypeObject *t = expect.seen[i];
        /* bases or MRO moved (no dict write shows it): not cash's write */
        WEnt *e = went_find(wts, wts_cap, (uintptr_t)t);
        if (!e || t->tp_bases != e->bases || t->tp_mro != e->mro) { world_bump(); return; }
    }
}

static void expect_reset(void) {
    if (expect.ts) expect_settle();
    PyObject *o = expect.owner, *d = expect.dict, *n = expect.name, *v = expect.value;
    expect.ts = NULL; expect.nseen = 0;
    expect.owner = expect.dict = expect.name = expect.value = NULL;
    Py_XDECREF(o); Py_XDECREF(d); Py_XDECREF(n); Py_XDECREF(v);
}

static int epoch_is(PyObject *o, uint64_t want);

/* `stored` (a memo's) is t's tag now, or the one t's tag stands for */
static int type_tag_is(PyObject *stored, PyTypeObject *t) {
    (void)stored;   /* the tag the memo was made at: see WEnt */
    if (!wts_used) return 0;
    WEnt *e = went_find(wts, wts_cap, (uintptr_t)t);
    if (!e || !e->bases || !(t->tp_flags & Py_TPFLAGS_HEAPTYPE)) return 0;
    PyHeapTypeObject *h = (PyHeapTypeObject *)t;
    if (e->name != h->ht_name || e->qualname != h->ht_qualname || e->bases != t->tp_bases || e->mro != t->tp_mro ||
        e->meta != (PyObject *)Py_TYPE(t)) {
        world_bump();   /* renamed, rebased or given another metaclass */
        return 0;
    }
    return 1;
}

static int str_equal(PyObject *a, PyObject *b);

static int expected_write(PyDict_WatchEvent ev, PyObject *d, PyObject *key, PyObject *nv) {
    if (!expect.ts || expect.ts != PyThreadState_Get() || d != expect.dict || !key) return 0;
    if (!str_equal(key, expect.name)) return 0;
    if (expect.value == NULL) return ev == PyDict_EVENT_DELETED;
    return (ev == PyDict_EVENT_ADDED || ev == PyDict_EVENT_MODIFIED) && nv == expect.value;
}

static int expected_type(PyTypeObject *t) {
    /* the class whose attribute is being set, or one inheriting it (a
     * type's change is reported down to its subclasses) */
    return expect.ts && expect.ts == PyThreadState_Get() && PyType_Check(expect.owner) &&
           PyType_IsSubtype(t, (PyTypeObject *)expect.owner);
}

static void world_dict_event(WEnt *e, PyDict_WatchEvent ev, PyObject *d, PyObject *key, PyObject *nv) {
    if (ev == PyDict_EVENT_DEALLOCATED) {
        /* Forgotten, not a change: nothing a live memo reads can lead to a
         * dict that dies, as cutting that path moved the epoch already (and
         * the cells a memo starts from are held by it). A function or
         * lambda made and dropped per call would stop every memo here. */
        e->addr = WTOMB; wds_used--; wds_tomb++;
        if (nscoped) scoped_forget(d);
        if (world_quiet != NULL) {   /* its address may be a new dict's next */
            PyObject *at = PyLong_FromVoidPtr(d);
            if (at && PyDict_DelItem(world_quiet, at) < 0) PyErr_Clear();
            Py_XDECREF(at);
            if (!at) PyErr_Clear();
        }
        return;
    }
    if (ev == PyDict_EVENT_MODIFIED && key != NULL && nv != NULL && PyUnicode_CheckExact(key)) {
        /* A key set to the very object it holds (the callback runs before
         * the write) changes nothing a key reads: `warnings.catch_warnings`
         * puts `showwarning` back so on every exit, which pvlib does inside
         * its functions, and each miss then built the state segment again. */
        PyObject *old = PyDict_GetItemWithError(d, key);   /* borrowed; a str key runs no Python code */
        if (old == NULL && PyErr_Occurred()) PyErr_Clear();
        else if (old == nv) { c_world_ignored++; return; }
    }
    int scoped_i = -1, plain_named = 0;
    PyObject *scoped_old = NULL;
    if ((e->flags & WD_UNKEYED) == 0 && key != NULL && PyUnicode_CheckExact(key) && world_names != NULL &&
        (ev == PyDict_EVENT_ADDED || ev == PyDict_EVENT_MODIFIED || ev == PyDict_EVENT_DELETED)) {
        /* str hashes are cached and compared without running Python code */
        int named = PySet_Contains(world_names, key);
        if (named < 0) { PyErr_Clear(); named = 1; }
        PyObject *old = ev == PyDict_EVENT_ADDED ? NULL : PyDict_GetItem(d, key);  /* borrowed */
        int plain = !codeish(old) && !codeish(nv);
        plain_named = named && plain;
        if (!named) {
            if (plain) { c_world_ignored++; return; }
            if (world_quiet_name(d, key)) { c_world_ignored++; return; }
        } else if (nscoped && (plain || world_quiet_name(d, key))) {
            /* a change only memos naming it see (see `scoped`) */
            scoped_i = scoped_index(key);
            scoped_old = old;
        }
    }
    if (expected_write(ev, d, key, nv)) { c_world_ignored++; return; }
    if (scoped_i >= 0) { scoped_change(scoped_i, d, scoped_old, nv); return; }
    if (plain_named) world_bump_in(d);
    else world_bump();
}

/* expect_set(owner, name[, value]): see `expect`; no value: a delete */
static PyObject *py_expect_set(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2 && nargs != 3) { PyErr_SetString(PyExc_TypeError, "expect_set(owner, name[, value])"); return NULL; }
    if (!PyUnicode_CheckExact(args[1])) { PyErr_SetString(PyExc_TypeError, "expect_set: name must be a str"); return NULL; }
    PyObject *dict;
    if (PyType_Check(args[0])) {
        dict = PyType_GetDict((PyTypeObject *)args[0]);   /* new */
        if (!dict) return NULL;
    } else {
        dict = PyObject_GenericGetDict(args[0], NULL);
        if (!dict) { PyErr_Clear(); Py_RETURN_NONE; }   /* no dict: no event to expect */
    }
    expect_reset();
    expect.owner = Py_NewRef(args[0]);
    expect.dict = dict;
    expect.name = Py_NewRef(args[1]);
    expect.value = nargs == 3 ? Py_NewRef(args[2]) : NULL;
    expect.ts = PyThreadState_Get();
    Py_RETURN_NONE;
}

static PyObject *py_expect_clear(PyObject *self, PyObject *noargs) {
    expect_reset();
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------ key recorders
 * record(d) -> KeyRecorder: which keys of the exact dict d change from now
 * on, and what each held before its first change. For a call that may set
 * attributes on an object it was handed: its instance __dict__ is recorded
 * across the body, and only the keys named here are read afterwards
 * (`cash.attribute_replay`). take() stops recording and answers
 * (keys_before, {key: value before or ABSENT}, flags): keys_before is the
 * dict's keys, in order, as they were before its first change (None when
 * nothing changed). flags: REC_CLEARED, REC_CLONED (the dict was cleared or
 * filled whole), REC_GONE (freed), REC_ODD (a key that is not an exact str),
 * REC_FAILED (memory ran out recording), REC_THREAD (a change made on another
 * thread than the one that started recording). A recorder freed without take()
 * stops recording too. Watched with the same dict watcher as the table;
 * a recorded dict is never unwatched under it (`world_unwatchable_dict`). */
enum { REC_CLEARED = 1, REC_CLONED = 2, REC_GONE = 4, REC_ODD = 8, REC_FAILED = 16, REC_THREAD = 32 };

typedef struct {
    PyObject_HEAD
    PyObject *dict;      /* strong while recording */
    PyObject *before;    /* key -> value before its first change, or rec_absent */
    PyObject *keys;      /* the keys before the first change: a list, or NULL */
    PyThreadState *ts;   /* the thread that started recording */
    int flags;
    int active;
} KeyRecorder;

static KeyRecorder **recs = NULL; static size_t nrecs = 0, caprecs = 0;
static PyObject *rec_absent = NULL;   /* the ABSENT marker */

static int rec_iterating = 0;   /* on_dict is walking recs: stopped ones are only NULLed */

static int recorded_dict(uintptr_t a) {
    for (size_t i = 0; i < nrecs; i++) if (recs[i] && (uintptr_t)recs[i]->dict == a) return 1;
    return 0;
}

static void rec_compact(void) {
    if (rec_iterating) return;
    size_t j = 0;
    for (size_t i = 0; i < nrecs; i++) if (recs[i]) recs[j++] = recs[i];
    nrecs = j;
}

static void rec_stop(KeyRecorder *r) {
    if (!r->active) return;
    r->active = 0;
    for (size_t i = 0; i < nrecs; i++) if (recs[i] == r) recs[i] = NULL;
    rec_compact();
    PyObject *d = r->dict;
    r->dict = NULL;
    if (d) {
        if (ht_slot((uintptr_t)d) < 0 && !world_unwatchable_dict(d) && !sight_watches((uintptr_t)d) &&
            PyDict_Unwatch(dict_wid, d) < 0)
            PyErr_Clear();
        Py_DECREF(d);
    }
}

/* an event on a recorded dict (`on_dict`): the old value of its key, once */
static void rec_event(KeyRecorder *r, PyDict_WatchEvent ev, PyObject *d, PyObject *key) {
    if (ev == PyDict_EVENT_DEALLOCATED) { r->flags |= REC_GONE; return; }   /* never: it holds the dict */
    if (PyThreadState_Get() != r->ts) r->flags |= REC_THREAD;
    if (ev == PyDict_EVENT_CLEARED) { r->flags |= REC_CLEARED; return; }
    if (ev == PyDict_EVENT_CLONED) { r->flags |= REC_CLONED; return; }
    if (!key || !PyUnicode_CheckExact(key)) { r->flags |= REC_ODD; return; }
    if (!r->keys) {
        r->keys = PyDict_Keys(d);
        if (!r->keys) { PyErr_Clear(); r->flags |= REC_FAILED; return; }
    }
    int has = PyDict_Contains(r->before, key);
    if (has < 0) { PyErr_Clear(); r->flags |= REC_FAILED; return; }
    if (has) return;
    PyObject *was = PyDict_GetItemWithError(d, key);   /* borrowed; str: no Python code runs */
    if (!was && PyErr_Occurred()) { PyErr_Clear(); r->flags |= REC_FAILED; return; }
    if (PyDict_SetItem(r->before, key, was ? was : rec_absent) < 0) { PyErr_Clear(); r->flags |= REC_FAILED; }
}

static void krec_dealloc(KeyRecorder *r) {
    rec_stop(r);
    Py_XDECREF(r->before);
    Py_XDECREF(r->keys);
    Py_TYPE(r)->tp_free((PyObject *)r);
}

/* take() -> (keys_before | None, {key: value before | ABSENT}, flags); stops recording */
static PyObject *krec_take(KeyRecorder *r, PyObject *noargs) {
    rec_stop(r);
    PyObject *keys = r->keys ? r->keys : Py_None;
    PyObject *res = Py_BuildValue("(OOi)", keys, r->before, r->flags);
    return res;
}

static PyMethodDef krec_methods[] = {{"take", (PyCFunction)krec_take, METH_NOARGS, ""}, {NULL}};
static PyTypeObject KeyRecorderType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cash._cwatch.KeyRecorder", .tp_basicsize = sizeof(KeyRecorder), .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_dealloc = (destructor)krec_dealloc, .tp_methods = krec_methods};

static int ensure_watchers(void);

/* record(d) -> KeyRecorder */
static PyObject *py_record(PyObject *self, PyObject *d) {
    if (!PyDict_CheckExact(d)) { PyErr_SetString(PyExc_TypeError, "record: an exact dict"); return NULL; }
    if (ensure_watchers() < 0) return NULL;
    rec_compact();
    if (nrecs == caprecs) {
        size_t cap = caprecs ? caprecs * 2 : 8;
        KeyRecorder **grown = realloc(recs, cap * sizeof *recs);
        if (!grown) return PyErr_NoMemory();
        recs = grown; caprecs = cap;
    }
    KeyRecorder *r = PyObject_New(KeyRecorder, &KeyRecorderType);
    if (!r) return NULL;
    r->dict = NULL; r->keys = NULL; r->flags = 0; r->active = 0; r->ts = PyThreadState_Get();
    r->before = PyDict_New();
    if (!r->before) { Py_DECREF(r); return NULL; }
    if (PyDict_Watch(dict_wid, d) < 0) { Py_DECREF(r); return NULL; }
    r->dict = Py_NewRef(d);
    r->active = 1;
    recs[nrecs++] = r;
    return (PyObject *)r;
}

static int world_unwatchable_dict(PyObject *o) {
    return went_find(wds, wds_cap, (uintptr_t)o) != NULL || (nrecs && recorded_dict((uintptr_t)o));
}

/* ------------------------------------------------------------ callbacks */
static int str_equal(PyObject *a, PyObject *b) {
    if (a == b) return 1;
    if (!PyUnicode_CheckExact(a) || !PyUnicode_CheckExact(b)) return 0;
    Py_ssize_t n = PyUnicode_GET_LENGTH(a);
    if (n != PyUnicode_GET_LENGTH(b) || PyUnicode_KIND(a) != PyUnicode_KIND(b)) return 0;
    return memcmp(PyUnicode_DATA(a), PyUnicode_DATA(b), (size_t)n * PyUnicode_KIND(a)) == 0;
}

static PyObject *wg_dict;
static int wg_dirty;
static int wg_watched;
static int on_dict(PyDict_WatchEvent ev, PyObject *d, PyObject *key, PyObject *nv) {
    c_events++;
    if (d == wg_dict) wg_dirty = 1;   /* the warnings namespace: looked at in full on the next hit */
    if (nrecs) {
        rec_iterating++;
        for (size_t i = 0; i < nrecs; i++)
            if (recs[i] && recs[i]->dict == d) rec_event(recs[i], ev, d, key);
        rec_iterating--;
        rec_compact();
    }
    if (ev == PyDict_EVENT_DEALLOCATED) sight_dict_gone((uintptr_t)d);
    if (wds_used) {
        WEnt *e = went_find(wds, wds_cap, (uintptr_t)d);
        if (e) world_dict_event(e, ev, d, key, nv);
    }
    long s = ht_slot((uintptr_t)d);
    if (s < 0) return 0;
    /* a str key the dict does not hold yet (-1: not asked yet) */
    int added = key && PyUnicode_CheckExact(key) && (ev == PyDict_EVENT_ADDED || ev == PyDict_EVENT_MODIFIED) ? -1 : 0;
    for (uint32_t i = ht[s].idx; i != NONE32; i = NODE(i)->next) {
        WNode *n = NODE(i);
        if (n->root & DEADBIT) continue;
        uint32_t r = n->root;
        if ((i & KBIT) && key != NULL && ev != PyDict_EVENT_DEALLOCATED) {
            PyObject *k = kn[i & ~KBIT].key;
            if (!str_equal(k, key)) continue;
        }
        if (added && !(i & KBIT) && root_owns_views(&roots[r], (uintptr_t)d)) {
            if (added < 0) {
                /* 3.12 reports a key an instance dict's shared keys already
                   name as MODIFIED, not ADDED */
                added = ev == PyDict_EVENT_ADDED;
                if (!added) {
                    PyObject *was = PyDict_GetItemWithError(d, key);   /* str: hashed and compared in C */
                    added = !was && !PyErr_Occurred();
                    PyErr_Clear();
                }
            }
            if (added && view_add(r, (uintptr_t)d, key)) continue;
        }
        mark_dirty(r);
        if (ev == PyDict_EVENT_DEALLOCATED) {
            n->root |= DEADBIT;
            if (roots[r].addr == (uintptr_t)d || (i & KBIT)) { roots[r].gone = 1; any_gone = 1; }
        } else if ((i & KBIT) && roots[r].anchored && roots[r].nnodes && roots[r].nodes[0] == i) {
            /* the namespace slot that proved the value's identity: rebound or deleted */
            roots[r].gone = 1; any_gone = 1;
        }
    }
    return 0;
}

static int on_type(PyTypeObject *t) {
    c_type_events++;
    if (wts_used && went_find(wts, wts_cap, (uintptr_t)t)) {
        if (expected_type(t) && expect.nseen < EXPECT_SEEN) {
            expect.seen[expect.nseen++] = t;
            c_world_ignored++;
        } else {
            world_bump();
        }
    }
    long s = ht_slot((uintptr_t)t);
    if (s < 0) return 0;
    for (uint32_t i = ht[s].idx; i != NONE32; i = NODE(i)->next) {
        WNode *n = NODE(i);
        if (n->root & DEADBIT) continue;
        mark_dirty(n->root);
    }
    return 0;
}

/* Every function's ``__code__`` set since the watchers were installed,
 * watched or not, and its ``__defaults__`` or ``__kwdefaults__`` set once it
 * had some (`func_sets`): not a function given its first defaults as it is
 * made, which ``collections.namedtuple`` does to each ``__new__``. */
static uint64_t func_sets = 0;

static int on_func(PyFunction_WatchEvent ev, PyFunctionObject *f, PyObject *nv) {
    (void)nv;
    if (ev == PyFunction_EVENT_CREATE) return 0;
    if (ev == PyFunction_EVENT_MODIFY_CODE
        || (ev == PyFunction_EVENT_MODIFY_DEFAULTS && f->func_defaults != NULL)
        || (ev == PyFunction_EVENT_MODIFY_KWDEFAULTS && f->func_kwdefaults != NULL))
        func_sets++;
    if (ev != PyFunction_EVENT_DESTROY) world_bump();
    long s = ht_slot((uintptr_t)f);
    if (s < 0) return 0;
    c_func_events++;
    for (uint32_t i = ht[s].idx; i != NONE32; i = NODE(i)->next) {
        WNode *n = NODE(i);
        if (n->root & DEADBIT) continue;
        mark_dirty(n->root);
        if (ev == PyFunction_EVENT_DESTROY) n->root |= DEADBIT;
    }
    return 0;
}

static int wg_watched;
static int ensure_watchers(void) {
    if (dict_wid < 0) { dict_wid = PyDict_AddWatcher(on_dict); if (dict_wid < 0) return -1; }
    if (wg_dict && !wg_watched) {   /* `warn_watch` came first: watched from here on */
        if (PyDict_Watch(dict_wid, wg_dict) < 0) return -1;
        wg_watched = 1;
    }
    if (type_wid < 0) { type_wid = PyType_AddWatcher(on_type); if (type_wid < 0) return -1; }
    if (func_wid < 0) { func_wid = PyFunction_AddWatcher(on_func); if (func_wid < 0) return -1; }
    return 0;
}

/* ------------------------------------------------------------ type verdicts */
typedef struct {
    PyTypeObject *t;      /* borrowed: identity with tag */
    unsigned int tag;
    int ok;
    Py_ssize_t nslots;
    Py_ssize_t *offsets;
    int views;            /* cash's keyed pickle leaves this class's view attributes out */
} TypeInfo;

static TypeInfo *tinfo = NULL; static size_t tinfo_cap = 0, tinfo_used = 0;

static TypeInfo *tinfo_find(PyTypeObject *t) {
    if (!tinfo_cap) return NULL;
    size_t m = tinfo_cap - 1, i = hmix((uintptr_t)t) & m;
    for (;;) {
        if (tinfo[i].t == NULL) return NULL;
        if (tinfo[i].t == t) return &tinfo[i];
        i = (i + 1) & m;
    }
}

static TypeInfo *tinfo_put(PyTypeObject *t) {
    TypeInfo *e = tinfo_find(t);
    if (e) { free(e->offsets); e->offsets = NULL; e->nslots = 0; e->views = 0; return e; }
    if ((tinfo_used + 1) * 2 > tinfo_cap) {
        size_t nc = tinfo_cap ? tinfo_cap * 2 : 256;
        TypeInfo *nt = calloc(nc, sizeof *nt);
        if (!nt) { PyErr_NoMemory(); return NULL; }
        for (size_t j = 0; j < tinfo_cap; j++) {
            if (!tinfo[j].t) continue;
            size_t m = nc - 1, i = hmix((uintptr_t)tinfo[j].t) & m;
            while (nt[i].t) i = (i + 1) & m;
            nt[i] = tinfo[j];
        }
        free(tinfo); tinfo = nt; tinfo_cap = nc;
    }
    size_t m = tinfo_cap - 1, i = hmix((uintptr_t)t) & m;
    while (tinfo[i].t) i = (i + 1) & m;
    tinfo[i].t = t; tinfo_used++;
    return &tinfo[i];
}

/* the verdict for t, valid only while its version tag is the one it was given at */
static TypeInfo *verdict_of(PyTypeObject *t) {
    TypeInfo *e = tinfo_find(t);
    if (!e) return NULL;
    if (e->ok && (t->tp_version_tag == 0 || t->tp_version_tag != e->tag)) return NULL;
    /* a tag of 0 names no class: a later class at the same address must not
       inherit this verdict (unsound when ok, a missed watch when not) */
    if (!e->ok && (e->tag == 0 || e->tag != t->tp_version_tag)) return NULL;
    return e;
}

/* ------------------------------------------------------------ walk state */
typedef struct { uintptr_t *a; size_t cap, used; } AddrSet;

static int aset_add(AddrSet *S, uintptr_t p) {   /* 1 added, 0 present, -1 error */
    if ((S->used + 1) * 2 > S->cap) {
        size_t nc = S->cap ? S->cap * 2 : 1024;
        uintptr_t *na = calloc(nc, sizeof *na);
        if (!na) { PyErr_NoMemory(); return -1; }
        for (size_t j = 0; j < S->cap; j++) if (S->a[j]) {
            size_t m = nc - 1, i = hmix(S->a[j]) & m;
            while (na[i]) i = (i + 1) & m;
            na[i] = S->a[j];
        }
        free(S->a); S->a = na; S->cap = nc;
    }
    size_t m = S->cap - 1, i = hmix(p) & m;
    while (S->a[i]) { if (S->a[i] == p) return 0; i = (i + 1) & m; }
    S->a[i] = p; S->used++;
    return 1;
}

static int aset_has(const AddrSet *S, uintptr_t p) {
    if (!S->cap) return 0;
    size_t m = S->cap - 1, i = hmix(p) & m;
    while (S->a[i]) { if (S->a[i] == p) return 1; i = (i + 1) & m; }
    return 0;
}

static void aset_clear(AddrSet *S) {
    if (S->cap > (1u << 16)) { free(S->a); S->a = NULL; S->cap = 0; }
    else if (S->a) memset(S->a, 0, S->cap * sizeof *S->a);
    S->used = 0;
}

typedef struct { PyObject **v; size_t n, cap; } ObjVec;
static int ovec_push(ObjVec *V, PyObject *o) {   /* steals nothing: increfs */
    if (V->n == V->cap) {
        size_t nc = V->cap ? V->cap * 2 : 1024;
        PyObject **p = realloc(V->v, nc * sizeof *p);
        if (!p) { PyErr_NoMemory(); return -1; }
        V->v = p; V->cap = nc;
    }
    Py_INCREF(o); V->v[V->n++] = o;
    return 0;
}

static AddrSet visited, typeseen, insttypes;
static AddrSet viewdicts;   /* the instance dicts this walk walked with their views left out */
static ObjVec stack_, keep;

typedef struct {
    Root *R; uint32_t r;
    size_t content;
    int status;            /* A_* when stopping */
    PyObject *detail;      /* new ref: the type to classify or the reason */
    int saw_instances;
    int saw_globals;
    int plain_viewdict;    /* an instance dict walked with its views left out is also reached as a plain dict */
    int dt_named;          /* bit i: the datetime class `dt_types[i]` was recorded (`dt_class`) */
} Walk;

static int root_push_node(Walk *W, uintptr_t addr, PyObject *key) {
    Root *R = W->R;
    if (R->nnodes == R->capnodes) {
        uint32_t nc = R->capnodes ? R->capnodes * 2 : 16;
        uint32_t *p = realloc(R->nodes, (size_t)nc * 4);
        if (!p) { PyErr_NoMemory(); return -1; }
        R->nodes = p; R->capnodes = nc;
    }
    int64_t idx = node_new(addr, W->r, key);
    if (idx < 0) return -1;
    R->nodes[R->nnodes++] = (uint32_t)idx;
    return 0;
}

static int snap_reserve(Root *R, size_t n) {
    if (R->nsnap + n > R->capsnap) {
        size_t nc = R->capsnap ? R->capsnap : 64;
        while (nc < R->nsnap + n) nc *= 2;
        uintptr_t *p = realloc(R->snap, nc * sizeof *p);
        if (!p) { PyErr_NoMemory(); return -1; }
        R->snap = p; R->capsnap = nc;
    }
    return 0;
}

static int root_ref(Root *R, PyObject *o) {
    if (R->nrefs == R->caprefs) {
        uint32_t nc = R->caprefs ? R->caprefs * 2 : 8;
        PyObject **p = realloc(R->refs, (size_t)nc * sizeof *p);
        if (!p) { PyErr_NoMemory(); return -1; }
        R->refs = p; R->caprefs = nc;
    }
    Py_INCREF(o); R->refs[R->nrefs++] = o;
    return 0;
}

static void stop(Walk *W, int status, PyObject *detail) {
    W->status = status;
    Py_XINCREF(detail);
    Py_XSETREF(W->detail, detail);
}

static int push(PyObject *o) { return ovec_push(&stack_, o); }

/* An item read out of a container the walk is visiting: pushed as `push`
   does, marked (the low bit of its pointer, which an object's alignment
   leaves clear) when that container holds the only reference to it. Such
   an object can be reached by no other path, so the walk visits it once
   without asking `visited`: a million records read from bytes are three
   million containers each held once, and the set of their addresses
   (64 MiB, read at random) was a third of the walk. Only the walk's own
   references (`stack_`, `keep`) are added while it runs, and those come
   after it is marked: anything they hold has a count above 1. */
#define LONE_BIT ((uintptr_t)1)
static int push_item(PyObject *o) {
    if (Py_REFCNT(o) != 1) return ovec_push(&stack_, o);
    if (ovec_push(&stack_, o) < 0) return -1;
    stack_.v[stack_.n - 1] = (PyObject *)((uintptr_t)o | LONE_BIT);
    return 0;
}
static inline PyObject *unmark(PyObject *o) { return (PyObject *)((uintptr_t)o & ~LONE_BIT); }

/* a heap class with the plain metaclass that cash's Python side accepted */
static int type_record(Walk *W, PyTypeObject *t);

/* metaclasses besides `type` that change nothing pickle or an attribute
   read of the class sees (`configure(metaclasses=...)`: abc.ABCMeta) */
static PyObject *plain_metas = NULL;

static int plain_meta(PyTypeObject *t) {
    PyTypeObject *m = Py_TYPE(t);
    if (m == &PyType_Type) return 1;
    if (!plain_metas) return 0;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(plain_metas); i++)
        if ((PyObject *)m == PyTuple_GET_ITEM(plain_metas, i)) return 1;
    return 0;
}

/* pickle names obj (a class or a function) by module and qualified name:
   record what that lookup reads. 0 ok, 1 not provable (stop set), -1 error */
static int global_ref(Walk *W, PyObject *obj, PyObject *modname, PyObject *qualname) {
    Root *R = W->R;
    if (!modname || !qualname || !PyUnicode_CheckExact(modname) || !PyUnicode_CheckExact(qualname)) {
        stop(W, A_INELIGIBLE, obj); return 1;
    }
    PyObject *modules = PyImport_GetModuleDict();
    if (!modules || !PyDict_CheckExact(modules)) { stop(W, A_INELIGIBLE, obj); return 1; }
    PyObject *mod = PyDict_GetItemWithError(modules, modname);   /* borrowed */
    if (!mod) { if (PyErr_Occurred()) return -1; stop(W, A_INELIGIBLE, obj); return 1; }
    if (!PyModule_CheckExact(mod)) { stop(W, A_INELIGIBLE, obj); return 1; }
    PyObject *md = PyModule_GetDict(mod);
    if (!md || !PyDict_CheckExact(md)) { stop(W, A_INELIGIBLE, obj); return 1; }
    PyObject *parts = PyUnicode_Split(qualname, s_dot, -1);
    if (!parts) return -1;
    Py_ssize_t np = PyList_GET_SIZE(parts);
    int rc = 0;
    PyObject *cur = NULL;
    for (Py_ssize_t i = 0; i < np && rc == 0; i++) {
        PyObject *comp = PyList_GET_ITEM(parts, i);
        Py_ssize_t cl = PyUnicode_GET_LENGTH(comp);
        if (cl == 0 || PyUnicode_READ_CHAR(comp, 0) == '<' ||
            (cl >= 2 && PyUnicode_READ_CHAR(comp, 0) == '_' && PyUnicode_READ_CHAR(comp, 1) == '_')) {
            stop(W, A_INELIGIBLE, obj); rc = 1; break;
        }
        if (i == 0) {
            if (root_ref(R, modname) < 0 || root_ref(R, comp) < 0) { rc = -1; break; }
            if (root_push_node(W, (uintptr_t)modules, modname) < 0) { rc = -1; break; }
            if (root_push_node(W, (uintptr_t)md, comp) < 0) { rc = -1; break; }
            if (PyDict_Watch(dict_wid, modules) < 0 || PyDict_Watch(dict_wid, md) < 0) { rc = -1; break; }
            cur = PyDict_GetItemWithError(md, comp);
            if (!cur) { if (PyErr_Occurred()) rc = -1; else { stop(W, A_INELIGIBLE, obj); rc = 1; } break; }
        } else {
            if (!PyType_Check(cur) || !plain_meta((PyTypeObject *)cur) ||
                !(((PyTypeObject *)cur)->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                stop(W, A_INELIGIBLE, obj); rc = 1; break;
            }
            int t = type_record(W, (PyTypeObject *)cur);
            if (t) { rc = t; break; }
            cur = _PyType_Lookup((PyTypeObject *)cur, comp);   /* borrowed, runs no code */
            if (!cur) { stop(W, A_INELIGIBLE, obj); rc = 1; break; }
        }
    }
    Py_DECREF(parts);
    if (rc) return rc;
    if (cur != obj) { stop(W, A_INELIGIBLE, obj); return 1; }
    if (!W->saw_globals && ext_registry) {
        /* copyreg's extension codes: pickle asks them for every global it writes */
        if (root_push_node(W, (uintptr_t)ext_registry, NULL) < 0) return -1;
        if (PyDict_Watch(dict_wid, ext_registry) < 0) return -1;
    }
    W->saw_globals = 1;
    return 0;
}

/* a class pickle reads (an instance's type, or a class named on the way to a
   global): its version tag (moves on any change to it or a base), watched;
   its qualified name. Once per root. */
static int type_record(Walk *W, PyTypeObject *t) {
    Root *R = W->R;
    int a = aset_add(&typeseen, (uintptr_t)t);
    if (a < 0) return -1;
    if (a == 0) return 0;
    if (!(t->tp_flags & Py_TPFLAGS_HEAPTYPE) || !plain_meta(t)) {
        stop(W, A_INELIGIBLE, (PyObject *)t); return 1;
    }
    PyTypeObject *meta = Py_TYPE(t);
    if (meta != &PyType_Type) {
        /* the metaclass: its version tag (a method added to it), and
           copyreg's reducer table at it, which pickle asks of the class */
        int mr = type_record(W, meta);
        if (mr) return mr;
        if (dispatch_table) {
            if (root_push_node(W, (uintptr_t)dispatch_table, (PyObject *)meta) < 0) return -1;
            if (PyDict_Watch(dict_wid, dispatch_table) < 0) return -1;
            PyObject *reg = PyDict_GetItemWithError(dispatch_table, (PyObject *)meta);
            if (reg) { stop(W, A_INELIGIBLE, (PyObject *)t); return 1; }
            if (PyErr_Occurred()) return -1;
        }
    }
    if (t->tp_version_tag == 0 && !PyUnstable_Type_AssignVersionTag(t)) {
        stop(W, A_INELIGIBLE, (PyObject *)t); return 1;
    }
    if (PyType_Watch(type_wid, (PyObject *)t) < 0) return -1;
    PyObject *qn = ((PyHeapTypeObject *)t)->ht_qualname;
    if (root_ref(R, (PyObject *)t) < 0 || root_ref(R, qn) < 0) return -1;
    if (root_push_node(W, (uintptr_t)t, NULL) < 0) return -1;
    if (snap_reserve(R, 4) < 0) return -1;
    R->snap[R->nsnap++] = R_TYPE;
    R->snap[R->nsnap++] = (uintptr_t)t;
    R->snap[R->nsnap++] = (uintptr_t)t->tp_version_tag;
    R->snap[R->nsnap++] = (uintptr_t)qn;
    return 0;
}

/* a class as a value (pickled by name) */
static int class_value(Walk *W, PyTypeObject *t) {
    if (!(t->tp_flags & Py_TPFLAGS_HEAPTYPE) || !plain_meta(t)) {
        stop(W, A_INELIGIBLE, (PyObject *)t); return 1;
    }
    int r = type_record(W, t);
    if (r) return r;
    PyObject *mod = PyDict_GetItemWithError(t->tp_dict, s_module);
    if (!mod && PyErr_Occurred()) return -1;
    return global_ref(W, (PyObject *)t, mod, ((PyHeapTypeObject *)t)->ht_qualname);
}

static int func_value(Walk *W, PyFunctionObject *f) {
    Root *R = W->R;
    PyObject *qn = f->func_qualname, *mn = f->func_module;
    if (!qn || !mn) { stop(W, A_INELIGIBLE, (PyObject *)f); return 1; }
    if (root_ref(R, qn) < 0 || root_ref(R, mn) < 0) return -1;
    if (root_push_node(W, (uintptr_t)f, NULL) < 0) return -1;
    if (snap_reserve(R, 4) < 0) return -1;
    R->snap[R->nsnap++] = R_FUNC;
    R->snap[R->nsnap++] = (uintptr_t)f;
    R->snap[R->nsnap++] = (uintptr_t)qn;
    R->snap[R->nsnap++] = (uintptr_t)mn;
    return global_ref(W, (PyObject *)f, mn, qn);
}

/* datetime.datetime, .date, .time, .timedelta (`exec_module`), each with
   the module and qualified name pickle finds it by; NULL without them */
static PyTypeObject *dt_types[4];
static PyObject *dt_mods[4], *dt_quals[4];

/* which of `dt_types` t is, for a naive one (no tzinfo: a tzinfo is an
   object of its own, perhaps the user's); -1 for anything else */
static inline int dt_index(PyObject *o, PyTypeObject *t) {
    if (t == dt_types[0]) return _PyDateTime_HAS_TZINFO(o) ? -1 : 0;
    if (t == dt_types[1]) return 1;
    if (t == dt_types[2]) return _PyDateTime_HAS_TZINFO(o) ? -1 : 2;
    if (t == dt_types[3]) return 3;
    return -1;
}

static inline int is_atom(PyObject *o, PyTypeObject *t) {
    return o == Py_None || t == &PyLong_Type || t == &PyUnicode_Type || t == &PyFloat_Type ||
           t == &PyBytes_Type || t == &PyBool_Type || (dt_types[0] && dt_index(o, t) >= 0);
}

static size_t atom_size(PyObject *o, PyTypeObject *t) {
    if (t == &PyUnicode_Type) return 40 + (size_t)PyUnicode_GET_LENGTH(o) * PyUnicode_KIND(o);
    if (t == &PyBytes_Type) return 33 + (size_t)PyBytes_GET_SIZE(o);
    if (dt_types[0] && dt_index(o, t) >= 0) return (size_t)t->tp_basicsize;
    return 24;
}

static int global_ref(Walk *W, PyObject *obj, PyObject *modname, PyObject *qualname);

/* a naive datetime pickles as its class, named, and its bytes: what finding
   the class by name reads, and copyreg's reducer table at it, recorded once
   per walk. Its class is a static type, which nothing can change. 0 ok,
   1 not provable (stop set), -1 error */
static int dt_class(Walk *W, PyObject *o, PyTypeObject *t) {
    int i = dt_index(o, t);
    if (i < 0 || (W->dt_named & (1 << i))) return 0;
    int g = global_ref(W, (PyObject *)t, dt_mods[i], dt_quals[i]);
    if (g) return g;
    if (dispatch_table) {
        if (root_push_node(W, (uintptr_t)dispatch_table, (PyObject *)t) < 0) return -1;
        if (PyDict_Watch(dict_wid, dispatch_table) < 0) return -1;
        PyObject *reg = PyDict_GetItemWithError(dispatch_table, (PyObject *)t);
        if (reg) { stop(W, A_INELIGIBLE, (PyObject *)t); return 1; }
        if (PyErr_Occurred()) return -1;
    }
    W->dt_named |= 1 << i;
    return 0;
}

/* an atom met in a walk: its size counted, a datetime's class recorded
   (`dt_class`). 0 ok, 1 stop, -1 error */
static inline int atom_seen(Walk *W, PyObject *o, PyTypeObject *t) {
    W->content += atom_size(o, t);
    if (!dt_types[0] || t == &PyFloat_Type || t == &PyLong_Type || t == &PyUnicode_Type) return 0;
    return dt_class(W, o, t);
}

/* an int's print beyond what `atom_print` reads in place */
static int int_print(PyObject *x, uint64_t *fp) {
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(x, &overflow);
    if (v == -1 && PyErr_Occurred()) { PyErr_Clear(); return -1; }
    if (!overflow) {
        if (v < 0) { *fp = 0 - (uint64_t)v; return AK_NEGINT; }
        *fp = (uint64_t)v;
        return AK_INT;
    }
    if (overflow < 0) return -1;
    unsigned long long u = PyLong_AsUnsignedLongLong(x);
    if (u == (unsigned long long)-1 && PyErr_Occurred()) { PyErr_Clear(); return -1; }
    *fp = (uint64_t)u;
    return AK_INT;
}

/* What an atom reads as, beside its address: a kind (`AK_*`) and a word, a
   float's bits or an int's magnitude (its sign in the kind), for one from
   -2**63 to 2**64; a str's or bytes' hash (cached on the object), with its
   length and its first 8 data bytes in `ext`, exact for a short one. 0 when
   it needs none: None, a bool and an immortal int or str (the small ints,
   interned strs) are never freed, so their address stays theirs; nor does
   anything but an atom. -1 when it has none: an int past those bounds,
   held instead. Floats first: the commonest, and never immortal. */
static inline int atom_print(PyObject *x, PyTypeObject *t, uint64_t *fp, uint64_t ext[2]) {
    if (t == &PyFloat_Type) {
        double d = PyFloat_AS_DOUBLE(x);
        memcpy(fp, &d, sizeof d);
        return AK_FLOAT;
    }
    if (t == &PyLong_Type) {
        if (_Py_IsImmortal(x)) return 0;
#if PyLong_SHIFT == 30
        /* up to two digits, read in place */
        uintptr_t tag = ((PyLongObject *)x)->long_value.lv_tag;
        size_t nd = tag >> _PyLong_NON_SIZE_BITS;
        if (nd <= 2) {
            const digit *d = ((PyLongObject *)x)->long_value.ob_digit;
            *fp = nd == 0 ? 0 : nd == 1 ? (uint64_t)d[0] : ((uint64_t)d[0] | (uint64_t)d[1] << PyLong_SHIFT);
            return (tag & _PyLong_SIGN_MASK) == 2 ? AK_NEGINT : AK_INT;
        }
#endif
        return int_print(x, fp);
    }
    if (t != &PyUnicode_Type && t != &PyBytes_Type) {
        int i = dt_types[0] ? dt_index(x, t) : -1;
        if (i < 0) return 0;
        /* exact: every field it pickles from, and which class. A datetime,
           a date or a time packs into the word (a datetime's fields take
           61 bits; the class the top two): two million of them in a
           watched list cost 8 bytes each beside their pointers, not 24 */
        if (i == 3) {
            int v[3] = {PyDateTime_DELTA_GET_DAYS(x), PyDateTime_DELTA_GET_SECONDS(x),
                        PyDateTime_DELTA_GET_MICROSECONDS(x)};
            uint8_t b[16] = {0};
            memcpy(b, v, sizeof v);
            memcpy(fp, b, 8);
            memcpy(&ext[0], b + 8, 8);
            ext[1] = 0;
            return AK_DELTA;
        }
        uint64_t w = (uint64_t)(i + 1) << 62;
        if (i <= 1) {
            w |= (uint64_t)PyDateTime_GET_YEAR(x) << 47 | (uint64_t)PyDateTime_GET_MONTH(x) << 43 |
                 (uint64_t)PyDateTime_GET_DAY(x) << 38;
        }
        if (i == 0) {
            w |= (uint64_t)PyDateTime_DATE_GET_HOUR(x) << 33 | (uint64_t)PyDateTime_DATE_GET_MINUTE(x) << 27 |
                 (uint64_t)PyDateTime_DATE_GET_SECOND(x) << 21 | (uint64_t)PyDateTime_DATE_GET_MICROSECOND(x) << 1 |
                 (uint64_t)(PyDateTime_DATE_GET_FOLD(x) & 1);
        } else if (i == 2) {
            w |= (uint64_t)PyDateTime_TIME_GET_HOUR(x) << 33 | (uint64_t)PyDateTime_TIME_GET_MINUTE(x) << 27 |
                 (uint64_t)PyDateTime_TIME_GET_SECOND(x) << 21 | (uint64_t)PyDateTime_TIME_GET_MICROSECOND(x) << 1 |
                 (uint64_t)(PyDateTime_TIME_GET_FOLD(x) & 1);
        }
        *fp = w;
        return AK_DATETIME;
    }
    if (_Py_IsImmortal(x)) return 0;
    Py_hash_t h = t == &PyUnicode_Type ? ((PyASCIIObject *)x)->hash : -1;   /* cached */
    if (h == -1) h = PyObject_Hash(x);
    if (h == -1 && PyErr_Occurred()) { PyErr_Clear(); return -1; }
    *fp = (uint64_t)h;
    const char *data;
    size_t nbytes;
    if (t == &PyUnicode_Type) {
        Py_ssize_t n = PyUnicode_GET_LENGTH(x);
        int kind = PyUnicode_KIND(x);
        ext[0] = (uint64_t)n | (uint64_t)kind << 56;
        data = (const char *)PyUnicode_DATA(x);
        nbytes = (size_t)n * (size_t)kind;
    } else {
        ext[0] = (uint64_t)PyBytes_GET_SIZE(x);
        data = PyBytes_AS_STRING(x);
        nbytes = (size_t)PyBytes_GET_SIZE(x);
    }
    ext[1] = 0;
    memcpy(&ext[1], data, nbytes < 8 ? nbytes : 8);
    return t == &PyUnicode_Type ? AK_STR : AK_BYTES;
}

/* An item a record holds by address: an atom is counted as content, and
   what it reads as is recorded (`atom_print`), in the records' order, for
   `verify` to compare beside the pointers. `scores[0] = f()` frees the old
   float, and the new one is often made where it was: the pointers compare
   equal, and the old digest was served. Not held: a root keeping the
   user's old strings alive kept them for as long as it stood. An int with
   no print is held instead. Anything else is walked, its own record or
   watch proving it unchanged. Only atoms: a share check counts references
   to the user's containers and objects, never to values. */
static int record_item(Walk *W, PyObject *x) {
    PyTypeObject *xt = Py_TYPE(x);
    if (!is_atom(x, xt)) return push_item(x);
    int seen = atom_seen(W, x, xt);
    if (seen) return seen < 0 ? -1 : 1;
    uint64_t fp, ext[2];
    int k = atom_print(x, xt, &fp, ext);
    if (k == 0) return 0;
    Root *R = W->R;
    if (k < 0) return root_ref(R, x);
    if (R->natoms == R->capatoms) {
        uint32_t nc = R->capatoms ? R->capatoms * 2 : 16;
        uint8_t *pk = realloc(R->akind, nc);
        if (!pk) { PyErr_NoMemory(); return -1; }
        R->akind = pk;
        uint64_t *pf = realloc(R->afp, (size_t)nc * sizeof *pf);
        if (!pf) { PyErr_NoMemory(); return -1; }
        R->afp = pf; R->capatoms = nc;
    }
    R->akind[R->natoms] = (uint8_t)k;
    R->afp[R->natoms++] = fp;
    if (AK_EXT(k)) {
        if (R->next + 2 > R->capext) {
            uint32_t nc = R->capext ? R->capext * 2 : 16;
            uint64_t *p = realloc(R->aext, (size_t)nc * sizeof *p);
            if (!p) { PyErr_NoMemory(); return -1; }
            R->aext = p; R->capext = nc;
        }
        R->aext[R->next++] = ext[0];
        R->aext[R->next++] = ext[1];
    }
    return 0;
}

/* where `verify` is in the prints */
typedef struct { uint32_t j, e; } Prints;

/* is x, an item a record held at the address it holds now, still the atom
   printed there? A new one made where it was freed reads otherwise, or
   puts the prints out of step: 1 yes, 0 no */
static inline int print_same(Root *R, Prints *c, PyObject *x) {
    uint64_t fp, ext[2];
    int k = atom_print(x, Py_TYPE(x), &fp, ext);
    if (k <= 0) return 1;   /* not printed: `verify` counts the prints read */
    uint32_t j = c->j++;
    if (j >= R->natoms || R->akind[j] != k || R->afp[j] != fp) return 0;
    if (AK_EXT(k)) {
        if (c->e + 2 > R->next || R->aext[c->e] != ext[0] || R->aext[c->e + 1] != ext[1]) return 0;
        c->e += 2;
    }
    return 1;
}

static PyObject *set_dummy = NULL;

/* a view the keyed pickle leaves out of its owner's state (`views_of`):
   what decides that it is one -- its class and the pointers it holds in
   its slots and dict -- is recorded, not what it points at (its owner's
   own values, walked there). Python vetted its class (`views_of`). */
static int view_record(Walk *W, PyObject *v) {
    Root *R = W->R;
    PyTypeObject *vt = Py_TYPE(v);
    if (!(vt->tp_flags & Py_TPFLAGS_HEAPTYPE)) { stop(W, A_INELIGIBLE, v); return 1; }
    if (vt->tp_version_tag == 0 && !PyUnstable_Type_AssignVersionTag(vt)) { stop(W, A_INELIGIBLE, v); return 1; }
    int a = aset_add(&typeseen, (uintptr_t)vt);
    if (a < 0) return -1;
    if (a == 1) {
        if (PyType_Watch(type_wid, (PyObject *)vt) < 0) return -1;
        if (root_ref(R, (PyObject *)vt) < 0) return -1;
        if (root_push_node(W, (uintptr_t)vt, NULL) < 0) return -1;
        if (snap_reserve(R, 4) < 0) return -1;
        R->snap[R->nsnap++] = R_TYPE;
        R->snap[R->nsnap++] = (uintptr_t)vt;
        R->snap[R->nsnap++] = (uintptr_t)vt->tp_version_tag;
        R->snap[R->nsnap++] = (uintptr_t)((PyHeapTypeObject *)vt)->ht_qualname;
        if (root_ref(R, ((PyHeapTypeObject *)vt)->ht_qualname) < 0) return -1;
    }
    /* every object slot of every class in its MRO */
    PyObject *mro = vt->tp_mro;
    if (!mro || !PyTuple_Check(mro)) { stop(W, A_INELIGIBLE, v); return 1; }
    Py_ssize_t offs[64]; size_t n = 0;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(mro); i++) {
        PyTypeObject *k = (PyTypeObject *)PyTuple_GET_ITEM(mro, i);
        if (k == &PyBaseObject_Type) continue;
        if (!(k->tp_flags & Py_TPFLAGS_HEAPTYPE)) { stop(W, A_INELIGIBLE, v); return 1; }
        PyMemberDef *m = k->tp_members;   /* a heap class: its __slots__ (and offsets of __dict__, __weakref__) */
        for (; m && m->name; m++) {
            if (m->type != Py_T_OBJECT_EX) continue;
            if (m->offset <= 0 || m->offset + (Py_ssize_t)sizeof(PyObject *) > vt->tp_basicsize) { stop(W, A_INELIGIBLE, v); return 1; }
            int dup = 0;
            for (size_t j = 0; j < n; j++) if (offs[j] == m->offset) dup = 1;
            if (dup) continue;
            if (n == 64) { stop(W, A_INELIGIBLE, v); return 1; }
            offs[n++] = m->offset;
        }
    }
    PyObject *d = NULL;
    if (vt->tp_dictoffset != 0 || (vt->tp_flags & Py_TPFLAGS_MANAGED_DICT)) {
        d = PyObject_GenericGetDict(v, NULL);
        if (!d) return -1;
        if (!PyDict_CheckExact(d)) { Py_DECREF(d); stop(W, A_INELIGIBLE, v); return 1; }
        /* any change to it: a node of its own, its values not walked */
        if (root_push_node(W, (uintptr_t)d, NULL) < 0 || PyDict_Watch(dict_wid, d) < 0 ||
            ovec_push(&keep, d) < 0) { Py_DECREF(d); return -1; }
        Py_DECREF(d);   /* kept alive by keep for the walk, by v after it */
    }
    if (snap_reserve(R, 4 + 2 * n) < 0) return -1;
    R->snap[R->nsnap++] = R_VIEW | ((uintptr_t)n << 8);
    R->snap[R->nsnap++] = (uintptr_t)v;
    R->snap[R->nsnap++] = (uintptr_t)vt;
    R->snap[R->nsnap++] = (uintptr_t)d;
    for (size_t j = 0; j < n; j++) {
        R->snap[R->nsnap++] = (uintptr_t)offs[j];
        R->snap[R->nsnap++] = (uintptr_t)*(PyObject **)((char *)v + offs[j]);
    }
    W->content += (size_t)vt->tp_basicsize;
    return 0;
}

/* the keys a re-arm must find to be views to keep the digests (`arm_value`) */
static uintptr_t *kp_addr = NULL; static PyObject **kp_key = NULL; static uint8_t *kp_ok = NULL;
static uint32_t nkp = 0;

/* an instance's dict when its key leaves the views in *views* out: watched,
   its other values walked, each view only recorded (`view_record`) */
static int dict_with_views(Walk *W, PyObject *d, PyObject *views) {
    int rc;
    int added = aset_add(&visited, (uintptr_t)d);
    if (added < 0) return -1;
    if (added == 0) { W->plain_viewdict = 1; return 0; }   /* walked already, all of it as content */
    if (aset_add(&viewdicts, (uintptr_t)d) < 0) return -1;
    if (ovec_push(&keep, d) < 0) return -1;
    W->content += 64 + (size_t)PyDict_GET_SIZE(d) * 24;
    if (root_push_node(W, (uintptr_t)d, NULL) < 0) return -1;
    if (PyDict_Watch(dict_wid, d) < 0) return -1;
    Py_ssize_t pos = 0; PyObject *k, *v;
    while (PyDict_Next(d, &pos, &k, &v)) {
        PyTypeObject *kt = Py_TYPE(k), *vt = Py_TYPE(v);
        if (is_atom(k, kt)) { if ((rc = atom_seen(W, k, kt)) != 0) return rc; } else if (push_item(k) < 0) return -1;
        int is_view = PyUnicode_CheckExact(k) ? PySet_Contains(views, k) : 0;
        if (is_view < 0) return -1;
        if (is_view) {
            for (uint32_t j = 0; j < nkp; j++)
                if (kp_addr[j] == (uintptr_t)d && str_equal(kp_key[j], k)) kp_ok[j] = 1;
            int r = view_record(W, v);
            if (r) return r;
            continue;
        }
        if (is_atom(v, vt)) { if ((rc = atom_seen(W, v, vt)) != 0) return rc; } else if (push_item(v) < 0) return -1;
    }
    return 0;
}

/* walk one container popped from the stack: 0 ok, 1 stop, -1 error */
static int visit(Walk *W, PyObject *o) {
    Root *R = W->R;
    PyTypeObject *t = Py_TYPE(o);
    int rc;
    if (t == &PyDict_Type) {
        W->content += 64 + (size_t)PyDict_GET_SIZE(o) * 24;
        if (root_push_node(W, (uintptr_t)o, NULL) < 0) return -1;
        if (PyDict_Watch(dict_wid, o) < 0) return -1;
        Py_ssize_t pos = 0; PyObject *k, *v;
        while (PyDict_Next(o, &pos, &k, &v)) {
            PyTypeObject *kt = Py_TYPE(k), *vt = Py_TYPE(v);
            if (is_atom(k, kt)) { if ((rc = atom_seen(W, k, kt)) != 0) return rc; } else if (push_item(k) < 0) return -1;
            if (is_atom(v, vt)) { if ((rc = atom_seen(W, v, vt)) != 0) return rc; } else if (push_item(v) < 0) return -1;
        }
        return 0;
    }
    if (t == &PyList_Type) {
        Py_ssize_t n = PyList_GET_SIZE(o);
        W->content += 56 + (size_t)n * 8;
        if (snap_reserve(R, 2 + (size_t)n) < 0) return -1;
        size_t at = R->nsnap;
        uint32_t printed = R->natoms;
        R->snap[R->nsnap++] = R_LIST | ((uintptr_t)n << 8);
        R->snap[R->nsnap++] = (uintptr_t)o;
        PyObject **items = ((PyListObject *)o)->ob_item;
        if (n) memcpy(&R->snap[R->nsnap], items, (size_t)n * sizeof(PyObject *));
        R->nsnap += (size_t)n;
        for (Py_ssize_t i = 0; i < n; i++)
            if ((rc = record_item(W, ((PyListObject *)o)->ob_item[i])) != 0) return rc;
        if (R->natoms != printed) R->snap[at] |= R_PRINTS;
        return 0;
    }
    if (t == &PyTuple_Type) {
        /* immutable, but one made where another was freed is another value:
           recorded, its items held as a list's are */
        Py_ssize_t n = PyTuple_GET_SIZE(o);
        W->content += 40 + (size_t)n * 8;
        if (snap_reserve(R, 2 + (size_t)n) < 0) return -1;
        size_t at = R->nsnap;
        uint32_t printed = R->natoms;
        R->snap[R->nsnap++] = R_TUPLE | ((uintptr_t)n << 8);
        R->snap[R->nsnap++] = (uintptr_t)o;
        for (Py_ssize_t i = 0; i < n; i++) R->snap[R->nsnap++] = (uintptr_t)PyTuple_GET_ITEM(o, i);
        for (Py_ssize_t i = 0; i < n; i++)
            if ((rc = record_item(W, PyTuple_GET_ITEM(o, i))) != 0) return rc;
        if (R->natoms != printed) R->snap[at] |= R_PRINTS;
        return 0;
    }
    if (t == &PySet_Type || t == &PyFrozenSet_Type) {
        PySetObject *so = (PySetObject *)o;
        Py_ssize_t n = so->used;
        W->content += 200 + (size_t)n * 16;
        if (snap_reserve(R, 2 + (size_t)n) < 0) return -1;
        size_t at = R->nsnap;
        uint32_t printed = R->natoms;
        R->snap[R->nsnap++] = (t == &PySet_Type ? R_SET : R_FSET) | ((uintptr_t)n << 8);
        R->snap[R->nsnap++] = (uintptr_t)o;
        Py_ssize_t seen = 0;
        for (Py_ssize_t i = 0; i <= so->mask && seen < n; i++) {
            PyObject *x = so->table[i].key;
            if (!x || x == set_dummy) continue;
            seen++;
            R->snap[R->nsnap++] = (uintptr_t)x;
            if ((rc = record_item(W, x)) != 0) return rc;
        }
        if (seen != n) { stop(W, A_INELIGIBLE, o); return 1; }
        if (R->natoms != printed) R->snap[at] |= R_PRINTS;
        return 0;
    }
    if (t == &PyFunction_Type) return func_value(W, (PyFunctionObject *)o);
    if (PyType_Check(o)) return class_value(W, (PyTypeObject *)o);

    /* an instance of a class cash's Python side vetted */
    TypeInfo *ti = verdict_of(t);
    if (!ti) { stop(W, A_NEED_TYPE, (PyObject *)t); return 1; }
    if (!ti->ok) { stop(W, A_INELIGIBLE, (PyObject *)t); return 1; }
    W->saw_instances = 1;
    int a = aset_add(&insttypes, (uintptr_t)t);
    if (a < 0) return -1;
    if (a == 1) {
        /* first instance of t in this value: the class (its version tag and
           how pickle finds it by name) and copyreg's reducer table at t */
        if (t->tp_version_tag != ti->tag) { stop(W, A_NEED_TYPE, (PyObject *)t); return 1; }
        int tr = type_record(W, t);
        if (tr) return tr;
        PyObject *mod = PyDict_GetItemWithError(t->tp_dict, s_module);
        if (!mod && PyErr_Occurred()) return -1;
        int g = global_ref(W, (PyObject *)t, mod, ((PyHeapTypeObject *)t)->ht_qualname);
        if (g) return g;
        if (dispatch_table) {
            if (root_push_node(W, (uintptr_t)dispatch_table, (PyObject *)t) < 0) return -1;
            if (PyDict_Watch(dict_wid, dispatch_table) < 0) return -1;
            PyObject *reg = PyDict_GetItemWithError(dispatch_table, (PyObject *)t);
            if (reg) { stop(W, A_INELIGIBLE, (PyObject *)t); return 1; }
            if (PyErr_Occurred()) return -1;
        }
    }
    PyObject *d = NULL;
    if (t->tp_dictoffset != 0 || (t->tp_flags & Py_TPFLAGS_MANAGED_DICT)) {
        d = PyObject_GenericGetDict(o, NULL);    /* materialises it, once */
        if (!d) return -1;
        if (!PyDict_CheckExact(d)) { Py_DECREF(d); stop(W, A_INELIGIBLE, o); return 1; }
        /* an instance attribute pickle would call in place of the class's */
        PyObject *names[3] = {s_getstate, s_reduce, s_reduce_ex};
        for (int i = 0; i < 3; i++) {
            PyObject *x = PyDict_GetItemWithError(d, names[i]);
            if (x) { Py_DECREF(d); stop(W, A_INELIGIBLE, o); return 1; }
            if (PyErr_Occurred()) { Py_DECREF(d); return -1; }
        }
    }
    Py_ssize_t ns = ti->nslots;
    W->content += (size_t)t->tp_basicsize;
    if (snap_reserve(R, 4 + (size_t)ns) < 0) { Py_XDECREF(d); return -1; }
    size_t at = R->nsnap;
    uint32_t printed = R->natoms;
    R->snap[R->nsnap++] = R_INST | ((uintptr_t)ns << 8);
    R->snap[R->nsnap++] = (uintptr_t)o;
    R->snap[R->nsnap++] = (uintptr_t)t;
    R->snap[R->nsnap++] = (uintptr_t)d;
    for (Py_ssize_t i = 0; i < ns; i++) {
        PyObject *x = *(PyObject **)((char *)o + ti->offsets[i]);
        R->snap[R->nsnap++] = (uintptr_t)x;
        if (x && (rc = record_item(W, x)) != 0) { Py_XDECREF(d); return rc; }
    }
    if (R->natoms != printed) R->snap[at] |= R_PRINTS;
    if (d && ti->views && views_of) {
        if (R->nvown == R->capvown) {
            uint32_t nc = R->capvown ? R->capvown * 2 : 4;
            uintptr_t *p = realloc(R->vown, (size_t)nc * sizeof *p);
            if (!p) { Py_DECREF(d); PyErr_NoMemory(); return -1; }
            R->vown = p; R->capvown = nc;
        }
        R->vown[R->nvown++] = (uintptr_t)d;
        /* runs Python: `ti` may move, nothing below reads it */
        PyObject *views = PyObject_CallOneArg(views_of, o);
        if (!views) { Py_DECREF(d); return -1; }
        if (!PyAnySet_CheckExact(views)) { Py_DECREF(views); Py_DECREF(d); stop(W, A_INELIGIBLE, o); return 1; }
        if (PySet_GET_SIZE(views) > 0) {
            int r = dict_with_views(W, d, views);
            Py_DECREF(views);
            Py_DECREF(d);
            return r;
        }
        Py_DECREF(views);
    }
    if (d) {
        int r = push(d);
        Py_DECREF(d);
        if (r < 0) return -1;
    }
    return 0;
}

/* ------------------------------------------------------------ verify */
static PyObject *weak_target(PyObject *wref) {   /* borrowed or NULL */
#if PY_VERSION_HEX >= 0x030D0000
    PyObject *o = NULL;
    if (PyWeakref_GetRef(wref, &o) < 0) { PyErr_Clear(); return NULL; }
    if (!o) return NULL;
    Py_DECREF(o);   /* the caller holds the value itself */
    return o;
#else
    PyObject *o = PyWeakref_GET_OBJECT(wref);
    return o == Py_None ? NULL : o;
#endif
}

/* does every record still read as it did? Preorder: a container is compared
   before anything it holds is read. Returns 1 same, 0 changed, -1 error. */
static int verify(Root *R) {
    uintptr_t *s = R->snap, *end = R->snap + R->nsnap;
    Prints c = {0, 0};
    PyTypeObject *last_t = NULL;   /* the class of the instance before, and its verdict */
    TypeInfo *last_ti = NULL;
    while (s < end) {
        uintptr_t h = s[0];
        int kind = (int)(h & 0x7F), prints = (h & R_PRINTS) != 0;
        size_t n = (size_t)(h >> 8);
        PyObject *o = (PyObject *)s[1];
        switch (kind) {
        case R_LIST:
            if (Py_TYPE(o) != &PyList_Type || (size_t)PyList_GET_SIZE(o) != n) return 0;
            if (!prints) {
                if (n && memcmp(((PyListObject *)o)->ob_item, &s[2], n * sizeof(PyObject *)) != 0) return 0;
            } else {
                PyObject **items = ((PyListObject *)o)->ob_item;
                for (size_t i = 0; i < n; i++)
                    if ((uintptr_t)items[i] != s[2 + i] || !print_same(R, &c, items[i])) return 0;
            }
            s += 2 + n;
            break;
        case R_TUPLE:
            if (Py_TYPE(o) != &PyTuple_Type || (size_t)PyTuple_GET_SIZE(o) != n) return 0;
            if (!prints) {
                if (n && memcmp(((PyTupleObject *)o)->ob_item, &s[2], n * sizeof(PyObject *)) != 0) return 0;
            } else {
                for (size_t i = 0; i < n; i++) {
                    PyObject *x = ((PyTupleObject *)o)->ob_item[i];
                    if ((uintptr_t)x != s[2 + i] || !print_same(R, &c, x)) return 0;
                }
            }
            s += 2 + n;
            break;
        case R_SET:
        case R_FSET: {
            if (Py_TYPE(o) != (kind == R_SET ? &PySet_Type : &PyFrozenSet_Type)) return 0;
            PySetObject *so = (PySetObject *)o;
            if ((size_t)so->used != n) return 0;
            size_t j = 0;
            for (Py_ssize_t i = 0; i <= so->mask && j < n; i++) {
                PyObject *x = so->table[i].key;
                if (!x || x == set_dummy) continue;
                if ((uintptr_t)x != s[2 + j]) return 0;
                if (prints && !print_same(R, &c, x)) return 0;
                j++;
            }
            if (j != n) return 0;
            s += 2 + n;
            break;
        }
        case R_INST: {
            PyTypeObject *t = (PyTypeObject *)s[2];
            if (Py_TYPE(o) != t) return 0;
            PyObject *d = NULL;
            if (s[3]) {
                d = PyObject_GenericGetDict(o, NULL);
                if (!d) { PyErr_Clear(); return 0; }
                int same = (uintptr_t)d == s[3];
                Py_DECREF(d);
                if (!same) return 0;
            } else if (t->tp_dictoffset != 0 || (t->tp_flags & Py_TPFLAGS_MANAGED_DICT)) {
                return 0;
            }
            TypeInfo *ti = t == last_t ? last_ti : verdict_of(t);
            if (!ti || !ti->ok || (size_t)ti->nslots != n) return 0;
            last_t = t; last_ti = ti;
            for (size_t i = 0; i < n; i++)
                if (*(uintptr_t *)((char *)o + ti->offsets[i]) != s[4 + i]) return 0;
            if (prints)
                for (size_t i = 0; i < n; i++)
                    if (s[4 + i] && !print_same(R, &c, (PyObject *)s[4 + i])) return 0;
            s += 4 + n;
            break;
        }
        case R_VIEW: {
            PyTypeObject *t = (PyTypeObject *)s[2];
            if (Py_TYPE(o) != t) return 0;
            if (s[3]) {
                PyObject *d = PyObject_GenericGetDict(o, NULL);
                if (!d) { PyErr_Clear(); return 0; }
                int same = (uintptr_t)d == s[3];
                Py_DECREF(d);
                if (!same) return 0;
            } else if (t->tp_dictoffset != 0 || (t->tp_flags & Py_TPFLAGS_MANAGED_DICT)) {
                return 0;
            }
            for (size_t i = 0; i < n; i++)
                if (*(uintptr_t *)((char *)o + (Py_ssize_t)s[4 + 2 * i]) != s[5 + 2 * i]) return 0;
            s += 4 + 2 * n;
            break;
        }
        case R_FUNC: {
            PyFunctionObject *f = (PyFunctionObject *)o;
            if ((uintptr_t)f->func_qualname != s[2] || (uintptr_t)f->func_module != s[3]) return 0;
            s += 4;
            break;
        }
        case R_TYPE: {
            PyTypeObject *t = (PyTypeObject *)o;
            if ((uintptr_t)t->tp_version_tag != s[2] || t->tp_version_tag == 0) return 0;
            if ((uintptr_t)((PyHeapTypeObject *)t)->ht_qualname != s[3]) return 0;
            s += 4;
            break;
        }
        default:
            return 0;
        }
    }
    /* every print was read: none was skipped by an item that is no longer
       the atom recorded at its address */
    return c.j == R->natoms && c.e == R->next;
}

/* is the root's value still the object it was armed for? 1 yes, 0 no */
static int same_object(Root *R, PyObject *o) {
    if (R->gone) return 0;
    if (R->wref) return weak_target(R->wref) == o;
    return 1;   /* a dict root (dealloc drops it) or an anchored one (rebinding drops it) */
}

/* ------------------------------------------------------------ sightings */
/* A sighting is kept by address, and an address outlives its object: the
   next dict made often lands where the last one was freed. A skip therefore
   holds what proves it is still about the same object, as a root does: a
   dict stays watched, and its DEALLOCATED event ends the skip (`watched`);
   another object is held by a weak reference (`wref`). A list, a tuple or a
   set has neither and is skipped by its address, its type and what it
   holds its items in (`sight_print`): a dict made where a skipped list was
   freed is not that list, and neither is a list whose item array is not
   the one the skipped list had. Without the proof, a dict skipped as too
   small, or for changing on every check, passed its skip on to whatever
   dict was made at its address next: never armed for up to a million
   checks, however big or still. A list is made where the last one freed
   was (CPython keeps freed lists to reuse), so with its address and type
   alone a table of 30,000 records took on the skip of a three-item list
   freed just before it, and was hashed whole on every check. */
typedef struct {
    uintptr_t addr; uint64_t until; float secs; uint8_t state; uint8_t watched;
    PyObject *wref; PyTypeObject *type; uintptr_t print_p; Py_ssize_t print_n;
} Sight;
#define SIGHT_BITS 13
/* Slots per bucket. One slot an address could land in was first-come: a
   value sighted once and never checked again (a temporary) held it for
   SEEN_HOLD checks, and a variable landing there was never noted, never
   watched. Four ways keep room for it beside three others. */
#define SIGHT_WAYS 4
static Sight sights[1 << SIGHT_BITS];
enum { SG_NONE = 0, SG_SEEN = 1, SG_SKIP = 2 };
/* checks a sighting keeps its slot from another value's (`sight_place`) */
#define SEEN_HOLD 1024

static Sight *sight_bucket(uintptr_t a) {
    return &sights[(hmix(a) & ((1u << SIGHT_BITS) / SIGHT_WAYS - 1)) * SIGHT_WAYS];
}

/* a's sighting, or NULL */
static Sight *sight_find(uintptr_t a) {
    Sight *b = sight_bucket(a);
    for (int w = 0; w < SIGHT_WAYS; w++)
        if (b[w].addr == a && b[w].state != SG_NONE) return &b[w];
    return NULL;
}

/* empty the slot, giving up its proof: a watched dict is alive here (its
   death empties the slot first), so unwatching it is safe */
static void sight_clear(Sight *g) {
    if (g->watched) {
        PyObject *d = (PyObject *)g->addr;
        g->watched = 0;
        if (ht_slot(g->addr) < 0 && !world_unwatchable_dict(d) && PyDict_Unwatch(dict_wid, d) < 0) PyErr_Clear();
    }
    Py_CLEAR(g->wref);
    g->addr = 0; g->state = SG_NONE; g->until = 0; g->secs = 0; g->type = NULL;
    g->print_p = 0; g->print_n = 0;
}

static int sight_watches(uintptr_t a) {
    Sight *g = sight_find(a);
    return g && g->watched;
}

static void sight_dict_gone(uintptr_t a) {
    Sight *g = sight_find(a);
    if (g && g->watched) {
        g->watched = 0;   /* being freed: nothing to unwatch */
        sight_clear(g);
    }
}

/* does the slot hold a skip of an object that may still live? A dead one's
   skip is worth nothing: it only keeps other values out of the slot */
static int sight_holds_live_skip(Sight *g) {
    if (g->state != SG_SKIP || tick >= g->until) return 0;
    if (g->wref && weak_target(g->wref) == NULL) return 0;
    return 1;
}

/* where a sighting of a goes: its own slot, else an empty one, a dead or
   lapsed one, then the oldest sighting past SEEN_HOLD; a live skip or a
   sighting within its hold is taken only *forced* (the oldest such), else
   NULL: four values in the bucket keep their places */
static Sight *sight_place(uintptr_t a, int forced) {
    Sight *own = sight_find(a);
    if (own) return own;
    Sight *b = sight_bucket(a), *free_way = NULL, *pick = NULL;
    for (int w = 0; w < SIGHT_WAYS; w++) {
        Sight *g = &b[w];
        if (g->state == SG_NONE) return g;
        int held = sight_holds_live_skip(g) || (g->state == SG_SEEN && tick < g->until);
        if (!held) { if (!free_way) free_way = g; continue; }
        if (forced && (!pick || g->until < pick->until)) pick = g;
    }
    return free_way ? free_way : pick;
}

/* the callback of the weak references made here (`set_weak_callback`):
   cash's own (`cash._weak.is_cash_ref`), so that the check for a variable
   finding a value by a weak reference does not take a watched value's for
   the user's; NULL before it is set */
static PyObject *weak_cb = NULL;

static PyObject *py_set_weak_callback(PyObject *self, PyObject *cb) {
    Py_XSETREF(weak_cb, Py_NewRef(cb));
    Py_RETURN_NONE;
}

/* what a list or a tuple, which no weak reference can name, holds its
   items in: a list its item array and that array's room (the same while
   the list is, but for a resize, after which it is looked at afresh), a
   tuple its length and its first and last items. Another object made at
   the address shares them only by chance, and a value of another size
   never does. */
static void sight_print(PyObject *o, uintptr_t *p, Py_ssize_t *n) {
    *p = 0; *n = 0;
    if (PyList_Check(o)) {
        *p = (uintptr_t)((PyListObject *)o)->ob_item;
        *n = ((PyListObject *)o)->allocated;
    } else if (PyTuple_Check(o)) {
        Py_ssize_t len = PyTuple_GET_SIZE(o);
        *n = len;
        if (len) *p = (uintptr_t)PyTuple_GET_ITEM(o, 0) ^ ((uintptr_t)PyTuple_GET_ITEM(o, len - 1) << 1);
    }
}

/* is the slot's skip still about `o`, not an object freed at its address? */
static int sight_is(Sight *g, PyObject *o) {
    if (g->addr != (uintptr_t)o) return 0;
    if (g->wref) return weak_target(g->wref) == o;
    if (g->watched) return 1;
    if (g->type != Py_TYPE(o)) return 0;   /* borrowed: compared, never read */
    uintptr_t p; Py_ssize_t n;
    sight_print(o, &p, &n);
    return g->print_p == p && g->print_n == n;
}

static void skip_for(PyObject *o, uint64_t ticks) {
    uintptr_t a = (uintptr_t)o;
    Sight *g = sight_place(a, 1);
    sight_clear(g);
    if (PyDict_Check(o)) {
        if (PyDict_Watch(dict_wid, o) < 0) { PyErr_Clear(); return; }
        g->watched = 1;
    } else {
        g->wref = PyWeakref_NewRef(o, weak_cb);
        if (!g->wref) PyErr_Clear();   /* a list, a tuple, a set: its address alone */
    }
    g->addr = a; g->state = SG_SKIP; g->until = tick + ticks; g->type = Py_TYPE(o);
    if (!g->watched && !g->wref) sight_print(o, &g->print_p, &g->print_n);
}

/* ------------------------------------------------------------ housekeeping */
static void sweep(void) {
    for (uint32_t r = 0; r < nroots; r++) {
        Root *R = &roots[r];
        if (!R->used) continue;
        int drop = R->gone;
        if (!drop && R->wref && weak_target(R->wref) == NULL) drop = 1;
        if (drop) { root_free(r); c_swept++; }
    }
    any_gone = 0;
}

static double score(Root *R) {
    double age = (double)(tick - R->last_used);
    double bytes = (double)(R->bytes ? R->bytes : 1);
    return (R->hash_s * (1.0 + (double)R->reuses)) / bytes / (1.0 + age / 10000.0);
}

static size_t total_bytes(void) { return table_bytes_total + index_bytes(); }

/* make room for `need` bytes, evicting roots worth less than `worth`;
   1 when it fits */
static int make_room(size_t need, double worth, uint32_t except) {
    while (total_bytes() + need > budget) {
        uint32_t worst = NONE32; double ws = 0;
        for (uint32_t r = 0; r < nroots; r++) {
            if (!roots[r].used || r == except) continue;
            double sc = score(&roots[r]);
            if (worst == NONE32 || sc < ws) { worst = r; ws = sc; }
        }
        if (worst == NONE32 || ws > worth) return 0;
        root_free(worst); c_evicted++;
    }
    return 1;
}

static void housekeeping(void) {
    if (any_gone || (tick & 1023) == 0) sweep();
}

/* ------------------------------------------------------------ Python API */
static int kind_arg(PyObject *k, int *out) {
    long v = PyLong_AsLong(k);
    if (v == -1 && PyErr_Occurred()) return -1;
    if (v < 0 || v >= NKINDS) { PyErr_SetString(PyExc_ValueError, "kind out of range"); return -1; }
    *out = (int)v;
    return 0;
}

/* check(value, kind) -> the digest (any object) when value is provably
   unchanged since that digest was committed; else an int: FIRST (first
   sight: hash, then call seen()), ARM (arm it, hash, commit), SKIP (just
   hash), BUSY, OFF. */
static PyObject *py_check(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "check(value, kind)"); return NULL; }
    PyObject *o = args[0];
    int kind; if (kind_arg(args[1], &kind) < 0) return NULL;
    if (!enabled) return PyLong_FromLong(ST_OFF);
    if (busy) { c_busy++; return PyLong_FromLong(ST_BUSY); }
    busy = 1;
    tick++; c_checks++;
    PyObject *res = NULL;
    housekeeping();
    uintptr_t a = (uintptr_t)o;
    long r = rht_find(a);
    if (r >= 0) {
        Root *R = &roots[r];
        R->last_used = tick;
        if (!same_object(R, o)) { root_free((uint32_t)r); r = -1; }
        else if (!R->dirty) {
            int v = verify(R);
            if (v < 0) { busy = 0; return NULL; }
            if (v == 0) { mark_dirty((uint32_t)r); c_verify_fail++; }
        }
        if (r >= 0) {
            R = &roots[r];
            if (!R->dirty) {
                if (R->dg[kind] && R->dgver[kind] == R->version) {
                    c_hits++; R->reuses++; R->streak = 0;
                    res = Py_NewRef(R->dg[kind]);
                } else {
                    res = PyLong_FromLong(ST_ARM);   /* armed, but not for this kind yet */
                }
            } else if (R->viewonly) {
                res = PyLong_FromLong(ST_ARM);   /* views added, perhaps: the re-arm decides */
            } else if (R->streak >= 3) {
                /* changed every time it was looked at: tracking costs more than it saves */
                uint32_t st = R->streak;
                root_free((uint32_t)r); c_dropped_streak++;
                skip_for(o, (uint64_t)64 << (st < 14 ? st : 14));
                res = PyLong_FromLong(ST_SKIP);
            } else {
                res = PyLong_FromLong(ST_ARM);
            }
            busy = 0;
            return res;
        }
    }
    /* not tracked */
    TypeInfo *ti = NULL;
    PyTypeObject *t = Py_TYPE(o);
    if (t != &PyDict_Type && t != &PyList_Type && t != &PySet_Type && t != &PyTuple_Type &&
        t != &PyFrozenSet_Type) {
        ti = verdict_of(t);
        if (ti && !ti->ok) { busy = 0; return PyLong_FromLong(ST_SKIP); }
    }
    Sight *g = sight_find(a);
    if (g && g->state == SG_SKIP) {
        if (!sight_is(g, o)) {
            sight_clear(g);   /* skipped an object freed since: this one is new */
        } else {
            busy = 0;
            if (tick < g->until) return PyLong_FromLong(ST_SKIP);
            sight_clear(g);
            return PyLong_FromLong(ST_ARM);
        }
    }
    if (g && g->state == SG_SEEN) { busy = 0; return PyLong_FromLong(ST_ARM); }
    if (!sight_place(a, 0)) {
        /* other values hold every slot of the bucket, so this one's
           sighting could not be kept, and every check would be its first:
           count this one as its second instead */
        busy = 0;
        return PyLong_FromLong(ST_ARM);
    }
    c_first++;
    busy = 0;
    return PyLong_FromLong(ST_FIRST);
}

/* seen(value, seconds): first sight hashed in `seconds` */
static PyObject *py_seen(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "seen(value, seconds)"); return NULL; }
    double secs = PyFloat_AsDouble(args[1]);
    if (secs == -1.0 && PyErr_Occurred()) return NULL;
    uintptr_t a = (uintptr_t)args[0];
    /* Other values' sightings keep their slots until their second check
       arms them (which empties the slot) or SEEN_HOLD checks pass, and live
       skips keep theirs. Written over, two values sharing a slot and checked
       in turn each wiped the other's sighting: neither was ever armed. */
    Sight *g = sight_place(a, 0);
    if (!g) Py_RETURN_NONE;
    sight_clear(g);
    g->addr = a; g->state = SG_SEEN; g->secs = (float)secs; g->until = tick + SEEN_HOLD;
    Py_RETURN_NONE;
}

static int find_anchor(PyObject *o, PyObject *anchors, PyObject **ns_out, PyObject **key_out) {
    if (!anchors || anchors == Py_None) return 0;
    if (!PyTuple_Check(anchors)) { PyErr_SetString(PyExc_TypeError, "anchors must be a tuple"); return -1; }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(anchors); i++) {
        PyObject *ns = PyTuple_GET_ITEM(anchors, i);
        if (!PyDict_Check(ns)) continue;
        Py_ssize_t pos = 0; PyObject *k, *v;
        while (PyDict_Next(ns, &pos, &k, &v)) {
            if (v == o && PyUnicode_CheckExact(k)) { *ns_out = ns; *key_out = k; return 1; }
        }
    }
    return 0;
}

static PyObject *arm_result(int st, PyObject *detail) {
    PyObject *res = Py_BuildValue("(iO)", st, detail ? detail : Py_None);
    return res;
}

/* arm(value, anchors) -> (status, detail). anchors: a tuple of namespace
   dicts one of which may hold value (needed for a value with no other proof
   of identity: a list, a set, a tuple). */
static PyObject *arm_value(PyObject *o, PyObject *anchors, PyObject **kept) {
    if (!enabled) return arm_result(A_INELIGIBLE, NULL);
    if (busy) { c_busy++; return arm_result(A_BUSY, NULL); }
    if (ensure_watchers() < 0) return NULL;
    busy = 1;
    uintptr_t a = (uintptr_t)o;
    PyTypeObject *t = Py_TYPE(o);
    if (is_atom(o, t)) { busy = 0; return arm_result(A_INELIGIBLE, NULL); }

    long r = rht_find(a);
    if (r >= 0) {
        Root *R = &roots[r];
        if (!same_object(R, o)) { root_free((uint32_t)r); r = -1; }
        else if (!R->dirty) {
            int v = verify(R);
            if (v < 0) { busy = 0; return NULL; }
            if (v == 1) { busy = 0; return arm_result(A_ALREADY, NULL); }
            mark_dirty((uint32_t)r);
        } else if (R->viewonly) {
            /* lists, sets and slots as they were: the keys added are all that may differ */
            int v = verify(R);
            if (v < 0) { busy = 0; return NULL; }
            R = &roots[r];
            if (v == 0) mark_dirty((uint32_t)r);
            else if (R->npk) {
                uintptr_t *pa = malloc((size_t)R->npk * sizeof *pa);
                PyObject **pk = malloc((size_t)R->npk * sizeof *pk);
                uint8_t *ok = calloc(R->npk, 1);
                if (!pa || !pk || !ok) { free(pa); free(pk); free(ok); busy = 0; return PyErr_NoMemory(); }
                for (uint32_t j = 0; j < R->npk; j++) { pa[j] = R->pk_addr[j]; pk[j] = Py_NewRef(R->pk_key[j]); }
                kp_addr = pa; kp_key = pk; kp_ok = ok; nkp = R->npk;
                for (int k = 0; k < NKINDS; k++)
                    if (R->dg[k] && R->dgver[k] == R->version) kept[k] = Py_NewRef(R->dg[k]);
            }
        }
    }
    /* identity: what proves later that the object at this address is this one */
    PyObject *wref = NULL, *ans = NULL, *akey = NULL;
    if (t != &PyDict_Type) {
        wref = PyWeakref_NewRef(o, weak_cb);
        if (!wref) {
            if (!PyErr_ExceptionMatches(PyExc_TypeError)) { busy = 0; return NULL; }
            PyErr_Clear();
            int f = find_anchor(o, anchors, &ans, &akey);
            if (f < 0) { busy = 0; return NULL; }
            if (!f) {
                if (r >= 0) root_free((uint32_t)r);
                c_no_anchor++; skip_for(o, 256);
                busy = 0; return arm_result(A_NO_ANCHOR, NULL);
            }
        }
    }
    Root *R;
    if (r >= 0) {
        R = &roots[r];
        table_bytes_total -= R->bytes;
        uint32_t streak = R->streak; double hs = R->hash_s; uint64_t reuses = R->reuses; uint32_t ver = R->version;
        root_clear(R);
        R->streak = streak + 1; R->hash_s = hs; R->reuses = reuses; R->version = ver;
        R->bytes = root_bytes(R); table_bytes_total += R->bytes;
    } else {
        r = root_new(a);
        if (r < 0) { Py_XDECREF(wref); busy = 0; return NULL; }
        R = &roots[r];
        Sight *g = sight_find(a);
        if (g && g->state == SG_SEEN) R->hash_s = g->secs;
        if (g) sight_clear(g);
    }
    R->version++;
    R->gen = ++arm_gen;
    R->dirty = 0; R->gone = 0;
    R->last_used = ++tick;
    R->wref = wref;

    Walk W = {R, (uint32_t)r, 0, A_ARMED, NULL, 0, 0, 0, 0};
    int rc = 0;
    if (ans) {
        /* the namespace slot holding it: rebinding or deleting drops the root */
        rc = root_ref(R, akey);
        if (!rc) rc = root_push_node(&W, (uintptr_t)ans, akey);
        if (!rc) rc = PyDict_Watch(dict_wid, ans);
        R = &roots[r];
        R->anchored = 1;
    }
    aset_clear(&visited); aset_clear(&typeseen); aset_clear(&insttypes); aset_clear(&viewdicts);
    stack_.n = 0;
    if (!rc) rc = push(o);
    while (!rc && stack_.n) {
        if (stack_.n > PREFETCH_AT && ht_cap) {
            uintptr_t ahead = (uintptr_t)unmark(stack_.v[stack_.n - 1 - PREFETCH_AT]);
            PREFETCH(&ht[htag(ahead) & (ht_cap - 1)], 1);
            PREFETCH((void *)ahead, 0);
        }
        PyObject *top = stack_.v[--stack_.n];   /* owned: moved to keep */
        PyObject *x = unmark(top);
        /* held once, by what pushed it (`push_item`): not met before, nor again */
        int added = top != x ? 1 : aset_add(&visited, (uintptr_t)x);
        /* held as a plain dict too: pickled whole there, its views included */
        if (added == 0 && PyDict_CheckExact(x) && aset_has(&viewdicts, (uintptr_t)x)) W.plain_viewdict = 1;
        if (added <= 0) { Py_DECREF(x); if (added < 0) rc = -1; continue; }
        if (top != x) {
            /* no address of it in `visited` for a new object to take: held
               for its visit alone, and let go at once unless the walk's is
               the last reference (code run by the visit dropped it) */
            rc = visit(&W, x);
            R = &roots[r];
            if (Py_REFCNT(x) == 1 && ovec_push(&keep, x) < 0) rc = -1;
            Py_DECREF(x);
            continue;
        }
        if (ovec_push(&keep, x) < 0) { Py_DECREF(x); rc = -1; break; }
        Py_DECREF(x);
        rc = visit(&W, x);
        R = &roots[r];
    }
    /* drop what the walk held */
    while (stack_.n) { Py_DECREF(unmark(stack_.v[--stack_.n])); }
    size_t nkeep = keep.n; keep.n = 0;
    PyObject **kv = keep.v;
    keep.v = NULL; keep.cap = 0;
    for (size_t i = 0; i < nkeep; i++) Py_DECREF(kv[i]);
    free(kv);
    R = &roots[r];

    PyObject *detail = W.detail;
    int st = W.status;
    if (rc < 0) {
        root_free((uint32_t)r);
        Py_XDECREF(detail);
        busy = 0;
        return NULL;
    }
    if (rc == 1 || st != A_ARMED) {
        root_free((uint32_t)r);
        if (st == A_INELIGIBLE) { c_ineligible++; skip_for(o, 4096); }
        PyObject *res = arm_result(st, detail);
        Py_XDECREF(detail);
        busy = 0;
        return res;
    }
    R->content = W.content;
    if (W.content < min_bytes) {
        root_free((uint32_t)r);
        c_too_small++; skip_for(o, 4096);
        busy = 0;
        return arm_result(A_TOO_SMALL, NULL);
    }
    root_trim(R);
    table_bytes_total -= R->bytes;
    R->bytes = root_bytes(R);
    table_bytes_total += R->bytes;
    if (total_bytes() > budget) {
        double worth = R->hash_s > 0 ? R->hash_s / (double)R->bytes : 0.0;
        if (!make_room(0, worth, (uint32_t)r)) {
            root_free((uint32_t)r);
            c_over_budget++; skip_for(o, 4096);
            busy = 0;
            return arm_result(A_OVER_BUDGET, NULL);
        }
    }
    c_arms++;
    /* a view's own dict also held plainly is keyed with its views: no keep */
    int keep_all = nkp > 0 && !W.plain_viewdict, any = 0;
    for (uint32_t j = 0; j < nkp; j++) if (!kp_ok[j]) keep_all = 0;
    for (int k = 0; k < NKINDS; k++) if (kept[k]) any = 1;
    if (keep_all && any) {
        /* every key added since was a view, which no digest reads: the digests stand */
        for (int k = 0; k < NKINDS; k++) {
            if (!kept[k]) continue;
            Py_XSETREF(R->dg[k], kept[k]);
            kept[k] = NULL;
            R->dgver[k] = R->version;
        }
        if (R->streak) R->streak--;
        c_view_kept++;
        busy = 0;
        return arm_result(A_KEPT, NULL);
    }
    busy = 0;
    return arm_result(A_ARMED, NULL);
}

static PyObject *py_arm(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 2) { PyErr_SetString(PyExc_TypeError, "arm(value, anchors=None)"); return NULL; }
    PyObject *kept[NKINDS] = {NULL};   /* the digests a re-arm after view adds may keep */
    PyObject *res = arm_value(args[0], nargs > 1 ? args[1] : NULL, kept);
    for (int k = 0; k < NKINDS; k++) Py_XDECREF(kept[k]);
    for (uint32_t j = 0; j < nkp; j++) Py_DECREF(kp_key[j]);
    free(kp_addr); free(kp_key); free(kp_ok);
    kp_addr = NULL; kp_key = NULL; kp_ok = NULL; nkp = 0;
    return res;
}

/* commit(value, kind, digest, seconds) -> bool: keep digest for value when
   nothing changed since arm() */
static PyObject *py_commit(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 4) { PyErr_SetString(PyExc_TypeError, "commit(value, kind, digest, seconds)"); return NULL; }
    PyObject *o = args[0];
    int kind; if (kind_arg(args[1], &kind) < 0) return NULL;
    double secs = PyFloat_AsDouble(args[3]);
    if (secs == -1.0 && PyErr_Occurred()) return NULL;
    if (busy) { c_busy++; Py_RETURN_FALSE; }
    busy = 1;
    long r = rht_find((uintptr_t)o);
    if (r < 0) { busy = 0; Py_RETURN_FALSE; }
    Root *R = &roots[r];
    if (R->dirty || !same_object(R, o)) { busy = 0; Py_RETURN_FALSE; }
    int v = verify(R);
    if (v < 0) { busy = 0; return NULL; }
    R = &roots[r];
    if (v == 0) { mark_dirty((uint32_t)r); busy = 0; Py_RETURN_FALSE; }
    Py_XSETREF(R->dg[kind], Py_NewRef(args[2]));
    R->dgver[kind] = R->version;
    if (secs > 0) R->hash_s = R->hash_s > 0 ? (R->hash_s + secs) / 2 : secs;
    c_commits++;
    busy = 0;
    Py_RETURN_TRUE;
}

/* peek(value, kind) -> the digest check() would hand back, or None; no
   sighting is counted and nothing is armed */
static PyObject *py_peek(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "peek(value, kind)"); return NULL; }
    PyObject *o = args[0];
    int kind; if (kind_arg(args[1], &kind) < 0) return NULL;
    if (!enabled || busy) Py_RETURN_NONE;
    long r = rht_find((uintptr_t)o);
    if (r < 0) Py_RETURN_NONE;
    busy = 1;
    Root *R = &roots[r];
    PyObject *res = Py_None;
    if (!R->dirty && same_object(R, o) && R->dg[kind] && R->dgver[kind] == R->version) {
        int v = verify(R);
        if (v < 0) { busy = 0; return NULL; }
        R = &roots[r];
        if (v == 1) res = R->dg[kind];
        else { mark_dirty((uint32_t)r); c_verify_fail++; }
    }
    busy = 0;
    return Py_NewRef(res);
}

static PyObject *py_forget(PyObject *self, PyObject *o) {
    if (busy) Py_RETURN_FALSE;
    busy = 1;
    long r = rht_find((uintptr_t)o);
    if (r >= 0) root_free((uint32_t)r);
    busy = 0;
    return PyBool_FromLong(r >= 0);
}

static PyObject *py_version(PyObject *self, PyObject *o) {
    long r = rht_find((uintptr_t)o);
    if (r < 0) Py_RETURN_NONE;
    Root *R = &roots[r];
    if (R->dirty || !same_object(R, o)) Py_RETURN_NONE;
    return PyLong_FromUnsignedLong(R->version);
}

/* set_type_verdict(type, ok, slot_descriptors): cash's Python side says
   whether instances of type pickle from their __dict__ and slots alone */
static PyObject *py_set_type_verdict(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 3 && nargs != 4) { PyErr_SetString(PyExc_TypeError, "set_type_verdict(type, ok, slots, views=False)"); return NULL; }
    if (busy) { PyErr_SetString(PyExc_RuntimeError, "cash._cwatch is busy"); return NULL; }
    int views = nargs == 4 ? PyObject_IsTrue(args[3]) : 0;
    if (views < 0) return NULL;
    if (!PyType_Check(args[0])) { PyErr_SetString(PyExc_TypeError, "not a type"); return NULL; }
    PyTypeObject *t = (PyTypeObject *)args[0];
    int ok = PyObject_IsTrue(args[1]);
    if (ok < 0) return NULL;
    PyObject *slots = args[2];
    Py_ssize_t ns = 0;
    Py_ssize_t *offs = NULL;
    if (ok) {
        if (!(t->tp_flags & Py_TPFLAGS_HEAPTYPE) || !plain_meta(t) || t->tp_itemsize != 0) ok = 0;
    }
    if (ok) {
        if (!PyTuple_Check(slots)) { PyErr_SetString(PyExc_TypeError, "slots must be a tuple"); return NULL; }
        ns = PyTuple_GET_SIZE(slots);
        offs = ns ? malloc((size_t)ns * sizeof *offs) : NULL;
        if (ns && !offs) return PyErr_NoMemory();
        for (Py_ssize_t i = 0; i < ns; i++) {
            PyObject *dsc = PyTuple_GET_ITEM(slots, i);
            if (Py_TYPE(dsc) != &PyMemberDescr_Type) { free(offs); PyErr_SetString(PyExc_TypeError, "not a member descriptor"); return NULL; }
            PyMemberDef *m = ((PyMemberDescrObject *)dsc)->d_member;
            if (m->type != Py_T_OBJECT_EX || m->offset <= 0 ||
                m->offset + (Py_ssize_t)sizeof(PyObject *) > t->tp_basicsize ||
                !PyType_IsSubtype(t, ((PyMemberDescrObject *)dsc)->d_common.d_type)) {
                free(offs); ok = 0; ns = 0; offs = NULL; break;
            }
            offs[i] = m->offset;
        }
    }
    if (ok && t->tp_version_tag == 0 && !PyUnstable_Type_AssignVersionTag(t)) { free(offs); offs = NULL; ns = 0; ok = 0; }
    if (ok) {
        if (ensure_watchers() < 0) { free(offs); return NULL; }
        if (PyType_Watch(type_wid, (PyObject *)t) < 0) { free(offs); return NULL; }
    }
    if (!ok && t->tp_version_tag == 0 && !PyUnstable_Type_AssignVersionTag(t)) {
        /* no tag to tie a verdict to: classified again next time */
    }
    TypeInfo *e = tinfo_put(t);
    if (!e) { free(offs); return NULL; }
    e->tag = t->tp_version_tag; e->ok = ok; e->nslots = ns; e->offsets = offs; e->views = ok && views;
    return PyBool_FromLong(ok);
}

static PyObject *py_type_verdict(PyObject *self, PyObject *t) {
    if (!PyType_Check(t)) Py_RETURN_NONE;
    TypeInfo *e = verdict_of((PyTypeObject *)t);
    if (!e) Py_RETURN_NONE;
    return PyBool_FromLong(e->ok);
}

static PyObject *py_configure(PyObject *self, PyObject *args, PyObject *kw) {
    static char *names[] = {"budget", "min_bytes", "enabled", "dispatch_table", "extension_registry",
                            "cached_property", "views_of", "metaclasses", NULL};
    Py_ssize_t b = -1, mb = -1; int en = -1;
    PyObject *dt = NULL, *er = NULL, *cp = NULL, *vo = NULL, *mc = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "|nnpOOOOO", names, &b, &mb, &en, &dt, &er, &cp, &vo, &mc)) return NULL;
    if (busy) { PyErr_SetString(PyExc_RuntimeError, "cash._cwatch is busy"); return NULL; }
    if (b >= 0) budget = (size_t)b;
    if (mb >= 0) min_bytes = (size_t)mb;
    if (en >= 0) enabled = en;
    if (dt && dt != Py_None) { if (!PyDict_Check(dt)) { PyErr_SetString(PyExc_TypeError, "dispatch_table"); return NULL; } Py_XSETREF(dispatch_table, Py_NewRef(dt)); }
    if (er && er != Py_None) { if (!PyDict_Check(er)) { PyErr_SetString(PyExc_TypeError, "extension_registry"); return NULL; } Py_XSETREF(ext_registry, Py_NewRef(er)); }
    if (cp && cp != Py_None) Py_XSETREF(cached_property_type, Py_NewRef(cp));
    if (vo && vo != Py_None) {
        if (!PyCallable_Check(vo)) { PyErr_SetString(PyExc_TypeError, "views_of"); return NULL; }
        Py_XSETREF(views_of, Py_NewRef(vo));
    }
    if (mc && mc != Py_None) {
        if (!PyTuple_Check(mc)) { PyErr_SetString(PyExc_TypeError, "metaclasses"); return NULL; }
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(mc); i++) {
            PyObject *m = PyTuple_GET_ITEM(mc, i);
            if (!PyType_Check(m) || !PyType_IsSubtype((PyTypeObject *)m, &PyType_Type) ||
                Py_TYPE(m) != &PyType_Type) {
                PyErr_SetString(PyExc_TypeError, "metaclasses: subclasses of type whose own type is type");
                return NULL;
            }
        }
        Py_XSETREF(plain_metas, Py_NewRef(mc));
    }
    Py_RETURN_NONE;
}

static PyObject *py_reset(PyObject *self, PyObject *noargs) {
    if (busy) { PyErr_SetString(PyExc_RuntimeError, "cash._cwatch is busy"); return NULL; }
    busy = 1;
    for (uint32_t r = 0; r < nroots; r++) if (roots[r].used) root_free(r);
    free(roots); roots = NULL; nroots = caproots = 0; rfree = NONE32; rlive = 0;
    free(rht); rht = NULL; rht_cap = rht_used = rht_tomb = 0;
    free(wn); wn = NULL; nwn = capwn = 0; wfree = NONE32; wlive = 0;
    free(kn); kn = NULL; nkn = capkn = 0; kfree = NONE32; klive = 0;
    free(ht); ht = NULL; ht_cap = ht_used = ht_tomb = 0;
    for (size_t i = 0; i < tinfo_cap; i++) free(tinfo[i].offsets);
    free(tinfo); tinfo = NULL; tinfo_cap = tinfo_used = 0;
    for (size_t i = 0; i < (size_t)1 << SIGHT_BITS; i++) sight_clear(&sights[i]);
    table_bytes_total = 0; any_gone = 0;
    c_checks = c_hits = c_first = c_arms = c_commits = c_events = c_dirty_marks = c_evicted =
        c_dropped_streak = c_too_small = c_ineligible = c_no_anchor = c_over_budget = c_busy =
            c_verify_fail = c_type_events = c_func_events = c_swept = 0;
    busy = 0;
    Py_RETURN_NONE;
}

static PyObject *py_stats(PyObject *self, PyObject *noargs) {
    size_t snapw = 0, nodes = 0;
    for (uint32_t r = 0; r < nroots; r++) if (roots[r].used) { snapw += roots[r].nsnap; nodes += roots[r].nnodes; }
    return Py_BuildValue(
        "{sIsnsnsnsnsnsnsnsKsKsKsKsKsKsKsKsKsKsKsKsKsKsKsKsKsKsKsK}",
        "roots", rlive, "nodes", (Py_ssize_t)wlive, "keyed_nodes", (Py_ssize_t)klive,
        "snapshot_words", (Py_ssize_t)snapw, "table_bytes", (Py_ssize_t)total_bytes(),
        "budget", (Py_ssize_t)budget, "min_bytes", (Py_ssize_t)min_bytes,
        "type_verdicts", (Py_ssize_t)tinfo_used,
        "checks", c_checks, "hits", c_hits, "first_sights", c_first, "arms", c_arms, "commits", c_commits,
        "dict_events", c_events, "dirty_marks", c_dirty_marks, "evicted", c_evicted,
        "dropped_changing", c_dropped_streak, "too_small", c_too_small, "ineligible", c_ineligible,
        "no_anchor", c_no_anchor, "over_budget", c_over_budget, "busy", c_busy,
        "verify_changed", c_verify_fail, "type_events", c_type_events, "func_events", c_func_events,
        "swept", c_swept, "view_adds", c_view_adds, "views_kept", c_view_kept);
}

/* info(value): a root's state, for tests */
static PyObject *py_info(PyObject *self, PyObject *o) {
    long r = rht_find((uintptr_t)o);
    if (r < 0) Py_RETURN_NONE;
    Root *R = &roots[r];
    PyObject *kinds = PyList_New(0);
    if (!kinds) return NULL;
    for (int k = 0; k < NKINDS; k++) {
        if (R->dg[k] && R->dgver[k] == R->version) {
            PyObject *x = PyLong_FromLong(k);
            if (!x || PyList_Append(kinds, x) < 0) { Py_XDECREF(x); Py_DECREF(kinds); return NULL; }
            Py_DECREF(x);
        }
    }
    return Py_BuildValue("{sIsisisisisIsnsnsnsNsdsI}", "version", R->version, "dirty", (int)R->dirty,
                         "gone", (int)R->gone, "anchored", (int)R->anchored, "weak", R->wref != NULL,
                         "nodes", R->nnodes, "snapshot_words", (Py_ssize_t)R->nsnap,
                         "table_bytes", (Py_ssize_t)R->bytes, "content_bytes", (Py_ssize_t)R->content,
                         "kinds", kinds, "hash_seconds", R->hash_s, "views", R->nvown);
}


/* ------------------------------------------------------------ world API (decorator hit path) */
static PyObject *py_world_epoch(PyObject *self, PyObject *noargs) { return PyLong_FromUnsignedLongLong(world_epoch); }
/* func_sets() -> how many times any function's code or defaults were set
 * since the watchers were installed (installs them on the first call) */
static PyObject *py_func_sets(PyObject *self, PyObject *noargs) {
    if (ensure_watchers() < 0) return NULL;
    return PyLong_FromUnsignedLongLong(func_sets);
}
static PyObject *py_core_epoch(PyObject *self, PyObject *noargs) { return PyLong_FromUnsignedLongLong(core_epoch); }

/* Has every move of an epoch (now *now*) after `since` been a plain
 * rebinding in a namespace whose id is in the frozenset `namespaces`,
 * by the ring of its moves (`wring`, `cring`)? */
static PyObject *moved_only_in(const uint64_t *ring_epoch, const uintptr_t *ring_dict, uint64_t now,
                               PyObject *const *args, Py_ssize_t nargs, const char *usage) {
    if (nargs != 2 || !PyLong_Check(args[0]) || !PyFrozenSet_CheckExact(args[1])) {
        PyErr_SetString(PyExc_TypeError, usage); return NULL;
    }
    unsigned long long since = PyLong_AsUnsignedLongLong(args[0]);
    if (since == (unsigned long long)-1 && PyErr_Occurred()) { PyErr_Clear(); Py_RETURN_FALSE; }
    if (since > now || now - since > WRING - 1) Py_RETURN_FALSE;
    for (uint64_t ep = since + 1; ep <= now; ep++) {
        size_t i = ep % WRING;
        if (ring_epoch[i] != ep || ring_dict[i] == 0) Py_RETURN_FALSE;
        PyObject *at = PyLong_FromVoidPtr((void *)ring_dict[i]);
        if (!at) return NULL;
        int in = PySet_Contains(args[1], at);   /* int keys: no Python code */
        Py_DECREF(at);
        if (in < 0) return NULL;
        if (!in) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

/* world_moved_only_in(since, namespaces) -> bool
 *   Has every move of `world_epoch` after `since` been a plain rebinding
 *   (`world_bump_in`, a scoped name's change) in a namespace whose id is in
 *   the frozenset `namespaces`? False when any was another change, or is no
 *   longer remembered. True when nothing moved. */
static PyObject *py_world_moved_only_in(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    return moved_only_in(wring_epoch, wring_dict, world_epoch, args, nargs,
                         "world_moved_only_in(since int, namespaces frozenset)");
}

/* core_moved_only_in(since, namespaces) -> bool
 *   `world_moved_only_in` for `core_epoch` (the state memo's epoch): has
 *   every move of it after `since` been a plain rebinding (`world_bump_in`)
 *   in a namespace whose id is in `namespaces`? */
static PyObject *py_core_moved_only_in(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    return moved_only_in(cring_epoch, cring_dict, core_epoch, args, nargs,
                         "core_moved_only_in(since int, namespaces frozenset)");
}

static int scoped_holds(PyObject *name, PyObject *held) {
    int i = scoped_index(name);
    return i >= 0 && epoch_is(held, scoped[i].epoch);
}

/* world_scope(iterable of str): names whose changes only the memos naming
 * them see (see `scoped`); at most SCOPED_MAX */
static PyObject *py_world_scope(PyObject *self, PyObject *it) {
    PyObject *iter = PyObject_GetIter(it);
    if (!iter) return NULL;
    PyObject *x;
    while ((x = PyIter_Next(iter)) != NULL) {
        if (!PyUnicode_CheckExact(x)) { Py_DECREF(x); continue; }
        if (scoped_index(x) < 0) {
            if (nscoped == SCOPED_MAX) {
                Py_DECREF(x); Py_DECREF(iter);
                PyErr_SetString(PyExc_ValueError, "world_scope: too many scoped names");
                return NULL;
            }
            PyUnicode_InternInPlace(&x);
            scoped[nscoped].name = x;   /* takes the reference */
            scoped[nscoped].epoch = ++scoped_fresh;
            scoped[nscoped].depth = 0;
            nscoped++;
            continue;
        }
        Py_DECREF(x);
    }
    Py_DECREF(iter);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

/* scoped_cells(names: set) -> (name, epoch, ...): the scoped names among
 * names, as `still_held` compares them */
static PyObject *py_scoped_cells(PyObject *self, PyObject *names) {
    if (!PyAnySet_Check(names)) { PyErr_SetString(PyExc_TypeError, "scoped_cells(set of str)"); return NULL; }
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    for (int i = 0; i < nscoped; i++) {
        int has = PySet_Contains(names, scoped[i].name);
        if (has < 0) { Py_DECREF(out); return NULL; }
        if (!has) continue;
        PyObject *ep = PyLong_FromUnsignedLongLong(scoped[i].epoch);
        if (!ep || PyList_Append(out, scoped[i].name) < 0 || PyList_Append(out, ep) < 0) {
            Py_XDECREF(ep); Py_DECREF(out); return NULL;
        }
        Py_DECREF(ep);
    }
    PyObject *t = PyList_AsTuple(out);
    Py_DECREF(out);
    return t;
}
static PyObject *py_cash_epoch(PyObject *self, PyObject *noargs) { return PyLong_FromUnsignedLongLong(cash_epoch); }
static PyObject *py_bump_cash(PyObject *self, PyObject *noargs) { cash_epoch++; Py_RETURN_NONE; }
static PyObject *py_bump_world(PyObject *self, PyObject *noargs) { world_bump(); Py_RETURN_NONE; }

/* world_watch_dict(d, unkeyed): count events on d (see world_dict_event) */
/* The ids of the dicts `world_watch_dict` was asked to watch since
 * `world_watch_log(True)`, or NULL while nothing is noted: which
 * namespaces one scan reads (`class_memo`). */
static PyObject *watch_log = NULL;

/* world_watch_log(on) -> frozenset | None: start noting (on), or stop and
 * return what was noted since the start (another thread's watches
 * meanwhile included). */
static PyObject *py_world_watch_log(PyObject *self, PyObject *on) {
    int start = PyObject_IsTrue(on);
    if (start < 0) return NULL;
    if (start) {
        if (!watch_log && !(watch_log = PySet_New(NULL))) return NULL;
        Py_RETURN_NONE;
    }
    PyObject *noted = watch_log ? PyFrozenSet_New(watch_log) : PyFrozenSet_New(NULL);
    Py_CLEAR(watch_log);
    return noted;
}

static PyObject *py_world_watch_dict(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2 || !PyDict_Check(args[0])) { PyErr_SetString(PyExc_TypeError, "world_watch_dict(dict, unkeyed)"); return NULL; }
    int unkeyed = PyObject_IsTrue(args[1]);
    if (unkeyed < 0) return NULL;
    if (watch_log) {
        PyObject *at = PyLong_FromVoidPtr(args[0]);
        if (!at) return NULL;
        int rc = PySet_Add(watch_log, at);
        Py_DECREF(at);
        if (rc < 0) return NULL;
    }
    if (ensure_watchers() < 0) return NULL;
    if (went_add(&wds, &wds_cap, &wds_used, &wds_tomb, (uintptr_t)args[0], unkeyed ? WD_UNKEYED : WD_KEYED) < 0) return NULL;
    if (PyDict_Watch(dict_wid, args[0]) < 0) return NULL;
    Py_RETURN_NONE;
}

/* world_quiet(d, names): see `world_quiet`; d must be watched too */
static PyObject *py_world_quiet(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2 || !PyDict_Check(args[0])) { PyErr_SetString(PyExc_TypeError, "world_quiet(dict, names)"); return NULL; }
    if (!world_quiet) { world_quiet = PyDict_New(); if (!world_quiet) return NULL; }
    PyObject *names = PyFrozenSet_New(args[1]);
    if (!names) return NULL;
    PyObject *at = PyLong_FromVoidPtr(args[0]);
    if (!at) { Py_DECREF(names); return NULL; }
    int rc = PyDict_SetItem(world_quiet, at, names);
    Py_DECREF(at); Py_DECREF(names);
    if (rc < 0) return NULL;
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------ warnings guard
 * What a warning does is read at the time of the call, outside any key's
 * code: the filters, ``defaultaction`` and the display hooks of `warnings`
 * (`cash.decorator.warning_state`). Every key folds what of them a call
 * could see; a fast hit compares them with the last look (`wg_check`):
 * the hooks and ``defaultaction`` by identity, the filters item by item
 * (``catch_warnings`` copies the list, with the same items). When they
 * differ, the look is taken again and `wg_moved` (Python) moves the cash
 * epoch when what a key folds of them moved. */
static PyObject *wg_dict = NULL, *wg_getter = NULL, *wg_moved = NULL;
static int wg_dirty = 1;
static PyObject *wg_list = NULL;                      /* the filters list at the last look */
static PyObject *wg_names[3] = {NULL, NULL, NULL};   /* showwarning, formatwarning, defaultaction */
static PyObject *wg_held[3] = {NULL, NULL, NULL};
static PyObject *wg_filters = NULL;                   /* tuple: the filters' items at the last look */
static PyObject *wg_filters_name = NULL;

/* The filters now, a new reference, or NULL (an error set or not). */
static PyObject *wg_filters_now(void) {
    if (wg_getter) return PyObject_CallNoArgs(wg_getter);
    PyObject *f = PyDict_GetItemWithError(wg_dict, wg_filters_name);   /* borrowed */
    Py_XINCREF(f);
    return f;
}

/* Are the items of list *f* those of `wg_filters`? 1, 0, -1: error */
static int wg_items_same(PyObject *f) {
    if (!PyList_Check(f) || !wg_filters || PyList_GET_SIZE(f) != PyTuple_GET_SIZE(wg_filters)) return 0;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(f); i++) {
        if (i >= PyTuple_GET_SIZE(wg_filters)) return 0;
        PyObject *a = PyList_GET_ITEM(f, i), *b = PyTuple_GET_ITEM(wg_filters, i);
        if (a == b) continue;
        Py_INCREF(a);
        int eq = PyObject_RichCompareBool(a, b, Py_EQ);
        Py_DECREF(a);
        if (eq <= 0) return eq;
        if (PyList_GET_SIZE(f) != PyTuple_GET_SIZE(wg_filters)) return 0;   /* changed meanwhile */
    }
    return 1;
}

/* 1: as at the last look, 0: not, -1: error. While no event reached the
 * namespace since (`wg_dirty`, set by `on_dict`), the hooks and the list
 * are the ones looked at: only the list's items are compared. */
static int wg_same(void) {
    if (!wg_dirty && wg_watched && !wg_getter && wg_list) return wg_items_same(wg_list);
    wg_dirty = 0;
    for (int i = 0; i < 3; i++) {
        PyObject *now = PyDict_GetItemWithError(wg_dict, wg_names[i]);   /* borrowed */
        if (!now && PyErr_Occurred()) return -1;
        if (now != wg_held[i]) return 0;
    }
    PyObject *f = wg_filters_now();
    if (!f) return PyErr_Occurred() ? -1 : 0;
    int same = wg_items_same(f);
    if (same == 1) Py_XSETREF(wg_list, f);   /* the list a ``catch_warnings`` put back */
    else Py_DECREF(f);
    if (same != 1) wg_dirty = 1;
    return same;
}

static int wg_look(void) {
    wg_dirty = 0;
    Py_CLEAR(wg_list);
    PyObject *f = wg_filters_now();
    if (!f) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "warnings.filters is gone"); return -1; }
    PyObject *t = PySequence_Tuple(f);
    if (!t) { Py_DECREF(f); return -1; }
    Py_XSETREF(wg_filters, t);
    if (PyList_Check(f)) wg_list = f; else Py_DECREF(f);
    for (int i = 0; i < 3; i++) {
        PyObject *now = PyDict_GetItemWithError(wg_dict, wg_names[i]);
        if (!now && PyErr_Occurred()) return -1;
        Py_XINCREF(now);
        Py_XSETREF(wg_held[i], now);
    }
    return 0;
}

/* 0: the remembered hits stand (or the cash epoch was moved), -1: cannot tell (no error set) */
static int wg_check(void) {
    if (!wg_dict) return 0;
    int same = wg_same();
    if (same == 1) return 0;
    if (same < 0) { PyErr_Clear(); return -1; }
    if (wg_look() < 0) { PyErr_Clear(); Py_CLEAR(wg_filters); wg_dirty = 1; return -1; }
    PyObject *r = PyObject_CallNoArgs(wg_moved);
    if (!r) { PyErr_Clear(); cash_epoch++; return 0; }
    Py_DECREF(r);
    return 0;
}

/* warn_watch(warnings.__dict__, filters_getter | None, moved): see above */
static PyObject *py_warn_watch(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 3 || !PyDict_Check(args[0]) || !PyCallable_Check(args[2]) ||
        (args[1] != Py_None && !PyCallable_Check(args[1]))) {
        PyErr_SetString(PyExc_TypeError, "warn_watch(dict, getter | None, moved)"); return NULL;
    }
    static const char *names[3] = {"showwarning", "formatwarning", "defaultaction"};
    for (int i = 0; i < 3; i++)
        if (!wg_names[i] && !(wg_names[i] = PyUnicode_InternFromString(names[i]))) return NULL;
    if (!wg_filters_name && !(wg_filters_name = PyUnicode_InternFromString("filters"))) return NULL;
    Py_INCREF(args[0]); Py_XSETREF(wg_dict, args[0]);
    PyObject *g = args[1] == Py_None ? NULL : args[1];
    Py_XINCREF(g); Py_XSETREF(wg_getter, g);
    Py_INCREF(args[2]); Py_XSETREF(wg_moved, args[2]);
    /* Watched once cash watches anything (`ensure_watchers`): adding the
     * watchers at import would count every function made meanwhile. */
    wg_watched = 0;
    if (dict_wid >= 0) {
        if (PyDict_Watch(dict_wid, args[0]) < 0) { Py_CLEAR(wg_dict); return NULL; }
        wg_watched = 1;
    }
    if (wg_look() < 0) { Py_CLEAR(wg_dict); return NULL; }
    Py_RETURN_NONE;
}

/* warn_check(): `wg_check` now; True when the state could be read */
static PyObject *py_warn_check(PyObject *self, PyObject *noargs) {
    return PyBool_FromLong(wg_check() == 0);
}

/* world_watch_type(t) -> its version tag now (not checked: see WEnt), or None for a static type */
static PyObject *py_world_watch_type(PyObject *self, PyObject *t) {
    if (!PyType_Check(t)) { PyErr_SetString(PyExc_TypeError, "world_watch_type(type)"); return NULL; }
    PyTypeObject *tp = (PyTypeObject *)t;
    if (ensure_watchers() < 0) return NULL;
    if (!(tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) Py_RETURN_NONE;
    /* Never watched by cash's type watcher before (no watcher is ever taken
     * off a type): an entry at its address is a dead type's, whose class a
     * new one was allocated over. No type watcher tells of a type freed, so
     * its entry stays. Nothing a memo checks can name that dead type (a memo
     * holds the types it checks), so the new type is no rename of it:
     * taking it for one moved the world, and the scan that met the new
     * class gave no proof. */
    int fresh = !(tp->tp_watched & (1 << type_wid));
    if (went_add(&wts, &wts_cap, &wts_used, &wts_tomb, (uintptr_t)t, 1) < 0) return NULL;
    if (PyType_Watch(type_wid, t) < 0) return NULL;
    /* its dict too: a write while it has no tag reaches no type watcher */
    PyObject *d = PyType_GetDict(tp);
    if (!d) return NULL;
    int rc = went_add(&wds, &wds_cap, &wds_used, &wds_tomb, (uintptr_t)d, WD_UNKEYED);
    if (rc == 0) rc = PyDict_Watch(dict_wid, d);
    Py_DECREF(d);
    if (rc < 0) return NULL;
    WEnt *e = went_find(wts, wts_cap, (uintptr_t)t);
    if (e && (tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
        PyHeapTypeObject *h = (PyHeapTypeObject *)tp;
        /* renamed or rebased since it was last watched: memos made before
         * may name it */
        if (e->name && !fresh && (e->name != h->ht_name || e->qualname != h->ht_qualname || e->bases != tp->tp_bases ||
                        e->mro != tp->tp_mro || e->meta != (PyObject *)Py_TYPE(tp)))
            world_bump();
        Py_XINCREF(h->ht_name); Py_XSETREF(e->name, h->ht_name);
        Py_XINCREF(h->ht_qualname); Py_XSETREF(e->qualname, h->ht_qualname);
        e->bases = tp->tp_bases;   /* by address: see WEnt */
        e->mro = tp->tp_mro;
        e->meta = (PyObject *)Py_TYPE(tp);
    }
    /* not checked (see WEnt): no tag to spend */
    return PyLong_FromUnsignedLong(tp->tp_version_tag);
}

/* world_add_names(iterable of str): names some scanned code reads */
static PyObject *py_world_add_names(PyObject *self, PyObject *it) {
    if (!world_names) { world_names = PySet_New(NULL); if (!world_names) return NULL; }
    PyObject *iter = PyObject_GetIter(it);
    if (!iter) return NULL;
    PyObject *x;
    while ((x = PyIter_Next(iter)) != NULL) {
        int rc = PyUnicode_CheckExact(x) ? PySet_Add(world_names, x) : 0;
        Py_DECREF(x);
        if (rc < 0) { Py_DECREF(iter); return NULL; }
    }
    Py_DECREF(iter);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

static PyObject *py_world_info(PyObject *self, PyObject *noargs) {
    return Py_BuildValue("{sKsKsKsnsnsnsKsKsKsKsKsK}", "world_epoch", (unsigned long long)world_epoch,
                         "core_epoch", (unsigned long long)core_epoch,
                         "cash_epoch", (unsigned long long)cash_epoch, "dicts", (Py_ssize_t)wds_used,
                         "types", (Py_ssize_t)wts_used, "names", world_names ? PySet_GET_SIZE(world_names) : 0,
                         "bumps", c_world_bumps, "ignored", c_world_ignored, "fast_hits", c_fast_hits,
                         "fast_declined", c_fast_misses, "scoped_moves", c_scoped_moves,
                         "scoped_restores", c_scoped_restores);
}

/* -- the memo key: the call's arguments as a typed, hashable tuple ------- */
typedef struct {
    PyObject *vals; char *sig; size_t n, cap; int watched; uint64_t wgen; Py_ssize_t budget;
    PyObject **met; size_t nmet, metcap;   /* the lists and dicts keyed by value so far */
} KeyB;

/* 1: o is a list or dict this key met before; 0: not, and now met; -1: error.
 * The ordinary key marks a container two places share (`shared_across`):
 * `same(a, a)` and `same(a, [1, 2, 3])` key apart there, and a by-value
 * key cannot say so, so it is not made. */
static int kb_met(KeyB *k, PyObject *o) {
    for (size_t i = 0; i < k->nmet; i++)
        if (k->met[i] == o) return 1;
    if (k->nmet == k->metcap) {
        size_t nc = k->metcap ? k->metcap * 2 : 16;
        PyObject **p = realloc(k->met, nc * sizeof *p);
        if (!p) { PyErr_NoMemory(); return -1; }
        k->met = p; k->metcap = nc;
    }
    k->met[k->nmet++] = o;
    return 0;
}

/* Items of small lists and dicts keyed by value, over all arguments: past
 * it a container is keyed only when the watchers vouch for it. */
#define KB_BUDGET 1024

static int kb_sig(KeyB *k, char c) {
    if (k->n == k->cap) {
        size_t nc = k->cap ? k->cap * 2 : 64;
        char *p = k->sig == NULL ? NULL : k->sig;
        p = realloc(p, nc);
        if (!p) { PyErr_NoMemory(); return -1; }
        k->sig = p; k->cap = nc;
    }
    k->sig[k->n++] = c;
    return 0;
}

static int kb_val(KeyB *k, PyObject *v) { return PyList_Append(k->vals, v); }

static int kb_bits(KeyB *k, double d) {
    uint64_t b; memcpy(&b, &d, sizeof b);
    PyObject *x = PyLong_FromUnsignedLongLong(b);
    if (!x) return -1;
    int rc = kb_val(k, x); Py_DECREF(x); return rc;
}

/* numpy's fixed-size number types (`set_scalar_types`): an instance of one
 * of these exact types is keyed by its type and the bytes of its value,
 * which sit right after the object header. Two such scalars of one type and
 * the same bytes are one value, so they key alike on the ordinary path too;
 * the type keeps np.int64(3), np.int32(3) and 3 apart, the bytes -0.0 and
 * 0.0 and every NaN. A subclass is not one of these types. */
#define NP_SCALARS_MAX 32
static PyObject *np_scalar_types[NP_SCALARS_MAX];
static Py_ssize_t np_scalar_sizes[NP_SCALARS_MAX];
static int np_scalars_n = 0;

static inline Py_ssize_t np_scalar_size(PyTypeObject *t) {
    for (int i = 0; i < np_scalars_n; i++)
        if (np_scalar_types[i] == (PyObject *)t) return np_scalar_sizes[i];
    return 0;
}

static int bytes_at_value(PyObject *o, PyObject *b) {
    Py_ssize_t n = PyBytes_GET_SIZE(b);
    if ((size_t)Py_TYPE(o)->tp_basicsize < sizeof(PyObject) + (size_t)n) return 0;
    return memcmp((char *)o + sizeof(PyObject), PyBytes_AS_STRING(b), (size_t)n) == 0;
}

/* set_scalar_types(((type, sample, sample bytes, other sample, its bytes), ...))
 * -> how many were taken. A type is taken only when its samples' bytes are
 * where this file reads them; its exact type, not a subclass, and only a
 * type whose bytes are all of its value (not longdouble). */
static PyObject *py_set_scalar_types(PyObject *self, PyObject *rows) {
    if (!PyTuple_CheckExact(rows)) { PyErr_SetString(PyExc_TypeError, "set_scalar_types(tuple)"); return NULL; }
    PyObject *took[NP_SCALARS_MAX];
    Py_ssize_t sizes[NP_SCALARS_MAX];
    int n = 0;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(rows) && n < NP_SCALARS_MAX; i++) {
        PyObject *r = PyTuple_GET_ITEM(rows, i);
        if (!PyTuple_CheckExact(r) || PyTuple_GET_SIZE(r) != 5) continue;
        PyObject *t = PyTuple_GET_ITEM(r, 0), *a = PyTuple_GET_ITEM(r, 1), *ab = PyTuple_GET_ITEM(r, 2);
        PyObject *b = PyTuple_GET_ITEM(r, 3), *bb = PyTuple_GET_ITEM(r, 4);
        if (!PyType_Check(t) || Py_TYPE(a) != (PyTypeObject *)t || Py_TYPE(b) != (PyTypeObject *)t) continue;
        if (!PyBytes_CheckExact(ab) || !PyBytes_CheckExact(bb)) continue;
        Py_ssize_t size = PyBytes_GET_SIZE(ab);
        if (size < 1 || size > 16 || PyBytes_GET_SIZE(bb) != size) continue;
        if (memcmp(PyBytes_AS_STRING(ab), PyBytes_AS_STRING(bb), (size_t)size) == 0) continue;
        if (!bytes_at_value(a, ab) || !bytes_at_value(b, bb)) continue;
        int dup = 0;
        for (int j = 0; j < n; j++) dup |= took[j] == t;
        if (dup) continue;
        took[n] = t; sizes[n] = size; n++;
    }
    for (int i = 0; i < np_scalars_n; i++) Py_CLEAR(np_scalar_types[i]);
    for (int i = 0; i < n; i++) { np_scalar_types[i] = Py_NewRef(took[i]); np_scalar_sizes[i] = sizes[i]; }
    np_scalars_n = n;
    return PyLong_FromLong(n);
}

/* 1: encoded; 0: not a keyable value; -1: error */
static int kb_atom(KeyB *k, PyObject *o, int depth) {
    PyTypeObject *t = Py_TYPE(o);
    if (o == Py_None) return kb_sig(k, 'N') < 0 ? -1 : 1;
    if (o == Py_True) return kb_sig(k, 'T') < 0 ? -1 : 1;
    if (o == Py_False) return kb_sig(k, 'F') < 0 ? -1 : 1;
    if (t == &PyLong_Type) return (kb_sig(k, 'i') < 0 || kb_val(k, o) < 0) ? -1 : 1;
    if (t == &PyUnicode_Type) return (kb_sig(k, 's') < 0 || kb_val(k, o) < 0) ? -1 : 1;
    if (t == &PyBytes_Type) return (kb_sig(k, 'b') < 0 || kb_val(k, o) < 0) ? -1 : 1;
    if (t == &PyFloat_Type) return (kb_sig(k, 'f') < 0 || kb_bits(k, PyFloat_AS_DOUBLE(o)) < 0) ? -1 : 1;
    if (t == &PyComplex_Type) {
        Py_complex c = PyComplex_AsCComplex(o);
        return (kb_sig(k, 'c') < 0 || kb_bits(k, c.real) < 0 || kb_bits(k, c.imag) < 0) ? -1 : 1;
    }
    if (np_scalars_n) {
        Py_ssize_t size = np_scalar_size(t);
        if (size) {
            PyObject *b = PyBytes_FromStringAndSize((char *)o + sizeof(PyObject), size);
            if (!b) return -1;
            int rc = (kb_sig(k, 'n') < 0 || kb_val(k, (PyObject *)t) < 0 || kb_val(k, b) < 0) ? -1 : 1;
            Py_DECREF(b);
            return rc;
        }
    }
    if (t == &PyTuple_Type) {
        if (depth > 32) return 0;
        if (kb_sig(k, '(') < 0) return -1;
        Py_ssize_t n = PyTuple_GET_SIZE(o);
        for (Py_ssize_t i = 0; i < n; i++) {
            int r = kb_atom(k, PyTuple_GET_ITEM(o, i), depth + 1);
            if (r <= 0) return r;
        }
        return kb_sig(k, ')') < 0 ? -1 : 1;
    }
    /* A small list or dict of keyable values, by value: an equal key is an
     * equal value of the same exact types, which cash keys alike. */
    if (t == &PyList_Type) {
        if (depth > 32) return 0;
        Py_ssize_t n = PyList_GET_SIZE(o);
        if ((k->budget -= n + 1) < 0) return 0;
        int met = kb_met(k, o);
        if (met != 0) return met < 0 ? -1 : 0;
        if (kb_sig(k, '[') < 0) return -1;
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(o); i++) {
            int r = kb_atom(k, PyList_GET_ITEM(o, i), depth + 1);
            if (r <= 0) return r;
        }
        return kb_sig(k, ']') < 0 ? -1 : 1;
    }
    if (t == &PyDict_Type) {
        if (depth > 32) return 0;
        if ((k->budget -= 2 * PyDict_GET_SIZE(o) + 1) < 0) return 0;
        int met = kb_met(k, o);
        if (met != 0) return met < 0 ? -1 : 0;
        if (kb_sig(k, '{') < 0) return -1;
        Py_ssize_t pos = 0; PyObject *key, *val;
        while (PyDict_Next(o, &pos, &key, &val)) {
            int r = kb_atom(k, key, depth + 1);
            if (r > 0) r = kb_atom(k, val, depth + 1);
            if (r <= 0) return r;
        }
        return kb_sig(k, '}') < 0 ? -1 : 1;
    }
    return 0;
}

/* a top-level argument the watchers prove unchanged: its plain-data key
 * part (value_watch.KIND_PLAIN_KEY), as `peek` hands it out, or else the
 * token the decorator gave it after walking it into a key
 * (value_watch.KIND_WALKED) */
static PyObject *watched_digest(PyObject *o, uint64_t *gen) {
    if (!enabled || busy) return NULL;
    long r = rht_find((uintptr_t)o);
    if (r < 0) return NULL;
    busy = 1;
    Root *R = &roots[r];
    PyObject *res = NULL;
    int kind = (R->dg[1] && R->dgver[1] == R->version) ? 1 : 2;
    if (!R->dirty && same_object(R, o) && R->dg[kind] && R->dgver[kind] == R->version) {
        int v = verify(R);
        if (v < 0) { busy = 0; PyErr_Clear(); return NULL; }
        R = &roots[r];
        if (v == 1) { res = R->dg[kind]; R->last_used = tick; R->reuses++; *gen = R->gen; }
        else { mark_dirty((uint32_t)r); c_verify_fail++; }
    }
    busy = 0;
    return res;   /* borrowed */
}

static int kb_arg(KeyB *k, PyObject *o) {
    size_t n0 = k->n;
    Py_ssize_t v0 = PyList_GET_SIZE(k->vals);
    int r = kb_atom(k, o, 0);
    if (r != 0) return r;
    /* not keyable by value: drop what it wrote, then ask the watchers */
    k->n = n0;
    if (PyList_SetSlice(k->vals, v0, PyList_GET_SIZE(k->vals), NULL) < 0) return -1;
    if (k->watched) return 0;   /* two containers may share objects: the key says how */
    PyTypeObject *t = Py_TYPE(o);
    if (t == &PyBytes_Type || t == &PyUnicode_Type) return 0;
    PyObject *d = watched_digest(o, &k->wgen);
    if (d == NULL) return 0;
    k->watched = 1;
    return (kb_sig(k, 'W') < 0 || kb_val(k, d) < 0) ? -1 : 1;
}

/* NULL with no error: no key for these arguments. *gen, when given, gets
 * the `gen` of the watched argument the key holds, or 0 when none. */
static PyObject *memo_key_gen(PyObject *args, PyObject *kwargs, uint64_t *gen) {
    KeyB k = {0};
    k.budget = KB_BUDGET;
    k.vals = PyList_New(0);
    if (!k.vals) return NULL;
    PyObject *res = NULL;
    Py_ssize_t n = PyTuple_GET_SIZE(args);
    int r = 1;
    for (Py_ssize_t i = 0; i < n && r > 0; i++) r = kb_arg(&k, PyTuple_GET_ITEM(args, i));
    if (r > 0 && kwargs != NULL && kwargs != Py_None && PyDict_GET_SIZE(kwargs)) {
        if (!PyDict_Check(kwargs)) r = 0;
        Py_ssize_t pos = 0; PyObject *key, *val;
        while (r > 0 && PyDict_Next(kwargs, &pos, &key, &val)) {
            if (!PyUnicode_CheckExact(key)) { r = 0; break; }
            if (kb_sig(&k, '=') < 0 || kb_val(&k, key) < 0) { r = -1; break; }
            r = kb_arg(&k, val);
        }
    }
    if (r > 0) {
        PyObject *sig = PyBytes_FromStringAndSize(k.sig ? k.sig : "", (Py_ssize_t)k.n);
        if (sig) {
            if (PyList_Insert(k.vals, 0, sig) == 0) res = PyList_AsTuple(k.vals);
            Py_DECREF(sig);
        }
    }
    free(k.sig);
    free(k.met);
    Py_DECREF(k.vals);
    if (gen) *gen = k.wgen;
    return res;
}

static PyObject *memo_key(PyObject *args, PyObject *kwargs) { return memo_key_gen(args, kwargs, NULL); }

static PyObject *py_memo_key(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2 || !PyTuple_Check(args[0])) { PyErr_SetString(PyExc_TypeError, "memo_key(args, kwargs)"); return NULL; }
    PyObject *k = memo_key(args[0], args[1]);
    if (k == NULL && !PyErr_Occurred()) Py_RETURN_NONE;
    return k;
}

static int epoch_is(PyObject *o, uint64_t want) {
    if (!PyLong_CheckExact(o)) return 0;
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(o, &overflow);
    if (overflow || v == -1) { PyErr_Clear(); return 0; }
    return (uint64_t)v == want;
}

/* A pair of a memo's cells: a closure cell and what it held, or a user
 * function and its ``(__name__, __qualname__)``, which no function watcher
 * reports set (a name not ending the qualname is keyed: `renamed`). */
static inline int still_held(PyObject *c, PyObject *held) {
    if (PyCell_Check(c)) return PyCell_GET(c) == held;
    if (PyUnicode_CheckExact(c)) return scoped_holds(c, held);
    if (PyFunction_Check(c) && PyTuple_CheckExact(held) && PyTuple_GET_SIZE(held) == 2) {
        PyFunctionObject *f = (PyFunctionObject *)c;
        return f->func_name == PyTuple_GET_ITEM(held, 0) && f->func_qualname == PyTuple_GET_ITEM(held, 1);
    }
    return 0;
}

/* fast_lookup(memo, args, kwargs) -> entry | None
 *   memo  = [world epoch, entries {key: entry}, (cell, held, ...), (type, tag, ...), ...]
 *   entry = (cash epoch, store dict, cache key, store entry, ...)
 * The entry when the world and cash epochs are those it was made at,
 * every cell holds what it held, every class has its tag, and the store
 * still holds that very entry under that key. */
static PyObject *py_fast_lookup(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "fast_lookup(memo, args, kwargs)"); return NULL; }
    PyObject *memo = args[0];
    if (!PyList_CheckExact(memo) || PyList_GET_SIZE(memo) < 4 || !PyTuple_CheckExact(args[1])) goto declined;
    if (wg_check() < 0) goto declined;
    if (!epoch_is(PyList_GET_ITEM(memo, 0), core_epoch)) goto declined;
    PyObject *cells = PyList_GET_ITEM(memo, 2), *types = PyList_GET_ITEM(memo, 3);
    if (!PyTuple_CheckExact(cells) || !PyTuple_CheckExact(types)) goto declined;
    for (Py_ssize_t i = 0; i + 1 < PyTuple_GET_SIZE(cells); i += 2)
        if (!still_held(PyTuple_GET_ITEM(cells, i), PyTuple_GET_ITEM(cells, i + 1))) goto declined;
    for (Py_ssize_t i = 0; i + 1 < PyTuple_GET_SIZE(types); i += 2) {
        PyObject *t = PyTuple_GET_ITEM(types, i);
        if (!PyType_Check(t) || !type_tag_is(PyTuple_GET_ITEM(types, i + 1), (PyTypeObject *)t))
            goto declined;
    }
    PyObject *entries = PyList_GET_ITEM(memo, 1);
    if (!PyDict_CheckExact(entries) || PyDict_GET_SIZE(entries) == 0) goto declined;
    PyObject *key = memo_key(args[1], args[2]);
    if (key == NULL) { if (PyErr_Occurred()) return NULL; goto declined; }
    PyObject *entry = PyDict_GetItemWithError(entries, key);   /* borrowed */
    Py_DECREF(key);
    if (entry == NULL) { if (PyErr_Occurred()) return NULL; goto declined; }
    if (!PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) < 4) goto declined;
    if (!epoch_is(PyTuple_GET_ITEM(entry, 0), cash_epoch)) goto declined;
    PyObject *store = PyTuple_GET_ITEM(entry, 1);
    if (!PyDict_CheckExact(store)) goto declined;
    PyObject *held = PyDict_GetItemWithError(store, PyTuple_GET_ITEM(entry, 2));
    if (held != PyTuple_GET_ITEM(entry, 3)) { if (PyErr_Occurred()) return NULL; goto declined; }
    c_fast_hits++;
    return Py_NewRef(entry);
declined:
    c_fast_misses++;
    Py_RETURN_NONE;
}


/* world_holds(cells, types) -> bool
 *   What `fast_lookup` checks of a memo besides its epochs and entries:
 *   every cell holds what it held, every class is as it was watched.
 *   For the decorator's state memo (cash/decorator/state_memo.py). */
static PyObject *py_world_holds(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2 || !PyTuple_CheckExact(args[0]) || !PyTuple_CheckExact(args[1])) {
        PyErr_SetString(PyExc_TypeError, "world_holds(cells tuple, types tuple)"); return NULL;
    }
    PyObject *cells = args[0], *types = args[1];
    for (Py_ssize_t i = 0; i + 1 < PyTuple_GET_SIZE(cells); i += 2)
        if (!still_held(PyTuple_GET_ITEM(cells, i), PyTuple_GET_ITEM(cells, i + 1))) Py_RETURN_FALSE;
    for (Py_ssize_t i = 0; i + 1 < PyTuple_GET_SIZE(types); i += 2) {
        PyObject *t = PyTuple_GET_ITEM(types, i);
        if (!PyType_Check(t) || !type_tag_is(PyTuple_GET_ITEM(types, i + 1), (PyTypeObject *)t)) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}


/* -- serving a fast hit in C ------------------------------------------- */
/* memo state list slots (hit_memo keeps the same numbers) */
enum { S_WORLD = 0, S_ENTRIES, S_CELLS, S_TYPES, S_SERVE, S_ACC, S_SPEC, S_LOG, S_GUARD, S_CLEAR_AT, S_FLAGS,
       S_NSLOTS };
/* entry tuple slots */
enum { E_CASH = 0, E_STORE, E_KEY, E_HELD, E_HIT, E_VALUE, E_TOUCH, E_SAVED, E_LOG, E_BODY, E_NSLOTS };
#define PENDING_MAX 4096

static PyObject *hit_miss = NULL;          /* the "go the ordinary way" sentinel */
static PyObject *cv_call_entry = NULL, *cv_tracker = NULL, *cv_nested = NULL;
static long offers_open = 0;               /* notebook statements offering digests right now */

static double clock_perf(void) {
#if PY_VERSION_HEX >= 0x030D0000
    PyTime_t t; if (PyTime_PerfCounterRaw(&t) < 0) { PyErr_Clear(); return 0.0; }
    return PyTime_AsSecondsDouble(t);
#else
    return _PyTime_AsSecondsDouble(_PyTime_GetPerfCounter());
#endif
}
static double clock_mono(void) {
#if PY_VERSION_HEX >= 0x030D0000
    PyTime_t t; if (PyTime_MonotonicRaw(&t) < 0) { PyErr_Clear(); return 0.0; }
    return PyTime_AsSecondsDouble(t);
#else
    return _PyTime_AsSecondsDouble(_PyTime_GetMonotonicClock());
#endif
}
static double clock_wall(void) {
#if PY_VERSION_HEX >= 0x030D0000
    PyTime_t t; if (PyTime_TimeRaw(&t) < 0) { PyErr_Clear(); return 0.0; }
    return PyTime_AsSecondsDouble(t);
#else
    return _PyTime_AsSecondsDouble(_PyTime_GetSystemClock());
#endif
}

/* Acc: one memo's fast hits not yet added to its statistics (`HitMemo.flush`) */
typedef struct {
    PyObject_HEAD
    unsigned long long hits; double saved, lookup;
    unsigned long long pn; double pover, psaved, pbody;   /* for the net-loss ledger; pbody < 0: none */
    PyObject *last_key;
} Acc;

static void acc_dealloc(Acc *a) { Py_XDECREF(a->last_key); Py_TYPE(a)->tp_free((PyObject *)a); }
static PyObject *acc_new(PyTypeObject *t, PyObject *args, PyObject *kw) {
    Acc *a = (Acc *)t->tp_alloc(t, 0);
    if (a) a->pbody = -1.0;
    return (PyObject *)a;
}
/* take() -> (hits, saved, lookup, last_key, n, overhead, saved_bodies, max_body) | None; zeroes it */
static PyObject *acc_take(Acc *a, PyObject *noargs) {
    if (!a->hits && !a->pn) Py_RETURN_NONE;
    PyObject *lk = a->last_key ? a->last_key : Py_None;
    PyObject *body = a->pbody >= 0 ? PyFloat_FromDouble(a->pbody) : Py_NewRef(Py_None);
    if (!body) return NULL;
    PyObject *r = Py_BuildValue("(KddOKddN)", a->hits, a->saved, a->lookup, lk, a->pn, a->pover, a->psaved, body);
    if (!r) return NULL;
    a->hits = 0; a->saved = a->lookup = 0.0; a->pn = 0; a->pover = a->psaved = 0.0; a->pbody = -1.0;
    Py_CLEAR(a->last_key);
    return r;
}
static PyObject *acc_pending(Acc *a, void *c) { return PyBool_FromLong(a->hits || a->pn); }
static PyMethodDef acc_methods[] = {{"take", (PyCFunction)acc_take, METH_NOARGS, ""}, {NULL}};
static PyGetSetDef acc_getset[] = {{"pending", (getter)acc_pending, NULL, "", NULL}, {NULL}};
static PyTypeObject AccType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cash._cwatch.Acc", .tp_basicsize = sizeof(Acc), .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = acc_new, .tp_dealloc = (destructor)acc_dealloc, .tp_methods = acc_methods, .tp_getset = acc_getset};

/* Touch: the RAM tier's read bookkeeping of one entry, held back
 * (InMemoryBackend.get: last_access, access_count, _touch) */
typedef struct {
    PyObject_HEAD
    PyObject *ram, *md, *key;
    unsigned long long n; double last; int dirty;
} Touch;
static PyObject *touch_dirty = NULL;   /* list of Touch with reads held back */

static void touch_dealloc(Touch *t) {
    Py_XDECREF(t->ram); Py_XDECREF(t->md); Py_XDECREF(t->key);
    Py_TYPE(t)->tp_free((PyObject *)t);
}
static PyObject *touch_new(PyTypeObject *tp, PyObject *args, PyObject *kw) {
    PyObject *ram, *md, *key;
    if (!PyArg_ParseTuple(args, "OOO", &ram, &md, &key)) return NULL;
    Touch *t = (Touch *)tp->tp_alloc(tp, 0);
    if (!t) return NULL;
    t->ram = Py_NewRef(ram); t->md = Py_NewRef(md); t->key = Py_NewRef(key);
    return (PyObject *)t;
}
static PyTypeObject TouchType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cash._cwatch.Touch", .tp_basicsize = sizeof(Touch), .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = touch_new, .tp_dealloc = (destructor)touch_dealloc};

/* take_touches() -> [(ram, md, key, reads, last read)]: every held-back read, once */
static PyObject *py_take_touches(PyObject *self, PyObject *noargs) {
    PyObject *out = PyList_New(0);
    if (!out) return NULL;
    if (!touch_dirty) return out;
    PyObject *dirty = touch_dirty;
    touch_dirty = NULL;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(dirty); i++) {
        Touch *t = (Touch *)PyList_GET_ITEM(dirty, i);
        if (t->n) {
            PyObject *r = Py_BuildValue("(OOOKd)", t->ram, t->md, t->key, t->n, t->last);
            if (!r || PyList_Append(out, r) < 0) { Py_XDECREF(r); Py_DECREF(out); Py_DECREF(dirty); return NULL; }
            Py_DECREF(r);
        }
        t->n = 0; t->dirty = 0;
    }
    Py_DECREF(dirty);
    return out;
}

/* the call log: (owner, template, timestamp, seconds) per fast hit, in order */
#define LOGCAP 10000
typedef struct { PyObject *owner, *tmpl; double ts, dt; } LogRec;
static LogRec *ring = NULL; static size_t ring_head = 0, ring_n = 0;

static int ring_push(PyObject *owner, PyObject *tmpl, double ts, double dt) {
    if (!ring) { ring = calloc(LOGCAP, sizeof *ring); if (!ring) { PyErr_NoMemory(); return -1; } }
    size_t i = (ring_head + ring_n) % LOGCAP;
    if (ring_n == LOGCAP) {   /* full: the oldest goes, as from a bounded deque */
        Py_CLEAR(ring[ring_head].owner); Py_CLEAR(ring[ring_head].tmpl);
        ring_head = (ring_head + 1) % LOGCAP; ring_n--;
        i = (ring_head + ring_n) % LOGCAP;
    }
    ring[i].owner = Py_NewRef(owner); ring[i].tmpl = Py_NewRef(tmpl); ring[i].ts = ts; ring[i].dt = dt;
    ring_n++;
    return 0;
}

/* take_log() -> [(owner, template, timestamp, seconds)], oldest first */
static PyObject *py_take_log(PyObject *self, PyObject *noargs) {
    PyObject *out = PyList_New((Py_ssize_t)ring_n);
    if (!out) return NULL;
    for (size_t j = 0; j < ring_n; j++) {
        LogRec *r = &ring[(ring_head + j) % LOGCAP];
        PyObject *t = Py_BuildValue("(NNdd)", r->owner, r->tmpl, r->ts, r->dt);   /* steals both */
        r->owner = r->tmpl = NULL;
        if (!t) {   /* drop the rest */
            for (size_t k = j + 1; k < ring_n; k++) {
                LogRec *q = &ring[(ring_head + k) % LOGCAP];
                Py_CLEAR(q->owner); Py_CLEAR(q->tmpl);
            }
            ring_n = 0; ring_head = 0; Py_DECREF(out); return NULL;
        }
        PyList_SET_ITEM(out, (Py_ssize_t)j, t);
    }
    ring_n = 0; ring_head = 0;
    return out;
}

static PyObject *py_hit_configure(PyObject *self, PyObject *args) {
    PyObject *miss, *ce, *tr, *ne;
    if (!PyArg_ParseTuple(args, "OOOO", &miss, &ce, &tr, &ne)) return NULL;
    Py_XSETREF(hit_miss, Py_NewRef(miss));
    Py_XSETREF(cv_call_entry, Py_NewRef(ce));
    Py_XSETREF(cv_tracker, Py_NewRef(tr));
    Py_XSETREF(cv_nested, Py_NewRef(ne));
    Py_RETURN_NONE;
}

/* offers(+1 | -1): a notebook statement opened or closed its digest offer */
static PyObject *py_offers(PyObject *self, PyObject *d) {
    long v = PyLong_AsLong(d);
    if (v == -1 && PyErr_Occurred()) return NULL;
    offers_open += v;
    if (offers_open < 0) offers_open = 0;
    return PyLong_FromLong(offers_open);
}

static int cv_is_none(PyObject *cv) {
    if (cv == NULL) return 0;
    PyObject *v = NULL;
    if (PyContextVar_Get(cv, NULL, &v) < 0) { PyErr_Clear(); return 0; }
    int none = (v == NULL || v == Py_None);
    Py_XDECREF(v);
    return none;
}

/* the key of the commonest call: up to 20 positional atoms, no keywords.
 * (code, value...) where code holds 3 bits per argument's kind and a
 * leading 1; a float is its bits. NULL with no error: not this shape. */
static PyObject *quick_key(PyObject *args, PyObject *kwargs) {
    if (kwargs != NULL && kwargs != Py_None && (!PyDict_Check(kwargs) || PyDict_GET_SIZE(kwargs))) return NULL;
    Py_ssize_t n = PyTuple_GET_SIZE(args);
    if (n > 20) return NULL;
    uint64_t code = 1;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *o = PyTuple_GET_ITEM(args, i);
        PyTypeObject *t = Py_TYPE(o);
        unsigned c;
        if (o == Py_None) c = 1; else if (o == Py_True) c = 2; else if (o == Py_False) c = 3;
        else if (t == &PyLong_Type) c = 4; else if (t == &PyUnicode_Type) c = 5; else if (t == &PyBytes_Type) c = 6;
        else if (t == &PyFloat_Type) c = 7; else return NULL;
        code = (code << 3) | c;
    }
    PyObject *k = PyTuple_New(n + 1);
    if (!k) return NULL;
    PyObject *cv = PyLong_FromUnsignedLongLong(code);
    if (!cv) { Py_DECREF(k); return NULL; }
    PyTuple_SET_ITEM(k, 0, cv);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *o = PyTuple_GET_ITEM(args, i);
        PyObject *v;
        if (Py_TYPE(o) == &PyFloat_Type) {
            double d = PyFloat_AS_DOUBLE(o); uint64_t b; memcpy(&b, &d, sizeof b);
            v = PyLong_FromUnsignedLongLong(b);
            if (!v) { Py_DECREF(k); return NULL; }
        } else v = Py_NewRef(o);
        PyTuple_SET_ITEM(k, i + 1, v);
    }
    return k;
}

static PyObject *any_key_gen(PyObject *args, PyObject *kwargs, uint64_t *gen) {
    if (gen) *gen = 0;
    PyObject *k = quick_key(args, kwargs);
    if (k || PyErr_Occurred()) return k;
    return memo_key_gen(args, kwargs, gen);
}

static PyObject *any_key(PyObject *args, PyObject *kwargs) { return any_key_gen(args, kwargs, NULL); }

/* fast_call(state, args, kwargs) -> the result, or the miss sentinel
 * A hit whose entry needs more than C does here (a ttl, files to check, a
 * copy to make, verify mode, the clear check due, accounting to hand
 * over, a guard that moved) goes to state[S_SERVE](entry, args, kwargs, t0).
 * state[S_GUARD] is None or (fn, value): fn() == value while what the key
 * read and no watcher sees is unchanged (abc.get_cache_token for the ABC
 * registrations of the classes met); when it differs, Python looks. */
static PyObject *py_fast_call(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 3 || hit_miss == NULL || !PyTuple_CheckExact(args[1])) {
        PyErr_SetString(PyExc_TypeError, "fast_call(state, args, kwargs)"); return NULL;
    }
    PyObject *st = args[0];
    if (!PyList_Check(st) || PyList_GET_SIZE(st) < S_NSLOTS) goto miss;
    if (!epoch_is(PyList_GET_ITEM(st, S_WORLD), core_epoch)) goto miss;
    PyObject *entries = PyList_GET_ITEM(st, S_ENTRIES);
    if (!PyDict_CheckExact(entries) || PyDict_GET_SIZE(entries) == 0) goto miss;
    if (offers_open || !cv_is_none(cv_call_entry) || !cv_is_none(cv_tracker) || !cv_is_none(cv_nested)) goto miss;
    if (wg_check() < 0) goto miss;   /* the warnings state: may move the cash epoch */
    double t0 = clock_perf();
    PyObject *cells = PyList_GET_ITEM(st, S_CELLS), *types = PyList_GET_ITEM(st, S_TYPES);
    if (!PyTuple_CheckExact(cells) || !PyTuple_CheckExact(types)) goto miss;
    for (Py_ssize_t i = 0; i + 1 < PyTuple_GET_SIZE(cells); i += 2)
        if (!still_held(PyTuple_GET_ITEM(cells, i), PyTuple_GET_ITEM(cells, i + 1))) goto miss;
    for (Py_ssize_t i = 0; i + 1 < PyTuple_GET_SIZE(types); i += 2) {
        PyObject *t = PyTuple_GET_ITEM(types, i);
        if (!PyType_Check(t) || !type_tag_is(PyTuple_GET_ITEM(types, i + 1), (PyTypeObject *)t))
            goto miss;
    }
    int guard_moved = 0;
    PyObject *guard = PyList_GET_ITEM(st, S_GUARD);
    if (guard != Py_None) {
        if (!PyTuple_CheckExact(guard) || PyTuple_GET_SIZE(guard) != 2) goto miss;
        PyObject *now = PyObject_CallNoArgs(PyTuple_GET_ITEM(guard, 0));
        if (now == NULL) return NULL;
        int same = PyObject_RichCompareBool(now, PyTuple_GET_ITEM(guard, 1), Py_EQ);
        Py_DECREF(now);
        if (same < 0) return NULL;
        guard_moved = !same;
    }
    PyObject *key = any_key(args[1], args[2]);
    if (key == NULL) { if (PyErr_Occurred()) return NULL; goto miss; }
    PyObject *entry = PyDict_GetItemWithError(entries, key);   /* borrowed */
    Py_DECREF(key);
    if (entry == NULL) { if (PyErr_Occurred()) return NULL; goto miss; }
    if (!PyTuple_CheckExact(entry) || PyTuple_GET_SIZE(entry) < E_NSLOTS) goto miss;
    if (!epoch_is(PyTuple_GET_ITEM(entry, E_CASH), cash_epoch)) goto miss;
    PyObject *store = PyTuple_GET_ITEM(entry, E_STORE), *ckey = PyTuple_GET_ITEM(entry, E_KEY);
    if (!PyDict_CheckExact(store)) goto miss;
    PyObject *held = PyDict_GetItemWithError(store, ckey);
    if (held != PyTuple_GET_ITEM(entry, E_HELD)) { if (PyErr_Occurred()) return NULL; goto miss; }
    c_fast_hits++;
    PyObject *value = PyTuple_GET_ITEM(entry, E_VALUE), *accobj = PyList_GET_ITEM(st, S_ACC);
    PyObject *clear_at = PyList_GET_ITEM(st, S_CLEAR_AT), *touchobj = PyTuple_GET_ITEM(entry, E_TOUCH);
    PyObject *saved = PyTuple_GET_ITEM(entry, E_SAVED), *body = PyTuple_GET_ITEM(entry, E_BODY);
    if (guard_moved || value == hit_miss || PyList_GET_ITEM(st, S_FLAGS) != Py_False || Py_TYPE(accobj) != &AccType ||
        Py_TYPE(touchobj) != &TouchType || !PyFloat_CheckExact(clear_at) || !PyFloat_CheckExact(saved) ||
        ((Acc *)accobj)->pn >= PENDING_MAX || clock_mono() >= PyFloat_AS_DOUBLE(clear_at)) {
        PyObject *t = PyFloat_FromDouble(t0);
        if (!t) return NULL;
        PyObject *res = PyObject_CallFunctionObjArgs(PyList_GET_ITEM(st, S_SERVE), entry, args[1], args[2], t, NULL);
        Py_DECREF(t);
        return res;
    }
    /* served here: what an ordinary hit records, held back until read */
    double wall = clock_wall();
    Touch *tc = (Touch *)touchobj;
    tc->n++; tc->last = wall;
    if (!tc->dirty) {
        if (!touch_dirty && !(touch_dirty = PyList_New(0))) return NULL;
        if (PyList_Append(touch_dirty, touchobj) < 0) return NULL;
        tc->dirty = 1;
    }
    double dt = clock_perf() - t0;
    if (ring_push(PyList_GET_ITEM(st, S_LOG), PyTuple_GET_ITEM(entry, E_LOG), wall, dt) < 0) return NULL;
    Acc *a = (Acc *)accobj;
    a->hits++; a->saved += PyFloat_AS_DOUBLE(saved); a->lookup += dt;
    if (a->last_key != ckey) Py_XSETREF(a->last_key, Py_NewRef(ckey));
    if (PyFloat_CheckExact(body)) {
        double b = PyFloat_AS_DOUBLE(body);
        a->pn++; a->pover += dt; a->psaved += b;
        if (b > a->pbody) a->pbody = b;
    }
    return Py_NewRef(value);
miss:
    c_fast_misses++;
    return Py_NewRef(hit_miss);
}

/* keyed(args, kwargs) -> (any_key, gen) | None: gen is the `gen` of the
 * watched argument the key holds (0: none). A plain value's key part is a
 * digest of its content, which comes back when the content does; its gen
 * does not, so a key equal again after a change is told apart. */
static PyObject *py_keyed(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2 || !PyTuple_Check(args[0])) { PyErr_SetString(PyExc_TypeError, "keyed(args, kwargs)"); return NULL; }
    uint64_t gen = 0;
    PyObject *k = any_key_gen(args[0], args[1], &gen);
    if (k == NULL) { if (PyErr_Occurred()) return NULL; Py_RETURN_NONE; }
    return Py_BuildValue("(NK)", k, (unsigned long long)gen);
}

/* gen(value) -> the `gen` of a clean tracked value, or None; reads no
 * content, so a write since shows only at the next check */
static PyObject *py_gen(PyObject *self, PyObject *o) {
    long r = rht_find((uintptr_t)o);
    if (r < 0) Py_RETURN_NONE;
    Root *R = &roots[r];
    if (R->dirty || !same_object(R, o)) Py_RETURN_NONE;
    return PyLong_FromUnsignedLongLong(R->gen);
}

static PyObject *py_any_key(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2 || !PyTuple_Check(args[0])) { PyErr_SetString(PyExc_TypeError, "any_key(args, kwargs)"); return NULL; }
    PyObject *k = any_key(args[0], args[1]);
    if (k == NULL && !PyErr_Occurred()) Py_RETURN_NONE;
    return k;
}

/* Is *v* exactly one of the scalar classes `lookups_seen._SCALARS` names? */
static inline int plain_scalar(PyObject *v) {
    PyTypeObject *t = Py_TYPE(v);
    return v == Py_None || t == &PyLong_Type || t == &PyBool_Type || t == &PyFloat_Type || t == &PyUnicode_Type ||
           t == &PyBytes_Type || t == &PyComplex_Type;
}

/* Does *v*, exactly a tuple, list, dict, set or frozenset, hold only
   scalars (`plain_scalar`), keys too? Read in C: no code of an item's runs.
   -1 when *v* is none of them. */
static int plain_container(PyObject *v) {
    PyTypeObject *t = Py_TYPE(v);
    if (t == &PyTuple_Type) {
        for (Py_ssize_t i = 0, n = PyTuple_GET_SIZE(v); i < n; i++)
            if (!plain_scalar(PyTuple_GET_ITEM(v, i))) return 0;
        return 1;
    }
    if (t == &PyList_Type) {
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(v); i++)
            if (!plain_scalar(PyList_GET_ITEM(v, i))) return 0;
        return 1;
    }
    if (t == &PyDict_Type) {
        Py_ssize_t pos = 0;
        PyObject *k, *val;
        while (PyDict_Next(v, &pos, &k, &val))
            if (!plain_scalar(k) || !plain_scalar(val)) return 0;
        return 1;
    }
    if (t == &PySet_Type || t == &PyFrozenSet_Type) {
        /* An exact set's iterator runs no code. */
        PyObject *iter = PyObject_GetIter(v);
        if (iter == NULL) { PyErr_Clear(); return 0; }
        PyObject *k;
        int all = 1;
        while (all && (k = PyIter_Next(iter)) != NULL) {
            all = plain_scalar(k);
            Py_DECREF(k);
        }
        Py_DECREF(iter);
        if (PyErr_Occurred()) { PyErr_Clear(); return 0; }
        return all;
    }
    return -1;
}

/* `lookups_seen`'s PY_RETURN callback for a library callee, which may run
   millions of times in a loop (``random.randint`` in a simulation): a
   value of exactly one of the scalar classes `lookups_seen._SCALARS` names
   never stands by reference, nor does a tuple, list or dict holding only
   such values, so None is returned here without a Python frame; any other
   value goes to *slow* (the Python callback, held as this function's
   self) with the same arguments, a container holding anything else
   included, as an object found by its name may be in it. Every return is
   still seen. */
static PyObject *plain_return_call(PyObject *slow, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs == 3) {
        PyObject *v = args[2];
        if (plain_scalar(v) || plain_container(v) == 1)
            Py_RETURN_NONE;
    }
    return PyObject_Vectorcall(slow, args, (size_t)nargs, NULL);
}

/* One item `py_pure_data` meets: 1 when it is a scalar, or a container
   now on *stack*; 0 when it is anything else; -1 out of memory. */
static int pd_item(PyObject *item, PyObject ***stack, Py_ssize_t *cap, Py_ssize_t *top) {
    if (plain_scalar(item)) return 1;
    PyTypeObject *t = Py_TYPE(item);
    if (t != &PyTuple_Type && t != &PyList_Type && t != &PyDict_Type && t != &PySet_Type && t != &PyFrozenSet_Type)
        return 0;
    if (*top == *cap) {
        PyObject **grown = PyMem_Realloc(*stack, 2 * (size_t)*cap * sizeof(PyObject *));
        if (grown == NULL) { PyErr_NoMemory(); return -1; }
        *stack = grown;
        *cap *= 2;
    }
    (*stack)[(*top)++] = item;
    return 1;
}

/* pure_data(value, cap) -> bool: is *value* exactly a tuple, list, dict,
   set or frozenset holding only scalars (`plain_scalar`) and such
   containers, keys too, at any depth, in at most *cap* items in all (a
   dict's key and value count two)? Read in C with no code of an item's
   run, so nothing changes under the read; past *cap* (a cycle too),
   False. `lookups_seen._pure_data` is the Python reading, which answers
   the same. */
static PyObject *py_pure_data(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 2) { PyErr_SetString(PyExc_TypeError, "pure_data(value, cap)"); return NULL; }
    Py_ssize_t left = PyLong_AsSsize_t(args[1]);
    if (left == -1 && PyErr_Occurred()) return NULL;
    Py_ssize_t cap = 64, top = 0;
    PyObject **stack = PyMem_Malloc((size_t)cap * sizeof(PyObject *));
    if (stack == NULL) return PyErr_NoMemory();
    int r = pd_item(args[0], &stack, &cap, &top);
    if (r == 1 && top == 0) r = 0; /* a scalar: not a container */
    while (r == 1 && top > 0) {
        PyObject *v = stack[--top];
        PyTypeObject *t = Py_TYPE(v);
        if (t == &PyTuple_Type) {
            Py_ssize_t n = PyTuple_GET_SIZE(v);
            if ((left -= n) < 0) { r = 0; break; }
            for (Py_ssize_t i = 0; i < n && r == 1; i++) r = pd_item(PyTuple_GET_ITEM(v, i), &stack, &cap, &top);
        } else if (t == &PyList_Type) {
            Py_ssize_t n = PyList_GET_SIZE(v);
            if ((left -= n) < 0) { r = 0; break; }
            for (Py_ssize_t i = 0; i < n && r == 1; i++) r = pd_item(PyList_GET_ITEM(v, i), &stack, &cap, &top);
        } else if (t == &PyDict_Type) {
            if ((left -= 2 * PyDict_GET_SIZE(v)) < 0) { r = 0; break; }
            Py_ssize_t pos = 0;
            PyObject *k, *val;
            while (r == 1 && PyDict_Next(v, &pos, &k, &val)) {
                r = pd_item(k, &stack, &cap, &top);
                if (r == 1) r = pd_item(val, &stack, &cap, &top);
            }
        } else {
            /* A set: its iterator runs no code, and each item stays held
               by the set, which nothing changes while this reads. */
            if ((left -= PySet_GET_SIZE(v)) < 0) { r = 0; break; }
            PyObject *iter = PyObject_GetIter(v);
            if (iter == NULL) { r = -1; break; }
            PyObject *k;
            while (r == 1 && (k = PyIter_Next(iter)) != NULL) {
                Py_DECREF(k);
                r = pd_item(k, &stack, &cap, &top);
            }
            Py_DECREF(iter);
            if (PyErr_Occurred()) r = -1;
        }
    }
    PyMem_Free(stack);
    if (r < 0) return NULL;
    return PyBool_FromLong(r == 1);
}

static PyMethodDef plain_return_def = {
    "plain_return_filter", (PyCFunction)(void (*)(void))plain_return_call, METH_FASTCALL,
    "(code, offset, retval): None for a plain retval, else the slow callback's answer"};

static PyObject *py_plain_return_filter(PyObject *self, PyObject *slow) {
    if (!PyCallable_Check(slow)) {
        PyErr_SetString(PyExc_TypeError, "plain_return_filter: the slow callback must be callable");
        return NULL;
    }
    return PyCFunction_New(&plain_return_def, slow);
}

static PyMethodDef methods[] = {
    {"check",(PyCFunction)(void (*)(void))py_check, METH_FASTCALL, "check(value, kind) -> digest | status int"},
    {"seen", (PyCFunction)(void (*)(void))py_seen, METH_FASTCALL, "seen(value, seconds)"},
    {"arm", (PyCFunction)(void (*)(void))py_arm, METH_FASTCALL, "arm(value, anchors=None) -> (status, detail)"},
    {"commit", (PyCFunction)(void (*)(void))py_commit, METH_FASTCALL, "commit(value, kind, digest, seconds) -> bool"},
    {"peek", (PyCFunction)(void (*)(void))py_peek, METH_FASTCALL, "peek(value, kind) -> digest | None"},
    {"forget", py_forget, METH_O, "stop tracking value"},
    {"pure_data", (PyCFunction)(void (*)(void))py_pure_data, METH_FASTCALL, "pure_data(value, cap) -> bool"},
    {"version", py_version, METH_O, "the version of a clean tracked value, or None"},
    {"set_type_verdict", (PyCFunction)(void (*)(void))py_set_type_verdict, METH_FASTCALL, ""},
    {"type_verdict", py_type_verdict, METH_O, ""},
    {"configure", (PyCFunction)(void (*)(void))py_configure, METH_VARARGS | METH_KEYWORDS, ""},
    {"reset", py_reset, METH_NOARGS, "drop every root and verdict"},
    {"stats", py_stats, METH_NOARGS, ""},
    {"info", py_info, METH_O, ""},
    {"world_epoch", py_world_epoch, METH_NOARGS, ""},
    {"core_epoch", py_core_epoch, METH_NOARGS, ""},
    {"world_watch_log", py_world_watch_log, METH_O, ""},
    {"world_moved_only_in", (PyCFunction)(void (*)(void))py_world_moved_only_in, METH_FASTCALL, ""},
    {"core_moved_only_in", (PyCFunction)(void (*)(void))py_core_moved_only_in, METH_FASTCALL, ""},
    {"func_sets", py_func_sets, METH_NOARGS, ""},
    {"world_scope", py_world_scope, METH_O, ""},
    {"scoped_cells", py_scoped_cells, METH_O, ""},
    {"cash_epoch", py_cash_epoch, METH_NOARGS, ""},
    {"bump_cash", py_bump_cash, METH_NOARGS, ""},
    {"bump_world", py_bump_world, METH_NOARGS, ""},
    {"world_watch_dict", (PyCFunction)(void (*)(void))py_world_watch_dict, METH_FASTCALL, ""},
    {"world_watch_type", py_world_watch_type, METH_O, ""},
    {"world_add_names", py_world_add_names, METH_O, ""},
    {"world_quiet", (PyCFunction)(void (*)(void))py_world_quiet, METH_FASTCALL, ""},
    {"warn_watch", (PyCFunction)(void (*)(void))py_warn_watch, METH_FASTCALL, ""},
    {"warn_check", py_warn_check, METH_NOARGS, ""},
    {"world_info", py_world_info, METH_NOARGS, ""},
    {"set_scalar_types", py_set_scalar_types, METH_O, "the numpy number types keyed by their bytes"},
    {"memo_key", (PyCFunction)(void (*)(void))py_memo_key, METH_FASTCALL, ""},
    {"expect_set", (PyCFunction)(void (*)(void))py_expect_set, METH_FASTCALL, ""},
    {"expect_clear", py_expect_clear, METH_NOARGS, ""},
    {"fast_lookup", (PyCFunction)(void (*)(void))py_fast_lookup, METH_FASTCALL, ""},
    {"world_holds", (PyCFunction)(void (*)(void))py_world_holds, METH_FASTCALL, ""},
    {"fast_call", (PyCFunction)(void (*)(void))py_fast_call, METH_FASTCALL, ""},
    {"hit_configure", py_hit_configure, METH_VARARGS, ""},
    {"take_touches", py_take_touches, METH_NOARGS, ""},
    {"take_log", py_take_log, METH_NOARGS, ""},
    {"any_key", (PyCFunction)(void (*)(void))py_any_key, METH_FASTCALL, ""},
    {"keyed", (PyCFunction)(void (*)(void))py_keyed, METH_FASTCALL, ""},
    {"gen", py_gen, METH_O, "the arm generation of a clean tracked value, or None"},
    {"offers", py_offers, METH_O, ""},
    {"set_weak_callback", py_set_weak_callback, METH_O, "the callback of the weak references made"},
    {"record", py_record, METH_O, "record(d) -> KeyRecorder: the keys of d that change, and what they held"},
    {"plain_return_filter", py_plain_return_filter, METH_O,
     "plain_return_filter(slow) -> a PY_RETURN callback answering a plain value itself"},
    {NULL, NULL, 0, NULL}};

static int find_set_dummy(void) {
    /* the marker a set leaves where it deleted a key (not exported on every version) */
    PyObject *s = PySet_New(NULL);
    if (!s) return -1;
    PyObject *k = PyLong_FromLong(12345);
    if (!k || PySet_Add(s, k) < 0 || PySet_Discard(s, k) < 0) { Py_XDECREF(k); Py_DECREF(s); return -1; }
    Py_DECREF(k);
    PySetObject *so = (PySetObject *)s;
    for (Py_ssize_t i = 0; i <= so->mask; i++) {
        if (so->table[i].key) { set_dummy = so->table[i].key; break; }
    }
    Py_DECREF(s);
    if (!set_dummy) { PyErr_SetString(PyExc_RuntimeError, "cash._cwatch: no set dummy"); return -1; }
    return 0;
}

PyObject *cwatch_set_dummy(void) { return set_dummy; }

/* Is `token` the digest peek(value, kind) would hand back: the value armed,
   and proved unchanged since `token` was committed for `kind`? For a caller
   in C that acts on the answer in the same call, with no bytecode between
   the proof and the act for another thread to change the value in
   (cprivate.c). Never raises. */
int cwatch_holds_token(PyObject *o, long kind, PyObject *token) {
    if (kind < 0 || kind >= NKINDS || !enabled || busy) return 0;
    long r = rht_find((uintptr_t)o);
    if (r < 0) return 0;
    busy = 1;
    Root *R = &roots[r];
    int ok = 0;
    if (!R->dirty && same_object(R, o) && R->dg[kind] && R->dgver[kind] == R->version) {
        int v = verify(R);
        R = &roots[r];
        if (v < 0) PyErr_Clear();
        else if (v == 1) ok = R->dg[kind] == token;
        else { mark_dirty((uint32_t)r); c_verify_fail++; }
    }
    busy = 0;
    return ok;
}

/* the datetime classes `dt_index` knows, and the names pickle finds them by;
   without the datetime module they are not atoms */
static int dt_init(void) {
    PyDateTime_IMPORT;
    if (!PyDateTimeAPI) { PyErr_Clear(); return 0; }
    PyTypeObject *ts[4] = {PyDateTimeAPI->DateTimeType, PyDateTimeAPI->DateType, PyDateTimeAPI->TimeType,
                           PyDateTimeAPI->DeltaType};
    for (int i = 0; i < 4; i++) {
        PyObject *m = PyObject_GetAttrString((PyObject *)ts[i], "__module__");
        PyObject *q = m ? PyObject_GetAttrString((PyObject *)ts[i], "__qualname__") : NULL;
        if (!m || !q || !PyUnicode_CheckExact(m) || !PyUnicode_CheckExact(q)) {
            Py_XDECREF(m); Py_XDECREF(q);
            for (int j = 0; j < i; j++) { Py_CLEAR(dt_mods[j]); Py_CLEAR(dt_quals[j]); }
            PyErr_Clear();
            return 0;
        }
        dt_mods[i] = m; dt_quals[i] = q;
    }
    for (int i = 0; i < 4; i++) dt_types[i] = (PyTypeObject *)Py_NewRef(ts[i]);
    return 0;
}

#else  /* !CWATCH_USABLE */
static PyMethodDef methods[] = {{NULL, NULL, 0, NULL}};
#endif

static int exec_module(PyObject *m) {
    if (PyModule_AddIntConstant(m, "API_VERSION", CWATCH_API_VERSION) < 0) return -1;
    if (PyModule_AddStringConstant(m, "__version__", CWATCH_VERSION) < 0) return -1;
#if CWATCH_USABLE
    if (PyModule_AddObjectRef(m, "USABLE", Py_True) < 0) return -1;
    if (PyModule_AddObjectRef(m, "UNUSABLE_REASON", Py_None) < 0) return -1;
    if (!s_module) {
        s_module = PyUnicode_InternFromString("__module__");
        s_getstate = PyUnicode_InternFromString("__getstate__");
        s_reduce = PyUnicode_InternFromString("__reduce__");
        s_reduce_ex = PyUnicode_InternFromString("__reduce_ex__");
        s_dot = PyUnicode_InternFromString(".");
        if (!s_module || !s_getstate || !s_reduce || !s_reduce_ex || !s_dot) return -1;
        if (find_set_dummy() < 0) return -1;
    }
    if (!dt_types[0] && dt_init() < 0) return -1;
    struct { const char *n; int v; } consts[] = {
        {"FIRST", ST_FIRST}, {"ARM", ST_ARM}, {"SKIP", ST_SKIP}, {"BUSY", ST_BUSY}, {"OFF", ST_OFF},
        {"ARMED", A_ARMED}, {"ALREADY", A_ALREADY}, {"NEED_TYPE", A_NEED_TYPE},
        {"INELIGIBLE", A_INELIGIBLE}, {"TOO_SMALL", A_TOO_SMALL}, {"NO_ANCHOR", A_NO_ANCHOR},
        {"OVER_BUDGET", A_OVER_BUDGET}, {"ARM_BUSY", A_BUSY}, {"KEPT", A_KEPT}, {"KINDS", NKINDS},
        {"SIGHT_BITS", SIGHT_BITS}, {"SIGHT_WAYS", SIGHT_WAYS}};
    for (size_t i = 0; i < sizeof consts / sizeof consts[0]; i++)
        if (PyModule_AddIntConstant(m, consts[i].n, consts[i].v) < 0) return -1;
    if (PyType_Ready(&AccType) < 0 || PyType_Ready(&TouchType) < 0 || PyType_Ready(&KeyRecorderType) < 0) return -1;
    if (!rec_absent) {
        rec_absent = PyObject_CallNoArgs((PyObject *)&PyBaseObject_Type);
        if (!rec_absent) return -1;
    }
    if (PyModule_AddObjectRef(m, "ABSENT", rec_absent) < 0) return -1;
    struct { const char *n; int v; } rec_consts[] = {
        {"REC_CLEARED", REC_CLEARED}, {"REC_CLONED", REC_CLONED}, {"REC_GONE", REC_GONE},
        {"REC_ODD", REC_ODD}, {"REC_FAILED", REC_FAILED}, {"REC_THREAD", REC_THREAD}};
    for (size_t i = 0; i < sizeof rec_consts / sizeof rec_consts[0]; i++)
        if (PyModule_AddIntConstant(m, rec_consts[i].n, rec_consts[i].v) < 0) return -1;
    if (PyModule_AddObjectRef(m, "Acc", (PyObject *)&AccType) < 0) return -1;
    if (PyModule_AddObjectRef(m, "Touch", (PyObject *)&TouchType) < 0) return -1;
    if (cwalk_add_functions(m) < 0 || caudit_add_functions(m) < 0 || cfilehook_add_functions(m) < 0 ||
        cviews_add_functions(m) < 0 || csets_add_functions(m) < 0 || cgc_add_functions(m) < 0 ||
        cprivate_add_functions(m) < 0 || cplain_add_functions(m) < 0)
        return -1;
#else
    if (PyModule_AddObjectRef(m, "USABLE", Py_False) < 0) return -1;
    if (PyModule_AddStringConstant(m, "UNUSABLE_REASON",
                                   "free-threaded Python: the watcher fast path is off in this version") < 0)
        return -1;
#endif
    return 0;
}

static PyModuleDef_Slot slots[] = {
    {Py_mod_exec, exec_module},
    {Py_mod_multiple_interpreters, Py_MOD_MULTIPLE_INTERPRETERS_NOT_SUPPORTED},
#ifdef Py_GIL_DISABLED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}};

static struct PyModuleDef moddef = {
    PyModuleDef_HEAD_INIT, "cash._cwatch",
    "Watcher signals that a value cash hashed before is provably unchanged.", 0, methods, slots,
    NULL, NULL, NULL};

PyMODINIT_FUNC PyInit__cwatch(void) { return PyModuleDef_Init(&moddef); }
