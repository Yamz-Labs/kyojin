/* rowtable_io.c: GIL-free parallel row reads for kyojin_core.weights.gguf_torch.RowTable (one pread per distinct row into a flat buffer).
   Ported from Kyojin V1 exllamav3/loader/engram_io.c. Build: gcc -O2 -shared -fPIC -pthread rowtable_io.c -o librowtable_io.so */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <unistd.h>
#include <errno.h>

typedef struct {
    int fd; int64_t base; const int64_t *rows; int64_t lo, hi, rb; uint8_t *out; int err;
} job_t;

/* out == NULL: the bytes are thrown away, the pages stay in the page cache (rowtable_touch); TOUCH = largest such read, on the stack of a reader */
#define TOUCH 131072
static void *work(void *p) {
    job_t *j = (job_t *)p;
    int64_t rb = j->rb;
    int64_t k = j->lo;
    uint8_t scratch[TOUCH];
    while (k < j->hi) {
        int64_t r0 = j->rows[k];
        int64_t run = 1, most = j->out ? j->hi - k : TOUCH / rb;
        while (k + run < j->hi && run < most && j->rows[k + run] == r0 + run) run++;
        int64_t pos = j->base + r0 * rb;
        int64_t want = run * rb;
        uint8_t *dst = j->out ? j->out + k * rb : scratch;
        int64_t got = 0;
        while (got < want) {
            ssize_t n = pread(j->fd, dst + got, (size_t)(want - got), (off_t)(pos + got));
            if (n <= 0) { j->err = n < 0 ? errno : -1; return NULL; }
            got += n;
        }
        k += run;
    }
    return NULL;
}

/* Persistent worker pool: threads are created once (lazily, up to the largest nthreads asked) and wait on a condvar, so a small read costs a wake-up
   instead of pthread_create/join per call. A call is cut in pieces of at most PIECE rows (BIG_PIECE for a call of more than BIG_CALL rows), at most
   nthreads of them read at a time (the caller reads too; nt = 1 runs inline, zero thread traffic). The newest call is served first: a read the device
   waits for, made while a read-ahead of 200K rows is under way, gets the threads as they finish their piece instead of after the whole read-ahead.
   The calls of a thread that only reads ahead (rowtable_ahead) come after all others, new or not: 70K rows a pass waited for took 2.8 s, not 0.5,
   behind the read-aheads asked for after them.
   A prefill-sized call takes short pieces so that wait is short. rowtable_touch (out == NULL) keeps PIECE: it reads neighbouring pages in order, where
   a shorter piece only makes smaller preads. */
#define PIECE 32
#define BIG_PIECE 8
#define BIG_CALL 512
typedef struct call_s {
    job_t all; int64_t step, next; int helpers, max_helpers, open; pthread_cond_t cv; struct call_s *link;
} call_t;

static pthread_mutex_t G = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t WQ = PTHREAD_COND_INITIALIZER;
static call_t *active = NULL;
static int nworkers = 0;
static __thread int ahead = 0;

/* the calling thread's reads are read-aheads from here on (on = 0: no longer) */
void rowtable_ahead(int on) { ahead = on; }

static int claim(call_t *c, job_t *j) {                         /* G held: the next piece of c */
    if (c->next >= c->all.hi || c->all.err) return 0;
    *j = c->all;
    j->lo = c->next;
    j->hi = c->next = c->next + c->step < c->all.hi ? c->next + c->step : c->all.hi;
    c->open++;
    return 1;
}

static void finish(call_t *c, const job_t *j) {                 /* G held */
    if (j->err && !c->all.err) c->all.err = j->err;
    if (--c->open == 0 && (c->next >= c->all.hi || c->all.err)) pthread_cond_signal(&c->cv);
}

static void *worker(void *arg) {
    (void)arg;
    pthread_mutex_lock(&G);
    for (;;) {
        job_t j;
        call_t *c = active;
        while (c && (c->helpers >= c->max_helpers || !claim(c, &j))) c = c->link;
        if (!c) { pthread_cond_wait(&WQ, &G); continue; }
        c->helpers++;
        pthread_mutex_unlock(&G);
        work(&j);
        pthread_mutex_lock(&G);
        c->helpers--;
        finish(c, &j);
    }
    return NULL;
}

/* rows a worker takes at a time from a call of n rows read by nthreads >= 1 threads */
int64_t rowtable_piece(int64_t n, int nthreads, int touch) {
    int64_t step = (n + nthreads - 1) / nthreads, most = n > BIG_CALL && !touch ? BIG_PIECE : PIECE;
    return step < most ? step : most;
}

/* rows: distinct row ids [n] (any order); out [n, rb]; returns 0 or an errno / -1 (short read) */
int rowtable_read(int fd, int64_t base, const int64_t *rows, int64_t n, int64_t rb, uint8_t *out, int nthreads) {
    if (n <= 0) return 0;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 256) nthreads = 256;
    if (nthreads > n) nthreads = (int)n;
    job_t j = {fd, base, rows, 0, n, rb, out, 0};
    if (nthreads == 1) {
        work(&j);
        return j.err;
    }
    call_t c = {j, rowtable_piece(n, nthreads, out == NULL), 0, 0, nthreads - 1, 0, PTHREAD_COND_INITIALIZER, NULL};
    pthread_mutex_lock(&G);
    while (nworkers < nthreads - 1) {                           /* the caller is the last reader */
        pthread_t th;
        if (pthread_create(&th, NULL, worker, NULL) != 0) break;
        pthread_detach(th);
        nworkers++;
    }
    call_t **at = &active;
    while (ahead && *at) at = &(*at)->link;
    c.link = *at; *at = &c;
    pthread_cond_broadcast(&WQ);
    while (claim(&c, &j)) {
        pthread_mutex_unlock(&G);
        work(&j);
        pthread_mutex_lock(&G);
        finish(&c, &j);
    }
    while (c.open) pthread_cond_wait(&c.cv, &G);
    for (call_t **pp = &active; *pp; pp = &(*pp)->link) if (*pp == &c) { *pp = c.link; break; }
    int err = c.all.err;
    pthread_mutex_unlock(&G);
    pthread_cond_destroy(&c.cv);
    return err;
}

/* bring the pages `pages` [n] (page numbers of the file, pg bytes each, ascending) in the page cache, asked for together; a file that ends inside the
   last page is no error. fd: without F_NOCACHE. Returns 0 or an errno */
int rowtable_touch(int fd, const int64_t *pages, int64_t n, int64_t pg, int nthreads) {
    if (pg <= 0 || pg > TOUCH) return EINVAL;
    int rc = rowtable_read(fd, 0, pages, n, pg, NULL, nthreads);
    return rc == -1 ? 0 : rc;
}

/* the few rows of a decode step, on the calling thread, same bytes as rowtable_read. rowtable_step_first never waits for the drive: every row the page cache
   holds is copied (RWF_NOWAIT) and the page of every other row is asked for (WILLNEED), so the drive sees all of them at once; -> how many are missing, their
   indices in miss [n]. The caller may work before rowtable_step_rest reads those as they arrive (0, or an errno / -1). A negative first: -2 no such read on this
   system or file system, nothing to keep of `out`; else -1000 - errno. */
#include <fcntl.h>
#include <sys/uio.h>
int64_t rowtable_step_first(int fd, int64_t base, const int64_t *rows, int64_t n, int64_t rb, uint8_t *out, int64_t *miss) {
#if defined(__linux__) && defined(RWF_NOWAIT)
    int64_t nm = 0;
    for (int64_t k = 0; k < n; k++) {
        struct iovec io = {out + k * rb, (size_t)rb};
        off_t pos = (off_t)(base + rows[k] * rb);
        ssize_t r = preadv2(fd, &io, 1, pos, RWF_NOWAIT);
        if (r == rb) continue;
        if (r < 0 && errno != EAGAIN && errno != EINTR) return errno == EOPNOTSUPP || errno == ENOSYS || errno == EINVAL ? -2 : -1000 - errno;
        posix_fadvise(fd, pos, (off_t)rb, POSIX_FADV_WILLNEED);
        miss[nm++] = k;
    }
    return nm;
#else
    (void)fd; (void)base; (void)rows; (void)n; (void)rb; (void)out; (void)miss;
    return -2;
#endif
}

int rowtable_step_rest(int fd, int64_t base, const int64_t *rows, int64_t nm, int64_t rb, uint8_t *out, const int64_t *miss) {
    for (int64_t i = 0; i < nm; i++) {
        job_t j = {fd, base, rows, miss[i], miss[i] + 1, rb, out, 0};
        work(&j);
        if (j.err) return j.err;
    }
    return 0;
}

/* bulk_read: weight loading. n byte ranges of ONE fd -> out + dst[i], read by `nthreads` threads with no GIL (a worker takes the next range off a shared
   counter, so many small ranges and a few large ones balance). nocache != 0: the fd has F_NOCACHE, whose direct path needs a page-aligned offset, length and
   buffer: each worker reads the aligned superset into its own aligned scratch and copies the wanted bytes out (the page cache never holds the weights). Returns
   0 or an errno / -1 (short read). */
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#define BULK_PG 16384

typedef struct {
    int fd, nocache, err;
    int64_t n, next, scratch;
    const int64_t *offs, *lens, *dst;
    uint8_t *out;
} bulk_t;

static int bulk_one(bulk_t *b, int64_t i, uint8_t *sc) {
    int64_t off = b->offs[i], len = b->lens[i];
    uint8_t *dst = b->out + b->dst[i];
    if (len <= 0) return 0;
    if (!b->nocache) {
        int64_t got = 0;
        while (got < len) {
            ssize_t r = pread(b->fd, dst + got, (size_t)(len - got), (off_t)(off + got));
            if (r <= 0) return r < 0 ? errno : -1;
            got += r;
        }
        return 0;
    }
    int64_t lo = off - off % BULK_PG, hi = (off + len + BULK_PG - 1) / BULK_PG * BULK_PG, pos = lo, done = 0;
    while (pos < hi && done < len) {
        int64_t want = hi - pos < b->scratch ? hi - pos : b->scratch, got = 0;
        while (got < want) {
            ssize_t r = pread(b->fd, sc + got, (size_t)(want - got), (off_t)(pos + got));
            if (r < 0) return errno;
            if (r == 0) break;
            got += r;
        }
        int64_t c0 = pos > off ? pos : off, c1 = pos + got < off + len ? pos + got : off + len;
        if (c1 > c0) { memcpy(dst + done, sc + (c0 - pos), (size_t)(c1 - c0)); done += c1 - c0; }
        if (got < want) break;
        pos += want;
    }
    return done < len ? -1 : 0;
}

static void *bulk_work(void *p) {
    bulk_t *b = (bulk_t *)p;
    void *raw = NULL;
    uint8_t *sc = NULL;
    if (b->nocache) {
        if (posix_memalign(&raw, BULK_PG, (size_t)b->scratch) != 0) { __atomic_store_n(&b->err, ENOMEM, __ATOMIC_RELAXED); return NULL; }
        sc = (uint8_t *)raw;
    }
    for (;;) {
        if (__atomic_load_n(&b->err, __ATOMIC_RELAXED)) break;
        int64_t i = __atomic_fetch_add(&b->next, 1, __ATOMIC_RELAXED);
        if (i >= b->n) break;
        int e = bulk_one(b, i, sc);
        if (e) { __atomic_store_n(&b->err, e, __ATOMIC_RELAXED); break; }
    }
    free(raw);
    return NULL;
}

int bulk_read(int fd, int nocache, int64_t n, const int64_t *offs, const int64_t *lens, const int64_t *dst, uint8_t *out, int nthreads, int64_t scratch) {
    if (n <= 0) return 0;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 128) nthreads = 128;
    if (nthreads > n) nthreads = (int)n;
    if (scratch < BULK_PG) scratch = BULK_PG;
    scratch = scratch / BULK_PG * BULK_PG;
    bulk_t b = {fd, nocache, 0, n, 0, scratch, offs, lens, dst, out};
    pthread_t th[128];
    int started = 0;
    for (int t = 1; t < nthreads; t++)
        if (pthread_create(&th[started], NULL, bulk_work, &b) == 0) started++;
    bulk_work(&b);
    for (int t = 0; t < started; t++) pthread_join(th[t], NULL);
    return b.err;
}

/* Row-cache index of rowtable._TableRowCache: exact LRU in O(1) a row. Chained hash (row id -> slot) plus a doubly linked list over the slots, all in
   caller-owned arrays (keys 8, prev 4, next 4, chain 4 bytes a slot; 4 bytes a bucket, mask + 1 = a power of two < 2 x cap): at most 28 bytes a row.
   st = {most recent slot, least recent slot, slots used}; -1 = none. The caller serialises the calls and copies the row bytes itself. */
typedef struct {
    int64_t *st, *keys;
    int32_t *prev, *next, *chain, *bucket;
} rc_t;

static inline int64_t rc_hash(int64_t key, int64_t mask) { return (int64_t)(((uint64_t)key * 0x9E3779B97F4A7C15ULL) >> 32) & mask; }

static inline int32_t rc_find(const rc_t *c, int64_t key, int64_t mask) {
    int32_t s = c->bucket[rc_hash(key, mask)];
    while (s >= 0 && c->keys[s] != key) s = c->chain[s];
    return s;
}

static inline void rc_unlink(rc_t *c, int32_t s) {
    int32_t p = c->prev[s], n = c->next[s];
    if (p >= 0) c->next[p] = n; else c->st[0] = n;
    if (n >= 0) c->prev[n] = p; else c->st[1] = p;
}

static inline void rc_front(rc_t *c, int32_t s) {
    int32_t head = (int32_t)c->st[0];
    c->prev[s] = -1;
    c->next[s] = head;
    if (head >= 0) c->prev[head] = s; else c->st[1] = s;
    c->st[0] = s;
}

/* out[i] = the slot of rows[i] (made most recent) or -1 */
void rowcache_get(int64_t *st, int64_t *keys, int32_t *prev, int32_t *next, int32_t *chain, int32_t *bucket, int64_t mask,
                  const int64_t *rows, int64_t n, int32_t *out) {
    rc_t c = {st, keys, prev, next, chain, bucket};
    for (int64_t i = 0; i < n; i++) {
        int32_t s = rc_find(&c, rows[i], mask);
        out[i] = s;
        if (s >= 0 && s != (int32_t)st[0]) { rc_unlink(&c, s); rc_front(&c, s); }
    }
}

/* out[i] = the slot rows[i] now owns (a free one, else the least recent row's), or -1: already cached (left as it is). n <= cap: no slot twice. */
void rowcache_put(int64_t *st, int64_t *keys, int32_t *prev, int32_t *next, int32_t *chain, int32_t *bucket, int64_t mask, int64_t cap,
                  const int64_t *rows, int64_t n, int32_t *out) {
    rc_t c = {st, keys, prev, next, chain, bucket};
    for (int64_t i = 0; i < n; i++) {
        int64_t key = rows[i];
        if (rc_find(&c, key, mask) >= 0) { out[i] = -1; continue; }
        int32_t s;
        if (st[2] < cap) {
            s = (int32_t)st[2]++;
        } else {
            s = (int32_t)st[1];
            int32_t *at = &bucket[rc_hash(keys[s], mask)];
            while (*at != s) at = &chain[*at];
            *at = chain[s];
            rc_unlink(&c, s);
        }
        int32_t *b = &bucket[rc_hash(key, mask)];
        keys[s] = key;
        chain[s] = *b;
        *b = s;
        rc_front(&c, s);
        out[i] = s;
    }
}
