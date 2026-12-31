// SPDX-License-Identifier: MIT
// Prompt product on stored quantized weights: y [M, N] = gs * x [M, K] @ W [N, K]^T for many rows, one source for nvcc (sm_80+ tensor cores) and hipcc
// (gfx11 WMMA, wave32). The weights never exist as a matrix in memory: a block decodes one part (64 values of k) of its own weight rows, into shared memory
// (tensor cores) or registers (gfx11: every warp its own columns), multiplies it by the same part of its activation rows, and goes on. One library per format (ROWS_FMT, weight_readers.cuh); nothing below knows it.
//
// k is cut in pieces of 8 values (one run of a reader, 16 bytes of fp16); both operands hold the pieces of a part in the order the reader gives them.
#include "rows_tile.cuh"
#include "expert_act.cuh"

namespace {

// GEO: warps along the rows and the columns of a block, tiles of 16 rows and of TN columns per warp (struct Geo). THIN: the block of routed
// experts with few rows each, 32 rows (gfx11: the same one, a tile of 16 rows without rows costs a branch). PR: runs per part
#if defined(USE_ROCM)
#define GEO 1, 8, 4, 2
#define DENSE 1, 8, 8, 2                          // rows of one matrix fill 128 row tiles: every weight is decoded for twice the rows
#define THIN GEO
#define ALONE 1, 16, 4, 1                          // hidden units from one matrix: twice the waves on half the columns each, so half the registers and twice the waves of a
constexpr int PR = 4;                              // SIMD. 5 to 11 % at 768 values a row, 1 to 5 % at 4096; no gain for the two other products of the experts (gfx1151)
#else
// 256 columns on 8 warps that own their multiprocessor: half the reads of x per product of the 128 columns, tiles of 64 x 64 sums a warp, the next part decoded meanwhile
#define GEO 2, 4, 4, 8, 1
#define THIN 1, 4, 2, 4
// The same 128 rows on 64, 128 and 192 columns, for a product that does not fill whole rounds of the multiprocessors with the wide block (Pick)
#define NARROW 4, 2, 2, 4
#define MEDIUM 4, 4, 2, 4
#define WIDE 4, 4, 2, 6
constexpr int PR = 2;
#endif
constexpr int PARTS = 4 / PR, PIECES = PR * CH, STEPS = PIECES / 2;                 // pieces of a row's part, matrix instructions of 16 k per part
static_assert(PIECES == 8, "a row's part fills the shared memory banks");
constexpr int GROUP_M = 16;                        // row tiles launched side by side: they read the same weights

// ---------------------------------------------------------------------------------------------------------------- inner tile: 16 rows of x, TN weight rows
// A staged row fills the banks: its piece c sits at c ^ (r & 7), so the 8 rows of one fragment read come from 8 different bank groups
FR_FN int spot(int row, int c) { return row * PIECES + (c ^ (row & 7)); }

#if defined(USE_ROCM)
struct Copy                                        // global -> shared memory: issue() starts it, land() puts it in place
{
    static constexpr bool DIRECT = false;          // the data waits in registers
    uint4 r;
    FR_FN void issue(uint4*, const uint4* src, bool ok) { r = make_uint4(0, 0, 0, 0); if (ok) r = *src; }
    FR_FN void land(uint4* dst) const { *dst = r; }
};
struct Mma
{
    static constexpr int TN = 16, EL = 8;
    float8v f;
    static FR_FN int row(int e, int lane) { return 2 * e + (lane >> 4); }
    static FR_FN int col(int, int lane) { return lane & 15; }
    FR_FN void zero() { f = float8v{0, 0, 0, 0, 0, 0, 0, 0}; }
    FR_FN void mma(const half16v& a, const half16v& b) { f = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, f); }
};
#else
FR_FN u32 sm(const void* p) { return (u32)__cvta_generic_to_shared(p); }
struct Copy
{
    static constexpr bool DIRECT = true;           // the data lands in shared memory on its own
    FR_FN void issue(uint4* dst, const uint4* src, bool ok)            // 0 bytes: zero fill, no global read
    {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sm(dst)), "l"(src), "r"(ok ? 16 : 0));
    }
    FR_FN void land(uint4*) const {}
};
FR_FN void settle() { asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::); }
struct Mma
{
    static constexpr int TN = 8, EL = 4;
    struct A { u32 r[4]; };
    template <int NT> struct Bs { A t[(NT + 1) / 2]; };
    float f[4];
    static FR_FN int row(int e, int lane) { return (lane >> 2) + 8 * (e >> 1); }
    static FR_FN int col(int e, int lane) { return 2 * (lane & 3) + (e & 1); }
    static FR_FN A ld4(const uint4* p)
    {
        A a;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a.r[0]), "=r"(a.r[1]), "=r"(a.r[2]), "=r"(a.r[3]) : "r"(sm(p)));
        return a;
    }
    static FR_FN A a_frag(const uint4* s, int row0, int ks, int lane) { return ld4(s + spot(row0 + (lane & 15), 2 * ks + (lane >> 4))); }
    template <int NT> static FR_FN void b_frag(Bs<NT>& b, const uint4* s, int col0, int ks, int lane)      // one read: two tiles of 8 columns
    {
        static_assert(NT % 2 == 0, "columns are read 16 at a time");
        FR_ALL
        for (int j = 0; j < NT / 2; j++) b.t[j] = ld4(s + spot(col0 + 16 * j + 8 * (lane >> 4) + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
    }
    FR_FN void zero() { f[0] = f[1] = f[2] = f[3] = 0.f; }
    template <int NT> FR_FN void mma(const A& a, const Bs<NT>& b, int j)
    {
        const u32* w = b.t[j / 2].r + 2 * (j & 1);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(f[0]), "+f"(f[1]), "+f"(f[2]), "+f"(f[3]) : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(w[0]), "r"(w[1]));
    }
};
#endif

// WM x WN warps, each MT x 16 rows by NT x TN columns: 32 sums a lane leave room for the next stored words in 128 registers.
// BUFS = 2: the rows of the next part arrive in a second buffer while this one is used
template <int WM_, int WN_, int MT_, int NT_, int PER_SM_ = (WM_ * WN_ > 8 ? 1 : 2)> struct Geo
{
    static constexpr int PER_SM = PER_SM_;                                                        // blocks the registers of a multiprocessor are cut for
    static constexpr int WM = WM_, WN = WN_, MT = MT_, NT = NT_, BUFS = 2;
    static constexpr int THREADS = WM * WN * 32, WR = MT * 16, WC = NT * Mma::TN, BM = WM * WR, BN = WN * WC;
    static constexpr int WBUFS = Copy::DIRECT && PER_SM == 1 && WM * WN <= 8 ? 2 : 1;             // 2: few warps, alone on their multiprocessor, decode the next part while they multiply (16 warps: 0.87)
    static constexpr int NA = BM * PIECES / THREADS, NQ = (BN * CH + THREADS - 1) / THREADS;      // pieces of x, chunks of the weights each thread brings per part, per window
    static_assert(NA * THREADS == BM * PIECES, "a block stages whole parts");
};

// The activation rows of a block, zero from `valid` on. Rows: neighbours, row r at x + r * ldx. Routed: the rows of the slots map[r], `div` slots to a row
struct Rows
{
    static constexpr bool ROUTED = false;
    const u16* x;
    int ldx, valid;
    FR_FN const uint4* piece(int r, int k) const { return reinterpret_cast<const uint4*>(x + (size_t)(r < valid ? r : 0) * ldx + k); }
};
struct Routed
{
    static constexpr bool ROUTED = true;
    const u16* x;
    int ldx, valid;
    const int* map;
    int div;
    FR_FN const uint4* piece(int r, int k) const { return reinterpret_cast<const uint4*>(x + (size_t)(map[r < valid ? r : 0] / div) * ldx + k); }
};

// The weight rows of a block's columns. Cols: rows bn.. of one matrix. Pair: every warp holds the same hidden units twice, gate in the first half of its
// columns, up in the second, so the activation needs no exchange between warps
struct Cols
{
    Mat W;
    int bn;
    FR_FN void load(Rd& r, int col, int q) const { r.load(W, min(bn + col, W.N - 1), q); }
};
template <class G> struct Pair
{
    Mat W, U;
    int bn;
    FR_FN void load(Rd& r, int col, int q) const
    {
        constexpr int HALF = G::WC / 2;
        const int n = min(bn + col / G::WC * HALF + col % HALF, W.N - 1);
        const Mat m = col % G::WC < HALF ? W : U;
        r.load(m, n, q);
    }
};

#if defined(USE_ROCM)
// The stored words of a warp's columns, WC = NT x 16 of them: lane l has 32 values of k of columns l % 16 + 16 j, the half l / 16 of the window
constexpr int STORED = Rd::K_ALIGN < WIN ? Rd::row_bytes(WIN) : Rd::row_bytes(Rd::K_ALIGN) * WIN / Rd::K_ALIGN, LINE = STORED >= 128 ? 1 : 2;
template <class G, class C> struct Words
{
    static constexpr int AHEAD = LINE, SETS = 1;
    Rd rd[G::NT];
    FR_FN void load(const C& W, int c0, int w, int lane)
    {
        FR_ALL
        for (int j = 0; j < G::NT; j++) W.load(rd[j], c0 + 16 * j + (lane & 15), CH * w + (lane >> 4));
    }
    FR_FN void ready(int) {}
    FR_FN void run(const C& W, int j, int w, int i, int lane, u32* o) const { rd[j].run(W.W, CH * w + (lane >> 4), i, o); }
};

// MXFP4 stored by input (graph/packed_experts.py, by_input): a row of the store is one input of all N outputs, every 8 of them in the order 0 4 1 5 2 6 3 7. 16 lanes read
// 32 inputs of 32 outputs, 2 inputs a lane, and trade until lane n has all the inputs of outputs n and 16 + n, in the words of the store by output. One index bit at a
// time changes places between lane and register: input bit 4 with output bit 3 (whole words), 3 with 2 (nibbles of a byte), 2 with 1 and 1 with 0 (bytes).
struct ByInput { Mat W; int bn; };                                 // rq, rm: bytes from one input to the next, from the scales of 32 inputs to the next ones
template <int X> FR_FN u32 swap8(u32 v)                            // the value of lane l ^ X: a mov that joins the instruction that uses it
{
    return X == 4 ? __builtin_amdgcn_mov_dpp8(v, 0x688fac) : X == 2 ? __builtin_amdgcn_mov_dpp8(v, 0xb3e21a) : __builtin_amdgcn_mov_dpp8(v, 0xde54c1);
}
template <class G> struct Words<G, ByInput>
{
    static constexpr int AHEAD = 1, SETS = 2;                      // the block reads whole lines of it as it is. A second window in registers, asked for before the one in hand is
                                                                   // multiplied: 4 to 8 % of the product (gfx1151); the registers were free up to the next step of their allocation
    static_assert(G::NT == 2, "32 outputs a warp");
    u32 v[8], s[2];
    FR_FN void load(const ByInput& B, int c0, int w, int lane)
    {
        const int n = lane & 15, q = CH * w + (lane >> 4), col = B.bn + c0;
        const uint8_t* const at = B.W.qs + (size_t)(32 * q + 2 * n) * B.W.rq + col / 2;
        const uint4 a = load16(at), b = load16(at + B.W.rq);
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
        const uint8_t* const m = B.W.meta + (size_t)q * B.W.rm + col + ((n & 8) | (n & 3) << 1 | (n >> 2 & 1));
        s[0] = byte_at(m), s[1] = byte_at(m + 16);
    }
    FR_FN void ready(int lane)
    {
        const bool h8 = lane & 8, h4 = lane & 4;
        const u32 half = lane & 2 ? 0x03020706u : 0x05040100u, byte = lane & 1 ? 0x03070105u : 0x06020400u, keep = h4 ? 0xf0f0f0f0u : 0x0f0f0f0fu, by = h4 ? 4 : 28;
        FR_ALL
        for (int i = 0; i < 8; i += 2) {
            const u32 x = h8 ? v[i] : v[i + 1], r = __builtin_amdgcn_permlane16(x, x, 0xfedcba98, 0x76543210, false, false);
            if (h8) v[i] = r; else v[i + 1] = r;
        }
        FR_ALL
        for (int i = 0; i < 8; i++) {
            const u32 r = swap8<4>(v[i]);
            u32 x = (v[i] & keep) | (__builtin_amdgcn_alignbit(r, r, by) & ~keep);
            x = __builtin_amdgcn_perm(swap8<2>(x), x, half);
            v[i] = __builtin_amdgcn_perm(swap8<1>(x), x, byte);
        }
    }
    FR_FN void run(const ByInput& B, int j, int, int i, int, u32* o) const
    {
        const u32 e = v[2 * j + (i >> 1)] >> (4 * (i & 1)), d = v[4 + 2 * j + (i >> 1)] >> (4 * (i & 1));
        fp4_pairs(e & 0x0f0f0f0fu, d & 0x0f0f0f0fu, dup_f16(as_f32((u32)((int)s[j] - B.W.base + 127) << 23)), o);
    }
};

// sum = rows x weight rows of the block, all of K. The rows of x go through shared memory, one window ahead; the weights stay in the registers of the warp that
// multiplies them: through shared memory too, decoded once for 2 or 4 warps, they cost more than they save (gfx1151, MXFP4: + 6 to 14 % on 64 x 2 to 4 rows).
// LINE: windows whose stored words are read together. Two of 32 bytes, not the 128 bytes of a cache line: four are faster on a layer alone (MXFP4, 2048 rows: up - 6 %)
// and slower inside a pass of 28 layers (up + 6 %), gfx1151.
template <class G, class R, class C>
FR_FN void accumulate(Mma (&sum)[G::MT][G::NT], uint4 (*as)[G::BM * PIECES], uint4 (*)[G::BN * PIECES], const C& W, const R& X, int tid)
{
    static_assert(PARTS == 1 && G::WM == 1 && G::NA <= PIECES, "a warp per columns, a thread per row it stages");
    const int lane = tid & 31, c0 = (tid >> 5) * G::WC, nw = W.W.K / WIN, own = lane >> 4;
    const int tiles = PORT_READFIRSTLANE((min(X.valid, G::BM) + 15) / 16);
    FR_ALL
    for (int i = 0; i < G::MT; i++)
        FR_ALL
        for (int j = 0; j < G::NT; j++) sum[i][j].zero();
    const int row = tid * G::NA / PIECES, c = tid * G::NA % PIECES;
    const uint4* const at = X.piece(row, 0);
    Copy cp[G::NA];
    const auto issue = [&](int w) {
        FR_ALL
        for (int q = 0; q < G::NA; q++) cp[q].issue(nullptr, at + Rd::pos(CH * w + (c + q) % CH, (c + q) / CH) / 8, row < X.valid);
    };
    constexpr int AHEAD = Words<G, C>::AHEAD, SETS = Words<G, C>::SETS;      // windows of stored words asked for together, sets of them in registers
    Words<G, C> words[SETS][AHEAD];
    const auto ask = [&](int set, int w) {                             // the words of the windows from w on
        FR_ALL
        for (int u = 0; u < AHEAD; u++) if (w + u < nw) words[set][u].load(W, c0, w + u, lane);
    };
    issue(0);
    ask(0, 0);
    for (int first = 0; first < nw; first += SETS * AHEAD) {
        FR_ALL
        for (int h = 0; h < SETS * AHEAD; h++) {
            const int w = first + h, set = h / AHEAD, u = h % AHEAD;
            if (w >= nw) break;
            uint4* const a = as[w & 1];
            FR_ALL
            for (int q = 0; q < G::NA; q++) cp[q].land(a + spot(row, c + q));
            port_sync_shared();
            if (w + 1 < nw) issue(w + 1);
            if (SETS > 1 && u == 0) ask(set ^ 1, w + AHEAD);           // on their way while this group is multiplied
            words[set][u].ready(lane);
            FR_ALL
            for (int ks = 0; ks < STEPS; ks++) {
                half16v b[G::NT];
                FR_ALL
                for (int j = 0; j < G::NT; j++) {
                    u32 o[4];
                    words[set][u].run(W, j, w, ks, lane, o);
                    trade(o, false, b[j]);
                }
                FR_ALL
                for (int i = 0; i < G::MT; i++) {
                    if (i >= tiles) continue;                          // a scalar branch
                    const int r = i * 16 + (lane & 15);
                    const uint4 v[2] = {a[spot(r, 2 * ks + own)], a[spot(r, 2 * ks + 1 - own)]};
                    const half16v f = *reinterpret_cast<const half16v*>(v);
                    FR_ALL
                    for (int j = 0; j < G::NT; j++) sum[i][j].mma(f, b[j]);
                }
            }
            if (SETS == 1 && u + 1 == AHEAD) ask(0, w + 1);
        }
    }
}
#else
// Fills the shared memory of a part: the rows of x (issue, land) and the decoded weight rows of its columns (words, decode)
template <class G, class R, class C> struct Feed
{
    const C& W;
    const R& X;
    int t;                                                         // t: this thread
    Copy cp[G::NA];
    const uint4* at[R::ROUTED ? G::NA : 1];                            // routed rows: looked up once
    Rd rd[G::NQ];
    FR_FN Feed(const C& W_, const R& X_, int t_) : W(W_), X(X_), t(t_)
    {
        FR_ALL
        for (int q = 0; q < (R::ROUTED ? G::NA : 1); q++) at[q] = R::ROUTED ? X.piece((t + q * G::THREADS) / PIECES, 0) : nullptr;
    }
    // piece c of a row's part = run c / CH of chunk c % CH. A warp brings whole parts of its rows, so their order does not matter to the memory
    FR_FN void issue(uint4* as, int w, int s)
    {
        FR_ALL
        for (int q = 0; q < G::NA; q++) {
            const int it = t + q * G::THREADS, row = it / PIECES, c = it % PIECES;
            const int k = Rd::pos(CH * w + c % CH, s * PR + c / CH);
            cp[q].issue(as + spot(row, c), R::ROUTED ? at[q] + k / 8 : X.piece(row, k), row < X.valid);
        }
    }
    FR_FN void land(uint4* as)
    {
        FR_ALL
        for (int q = 0; q < G::NA; q++) {
            const int it = t + q * G::THREADS;
            cp[q].land(as + spot(it / PIECES, it % PIECES));
        }
        settle();
    }
    FR_FN void words(int w)
    {
        FR_ALL
        for (int q = 0; q < G::NQ; q++) {
            const int it = t + q * G::THREADS;
            W.load(rd[q], min(it / CH, G::BN - 1), CH * w + it % CH);
        }
    }
    FR_FN void decode(uint4* ws, int w, int s) const           // s is a constant of an unrolled loop: the readers index their words with it
    {
        FR_ALL
        for (int q = 0; q < G::NQ; q++) {
            const int it = t + q * G::THREADS, col = it / CH, ch = it % CH;
            FR_ALL
            for (int i = 0; i < PR; i++) {
                u32 o[4];
                rd[q].run(W.W, CH * w + ch, s * PR + i, o);
                if (col < G::BN) ws[spot(col, i * CH + ch)] = make_uint4(o[0], o[1], o[2], o[3]);
            }
        }
    }
};

// sum += the part's rows x the part's weight rows of this warp
// TILES: the row tiles with rows in them, known to the compiler: a branch between two matrix instructions keeps them from being interleaved (9 %). 0: `tiles` of them
template <class G, int TILES>
FR_FN void multiply(Mma (&sum)[G::MT][G::NT], const uint4* a, const uint4* ws, int r0, int c0, int tiles, int lane)
{
    constexpr bool EARLY = Copy::DIRECT;                               // read a fragment while the matrix unit works on the one before; on gfx11 it only costs registers
    constexpr int MT = TILES ? TILES : G::MT;
    Mma::A next;
    if (EARLY) next = Mma::a_frag(a, r0, 0, lane);
    FR_ALL
    for (int ks = 0; ks < STEPS; ks++) {
        Mma::Bs<G::NT> b;
        Mma::b_frag<G::NT>(b, ws, c0, ks, lane);
        FR_ALL
        for (int i = 0; i < MT; i++) {
            const Mma::A f = EARLY ? next : Mma::a_frag(a, r0 + i * 16, ks, lane);
            const int n = ks * MT + i + 1;
            if (EARLY && n < STEPS * MT) next = Mma::a_frag(a, r0 + n % MT * 16, n / MT, lane);
            if (!TILES && i >= tiles) continue;                        // a scalar branch
            FR_ALL
            for (int j = 0; j < G::NT; j++) sum[i][j].mma(f, b, j);
        }
    }
}

// sum = rows x weight rows of the block, all of K
template <class G, class R, class C>
FR_FN void accumulate(Mma (&sum)[G::MT][G::NT], uint4 (*as)[G::BM * PIECES], uint4 (*ws)[G::BN * PIECES], const C& W, const R& X, int tid)
{
    const int lane = tid & 31, warp = tid >> 5, r0 = (warp / G::WN) * G::WR, c0 = (warp % G::WN) * G::WC, nw = W.W.K / WIN;
    const int tiles = PORT_READFIRSTLANE((min(max(X.valid - r0, 0), G::WR) + 15) / 16);
    FR_ALL
    for (int i = 0; i < G::MT; i++)
        FR_ALL
        for (int j = 0; j < G::NT; j++) sum[i][j].zero();
    Feed<G, R, C> feed(W, X, tid);
    feed.words(0);
    feed.issue(as[0], 0, 0);
    if constexpr (G::WBUFS == 2) {
        static_assert(G::MT <= 4, "one body per count of tiles");
        // Part p is multiplied while part p + 1 arrives and is decoded. The warps of a scheduler (warp % 4) take turns: two decode first, two multiply first, so its
        // matrix unit does not wait for the decoder
        const bool ahead = (warp >> 2) & 1;
        const int np = nw * PARTS;
        feed.land(as[0]);
        feed.decode(ws[0], 0, 0);
        const auto prepare = [&](int p) {                              // decodes part p; the words of the next window are on their way during the multiplication that follows
            if (p >= np) return;
            if (p % PARTS == 0) feed.decode(ws[p & 1], p / PARTS, 0);
            else {
                feed.decode(ws[p & 1], p / PARTS, PARTS - 1);
                if (p + 1 < np) feed.words(p / PARTS + 1);
            }
        };
        for (int p = 0; p < np; p++) {
            __syncthreads();
            if (p + 1 < np) feed.issue(as[(p + 1) & 1], (p + 1) / PARTS, (p + 1) % PARTS);
            if (ahead) prepare(p + 1);
            switch (tiles) {
                case 4: multiply<G, 4>(sum, as[p & 1], ws[p & 1], r0, c0, 4, lane); break;
                case 3: multiply<G, 3>(sum, as[p & 1], ws[p & 1], r0, c0, 3, lane); break;
                case 2: multiply<G, 2>(sum, as[p & 1], ws[p & 1], r0, c0, 2, lane); break;
                case 1: multiply<G, 1>(sum, as[p & 1], ws[p & 1], r0, c0, 1, lane); break;
            }
            if (!ahead) prepare(p + 1);
            feed.land(as[(p + 1) & 1]);
        }
        return;
    }
    for (int w = 0; w < nw; w++) {
        FR_ALL
        for (int s = 0; s < PARTS; s++) {
            const bool last = s + 1 == PARTS;
            const int p = w * PARTS + s;
            feed.land(as[p % G::BUFS]);
            feed.decode(ws[0], w, s);
            __syncthreads();
            if (!last || w + 1 < nw) {                                 // on their way while the matrix unit works on this part
                if (last) feed.words(w + 1);
                feed.issue(as[(p + 1) % G::BUFS], last ? w + 1 : w, last ? 0 : s + 1);
            }
            if (Copy::DIRECT && tiles == G::MT) multiply<G, G::MT>(sum, as[p % G::BUFS], ws[0], r0, c0, tiles, lane);
            else multiply<G, 0>(sum, as[p % G::BUFS], ws[0], r0, c0, tiles, lane);
            __syncthreads();
        }
    }
}

#endif

// the staged rows of a block: more than the 48 KB CUDA takes as static arrays
#if defined(USE_ROCM)
#define SHARED(G) __shared__ uint4 as[G::BUFS][G::BM * PIECES]; uint4 (*const ws)[G::BN * PIECES] = nullptr
constexpr int POOL = 0;
template <class F> void room(F*, int) {}
#else
extern __shared__ __attribute__((aligned(16))) uint4 pool[];
#define SHARED(G) \
    auto as = reinterpret_cast<uint4 (*)[G::BM * PIECES]>(pool); \
    auto ws = reinterpret_cast<uint4 (*)[G::BN * PIECES]>(pool + G::BUFS * G::BM * PIECES)
constexpr int POOL = 1;
template <class F> void room(F* kernel, int bytes) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes); }
#endif

// block -> (row tile, column tile): GROUP_M row tiles of one column tile are neighbours in the launch order
template <class G>
FR_FN void place(int M, int& bm, int& bn)
{
    const int gn = gridDim.x, gm = (M + G::BM - 1) / G::BM, b = blockIdx.x + blockIdx.y * gn;
    const int size = GROUP_M * gn, g = b / size, first = g * GROUP_M, eff = min(GROUP_M, gm - first), i = b - g * size;
    bm = (first + i % eff) * G::BM;
    bn = (i / eff) * G::BN;
}

template <class G>
__global__ void __launch_bounds__(G::THREADS, G::PER_SM) prompt_rows_k(const u16* __restrict__ x, const Mat W, const Out y, int M, int ldx, int ldy)
{
    SHARED(G);
    int bm, bn;
    place<G>(M, bm, bn);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = bm + (warp / G::WN) * G::WR, c0 = bn + (warp % G::WN) * G::WC;
    const Rows X = {x + (size_t)bm * ldx, ldx, M - bm};
    Mma sum[G::MT][G::NT];
    accumulate<G>(sum, as, ws, Cols{W, bn}, X, tid);
    FR_ALL
    for (int i = 0; i < G::MT; i++)
        FR_ALL
        for (int j = 0; j < G::NT; j++)
            FR_ALL
            for (int e = 0; e < Mma::EL; e++) {
                const int m = r0 + 16 * i + Mma::row(e, lane), n = c0 + j * Mma::TN + Mma::col(e, lane);
                if (m < M && n < W.N) y.put((size_t)m * ldy + n, sum[i][j].f[e] * W.gs);
            }
}

// ---- routed experts. A tile = up to BM pass rows of ONE expert (graph/grouped_experts.Tiles): expert[b], first[b] = its first pass row, rows[b] (0: unused), and
// order[pass row] = slot. Rows of expert e at at[e], or e * eq bytes into the stack W; scales em bytes per expert, or meta_at bytes behind the codes.
struct Stack
{
    Mat W;
    const long long *at, *up_at;
    const float* fac;
    long long eq, em, uq, um, meta_at;
    FR_FN Mat of(int e, const long long* t, long long q, long long m) const
    {
        Mat w = W;
        w.qs = t ? (const uint8_t*)t[e] : W.qs + e * eq + q;
        w.meta = t ? w.qs + meta_at : W.meta + e * em + m;
        return w;
    }
};
struct Tiles { const int *expert, *first, *rows, *order; const float* wt; int div, ldx, ldy, kind; float beta, lb, limit; };

template <int V> struct Const { static constexpr int value = V; };
enum { PAIRED, SINGLE, OUTPUT, OUTPUT_BY_INPUT };  // gate + up -> hidden, up alone -> hidden, hidden -> the slot's output, from weights stored by output or by input

template <class G, int STORE>
__global__ void __launch_bounds__(G::THREADS, 1) prompt_experts_k(const u16* __restrict__ x, const Stack st, const Tiles t, const Out y)
{
    SHARED(G);
    const int b = blockIdx.y, rows = t.rows[b];
    if (rows <= 0) return;
    constexpr int PASS = STORE == OUTPUT_BY_INPUT ? OUTPUT : STORE;
    constexpr bool GLU = PASS == PAIRED;
    constexpr int NT = GLU ? G::NT / 2 : G::NT, WC = NT * Mma::TN;                     // columns of a warp that leave it
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = (warp / G::WN) * G::WR, bn = blockIdx.x * G::WN * WC, c0 = bn + (warp % G::WN) * WC;
    const int e = t.expert[b];
    const int* const order = t.order + t.first[b];
    const float f = st.W.gs * (st.fac ? st.fac[e] : 1.f);
    Mma sum[G::MT][G::NT];
    const Mat W = st.of(e, st.at, 0, 0);
    const Rows hidden = {x + (size_t)b * G::BM * t.ldx, t.ldx, rows};
#if defined(USE_ROCM)
    if constexpr (STORE == OUTPUT_BY_INPUT) accumulate<G>(sum, as, ws, ByInput{W, bn}, hidden, tid);
    else
#endif
    if constexpr (PASS == OUTPUT) accumulate<G>(sum, as, ws, Cols{W, bn}, hidden, tid);
    else if constexpr (GLU) accumulate<G>(sum, as, ws, Pair<G>{W, st.of(e, st.up_at, st.uq, st.um), bn}, Routed{x, t.ldx, rows, order, t.div}, tid);
    else accumulate<G>(sum, as, ws, Cols{W, bn}, Routed{x, t.ldx, rows, order, t.div}, tid);
    const auto finish = [&](auto kind) {                               // the activation is chosen once per block, not per value
        constexpr int KIND = decltype(kind)::value;
        FR_ALL
        for (int i = 0; i < G::MT; i++)
            FR_ALL
            for (int e = 0; e < Mma::EL; e++) {
                const int m = r0 + 16 * i + Mma::row(e, lane);
                if (m >= rows) continue;
                const int slot = PASS == OUTPUT ? order[m] : b * G::BM + m;                // looked up once for the columns of the row
                const float g = PASS == OUTPUT && t.wt ? f * t.wt[slot] : f;
                FR_ALL
                for (int j = 0; j < NT; j++) {
                    const int n = c0 + j * Mma::TN + Mma::col(e, lane);
                    if (n >= st.W.N) continue;
                    const float v = sum[i][j].f[e] * g;
                    y.put((size_t)slot * t.ldy + n, PASS == OUTPUT ? v : expert_act(KIND, GLU ? v : 0.f, GLU ? sum[i][j + (GLU ? NT : 0)].f[e] * g : v, t.beta, t.lb, t.limit));
                }
            }
    };
    if constexpr (PASS == OUTPUT) finish(Const<DOWN>{});
    else if constexpr (PASS == SINGLE) finish(Const<RELU2>{});
    else if (t.kind == SILU) finish(Const<SILU>{});
    else if (t.kind == GEGLU) finish(Const<GEGLU>{});
    else finish(Const<SITU>{});
}

template <class G> constexpr int shared_bytes() { return POOL * 16 * PIECES * (G::BUFS * G::BM + G::WBUFS * G::BN); }
template <class K, class... A>
int start(K* kernel, dim3 g, int threads, int bytes, PORT_STREAM_T st, A... a)
{
    if (g.y > 65535) return -3;
    kernel<<<g, threads, bytes, st>>>(a...);
    return PORT_LAST_ERROR_OK() ? 0 : -4;
}
template <class G>
int launch(const u16* x, const Mat& W, const Out& y, int M, int ldx, int ldy, PORT_STREAM_T st)
{
    static const bool once = (room(prompt_rows_k<G>, shared_bytes<G>()), true);
    (void)once;
    return start(prompt_rows_k<G>, dim3((W.N + G::BN - 1) / G::BN, (M + G::BM - 1) / G::BM), G::THREADS, shared_bytes<G>(), st, x, W, y, M, ldx, ldy);
}
#if !defined(USE_ROCM)
// A block fills the registers of a multiprocessor: the time is the number of rounds, whole. 0.5 blocks a unit costs what 1.0 does and 1.26 what 2.0
// does (sm_80, 108 units, 128 rows, Q6_K 5120 x 6912 | 13824 | 17408 | 27648: 166 | 174 | 332 | 339 us). So the block whose rounds cost least, among those the shared
// memory of the card holds. COST: one round of 64 | 128 | 192 | 256 columns (sm_86, NVFP4, 128 rows of 5120: 141 | 182 | 235 | 286 us)
struct Pick
{
    int units = 1, shared = 0;
    Pick()
    {
        int d = 0;
        cudaGetDevice(&d);
        cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, d);
        cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, d);
    }
    template <class G> long long cost(long long rows, int cols) const         // rows: tiles of the block's 128 rows
    {
        static constexpr int COST[4] = {100, 129, 166, 203};
        if (shared_bytes<G>() > shared) return 1LL << 62;
        const long long blocks = rows * ((cols + G::BN - 1) / G::BN);
        return (blocks + units - 1) / units * COST[G::BN / 64 - 1];
    }
};
const Pick& pick() { static const Pick p; return p; }
int launch_fit(const u16* x, const Mat& W, const Out& y, int M, int ldx, int ldy, PORT_STREAM_T st)
{
    typedef Geo<NARROW> N;
    typedef Geo<MEDIUM> D;
    typedef Geo<WIDE> L;
    typedef Geo<GEO> X;
    static_assert(N::BM == X::BM && D::BM == X::BM && L::BM == X::BM, "the widths share their rows");
    const Pick& p = pick();
    const int rows = (M + X::BM - 1) / X::BM;
    const long long n = p.cost<N>(rows, W.N), d = p.cost<D>(rows, W.N), l = p.cost<L>(rows, W.N), v = p.cost<X>(rows, W.N);
    return (v < n && v < d && v < l ? launch<X> : n <= d && n <= l ? launch<N> : d <= l ? launch<D> : launch<L>)(x, W, y, M, ldx, ldy, st);
}
#endif
template <class G, int PASS>
int launch_experts(const u16* x, const Stack& s, const Tiles& t, const Out& y, int tiles, PORT_STREAM_T st)
{
    constexpr int BN = PASS == PAIRED ? G::BN / 2 : G::BN;
    static const bool once = (room(prompt_experts_k<G, PASS>, shared_bytes<G>()), true);
    (void)once;
    return start(prompt_experts_k<G, PASS>, dim3((s.W.N + BN - 1) / BN, tiles), G::THREADS, shared_bytes<G>(), st, x, s, t, y);
}
template <class G>
int experts(const u16* x, const Stack& s, const Tiles& t, const Out& y, int tiles, int by_input, PORT_STREAM_T st)
{
#if defined(USE_ROCM)
    if constexpr (ROWS_FMT == MX4)
        if (by_input) return t.kind == DOWN && s.W.N % G::BN == 0 ? launch_experts<G, OUTPUT_BY_INPUT>(x, s, t, y, tiles, st) : -1;
#endif
    if (by_input) return -1;
#if !defined(USE_ROCM)
    // the wide block when the card holds it and has the tiles for it: a pair of columns halves its width
    if constexpr (G::BN == Geo<GEO>::BN) {
        const int n = t.kind < RELU2 ? 2 * s.W.N : s.W.N;
        typedef Geo<MEDIUM> D;
        if (pick().cost<D>(tiles, n) < pick().cost<G>(tiles, n)) return experts<D>(x, s, t, y, tiles, by_input, st);
    }
#endif
#if defined(USE_ROCM)
    typedef Geo<ALONE> S;
    static_assert(S::BM == G::BM && S::BN == G::BN, "the tiles of one table serve both");
#else
    typedef G S;
#endif
    return (t.kind < RELU2 ? launch_experts<G, PAIRED> : t.kind == DOWN ? launch_experts<G, OUTPUT> : launch_experts<S, SINGLE>)(x, s, t, y, tiles, st);
}
bool readable(const void* x, const Mat& W, int ldx)
{
    return W.N > 0 && ldx >= W.K && ldx % 8 == 0 && W.K >= WIN && W.K % WIN == 0 && W.K % Rd::K_ALIGN == 0 && !((uintptr_t)x & 15) && W.rq % Rd::ALIGN == 0 && !((uintptr_t)W.qs % Rd::ALIGN);
}

}  // namespace

extern "C" {
int prompt_rows_window() { return WIN > Rd::K_ALIGN ? WIN : Rd::K_ALIGN; }
int prompt_rows_align() { return Rd::ALIGN; }
// x fp16 [M, ldx] 16-byte aligned, y fp16 (saturated) or fp32 [M, ldy]; the weights as fp4_rows_launch takes them. 0 = launched, < 0 = refused
int prompt_rows_launch(const void* x, const void* qs, const void* meta, float gs, int base, void* y, int y32, int M, int N, int K, int ldx, int ldy, void* stream)
{
    const Mat W = mat_of<ROWS_FMT, Rd>(qs, meta, gs, base, N, K);
    if (M < 1 || ldy < N || !readable(x, W, ldx)) return -1;
#if defined(USE_ROCM)
    return launch<Geo<DENSE>>((const u16*)x, W, Out{y, y32}, M, ldx, ldy, (PORT_STREAM_T)stream);
#else
    return launch_fit((const u16*)x, W, Out{y, y32}, M, ldx, ldy, (PORT_STREAM_T)stream);
#endif
}
// 1: this library multiplies weights stored by input (by_input of prompt_experts_launch: rq, rm from one input, one chunk of 32 inputs, to the next)
int prompt_experts_by_input()
{
#if defined(USE_ROCM)
    return ROWS_FMT == MX4;
#else
    return 0;
#endif
}
// pass rows per tile of the routed product
int prompt_experts_tile(int thin) { return thin ? Geo<THIN>::BM : Geo<GEO>::BM; }
// One product of the routed experts, `tiles` tiles as Tiles says. kind 0..2: x fp16 [rows, ldx] of the slots (slot / div) -> y [tiles * BM, ldy] = act(gate, up), up rows
// at up_at[e] or uq / um bytes behind the gate rows; 3: relu2(up); 4: x [tiles * BM, ldx] in pass order -> y [slots, ldy] = the product, times wt [slots] when given.
// at null: experts eq / em bytes apart from qs / meta; fac fp32 [E] or null; base as fp4_rows_launch. 0 = launched, < 0 = refused
int prompt_experts_launch(int kind, const void* x, const void* expert, const void* first, const void* rows, const void* order, const void* at, const void* up_at, const void* qs,
                          const void* meta, const void* fac, int base, const void* wt, void* y, int y32, int tiles, int N, int K, int ldx, int ldy, int div, long long rq, long long rm,
                          long long eq, long long em, long long uq, long long um, long long meta_at, float gs, float beta, float lb, float limit, int thin, int by_input, void* stream)
{
    const Stack st = {{(const uint8_t*)qs, (const uint8_t*)meta, gs, base, N, K, (int)rq, (int)rm}, (const long long*)at, (const long long*)up_at, (const float*)fac, eq, em, uq, um, meta_at};
    const Tiles t = {(const int*)expert, (const int*)first, (const int*)rows, (const int*)order, (const float*)wt, div, ldx, ldy, kind, beta, lb, limit};
    const bool glu = kind < RELU2;
    if (kind < 0 || kind > DOWN || tiles < 1 || ldy < N || div < 1 || (!at && !qs) || (glu && !at != !up_at) || eq % Rd::ALIGN || uq % Rd::ALIGN || !readable(x, st.W, ldx)) return -1;
    return (thin ? experts<Geo<THIN>> : experts<Geo<GEO>>)((const u16*)x, st, t, Out{y, y32}, tiles, by_input, (PORT_STREAM_T)stream);
}
}
