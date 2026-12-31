/* Routed experts kept in pinned host memory, computed on the CPU (decode / verify rows): the GPU copies the rows, their expert ids and
 * gate weights into pinned buffers, a host node (cuLaunchHostFunc: capturable in a CUDA graph) runs moe_host_run on them, the GPU copies
 * the result back and adds it to the device experts' part. The host experts' bytes are read where they live (CPU memory, tens of GB/s)
 * instead of crossing the PCIe link per token. GGUF K-quant rows (Q4_K / Q5_K / Q6_K, the ggml block layouts), fp32 math, SwiGLU with
 * the optional clamp of the device kernels. Built once with the host C compiler (moe_host_cpu.py). */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define QK 256

typedef struct {
    int32_t R, topk, H, I, E, nthreads;
    float clamp;
    int32_t fmt_g, fmt_u, fmt_d;               /* 0 q4_k, 1 q5_k, 2 q6_k (KQ_FMT_ID) */
    int64_t exb_g, exb_u, exb_d;               /* bytes per expert of each matrix */
    int64_t row_g, row_u, row_d;               /* bytes per row */
    const float *x;                            /* [R, H] */
    const int64_t *sel;                        /* [R, topk] */
    const float *w;                            /* [R, topk] */
    float *y;                                  /* [R, H] out */
    float *h;                                  /* scratch [R * topk, I] */
    const int32_t *slot;                       /* [E]: host slot of the expert, -1 = on the device */
    const uint8_t *g, *u, *d;                  /* host slabs [n_host, exb] */
} moe_host_ctx;

static inline float h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; f = s | (e << 23) | (m << 13); }
    } else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 127 - 15) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}

static inline void scale_min_k4(int j, const uint8_t *q, int *sc, int *mn) {
    if (j < 4) { *sc = q[j] & 63; *mn = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static void deq_q4_k(const uint8_t *b, float *y) {
    const float d = h2f(b[0] | (b[1] << 8)), dmin = h2f(b[2] | (b[3] << 8));
    const uint8_t *sc = b + 4, *q = b + 16;
    for (int j = 0, is = 0; j < QK; j += 64, is += 2, q += 32) {
        int s1, m1, s2, m2; scale_min_k4(is, sc, &s1, &m1); scale_min_k4(is + 1, sc, &s2, &m2);
        const float d1 = d * s1, o1 = dmin * m1, d2 = d * s2, o2 = dmin * m2;
        for (int l = 0; l < 32; l++) y[j + l] = d1 * (q[l] & 0xF) - o1;
        for (int l = 0; l < 32; l++) y[j + 32 + l] = d2 * (q[l] >> 4) - o2;
    }
}

static void deq_q5_k(const uint8_t *b, float *y) {
    const float d = h2f(b[0] | (b[1] << 8)), dmin = h2f(b[2] | (b[3] << 8));
    const uint8_t *sc = b + 4, *qh = b + 16, *ql = b + 48;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0, is = 0; j < QK; j += 64, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
        int s1, m1, s2, m2; scale_min_k4(is, sc, &s1, &m1); scale_min_k4(is + 1, sc, &s2, &m2);
        const float d1 = d * s1, o1 = dmin * m1, d2 = d * s2, o2 = dmin * m2;
        for (int l = 0; l < 32; l++) y[j + l] = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - o1;
        for (int l = 0; l < 32; l++) y[j + 32 + l] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - o2;
    }
}

static void deq_q6_k(const uint8_t *b, float *y) {
    /* ggml layout; each 16-value run shares one scale, so the inner loops are plain byte ops the compiler vectorises */
    const uint8_t *ql = b, *qh = b + 128;
    const int8_t *sc = (const int8_t *)(b + 192);
    const float d = h2f(b[208] | (b[209] << 8));
    for (int n = 0; n < QK; n += 128, ql += 64, qh += 32, sc += 8) {
        for (int is = 0; is < 2; is++) {
            const float d1 = d * sc[is], d2 = d * sc[is + 2], d3 = d * sc[is + 4], d4 = d * sc[is + 6];
            const uint8_t *L = ql + 16 * is, *Hh = qh + 16 * is;
            float *Y = y + n + 16 * is;
            for (int l = 0; l < 16; l++) {
                const int h = Hh[l];
                Y[l]      = d1 * (float)((int)((L[l] & 0xF) | ((h & 3) << 4)) - 32);
                Y[l + 32] = d2 * (float)((int)((L[l + 32] & 0xF) | (((h >> 2) & 3) << 4)) - 32);
                Y[l + 64] = d3 * (float)((int)((L[l] >> 4) | (((h >> 4) & 3) << 4)) - 32);
                Y[l + 96] = d4 * (float)((int)((L[l + 32] >> 4) | (((h >> 6) & 3) << 4)) - 32);
            }
        }
    }
}

static const int BLOCK_BYTES[3] = {144, 176, 210};

/* dot of one K-quant row (K values) with x */
static float row_dot(int fmt, const uint8_t *row, const float *x, int K) {
    float t[QK], acc = 0.f;
    const int bb = BLOCK_BYTES[fmt];
    for (int k = 0; k < K; k += QK, row += bb) {
        if (fmt == 0) deq_q4_k(row, t); else if (fmt == 1) deq_q5_k(row, t); else deq_q6_k(row, t);
        float s = 0.f;
        for (int l = 0; l < QK; l++) s += t[l] * x[k + l];
        acc += s;
    }
    return acc;
}

/* dequantised row values (tests: the CPU side of the format check) */
void moe_host_dequant_row(int fmt, const uint8_t *row, float *out, int K) {
    const int bb = BLOCK_BYTES[fmt];
    for (int k = 0; k < K; k += QK, row += bb) {
        if (fmt == 0) deq_q4_k(row, out + k); else if (fmt == 1) deq_q5_k(row, out + k); else deq_q6_k(row, out + k);
    }
}

void moe_host_run(void *arg) {
    const moe_host_ctx *c = (const moe_host_ctx *)arg;
    const int R = c->R, topk = c->topk, H = c->H, I = c->I;
    int pr[16 * 32], pe[16 * 32], np = 0;                      /* host (row, slot) pairs, at most R 16 x topk 32 */
    float pw[16 * 32];
    for (int r = 0; r < R; r++)
        for (int k = 0; k < topk; k++) {
            const int64_t e = c->sel[r * topk + k];
            if (e < 0 || e >= c->E || c->slot[e] < 0 || np >= 16 * 32) continue;
            pr[np] = r; pe[np] = c->slot[e]; pw[np] = c->w[r * topk + k]; np++;
        }
    memset(c->y, 0, sizeof(float) * (size_t)R * H);
    if (!np) return;
    const float lim = c->clamp;
#pragma omp parallel num_threads(c->nthreads)
    {
#pragma omp for schedule(static)
        for (int64_t t = 0; t < (int64_t)np * I; t++) {
            const int p = (int)(t / I), i = (int)(t % I);
            const float *x = c->x + (size_t)pr[p] * H;
            float g = row_dot(c->fmt_g, c->g + pe[p] * c->exb_g + (int64_t)i * c->row_g, x, H);
            float u = row_dot(c->fmt_u, c->u + pe[p] * c->exb_u + (int64_t)i * c->row_u, x, H);
            if (lim > 0.f) { g = g < lim ? g : lim; u = u < -lim ? -lim : (u > lim ? lim : u); }
            c->h[(size_t)p * I + i] = g / (1.f + expf(-g)) * u;
        }
#pragma omp for schedule(static)
        for (int o = 0; o < H; o++)
            for (int p = 0; p < np; p++)
                c->y[(size_t)pr[p] * H + o] += pw[p] * row_dot(c->fmt_d, c->d + pe[p] * c->exb_d + (int64_t)o * c->row_d, c->h + (size_t)p * I, I);
    }
}
