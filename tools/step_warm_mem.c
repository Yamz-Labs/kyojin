// SPDX-License-Identifier: MIT
// LD_PRELOAD under a torch process (CUDA or ROCm), for tools/step_warm.py: every cudaMalloc / hipMalloc of 1 MiB or more becomes an address range of its own with physical pages
// behind it. The pages can be given back to the card and replaced later under the SAME addresses, so tensors and captured graphs stay valid, and pages that hold the same bytes
// (the weights of two versions) can be one copy in two processes. Which bytes go where is decided in step_warm.py. Every function returns 0 or the error of the runtime.
// Build: cc -O2 -shared -fPIC -o step_warm_mem.so step_warm_mem.c -ldl -lpthread
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef struct { int type, handles; int loc, dev; void* win; unsigned char rest[8]; } Prop;
typedef struct { int loc, dev, flags; } Access;
typedef struct { uintptr_t p; size_t n; void* h; } Block;
static Block* B; static int nB, capB, hip = -1; static size_t gran; 
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static int (*Create)(void**, size_t, const Prop*, unsigned long long), (*Release)(void*), (*Reserve)(uintptr_t*, size_t, size_t, uintptr_t, unsigned long long), (*Unreserve)(uintptr_t, size_t),
    (*Map)(uintptr_t, size_t, size_t, void*, unsigned long long), (*Unmap)(uintptr_t, size_t), (*SetAccess)(uintptr_t, size_t, const Access*, size_t), (*Gran)(size_t*, const Prop*, int),
    (*DtoH)(void*, uintptr_t, size_t, void*), (*HtoD)(uintptr_t, const void*, size_t, void*), (*Sync)(void), (*Export)(void*, void*, int, unsigned long long), (*Import)(void**, void*, int), (*Dev)(int*), (*Current)(void**);
static int (*real_malloc)(void**, size_t), (*real_free)(void*);
static const Prop* prop(void) { static Prop p; memset(&p, 0, sizeof p); p.type = 1; p.handles = !hip; p.loc = 1; int d = 0; if (Dev) Dev(&d); p.dev = d; return &p; }

static void* open_(const char* const* names) { void* h = 0; for (; *names && !h; names++) h = dlopen(*names, RTLD_NOLOAD | RTLD_NOW); return h; }
static void init(int is_hip) {
    static const char* const C[] = {"libcuda.so.1", 0}; static const char* const R[] = {"libcudart.so.12", "libcudart.so.13", 0}; static const char* const H[] = {"libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so", 0};
    void* rt = open_(is_hip ? H : R); void* d = is_hip ? rt : open_(C);
#define F(v, c, h) *(void**)&v = d ? dlsym(d, is_hip ? h : c) : 0
    F(Create, "cuMemCreate", "hipMemCreate"); F(Release, "cuMemRelease", "hipMemRelease"); F(Reserve, "cuMemAddressReserve", "hipMemAddressReserve"); F(Unreserve, "cuMemAddressFree", "hipMemAddressFree");
    F(Map, "cuMemMap", "hipMemMap"); F(Unmap, "cuMemUnmap", "hipMemUnmap"); F(SetAccess, "cuMemSetAccess", "hipMemSetAccess"); F(Gran, "cuMemGetAllocationGranularity", "hipMemGetAllocationGranularity");
    F(DtoH, "cuMemcpyDtoHAsync_v2", "hipMemcpyDtoHAsync"); F(HtoD, "cuMemcpyHtoDAsync_v2", "hipMemcpyHtoDAsync"); F(Sync, "cuCtxSynchronize", "hipDeviceSynchronize"); F(Export, "cuMemExportToShareableHandle", "hipMemExportToShareableHandle"); F(Import, "cuMemImportFromShareableHandle", "hipMemImportFromShareableHandle");
    F(Dev, "cuCtxGetDevice", "hipGetDevice"); if (!is_hip) F(Current, "cuCtxGetCurrent", "");
    if (rt) { *(void**)&real_malloc = dlsym(rt, is_hip ? "hipMalloc" : "cudaMalloc"); *(void**)&real_free = dlsym(rt, is_hip ? "hipFree" : "cudaFree"); }
    hip = is_hip;
}
static int map(Block* b) {
    Access a = {1, prop()->dev, 3}; int e = Map(b->p, b->n, 0, b->h, 0);
    if (e) { Release(b->h); b->h = 0; return e; }
    e = SetAccess(b->p, b->n, &a, 1);
    if (!e && hip) { a.loc = 2; e = SetAccess(b->p, b->n, &a, 1); }              // hipMalloc memory of a large BAR or integrated card is readable by the CPU, and torch reads a scalar through that pointer
    return e;
}
static int back(Block* b) { int e = Create(&b->h, b->n, prop(), 0); if (e) { b->h = 0; return e; } return map(b); }
static int alloc(void** out, size_t n) {
    void* c = 0;
    if (!Create || !n || (Current && (Current(&c) || !c))) return real_malloc(out, n);
    if (!gran && (Gran(&gran, prop(), 0) || !gran)) gran = 2 << 20;
    if (gran < (2 << 20)) gran = 2 << 20;
    if (n < (1 << 20)) return real_malloc(out, n);
    Block b = {0, (n + gran - 1) / gran * gran, 0};
    if (Reserve(&b.p, b.n, 0, 0, 0)) return real_malloc(out, n);
    int e = back(&b);
    if (e) { Unreserve(b.p, b.n); return 2; }                                   // both runtimes: 2 = out of memory, torch then empties its cache and asks again
    pthread_mutex_lock(&mu); if (nB == capB) B = realloc(B, (capB = capB * 2 + 256) * sizeof *B);
    B[nB++] = b; pthread_mutex_unlock(&mu); *out = (void*)b.p; return 0;
}
static int release(void* p) {
    pthread_mutex_lock(&mu);
    for (int i = 0; i < nB; i++) if (B[i].p == (uintptr_t)p) {
        Block b = B[i]; B[i] = B[--nB]; pthread_mutex_unlock(&mu);
        Sync(); if (b.h) { Unmap(b.p, b.n); Release(b.h); } return Unreserve(b.p, b.n);
    }
    pthread_mutex_unlock(&mu); return p ? real_free(p) : 0;
}
int cudaMalloc(void** p, size_t n) { if (hip < 0) init(0); return alloc(p, n); }
int cudaFree(void* p) { if (hip < 0) init(0); return release(p); }
int hipMalloc(void** p, size_t n) { if (hip < 0) init(1); return alloc(p, n); }
int hipFree(void* p) { if (hip < 0) init(1); return release(p); }

static Block* at(uintptr_t p) { for (int i = 0; i < nB; i++) if (B[i].p == p) return B + i; return 0; }
int warm_list(uintptr_t* p, size_t* n, int max) { for (int i = 0; i < nB && i < max; i++) p[i] = B[i].p, n[i] = B[i].n; return nB; }
int warm_sync(void) { return Sync(); }
int warm_save(uintptr_t p, void* host) { return DtoH(host, p, at(p)->n, 0); }
int warm_fill(uintptr_t p, const void* host) { return HtoD(p, host, at(p)->n, 0); }
int warm_drop(uintptr_t p) { Block* b = at(p); if (!b->h) return 0; int e = Unmap(b->p, b->n); Release(b->h); b->h = 0; return e; }
int warm_make(uintptr_t p) { Block* b = at(p); return b->h ? 0 : back(b); }
int warm_export(uintptr_t p, int* fd) { return Export ? Export(fd, at(p)->h, 1, 0) : -1; }
int warm_adopt(uintptr_t p, int fd) {
    Block* b = at(p); int e = Import ? Import(&b->h, hip ? (void*)&fd : (void*)(intptr_t)fd, 1) : -1;
    if (e) { b->h = 0; return e; }
    return map(b);
}
