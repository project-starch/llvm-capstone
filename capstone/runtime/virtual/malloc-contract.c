#define _GNU_SOURCE
#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#ifdef __CAPSTONE_PURECAP__
#include "vm.h"
#include <heap_sublet.h>
#include <capstone/capability.h>
#endif
static void *volatile saved;
/* Keeps the denial cases' size class populated, so that freeing the probed object never
 * empties its group and nothing above the object (group, outer slot, mapping) is released:
 * the probe then reads the OBJECT's lifetime and nothing else's. The anchor and the probe
 * are the first two allocations of their class in this process, so mallocng places them in
 * the class's first group (four slots of 112 bytes for 100-byte requests); the witness
 * below is the distance between them, which a changed policy would break. */
static void *volatile anchored;
__attribute__((noinline)) static void fault_store(volatile char *p)
{
#ifdef __CAPSTONE_PURECAP__
    __asm__ volatile(".global cap_malloc_fault_store\ncap_malloc_fault_store:\nsb zero, 0(%0)"
                     : : "r"(p) : "memory");
#else
    *p = 0;
#endif
}
/* An allocation whose result is only tested against NULL may be assumed to succeed when malloc and
 * realloc are treated as builtins (upstream LLVM semantics, not a fork defect), so `!realloc(p, huge)`
 * can fold to false and the failure path is never observed. Every check that expects an allocation
 * to FAIL passes the result through this barrier, so the contract means the same with or without
 * -fno-builtin. Found 2026-10-20: the v6 kit's SDK lacked -fno-builtin and this check read a
 * folded false (MALLOC_FAIL:failed VM growth preserves original) while the runtime set ENOMEM. */
static void *kept(void *q)
{ __asm__ volatile("" : "+r"(q) : : "memory"); return q; }
static void require(int ok, const char *what)
{
    if (ok) return;
    fprintf(stderr, "MALLOC_FAIL:%s\n", what);
    fflush(stderr);
    exit(1);
}
static void anchored_with(const void *p)
{
    const char *a = anchored, *q = p;
    require(a && q && (a < q ? q - a : a - q) < 4096, "anchor and probe share a group");
}
/* A denial probe that returned. On the qualified heap that is a failure. A bounds-only heap
 * (sdk.json heap_lifetimes false) cannot deny a stale object, so run-malloc.py passes
 * may-survive there and expects this marker from exactly the cases it pre-registers. */
static int survived(const char *mode, int may_survive)
{
    if (may_survive) { printf("MALLOC_SURVIVED:%s\n", mode); fflush(stdout); return 0; }
    require(0, "denial survived"); return 1;
}
static void basic(void)
{
    char *p = calloc(23, 7);
    require(p != NULL, "calloc");
    for (unsigned i = 0; i < 161; ++i) require(!p[i], "calloc zero");
    errno = EDOM; free(p); require(errno == EDOM, "free preserves errno");
    /* calloc of a slot that was dirtied and freed: its zero check must not take the slot for untouched
     * memory. The anchor keeps the 200-byte class's group alive, so the rounds cycle through its slots;
     * kept() makes the compiler materialise the fill before the free and read the calloc block back. */
    char *reuse_anchor = malloc(200); require(reuse_anchor != NULL, "calloc reuse anchor");
    for (unsigned round = 0; round < 512; ++round) {
        char *q = malloc(200); require(q != NULL, "calloc reuse dirty block");
        memset(q, 0x5a, 200); free(kept(q));
        q = kept(calloc(4, 50)); require(q != NULL, "calloc reuse");
        for (unsigned i = 0; i < 200; ++i) require(!q[i], "calloc reuse zero");
        free(q);
    }
    free(reuse_anchor);
    void *aligned = NULL;
    require(!posix_memalign(&aligned, 4096, 5001), "aligned allocation");
    require(!((uintptr_t)aligned & 4095), "alignment"); free(aligned);
    p = malloc(100); require(p != NULL, "in-place original"); memset(p, 42, 100);
    uintptr_t old = (uintptr_t)p;
    p = realloc(p, 101);
    require(p && (uintptr_t)p == old && p[99] == 42, "musl in-place growth");
    errno = 0;
    require(!kept(realloc(p, SIZE_MAX)) && errno == ENOMEM && p[99] == 42,
            "failed realloc preserves original");
    free(p);
    p = malloc(200000); require(p != NULL, "large original"); p[199999] = 33;
#ifdef __CAPSTONE_PURECAP__
    errno = 0;
    require(!kept(realloc(p, CV_MAX_REGION_BYTES + 1)) && errno == ENOMEM && p[199999] == 33,
            "failed VM growth preserves original");
#endif
    p = realloc(p, 200016); require(p && p[199999] == 33, "large realloc");
    p = realloc(p, 400000); require(p && p[199999] == 33, "mremap growth");
    p = realloc(p, 200000); require(p && p[199999] == 33, "mremap shrink");
    free(p);
    p = malloc(200003); require(p != NULL, "precise bounds"); saved = p;
    ((char *)saved)[200002] = 91;
    require(((char *)saved)[200002] == 91, "last requested byte survives reload");
    free(p);
    puts("MALLOC_BASIC_OK");
}
static void tagged(void)
{
    char *value = malloc(32); require(value != NULL, "value"); value[0] = 71;
    char **container = calloc(1, 64); require(container != NULL, "container");
    container[0] = value;
    uintptr_t old = (uintptr_t)container;
    container = realloc(container, 65536);
    require(container != NULL, "realloc container");
#ifdef __CAPSTONE_PURECAP__
    /* The qualified mallocng size classes force this move. The native
     * reference libc may legally grow the allocation in place. */
    require((uintptr_t)container != old, "moving realloc trigger");
#else
    (void)old;
#endif
    require(container[0][0] == 71, "moving realloc preserves capability");
    free(container[0]); free(container);
#ifndef CAPSTONE_RUNTIME_TRAP /* a module VM grant (linear tag transfer): not on the trap route */
#line 119
#ifdef __CAPSTONE_PURECAP__
    sublet_cap owner;
    require(!cap_vm_acquire(&owner, 4096, 4096, PROT_READ | PROT_WRITE,
                            7, CAP_VM_MAPPING), "linear VM grant");
    unsigned long base = sublet_base(&owner);
    container = calloc(1, 64); require(container != NULL, "linear container");
    sublet_move(&owner, (sublet_cap *)container);
    container = realloc(container, 65536); require(container != NULL, "linear container move");
    require(sublet_base((sublet_cap *)container) == base, "linear tag transfer");
    require(!__capstone_vm_unmap(base, 4096), "linear VM grant release");
    free(container);
#endif
#line 130
#endif
    puts("MALLOC_TAG_COPY_OK");
}
static void population(void)
{
    /* vp2 caps the flat lifetime table at 65536 records (a 16-bit node index), which 70000
     * exceeds by construction. Parameterised so the same source runs at 70000 under QEMU and at
     * 60000 on silicon; the default is unchanged. The count used is printed and recorded. */
    unsigned long COUNT = 70000UL;
    {
        const char *e = getenv("CAPSTONE_MALLOC_COUNT");
        if (e && *e) { char *end = 0; unsigned long n = strtoul(e, &end, 10);
                       if (end && !*end && n) COUNT = n; }
    }
    printf("MALLOC_COUNT_USED %lu\n", COUNT); fflush(stdout);
    char **p = malloc(COUNT * sizeof(*p)); require(p != NULL, "population array");
    for (unsigned i = 0; i < COUNT; ++i) {
        p[i] = malloc(17); require(p[i] != NULL, "population allocation"); p[i][0] = i % 127;
    }
    for (unsigned i = 0; i < COUNT; ++i) {
        require(p[i][0] == i % 127, "population contents"); free(p[i]);
    }
    free(p); puts("MALLOC_POPULATION_OK");
}
static void churn(void)
{
    /* This is a node-recycling stress test. Keep each size class populated
     * and leave holes, so it does not mostly measure Linux map/unmap work. */
    void *anchor[254];
    for (unsigned i=0; i<254; ++i) {
        anchor[i] = malloc(17 + i/2); require(anchor[i] != NULL, "churn anchor");
    }
    for (unsigned i=1; i<254; i+=2) { free(anchor[i]); anchor[i] = NULL; }
    for (unsigned i = 0; i < 200000; ++i) {
        char *p = malloc(17 + i % 127); require(p != NULL, "churn allocation");
        p[0] = 11; free(p);
        if (!(i % 50000)) { printf("MALLOC_CHURN_PROGRESS:%u\n", i); fflush(stdout); }
    }
    for (unsigned i=0; i<254; i+=2) free(anchor[i]);
    puts("MALLOC_CHURN_OK");
}
static void hot(int force_service)
{
    /* Hold the group live, warm offset cycling and leave enough free node
     * capacity for this directed fast-path check. Output is outside the loop. */
    void *anchor[64];
    for (unsigned i=0; i<64; ++i) { anchor[i] = malloc(100); require(anchor[i]!=NULL, "hot setup"); }
    free(anchor[32]); anchor[32] = NULL;
    for (unsigned i=0; i<32; ++i) { void *p = malloc(100); require(p!=NULL, "hot warmup"); free(p); }
    puts("MALLOC_HOT_BEGIN"); fflush(stdout);
    for (unsigned i=0; i<32; ++i) {
        char *p = malloc(100); require(p!=NULL, "hot allocation");
        p[99] = 7; require(p[99]==7, "hot contents"); free(p);
#ifdef __CAPSTONE_PURECAP__
#ifndef CAPSTONE_RUNTIME_TRAP /* the module's service control: hot-service-control is retired on the trap route */
#line 184
        if (force_service && i == 0) __capstone_vm_wait();
#endif
#line 185
#endif
    }
    puts("MALLOC_HOT_END"); fflush(stdout);
    for (unsigned i=0; i<64; ++i) free(anchor[i]);
}
int main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "ok";
    int may_survive = argc > 2 && !strcmp(argv[2], "may-survive");
    if (!strcmp(mode, "hot")) { hot(0); return 0; }
    if (!strcmp(mode, "hot-service-control")) { hot(1); return 0; }
    if (!strcmp(mode, "population")) { population(); return 0; }
    if (!strcmp(mode, "churn")) { churn(); return 0; }
    if (!strcmp(mode, "ok")) { basic(); tagged(); return 0; }
    if (!strcmp(mode, "reuse-stale") || !strcmp(mode, "reuse-free")) {
        /* Let upstream offset cycling choose reuse; never force its policy. */
        anchored = malloc(100);
        char *old = malloc(100);
        require(anchored && old, "reuse setup"); anchored_with(old);
        uintptr_t address = (uintptr_t)old;
        saved = old; free(old);
        void *held[4096]; unsigned count = 0;
        while (count < 4096) {
            held[count] = malloc(100); require(held[count] != NULL, "reuse search");
            if ((uintptr_t)held[count++] == address) break;
        }
        require(count && (uintptr_t)held[count - 1] == address, "same address reuse trigger");
        puts(!strcmp(mode, "reuse-stale") ? "MALLOC_FAULT_READY:reuse-stale" :
                                           "MALLOC_FAULT_READY:reuse-free");
        fflush(stdout);
        if (!strcmp(mode, "reuse-free")) free(saved); else fault_store(saved);
        return survived(mode, may_survive);
    }
    if (!strcmp(mode, "remap-stale")) {
        char *old = malloc(200000); require(old != NULL, "remap stale setup"); saved = old;
        char *next = realloc(old, 400000); require(next != NULL, "remap stale growth");
        puts("MALLOC_FAULT_READY:remap-stale"); fflush(stdout); fault_store(saved);
        return survived(mode, may_survive);
    }
    anchored = malloc(100); require(anchored != NULL, "anchor allocation");
    char *p = malloc(100); require(p != NULL, "fault allocation"); saved = p;
    anchored_with(p);
#ifdef __CAPSTONE_PURECAP__
    /* Nested callers retain their own parent; no libc object registry. */
    if (!strncmp(mode, "nested-", 7)) {
        char *child = heap_issue(p + 48, 40);
        require(child != NULL, "nested derive");
        require(__builtin_capstone_cap_get_base(child) == (uintptr_t)p + 48 &&
                __builtin_capstone_cap_get_end(child) == (uintptr_t)p + 88, "nested child bounds");
        memset(child, 'c', 40);
        if (!strcmp(mode, "nested-grandchild")) {
            char *grand = heap_issue(child, 16);
            require(grand != NULL, "nested grandchild derive");
            /* The object alone ends: no parent is named, and its own parent lives on. */
            heap_end(grand);
            child[0] = 'c';
            puts("MALLOC_FAULT_READY:nested-grandchild"); fflush(stdout); fault_store(grand);
            return survived(mode, may_survive);
        }
        heap_end(child);
        char *back = p;
        require(back != NULL && __builtin_capstone_cap_get_cursor(back) == (uintptr_t)p,
                "nested reclaim returns the object at its start");
        if (!strcmp(mode, "nested-stale")) {
            puts("MALLOC_FAULT_READY:nested-stale"); fflush(stdout); fault_store(child);
            return survived(mode, may_survive);
        }
        if (!strcmp(mode, "nested-double")) {
            puts("MALLOC_FAULT_READY:nested-double"); fflush(stdout);
            heap_end(child);
            return survived(mode, may_survive);
        }
        if (!strcmp(mode, "nested-ok")) {
            char *again;
            puts("MALLOC_FAULT_READY:nested-ok"); fflush(stdout);
            memset(back, 'h', 48);                        /* the header, after the child ended */
            again = heap_issue(back + 48, 40); /* the cache hit: a fresh child */
            require(again != NULL, "nested re-derive");
            memset(again, 'd', 40);
            again = heap_renew(again);         /* the next hit: the same piece, a new lifetime */
            require(again != NULL && __builtin_capstone_cap_get_base(again) == (uintptr_t)p + 48 &&
                    __builtin_capstone_cap_get_end(again) == (uintptr_t)p + 88 && again[39] == 'd',
                    "nested renewal keeps bounds and bytes");
            heap_end(again);
            if (!may_survive) {
                /* A pool that keeps one allocation renews malloc's own object at each return and
                 * frees the allocation through the renewed reference: it names the same lifetime. */
                uintptr_t base = __builtin_capstone_cap_get_base(back), end = __builtin_capstone_cap_get_end(back);
                back = heap_renew(back);
                require(back != NULL && __builtin_capstone_cap_get_cursor(back) == base &&
                        __builtin_capstone_cap_get_base(back) == base &&
                        __builtin_capstone_cap_get_end(back) == end && back[47] == 'h',
                        "renewal of malloc's reference keeps cursor, bounds and bytes");
            }
            free(back);
            back = malloc(100);
            require(back != NULL, "allocation after freeing a renewed reference");
            memset(back, 'n', 100); free(back);
            puts("MALLOC_SURVIVED:nested-ok"); fflush(stdout);
            return 0;
        }
        return 2;
    }
#endif
    if (!strcmp(mode, "inplace-stale")) {
        uintptr_t old = (uintptr_t)p;
        p = realloc(p, 101);
        require(p && (uintptr_t)p == old, "in-place stale trigger");
        puts("MALLOC_FAULT_READY:inplace-stale"); fflush(stdout);
        fault_store(saved);
    } else if (!strcmp(mode, "stale")) {
        free(p); puts("MALLOC_FAULT_READY:stale"); fflush(stdout);
        fault_store(saved);
    } else if (!strcmp(mode, "stale-free")) {
        free(p); puts("MALLOC_FAULT_READY:stale-free"); fflush(stdout); free(saved);
    } else if (!strcmp(mode, "bounds")) {
        /* This request is not exactly representable in the compressed codec. */
        free(p); p = malloc(200003); require(p != NULL, "precise allocation");
        saved = p; puts("MALLOC_FAULT_READY:bounds"); fflush(stdout);
#ifdef __CAPSTONE_PURECAP__
        /* The published bounds are rounded up to what the codec represents, so the first byte
         * past the request can lie inside them; the store goes to the capability's real end. */
        size_t reach = __builtin_capstone_cap_get_end(saved) - __builtin_capstone_cap_get_cursor(saved);
#else
        size_t reach = 200003;
#endif
        fault_store((volatile char *)saved + reach);
    } else if (!strcmp(mode, "interior-free")) {
        puts("MALLOC_FAULT_READY:interior-free"); fflush(stdout); free(p + 1);
    }
    else return 2;
    return survived(mode, may_survive);
}
