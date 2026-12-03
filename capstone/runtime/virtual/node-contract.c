/* Node capacity is independent of the malloc block-record limit. Build with
 * the virtual SDK. Keep 70,000 structural nodes live, then revoke and reuse. */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vm.h"

/* vp2 caps the flat lifetime table at 65536 records (a 16-bit node index), which 70000 exceeds
 * by construction. The count is a parameter so the same source runs at 70000 under QEMU, where
 * the namespace is wider, and at 60000 on silicon. CAPSTONE_NODE_COUNT overrides it; the default
 * is unchanged, so an existing invocation behaves exactly as before. The count used is PRINTED,
 * and run-nodes.py records it -- a run whose count is not in the record cannot be compared with
 * one whose count differed. */
static unsigned long node_count(void)
{
    const char *e = getenv("CAPSTONE_NODE_COUNT");
    unsigned long n = 0;
    if (e && *e) { char *end = 0; n = strtoul(e, &end, 10); if (end && *end) n = 0; }
    return n ? n : 70000UL;
}
#define NODES (node_count())
static unsigned char *volatile stale;
static void require(int ok, const char *message)
{
    if (!ok) { fprintf(stderr, "NODE_FAIL:%s\n", message); exit(1); }
}

#ifndef CAPSTONE_RUNTIME_TRAP /* the module route; the trap route's contract follows this one */
#line 29
int main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "growth";
    if (!strcmp(mode, "budget")) {
        unsigned char *p = malloc(64);
        require(p != NULL, "initial malloc"); p[0] = 42;
        require(__capstone_vm_nodes(NODES) == -ENOMEM, "quota errno");
        require(p[0] == 42, "authority after rejected growth");
        p[63] = 17; require(p[63] == 17, "writable after rejected growth");
        free(p);
        puts("NODE_BUDGET_OK");
        return 0;
    }
    sublet_cap region, ancestor, tail, handle;
    require(!cap_vm_acquire(&region, 4096, 4096, PROT_READ | PROT_WRITE,
                            6, CAP_VM_HEAP), "linear root");
    for (unsigned round = 0; round < 2; ++round) {
        sublet_handle(&region, &ancestor);
        if (!round) {
            sublet_split(&region, sublet_base(&region) + 2048, &tail);
            stale = sublet_take(&tail);
            stale[0] = 42;
        }
        for (unsigned long i = 0; i < NODES; ++i) {
            sublet_handle(&region, &handle);
            /* Losing the REV handle does not retire its structural node. */
            sublet_clear(&handle);
        }
        if (!round) require(stale[0] == 42, "old live capability after growth");
        printf("NODE_LIVE:%u:%lu\n", round, NODES); fflush(stdout);
        sublet_give_to(&ancestor, &region);
        /* One growth batch adds at most 4096 slots in this gate. Asking for
         * more forces the retired population through the complete sweep. */
        require(!__capstone_vm_nodes(8192), "sweep and refill");
    }
    if (!strcmp(mode, "stale")) {
        puts("NODE_STALE_ACCESS"); fflush(stdout);
        __asm__ volatile(".global cap_node_stale\ncap_node_stale:\nlbu zero, 0(%0)"
                         : : "r"(stale) : "memory");
        require(0, "stale capability resurrected");
    }
    puts("NODE_GROWTH_OK");
    return 0;
}
#endif

#ifdef CAPSTONE_RUNTIME_TRAP
/* The trap route (Line B; run-nodes.py --route trap). The kernel keeps one paged lifetime table per address space,
 * one record per block derived from its root (sublet-table.c), and the runtime's malloc derives one block per
 * allocation (heap lifetimes): here a node is a live allocation. The module's linear root, its REV handles and
 * __capstone_vm_nodes (grow or sweep ahead) have no counterpart. The table grows on demand (cause 30, one batch of
 * sublet.node_batch_pages at a time) up to sublet.node_max_pages and never reclaims a slot (a release puts the record
 * on the free list at its next generation). At the quota the kernel's own derivation of a grant (mmap) fails and the
 * call returns ENOMEM (sublet-table.c grant_nodes); a program's derivation that finds no slot raises cause 30, which
 * the kernel cannot answer, and the program dies (sublet_trap.c), as on the module route.
 *   growth  NODES live blocks, past the table's initial pages; a block allocated before the growth keeps its
 *           authority; all freed, then NODES live again, on the records the first population released (run-nodes.py
 *           reads the kernel's growth count for that).
 *   stale   growth, then one access through the first population's freed block: refused.
 *   budget  under sublet.node_max_pages: page mappings, one grant each, until the kernel refuses one with ENOMEM;
 *           a block from before keeps its authority and its bytes.
 * The quota row of run-nodes.py runs growth under the quota: cause 30, as on the module route. */
static void *volatile *held;
int main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "growth";
    unsigned long n = NODES;
    held = malloc(n * sizeof *held);
    require(held != NULL, "node array");
    if (!strcmp(mode, "budget")) {
        unsigned char *p = malloc(64);
        require(p != NULL, "initial malloc"); p[0] = 42;
        unsigned long got = 0;
        void *m = MAP_FAILED;
        errno = 0;
        while (got < n && (m = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0))
                              != MAP_FAILED)
            held[got++] = m;
        int refused = errno;
        for (unsigned long i = 0; i < got; ++i) munmap((void *)held[i], 4096);
        require(m == MAP_FAILED && refused == ENOMEM, "quota errno");
        require(p[0] == 42, "authority after rejected growth");
        p[63] = 17; require(p[63] == 17, "writable after rejected growth");
        free(p);
        printf("NODE_BUDGET_REFUSED_AT:%lu\n", got);
        puts("NODE_BUDGET_OK");
        return 0;
    }
    unsigned char *first = malloc(17);
    require(first != NULL, "first node");
    first[0] = 42;
    for (unsigned round = 0; round < 2; ++round) {
        for (unsigned long i = 0; i < n; ++i) {
            held[i] = malloc(17);
            require(held[i] != NULL, "live node");
            ((unsigned char *)held[i])[16] = (unsigned char)i;
        }
        if (!round) require(first[0] == 42, "old live capability after growth");
        printf("NODE_LIVE:%u:%lu\n", round, n); fflush(stdout);
        for (unsigned long i = 0; i < n; ++i) free((void *)held[i]);
        if (!round) { stale = first; free(first); }
    }
    if (!strcmp(mode, "stale")) {
        puts("NODE_STALE_ACCESS"); fflush(stdout);
        __asm__ volatile(".global cap_node_stale\ncap_node_stale:\nlbu zero, 0(%0)"
                         : : "r"(stale) : "memory");
        require(0, "stale capability resurrected");
    }
    puts("NODE_GROWTH_OK");
    return 0;
}
#endif
