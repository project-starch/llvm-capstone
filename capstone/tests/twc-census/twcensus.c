/* twcensus: the tag-word census of U-mode stores for lever 1, tag-write coalescing (compiler lane, 2026-12-03).
 * Needs the census QEMU (capstone-qemu compiler/twc-census): it publishes &env->priv in $CAPSTONE_TWC_PRIV, calls
 * the function whose address this plugin puts in $CAPSTONE_TWC_HOOK for each 16-byte capability store (STC, CSTRAW),
 * which no plugin memory callback sees, and carries the nested lane's cputlb fix so memory callbacks boot.
 *
 * Stream: every U-mode (priv 0) data store to RAM, in execution order. TCG stores come from the write memory
 * callbacks; capability stores from the hook. Each store's TAG WORD is its physical address >> 7 (a 64-bit tag word
 * covers 8 granules of 16 B = 128 B). A store is counted at its first byte.
 * Per stream position, with a ring of the last 32 tag words:
 *   - a sliding window of N = 8 and of N = 32 consecutive stores: the number of distinct tag words in it, histogrammed
 *     (one sample per store once N stores have been seen);
 *   - run lengths: consecutive stores to the same tag word, histogrammed when a run ends (runs >= RUNMAX in the last bin).
 * The window does not reset at a mark: a window straddling a mark is counted on the side where it ends.
 * Control counters: U-mode executed store-class instructions by class (exec callbacks reading priv), U-mode TCG writes,
 * hook stores by privilege, I/O and no-hwaddr writes.
 * A HINT "addi x0,x0,0x700+n" (capmix3's mark1/mark2) writes SNAP n with every counter; the reader subtracts.
 * args: out=<file> */
#include <glib.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

#define RUNMAX 64
enum { K_STORE, K_AMO, K_LR, K_SC, K_STC, K_CSTRAW, K_N };
static const char *kname[K_N] = { "store", "amo", "lr", "sc", "stc", "cstraw" };
static uint64_t kexec[K_N];                   /* U-mode executions by class */
static uint64_t tcg_w, cap_w, io_w, nohw_w;   /* U-mode writes: TCG (RAM), hook; I/O and no-hwaddr (any privilege) */
static uint64_t cap_other;                    /* hook stores in S or M mode */
static uint64_t ring[32], seen;               /* last 32 tag words; stores seen */
static uint64_t h8[9], h32[33];               /* distinct-word histograms */
static uint64_t runh[RUNMAX + 1], runlen;
static FILE *out;
static const volatile uint64_t *privp;

static inline int user_mode(void)
{
    if (!privp) {
        const char *p = getenv("CAPSTONE_TWC_PRIV");
        if (!p) {
            fprintf(stderr, "twcensus: $CAPSTONE_TWC_PRIV unset: not the census QEMU\n");
            abort();
        }
        privp = (const volatile uint64_t *)(uintptr_t)strtoull(p, NULL, 16);
    }
    return *privp == 0;
}

static unsigned distinct(unsigned n)
{
    unsigned d = 0;
    for (unsigned i = 0; i < n; i++) {
        uint64_t w = ring[(seen - 1 - i) & 31];
        unsigned j;
        for (j = 0; j < i; j++) {
            if (ring[(seen - 1 - j) & 31] == w) {
                break;
            }
        }
        d += j == i;
    }
    return d;
}

static void census(uint64_t pa)
{
    uint64_t w = pa >> 7;
    if (seen && ring[(seen - 1) & 31] == w) {
        runlen++;
    } else {
        if (seen) {
            runh[runlen < RUNMAX ? runlen : RUNMAX]++;
        }
        runlen = 1;
    }
    ring[seen & 31] = w;
    seen++;
    if (seen >= 8) {
        h8[distinct(8)]++;
    }
    if (seen >= 32) {
        h32[distinct(32)]++;
    }
}

/* Called by the census QEMU for each 16-byte capability store, before its bytes are written. */
static void cap_hook(uint64_t paddr, uint64_t vaddr, int priv)
{
    (void)vaddr;
    if (priv == 0) {
        cap_w++;
        census(paddr);
    } else {
        cap_other++;
    }
}

static void mem_cb(unsigned int vcpu, qemu_plugin_meminfo_t info, uint64_t vaddr, void *udata)
{
    (void)vcpu; (void)udata;
    struct qemu_plugin_hwaddr *hw = qemu_plugin_get_hwaddr(info, vaddr);
    if (!hw) {
        nohw_w++;
        return;
    }
    if (qemu_plugin_hwaddr_is_io(hw)) {
        io_w++;
        return;
    }
    if (!user_mode()) {
        return;
    }
    tcg_w++;
    census(qemu_plugin_hwaddr_phys_addr(hw));
}

static void on_class(unsigned int vcpu, void *ud)
{
    (void)vcpu;
    if (user_mode()) {
        kexec[(uintptr_t)ud]++;
    }
}

static void put_hist(const char *name, const uint64_t *h, int n)
{
    fprintf(out, " %s", name);
    for (int i = 0; i < n; i++) {
        fprintf(out, " %" PRIu64, h[i]);
    }
}

static void snap(const char *label)
{
    fprintf(out, "%s", label);
    for (int k = 0; k < K_N; k++) {
        fprintf(out, " %s %" PRIu64, kname[k], kexec[k]);
    }
    fprintf(out, " tcg_w %" PRIu64 " cap_w %" PRIu64 " cap_other %" PRIu64 " io_w %" PRIu64 " nohw_w %" PRIu64
            " seen %" PRIu64, tcg_w, cap_w, cap_other, io_w, nohw_w, seen);
    put_hist("h8", h8, 9);
    put_hist("h32", h32, 33);
    put_hist("run", runh, RUNMAX + 1);
    fprintf(out, "\n");
    fflush(out);
}

static void on_mark(unsigned int vcpu, void *ud)
{
    (void)vcpu;
    char l[32];
    snprintf(l, sizeof(l), "SNAP %" PRIuPTR, (uintptr_t)ud);
    snap(l);
}

static int insn_class(const uint8_t *b, size_t n)
{
    if (n == 2) {
        unsigned h = b[0] | b[1] << 8, q = h & 3, f3 = h >> 13;
        /* c.fsd/c.sw/c.sd (q0 f3 5-7), Zcb's c.sb/c.sh (q0 f3 4), c.fsdsp/c.swsp/c.sdsp (q2 f3 5-7) */
        if ((q == 0 && f3 >= 4) || (q == 2 && f3 >= 5)) {
            return K_STORE;
        }
        return -1;
    }
    if (n != 4) {
        return -1;
    }
    unsigned w = b[0] | b[1] << 8 | b[2] << 16 | (unsigned)b[3] << 24, op = w & 0x7f, f3 = (w >> 12) & 7,
             f5 = w >> 27;
    if (op == 0x23 || op == 0x27) {
        return K_STORE;
    }
    if (op == 0x2f) {
        return f5 == 2 ? K_LR : f5 == 3 ? K_SC : K_AMO;
    }
    if (op == 0x5b && f3 == 4) {
        return K_STC;
    }
    if (op == 0x0b && f3 == 5) {
        return K_CSTRAW;
    }
    return -1;
}

static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    (void)id;
    size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *in = qemu_plugin_tb_get_insn(tb, i);
        const uint8_t *d = qemu_plugin_insn_data(in);
        size_t len = qemu_plugin_insn_size(in);
        int k = insn_class(d, len);
        if (k >= 0) {
            qemu_plugin_register_vcpu_insn_exec_cb(in, on_class, QEMU_PLUGIN_CB_NO_REGS, (void *)(uintptr_t)k);
        }
        if (k == K_STORE || k == K_AMO || k == K_SC) {
            qemu_plugin_register_vcpu_mem_cb(in, mem_cb, QEMU_PLUGIN_CB_NO_REGS, QEMU_PLUGIN_MEM_W, NULL);
        }
        if (len == 4) {
            uint32_t w = d[0] | d[1] << 8 | d[2] << 16 | (uint32_t)d[3] << 24;
            if ((w & 0xfffff) == 0x13 && (w >> 20) > 0x700 && (w >> 20) <= 0x7ff) {
                qemu_plugin_register_vcpu_insn_exec_cb(in, on_mark, QEMU_PLUGIN_CB_NO_REGS,
                                                       (void *)(uintptr_t)((w >> 20) - 0x700));
            }
        }
    }
}

static void at_exit(qemu_plugin_id_t id, void *p)
{
    (void)id; (void)p;
    snap("FINAL");
    fclose(out);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info, int argc, char **argv)
{
    (void)info;
    const char *path = NULL;
    for (int i = 0; i < argc; i++) {
        if (!strncmp(argv[i], "out=", 4)) {
            path = argv[i] + 4;
        }
    }
    if (!path) {
        fprintf(stderr, "twcensus: out= required\n");
        return -1;
    }
    out = fopen(path, "w");
    if (!out) {
        perror(path);
        return -1;
    }
    char hook[32];
    snprintf(hook, sizeof(hook), "%" PRIxPTR, (uintptr_t)cap_hook);
    setenv("CAPSTONE_TWC_HOOK", hook, 1);
    fprintf(out, "TWCENSUS tagword=pa>>7 windows=8,32 runmax=%d user=priv0 classes", RUNMAX);
    for (int k = 0; k < K_N; k++) {
        fprintf(out, " %s", kname[k]);
    }
    fprintf(out, "\n");
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
