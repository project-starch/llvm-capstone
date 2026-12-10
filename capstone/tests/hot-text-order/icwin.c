/* icwin: icmark.c with an address window (compiler lane, 2026-12-10). Class 2 counts the user fetches whose address lies
 * in [lo, hi): the stage's native, for stages that carry no mark HINTs. Every fetch still goes through the one cache.
 * Also an ITLB model (tlb=<entries>, default 16, CVA6's InstrTlbEntries; 0 = off): fully associative, true LRU, one
 * entry per page an instruction's first byte lies in, 4 KiB pages for user fetches and 2 MiB for kernel ones (the
 * kernel's linear map; a model, as CVA6 replaces by pseudo-LRU and its kernel pages may be larger). Counted by class.
 * icmark: an L1 instruction-cache model with per-window snapshots, for the placement proxy (compiler lane, 2026-12-01).
 * Every executed instruction fetches its line(s) through one set-associative cache indexed by VIRTUAL address (CVA6's
 * I$ is VIPT and, at 4 KiB per way, its set index lies inside the page offset). Replacement is true LRU; CVA6 replaces
 * pseudo-randomly, so absolute miss counts are a model's, and only DIFFERENCES between layouts are read.
 * A HINT "addi x0,x0,0x700+n" (capmix3's mark1/mark2) snapshots the counters, labelled n.
 * Counters, split by privilege of the fetching address (va >= 2^63: kernel; else user): accesses and misses.
 * No memory callbacks (capmix3: they crash Capstone contexts on the twin).
 * args: out=<file> size=<bytes, default 32768> line=<bytes, default 16> ways=<default 8> */
#include <glib.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

static uint64_t size = 32768, line = 16, ways = 8, sets, lshift;
static uint64_t *tag;     /* sets * ways, (line address + 1), 0 = empty */
static uint64_t *stamp;   /* LRU timestamps */
static uint64_t now;
static uint64_t acc[3], mis[3], wlo, whi, tlbn = 16, tlbm[3], *tlbp, *tlbs, tnow;
static FILE *out;
static GMutex lock;

static void access_line(uint64_t la, int k)
{
    uint64_t s = la % sets, *t = tag + s * ways, *st = stamp + s * ways;
    acc[k]++; now++;
    for (uint64_t w = 0; w < ways; w++) {
        if (t[w] == la + 1) { st[w] = now; return; }
    }
    mis[k]++;
    uint64_t v = 0;
    for (uint64_t w = 1; w < ways; w++) if (st[w] < st[v]) v = w;
    t[v] = la + 1; st[v] = now;
}

static void access_page(uint64_t va, int k)
{
    uint64_t pg = (k == 1 ? va >> 21 : va >> 12) * 2 + (k == 1), v = 0;   /* kernel and user pages never alias */
    tnow++;
    for (uint64_t i = 0; i < tlbn; i++) {
        if (tlbp[i] == pg + 1) { tlbs[i] = tnow; return; }
        if (tlbs[i] < tlbs[v]) v = i;
    }
    tlbm[k]++; tlbp[v] = pg + 1; tlbs[v] = tnow;
}

static void on_exec(unsigned int vcpu, void *ud)
{
    uint64_t a = (uint64_t)(uintptr_t)ud, va = a >> 3, len = a & 7;
    int k = (va >> 60) & 1;  /* a kernel va (sign-extended, >= 0xffff...) keeps bit 60 after the shift; user va < 2^38 */
    if (!k && va >= wlo && va < whi) k = 2;
    uint64_t l0 = va >> lshift, l1 = (va + len - 1) >> lshift;
    access_line(l0, k);
    if (l1 != l0) access_line(l1, k);
    if (tlbn) access_page(va, k);
}

static void on_mark(unsigned int vcpu, void *ud)
{
    g_mutex_lock(&lock);
    fprintf(out, "SNAP %" PRIuPTR " user %" PRIu64 " %" PRIu64 " kernel %" PRIu64 " %" PRIu64 "\n",
            (uintptr_t)ud, acc[0], mis[0], acc[1], mis[1]);
    fflush(out);
    g_mutex_unlock(&lock);
}

static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        const uint8_t *d = qemu_plugin_insn_data(insn);
        size_t len = qemu_plugin_insn_size(insn);
        uint64_t va = qemu_plugin_insn_vaddr(insn);
        /* va is shifted left by 3 to carry the length: drops va's top 3 bits, which a kernel va keeps set (sign
         * extension), so the privilege bit (63) is recovered from bit 60 below */
        uint64_t key = (va << 3) | (len & 7);
        qemu_plugin_register_vcpu_insn_exec_cb(insn, on_exec, QEMU_PLUGIN_CB_NO_REGS, (void *)(uintptr_t)key);
        if (len == 4) {
            uint32_t w = d[0] | d[1] << 8 | d[2] << 16 | (uint32_t)d[3] << 24;
            if ((w & 0xfffff) == 0x13 && (w >> 20) > 0x700 && (w >> 20) <= 0x7ff)
                qemu_plugin_register_vcpu_insn_exec_cb(insn, on_mark, QEMU_PLUGIN_CB_NO_REGS,
                                                       (void *)(uintptr_t)((w >> 20) - 0x700));
        }
    }
}

static void at_exit(qemu_plugin_id_t id, void *p)
{
    fprintf(out, "FINAL user %" PRIu64 " %" PRIu64 " kernel %" PRIu64 " %" PRIu64 " window %" PRIu64 " %" PRIu64 "\n",
            acc[0], mis[0], acc[1], mis[1], acc[2], mis[2]);
    fprintf(out, "ITLB entries=%" PRIu64 " misses user %" PRIu64 " kernel %" PRIu64 " window %" PRIu64 "\n", tlbn, tlbm[0], tlbm[1], tlbm[2]);
    fclose(out);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info, int argc, char **argv)
{
    const char *path = NULL;
    for (int i = 0; i < argc; i++) {
        if (!strncmp(argv[i], "out=", 4)) path = argv[i] + 4;
        else if (!strncmp(argv[i], "size=", 5)) size = strtoull(argv[i] + 5, 0, 0);
        else if (!strncmp(argv[i], "line=", 5)) line = strtoull(argv[i] + 5, 0, 0);
        else if (!strncmp(argv[i], "ways=", 5)) ways = strtoull(argv[i] + 5, 0, 0);
        else if (!strncmp(argv[i], "tlb=", 4)) tlbn = strtoull(argv[i] + 4, 0, 0);
        else if (!strncmp(argv[i], "lo=", 3)) wlo = strtoull(argv[i] + 3, 0, 16);
        else if (!strncmp(argv[i], "hi=", 3)) whi = strtoull(argv[i] + 3, 0, 16);
    }
    if (!path || wlo >= whi || !line || (line & (line - 1)) || !ways || size % (line * ways)) {
        fprintf(stderr, "icmark: out= required; line a power of two; size a multiple of line*ways\n");
        return -1;
    }
    sets = size / (line * ways);
    lshift = __builtin_ctzll(line);
    tag = g_new0(uint64_t, sets * ways);
    stamp = g_new0(uint64_t, sets * ways);
    tlbp = g_new0(uint64_t, tlbn + 1);
    tlbs = g_new0(uint64_t, tlbn + 1);
    out = fopen(path, "w");
    if (!out) { perror(path); return -1; }
    fprintf(out, "ICMARK size=%" PRIu64 " line=%" PRIu64 " ways=%" PRIu64 " sets=%" PRIu64 " LRU vaddr window %" PRIx64 "-%" PRIx64 "\n", size, line, ways, sets, wlo, whi);
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
