/* twcensus (v2): the tag-write census for lever 1, tag-write coalescing (compiler lane, 2026-12-03).
 * Needs the census QEMU (capstone-qemu compiler/twc-census). It publishes:
 *   - &env->priv in $CAPSTONE_TWC_PRIV;
 *   - the page-mark and granule-tag queries in $CAPSTONE_TWC_MARKED and $CAPSTONE_TWC_TAG;
 *   - a call, for each 16-byte capability access (STC, CSTRAW, LDC, CLDRAW), to the function this plugin puts in
 *     $CAPSTONE_TWC_HOOK. No plugin memory callback sees those accesses.
 * It also carries the nested lane's cputlb fix, so memory callbacks boot.
 *
 * The silicon's rule (rtl lane, 2026-12-03, from capstone-ariane b42c8c644 wt_axi_adapter.sv; config CAPSTONE_TWC_LOG2 14):
 *   - Scope: D$ loads and stores with a physical address in [0x8000_0000, CAP_TAG_MEM_BASE = 0xBC2D_2D2D), any
 *     privilege. AMOs (and LR/SC) are out of scope.
 *   - The page bitmap: one bit per 4 KiB physical page. It is SET by the first tagged store to the page, and that store
 *     pays TAG_FILL then its own TAG_WR. It is CLEARED by a CPTAG acknowledge that finds the page empty. QEMU's
 *     may_hold_tags is that bit and is read live.
 *   - A store to an UNMARKED page pays nothing, and a load from one skips the tag read.
 *   - A store to a MARKED page pays one TAG_WR unless the tag-word cache (TWC) FREES it. A TWC hit whose byte for the
 *     store's granule already equals the store's tag frees it: 0 for a plain store, the stored tag for a capability
 *     store.
 *   - The TWC is direct-mapped with 2^14 entries, indexed by the tag word's address bits [16:3]. A tag byte's address
 *     is CAP_TAG_MEM_BASE + (paddr >> 4), and a tag word is the 8-byte word holding it. With the base 5 mod 8, tag
 *     words are not aligned to 128 B of data.
 *   - The TWC is filled only by loads on marked pages that miss it, with the word's 8 current tag bytes. A TAG_WR on a
 *     hit rewrites that byte (merge). A TAG_WR on a miss installs nothing.
 *   - TAG_FILL invalidates the page's two boundary tag words.
 *
 * Two streams:
 *   - TAG_WR: every tag write, in execution order, any privilege. It feeds the coalescing count and the windows below.
 *   - USTORE: every U-mode in-scope store, the v1 upper bound.
 * Per stream: sliding windows of N = 8 and N = 32 consecutive members, recording the distinct tag words in each, and
 * the run lengths of consecutive members to one tag word (64 or more in the last bin).
 * Coalescing: for each TAG_WR, is there an earlier TAG_WR to the same tag word among the previous 7 / 31 in-scope
 * stores (of any page)? N is a write-buffer depth counted in stores.
 * Also, for splitting silicon's ev28 (Amendment 2): every executed instruction (any privilege, counted per
 * translation block, so an exception's partial block over-counts slightly), and executed CPTAG (custom-0 0x0b funct3 6;
 * imm 0 query, 1 acknowledge), any privilege.
 * A HINT "addi x0,x0,0x700+n" (capmix3's mark1/mark2) writes SNAP n with every counter; the reader subtracts.
 * args: out=<file> */
#include <glib.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

#define MEMBASE 0x80000000ULL
#define TAGBASE 0xBC2D2D2DULL   /* CAP_TAG_MEM_BASE, also the top of the scope */
#define TWC_N (1u << 14)
#define RUNMAX 64

typedef struct {
    uint64_t ring[32], seen, h8[9], h32[33], runh[RUNMAX + 1], runlen;
} Census;

static unsigned distinct(const Census *c, unsigned n)
{
    unsigned d = 0;
    for (unsigned i = 0; i < n; i++) {
        uint64_t w = c->ring[(c->seen - 1 - i) & 31];
        unsigned j;
        for (j = 0; j < i; j++) {
            if (c->ring[(c->seen - 1 - j) & 31] == w) {
                break;
            }
        }
        d += j == i;
    }
    return d;
}

static void census(Census *c, uint64_t w)
{
    if (c->seen && c->ring[(c->seen - 1) & 31] == w) {
        c->runlen++;
    } else {
        if (c->seen) {
            c->runh[c->runlen < RUNMAX ? c->runlen : RUNMAX]++;
        }
        c->runlen = 1;
    }
    c->ring[c->seen & 31] = w;
    c->seen++;
    if (c->seen >= 8) {
        c->h8[distinct(c, 8)]++;
    }
    if (c->seen >= 32) {
        c->h32[distinct(c, 32)]++;
    }
}

static inline uint64_t tagword(uint64_t pa) { return (TAGBASE + (pa >> 4)) >> 3; }
static inline unsigned tagpos(uint64_t pa) { return (TAGBASE + (pa >> 4)) & 7; }

static struct { uint64_t tw; uint8_t valid, b[8]; } twc[TWC_N];

/* Counters. Index p: 0 U, 1 S, 2 M (priv 3), 3 other. */
enum { K_LOAD, K_STORE, K_AMO, K_LDC, K_STC, K_CLDRAW, K_CSTRAW, K_N };
static const char *kname[K_N] = { "load", "store", "amo", "ldc", "stc", "cldraw", "cstraw" };
static uint64_t kexec[K_N];                     /* U-mode executions by class */
static uint64_t tcg_ld[4], tcg_st[4], cap_ld[4], cap_st[4];   /* accesses seen, by privilege */
static uint64_t out_scope, io_acc, nohw_acc;
static uint64_t insns, cptag_q, cptag_a, cptag_other;
static uint64_t ld_marked, twc_fill, st_marked, freed[4], tagwr[4], tagfill, twc_inval, co8, co32;
static Census cw, cu;                           /* TAG_WR stream; U-mode store stream */
static uint64_t sring[32], sseen;               /* last 32 in-scope stores: tag word << 1 | is TAG_WR */
static FILE *out;
static const volatile uint64_t *privp;
static int (*q_marked)(uint64_t);
static int (*q_tag)(uint64_t);

static void bind(void)
{
    const char *p = getenv("CAPSTONE_TWC_PRIV"), *m = getenv("CAPSTONE_TWC_MARKED"), *t = getenv("CAPSTONE_TWC_TAG");
    if (!p || !m || !t) {
        fprintf(stderr, "twcensus: $CAPSTONE_TWC_PRIV/MARKED/TAG unset: not the census QEMU\n");
        abort();
    }
    privp = (const volatile uint64_t *)(uintptr_t)strtoull(p, NULL, 16);
    q_marked = (int (*)(uint64_t))(uintptr_t)strtoull(m, NULL, 16);
    q_tag = (int (*)(uint64_t))(uintptr_t)strtoull(t, NULL, 16);
}

static inline int pidx(int priv) { return priv == 0 ? 0 : priv == 1 ? 1 : priv == 3 ? 2 : 3; }

static void store_ring(uint64_t w, int is_wr)
{
    if (is_wr) {
        for (unsigned i = 0; i < 31 && i < sseen; i++) {
            uint64_t e = sring[(sseen - 1 - i) & 31];
            if ((e & 1) && (e >> 1) == w) {
                if (i < 7) {
                    co8++;
                }
                co32++;
                break;
            }
        }
    }
    sring[sseen & 31] = w << 1 | (uint64_t)is_wr;
    sseen++;
}

static void twc_invalidate(uint64_t w)
{
    unsigned i = w & (TWC_N - 1);
    if (twc[i].valid && twc[i].tw == w) {
        twc[i].valid = 0;
        twc_inval++;
    }
}

/* One in-scope access. tag: the tag a store writes (0 for a plain store). */
static void access(int is_store, uint64_t pa, int priv, int tag)
{
    int pi = pidx(priv);
    uint64_t w = tagword(pa);
    unsigned i = w & (TWC_N - 1), pos = tagpos(pa);
    int marked = q_marked(pa) > 0;
    if (!is_store) {
        if (!marked) {
            return;
        }
        ld_marked++;
        if (!(twc[i].valid && twc[i].tw == w)) {
            twc[i].valid = 1;
            twc[i].tw = w;
            uint64_t g0 = ((w << 3) - TAGBASE) << 4;   /* the granule whose tag byte opens the word */
            for (unsigned j = 0; j < 8; j++) {
                twc[i].b[j] = q_tag(g0 + 16 * j) > 0;
            }
            twc_fill++;
        }
        return;
    }
    if (pi == 0) {
        census(&cu, w);
    }
    if (!marked) {
        if (!tag) {
            store_ring(w, 0);
            return;
        }
        uint64_t page = pa & ~4095ULL;   /* the first tagged store marks the page: TAG_FILL, then its TAG_WR */
        tagfill++;
        twc_invalidate(tagword(page));
        twc_invalidate(tagword(page + 4095));
    } else {
        st_marked++;
        if (twc[i].valid && twc[i].tw == w) {
            if (twc[i].b[pos] == tag) {
                freed[pi]++;
                store_ring(w, 0);
                return;
            }
            twc[i].b[pos] = tag;   /* merge */
        }
    }
    tagwr[pi]++;
    census(&cw, w);
    store_ring(w, 1);
}

static void cap_hook(int kind, uint64_t paddr, int priv, int tag)
{
    if (!privp) {
        bind();
    }
    (kind == 0 ? cap_st : cap_ld)[pidx(priv)]++;   /* kind 0 store, 1 load */
    if (paddr < MEMBASE || paddr >= TAGBASE) {
        out_scope++;
        return;
    }
    access(kind == 0, paddr, priv, tag ? 1 : 0);
}

static void mem_cb(unsigned int vcpu, qemu_plugin_meminfo_t info, uint64_t vaddr, void *udata)
{
    (void)vcpu; (void)udata;
    if (!privp) {
        bind();
    }
    struct qemu_plugin_hwaddr *hw = qemu_plugin_get_hwaddr(info, vaddr);
    if (!hw) {
        nohw_acc++;
        return;
    }
    if (qemu_plugin_hwaddr_is_io(hw)) {
        io_acc++;
        return;
    }
    int st = qemu_plugin_mem_is_store(info), priv = (int)*privp;
    (st ? tcg_st : tcg_ld)[pidx(priv)]++;
    uint64_t pa = qemu_plugin_hwaddr_phys_addr(hw);
    if (pa < MEMBASE || pa >= TAGBASE) {
        out_scope++;
        return;
    }
    access(st, pa, priv, 0);
}

static void on_class(unsigned int vcpu, void *ud)
{
    (void)vcpu;
    if (!privp) {
        bind();
    }
    if (*privp == 0) {
        kexec[(uintptr_t)ud]++;
    }
}

static void on_cptag(unsigned int vcpu, void *ud)
{
    (void)vcpu;
    uintptr_t imm = (uintptr_t)ud;
    if (imm == 0) {
        cptag_q++;
    } else if (imm == 1) {
        cptag_a++;
    } else {
        cptag_other++;
    }
}

static void put(const char *name, const uint64_t *h, int n)
{
    fprintf(out, " %s", name);
    for (int i = 0; i < n; i++) {
        fprintf(out, " %" PRIu64, h[i]);
    }
}

static void put_census(const char *name, const Census *c)
{
    fprintf(out, " %s.seen %" PRIu64, name, c->seen);
    char b[32];
    snprintf(b, sizeof(b), "%s.h8", name);
    put(b, c->h8, 9);
    snprintf(b, sizeof(b), "%s.h32", name);
    put(b, c->h32, 33);
    snprintf(b, sizeof(b), "%s.run", name);
    put(b, c->runh, RUNMAX + 1);
}

static void snap(const char *label)
{
    fprintf(out, "%s", label);
    for (int k = 0; k < K_N; k++) {
        fprintf(out, " x.%s %" PRIu64, kname[k], kexec[k]);
    }
    put("tcg_ld", tcg_ld, 4);
    put("tcg_st", tcg_st, 4);
    put("cap_ld", cap_ld, 4);
    put("cap_st", cap_st, 4);
    fprintf(out, " insns %" PRIu64 " cptag_q %" PRIu64 " cptag_a %" PRIu64 " cptag_other %" PRIu64, insns, cptag_q,
            cptag_a, cptag_other);
    fprintf(out, " out_scope %" PRIu64 " io %" PRIu64 " nohw %" PRIu64 " ld_marked %" PRIu64 " twc_fill %" PRIu64
            " st_marked %" PRIu64 " tagfill %" PRIu64 " twc_inval %" PRIu64 " co8 %" PRIu64 " co32 %" PRIu64
            " stores %" PRIu64, out_scope, io_acc, nohw_acc, ld_marked, twc_fill, st_marked, tagfill, twc_inval,
            co8, co32, sseen);
    put("freed", freed, 4);
    put("tagwr", tagwr, 4);
    put_census("tw", &cw);
    put_census("us", &cu);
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
        /* q0: c.fld/c.lw/c.ld (1-3), Zcb c.lbu/c.lhu/c.lh (4: loads and stores share f3 4; bit 11 picks) and
         * c.fsd/c.sw/c.sd (5-7); q2: c.fldsp/c.lwsp/c.ldsp (1-3) and c.fsdsp/c.swsp/c.sdsp (5-7) */
        if (q == 0 && f3 >= 1 && f3 <= 3) return K_LOAD;
        if (q == 0 && f3 == 4) return (h >> 11) & 1 ? K_STORE : K_LOAD;
        if (q == 0 && f3 >= 5) return K_STORE;
        if (q == 2 && f3 >= 1 && f3 <= 3) return K_LOAD;
        if (q == 2 && f3 >= 5) return K_STORE;
        return -1;
    }
    if (n != 4) {
        return -1;
    }
    unsigned w = b[0] | b[1] << 8 | b[2] << 16 | (unsigned)b[3] << 24, op = w & 0x7f, f3 = (w >> 12) & 7;
    if (op == 0x03 || op == 0x07) return K_LOAD;
    if (op == 0x23 || op == 0x27) return K_STORE;
    if (op == 0x2f) return K_AMO;
    if (op == 0x5b && f3 == 3) return K_LDC;
    if (op == 0x5b && f3 == 4) return K_STC;
    if (op == 0x0b && f3 == 4) return K_CLDRAW;
    if (op == 0x0b && f3 == 5) return K_CSTRAW;
    return -1;
}

static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    (void)id;
    size_t n = qemu_plugin_tb_n_insns(tb);
    qemu_plugin_register_vcpu_tb_exec_inline(tb, QEMU_PLUGIN_INLINE_ADD_U64, &insns, n);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *in = qemu_plugin_tb_get_insn(tb, i);
        const uint8_t *d = qemu_plugin_insn_data(in);
        size_t len = qemu_plugin_insn_size(in);
        int k = insn_class(d, len);
        if (len == 4) {
            uint32_t w = d[0] | d[1] << 8 | d[2] << 16 | (uint32_t)d[3] << 24;
            if ((w & 0x7f) == 0x0b && ((w >> 12) & 7) == 6) {
                qemu_plugin_register_vcpu_insn_exec_cb(in, on_cptag, QEMU_PLUGIN_CB_NO_REGS,
                                                       (void *)(uintptr_t)(w >> 20));
            }
        }
        if (k >= 0) {
            qemu_plugin_register_vcpu_insn_exec_cb(in, on_class, QEMU_PLUGIN_CB_NO_REGS, (void *)(uintptr_t)k);
        }
        if (k == K_LOAD || k == K_STORE) {   /* AMOs and LR/SC are out of the silicon's scope */
            qemu_plugin_register_vcpu_mem_cb(in, mem_cb, QEMU_PLUGIN_CB_NO_REGS, QEMU_PLUGIN_MEM_RW, NULL);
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
    fprintf(out, "TWCENSUS v2 insns cptag tagbyte=0x%llx+(pa>>4) tagword=tagbyte>>3 twc=%u direct runmax=%d scope=[0x%llx,0x%llx)\n",
            TAGBASE, TWC_N, RUNMAX, MEMBASE, TAGBASE);
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
