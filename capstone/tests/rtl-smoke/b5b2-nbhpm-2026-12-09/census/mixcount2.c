/* mixcount.c (runtime lane, 2026-12-09): executed-instruction census by encoding class inside one virtual-address
 * window [lo, hi). Class of a 32-bit instruction: its major opcode (bits 6:0) and funct3; of a 16-bit one: its
 * quadrant and funct3. Also counts every instruction inside and outside the window. Args: lo=HEX hi=HEX out=FILE
 * (written at exit); optional lo2=HEX hi2=HEX, a second window counted apart (W2/C2/IN2). Derived from the nested lane's opcount.c; changes no guest-visible state. */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <qemu-plugin.h>
QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;
static uint64_t lo, hi, lo2, hi2, in_all, in2_all, out_all, cls[1024 + 32], cls2[1024 + 32];
static char out_path[4096];
static uint64_t r5b[128], r5b2[128];
static uint64_t bucket[4096]; /* all instructions by va >> 24, folded: kernel half (bit 63) into the last 64 */
static unsigned bkt(uint64_t va) { return (va >> 63) ? 4032 + ((va >> 24) & 63) : (unsigned)((va >> 24) < 4032 ? (va >> 24) : 4031); }
static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        uint64_t va = qemu_plugin_insn_vaddr(insn);
        qemu_plugin_register_vcpu_insn_exec_inline(insn, QEMU_PLUGIN_INLINE_ADD_U64, &bucket[bkt(va)], 1);
        int w2 = hi2 > lo2 && va >= lo2 && va < hi2;
        if (!w2 && (va < lo || va >= hi)) { qemu_plugin_register_vcpu_insn_exec_inline(insn, QEMU_PLUGIN_INLINE_ADD_U64, &out_all, 1); continue; }
        qemu_plugin_register_vcpu_insn_exec_inline(insn, QEMU_PLUGIN_INLINE_ADD_U64, w2 ? &in2_all : &in_all, 1);
        unsigned k;
        if (qemu_plugin_insn_size(insn) == 2) {
            uint16_t h; memcpy(&h, qemu_plugin_insn_data(insn), 2);
            k = 1024 + (h & 3) * 8 + ((h >> 13) & 7);
        } else {
            uint32_t w; memcpy(&w, qemu_plugin_insn_data(insn), 4);
            k = (w & 0x7f) * 8 + ((w >> 12) & 7);
            if ((w & 0x7f) == 0x5b && ((w >> 12) & 7) == 1)
                qemu_plugin_register_vcpu_insn_exec_inline(insn, QEMU_PLUGIN_INLINE_ADD_U64, w2 ? &r5b2[(w >> 25) & 0x7f] : &r5b[(w >> 25) & 0x7f], 1);
        }
        qemu_plugin_register_vcpu_insn_exec_inline(insn, QEMU_PLUGIN_INLINE_ADD_U64, w2 ? &cls2[k] : &cls[k], 1);
    }
}
static void at_exit(qemu_plugin_id_t id, void *p)
{
    FILE *f = fopen(out_path, "w");
    if (!f) return;
    fprintf(f, "WINDOW 0x%" PRIx64 " 0x%" PRIx64 "\nIN %" PRIu64 "\nOUT %" PRIu64 "\n", lo, hi, in_all, out_all);
    for (unsigned k = 0; k < 1024; k++) if (cls[k]) fprintf(f, "W op=0x%02x f3=%u %" PRIu64 "\n", k / 8, k % 8, cls[k]);
    for (unsigned k = 1024; k < 1056; k++) if (cls[k]) fprintf(f, "C q=%u f3=%u %" PRIu64 "\n", (k - 1024) / 8, (k - 1024) % 8, cls[k]);
    fprintf(f, "WINDOW2 0x%" PRIx64 " 0x%" PRIx64 "\nIN2 %" PRIu64 "\n", lo2, hi2, in2_all);
    for (unsigned k = 0; k < 1024; k++) if (cls2[k]) fprintf(f, "W2 op=0x%02x f3=%u %" PRIu64 "\n", k / 8, k % 8, cls2[k]);
    for (unsigned k = 1024; k < 1056; k++) if (cls2[k]) fprintf(f, "C2 q=%u f3=%u %" PRIu64 "\n", (k - 1024) / 8, (k - 1024) % 8, cls2[k]);
    for (unsigned k = 0; k < 128; k++) if (r5b[k]) fprintf(f, "R5B f7=0x%02x %" PRIu64 "\n", k, r5b[k]);
    for (unsigned k = 0; k < 128; k++) if (r5b2[k]) fprintf(f, "R5B2 f7=0x%02x %" PRIu64 "\n", k, r5b2[k]);
    for (unsigned k = 0; k < 4096; k++) if (bucket[k]) fprintf(f, "B %u 0x%" PRIx64 " %" PRIu64 "\n", k, k < 4032 ? (uint64_t)k << 24 : 0, bucket[k]);
    fprintf(f, "END\n");
    fclose(f);
}
QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info, int argc, char **argv)
{
    for (int i = 0; i < argc; i++) {
        char *eq = strchr(argv[i], '=');
        if (!eq) return -1;
        *eq = 0;
        if (!strcmp(argv[i], "out")) snprintf(out_path, sizeof(out_path), "%s", eq + 1);
        else if (!strcmp(argv[i], "lo")) lo = strtoull(eq + 1, NULL, 16);
        else if (!strcmp(argv[i], "hi")) hi = strtoull(eq + 1, NULL, 16);
        else if (!strcmp(argv[i], "lo2")) lo2 = strtoull(eq + 1, NULL, 16);
        else if (!strcmp(argv[i], "hi2")) hi2 = strtoull(eq + 1, NULL, 16);
        else return -1;
    }
    if (!out_path[0] || hi <= lo) return -1;
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
