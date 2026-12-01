/* selcount.c (nested lane, 2026-12-01): counts executions of chosen instructions, each named by virtual address AND
 * its 32-bit encoding, so an instruction of another program at the same address is not counted. For natperl (static,
 * non-PIE): select's entry 0x1d9634 (fb010113) and its two pselect6 ecalls 0x1d96e0 and 0x1d9758 (00000073), plus
 * Perl_pp_sselect's entry. Args: out=FILE, and pc=VA:HEX repeated (up to 16). Changes no guest-visible state. */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;
static uint64_t va[16], cnt[16], seen[16];
static uint32_t enc[16];
static int n;
static char out_path[4096];

static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    size_t k = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < k; i++) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        uint64_t a = qemu_plugin_insn_vaddr(insn);
        if (qemu_plugin_insn_size(insn) != 4) continue;
        for (int j = 0; j < n; j++) {
            if (a != va[j]) continue;
            uint32_t w;
            memcpy(&w, qemu_plugin_insn_data(insn), 4);
            if (w != enc[j]) continue;
            seen[j]++;   /* translations, for the record */
            qemu_plugin_register_vcpu_insn_exec_inline(insn, QEMU_PLUGIN_INLINE_ADD_U64, &cnt[j], 1);
        }
    }
}

static void at_exit(qemu_plugin_id_t id, void *p)
{
    FILE *f = out_path[0] ? fopen(out_path, "w") : NULL;
    if (!f) return;
    for (int j = 0; j < n; j++)
        fprintf(f, "PC 0x%" PRIx64 " enc %08x executed %" PRIu64 " translated %" PRIu64 "\n", va[j], enc[j], cnt[j], seen[j]);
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
        else if (!strcmp(argv[i], "pc") && n < 16) {
            char *c = strchr(eq + 1, ':');
            if (!c) return -1;
            va[n] = strtoull(eq + 1, NULL, 16); enc[n] = (uint32_t)strtoul(c + 1, NULL, 16); n++;
        } else if (strcmp(argv[i], "shift")) return -1;
    }
    if (!n || !out_path[0]) return -1;
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
