#include "icwin.c"
int main(void) {
    sets = 32768 / (16 * 8); lshift = 4; tag = g_new0(uint64_t, sets * ways); stamp = g_new0(uint64_t, sets * ways);
    tlbp = g_new0(uint64_t, tlbn + 1); tlbs = g_new0(uint64_t, tlbn + 1);
    /* 8 lines in set 5 (stride = sets lines = 4 KiB), 10 rounds: 8 misses then hits */
    for (int r = 0; r < 10; r++) for (int j = 0; j < 8; j++) access_line(5 + j * sets, 0);
    printf("8-way set, 8 lines x10: acc %lu mis %lu (expect 80, 8)\n", acc[0], mis[0]);
    acc[0] = mis[0] = 0;
    for (int r = 0; r < 10; r++) for (int j = 0; j < 9; j++) access_line(7 + j * sets, 0);
    printf("8-way set, 9 lines x10: acc %lu mis %lu (expect 90, 90)\n", acc[0], mis[0]);
    acc[0] = mis[0] = 0;
    for (int r = 0; r < 10; r++) for (uint64_t j = 0; j < 2048; j++) access_line(1000000 + j, 0);
    printf("32 KiB sequential x10: acc %lu mis %lu (expect 20480, 2048)\n", acc[0], mis[0]);
    /* on_exec straddle: a 4-byte insn at line offset 14 touches two lines; kernel bit from a kernel va */
    acc[0] = mis[0] = acc[1] = mis[1] = 0;
    uint64_t kva = 0xffffffff80001000ull + 14; on_exec(0, (void *)(uintptr_t)((kva << 3) | 4));
    uint64_t uva = 0x10000ull + 2; on_exec(0, (void *)(uintptr_t)((uva << 3) | 2));
    printf("straddling kernel insn: kernel acc %lu mis %lu (expect 2, 2); user 2-byte: acc %lu (expect 1)\n", acc[1], mis[1], acc[0]);
    acc[0] = mis[0] = acc[1] = mis[1] = acc[2] = mis[2] = 0; wlo = 0x3ff0000000ull; whi = 0x3ff8000000ull;
    uint64_t in = 0x3ff0001000ull; on_exec(0, (void *)(uintptr_t)((in << 3) | 4)); on_exec(0, (void *)(uintptr_t)((in << 3) | 4));
    uint64_t edge = 0x3ff8000000ull; on_exec(0, (void *)(uintptr_t)((edge << 3) | 4));
    on_exec(0, (void *)(uintptr_t)((kva << 3) | 4));
    printf("window: in acc %lu mis %lu (expect 2, 1); hi edge goes to user: acc %lu (expect 1); kernel acc %lu (expect 2)\n", acc[2], mis[2], acc[0], acc[1]);
    tlbn = 4; tlbp = g_new0(uint64_t, 5); tlbs = g_new0(uint64_t, 5); tlbm[0] = tlbm[1] = tlbm[2] = 0;
    for (int r = 0; r < 10; r++) for (uint64_t j = 0; j < 4; j++) access_page(0x10000 + j * 4096 + 8, 0);
    printf("tlb 4 entries, 4 user pages x10: misses %lu (expect 4)\n", tlbm[0]); tlbm[0] = 0; memset(tlbp, 0, 5 * 8); memset(tlbs, 0, 5 * 8);
    for (int r = 0; r < 10; r++) for (uint64_t j = 0; j < 5; j++) access_page(0x10000 + j * 4096, 0);
    printf("tlb 4 entries, 5 user pages x10: misses %lu (expect 50)\n", tlbm[0]); tlbm[0] = 0;
    for (int r = 0; r < 10; r++) for (uint64_t j = 0; j < 8; j++) access_page(0xffffffff80000000ull + j * 4096, 1);
    printf("tlb kernel, 8 x 4 KiB inside one 2 MiB page x10: misses %lu (expect 1)\n", tlbm[1]);
    return 0;
}
