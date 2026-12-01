#include "icmark.c"
int main(void) {
    sets = 32768 / (16 * 8); lshift = 4; tag = g_new0(uint64_t, sets * ways); stamp = g_new0(uint64_t, sets * ways);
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
    return 0;
}
