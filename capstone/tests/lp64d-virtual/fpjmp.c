/* fpjmp.c (compiler lane, 2026-12-09): do setjmp/sigsetjmp and longjmp/siglongjmp preserve fs0-fs11?
 * Under lp64d they are callee-saved, so a jump must bring back the values they held at the setjmp. fpjmp_run
 * (fpjmp-run.S) loads twelve known values, sets the jump, zeroes the registers, checks below that they read zero
 * (the clobber happened), jumps back, and reads them again. Prints "FPJMP <variant> OK" or
 * "FPJMP <variant> FAIL fs<i> <got bits> <want bits>". Built against an lp64 SDK, whose setjmp saves no f register,
 * the comparison must fail: that is the test's positive control. */
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern void fpjmp_run(void *buf, const double *want, double *got, double *mid, int sig);
static jmp_buf jb;
static sigjmp_buf sjb;
static double want[12], got[12], mid[12];

static int check(const char *variant)
{
    for (int i = 0; i < 12; i++) {
        uint64_t m;
        memcpy(&m, &mid[i], 8);
        if (m) { printf("FPJMP %s NOCLOBBER fs%d %016llx\n", variant, i, (unsigned long long)m); return 1; }
    }
    for (int i = 0; i < 12; i++) {
        uint64_t g, w;
        memcpy(&g, &got[i], 8);
        memcpy(&w, &want[i], 8);
        if (g != w) {
            printf("FPJMP %s FAIL fs%d %016llx %016llx\n", variant, i, (unsigned long long)g, (unsigned long long)w);
            return 1;
        }
    }
    printf("FPJMP %s OK\n", variant);
    return 0;
}

int main(void)
{
    int bad = 0;
    for (int i = 0; i < 12; i++) want[i] = 1.25 + i * 3.5;
    memset(mid, 0xff, sizeof mid);
    fpjmp_run(jb, want, got, mid, 0);
    bad |= check("setjmp");
    memset(got, 0, sizeof got);
    memset(mid, 0xff, sizeof mid);
    fpjmp_run(sjb, want, got, mid, 1);
    bad |= check("sigsetjmp");
    printf("FPJMP jmp_buf %zu\n", sizeof(jmp_buf));
    return bad;
}
