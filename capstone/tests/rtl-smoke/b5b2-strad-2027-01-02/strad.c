/* strad.c (compiler lane, 2027-01-02): driver of the page-straddle entry reproducer (units in units.S, gen.py).
 * strad MODE [N]
 *   cold    set cap, one pass: each entry's first page A unmapped (its 64 KiB window never ran), B mapped and hot
 *   sib     set cap: run the stub on the page before A first (fault-around maps A; A never enters the ITLB), then the unit
 *   atouch  set cap: run the stub at A+0 first (A mapped and in the ITLB; the I$ line of A+0xfc0 cold), then the unit
 *   warm    set cap: pass 1 as cold, then pass 2 over the same units in the same process (the control)
 *   plain   set plain (the straddler is a 4-byte addi t6,t6,1; cincoffsetimm sp follows on B), one pass, A unmapped
 *   broken  set broken (the straddler is a 4-byte nop: sp never drops), each unit's A+0 stub run first as atouch, so A
 *           is mapped and in the ITLB and the missing straddler is the only fault: the check must fire on every unit
 *           (2027-01-02, runtime: a cold broken unit could hit the defect itself and die before the check)
 * Prints STRAD-FAIL for each failing unit, STRAD-PASS per pass and STRAD-END. Output unbuffered, so a trap mid-pass
 * leaves every line printed before it; the trap pc names the unit (unit i = set base + i * 0x20000).
 * Exit 0 if no unit failed, 3 otherwise, 2 on bad usage. */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct ctx { long spd, slot, exp, unit; int *p; int w[40]; };
_Static_assert(offsetof(struct ctx, spd) == 0 && offsetof(struct ctx, slot) == 8 && offsetof(struct ctx, exp) == 16 &&
               offsetof(struct ctx, p) == 32 && offsetof(struct ctx, w) + sizeof(int) * 40 > 124, "gen.py's CTX_* offsets");

extern long strad_base(long set);
extern long strad_run(long caller, struct ctx *c);
extern void strad_touch(long stub);
#ifndef NCAP
#error NCAP, NPLAIN, NBROKEN come from build.sh (the same counts gen.py got)
#endif
enum { STRIDE = 0x20000, S_OFF = 0xe000, A_OFF = 0xf000, CALL_OFF = 0x10180 };

static int pass(const char *mode, long set, const char *sname, int n, int pno, int touch) {
    long base = strad_base(set); int fails = 0;
    for (int i = 0; i < n; i++) {
        struct ctx c; memset(&c, 0, sizeof c); c.p = &c.w[3]; c.w[3] = 11; c.unit = i;
        long u = base + (long)i * STRIDE;
        if (touch) strad_touch(u + touch);
        long m = strad_run(u + CALL_OFF, &c);
        if (m) { fails++; printf("STRAD-FAIL mode=%s set=%s pass=%d unit=%d mask=%#lx spd=%ld slot=%#lx exp=%#lx\n",
                                 mode, sname, pno, i, m, c.spd, c.slot, c.exp); }
    }
    printf("STRAD-PASS mode=%s set=%s pass=%d units=%d fail=%d\n", mode, sname, pno, n, fails);
    return fails;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) { printf("usage: strad cold|sib|atouch|warm|plain|broken [N]\n"); return 2; }
    const char *m = argv[1]; int lim = argc > 2 ? atoi(argv[2]) : 1 << 30, f = 0;
#define N(x) ((x) < lim ? (x) : lim)
    printf("STRAD-BEGIN mode=%s cap=%d plain=%d broken=%d base=%#lx\n", m, NCAP, NPLAIN, NBROKEN, strad_base(0));
    if (!strcmp(m, "cold")) f = pass(m, 0, "cap", N(NCAP), 1, 0);
    else if (!strcmp(m, "sib")) f = pass(m, 0, "cap", N(NCAP), 1, S_OFF);
    else if (!strcmp(m, "atouch")) f = pass(m, 0, "cap", N(NCAP), 1, A_OFF);
    else if (!strcmp(m, "warm")) { f = pass(m, 0, "cap", N(NCAP), 1, 0); f += pass(m, 0, "cap", N(NCAP), 2, 0); }
    else if (!strcmp(m, "plain")) f = pass(m, 1, "plain", N(NPLAIN), 1, 0);
    else if (!strcmp(m, "broken")) f = pass(m, 2, "broken", N(NBROKEN), 1, A_OFF);   /* A mapped and in the ITLB first */
    else { printf("unknown mode %s\n", m); return 2; }
    printf("STRAD-END mode=%s fail=%d\n", m, f);
    return f ? 3 : 0;
}
