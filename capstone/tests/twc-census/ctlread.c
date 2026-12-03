/* ctlread.c: SNAP lines from twcensus.c's own snap() around a planted run, for twcread.py's control. */
#include "twcensus.c"
static uint64_t fpriv;
static int f_marked(uint64_t pa) { return pa >= 0x80100000ULL && pa < 0x80101000ULL; }
static int f_tag(uint64_t pa) { (void)pa; return 0; }
int main(void) {
  privp = &fpriv; q_marked = f_marked; q_tag = f_tag; out = stdout;
  printf("TWCENSUS v2 insns cptag planted\n"); snap("SNAP 1");
  /* 40 stores on the marked page, 4 per word (each TAG_WR: no load, so no TWC entry), then 10 on an unmarked page */
  for (int i = 0; i < 40; i++) access(1, 0x80100000ULL + 0x300 + (i / 4) * 128 + (i % 4) * 16 % 48, 0, 0);
  for (int i = 0; i < 10; i++) access(1, 0x80200000ULL + i * 8, 0, 0);
  insns += 10000; cptag_q += 3; cptag_a += 2;   /* 50 stores in 10,000 instructions: 5 per 1,000 */
  snap("SNAP 2"); return 0;
}
