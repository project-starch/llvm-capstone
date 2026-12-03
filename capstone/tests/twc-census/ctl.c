/* ctl.c: the census logic on planted streams (links twcensus.c's static functions; plugin API calls unused). */
#include "twcensus.c"
static void reset(void) { memset(ring,0,sizeof ring); seen=0; memset(h8,0,sizeof h8); memset(h32,0,sizeof h32); memset(runh,0,sizeof runh); runlen=0; }
static void show(const char *n) { printf("%s seen=%lu h8:", n, (unsigned long)seen); for(int i=0;i<9;i++) if(h8[i]) printf(" [%d]=%lu",i,(unsigned long)h8[i]); printf(" h32:"); for(int i=0;i<33;i++) if(h32[i]) printf(" [%d]=%lu",i,(unsigned long)h32[i]); printf(" run:"); for(int i=0;i<=RUNMAX;i++) if(runh[i]) printf(" [%d]=%lu",i,(unsigned long)runh[i]); printf(" open=%lu\n",(unsigned long)runlen); }
int main(void) {
  reset(); for (int i=0;i<100;i++) census(0x1000); show("A same-word x100 (expect h8[1]=93 h32[1]=69, no closed run, open=100)");
  reset(); for (int i=0;i<100;i++) census(i&1 ? 0x1000 : 0x1080); show("B alternate 2 words x100 (expect h8[2]=93 h32[2]=69 run[1]=99)");
  reset(); for (int i=0;i<100;i++) census((uint64_t)(i%32)<<7); show("C cycle 32 words x100 (expect h8[8]=93 h32[32]=69 run[1]=99)");
  reset(); for (int i=0;i<160;i++) census((uint64_t)i*8); show("D sequential 8-byte x160 (expect run[16]=9 open=16; h8 [1]=90 [2]=63 (window start mod 16 <= 8 for 1 word); h32 [2]=9 [3]=120 (start mod 16 == 0 for 2))");
  reset(); for (int i=0;i<200;i++) census(i<100 ? 0x1000 : 0x2000+(uint64_t)i*128); show("E run 100 then 100 distinct (expect run[64]=1 i.e. >=RUNMAX, run[1]=99)");
  return 0;
}
