/* ctl.c (v2): the tag-write model on planted accesses, with QEMU's page-mark and tag queries stubbed. */
#include "twcensus.c"
static uint64_t fpriv; static uint64_t mpages[16]; static int nm; static uint64_t tg[64]; static int nt;
static int f_marked(uint64_t pa) { for (int i=0;i<nm;i++) if (mpages[i]==(pa&~4095ULL)) return 1; return 0; }
static int f_tag(uint64_t pa) { for (int i=0;i<nt;i++) if (tg[i]==(pa&~15ULL)) return 1; return 0; }
static void reset(void) { memset(twc,0,sizeof twc); memset(&cw,0,sizeof cw); memset(&cu,0,sizeof cu); sseen=0; co8=co32=tagfill=twc_fill=twc_inval=ld_marked=st_marked=0; memset(freed,0,sizeof freed); memset(tagwr,0,sizeof tagwr); nm=nt=0; }
static void st(uint64_t pa, int tag) { access(1, pa, 0, tag); }
static void ld(uint64_t pa) { access(0, pa, 0, 0); }
static int fails;
static void chk(const char *what, uint64_t got, uint64_t want) { printf("%-62s got %lu want %lu %s\n", what, (unsigned long)got, (unsigned long)want, got==want?"ok":"FAIL"); fails += got!=want; }
int main(void) {
  privp = &fpriv; q_marked = f_marked; q_tag = f_tag;
  const uint64_t P = 0x80100000ULL;  /* a page: tag byte (P>>4)+TAGBASE is 5 mod 8 */
  chk("tag-word alignment: tagpos(P)", tagpos(P), 5);
  chk("P, P+32 share a word (pos 5..7)", tagword(P+32)==tagword(P), 1);
  chk("P+48 opens the next word", tagword(P+48)==tagword(P)+1, 1);
  reset(); st(P,0); st(P+16,0); ld(P);
  chk("1 unmarked page: plain stores pay no TAG_WR", tagwr[0], 0); chk("1 unmarked page: a load fills nothing", twc_fill, 0);
  reset(); st(P,1); mpages[nm++]=P; tg[nt++]=P;
  chk("2 first tagged store: TAG_FILL", tagfill, 1); chk("2 first tagged store: its own TAG_WR", tagwr[0], 1);
  reset(); mpages[nm++]=P; st(P+64,0); st(P+64,0);
  chk("3 marked, no load: two plain stores both pay (no install)", tagwr[0], 2); chk("3 no fill", twc_fill, 0);
  reset(); mpages[nm++]=P; tg[nt++]=P+48; ld(P+64);              /* word holding P+48..P+160: P+48 tagged */
  chk("4 a load fills the word", twc_fill, 1);
  st(P+64,0); chk("4 plain store to an untagged granule: freed", freed[0], 1);
  st(P+48,0); chk("4 plain store over the tagged granule: TAG_WR", tagwr[0], 1);
  st(P+48,0); chk("4 the same again after the merge: freed", freed[0], 2);
  st(P+48,1); chk("4 a tagged store over it: TAG_WR", tagwr[0], 2);
  ld(P+64); chk("4 a second load hits: no refill", twc_fill, 1);
  reset(); mpages[nm++]=P; st(P+64,0); for(int i=0;i<5;i++) st(P+0x800+i*256,0); st(P+64,0);
  chk("5 two TAG_WRs to one word 6 stores apart: co8", co8, 1); chk("5 co32", co32, 1);
  reset(); mpages[nm++]=P; st(P+64,0); for(int i=0;i<10;i++) st(P+0x800+i*256,0); st(P+64,0);
  chk("5 the same 11 stores apart: co8", co8, 0); chk("5 co32", co32, 1);
  reset(); ld(P); mpages[nm++]=P; ld(P); ld(P+4080); st(P+0x1000,1);
  chk("6 TAG_FILL of the next page invalidates its first word only if shared", twc_inval, 1);
  printf("%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails); return fails != 0;
}
