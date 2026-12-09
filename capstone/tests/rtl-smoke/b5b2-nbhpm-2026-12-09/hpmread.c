/* hpmread LABEL: print "@@HPM LABEL cycle instret h3 h4 h5 h6 h7 h8" from U mode (Full Sstc HPM probe, runtime lane,
 * 2026-12-02). Freestanding, static, no libc: raw write/exit syscalls. */
typedef unsigned long u64;
static long sys3(long n, long a, long b, long c)
{
	register long a0 asm("a0") = a, a1 asm("a1") = b, a2 asm("a2") = c, a7 asm("a7") = n;
	asm volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a7) : "memory");
	return a0;
}
#define RD(c) ({ u64 v; asm volatile("csrr %0, " #c : "=r"(v)); v; })
static char buf[512];
static int pos;
static void put(const char *s) { while (*s) buf[pos++] = *s++; }
static void num(u64 v)
{
	char t[24]; int i = 0;
	do { t[i++] = '0' + v % 10; v /= 10; } while (v);
	while (i) buf[pos++] = t[--i];
}
void main_c(long argc, char **argv)
{
	u64 v[8];
	v[0] = RD(cycle); v[1] = RD(instret);
	v[2] = RD(hpmcounter3); v[3] = RD(hpmcounter4); v[4] = RD(hpmcounter5);
	v[5] = RD(hpmcounter6); v[6] = RD(hpmcounter7); v[7] = RD(hpmcounter8);
	put("@@HPM "); put(argc > 1 ? argv[1] : "-");
	for (int i = 0; i < 8; i++) { put(" "); num(v[i]); }
	put("\n");
	sys3(64, 1, (long)buf, pos);
	sys3(93, 0, 0, 0);
}
asm(".globl _start\n_start:\n ld a0, 0(sp)\n addi a1, sp, 8\n call main_c\n");
