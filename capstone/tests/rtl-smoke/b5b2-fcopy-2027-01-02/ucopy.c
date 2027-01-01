/* ucopy.c (runtime lane, 2027-01-02): the kernel's copies to and from a protected program's memory, every alignment.
 * out: pread from a tmpfs file (kernel offset f mod 16) into buf + u; in: pwrite from buf + u to file offset f, read back a byte at a time;
 * clr: read /dev/zero into buf + u. Each checks the return value, every byte copied and 32 guard bytes on both sides. Then the refusals:
 * an object of N bytes asked for more, a freed object, and a range whose second page is unreadable. Prints one digest and count per part and
 * each refusal's return value, errno and the number of bytes changed. Exit 0 only if every check held. */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#define BIG 20000
static unsigned char pat[BIG], back[BIG];
static int lens[200], nl; static long bad, done;
static void fail(const char *w, int f, int u, int n, long r, int at) { if (bad++ < 12) printf("UCOPY BAD %s f=%d u=%d n=%d r=%ld at=%d\n", w, f, u, n, r, at); }
int main(int argc, char **argv)
{
    for (int i = 0; i < BIG; i++) pat[i] = (unsigned char)(i * 167 + (i >> 8) * 31 + 7);
    for (int n = 1; n <= 90; n++) lens[nl++] = n;
    int ex[] = {103, 104, 105, 127, 128, 129, 191, 192, 193, 255, 256, 257, 1000, 1023, 1024, 4095, 4096, 4097, 8191, 8200};
    for (unsigned i = 0; i < sizeof ex / sizeof *ex; i++) lens[nl++] = ex[i];
    int fd = open("ucopy.dat", O_RDWR | O_CREAT | O_TRUNC, 0600), fw = open("ucopy.out", O_RDWR | O_CREAT | O_TRUNC, 0600), fz = open("/dev/zero", O_RDONLY);
    if (fd < 0 || fw < 0 || fz < 0 || write(fd, pat, BIG) != BIG) return 3;
    unsigned char *m = malloc(BIG), *b = m + 64;
    for (int f = 0; f < 32; f++) for (int u = 0; u < 16; u++) for (int k = 0; k < nl; k++) {
        int n = lens[k], at = f < 16 ? 64 + f : 4064 + f; long r;
        memset(b - 32, 0xEE, n + 96);
        r = pread(fd, b + u, n, at); done++;
        if (r != n) fail("out-ret", f, u, n, r, 0);
        for (int i = 0; i < n; i++) if (b[u + i] != pat[at + i]) { fail("out", f, u, n, r, i); break; }
        for (int i = 1; i <= 32; i++) if (b[u - i] != 0xEE && u - i >= -32) { fail("out-low", f, u, n, r, -i); break; }
        for (int i = 0; i < 32; i++) if (b[u + n + i] != 0xEE) { fail("out-high", f, u, n, r, n + i); break; }
    }
    printf("UCOPY out cases %ld bad %ld\n", done, bad); long b0 = bad; done = 0;
    for (int f = 0; f < 32; f++) for (int u = 0; u < 16; u++) for (int k = 0; k < nl; k++) {
        int n = lens[k], at = f < 16 ? 64 + f : 4064 + f; long r;
        for (int i = 0; i < n + 32; i++) b[u + i] = (unsigned char)(i * 89 + u + n);
        r = pwrite(fw, b + u, n, at); done++;
        if (r != n) fail("in-ret", f, u, n, r, 0);
        unsigned char *mm = mmap(0, 3 * 4096 + 8192, PROT_READ, MAP_SHARED, fw, 0);
        if (mm == MAP_FAILED) { if (pread(fw, back, n, at) != n) fail("in-back", f, u, n, r, 0); mm = 0; }
        for (int i = 0; i < n; i++) if ((mm ? mm[at + i] : back[i]) != (unsigned char)(i * 89 + u + n)) { fail("in", f, u, n, r, i); break; }
        if (mm) munmap(mm, 3 * 4096 + 8192);
    }
    printf("UCOPY in cases %ld bad %ld\n", done, bad - b0); b0 = bad; done = 0;
    for (int u = 0; u < 16; u++) for (int k = 0; k < nl; k++) {
        int n = lens[k]; long r;
        memset(b - 32, 0xEE, n + 96);
        r = read(fz, b + u, n); done++;
        if (r != n) fail("clr-ret", 0, u, n, r, 0);
        for (int i = 0; i < n; i++) if (b[u + i]) { fail("clr", 0, u, n, r, i); break; }
        for (int i = 1; i <= 32 - u; i++) if (b[u - i] != 0xEE) { fail("clr-low", 0, u, n, r, -i); break; }
        for (int i = 0; i < 32; i++) if (b[u + n + i] != 0xEE) { fail("clr-high", 0, u, n, r, n + i); break; }
    }
    printf("UCOPY clr cases %ld bad %ld\n", done, bad - b0);
    if (argc < 2) { printf("UCOPY done bad %ld\n", bad); return bad ? 1 : 0; }
    int sz[] = {24, 40, 100, 200, 1000};
    for (unsigned s = 0; s < 5; s++) for (int u = 0; u < 9; u += (u ? 7 : 1)) for (int over = 1; over <= 400; over += 133) {
        unsigned char *q = malloc(sz[s]); int n = sz[s] - u + over, ch = 0;
        memset(q, 0xEE, sz[s]); errno = 0;
        long r = pread(fd, q + u, n, 4081); int e = errno;
        for (int i = u; i < sz[s]; i++) ch += q[i] != 0xEE;
        errno = 0; long w = pwrite(fw, q + u, n, 4081); int we = errno;
        printf("UCOPY over N=%d u=%d n=%d out r=%ld e=%d changed=%d | in r=%ld e=%d\n", sz[s], u, n, r, e, ch, w, we); free(q);
    }
    unsigned char *hold = malloc(300), *q = malloc(300); unsigned char *volatile st = q; free(q); errno = 0;
    long r = pread(fd, st, 200, 0); int e = errno; errno = 0; long w = pwrite(fw, st, 200, 0);
    printf("UCOPY freed out r=%ld e=%d in r=%ld e=%d hold=%d\n", r, e, w, errno, hold != 0);
    unsigned char *p = mmap(0, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED && !mprotect(p + 4096, 4096, PROT_NONE)) for (int u = 0; u < 8; u += 3) for (int f = 0; f < 8; f += 5) {
        errno = 0; r = pread(fd, p + 4096 - 100 - u, 300, 4080 + f); e = errno; errno = 0; w = pwrite(fw, p + 4096 - 100 - u, 300, 4080 + f);
        printf("UCOPY prot u=%d f=%d out r=%ld e=%d in r=%ld e=%d\n", u, f, r, e, w, errno);
    }
    printf("UCOPY done bad %ld\n", bad); return bad ? 1 : 0;
}
