/* psel: select and pselect in a protected program on the trap route. musl passes pselect6's sixth
 * argument as syscall_arg_t[2] = {mask, _NSIG/8}; select passes {0, _NSIG/8}. Each check depends on
 * the pack being read in the protected layout: a misread size gives EINVAL, a misread mask pointer
 * EFAULT, a mask misread as empty a death in the masked call. A pass ends by SIGUSR1 (exit 138 under sh). */
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <sys/select.h>
int main(void) {
    int fails = 0, pfd[2], r;
    if (pipe(pfd)) { printf("PSEL pipe FAIL\n"); return 1; }
    if (write(pfd[1], "x", 1) != 1) return 2;
    /* 1. select: pack {NULL, 8}; the pipe is readable */
    fd_set rf; FD_ZERO(&rf); FD_SET(pfd[0], &rf);
    struct timeval tv = {0, 0};
    r = select(pfd[0] + 1, &rf, 0, 0, &tv);
    printf("PSEL select %d errno=%d isset=%d\n", r, r < 0 ? errno : 0, FD_ISSET(pfd[0], &rf) ? 1 : 0);
    if (r != 1 || !FD_ISSET(pfd[0], &rf)) fails++;
    /* 2. pselect with a mask, nothing ready: times out with 0 and leaves the mask as it was */
    sigset_t m, old, now; sigemptyset(&m); sigaddset(&m, SIGUSR2);
    memset(&old, 0, sizeof old); memset(&now, 0, sizeof now);   /* the libc may fill only _NSIG/8 bytes */
    sigprocmask(SIG_SETMASK, 0, &old);
    char c; if (read(pfd[0], &c, 1) != 1) return 3;
    FD_ZERO(&rf); FD_SET(pfd[0], &rf);
    struct timespec ts = {0, 10 * 1000 * 1000};
    r = pselect(pfd[0] + 1, &rf, 0, 0, &ts, &m);
    sigprocmask(SIG_SETMASK, 0, &now);
    printf("PSEL pselect-timeout %d errno=%d mask-kept=%d\n", r, r < 0 ? errno : 0, !memcmp(&old, &now, sizeof old));
    if (r != 0 || memcmp(&old, &now, sizeof old)) fails++;
    /* 3. the mask's CONTENT is read and applied, with no handler (the trap route kills a process that
     * catches signals): SIGUSR1 blocked and pending. A call mask holding SIGUSR1 keeps it blocked, so the
     * call times out (a mask misread as empty would deliver it here and kill the process). Then an empty
     * call mask unblocks it for the call, and its default action ends the process: exit by signal 10. */
    sigset_t b; sigemptyset(&b); sigaddset(&b, SIGUSR1); sigprocmask(SIG_BLOCK, &b, 0);
    raise(SIGUSR1);
    FD_ZERO(&rf); FD_SET(pfd[0], &rf);
    r = pselect(pfd[0] + 1, &rf, 0, 0, &(struct timespec){0, 10 * 1000 * 1000}, &b);
    printf("PSEL pselect-masked %d errno=%d\n", r, r < 0 ? errno : 0);
    if (r != 0) fails++;
    printf("PSEL before-unmask fails=%d\n", fails);
    fflush(stdout);
    sigset_t e; sigemptyset(&e);
    FD_ZERO(&rf); FD_SET(pfd[0], &rf);
    r = pselect(pfd[0] + 1, &rf, 0, 0, &(struct timespec){1, 0}, &e);
    printf("PSEL pselect-unmask RETURNED %d errno=%d (expected death by SIGUSR1)\n", r, r < 0 ? errno : 0);
    fails++;
    printf("PSEL done fails=%d\n", fails);
    return fails;
}
