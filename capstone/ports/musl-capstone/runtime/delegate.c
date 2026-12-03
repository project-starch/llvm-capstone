#ifdef CAPSTONE_RUNTIME_TRAP
/* Protected tasks issue Linux calls directly with their original references. */
#include <errno.h>
#include <sys/syscall.h>
#include <syscall_arch.h>
#include <signal.h>
#include "ksigaction.h"
long __capstone_native_syscall(long, void *, void *, void *, void *, void *, void *);

/* RISC-V Linux uses 8-byte addresses in these structures. Only registration
 * is supported. The kernel refuses caught delivery for protected tasks. */
struct linux_sigaction {
    unsigned long handler, flags, mask;
};
struct linux_sigaltstack {
    unsigned long sp;
    int flags;
    unsigned long size;
};

static long trap_sigaction(void *sig, const struct k_sigaction *act,
                           struct k_sigaction *old, void *size)
{
    struct linux_sigaction in, out;
    if (act) {
        in.handler = (unsigned long)act->handler;
        in.flags = act->flags;
        __builtin_memcpy(&in.mask, act->mask, sizeof in.mask);
    }
    long r = __capstone_native_syscall(SYS_rt_sigaction, sig,
        act ? &in : 0, old ? &out : 0, size, 0, 0);
    if (!r && old) {
        /* Code addresses use ordinary jalr in the trap ABI. */
        old->handler = (void (*)(int))out.handler;
        old->flags = out.flags;
        __builtin_memcpy(old->mask, &out.mask, sizeof out.mask);
    }
    return r;
}

/* Retain each thread's registered stack reference so a query does not
 * manufacture a pointer from an address. Caught delivery remains deferred. */
static __thread void *trap_altstack;
static long trap_sigaltstack(const stack_t *ss, stack_t *old)
{
    struct linux_sigaltstack in, out;
    void *next = ss ? ss->ss_sp : 0;
    int disable = ss && (ss->ss_flags & SS_DISABLE);
    if (ss) {
        in.sp = (unsigned long)ss->ss_sp;
        in.flags = ss->ss_flags;
        in.size = ss->ss_size;
    }
    long r = __capstone_native_syscall(SYS_sigaltstack,
        ss ? &in : 0, old ? &out : 0, 0, 0, 0, 0);
    if (!r) {
        if (old) {
            old->ss_sp = out.flags & SS_DISABLE ? 0 : trap_altstack;
            old->ss_flags = out.flags;
            old->ss_size = out.size;
        }
        if (ss) trap_altstack = disable ? 0 : next;
    }
    return r;
}

long __capstone_linux_syscall(long n, void *a, void *b, void *c,
                            void *d, void *e, void *f)
{
    /* These need thread, signal or opaque-value support in a later step.
     * Refuse them before passing a layout that the kernel cannot yet read. */
    switch (n) {
    case SYS_rt_sigaction:
        return trap_sigaction(a, b, c, d);
    case SYS_sigaltstack:
        return trap_sigaltstack(a, b);
    case SYS_brk: case SYS_clone: case SYS_execve:
    case SYS_rt_sigreturn: case SYS_rt_sigtimedwait: case SYS_rt_sigqueueinfo:
    case SYS_rt_tgsigqueueinfo: case SYS_timer_create: case SYS_mq_notify:
    case SYS_epoll_ctl: case SYS_epoll_pwait:
        return -ENOSYS;
    }
    return __capstone_native_syscall(n, a, b, c, d, e, f);
}

/* Cancellation is deferred with threads. Keep the cancellation entry's
 * pointer arguments intact even in single-threaded stdio. */
long __syscall_cp_asm(volatile int *cancel, void *n, void *a, void *b,
                     void *c, void *d, void *e, void *f)
{
    (void)cancel;
    return __capstone_linux_syscall((long)n, a, b, c, d, e, f);
}
#else
/* The delegated syscall stub: musl's syscall entry in every application.
 *
 * Every Linux call becomes one entry in the entry region and one yield. Pointer
 * arguments are copied into the exchange region and cross as offsets; nothing
 * that names domain memory ever leaves the domain. The launcher runs the real
 * syscall and writes the result back. The three exception groups never cross:
 * memory is the domain allocator's, processes are not this branch's, signals
 * are a table here and a mask there. See docs/plans/delegation-abi.md.
 */
#include "capstone/delegate.h"
#include "capstone/spawn.h"
#include "capstone/msghdr.h"
#include <sys/epoll.h>
#include <sys/socket.h>
#include "capstone/launch.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/select.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <signal.h>
#include <time.h>
#include <capstone/lock.h>

typedef void *syscall_arg_t;
/* Integers travel in pointer-typed argument slots, as musl's syscall_arch.h
   states; the casts are the port's convention, not an accident. */
#pragma clang diagnostic ignored "-Wint-to-void-pointer-cast"
#pragma clang diagnostic ignored "-Wvoid-pointer-to-int-cast"
#pragma clang diagnostic ignored "-Wcapstone-pointer-roundtrip"
extern void __capstone_yield(void);
extern int __capstone_at_exit(int status);
void __capstone_hc_note_unserved(long n);
void __capstone_hc_note_noop(long n);
void __capstone_hc_report_unserved(void);
long __capstone_delegate_spawn(const void *block, unsigned long bytes);
const struct capstone_launch_task *__capstone_launch_task(void);
/* signals.c */
struct k_sigaction;
void __capstone_signals_regions(void *meta, unsigned long bytes);
int __capstone_signals_hint(void);
void __capstone_signals_take(void);
void __capstone_signals_deliver(void);
void __capstone_sigmask_note(int how, uint64_t m);
long __capstone_sigaction(int sig, const struct k_sigaction *new, struct k_sigaction *old);
long __capstone_sigprocmask(int how, const sigset_t *set, sigset_t *old, unsigned long size);
long __capstone_sigaltstack(const stack_t *ss, stack_t *old);
void __capstone_siginfo_translate(const unsigned char *raw, int sig, siginfo_t *si);
static int dl_buffer_ok(const void *buffer, size_t bytes, unsigned rights);

/* Answered without a round, from the launch record (see launch.h): the task's
 * identity, which cannot change under a domain, and the two clocks as rdtime
 * since the launcher read them, the way a vDSO answers. Neither invents state:
 * the values are Linux's, read once by the task itself. Every other clock, and
 * everything when the record is missing, is a round. */
static int dl_clock(long clock, struct timespec *ts) {
  const struct capstone_launch_task *t = __capstone_launch_task();
  uint64_t base, now, elapsed, ns;
  if (!t || !t->ticks_per_second || !ts)
    return 0;
  if (!dl_buffer_ok(ts, sizeof *ts, 2))
    return 0;  /* the shaped syscall path returns EFAULT */
  switch (clock) {
  case CLOCK_REALTIME: case CLOCK_REALTIME_COARSE:
    base = t->realtime_ns;
    break;
  case CLOCK_MONOTONIC: case CLOCK_MONOTONIC_COARSE: case CLOCK_MONOTONIC_RAW:
  case CLOCK_BOOTTIME:
    base = t->monotonic_ns;
    break;
  default:
    return 0;
  }
  __asm__ volatile("rdtime %0" : "=r"(now));
  elapsed = now - t->ticks;
  ns = base + elapsed / t->ticks_per_second * 1000000000u +
       elapsed % t->ticks_per_second * 1000000000u / t->ticks_per_second;
  ts->tv_sec = (time_t)(ns / 1000000000u);
  ts->tv_nsec = (long)(ns % 1000000000u);
  return 1;
}

int __capstone_context_tid(void);   /* tls.c: the calling context's */
long __capstone_set_tid_address(volatile int *word);   /* context.c */
static __thread void *dl_robust_head;
static __thread size_t dl_robust_len;
long __capstone_thread_exit(int status);    /* context.c */
static long dl_identity(long n, long *answer) {
  const struct capstone_launch_task *t = __capstone_launch_task();
  if (!t || !t->pid)
    return 0;
  switch (n) {
  case SYS_getpid: *answer = t->pid; return 1;
  case SYS_gettid: *answer = __capstone_context_tid(); return 1;
  case SYS_getppid: *answer = t->ppid; return 1;
  case SYS_getuid: *answer = t->uid; return 1;
  case SYS_geteuid: *answer = t->euid; return 1;
  case SYS_getgid: *answer = t->gid; return 1;
  case SYS_getegid: *answer = t->egid; return 1;
  default: return 0;
  }
}

/* The transport of the calling context: its entry block and exchange region.
   Per context, in its TLS block (docs/plans/delegation-threads.md): the first
   context installs transport 0 when the regions arrive, a further context the
   transport its creator reserved, before its first delegated call. A context
   without one gets -EIO from every call. */
#ifdef CAPSTONE_RUNTIME_VIRTUAL
struct dl_transport {
  volatile struct capstone_delegate_entry *entry;
  char *exchange;
  size_t capacity, used;
  uint64_t status;
  volatile uintptr_t wire_owner;
  unsigned wire_depth;
};
static struct dl_transport default_transport;
static __thread struct dl_transport *private_transport;
/* The TLS read sits in a call of its own. llvm.threadlocal.address is speculatable, so with the read inline the
   compiler hoists its cincoffset tp / shrink / ldc above the tp test, and a call made before musl has set up tp
   traps at the shrink (cause 24; the mapping-hwm TEST_LOG images, 2026-11-22). A call is never speculated.
   The same holds for any __thread access behind a test in code a pre-TLS call can reach: that the
   set_robust_list cases' TLS words stay inside their cases is a property of the llvm-c4 -O1 object (checked
   2026-11-22), not of the source; give such an access this shape too. */
__attribute__((noinline)) static struct dl_transport *dl_private(void) { return private_transport; }
static struct dl_transport *dl_transport(void) {
  void *tp;
  __asm__ volatile("movc %0, tp" : "=r"(tp));
  if (!tp) return &default_transport;
  struct dl_transport *p = dl_private();
  return p ? p : &default_transport;
}
int __capstone_delegate_has_private_transport(void *target_tp) {
  if (!target_tp) return 0;
  void *tp;
  __asm__ volatile("movc %0, tp" : "=r"(tp));
  /* Local-exec TLS has the same offset in every live thread. Preserve the
   * supplied TLS capability when locating its transport slot; inspecting
   * only our own TLS would miss a different pthread's held transport. */
  intptr_t offset = __builtin_capstone_cap_get_cursor(&private_transport) -
                    __builtin_capstone_cap_get_cursor(tp);
  struct dl_transport **slot = (void *)((char *)target_tp + offset);
  return *slot != NULL;
}
#define dl_entry (dl_transport()->entry)
#define dl_exchange (dl_transport()->exchange)
#define dl_capacity (dl_transport()->capacity)
#define dl_used (dl_transport()->used)
#define dl_status (dl_transport()->status)
#define dl_wire_owner (dl_transport()->wire_owner)
#define dl_wire_depth (dl_transport()->wire_depth)
#else
static __thread volatile struct capstone_delegate_entry *dl_entry;
static __thread char *dl_exchange;
static __thread size_t dl_capacity, dl_used;
static __thread uint64_t dl_status;
#endif

/* Argument marshalling record for one call. */
struct dl_slot {
  void *domain;      /* the caller's buffer, or NULL */
  uint64_t offset;   /* where it went in the exchange region */
  size_t bytes;
  unsigned char copy_back;
};

/* Keep the checked pointer and its copy-back coordinates together. Allocate
 * only as many records as the validated vector needs, including for messages;
 * a one-element call must not reserve 1024 capability slots on the stack. */
struct dl_iov_slot {
  void *base;
  uint64_t offset;
  size_t bytes;
};

static size_t cap_bytes(void *cap) {
  return (size_t)(__builtin_capstone_cap_get_end(cap) -
                  __builtin_capstone_cap_get_cursor(cap));
}

/* LCC's type selector is total even on an untagged value. The tag builtin
 * collapses all capability types to one bit, so it cannot reject a REV or a
 * sealed handle before the permission and bounds selectors are used. READ is
 * bit 2, WRITE bit 1 in the Capstone permission field. This checks the
 * requested span; the actual copy still uses the original capability and
 * checks liveness at each access. */
static int dl_buffer_ok(const void *buffer, size_t bytes, unsigned rights) {
  unsigned long type, base, cursor, end, perms;
  if (!bytes)
    return 1;
  __asm__ volatile(".insn r 0x5b, 0x1, 0x04, %0, %1, x1"
                   : "=r"(type) : "r"(buffer));
  if (type != 0 && type != 1)  /* LINEAR or NONLINEAR data */
    return 0;
  base = __builtin_capstone_cap_get_base((void *)buffer);
  end = __builtin_capstone_cap_get_end((void *)buffer);
  cursor = __builtin_capstone_cap_get_cursor((void *)buffer);
  perms = __builtin_capstone_cap_get_perm((void *)buffer);
  return (perms & rights) == rights && base <= cursor && cursor <= end &&
         bytes <= end - cursor;
}

static unsigned dl_rights(unsigned kind) {
  switch (kind) {
  case CAPSTONE_ARG_IN: case CAPSTONE_ARG_OPT_IN: return 4;
  case CAPSTONE_ARG_OUT: case CAPSTONE_ARG_OPT_OUT: return 2;
  default: return 6;  /* INOUT */
  }
}

#ifdef CAPSTONE_RUNTIME_VIRTUAL
/* Serialize each transport through copy-back and signal delivery. POSIX
 * children install private transports; explicit contexts may share the main
 * TLS and default transport. Sharing a pthread's private TLS is rejected at
 * context creation. Nested signal handlers may enter recursively.
 *
 * THE OWNER'S IDENTITY IS THE CURSOR OF gp. The lock needs a value that differs
 * between any two live contexts and stays the same within one, across a nested
 * handler and an alternate signal stack. The TLS pointer is no such value
 * (explicit contexts may share TLS, and with it this transport), nor is the
 * stack (an alternate signal stack is another one). gp is: it is a register,
 * so every context has its own, saved and restored with its other registers at
 * every escape; no handler, stack switch, setjmp or longjmp changes it
 * (setjmp.S saves neither gp nor tp); and its cursor is free, because the
 * gp-free codegen of the virtual profile sets the cursor of every gp-derived
 * capability ABSOLUTELY (SCC, CapstoneExpandPseudoInsts.cpp expandCapGlobalBase)
 * and never reads gp's own. So each context carries its identity in gp's cursor,
 * kept inside gp's bounds, where a compressed capability can represent it:
 *
 *   the first context     gp.base               (set here, when the regions arrive)
 *   a further context     gp.base + 16 k, k in 1..63, one of the slots below,
 *                         chosen by its creator in its start frame (thread.c) and
 *                         given back right before its final exit (thread.c, pthread.c;
 *                         code that ends a context with the raw exit services itself
 *                         calls __capstone_context_identity_release first, or the slot
 *                         stays taken: after 63 such exits contexts take the service)
 *   no slot free          gp.base + 16 * 64: this context asks the launcher
 *                         (CV_SERVICE_THREAD_SELF) on each acquisition, as every
 *                         context did before, with bit 63 set so that the answer
 *                         can never equal a cursor (an Sv39 address)
 *
 * Reading it is a register read, not a service exit: before this, every
 * delegated system call cost two exits, CV_SERVICE_THREAD_SELF and the delegate
 * round itself. The identity is the domain's own, as the lock is: the launcher
 * validates every request it serves whatever the lock does, so a context that
 * forged another's identity could corrupt only its own process's transport. */
#define DL_IDENTITY_SLOTS 64   /* slot 0: the first context; 1..63: further contexts */
static volatile uint64_t dl_identity_taken = 1;   /* bit k: slot k is in use */
static void *dl_gp(void) {
  void *gp;
  __asm__ volatile("movc %0, gp" : "=r"(gp));
  return gp;
}
static uintptr_t dl_wire_identity(void) {
  void *gp = dl_gp();
  uintptr_t cursor = __builtin_capstone_cap_get_cursor(gp);
  if (cursor - __builtin_capstone_cap_get_base(gp) != DL_IDENTITY_SLOTS * 16)
    return cursor;
  extern long __capstone_vm_thread_self(void);
  return (uintptr_t)1 << 63 | (uintptr_t)__capstone_vm_thread_self();
}
/* The first context's identity: gp's cursor moves from the launcher's (the entry point) to
 * gp's base. Before any delegated call and before any further context exists. */
static void dl_identity_first(void) {
  uintptr_t base = __builtin_capstone_cap_get_base(dl_gp());
  __asm__ volatile("scc gp, gp, %0" : : "r"(base) : "memory");
}
/* For a new context's start frame: the cursor its gp starts with. A slot is free once the
 * context that held it has given it back, which it does after its last delegated call. */
uintptr_t __capstone_context_identity_take(void) {
  void *gp = dl_gp();
  uintptr_t base = __builtin_capstone_cap_get_base(gp);
  /* gp covers the whole image, text and data, so this never fails for a linked program; a gp
     too short for the slots gives no identity, and the create fails (EAGAIN). */
  if (__builtin_capstone_cap_get_end(gp) - base < (DL_IDENTITY_SLOTS + 1) * 16)
    return 0;
  uint64_t taken = __atomic_load_n(&dl_identity_taken, __ATOMIC_RELAXED);
  for (;;) {
    if (!~taken)
      return base + DL_IDENTITY_SLOTS * 16;
    unsigned k = (unsigned)__builtin_ctzll(~taken);
    if (__atomic_compare_exchange_n(&dl_identity_taken, &taken, taken | (uint64_t)1 << k, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
      return base + 16 * k;
  }
}
/* A slot taken for a context that was never created, or that of the calling context, which
 * makes no delegated call after this (its next step is its exit service). */
void __capstone_context_identity_give(uintptr_t identity) {
  uintptr_t slot = (identity - __builtin_capstone_cap_get_base(dl_gp())) / 16;
  /* A handler can exit while a delegated round still owns the shared wire.
   * Quarantine that slot: recycling it would let an unrelated context enter
   * through the recursive-owner path. This does not unwind abandoned rounds. */
  if (__atomic_load_n(&default_transport.wire_owner, __ATOMIC_ACQUIRE) == identity)
    return;
  if (slot && slot < DL_IDENTITY_SLOTS && !(identity & 15))
    __atomic_fetch_and(&dl_identity_taken, ~((uint64_t)1 << slot), __ATOMIC_RELEASE);
}
void __capstone_context_identity_release(void) {
  __capstone_context_identity_give(__builtin_capstone_cap_get_cursor(dl_gp()));
}
static void dl_wire_acquire(void) {
  uintptr_t identity = dl_wire_identity();
  if (__atomic_load_n(&dl_wire_owner, __ATOMIC_ACQUIRE) == identity) {
    ++dl_wire_depth;
    return;
  }
  uintptr_t vacant = 0;
  while (!__atomic_compare_exchange_n(&dl_wire_owner, &vacant, identity, 0,
                                      __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
    vacant = 0;
    __asm__ volatile("" ::: "memory");
  }
  dl_wire_depth = 1;
}
static void dl_wire_release(void) {
  if (--dl_wire_depth == 0)
    __atomic_store_n(&dl_wire_owner, 0, __ATOMIC_RELEASE);
}

#else
static void dl_wire_acquire(void) {}
static void dl_wire_release(void) {}
#endif

/* posix_spawn's and execve's one request block (capstone/lock.h, Q6). */
volatile int __capstone_spawn_lock;

/* The two regions every transport is cut from, for the whole application:
   META blocks of CAPSTONE_DELEGATE_META_BYTES and exchange slices of equal
   size, transport i at i times the block size in both. */
static char *dl_meta_region, *dl_data_region;
static size_t dl_transports, dl_slice_bytes;
/* The park table after the last META block: one generation word per bucket,
   written only by the launcher. */
static volatile uint64_t *dl_park_gen;

/* Install transport `index` for the calling context: bounded capabilities to
   its entry block and its exchange slice. -1 when there is no such transport. */
static int dl_install(size_t index) {
  if (index >= dl_transports)
    return -1;
  char *meta = dl_meta_region + index * CAPSTONE_DELEGATE_META_BYTES;
  char *data = dl_data_region + index * dl_slice_bytes;
  dl_entry = (volatile struct capstone_delegate_entry *)__builtin_capstone_cap_shrink(
      meta, meta, meta + CAPSTONE_DELEGATE_META_BYTES);
  dl_exchange = __builtin_capstone_cap_shrink(data, data, data + dl_slice_bytes);
  dl_capacity = dl_slice_bytes > 0x40000000u ? 0x40000000u : dl_slice_bytes;
  return 0;
}

/* The first context, when the launcher's regions have arrived: record them and
   take transport 0, whose META block also carries the signal handover. The
   transports are cut by the sizes this image declared (application.c): a
   region's capability may cover more, and one that covers less leaves the
   application without transports. */
void __capstone_application_transports(unsigned long *count, unsigned long *exchange_bytes);
void __capstone_delegate_regions(void *meta, void *exchange) {
#ifdef CAPSTONE_RUNTIME_VIRTUAL
  dl_identity_first();
  dl_entry = meta;
  dl_exchange = exchange;
  dl_capacity = exchange ? cap_bytes(exchange) : 0;
  if (dl_capacity > 0x40000000u) dl_capacity = 0x40000000u;
  __capstone_signals_regions(meta, meta ? cap_bytes(meta) : 0);
#else
  unsigned long count, slice;
  __capstone_application_transports(&count, &slice);
  dl_meta_region = meta;
  dl_data_region = exchange;
  dl_transports = count;
  dl_slice_bytes = slice;
  if (!meta || !exchange ||
      cap_bytes(meta) < count * CAPSTONE_DELEGATE_META_BYTES + CAPSTONE_PARK_BYTES ||
      cap_bytes(exchange) / slice < count)
    dl_transports = 0;
  if (dl_transports) {
    char *table = (char *)meta + count * CAPSTONE_DELEGATE_META_BYTES;
    dl_park_gen = (volatile uint64_t *)__builtin_capstone_cap_shrink(table, table,
                                                                     table + CAPSTONE_PARK_BYTES);
  }
  if (dl_install(0)) {
    dl_entry = 0;
    dl_exchange = 0;
    dl_capacity = 0;
    __capstone_signals_regions(0, 0);
    return;
  }
  __capstone_signals_regions((void *)dl_entry, CAPSTONE_DELEGATE_META_BYTES);
#endif
}

/* A further context, at its first entry: the transport its creator reserved,
   and with it the context's signal handover block (B8). */
void __capstone_signals_attach(void *meta);
int __capstone_delegate_transport(unsigned long index) {
  if (index == 0 || dl_install(index))
    return -1;
  __capstone_signals_attach((void *)dl_entry);
  return 0;
}

#ifdef CAPSTONE_RUNTIME_VIRTUAL
void __capstone_delegate_thread_attach(void *state, void *entry, void *exchange, void *signals) {
  private_transport = state;
  dl_entry = entry;
  dl_exchange = exchange;
  dl_capacity = cap_bytes(exchange);
  extern void __capstone_signals_thread_attach(void *, void *);
  __capstone_signals_thread_attach(signals, entry);
}
/* The calling context gives its transport back (virtual/pthread.c, before the blocks are
 * freed and unmapped): from here on its calls go through the process transport, as those of a
 * context that never had one of its own (a raw virtual thread), never through freed state. */
void __capstone_delegate_thread_detach(void) { private_transport = NULL; }
size_t __capstone_delegate_thread_state_size(void) { return sizeof(struct dl_transport); }
#endif

int __capstone_delegate_ready(void) {
  return dl_entry && dl_exchange && cap_bytes((void *)dl_entry) >= sizeof *dl_entry;
}

/* Copies between the caller's memory and the exchange region are DATA copies,
 * never the libc's memcpy: that one moves aligned 16-byte slots as
 * capabilities, tag included, and a buffer that held a pointer before a call
 * (an uninitialized struct on a stack that held one, pymalloc's free list)
 * would carry its tag into the region; the launcher's stores change the
 * bytes but capstone-qemu keeps the granule's tag, and the copy back would
 * load the old pointer instead of what the kernel wrote (CPython's recv_fds
 * and inet-dgram, 2026-09-30). Eight-byte integer moves neither carry nor
 * keep a tag. The runtime is built with -fno-builtin, so this stays a loop.
 *
 * Plain data built on the stack and handed on (the entry, a wire pair, a
 * msghdr) goes through here too, for a second reason found on silicon
 * (caplifive_supcall_715bdd1fe, B0.7, 2026-10-04). The libc memcpy's 128-bit
 * granule copy of a pair just written by two `sd`s delivered the HIGH word as
 * 0 with the low word intact: iov[1]'s length of `{offset, len}`, built as
 * `uint64_t wire[2]`, arrived as 0 while iov[0]'s 50 survived, and musl retried
 * a 1-byte write against a 0-length descriptor until the stream corrupted. The
 * idiom is ISSUES R-29's family: the RTL lane reproduced it in simulation
 * (2026-10-05). While the pair is still in the write buffer, a 128-bit load
 * takes its high half from the `user` lanes, which a plain store forwards as 0;
 * an 8-byte `ld` of the same word reads correctly. 8-byte moves made the stream
 * byte-exact on two boots. */
/* The word moves as one ld and one sd. `__builtin_memcpy(&word, s, 8)` from an
   unsigned char pointer carries no alignment, and the backend lowered it to
   eight lbu with shifts: 30 instructions per word on every delegated read and
   write (538.imagick_r's output alone, 864 KB, cost 3.3M instruction attempts
   here). A typed load of an address the head loop aligned is one ld. */
typedef uint64_t __attribute__((__may_alias__)) dl_word;

static void dl_bytes(void *dst, const void *src, size_t n) {
  unsigned char *d = dst;
  const unsigned char *s = src;
  size_t dc = __builtin_capstone_cap_get_cursor(d), sc = __builtin_capstone_cap_get_cursor((void *)s);
  if (!((dc ^ sc) & 7)) {   /* equally aligned: a short head, then whole words */
    while (n && (dc & 7)) { *d++ = *s++; --n; ++dc; }
    while (n >= 8) {
      dl_word word = *(const dl_word *)s;   /* an 8-byte load and store, never a capability */
      *(dl_word *)d = word;
      d += 8; s += 8; n -= 8;
    }
  }
  while (n) { *d++ = *s++; --n; }   /* unequal alignment, or the tail */
}

/* Offset 0 means NULL for an optional buffer, so no buffer ever lives there:
   the first 16 bytes of the exchange region stay unused. */
#define DL_FIRST 16
/* A call's attempt starts with no round made: a loop that ends before its
   round never sees an earlier round's RETRY. */
static void dl_reset(void) { dl_used = DL_FIRST; dl_status = CAPSTONE_ROUND_DONE; }

static int dl_alloc(size_t bytes, uint64_t *offset) {
  size_t aligned = (dl_used + 15) & ~(size_t)15;
  if (aligned > dl_capacity || bytes > dl_capacity - aligned)
    return -1;
  *offset = aligned;
  dl_used = aligned + bytes;
  return 0;
}

/* One round trip. args are already offsets where the shape says so. The
 * events the launcher published are taken here; they run in dl_settle, once
 * the caller has its output data back and the exchange region is free. */
static long dl_round(uint64_t nr, const uint64_t args[CAPSTONE_DELEGATE_ARGS]) {
  struct capstone_delegate_entry e;
  if (capstone_delegate_pack(&e, nr, args)) {
    dl_status = CAPSTONE_ROUND_DONE;
    return -EINVAL;
  }
  dl_bytes((void *)dl_entry, &e, sizeof e);
#ifdef CAPSTONE_RUNTIME_VIRTUAL
  extern void __capstone_vm_delegate_transport(void *, void *, size_t);
  __capstone_vm_delegate_transport((void *)dl_entry, dl_exchange, dl_capacity);
#else
  __capstone_yield();
#endif
  dl_status = dl_entry->status;
  __capstone_signals_take();
  /* A RETRY round has no result of its own. When it is not issued again (a
     cancellation point whose thread is being cancelled, below), the call was
     interrupted. */
  return dl_status == CAPSTONE_ROUND_RETRY ? -EINTR : (long)dl_entry->result;
}

/* signals.c: cancellation points */
void __capstone_cp_result(void);
int __capstone_cp_cancelled(void);
int __capstone_cp_enter(void);
int __capstone_cp_leave(int saved);
int __capstone_cp_pause(void);

/* After a call's round, once its data is safe: deliver, and say whether the
 * call must be issued again because it has no result yet. A cancellation
 * point is not: its thread's cancellation handler abandoned it. */
static int dl_settle(void) {
  int retry = dl_status == CAPSTONE_ROUND_RETRY;
  if (!retry)
    __capstone_cp_result();
  __capstone_signals_deliver();
  if (retry && __capstone_cp_cancelled())
    return 0;
  return retry;
}

/* The same for the runtime's own requests (SIGPOLL, SIGDONE, ...), made
 * inside a call and never its result. */
static int dl_settle_own(void) {
  int retry = dl_status == CAPSTONE_ROUND_RETRY;
  __capstone_signals_deliver();
  return retry;
}

/* Runtime requests with integer arguments only. */
long __capstone_delegate_ints4(uint64_t nr, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
  uint64_t args[CAPSTONE_DELEGATE_ARGS] = {a, b, c, d, 0, 0};
  long r;
  if (!__capstone_delegate_ready())
    return -EIO;
  dl_wire_acquire();
  do {
    dl_reset();
    r = dl_round(nr, args);
  } while (dl_settle_own());
  dl_wire_release();
  return r;
}

long __capstone_delegate_ints(uint64_t nr, uint64_t a, uint64_t b, uint64_t c) {
  return __capstone_delegate_ints4(nr, a, b, c, 0);
}

static long dl_string(const char *s, uint64_t *offset) {
  size_t n, available;
  if (!s)
    return -EFAULT;
  if (!dl_buffer_ok(s, 1, 4))
    return -EFAULT;
  available = cap_bytes((void *)s);
  n = strnlen(s, available);
  if (n == available)
    return -EFAULT;
  ++n;
  if (dl_alloc(n, offset))
    return -ENAMETOOLONG;
  dl_bytes(dl_exchange + *offset, s, n);
  return 0;
}

/* Buffers whose length is another argument are clamped to what fits: a short
 * read, write or listing is a result every caller already handles. */
static long dl_call_once(const struct capstone_delegate_shape *s, uint64_t nr,
                         syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS]) {
  uint64_t args[CAPSTONE_DELEGATE_ARGS];
  struct dl_slot slots[CAPSTONE_DELEGATE_ARGS] = {{0}};
  long result;
  dl_status = CAPSTONE_ROUND_DONE;
  dl_reset();
  dl_entry->nr = nr; /* named in a fault record if the copy below faults */
  for (unsigned i = 0; i < CAPSTONE_DELEGATE_ARGS; ++i)
    args[i] = (uint64_t)(unsigned long)raw[i];
  /* Two passes: a buffer whose length is a word in the region needs the word
     placed first. */
  for (unsigned pass = 0; pass < 2; ++pass)
   for (unsigned i = 0; i < s->argc; ++i) {
    const struct capstone_delegate_arg *a = &s->args[i];
    size_t bytes;
    int optional = a->kind == CAPSTONE_ARG_OPT_IN || a->kind == CAPSTONE_ARG_OPT_OUT ||
                   a->kind == CAPSTONE_ARG_OPT_INOUT;
    int word = a->length == CAPSTONE_LEN_WORD;
    if (a->kind == CAPSTONE_ARG_INT || word != (pass == 1))
      continue;
    if (a->kind == CAPSTONE_ARG_STR || a->kind == CAPSTONE_ARG_OPT_STR) {
      if (a->kind == CAPSTONE_ARG_OPT_STR && !raw[i]) { args[i] = 0; continue; }
      long rc = dl_string((const char *)raw[i], &args[i]);
      if (rc)
        return rc;
      continue;
    }
    if (!raw[i]) {
      if (optional) {
        args[i] = 0;
        continue;
      }
      if (!((a->length == CAPSTONE_LEN_ARG || a->length == CAPSTONE_LEN_ARG_SCALED) &&
            args[a->size] == 0))
        return -EFAULT;
    }
    /* The caller's whole requested span must fit, even when the exchange
       region will service only a short prefix of this call. */
    if (a->length == CAPSTONE_LEN_ARG && a->size < CAPSTONE_DELEGATE_ARGS &&
        args[a->size] && !dl_buffer_ok(raw[i], args[a->size], dl_rights(a->kind)))
      return -EFAULT;
    if (a->length == CAPSTONE_LEN_ARG_SCALED && a->size < CAPSTONE_DELEGATE_ARGS &&
        a->scale && args[a->size]) {
      if (args[a->size] > SIZE_MAX / a->scale ||
          !dl_buffer_ok(raw[i], (size_t)args[a->size] * a->scale, dl_rights(a->kind)))
        return -EFAULT;
    }
    size_t aligned = (dl_used + 15) & ~(size_t)15;
    if (aligned >= dl_capacity)
      return -ENOMEM;
    size_t room = dl_capacity - aligned;
    if (a->length == CAPSTONE_LEN_ARG && a->size < CAPSTONE_DELEGATE_ARGS && args[a->size] > room)
      args[a->size] = room;
    /* an output list is clamped to what fits, as a read is: fewer entries */
    if (a->length == CAPSTONE_LEN_ARG_SCALED && a->size < CAPSTONE_DELEGATE_ARGS && a->scale &&
        (a->kind == CAPSTONE_ARG_OUT || a->kind == CAPSTONE_ARG_OPT_OUT) &&
        args[a->size] > room / a->scale)
      args[a->size] = room / a->scale;
    if (word && a->size < CAPSTONE_DELEGATE_ARGS && args[a->size]) {
      /* the length the caller passed behind a pointer, clamped to the room;
         the kernel reports the object's true length in the word regardless */
      uint32_t w;
      memcpy(&w, dl_exchange + args[a->size], sizeof w);
      if (w && !dl_buffer_ok(raw[i], w, dl_rights(a->kind)))
        return -EFAULT;
      if (w > room) {
        w = (uint32_t)room;
        memcpy(dl_exchange + args[a->size], &w, sizeof w);
      }
    }
    {
      struct capstone_delegate_entry probe = {0};
      dl_bytes(probe.args, args, sizeof args);
      bytes = capstone_delegate_arg_bytes(s, &probe, dl_exchange, dl_capacity, i);
    }
    if (bytes && !dl_buffer_ok(raw[i], bytes, dl_rights(a->kind)))
      return -EFAULT;
    if (dl_alloc(bytes, &args[i]))
      return -ENOMEM;
    if (bytes && a->kind != CAPSTONE_ARG_OUT && a->kind != CAPSTONE_ARG_OPT_OUT)
      dl_bytes(dl_exchange + args[i], raw[i], bytes);
    slots[i].domain = raw[i];
    slots[i].offset = args[i];
    slots[i].bytes = bytes;
    slots[i].copy_back = a->kind != CAPSTONE_ARG_IN && a->kind != CAPSTONE_ARG_OPT_IN;
   }
  result = dl_round(nr, args);
  if (dl_status == CAPSTONE_ROUND_RETRY)
    return -EINTR;   /* no result, no output: issued again, unless cancelled (dl_settle) */
  for (unsigned i = 0; i < CAPSTONE_DELEGATE_ARGS; ++i)
    if (slots[i].domain && slots[i].copy_back) {
      size_t bytes = capstone_delegate_result_bytes(nr, i, slots[i].bytes, result);
      if (bytes) dl_bytes(slots[i].domain, dl_exchange + slots[i].offset, bytes);
    }
  return result;
}

#if defined(CAPSTONE_RUNTIME_VIRTUAL) && defined(CAPSTONE_MUSL_NATIVE_IO)
static int dl_direct_service_ready(uint64_t nr);
static long dl_direct_service(uint64_t nr, syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS]);
#endif
static long dl_call(uint64_t nr, syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS]) {
#if defined(CAPSTONE_RUNTIME_VIRTUAL) && defined(CAPSTONE_MUSL_NATIVE_IO)
  if (dl_direct_service_ready(nr)) return dl_direct_service(nr, raw);
#endif
  const struct capstone_delegate_shape *s = capstone_delegate_shape(nr);
  long result;
  if (!s)
    return -ENOSYS;
  dl_wire_acquire();
  do result = dl_call_once(s, nr, raw);
  while (dl_settle());
  dl_wire_release();
  return result;
}

/* futex (docs/plans/delegation-threads.md, "Parking"). The lock word stays in
 * the domain; the launcher only parks and wakes threads by key, the word's
 * address. FUTEX_WAIT reads the bucket's generation before it compares the
 * word, so a WAKE between the compare and the sleep moves the generation and
 * the launcher answers RECHECK instead of sleeping. A relative timeout becomes
 * one absolute CLOCK_MONOTONIC deadline at entry, kept across every round.
 * After a round that delivered signals (RETRY) the word is compared again, as
 * Linux does when it restarts the call. WAIT, WAKE, REQUEUE and the
 * priority-inheritance lock and unlock (below) are served; every other
 * operation (TRYLOCK_PI, WAKE_OP, CMP_REQUEUE, WAIT_BITSET, and any with the
 * realtime clock flag, which Linux refuses on these) answers ENOSYS and is
 * reported as unserved. */
#define DL_FUTEX_WAIT 0
#define DL_FUTEX_WAKE 1
#define DL_FUTEX_REQUEUE 3
#define DL_FUTEX_LOCK_PI 6
#define DL_FUTEX_UNLOCK_PI 7
#define DL_FUTEX_PRIVATE 128
#define DL_FUTEX_WAITERS 0x80000000u
#define DL_FUTEX_OWNER_DIED 0x40000000u
#define DL_FUTEX_TID_MASK 0x3fffffffu

/* Test only (thread-probe): runs after the compare and before the WAIT
   request when set, to hold a context in the window the generation protects
   across a quantum. */
void (*__capstone_futex_test_gap)(void);

static uint64_t dl_park_key(volatile int *word) {
  return (uint64_t)__builtin_capstone_cap_get_cursor((void *)word);
}

/* A word's key, for the launcher's wake at a context's end (context.c). */
uint64_t __capstone_park_key(volatile int *word) { return dl_park_key(word); }

/* The generation of word's bucket now (thread-probe's control case builds a
   wait with the order reversed from it). */
uint64_t __capstone_park_generation(volatile int *word) {
  return dl_park_gen ? dl_park_gen[capstone_park_bucket_of(dl_park_key(word), CAPSTONE_PARK_BUCKETS)]
                     : 0;
}

/* Sleep while *word == val, until deadline (absolute CLOCK_MONOTONIC
   nanoseconds, 0 for none): 0 (woken, or look again), -EAGAIN (the word
   differs), -ETIMEDOUT or -EINTR. */
static long dl_futex_wait_until(volatile int *word, int val, uint64_t deadline) {
  uint64_t key = dl_park_key(word);
  long r;
  for (;;) {
    /* acquire: the generation before the word, as the plan's Parking requires */
    uint64_t gen = __atomic_load_n(&dl_park_gen[capstone_park_bucket_of(key, CAPSTONE_PARK_BUCKETS)],
                                   __ATOMIC_ACQUIRE);
    if (*word != val)
      return -EAGAIN;
    if (__capstone_futex_test_gap)
      __capstone_futex_test_gap();
    uint64_t args[CAPSTONE_DELEGATE_ARGS] = {key, gen, deadline, 0, 0, 0};
    dl_reset();
    r = dl_round(CAPSTONE_NR_PARK_WAIT, args);
    if (!dl_settle())
      break;
  }
  return r == CAPSTONE_PARK_RESULT_WOKEN || r == CAPSTONE_PARK_RESULT_RECHECK ? 0 : r;
}

static long dl_futex_wait(volatile int *word, int val, const struct timespec *timeout) {
  uint64_t deadline = 0;
  if (timeout) {
    struct timespec now;
    if (timeout->tv_sec < 0 || timeout->tv_nsec < 0 || timeout->tv_nsec >= 1000000000L)
      return -EINVAL;
    int cp = __capstone_cp_pause();   /* the runtime's own read, not the call's round */
    int failed = clock_gettime(CLOCK_MONOTONIC, &now);
    (void)__capstone_cp_leave(cp);
    if (failed)
      return -errno;
    uint64_t at = (uint64_t)now.tv_sec * 1000000000u + (uint64_t)now.tv_nsec, span;
    if ((uint64_t)timeout->tv_sec >= UINT64_MAX / 1000000000u)
      span = UINT64_MAX;
    else
      span = (uint64_t)timeout->tv_sec * 1000000000u + (uint64_t)timeout->tv_nsec;
    deadline = span > UINT64_MAX - at ? UINT64_MAX : at + span;
    if (!deadline)
      deadline = 1;
  }
  return dl_futex_wait_until(word, val, deadline);
}

/* Priority-inheritance futexes, musl's PTHREAD_PRIO_INHERIT mutexes. The word
 * holds the owner's tid with FUTEX_WAITERS and FUTEX_OWNER_DIED, as on Linux,
 * and only the domain changes it; the launcher parks and wakes as for WAIT.
 * Two differences from Linux, neither visible to musl: an unlock frees the
 * word and wakes one waiter to take it, where Linux hands it over, so a
 * waiter that took it keeps FUTEX_WAITERS set for whoever may still sleep;
 * and no priority is inherited, because every context runs on a launcher
 * thread of the same priority. LOCK_PI's timeout is absolute CLOCK_REALTIME,
 * made one CLOCK_MONOTONIC deadline at entry; a signal restarts the wait, as
 * Linux restarts the call. */
static long dl_futex_lock_pi(volatile int *word, const struct timespec *at) {
  unsigned tid = (unsigned)__capstone_context_tid() & DL_FUTEX_TID_MASK;
  volatile unsigned *w = (volatile unsigned *)word;
  uint64_t deadline = 0;
  int waited = 0;
  if (at) {
    struct timespec real, mono;
    if (at->tv_nsec < 0 || at->tv_nsec >= 1000000000L)
      return -EINVAL;
    int cp = __capstone_cp_pause();
    int failed = clock_gettime(CLOCK_REALTIME, &real) || clock_gettime(CLOCK_MONOTONIC, &mono);
    (void)__capstone_cp_leave(cp);
    if (failed)
      return -errno;
    uint64_t now = (uint64_t)mono.tv_sec * 1000000000u + (uint64_t)mono.tv_nsec, left;
    if (at->tv_sec < real.tv_sec || (at->tv_sec == real.tv_sec && at->tv_nsec <= real.tv_nsec))
      left = 0;
    else if ((uint64_t)at->tv_sec - (uint64_t)real.tv_sec >= UINT64_MAX / 1000000000u - 1)
      left = UINT64_MAX;   /* saturates, as a relative WAIT's deadline does */
    else
      left = ((uint64_t)at->tv_sec - (uint64_t)real.tv_sec) * 1000000000u +
             (uint64_t)at->tv_nsec - (uint64_t)real.tv_nsec;
    deadline = !left ? 1 : left > UINT64_MAX - now ? UINT64_MAX : now + left;
  }
  for (;;) {
    unsigned v = __atomic_load_n(w, __ATOMIC_ACQUIRE);
    unsigned owner = v & DL_FUTEX_TID_MASK;
    if (owner == tid)
      return -EDEADLK;
    if (!owner) {
      unsigned mine = tid | (v & DL_FUTEX_OWNER_DIED) | (waited ? DL_FUTEX_WAITERS : 0);
      if (__atomic_compare_exchange_n(w, &v, mine, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
        return 0;
      continue;
    }
    if (!(v & DL_FUTEX_WAITERS)) {
      if (!__atomic_compare_exchange_n(w, &v, v | DL_FUTEX_WAITERS, 0, __ATOMIC_RELAXED,
                                       __ATOMIC_RELAXED))
        continue;
      v |= DL_FUTEX_WAITERS;
    }
    waited = 1;
    long r = dl_futex_wait_until(word, (int)v, deadline);
    if (r == -ETIMEDOUT || r == -ENOSYS || r == -EIO)
      return r;
  }
}

static long dl_futex_unlock_pi(volatile int *word) {
  unsigned tid = (unsigned)__capstone_context_tid() & DL_FUTEX_TID_MASK;
  volatile unsigned *w = (volatile unsigned *)word;
  unsigned v = __atomic_load_n(w, __ATOMIC_RELAXED);
  do {
    if ((v & DL_FUTEX_TID_MASK) != tid)
      return -EPERM;
  } while (!__atomic_compare_exchange_n(w, &v, 0, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED));
  if (v & DL_FUTEX_WAITERS)
    __capstone_delegate_ints(CAPSTONE_NR_PARK_WAKE, dl_park_key(word), 1, 0);
  return 0;
}

static long dl_futex(volatile int *word, long op, long val, void *arg4, volatile int *word2) {
  long cmd = op & ~(long)DL_FUTEX_PRIVATE;
  if (!dl_park_gen)
    return -ENOSYS;
  /* Linux's own argument checks, as far as the served operations reach */
  if (dl_park_key(word) & 3)
    return -EINVAL;
  switch (cmd) {
  case DL_FUTEX_WAIT:
    return dl_futex_wait(word, (int)val, (const struct timespec *)arg4);
  case DL_FUTEX_LOCK_PI:
    return dl_futex_lock_pi(word, (const struct timespec *)arg4);
  case DL_FUTEX_UNLOCK_PI:
    return dl_futex_unlock_pi(word);
  case DL_FUTEX_WAKE:
    /* Linux wakes one when asked for none or fewer */
    return __capstone_delegate_ints(CAPSTONE_NR_PARK_WAKE, dl_park_key(word),
                                    (int)val <= 0 ? 1 : (uint64_t)(int)val, 0);
  case DL_FUTEX_REQUEUE: {
    int nwake = (int)val, nmove = (int)(long)(uintptr_t)arg4;
    if (nwake < 0 || nmove < 0)
      return -EINVAL;
    if (dl_park_key(word2) & 3)
      return -EINVAL;
    uint64_t args[CAPSTONE_DELEGATE_ARGS] = {dl_park_key(word), dl_park_key(word2),
                                             (uint64_t)nwake, (uint64_t)nmove, 0, 0};
    long r;
    do {
      dl_reset();
      r = dl_round(CAPSTONE_NR_PARK_REQUEUE, args);
    } while (dl_settle());
    return r;
  }
  default:
    __capstone_hc_note_unserved(SYS_futex);
    return -ENOSYS;
  }
}

/* rt_sigtimedwait returns the kernel's 128-byte siginfo. Translate it into
 * musl's capability layout before a handler from this round can inspect the
 * caller's output buffer. */
static long dl_sigtimedwait(syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS]) {
  const struct capstone_delegate_shape *shape = capstone_delegate_shape(CAPSTONE_SYS_rt_sigtimedwait);
  siginfo_t *out = (siginfo_t *)raw[1];
  unsigned char wire[128];
  long result;
  if (out && !dl_buffer_ok(out, sizeof *out, 2))
    return -EFAULT;
  raw[1] = out ? (syscall_arg_t)wire : 0;
  dl_wire_acquire();
  do {
    result = dl_call_once(shape, CAPSTONE_SYS_rt_sigtimedwait, raw);
    if (result > 0 && dl_status != CAPSTONE_ROUND_RETRY && out)
      __capstone_siginfo_translate(wire, (int)result, out);
  } while (dl_settle());
  dl_wire_release();
  return result;
}

/* rt_sigprocmask for signals.c: two eight-byte buffers, and the mirror. */
long __capstone_delegate_procmask(int how, const uint64_t *set, uint64_t *old) {
  uint64_t in = set ? *set : 0, out = 0;
  syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS] = {(syscall_arg_t)(long)how, set ? (syscall_arg_t)&in : 0,
                                               old ? (syscall_arg_t)&out : 0, (syscall_arg_t)8, 0, 0};
  long r = dl_call(CAPSTONE_SYS_rt_sigprocmask, raw);
  if (r) return r;
  if (set) __capstone_sigmask_note(how, in);
  if (old) *old = out;
  return 0;
}

/* One kernel vector operation preserves pipe atomicity and file offsets.
 * Nested pointers are wire offsets as well. A large vector may return a short
 * prefix; a small vector (including PIPE_BUF writes) fits in one round. */
static long dl_vector_once(long fd, const struct iovec *iov, long count, int writing,
                           int positioned, long long offset) {
  dl_reset();
  uint64_t args[6] = {(uint64_t)fd, 0, 0, (uint64_t)offset & UINT32_MAX,
                      (uint64_t)offset >> 32, 0};
  size_t total = 0;
  dl_status = CAPSTONE_ROUND_DONE;
  if (count < 0 || count > 1024)
    return -EINVAL;
  if (count && !iov)
    return -EFAULT;
  if (count && !dl_buffer_ok(iov, (size_t)count * sizeof *iov, 4))
    return -EFAULT;
  struct dl_iov_slot slots[count ? (size_t)count : 1];
  for (long i = 0; i < count; ++i) {
    struct iovec current = iov[i];
    if (current.iov_len > (size_t)LONG_MAX - total)
      return -EINVAL;
    if (current.iov_len &&
        !dl_buffer_ok(current.iov_base, current.iov_len, writing ? 4 : 2))
      return -EFAULT;
    total += current.iov_len;
  }
  dl_reset();
  /* Reserve the entire descriptor array; oversized metadata is an error. */
  if (dl_alloc((size_t)count * 16, &args[1]))
    return -EMSGSIZE;
  for (long i = 0; i < count; ++i) {
    struct iovec current = iov[i];
    /* A concurrent edit of the descriptor cannot swap the checked pointer
       for an unchecked one. Use this same snapshot for copy-back. */
    if (current.iov_len &&
        !dl_buffer_ok(current.iov_base, current.iov_len, writing ? 4 : 2))
      return -EFAULT;
    size_t aligned = (dl_used + 15) & ~(size_t)15;
    size_t room = aligned < dl_capacity ? dl_capacity - aligned : 0;
    size_t bytes = current.iov_len < room ? current.iov_len : room;
    if (!bytes && current.iov_len)
      break;
    if (dl_alloc(bytes, &slots[i].offset))
      break;
    slots[i].base = current.iov_base;
    slots[i].bytes = bytes;
    uint64_t wire[2] = {slots[i].offset, bytes};
    dl_bytes(dl_exchange + args[1] + (size_t)i * 16, wire, sizeof wire);
    if (writing && bytes)
      dl_bytes(dl_exchange + slots[i].offset, slots[i].base, bytes);
    ++args[2];
    if (bytes < current.iov_len)
      break;
  }
  if (count && !args[2])
    return -EMSGSIZE;
  uint64_t nr = positioned ? (writing ? CAPSTONE_SYS_pwritev : CAPSTONE_SYS_preadv)
                           : (writing ? CAPSTONE_SYS_writev : CAPSTONE_SYS_readv);
  long result = dl_round(nr, args);
  if (dl_status == CAPSTONE_ROUND_RETRY)
    return -EINTR;   /* as dl_call_once */
  if (!writing && result > 0) {
    size_t left = (size_t)result;
    for (size_t i = 0; i < args[2] && left; ++i) {
      size_t n = slots[i].bytes < left ? slots[i].bytes : left;
      dl_bytes(slots[i].base, dl_exchange + slots[i].offset, n);
      left -= n;
    }
  }
  return result;
}

static long dl_vector(long fd, const struct iovec *iov, long count, int writing,
                      int positioned, long long offset) {
  long result;
  dl_wire_acquire();
  do {
    result = dl_vector_once(fd, iov, count, writing, positioned, offset);
    if (result < 0) { dl_wire_release(); return result; }
  }
  while (dl_settle());
  dl_wire_release();
  return result;
}

/* ioctl and fcntl carry a request-specific third argument. The ones a libc
 * uses are listed; anything else passes 0 and the kernel says EFAULT or
 * EINVAL, which is visible rather than a silent domain address. */
static long dl_ioctl(long fd, unsigned long request, void *argp) {
  /* musl passes the request as an int, so a request with bit 31 set (every
     _IOR one, TIOCGPTN among them) arrives sign-extended; the kernel reads
     an unsigned int, and so do the tables here and in the launcher */
  request &= 0xffffffffu;
  syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS] = {(syscall_arg_t)fd, (syscall_arg_t)request, 0, 0, 0, 0};
  size_t bytes = 0;
  switch (request) {
  case TIOCGWINSZ: case TIOCSWINSZ: bytes = 8; break;
  case TCGETS: case TCSETS: case TCSETSW: case TCSETSF: bytes = 60; break;
  case FIONREAD: case FIONBIO: case FIOCLEX: case FIONCLEX: bytes = request == FIOCLEX || request == FIONCLEX ? 0 : 4; break;
  /* the pseudo-terminal pair (unlockpt, ptsname) and the foreground process
     group (tcgetpgrp, tcsetpgrp): one int each, no pointer inside */
  case TIOCSPTLCK: case TIOCGPTN: case TIOCGPGRP: case TIOCSPGRP: bytes = 4; break;
  default: bytes = 0;
  }
  if (bytes && argp) {
    unsigned char buffer[64] = {0};
    long rc;
    if (!dl_buffer_ok(argp, bytes, 6))
      return -EFAULT;
    dl_bytes(buffer, argp, bytes);
    raw[2] = buffer;
    dl_wire_acquire();
    dl_reset();
    {
      uint64_t args[CAPSTONE_DELEGATE_ARGS] = {(uint64_t)fd, request, 0, 0, 0, 0};
      do {
        dl_reset();
        if (dl_alloc(64, &args[2]))
          { dl_wire_release(); return -ENOMEM; }
        dl_bytes(dl_exchange + args[2], buffer, sizeof buffer);
        rc = dl_round(CAPSTONE_NR_IOCTL_BUF, args);
        if (rc >= 0 && dl_status != CAPSTONE_ROUND_RETRY)
          dl_bytes(argp, dl_exchange + args[2], bytes);
      } while (dl_settle());
      dl_wire_release();
      return rc;
    }
  }
  if (bytes)
    return -EFAULT;
  if (request != FIOCLEX && request != FIONCLEX)
    return -ENOSYS;
  raw[2] = 0;
  return dl_call(CAPSTONE_SYS_ioctl, raw);
}

/* prctl serves a thread's name and nothing else: the launcher thread that
   serves this context sets or reads it on itself (THREAD_NAME). A name is read
   up to its NUL or 15 bytes, never past a short string. */
static long dl_prctl(long option, void *arg) {
  uint64_t args[CAPSTONE_DELEGATE_ARGS] = {0, 0, 0, 0, 0, 0};
  char name[CAPSTONE_THREAD_NAME_BYTES] = {0};
  long rc;
  if (option == PR_SET_NAME) {
    if (!arg)
      return -EFAULT;
    dl_bytes(name, arg, strnlen(arg, sizeof name - 1));
    args[0] = CAPSTONE_THREAD_NAME_SET;
  } else if (option == PR_GET_NAME) {
    if (!arg)
      return -EFAULT;
    args[0] = CAPSTONE_THREAD_NAME_GET;
  } else {
    __capstone_hc_note_unserved(SYS_prctl);
    return -ENOSYS;
  }
  do {
    dl_reset();
    if (dl_alloc(sizeof name, &args[1]))
      return -ENOMEM;
    dl_bytes(dl_exchange + args[1], name, sizeof name);
    rc = dl_round(CAPSTONE_NR_THREAD_NAME, args);
    if (rc >= 0 && option == PR_GET_NAME && dl_status != CAPSTONE_ROUND_RETRY)
      memcpy(arg, dl_exchange + args[1], sizeof name);
  } while (dl_settle());
  return rc;
}

/* Sockets. A datagram is one unit: a message the exchange region cannot hold
 * is EMSGSIZE, the kernel's own answer for a datagram too long for its
 * protocol, never a short send. A stream send may be short, as a write may,
 * so the type is asked of the kernel only when a message does not fit. */
static long dl_socket_type(long fd) {
  int type = 0;
  uint32_t length = sizeof type;
  syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS] = {(syscall_arg_t)fd, (syscall_arg_t)SOL_SOCKET,
                                               (syscall_arg_t)SO_TYPE, (syscall_arg_t)&type,
                                               (syscall_arg_t)&length, 0};
  long r = dl_call(CAPSTONE_SYS_getsockopt, raw);
  return r < 0 ? r : type;
}

static size_t dl_room_after(size_t reserved) {
  size_t used = DL_FIRST + reserved;
  return used < dl_capacity ? dl_capacity - used : 0;
}

static long dl_sendto(syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS]) {
  size_t length = (size_t)raw[2], addrlen = raw[4] ? (size_t)raw[5] : 0;
  if (length > dl_room_after(64 + ((addrlen + 15) & ~(size_t)15))) {
    long type = dl_socket_type((long)raw[0]);
    if (type < 0) return type;
    if (type != SOCK_STREAM) return -EMSGSIZE;
  }
  return dl_call(CAPSTONE_SYS_sendto, raw);
}

/* sendmsg and recvmsg: the msghdr flattened into the block of capstone/msghdr.h,
 * offsets in place of pointers, the way readv's iovec array crosses. */
static long dl_msg_once(uint64_t nr, long fd, struct msghdr *msg, long flags) {
  int sending = nr == CAPSTONE_SYS_sendmsg;
  struct capstone_msghdr_block b = {0};
  uint64_t args[CAPSTONE_DELEGATE_ARGS] = {(uint64_t)fd, 0, (uint64_t)flags, 0, 0, 0};
  size_t count = (size_t)msg->msg_iovlen, fitted = 0;
  dl_status = CAPSTONE_ROUND_DONE;
  if (msg->msg_iovlen < 0 || count > CAPSTONE_MSGHDR_IOVS)
    return -EMSGSIZE;
  if (count && !msg->msg_iov)
    return -EFAULT;
  struct dl_iov_slot slots[count ? count : 1];
  dl_reset();
  if (dl_alloc(CAPSTONE_MSGHDR_BYTES, &args[1]))
    return -ENOMEM;
  if (count) {
    if (dl_alloc(count * 16, &b.iov))
      return -EMSGSIZE;
    b.iovlen = count;
  }
  if (msg->msg_name) {
    if (dl_alloc(msg->msg_namelen, &b.name))
      return -ENOMEM;
    dl_bytes(dl_exchange + b.name, msg->msg_name, msg->msg_namelen);
    b.namelen = msg->msg_namelen;
  }
  if (msg->msg_control) {
    if (dl_alloc(msg->msg_controllen, &b.control))
      return -ENOMEM;
    dl_bytes(dl_exchange + b.control, msg->msg_control, msg->msg_controllen);
    b.controllen = msg->msg_controllen;
  }
  for (size_t i = 0; i < count; ++i) {
    struct iovec current = msg->msg_iov[i];
    /* The iovec array may change after the outer preflight. Validate this
       snapshot and retain its capability through the later copy-back. */
    if (current.iov_len &&
        !dl_buffer_ok(current.iov_base, current.iov_len, sending ? 4 : 2))
      return -EFAULT;
    size_t aligned = (dl_used + 15) & ~(size_t)15;
    size_t room = aligned < dl_capacity ? dl_capacity - aligned : 0;
    size_t bytes = current.iov_len < room ? current.iov_len : room;
    if (!bytes && current.iov_len)
      break;
    if (dl_alloc(bytes, &slots[i].offset))
      break;
    slots[i].base = current.iov_base;
    slots[i].bytes = bytes;
    uint64_t pair[2] = {slots[i].offset, bytes};
    dl_bytes(dl_exchange + b.iov + 16 * i, pair, sizeof pair);
    if (sending && bytes)
      dl_bytes(dl_exchange + slots[i].offset, slots[i].base, bytes);
    ++fitted;
    if (bytes < current.iov_len)
      break;
  }
  if (count && !fitted)
    return -EMSGSIZE;
  b.iovlen = fitted;
  b.flags = (uint32_t)msg->msg_flags;
  dl_bytes(dl_exchange + args[1], &b, sizeof b);
  long result = dl_round(nr, args);
  if (dl_status == CAPSTONE_ROUND_RETRY)
    return 0;
  if (!sending && result >= 0) {
    struct capstone_msghdr_block back;
    size_t left = (size_t)result;
    dl_bytes(&back, dl_exchange + args[1], sizeof back);
    for (size_t i = 0; i < fitted && left; ++i) {
      size_t n = slots[i].bytes < left ? slots[i].bytes : left;
      dl_bytes(slots[i].base, dl_exchange + slots[i].offset, n);
      left -= n;
    }
    if (msg->msg_name) {
      size_t n = back.namelen < msg->msg_namelen ? (size_t)back.namelen : msg->msg_namelen;
      dl_bytes(msg->msg_name, dl_exchange + b.name, n);
    }
    if (msg->msg_control) {
      size_t n = back.controllen < msg->msg_controllen ? (size_t)back.controllen : msg->msg_controllen;
      dl_bytes(msg->msg_control, dl_exchange + b.control, n);
      msg->msg_controllen = (socklen_t)back.controllen;
    }
    msg->msg_namelen = (socklen_t)back.namelen;
    msg->msg_flags = (int)back.flags;
  }
  return result;
}

static long dl_msg(uint64_t nr, long fd, struct msghdr *msg, long flags) {
  long result;
  struct msghdr current;
  if (!msg)
    return -EFAULT;
  if (!dl_buffer_ok(msg, sizeof *msg, nr == CAPSTONE_SYS_sendmsg ? 4 : 6))
    return -EFAULT;
  current = *msg;
  if (current.msg_iovlen < 0 || current.msg_iovlen > CAPSTONE_MSGHDR_IOVS)
    return -EMSGSIZE;
  if (current.msg_iovlen &&
      !dl_buffer_ok(current.msg_iov, (size_t)current.msg_iovlen * sizeof *current.msg_iov, 4))
    return -EFAULT;
  if (current.msg_name && current.msg_namelen &&
      !dl_buffer_ok(current.msg_name, current.msg_namelen, nr == CAPSTONE_SYS_sendmsg ? 4 : 6))
    return -EFAULT;
  if (current.msg_control && current.msg_controllen &&
      !dl_buffer_ok(current.msg_control, current.msg_controllen, nr == CAPSTONE_SYS_sendmsg ? 4 : 6))
    return -EFAULT;
  for (size_t i = 0; i < (size_t)current.msg_iovlen; ++i) {
    struct iovec part = current.msg_iov[i];
    if (part.iov_len &&
        !dl_buffer_ok(part.iov_base, part.iov_len, nr == CAPSTONE_SYS_sendmsg ? 4 : 2))
      return -EFAULT;
  }
  if (nr == CAPSTONE_SYS_sendmsg) {
    /* the whole message must fit, or the socket must be a stream */
    size_t total = 0, reserved = CAPSTONE_MSGHDR_BYTES + 16;
    for (int i = 0; i < current.msg_iovlen; ++i)
      total += current.msg_iov[i].iov_len;
    reserved += (size_t)current.msg_iovlen * 16 + 16;
    if (current.msg_name) reserved += ((size_t)current.msg_namelen + 15 & ~(size_t)15) + 16;
    if (current.msg_control) reserved += ((size_t)current.msg_controllen + 15 & ~(size_t)15) + 16;
    reserved += (size_t)current.msg_iovlen * 16;   /* one alignment gap per buffer */
    if (total > dl_room_after(reserved)) {
      long type = dl_socket_type(fd);
      if (type < 0) return type;
      if (type != SOCK_STREAM) return -EMSGSIZE;
    }
  }
  dl_wire_acquire();
  do result = dl_msg_once(nr, fd, &current, flags);
  while (dl_settle());
  dl_wire_release();
  if (nr == CAPSTONE_SYS_recvmsg && result >= 0) {
    msg->msg_namelen = current.msg_namelen;
    msg->msg_controllen = current.msg_controllen;
    msg->msg_flags = current.msg_flags;
  }
  return result;
}

/* musl's epoll_event carries a pointer in its data union, 32 bytes here; the
 * kernel's is 16: the events, then the 64-bit data word. Converted both ways;
 * a pointer stored in the union crosses as its 64 bits. */
struct dl_epoll_wire { uint32_t events, pad; uint64_t data; };

static long dl_epoll_ctl(long epfd, long op, long fd, const struct epoll_event *ev) {
  struct dl_epoll_wire wire = {0, 0, 0};
  syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS] = {(syscall_arg_t)epfd, (syscall_arg_t)op, (syscall_arg_t)fd, 0, 0, 0};
  if (ev) {
    if (!dl_buffer_ok(ev, sizeof *ev, 4))
      return -EFAULT;
    wire.events = ev->events;
    wire.data = ev->data.u64;
    raw[3] = (syscall_arg_t)&wire;
  }
  return dl_call(CAPSTONE_SYS_epoll_ctl, raw);
}

static long dl_epoll_pwait(long epfd, struct epoll_event *ev, long count, long timeout,
                           const sigset_t *mask, long size) {
  /* Conversion continues after the transport lock is released. */
  struct dl_epoll_wire wire[1024];   /* a shorter list is a legal answer */
  syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS];
  long r;
  if (count > 1024)
    count = 1024;
  if (ev && count > 0 && !dl_buffer_ok(ev, (size_t)count * sizeof *ev, 2))
    return -EFAULT;
  raw[0] = (syscall_arg_t)epfd;
  raw[1] = ev && count > 0 ? (syscall_arg_t)wire : (syscall_arg_t)ev;
  raw[2] = (syscall_arg_t)count;
  raw[3] = (syscall_arg_t)timeout;
  raw[4] = (syscall_arg_t)mask;
  raw[5] = (syscall_arg_t)size;
  r = dl_call(CAPSTONE_SYS_epoll_pwait, raw);
  for (long i = 0; ev && i < r && i < count; ++i) {
    ev[i].events = wire[i].events;
    ev[i].data.u64 = wire[i].data;
  }
  return r;
}

#if defined(CAPSTONE_RUNTIME_VIRTUAL) && defined(CAPSTONE_MUSL_NATIVE_IO)
static int dl_direct_locks_ready(void);
static long dl_direct_lock(long fd, long cmd, void *arg);
#endif
static long dl_fcntl(long fd, long cmd, void *arg) {
  if (cmd == F_GETLK || cmd == F_SETLK || cmd == F_SETLKW) {
    uint64_t args[CAPSTONE_DELEGATE_ARGS] = {(uint64_t)fd, (uint64_t)cmd, 0, 0, 0, 0};
    long rc;
    if (!arg)
      return -EFAULT;
    if (!dl_buffer_ok(arg, 32, cmd == F_GETLK ? 6 : 4))
      return -EFAULT;
#if defined(CAPSTONE_RUNTIME_VIRTUAL) && defined(CAPSTONE_MUSL_NATIVE_IO)
    if (dl_direct_locks_ready()) return dl_direct_lock(fd, cmd, arg);
#endif
    dl_wire_acquire();
    do {
      dl_reset();
      if (dl_alloc(32, &args[2]))
        { dl_wire_release(); return -ENOMEM; }
      dl_bytes(dl_exchange + args[2], arg, 32);
      rc = dl_round(CAPSTONE_NR_FCNTL_LOCK, args);
      if (rc >= 0 && cmd == F_GETLK && dl_status != CAPSTONE_ROUND_RETRY)
        dl_bytes(arg, dl_exchange + args[2], 32);
    } while (dl_settle());
    dl_wire_release();
    return rc;
  }
  {
    /* the integer commands: the value travels as the number it is */
    syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS] = {(syscall_arg_t)fd, (syscall_arg_t)cmd,
                                                 (syscall_arg_t)(unsigned long)arg, 0, 0, 0};
    return dl_call(CAPSTONE_SYS_fcntl, raw);
  }
}

long __capstone_delegate_hello(unsigned long entry_address, unsigned long code_base,
                               unsigned long code_end) {
  uint64_t args[CAPSTONE_DELEGATE_ARGS] = {entry_address, code_base, code_end, 0, 0, 0};
  long r;
  dl_wire_acquire();
  do r = dl_round(CAPSTONE_NR_HELLO, args);
  while (dl_settle());
  dl_wire_release();
  return r;
}

/* A read or write whose buffer does not fit the exchange region is clamped
 * (dl_call_once), so one delegated round moves at most the region. Linux moves
 * a regular file's whole request unless the file ends or a signal or error
 * intervenes, and programs rely on it: SPEC CPU2017's xz reads its input with
 * one read() and takes any short count for the end of the file, so it got the
 * first 262,128 bytes of a 1,287,176-byte file and reported corrupt data.
 *
 * For a regular file the transfer is therefore repeated until the request is
 * complete, a round moves nothing (the end of the file) or a round fails; a
 * failure after progress reports the bytes moved, as an interrupted transfer
 * does. Pipes, sockets and terminals keep the single round: there a short
 * count is the kernel's own answer, and another round could block. */
#if defined(CAPSTONE_RUNTIME_VIRTUAL) && defined(CAPSTONE_MUSL_NATIVE_IO)
#include <capstone/native-syscall-abi.h>
extern long __capstone_native_syscall(long, void *, void *, void *, void *, void *, void *);
static int dl_direct_io_ready(syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS]) {
  const struct capstone_launch_task *t = __capstone_launch_task();
  size_t count = (size_t)(unsigned long)raw[2];
  return t && t->native.abi == NS_ABI_VERSION &&
         (t->native.features & CAPSTONE_LAUNCH_NATIVE_IO) &&
         t->native.max_io == 65536 && !t->native.reserved && count && count <= 65536;
}
/* Scalar arithmetic defines the low 64 bits, not the upper payload. Build
 * the strict wire representation without turning a malformed capability into
 * an integer. Keep tagged inputs intact for the backend's shape rejection. */
static syscall_arg_t dl_direct_scalar(syscall_arg_t input) {
  unsigned long type;
  syscall_arg_t output;
  __asm__ volatile(".insn r 0x5b, 0x1, 0x04, %0, %1, x1"
                   : "=r"(type) : "r"(input));
  if (type != 7) return input;
  __asm__ volatile("movc %0, zero\n\tmv %0, %1"
                   : "=&r"(output) : "r"(input));
  return output;
}
static int dl_direct_service_ready(uint64_t nr) {
  unsigned feature = nr == CAPSTONE_SYS_clock_gettime ? CAPSTONE_LAUNCH_NATIVE_CLOCK :
      (nr == CAPSTONE_SYS_openat || nr == CAPSTONE_SYS_unlinkat) ? CAPSTONE_LAUNCH_NATIVE_PATH :
      nr == CAPSTONE_SYS_close ? CAPSTONE_LAUNCH_NATIVE_CLOSE :
      nr == CAPSTONE_SYS_lseek ? CAPSTONE_LAUNCH_NATIVE_SEEK :
      (nr == CAPSTONE_SYS_fstat || nr == CAPSTONE_SYS_newfstatat) ? CAPSTONE_LAUNCH_NATIVE_STAT :
      (nr == CAPSTONE_SYS_fsync || nr == CAPSTONE_SYS_fdatasync ||
       nr == CAPSTONE_SYS_ftruncate || nr == CAPSTONE_SYS_fchmod ||
       nr == CAPSTONE_SYS_fchown) ? CAPSTONE_LAUNCH_NATIVE_FD : 0;
  if (!feature) return 0;
  const struct capstone_launch_task *t = __capstone_launch_task();
  return t && t->native.abi == NS_ABI_VERSION &&
         (t->native.features & feature) && !t->native.reserved;
}
static long dl_direct_service(uint64_t nr, syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS]) {
  long result;
  int at = nr == CAPSTONE_SYS_newfstatat;
  dl_wire_acquire();
  dl_reset();
  if (nr == CAPSTONE_SYS_close || nr == CAPSTONE_SYS_fsync || nr == CAPSTONE_SYS_fdatasync)
    result = __capstone_native_syscall(nr, dl_direct_scalar(raw[0]), 0, 0, 0, 0, 0);
  else if (nr == CAPSTONE_SYS_ftruncate || nr == CAPSTONE_SYS_fchmod)
    result = __capstone_native_syscall(nr, dl_direct_scalar(raw[0]),
        dl_direct_scalar(raw[1]), 0, 0, 0, 0);
  else if (nr == CAPSTONE_SYS_lseek || nr == CAPSTONE_SYS_fchown)
    result = __capstone_native_syscall(nr, dl_direct_scalar(raw[0]),
        dl_direct_scalar(raw[1]), dl_direct_scalar(raw[2]), 0, 0, 0);
  else if (nr == CAPSTONE_SYS_openat || nr == CAPSTONE_SYS_unlinkat)
    result = __capstone_native_syscall(nr, dl_direct_scalar(raw[0]), raw[1],
        dl_direct_scalar(raw[2]), nr == CAPSTONE_SYS_openat ? dl_direct_scalar(raw[3]) : 0, 0, 0);
  else
    result = __capstone_native_syscall(nr, dl_direct_scalar(raw[0]), raw[1],
        at ? raw[2] : 0, at ? dl_direct_scalar(raw[3]) : 0, 0, 0);
  dl_status = CAPSTONE_ROUND_DONE;
  (void)dl_settle();
  dl_wire_release();
  return result;
}
static int dl_direct_locks_ready(void) {
  const struct capstone_launch_task *t = __capstone_launch_task();
  return t && t->native.abi == NS_ABI_VERSION &&
         (t->native.features & CAPSTONE_LAUNCH_NATIVE_LOCKS) && !t->native.reserved;
}
static long dl_direct_lock(long fd, long cmd, void *arg) {
  long result;
  dl_wire_acquire();
  dl_reset();
  result = __capstone_native_syscall(CAPSTONE_NR_FCNTL_LOCK,
      dl_direct_scalar((syscall_arg_t)fd), dl_direct_scalar((syscall_arg_t)cmd), arg, 0, 0, 0);
  dl_status = CAPSTONE_ROUND_DONE;
  /* A completed lock operation must never be replayed through exchange. */
  (void)dl_settle();
  dl_wire_release();
  return result;
}
static long dl_direct_io(uint64_t nr, syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS]) {
  long result;
  int positioned = nr == CAPSTONE_SYS_pread64 || nr == CAPSTONE_SYS_pwrite64;
  dl_wire_acquire();
  dl_reset();
  /* Preserve the buffer and malformed scalar tags; canonicalize only actual
   * scalar payloads. Unused arguments are explicit scalar zero. */
  result = __capstone_native_syscall(nr, dl_direct_scalar(raw[0]), raw[1],
                                    dl_direct_scalar(raw[2]),
                                    positioned ? dl_direct_scalar(raw[3]) : 0, 0, 0);
  dl_status = CAPSTONE_ROUND_DONE;
  /* No fresh exchange signal block is published by direct completion. Never
   * import the previous block again. Settle completed cancellation state and
   * already queued events, but never replay the operation or refill a short IO. */
  (void)dl_settle();
  dl_wire_release();
  return result;
}
#endif

static long dl_transfer(uint64_t nr, syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS]) {
#if defined(CAPSTONE_RUNTIME_VIRTUAL) && defined(CAPSTONE_MUSL_NATIVE_IO)
  if (dl_direct_io_ready(raw)) return dl_direct_io(nr, raw);
#endif
  long first = dl_call(nr, raw);
  size_t want = (size_t)(unsigned long)raw[2];
  if (first <= 0 || (size_t)first >= want)
    return first;
  struct stat st;
  syscall_arg_t query[CAPSTONE_DELEGATE_ARGS] = {raw[0], (syscall_arg_t)&st, 0, 0, 0, 0};
  if (dl_call(CAPSTONE_SYS_fstat, query) != 0 || !S_ISREG(st.st_mode))
    return first;
  int positioned = nr == CAPSTONE_SYS_pread64 || nr == CAPSTONE_SYS_pwrite64;
  /* The offset is an integer in a pointer-typed slot, so it carries no tag.
     Arithmetic written as (long)raw[3] + done folds back into pointer
     arithmetic on that slot, and CIncOffset faults on an untagged operand;
     the cursor read is an integer the compiler cannot turn back. */
  unsigned long offset = (unsigned long)__builtin_capstone_cap_get_cursor(raw[3]);
  size_t done = (size_t)first;
  while (done < want) {
    syscall_arg_t next[CAPSTONE_DELEGATE_ARGS] = {
        raw[0], (char *)raw[1] + done, (syscall_arg_t)(unsigned long)(want - done),
        positioned ? (syscall_arg_t)(offset + done) : raw[3], raw[4], raw[5]};
    long more = dl_call(nr, next);
    if (more <= 0)
      break;
    done += (size_t)more;
  }
  return (long)done;
}

long __capstone_delegate_call(long n, syscall_arg_t a, syscall_arg_t b,
                              syscall_arg_t c, syscall_arg_t d,
                              syscall_arg_t e, syscall_arg_t f) {
  syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS] = {a, b, c, d, e, f};
#ifdef CAPSTONE_RUNTIME_VIRTUAL
  if (n == SYS_futex) {
    extern long __capstone_virtual_futex(void *, int, int, const struct timespec *, int);
    return __capstone_virtual_futex((void *)a, (int)(long)b, (int)(long)c,
                                   (const struct timespec *)d, (int)(long)f);
  }
  if (n == SYS_exit) {
    extern _Noreturn void __capstone_virtual_pthread_exit(long);
    __capstone_virtual_pthread_exit((long)a);
  }
  /* Bootstrap musl locally; never enter the physical context protocol. */
  if (n == SYS_set_tid_address) {
    const struct capstone_launch_task *t = __capstone_launch_task();
    return t && t->pid ? (long)t->pid : 1;
  }
#else
  /* musl's thread setup: the tid is the context's runtime identity (the pid
     for the first context), and the word to clear at the context's end is the
     runtime's to keep (context.c). The first context asks before its
     transport exists. Neither reaches Linux. */
  if (n == SYS_set_tid_address)
    return __capstone_set_tid_address((volatile int *)a);
  /* One context ends (context.c); exit_group ends them all. A further
     context ends even when its transport could not be installed. */
  if (n == SYS_exit)
    return __capstone_thread_exit((int)(long)a);
#endif
  if (!__capstone_delegate_ready())
    return -EIO;
  /* The hint: the launcher's trampoline accepted a signal since the last
     round. Fetch it before this call, local answers included, so the handler
     runs at the next entry into this dispatcher and not at the next yield. */
  if (__capstone_signals_hint())
    __capstone_delegate_ints(CAPSTONE_NR_SIGPOLL, 0, 0, 0);
  /* a cancellation point cancelled before its call was made makes none */
  if (__capstone_cp_cancelled())
    return -EINTR;
  /* Signals: handlers are domain addresses and stay here; the class, the
     flags, the mask and the alternate stack are what crosses or what the
     domain keeps. */
  switch (n) {
  case SYS_rt_sigaction:
    if ((unsigned long)d != 8) return -EINVAL;
    return __capstone_sigaction((int)(long)a, (const struct k_sigaction *)b, (struct k_sigaction *)c);
  case SYS_rt_sigprocmask:
    return __capstone_sigprocmask((int)(long)a, (const sigset_t *)b, (sigset_t *)c, (unsigned long)d);
  case SYS_sigaltstack:
    return __capstone_sigaltstack((const stack_t *)a, (stack_t *)b);
  default:
    break;
  }
  switch (n) {
  case SYS_futex:
    return dl_futex((volatile int *)a, (long)b, (long)c, d, (volatile int *)e);
  case SYS_rt_sigtimedwait:
    return dl_sigtimedwait(raw);
  case SYS_pselect6: {
    /* the sixth argument is {const sigset_t *, size_t}; the wire carries the
       mask itself, and the launcher rebuilds the pair for the kernel */
    const struct { const sigset_t *ss; size_t len; } *sig = (const void *)f;
    if (sig && sig->ss && sig->len != 8) return -EINVAL;
    raw[5] = sig && sig->ss ? (syscall_arg_t)sig->ss : 0;
    /* The kernel reads and writes only the longs nfds covers; the wire moves
       whole FD_SETSIZE-bit sets. A caller may pass a shorter set (perl sizes
       its own to the highest fd), so each set travels through a full local
       one: the covered bytes are checked and copied in, the rest is zero, and
       only the covered bytes go back. Above FD_SETSIZE the sets go as they are. */
    long nfds = (long)a;
    if (nfds < 0 || nfds > FD_SETSIZE)
      return dl_call(CAPSTONE_SYS_pselect6, raw);
    size_t bytes = ((size_t)nfds + 63) / 64 * 8;
    fd_set local[3];
    void *user[3] = {(void *)b, (void *)c, (void *)d};
    for (int i = 0; i < 3; ++i)
      if (user[i]) {
        if (bytes && !dl_buffer_ok(user[i], bytes, 6))
          return -EFAULT;
        memset(&local[i], 0, sizeof local[i]);
        dl_bytes(&local[i], user[i], bytes);
        raw[1 + i] = (syscall_arg_t)&local[i];
      }
    long r = dl_call(CAPSTONE_SYS_pselect6, raw);
    if (r >= 0)
      for (int i = 0; i < 3; ++i)
        if (user[i]) dl_bytes(user[i], &local[i], bytes);
    return r;
  }
  case SYS_read: case SYS_write: case SYS_pread64: case SYS_pwrite64:
    return dl_transfer((uint64_t)n, raw);
  case SYS_readv:
    return dl_vector((long)a, (const struct iovec *)b, (long)c, 0, 0, 0);
  case SYS_writev:
    return dl_vector((long)a, (const struct iovec *)b, (long)c, 1, 0, 0);
  case SYS_preadv:
    return dl_vector((long)a, (const struct iovec *)b, (long)c, 0, 1,
                     (long long)((unsigned long)d | ((unsigned long)e << 32)));
  case SYS_pwritev:
    return dl_vector((long)a, (const struct iovec *)b, (long)c, 1, 1,
                     (long long)((unsigned long)d | ((unsigned long)e << 32)));
  case SYS_epoll_ctl:
    return dl_epoll_ctl((long)a, (long)b, (long)c, (const struct epoll_event *)d);
  case SYS_epoll_pwait:
    return dl_epoll_pwait((long)a, (struct epoll_event *)b, (long)c, (long)d, (const sigset_t *)e, (long)f);
  case SYS_sendto:
    return dl_sendto(raw);
  case SYS_sendmsg:
    return dl_msg(CAPSTONE_SYS_sendmsg, (long)a, (struct msghdr *)b, (long)c);
  case SYS_recvmsg:
    return dl_msg(CAPSTONE_SYS_recvmsg, (long)a, (struct msghdr *)b, (long)c);
  case SYS_ioctl:
    return dl_ioctl((long)a, (unsigned long)b, c);
  case SYS_fcntl:
    return dl_fcntl((long)a, (long)b, c);
  case SYS_prctl:
    return dl_prctl((long)a, b);
  case SYS_execve: {
    /* exec in place: the task replaces itself with the named image. The
       block is static and one at a time, as posix_spawn's. */
    static char block[CAPSTONE_SPAWN_BYTES];
    size_t bytes;
    long rc;
    capstone_lock(&__capstone_spawn_lock);
    int error = capstone_spawn_pack(block, sizeof block, CAPSTONE_SPAWN_EXEC, 0, (const char *)a,
                                    (char *const *)b, (char *const *)c, NULL, 0, NULL, &bytes);
    rc = error ? -error : __capstone_delegate_spawn(block, bytes);
    capstone_unlock(&__capstone_spawn_lock);
    if (rc == -ENOSYS)
      __capstone_hc_note_unserved(n);
    return rc;
  }
  case SYS_getpid: case SYS_gettid: case SYS_getppid:
  case SYS_getuid: case SYS_geteuid: case SYS_getgid: case SYS_getegid: {
    long answer;
    if (dl_identity(n, &answer))
      return answer;
    break;
  }
  case SYS_clock_gettime:
    if (dl_clock((long)a, (struct timespec *)b))
      return 0;
    break;
  /* A thread's CPU set is the one of the Linux thread that serves its context:
     the caller's own, named by 0 or by its tid, and no other thread's. */
  case SYS_sched_getaffinity:
  case SYS_sched_setaffinity:
    if ((long)a && (long)a != __capstone_context_tid())
      return -ESRCH;
    raw[0] = 0;
    break;
  /* The robust list: musl walks a thread's list itself when the thread ends
     (pthread_exit); Linux's walk matters only when a whole process dies,
     which ends every context of a domain with it. So the head is kept here,
     per context, and answered to the calling context: musl asks for its own
     (pid 0) to learn that robust mutexes are supported. */
  case SYS_set_robust_list:
    dl_robust_head = (void *)a;
    dl_robust_len = (size_t)(unsigned long)b;
    return 0;
  case SYS_get_robust_list:
    if ((long)a && (long)a != __capstone_context_tid())
      return -ESRCH;
    if (!b || !c)
      return -EFAULT;
    *(void **)b = dl_robust_head;
    *(size_t *)c = dl_robust_len;
    return 0;
#ifdef CAPSTONE_RUNTIME_VIRTUAL
  case SYS_exit:
#endif
  case SYS_exit_group: {
    /* The program's last words before the task ends it: the at-exit hook,
       then the unserved report, then the real exit_group. Nothing resumes. */
    long status = __capstone_at_exit((int)(long)a);
    __capstone_hc_report_unserved();
    raw[0] = (syscall_arg_t)status;
    return dl_call(CAPSTONE_SYS_exit_group, raw);
  }
  default:
    break;
  }
  switch (capstone_delegate_group_of((uint64_t)n)) {
  case CAPSTONE_GROUP_DELEGATED: {
    long rc = dl_call((uint64_t)n, raw);
    if (rc == -ENOSYS)
      __capstone_hc_note_unserved(n);
    return rc;
  }
  case CAPSTONE_GROUP_SIGNAL:
    /* rt_sigreturn: no kernel frame exists here; handlers return to the
       dispatcher that invoked them */
    __capstone_hc_note_unserved(n);
    return -ENOSYS;
  case CAPSTONE_GROUP_MEMORY:
  case CAPSTONE_GROUP_PROCESS:
  case CAPSTONE_GROUP_RUNTIME:
  case CAPSTONE_GROUP_UNKNOWN:
  default:
    __capstone_hc_note_unserved(n);
    return -ENOSYS;
  }
}

/* posix_spawn's request: the packed block crosses as an IN buffer. */
long __capstone_delegate_spawn(const void *block, unsigned long bytes) {
  syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS] = {(syscall_arg_t)block, (syscall_arg_t)bytes, 0, 0, 0, 0};
  if (!__capstone_delegate_ready())
    return -EIO;
  if (bytes > dl_capacity - 16)
    return -E2BIG;
  return dl_call(CAPSTONE_NR_SPAWN, raw);
}

/* Context requests (docs/plans/delegation-threads.md): two integers in, an
   optional 48-byte event out. */
long __capstone_delegate_context(uint64_t nr, uint64_t a, uint64_t b, void *event) {
  syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS] = {(syscall_arg_t)a, (syscall_arg_t)b,
                                               (syscall_arg_t)event, 0, 0, 0};
  if (!__capstone_delegate_ready())
    return -EIO;
  return dl_call(nr, raw);
}

/* The unserved report's writer: two is the task's stderr. */
void __capstone_delegate_write2(const char *buf, unsigned long n) {
  syscall_arg_t raw[CAPSTONE_DELEGATE_ARGS] = {(syscall_arg_t)2, (syscall_arg_t)buf,
                                               (syscall_arg_t)n, 0, 0, 0};
  while (n) {
    long k = dl_call(CAPSTONE_SYS_write, raw);
    if (k <= 0)
      return;
    buf += k;
    n -= (unsigned long)k;
    raw[1] = (syscall_arg_t)buf;
    raw[2] = (syscall_arg_t)n;
  }
}

/* musl's cancellation point (src/thread/pthread_cancel.c calls it for every
 * call that is one). Linked in only with pthread_cancel.o, which alone calls
 * it: __cancel is a weak reference. A pending cancellation is taken at entry,
 * as musl's own __cp_begin does; during the call signals.c shows a
 * cancellation handler where the call stands. */
__attribute__((__weak__)) long __cancel(void);
long __syscall_cp_asm(volatile int *cancel, syscall_arg_t nr, syscall_arg_t u, syscall_arg_t v,
                      syscall_arg_t w, syscall_arg_t x, syscall_arg_t y, syscall_arg_t z) {
  if (*cancel)
    return __cancel();
  int saved = __capstone_cp_enter();
  long r = __capstone_delegate_call((long)nr, u, v, w, x, y, z);
  /* abandoned for a cancellation: what musl's __cp_cancel does, whatever the
     call (a close included, which __syscall_cp_c does not cancel on EINTR) */
  if (__capstone_cp_leave(saved))
    return __cancel();
  return r;
}

#endif
