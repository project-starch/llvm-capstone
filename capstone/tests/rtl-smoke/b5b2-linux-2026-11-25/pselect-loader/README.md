# The protected-layout pselect6 sigset-pack loader (runtime lane, 2026-12-01; an add-on to the Full kernel tree)

**Status: adopted for perlbench's full test only (the lead, 2026-12-01).** The CF and CS perl full-test stages run on
this loader's kernel. The SPEC test campaign's kernels (trapk/fpga-final, fpga-final-spatial) do not carry it, and
their rows are unchanged. Without the loader a protected select returned ENOSYS at once, so op/sselect.t's sleeps
were skipped and the protected arms did less work than native; with it the work is the same.

**Why.** On the trap route, `sublet_load_embedded` refused pselect6 with a sixth argument (`a->arg[5] ? -ENOSYS`).
musl passes that argument on every select and pselect, `syscall_arg_t[2] = {mask, _NSIG/8}`, so in a protected
process both calls failed with ENOSYS. perlbench's test.pl then differs from SPEC's output in op/sselect.t alone
(nested lane, nested-workloads 4242583d82c7).

**The layout.** In this port syscall_arg_t is capability-width (`typedef void *syscall_arg_t`, arch-capstone64
syscall_arch.h; musl patch 0004 keeps the mask a capability). So the pack is two 16-byte slots: the mask reference at
+0x00, and the size at +0x10, an untagged value whose low 8 bytes hold it.

**The patch** (`sublet-pselect-sigset-loader.patch`, `patch -p1` on the fpga-final tree; it reproduces the variant
tree's four files byte for byte):
- `asm/sublet-uaccess.h` gets the offsets and the prototype.
- `kernel/sublet/uaccess.c` gets `sublet_copy_sigset_argpack_from_user`. It loads the mask through
  `sublet_load_user_pointer`, so the mask becomes a handle of the call (or NULL), then reads the size.
- `kernel/sublet/loader.c` admits pselect6.
- `fs/select.c`'s `get_sigset_argpack` branches on TIF_CAPSTONE.

**Directed test** (`psel.c`, `init-psel`). A twin pair under the same init and files, differing only in the kernel:
- qemu-crv, sbi-keep-run fw-y;
- psel.dom eec377a9943a6e3f, psel.native c0158dcfbd08180d;
- the loader Image b0d4ff87f236d2ed (trapk/fpga-psel), against fpga-final's Image d149f4eb54f60d5b, which has no
  loader.

| line | native (both kernels) | protected, loader | protected, no loader |
|---|---|---|---|
| select (pack {NULL, 8}) on a readable pipe | 1 | 1 | -1 errno 38 |
| pselect, mask {SIGUSR2}, 10 ms, mask kept after | 0, kept | 0, kept | -1 errno 38 |
| pselect, mask {SIGUSR1} with SIGUSR1 blocked and pending | 0 | 0 | -1 errno 38 |
| pselect, empty mask (unblocks SIGUSR1 for the call) | killed by signal 10, rc 138 | killed by signal 10, rc 138 | returns -1 errno 38, fails=4 |

- Each line depends on a field read in the protected layout:
  - a misread size gives EINVAL;
  - a misread mask pointer gives EFAULT;
  - a mask misread as empty kills the process in the third call, not the fourth.
- No `sublet: fault` line was printed. (An earlier version of this line also claimed no `call` line. That check
  cannot fire: such lines print only with `sublet.trace_errors=1`, which these boots did not set, and the no-loader
  log has none despite four ENOSYS returns. Withdrawn after the independent audit, 2026-12-01.)
- The first version of the test caught SIGUSR1 with a handler. The trap route kills such a process ("caught signals
  are not supported"), so it could not show the mask being applied. It was replaced by this default-action form.
  The handler is not a defect of the patch.

**Where it differs from native** (independent audit, 2026-12-01; none of it reachable by musl or by perlbench):
- the pack must be 16-byte aligned, and an untagged non-zero mask or pack pointer gives EFAULT;
- an interrupted protected call returns EINTR and is never transparently restarted: the trap route rewrites
  -ERESTARTNOHAND to -EINTR for every protected call (bind.c:73-75), not this patch;
- a caught signal handler kills the process (the trap route's limit, above). sselect.t installs no handler;
- every protected select or pselect now allocates and frees 64 KiB of handle state (uaccess.c:130-134, bind.c:26-35),
  as readv and writev already do. This matters only to a workload that loops on select.

**Run since:** perlbench's test.pl on this kernel, twin pair e3f/e3p (nested-workloads, tests/perl-dollar0/
results-e3.txt): test.out equals SPEC's only with the loader. The control Image d149f4eb no longer exists on disk
(fpga-final relinks its Image with each overlay; its base source still equals this patch's .orig files).

**Not run:** any board boot (the first perl full-test session carries psel.dom as its directed check), a mutant
twin with the size read at +0x08, and +Spatial's tree (its base files are identical to fpga-final's).
