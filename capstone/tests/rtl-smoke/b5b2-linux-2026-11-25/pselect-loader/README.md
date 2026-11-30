# The protected-layout pselect6 sigset-pack loader (runtime lane, 2026-12-01; an add-on to the Full kernel tree)

**Status: a variant, not adopted.** Whether perlbench's full test runs with this loader or accepts op/sselect.t as
its one known difference is the lead's decision. The campaign kernels (trapk/fpga-final, fpga-final-spatial) do not
carry it.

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
- No `sublet: fault` or `call` line was printed.
- The first version of the test caught SIGUSR1 with a handler. The trap route kills such a process ("caught signals
  are not supported"), so it could not show the mask being applied. It was replaced by this default-action form.
  The handler is not a defect of the patch.

**Not run:** perlbench's test.pl on this kernel (the nested lane, next), any board boot, and +Spatial's tree.
