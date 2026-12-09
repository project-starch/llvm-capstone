# The virtual profile under lp64d: twin instruction counts against lp64 (pre-registration, 2026-12-09)

Written by the compiler lane before any lp64d SPEC image is counted or booted, at the runtime lane's request; the one
lp64d image booted so far is the fpjmp test below. Readings are twin (QEMU) instruction counts; no board time is
measured here.

## Why

The virtual profile compiles F and D in hardware under the lp64 calling convention (3c0eaff52899): doubles cross calls
in integer registers, and no f register is callee-saved. The Plain natives it is compared with are lp64d. The runtime
lane's census of 2026-12-09 put nab_r at 1.140 times Plain's executed instructions. A per-address census of the same
boots (compiler lane, mixcen/pc) attributed it:
- nab_r is +876,510,695 instructions over Plain (+13.97 %). mme34 accounts for +578M, almost all FP loads and stores
  through sp; Full's mme34 uses none of fs0-fs11, Plain's uses all twelve.
- Over the whole program, FP loads and stores through sp are +552M and fmv.x.d/fmv.d.x +67M: together +619M.
- sff.c, which holds mme34, compiled with the arm's own command line: under lp64, mme34 is 1,779 instructions, the
  shipped binary's count; under lp64d, 1,574 (Plain's: 1,560).

## The change and the builds

- **Branch** compiler/lp64d-virtual, a8efebbad8eb (tree e56eed668988; the SDK build logs name a2e850722f2f, the same
  tree before a message-only amend): runtime/trap-alloc-lean 075cf6e6c688 plus one switch,
  CAPSTONE_VIRTUAL_FLOAT_ABI=lp64|lp64d (default lp64). It is read by VirtualCodegen.cmake, musl's survey and
  capstone-cc's checks. Under lp64d, setjmp/sigsetjmp save fs0-fs11 and longjmp restores them (the register area
  __jmp_buf grows 224 → 320 bytes), and the SDK assembles its five .S files with the double-float ABI flag (against
  the lp64 SDK's objects only e_flags differs, byte-compared).
- **075cf6e6c688 is the tree sdk-traplean1 was built from**, the SDK under the measured arms. Its log names ba87c530,
  but its working tree held the mapping-reuse port, committed afterwards as afeace3b2e0d. A control SDK built from
  ba87c530 differed from it in __heap_mapping, __heap_unmapping and __heap_protected.
- **Two SDKs from that commit with sdk-traplean1's recipe** (llvm-c9, 29027126f39b): lp64 (the control) and lp64d.
- **Arms** (each the measured arm's sdk.json with the new SDK's libraries; compile flags unchanged):

  | arm | as | SDK | its control | control equals |
  |---|---|---|---|---|
  | LP64D | B5TL1D1G (llvm-devf048, +cap-auipcgp) | lp64d | LP64C | B5TL1D1G, all 11 executables, byte for byte |
  | LP64DA | B5TL1 (llvm-c9) | lp64d | LP64CA | B5TL1's perlbench_r (f3c8c80d71844564) |
  | x264w LP64DA | c4/x264fix's WORD_SIZE build | lp64d | LP64CA | the campaign's x264w (0dcbce43a7be0d65) |

  So the lp64 and lp64d arms differ in the ABI and nothing else that the rebuild could introduce.

## Checks read before any count (both hold)

1. **fpjmp** (fpjmp.c, fpjmp-run.S in this folder): loads twelve values into fs0-fs11, sets a jump with setjmp, then
   with sigsetjmp(env, 1), zeroes the registers, checks they read zero, jumps back and reads them. One twin boot
   (nb-full's CF-AGP-g1b kernel, the census runs' QEMU and firmware), both images as probes:
   - built against LP64D: `FPJMP setjmp OK`, `FPJMP sigsetjmp OK`, `FPJMP jmp_buf 464`;
   - built against LP64C, the positive control, whose setjmp saves no f register:
     `FPJMP setjmp FAIL fs0 0000000000000000 3ff4000000000000` and the same for sigsetjmp, `FPJMP jmp_buf 368`.
   - sizeof(jmp_buf) is the register area (224 → 320 bytes) plus __fl and the 128-byte __ss.
   - The kernel's .dom loader accepted LP64D's e_flags 0x5.
2. **capstone-cc refuses an assembled object without the ABI flag** in an lp64d link: "built for another
   floating-point calling convention (e_flags 0x0); the SDK's is lp64d".

## The counts

- **Boots:** runtime's mixcen census runs, each re-booted with mixpc.so (one counter per executed address) on the
  run's own QEMU, Image, firmware, -cpu and window (the .dom region [0x3ff0000000, 0x3ff8000000)).
- **Control arm B5TL1D1G** goes through the same overlay rebuild as the treatment (copy the run's overlay, put the
  arm's natives in place with the replaced file's mode and mtime, base rootfs + overlay cpio). Its initramfs must hold
  the census run's files: names, modes, mtimes and bytes, with the base rootfs a byte prefix (same-initramfs.py; read
  equal for lbm, nab, perlbench, imagick and gcc). The arms therefore differ in the natives' bytes only.
- **Stages:** 544.nab_r, 519.lbm_r and 538.imagick_r (FP), 500.perlbench_r (the only one that calls setjmp), and
  502.gcc_r (no-change control).
- **Control readings already taken** (B5TL1D1G, window totals; equal to runtime's census where it was exact):
  nab_r 7,152,015,259; gcc_r 12,063,036,181; lbm_r 6,092,403,165; imagick_r 94,476,802; perlbench_r 2,862,672,990.
  The last three were taken today through the rebuild path, after the fpjmp check and before this file.
- **What the control executes that lp64d can remove** (FP loads/stores through sp; fmv.x.d/fmv.d.x; calls of
  setjmp, sigsetjmp, longjmp, siglongjmp), read from those counts:

  | stage | FP ld/st through sp | FP-integer moves | setjmp-family calls |
  |---|---:|---:|---:|
  | nab_r | 892,837,345 (12.48 %) | 118,518,159 (1.66 %) | 0 |
  | lbm_r | 288,561,662 (4.74 %) | 50 | 0 |
  | imagick_r | 362,030 (0.38 %) | 613,056 (0.65 %) | 0 |
  | perlbench_r | 9,501,132 (0.33 %) | 22,802,720 (0.80 %) | 5 |
  | gcc_r | 48 | 6 | 0 |

- **Static reading used for lbm** (not a count): LBM_performStreamCollideTRT, which executes 5,676M of lbm's 6,092M, uses
  all 32 f registers under lp64, as under lp64d and in Plain. LP64D's version is 24 instructions longer, all of them
  FP loads and stores through sp: the fs0-fs11 saves and restores of a function called once per time step.

## Predictions (LP64D's window count against B5TL1D1G's)

- **nab_r:** LP64D / B5TL1D1G in [0.895, 0.935]. The model removes the +619M (FP stack traffic and FP-integer moves
  in excess of Plain), giving 0.913, and Full/Plain falls from 1.140 to about 1.04. The bound is all of the control's
  FP stack traffic and FP-integer moves (1,011M): below 0.859 the change would have removed more than it can touch.
- **gcc_r:** |LP64D − B5TL1D1G| ≤ 0.05 % of B5TL1D1G. The control executes 48 FP stack loads and stores and 6
  FP-integer moves in 12.06 billion instructions; Plain's prologues add 583,782 fs saves and restores each (0.01 %),
  which lp64d may bring in.
- **lbm_r:** |LP64D − B5TL1D1G| ≤ 0.05 % of B5TL1D1G. Its FP stack traffic is register pressure in a loop without
  calls, which the calling convention does not change; the added prologue saves run once per call.
- **imagick_r:** LP64D / B5TL1D1G in [0.989, 1.000]. Removable at most: its FP stack traffic and FP-integer moves,
  1.03 % of the control; the runtime census read Full/Plain 1.009 here.
- **perlbench_r:** LP64D / B5TL1D1G in [0.988, 1.000], by the same bound (1.13 %). Its five setjmp-family calls add
  at most 60 instructions. perlbench is the only stage that runs the new sigsetjmp/longjmp path; its outputs are the
  dynamic check of it.
- **Outputs:** on every stage the lines inside @@SPEC-HASH-BEGIN/END and the @@SPEC-FILE dumps on LP64D equal
  B5TL1D1G's, and every stage ends rc 0. A difference is a correctness failure of the change, whatever the counts read.
- **Reading order:** gcc_r first (the no-change control; a miss stops the rest until explained), then nab_r, lbm_r,
  imagick_r, perlbench_r.

## Does not establish

- Board time. The runtime lane pre-registers the nb-full / nb-spatial board run of the lp64d images separately.
- That lp64d is correct beyond these stages and fpjmp: the QEMU application gates are not run here.
- Anything about the ports (Table 3). Application.cmake includes VirtualCodegen inside a function, where the assembler
  rule does not apply, and capstone-cc compiles a user's .S without the ABI flag; a port with assembly sources would
  not link under lp64d yet. Both are landing items.
- php's and micropython's capstone_setjmp: other profiles, with no FP, left unchanged.
