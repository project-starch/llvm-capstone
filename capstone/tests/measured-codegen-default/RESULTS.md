# The measured codegen default: CAPSTONE_APPLICATION_MEASURED_CODEGEN ON (results, 2026-12-03)

Pre-registration: PREREG.md (the flip and its two checks, 34a7bcd4b0b2 on the trap-route base) with Amendment 1
(ad790e16c2d2, check 2 moved to the trap route), each pushed before the run it governs.

**Both checks meet their bars, so the flip lands.**
- **Check 1:** dev's compiler under the flipped default builds B5TL1's code. 10 of 11 executables are byte-identical to
  B5TL1A0. gcc's one difference is attributed to the compiler's version string and C-57.
- **Check 2:** on the trap route, the seven virtual gates read **IDENTICAL** between dev unchanged and dev with the flip,
  14 images differing between the arms.

The default therefore builds "B5TL1's code with dev's later fixes". On SPEC, the fixes visible in this comparison are
C-57 alone, in gcc's mcf.o.

## Check 1: dev's compiler under the flipped default against B5TL1A0 (read 2026-12-03)

- **The arm** (perf/cclever/arms/B5TL1DV):
  - B5TL1's pinned SDK sdk-traplean1;
  - sdk.json's codegen: `-DCAPSTONE_RUNTIME_TRAP=1`, dev's VirtualCodegen, then dev's ApplicationCodegen with MEASURED
    and REDUNDANT_BOUNDS ON;
  - cc and ld from llvm-devf048 (clang 256ba50b8238, whose llvm, clang and lld equal dev f048bd1362e6's);
  - no base or extra flags.
- **Its flag set equals B5TL1A0's effective set,** compared as sets.
- **10 of 11 executables are byte-identical:** imagevalidate_525, imagevalidate_538, imagick_r, lbm_r, ldecod_r, mcf_r,
  nab_r, perlbench_r, x264_r and xz_r.
- **cpugcc_r differs:**
  - It has the same instruction count (2,321,096) and the same section table. 9,721 instruction lines differ, in addi
    offsets.
  - 385 of its 387 objects are byte-identical after .comment is stripped.
  - **toplev.o:** gcc embeds the compiler's version string (`__VERSION__`). The strings are equal in length, and lld's
    string merge places them differently, which shifts .rodata.
  - **mcf.o** (gcc's min-cost-flow pass): three loads through null after a call are scheduled in another order. That is
    the case C-57's landing (ae22b30e9802) records verbatim.
  - **Closure:** B5TL1A0's 385 objects plus B5TL1DV's toplev.o and mcf.o, linked by B5TL1DV's link line, read 0
    differences against B5TL1DV's cpugcc_r: in every instruction, address, section table and allocated data byte.
- **PASS by the bar:** every difference is attributed.
- **The prediction ("not byte-identical on every image") holds on gcc only.** Of the named fixes, only C-57 reaches SPEC
  code here.

Amendment 1 shows check 1 carries to the trap-route base: `git diff f048bd1362e6 2e2d65981ec8 -- llvm clang lld
capstone/runtime/cmake/ApplicationCodegen.cmake` is empty.

## Check 2: the seven trap-route gates, control against treatment

- **The run:** c4/mcd2/run.sh on the runtime lane's kit-trap-kcf2. The kit's SHA256SUMS were verified at the start of
  the run, and all four pinned inputs match its manifest:
  - qemu ea5c05f31d93feb2;
  - fw_jump 67115ce6494bb87d;
  - Image 743df74020843af0;
  - rootfs dd2dd8ffff780743.
- **The arms:**
  - control: dev 2e2d65981ec8 (c4/wt-mcd-ctl2);
  - treatment: the same plus the flip 34a7bcd4b0b2 (c4/wt-mcd-trt2).
  - Both use llvm-devf048, run-arm.sh `--mode off` with ROUTE=trap, and JOBS=12.
- **Timing:**
  - Both builds rc 0 (14:15:47Z and 14:20:02Z).
  - The control's gates finished at 15:19:57Z.
  - The treatment's gates finished at 17:48:56Z, after waiting on the global QEMU lock.
  - Each arm's gates ran under one hold of the global qemu.lock.

**The images (listed before the gates ran):** 14 differ and 5 are the same.
- **Different:** every application image. That is contract, fp, hosted, malloc, node, noreturn and pthread .dom, the
  four memcached .doms, and the mruby, perl and sqlite builds.
- **The same:** the two native images and the three libc archives.
- So the treatment's applications carry the flipped flags, and the runtime they link is unchanged.

### Bar 1: the control is complete. Holds.

Every gate ran, with no row NOT RUN or INCOMPLETE. Every runner printed TRAP_ROUTE naming Image 743df74020843af0, and
trap_route_verified is true on every boot. The control against trap-arm5:

| gate | rc | control | trap-arm5 |
|---|---|---|---|
| hosted | 1 | 90/94 | 90/94 |
| runtime | 1 | 38/44 (6 tests false) | 38/44 |
| nodes | 0 | 16/16 | 16/16 |
| malloc | 1 | 20/21 | 20/21 |
| fp | 1 | 7/11 (4 tests false) | 7/11 |
| pthread | 1 | 5/15 (10 tests false) | 5/15 |
| memcached | 1 | 87 PASS / 22 FAIL | 86 PASS / 23 FAIL |

- No gate passes fewer than trap-arm5, so there is no finding for the runtime lane.
- memcached passes one more check, which the prediction ("at or above") allows. Which check it is was not identified.

### Bar 2: `compare.py arm-ctl arm-trt` reads IDENTICAL. Holds.

- **compare.py:** exit 0, route trap on both, and VERDICT IDENTICAL. Every gate is IDENTICAL with every row run:

  | gate | rows run |
  |---|---|
  | hosted | 3/3 |
  | runtime | 25/25 |
  | nodes | 4/4 |
  | malloc | 17/17 |
  | fp | 1/1 |
  | pthread | 1/1 |
  | memcached | 30/30 |

- **Equal on both sides:** every gate's FAIL set, its JSON results, and memcached's per-fixture rows: fx18 and fx24
  FAIL, pthread exit 134, normal1/normal2/usr1/marker 2/5.
- **The comparison can fail.** I planted a copy of the treatment arm with one malloc check (reuse-stale) flipped from
  PASS to FAIL. Against that copy, compare.py reads malloc DIFFERENT (FAIL=2, PASS=19), VERDICT DIFFERENT, exit 1.

**Prediction: IDENTICAL. Holds.**

## What this does not show

- That dev's runtime builds B5TL1's images (ISSUES C-88, the runtime lane's landing). Check 1 pinned the runtime half to
  sdk-traplean1.
- Any time: neither check is a measurement.
- The failing gate rows themselves: they fail identically on both arms, as on trap-arm5, and belong to the runtime
  lane's trap-route work.
- The module route: its run was stopped and is not read (Amendment 1).
