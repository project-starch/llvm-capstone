# b5b2-optab: the cycle cost of B5TL1's capability instructions against their integer twins, in simulation (pre-registration)

Written 2026-12-03 by the compiler lane, before any run. The runtime lane asked for it, for the lead's audit of what
could close Line B's gap to plain RISC-V. On Line B, Full/Plain instructions are 1.034× and time is 1.146× (seven
stages; tests/lineb-codegen-count RESULTS), so the gap is time per instruction. This table ranks the capability
sequences the compiler emits by what they cost per instance, so codegen work goes where the cycles are.

The rtl lane owns the harness and the calibration. It reviews this, then runs it.

## The test

capstone-ariane branch `compiler/b5b2-optab` at ac7b28b3c, cut from b42c8c644: `verif/tests/custom/capstone/b5b2-optab.S`, listed in
`testlist_b5b2.yaml`.
- **Skeleton:** b5b2-srvcost.S, as rtl directed.
  - M builds b5b2-mtrap.S's table and a CSMINT root over page_a, then enters S with srevroot set.
  - S derives 8 children and stores them with stc.
  - Each arm is one entry into the protected U context, timed there by rdcycle and rdinstret.
  - cost-tab.S is not the base: it is a P1 test whose capability arms follow CAPENTER, which is illegal on Line B.
- **Window:** 128 iterations of one 8-op body, so 1,024 ops plus 256 loop ops.
  - The arm and its twin share the body shape; only the op differs.
  - After the window, outside it, each arm consumes its results: a load through every capability result, or a sum of
    every integer result. So no op is dead.
- **Runs without the sim-only mint scaffold** (NO_SIM_MINT=1), as on silicon.
- **Two cores, one model build each:** b42c8c644 (Full) and 14f2ef81a (+Spatial, its own build: CAPSTONE_SPATIAL_ONLY
  is a config-package define and pulls in the life stub).
- **rtl's settings:** memory delay 12, --sv_seed 1 recorded, a clean tree, a provenance line. The delay calibration is
  rtl's cost-tab-ld-m on the same model build.
- **Every figure is resident-only.** The sim's memory latency is a fixed testbench delay, not DRAM, and no arm misses
  the D-cache by design. rtl's per-miss structural counts go beside the table, not into it.

| arms | capability op | its integer twin |
|---|---|---|
| 0/1, 2/3 | cincoffsetimm, independent / chain | addi |
| 4/5, 6/7 | cincoffset | add |
| 8/9, 10/11 | movc | mv |
| 12/13, 14/15 | scc (authority a child capability, integer cursor) | addi |
| 16/17, 18/19 | shrinkto 64 | addi |
| 20/21, 22/23 | shrink (length 64) | add |
| 24/25 | ldc, 8 resident granules | ld through the same capability base |
| 26/27 | stc, 8 granules | sd through the same capability base |
| 28/29 | stc then ldc of the same granule, ×4 | sd then ld |
| 30/31 | lla; scc; shrinkto; ld (the global-access shape B5TL1 emits), ×2 | lla; scc; ld; nop |
| 32 | ld through an INTEGER base, the addresses of 24 | (twin of 24) |
| 33 | control: arm 13's slot with scc replaced by addi | must read arm 12 |
| 34 | control: arm 25's slot with ldc replaced by ld | must read arm 24 |

- **Twins of ops riscv-base never executes** (scc, shrink, shrinkto) are one-cycle ALU ops of the same dependency shape.
  The difference is the op's cost above a one-cycle op, and the arm's absolute cycles are its whole cost.
- **The encodings are B5TL1's own.** The assembled `scc t0, a0, s7` is 0x0b7512db, the same layout as B5TL1 mcf's
  `scc s7, gp, a6` (0x0b019bdb, authority in rs1). SHRINKTO is `.insn i 0x5b, 0x0`, as in b5b2-r32-shrinkto.S. The test
  assembles and links with riscv64-unknown-elf-gcc and the testlist's options.

## Checks (rtl's, held before any figure is read)

1. **instret:** over the window it is equal between each arm and its twin, which have the same op count. An arm that
   differs is VOID.
2. **Traps: 0.** Arm 32 alone may trap, if an integer base is refused in a protected U context. The handler skips the
   trap and counts it. If the count is non-zero, rtl's trace attributes each trap. A trap outside arm 32 voids the run;
   one inside it voids arm 32 only.
3. **Positive controls:** arm 33 within 1 % of arm 12's cycles, and arm 34 within 1 % of arm 24's. If either fails,
   the window does not measure the op, and the table is VOID.
4. **No dead op:** the consume step after each window (the test's CONS_* and C_* macros), read in the RVFI trace.

## Predictions

- **Integer twins** (addi, add, mv; independent and chain): about 1 cycle per op on CVA6, so a window of about
  1,280 cycles plus a small constant.
- **ldc, stc and the pair:** within ±25 % of C.5a's readings as rtl relayed them. ldc 2.03 and stc 3.02 cycles per op;
  the stc;ldc pair 8.0 against 5.97 for sd;ld. rtl's sim tracks silicon within 1-9 % on resident loops.
- **cincoffset(imm), movc, scc, shrink, shrinkto:** no value is predicted. These are the readings no one has, and the
  table exists for them. Each is recorded, chain and independent.

## What it decides

For each class c, extra cycles per instance d_c = (arm − twin) / 1,024. Weighting d_c by the class's executed count
per stage gives the class's estimated cycle share. The counts are the capmix class vectors of B5TL1's twin counts,
lineb-codegen-count and spec8 LSHOFF.
- **The ranking:** the classes with the largest d_c × count are the codegen targets, and the compiler lane's lever
  inventory is re-ranked by them.
- **The reading of a small total:** if Σ_c d_c × count explains little of a stage's time per instruction against
  Plain, the gap is not in these ops' resident cost. It would then lie in misses, the tag path or the kernel, which this
  test does not see. That is a result too.

## What this does not show

- Miss costs or DRAM latency; the tag path for fresh memory (rtl's 513 blind tag writes per 512 stores is a separate
  reading).
- Silicon: these are simulation cycles on resident data.
- The compressed forms: the test is built with norvc, and B5TL1 uses +c and +cap-base-rvc.
