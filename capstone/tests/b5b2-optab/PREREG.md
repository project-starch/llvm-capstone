# b5b2-optab: the cycle cost of B5TL1's capability instructions against their integer twins, in simulation (pre-registration)

Written 2026-12-03 by the compiler lane, before any run. The runtime lane asked for it, for the lead's audit of what
could close Line B's gap to plain RISC-V. On Line B, Full/Plain instructions are 1.034× and time is 1.146× (seven
stages; tests/lineb-codegen-count RESULTS), so the gap is time per instruction. This table ranks the capability
sequences the compiler emits by what they cost per instance, so codegen work goes where the cycles are.

The rtl lane owns the harness and the calibration. It reviews this, then runs it.

## The test

capstone-ariane branch `compiler/b5b2-optab` at 6a1f7fa4d (rtl's review applied over ac7b28b3c; SHRINK fixed at 76e172e2c, Amendment 1), cut from b42c8c644: `verif/tests/custom/capstone/b5b2-optab.S`, listed in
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
| 20/21, 22/23 | shrink (amended: see Amendment 1) | addi rd, rd, 0 / add |
| 24/25 | ldc, 8 resident granules | ld through the same capability base |
| 26/27 | stc, 8 granules | sd through the same capability base |
| 28/29 | stc then ldc of the same granule, ×4 | sd then ld |
| 30/31 | lla; scc; shrinkto; ld (the global-access shape B5TL1 emits), ×2 | lla; scc; ld; nop |
| 32 | control: arm 13's slot with scc replaced by addi | must read arm 12 |
| 33 | control: arm 25's slot with ldc replaced by ld | must read arm 24 |
| 34 / 35 | cincoffsetimm t0, s6 then ld through s6, ×4 / the same with the ld through x27 | rtl's F1 pair, below |

- **Twins of ops riscv-base never executes** (scc, shrink, shrinkto) are one-cycle ALU ops of the same dependency shape.
  The difference is the op's cost above a one-cycle op, and the arm's absolute cycles are its whole cost.
- **The encodings are B5TL1's own.** The assembled `scc t0, a0, s7` is 0x0b7512db, the same layout as B5TL1 mcf's
  `scc s7, gp, a6` (0x0b019bdb, authority in rs1). SHRINKTO is `.insn i 0x5b, 0x0`, as in b5b2-r32-shrinkto.S. The test
  assembles and links with riscv64-unknown-elf-gcc and the testlist's options.

**rtl's review (2026-12-03), applied before any run:**
- **No integer-base load arm.** In the protected U context an untagged base raises 24 (load_store_unit.sv
  cap_violation_detection at b42c8c644), and B5TL1 never runs that shape in U.
- **Arms 26-29 load one word of arr2 in their setup.** arr2 is on page_a, which S's stores marked, so the TWC holds the
  tag word before the window.
- **A third value per arm: hpmcounter3,** with mhpmevent3 = 26 (tag writes). Each arm prints cycles, instret and tag
  writes.
- **The F1 pair (34, 35)** isolates the audit claim rtl confirmed in source at b42c8c644:
  - capability FLU ops mark rs1 clobbered (issue_read_operands.sv:641-661);
  - rs1 is forwarded only for SPLIT, MOVC, CJALR, CCSRRW and STC (ariane_pkg.sv:1215);
  - so a younger reader of rs1 waits for the op's commit.
  The "ind" arms 1, 5, 13, 17 and 21 read one source eight times, so with F1 they measure F1 as well as the op.
- **Linearity:** every capability in the arms comes through LDC and decodes NONLIN (rtl, fmt_md_type at b42c8c644), so
  movc and cincoffset never null their source.

## Checks (rtl's, held before any figure is read)

1. **instret:** over the window it is equal between each arm and its twin, which have the same op count. An arm that
   differs is VOID.
2. **Traps: 0.** Any trap voids the run.
3. **Positive controls:** arm 32 within 1 % of arm 12's cycles, and arm 33 within 1 % of arm 24's. If either fails,
   the window does not measure the op, and the table is VOID.
4. **No dead op:** the consume step after each window (the test's CONS_* and C_* macros), read in the RVFI trace.

## Predictions

- **Integer twins** (addi, add, mv; independent and chain): about 1 cycle per op on CVA6, so a window of about
  1,280 cycles plus a small constant.
- **ldc, stc and the pair:** within ±25 % of C.5a's readings as rtl relayed them. ldc 2.03 and stc 3.02 cycles per op;
  the stc;ldc pair 8.0 against 5.97 for sd;ld. rtl's sim tracks silicon within 1-9 % on resident loops.
- **Tag writes (rtl's):** about 0-2 per window on arms 26-29 with the warm load; 0 on every arm without a store.
- **F1 (rtl's):**
  - If F1 holds, arm 34 exceeds arm 35 by about the issue-to-commit latency per pair (a few cycles), and arm 1 lies
    well above arm 0 (several cycles per op, not about 1).
  - If it does not, 34 ≈ 35, and arms 1 and 0 differ by about 1 cycle per op or less.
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

## Amendment 1 (2026-12-03, before any reading): the first cut is VOID; SHRINK's operand roles fixed (76e172e2c)

**The void cut.** rtl ran 6a1f7fa4d on both cores: b42c8c644 in comb-wt, and 14f2ef81a plus this branch (8667c9f47),
both clean, memory delay 12, seed 1. Both runs hit the cycle limit with no CAPPRINT.
- The first trap was at 0x80001004 in arm 21, `0x031b12db` = `SHRINK(t0, s6, a7)`, mcause 0x18. Arms 0-20 took none.
- The handler's skip then ran through the remaining arms.
- By check 2 the run is VOID. Nothing was read from it.

**The cause, the compiler lane's error.** The test passed SHRINK the capability in rs1 and a length in rs2. On this core
(capstone_flu_unit.anvil func SHRINK at b42c8c644):
- the capability is **rd**, read and written, and must be tagged;
- rs1 and rs2 are **integers**, the new start and end, with rs1 < rs2 and both inside rd's bounds;
- a capability in rs1 or rs2 raises UNEXPECTED_OPERAND.

The compiler's own SHRINK has the same form: `(outs GPCR:$rd), (ins GPCR:$cap_in, GPR:$rs1, GPR:$rs2)`, with
`$cap_in` tied to `$rd` (CapstoneInstrInfo.td). B5TL1 emits it that way, e.g. mcf `scc a7, gp, a1; shrink a7, a1, a6`.
So the error was in the test only.

**The fix (capstone-ariane 76e172e2c):**
- **arm 21:** setup MOVCs child 0 into each of the eight rd registers (non-linear, so movc copies), with
  a6/a7 = [page_a, page_a + 64), child 0's own bounds. The body is `shrink tN, a6, a7` ×8: legal on every repetition,
  and it leaves each capability unchanged.
- **arm 23:** the same with t0 alone, from a fresh LDC.
- **arm 20, the twin:** reads and writes its own rd, `addi tN, tN, 0` ×8, so its dependency shape matches SHRINK's
  rd-in/rd-out.
- arm 22 is unchanged (`add t0, t0, a6`, a serial chain).

**The other ops' roles, checked against the same file** (a role error that does not trap would read validly):
- MOVC: rd, rs1.
- CINCOFFSET: rd, rs1 a capability, rs2 an integer.
- CINCOFFSETIMM: rd, rs1 a capability, imm.
- SCC: rd, rs1 a capability (the authority), rs2 an integer (the cursor).
- SHRINKTO: rd, rs1 a capability, imm.
- **Each matches the test's use.** The assembled SHRINK in arms 21 and 23 decodes as rd x5, rs1 x16, rs2 x17.

The checks, the predictions and the rule are unchanged.

## Amendment 2 (2026-12-03, before any reading): the second cut is not a reading either; the print path and loop placement fixed (6620195fc)

**What rtl read** from 76e172e2c on both cores, from the trace (nothing printed):
- **No trap:** every arm ran. The one M entry before the end is the final S ecall (cause 9).
- **The print never ran.** It was a register-alias error, the compiler lane's: t5 is x30, the M continuation, and
  the arm bodies write t5. So M's `jr x30` after the final ecall jumped into page_a. Likewise t3 is x28, the trap
  counter, which s_trap overwrote.
- **Check 3 FAILED on placement, not on the op.** Arm 33 reads 1,568 cycles against arm 24's 1,823 (14.0 %), but the
  two are byte-identical code. Their loops sat at different offsets in a 64-byte fetch block (24 at 36, 33 at 52): 255
  cycles, 2 per iteration. Every pair was misplaced the same way. This is the fetch-placement sensitivity of the
  placement band, inside the test.
- The b42c8c644 and 14f2ef81a cores read value for value identical on all 108 numbers.

**The fixes (capstone-ariane 6620195fc), outside the arm bodies:**
- M's S-ecall branch returns to m_after_s by label.
- The M trap count is kept in mscratch and printed from it.
- ARM() aligns its loop to 64 bytes after `li s8, ITERS`. The padding runs outside the window. All 36 loops now start
  at offset 12 of their fetch block: 34 bodies of 36 bytes, and arms 30 and 31 of 44 bytes each (their lla is two
  instructions). Checked on the assembled image.

**Unchanged:** the checks, the predictions and the rule. **The stop:** if check 3 still fails with placement equal,
the window does not measure the op, and the table stops there.

The previews rtl relayed from the trace of 76e172e2c are not readings: check 3 had failed on them.

## Amendment 3 (2026-12-03, before any reading): the third cut is not a table; a warm pass per arm (c6d4a6f24)

**What rtl read** from 6620195fc on both cores: SUCCESS, traps 0, and every loop at offset 12. Check 3:
- arm 32 against arm 12, 1,564 = 1,564: PASS;
- arm 33 against arm 24, 1,564 against 1,874 (16.5 %): **FAIL.**

So by Amendment 2's stop rule this cut is not a table.

**The cause, from commit times in the trace.** The steady state is equal, 10.96 against 11.02 cycles per iteration.
All 317 extra cycles sit in arm 24's FIRST iteration (rdcycle to first bnez: 478 against 161).
- Arm 24 is the first arm to load arr+16, +48, +64, +80, +96 and +112.
- S's stc stores into arr did not allocate, because the D$ is write-through and no-write-allocate.
- So arm 24 paid about six cold misses inside its window. Arm 33, which runs later, found the lines warm.

**The fix (c6d4a6f24):** ARM() runs BODY once after SETUP and before the window. That warms each arm's D$ lines, TWC words
and verdicts with its own accesses.
- The loop code's own first-iteration I$ cost is common to every arm and cancels in each pair.
- Loop placement is unchanged: every loop starts at offset 12, as checked on the assembled image.
- Arms 26-29's setup load is now redundant but harmless.

**Unchanged:** the checks, the predictions, the rule, and the stop rule (a failed check 3 stops the table). The values
rtl relayed from cuts 2 and 3 are not readings.

## Amendment 4 (2026-12-03, before any reading): the fourth cut is not a table; the reading is a second pass of the same loop (6e4460444)

**What rtl read** from c6d4a6f24 on both cores: SUCCESS, traps 0.
- **Check 3:** arm 32 = arm 12 PASS; arm 33 against arm 24, 1,564 against 1,459 (7.2 %), **FAIL.** By Amendment 3's
  rule this cut is not a table.
- **The cause is the window's entry term, not the op.** Arm 24's first iteration took 56 cycles, and arms 33, 32 and
  12 took 161. The 127 remaining iterations are equal (1,399 / 1,399 / 1,397 / 1,397). The entry cost is one-off and
  varies by arm (478 in cut 3, 56 after the warm pass). A whole-window measure carries it.
- **Steady state, from the trace, is exact on both controls:** 11.00 = 11.00 and 11.02 = 11.02 cycles per iteration.
  The values rtl relayed from it are not readings.

**The metric, from here on** (rtl's proposal, in the test so that the printed values are the reading):
- The window runs twice over the same loop code: `li tp, 2; 2: li s8, ITERS; .balign 64; <reads>; loop; <reads>;
  addi tp, tp, -1; bnez tp, 2b`. The stored and printed values are the SECOND pass's.
- The first pass warms the loop's own I$ lines, the D$, the TWC and the predictors with the exact code measured, so
  the entry term is common to every arm.
- tp (x4) is written by nothing else. On the assembled image the only tp writers are each arm's own li and addi, 36
  of each.
- Every loop still starts at offset 12.

**Unchanged:** check 3 at 1 %, every other check, the predictions, the rule, and the stop rule.
