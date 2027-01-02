# b5b2-optab: the cycle cost of B5TL1's capability instructions, in simulation: results (2026-12-03)

Pre-registration: PREREG.md, 3dff09fde5ea, with Amendments 1-4, each pushed before the cut it governs:
- f92a73e10401: rtl's review;
- b8b4a87f7ac7: Amendment 1, SHRINK's roles;
- 226ec599ea0e: Amendment 2, the print path and loop placement;
- 540a0fb6198c: Amendment 3, the warm pass;
- 67d5a7139ce7 / dd9793543ac2: Amendment 4, the second-pass metric.

The test: capstone-ariane compiler/b5b2-optab 6e4460444, the fifth cut. The rtl lane ran it. Cuts 1-4 were void or not
tables, as the amendments record.

**Every check passes on both cores.** The resident costs, per op above its integer twin:
- **+1.63 cycles** for a capability FLU op whose source register (rs1) is read again before it commits: cincoffset(imm),
  scc, shrinkto, shrink and movc alike;
- **+2.25** per pair when a load reads a just-issued FLU op's rs1 (F1);
- **+1.13** for ldc against ld;
- **+1.63** for stc against sd; **a same-register price, not the price of an stc** (note 2027-01-02): arm 27's body stores one
  source register eight times (`B_STC`, `STC(s9, s6, 0..112)`, b5b2-optab.S:113 at 6e4460444), and an stc also writes its
  source (decoder.sv:1547 at b42c8c644, `rd = rs2`), so each stc waits for the previous one. The rtl lane's simulation on
  e4040462f (relayed by the runtime lane) reads +0.03 per stc over sd for eight different source registers;
- **+0.75** per stc;ldc pair against sd;ld (its stcs also all store s6, `B_STCLDC`, b5b2-optab.S:115);
- **+1.0** per global access for the SHRINKTO in B5TL1's global shape.
- A capability op whose result feeds the next one through rd == rs1 costs nothing extra for cincoffset(imm), scc
  and shrinkto. The exceptions: shrink's rd-in/out chain costs +0.875, and movc's alternating chain +1.63.

## Provenance (rtl's runs; values re-read here)

| core | worktree | rtl commit | dirty | cycles to SUCCESS |
|---|---|---|---|---|
| Full, b42c8c644 | comb-wt (.sup/optabF5) | 6e4460444 | no | 248,655 |
| +Spatial, 14f2ef81a | s2fix-wt (.sup/optabS5) | d237ac46c = 14f2ef81a + this branch's five commits | no | 245,329 |

- **Settings, both cores:** memory delay 12, seed 1, time_out 6,000,000. The +CAPSTONE_SIM_DEBUG_MINT scaffold is on
  for CAPPRINT only; no arm uses a custom-3 op. SUCCESS with tohost 0.
- **The loaded image is identical on both cores:** objcopy -O binary sha256 44908a9260dbd5c7…, 54,112 B.
- **This lane re-read all 108 printed values from each core's RVFI trace.** They are the t4 loads at 0x80000258, which
  feed the CAPPRINTs. The two cores are value for value identical and equal rtl's figures.
- **rtl's grader** (its scratchpad, optab/grade.py) reads the same values and exits 1 on any failed check. It rejects
  the void first cut and cuts 3 and 4.

## Checks

1. **instret:** 1,283 on every 1,024-op arm, 1,539 on arms 30 and 31, so equal within every pair. PASS.
2. **Traps:** 0 (mscratch). PASS.
3. **Positive controls:** arm 32 = arm 12 = 1,411 cycles, and arm 33 = arm 24 = 1,411. PASS, at 0.00 %.
4. **No dead op:** each arm's consume step and ecall commit after its window (rtl, trace). PASS.

## The table

Cycles over 1,024 ops, the second pass, identical on both cores.

| class | arm | twin | per op over the twin |
|---|---:|---:|---:|
| cincoffsetimm, ind (one rs1 ×8) | 3,079 | 1,411 (addi) | +1.629 |
| cincoffset, ind | 3,079 | 1,411 (add) | +1.629 |
| movc, ind | 3,079 | 1,411 (mv) | +1.629 |
| scc, ind | 3,079 | 1,411 (addi) | +1.629 |
| shrinkto, ind | 3,079 | 1,411 (addi) | +1.629 |
| shrink, ind (eight rd, each read and written) | 3,079 | 1,411 (addi rd, rd) | +1.629 |
| cincoffsetimm, cincoffset, scc, shrinkto: chain through rd == rs1 | 2,183 | 2,183 | +0.000 |
| movc, chain (rd and rs1 alternate) | 3,079 | 1,411 (mv) | +1.629 |
| shrink, chain (rd in and out) | 3,079 | 2,183 (add) | +0.875 |
| ldc against ld, same capability base, 8 resident granules | 2,565 | 1,411 | +1.127 |
| stc against sd (one source register, s6, ×8: a same-register chain; see the note above) | 3,078 | 1,411 | +1.628 |
| stc;ldc same granule ×4, against sd;ld ×4 | 4,226 | 3,842 | +0.75 per pair |
| lla; scc; shrinkto; ld, against lla; scc; ld; nop (×2 per body) | 2,821 | 2,565 | +1.0 per global access |
| F1: cincoffsetimm t0, s6; ld through s6, against the ld through x27 (×4) | 3,333 | 2,182 | +2.25 per pair |

**Tag writes per window:** arm 26 (sd) 16, arm 27 (stc) 26, arms 28/29 0, every other arm 0.

**What the numbers say:**
- Every "ind" arm reads one source register eight times, and every class costs the same +1.63/op. The cost belongs to
  the shared rs1, not to the operation. This is F1, the issue-side clobber rtl read in source (issue_read_operands.sv
  :641-661 marks rs1; ariane_pkg.sv:1215 forwards it only for SPLIT, MOVC, CJALR, CCSRRW and STC).
- A chain through rd == rs1 costs nothing above the integer chain.
- movc pays even in its chain, where rd and rs1 alternate. That is consistent with stall_waw_rs1 (rtl, by source),
  but no arm isolates it.
- The load that reads the op's rs1 pays +2.25 per pair.

## Predictions, graded

- **Integer twins**, about 1 cycle per op (about 1,280 plus a small constant): 1,411, with the loop's addi and bnez
  inside the window. HELD.
- **Against C.5a's figures, ±25 %:**

  | op | C.5a | here | change | |
  |---|---:|---:|---:|---|
  | ldc | 2.03 | 2.505 | +23.4 % | HELD |
  | stc | 3.02 | 3.006 | −0.5 % | HELD |
  | stc;ldc pair | 8.0 | 8.254 | +3.2 % | HELD |
  | sd;ld pair | 5.97 | 7.504 | +25.7 % | **MISSED**, just outside |

- **Tag writes**, 0-2 on arms 26-29 with the warm load: **MISSED** on 26 (16) and 27 (26), held on 28/29 (0).
  - The mechanism of the 16 and 26 is open.
  - They are under 3 % of the stores and do not move the op deltas: arm 26's cycles equal arm 24's exactly.
- **Tag writes**, 0 on store-free arms: HELD.
- **F1**, rtl's "holds" branch: HELD. Arms 34 − 35 = +1,151 cycles (+2.25 per pair), and arm 1 − arm 0 = +1.63/op.
- cincoffset(imm), movc, scc, shrink and shrinkto had no predicted values. Their readings are the table.

## What it decides

The codegen targets, ranked by these costs, are the shapes that read a capability op's source register soon after
the op:
- (a) a younger instruction reading the FLU op's rs1, with rd ≠ rs1;
- (b) back-to-back FLU ops on one rs1, e.g. successive `scc x, gp, y`;
- movc in any form.

Each costs about 1.6-2.25 cycles. ldc, stc and the stc;ldc pair cost 0.75-1.6 above their integer twins.

The stage-level ceiling needs the dynamic counts of those shapes. Those come from the F1 census in
tests/lineb-codegen-count (PREREG-trainft, Amendment 1), weighted by this table. The ceiling is computed there, not
here.

## Open

- The tag writes on arms 26 (16) and 27 (26), against the predicted 0-2.
- The shrink chain's +0.875 per op (rd in and out): no mechanism is stated.

## What this does not show

- Miss costs, DRAM latency or the tag path for fresh memory. Every arm is resident by design.
- Silicon: these are simulation cycles.
- The compressed forms: the test is norvc, and B5TL1 uses +c and +cap-base-rvc.
- Whether removing F1 in RTL (rtl's candidate fix, which deletes terms) is timing-clean. That is for synthesis.
