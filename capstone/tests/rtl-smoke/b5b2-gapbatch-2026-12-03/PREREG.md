# b5b2-gapbatch-2026-12-03: the RTL gap batch (F1-A, F2, auipcgp) on silicon, with auipcgp's compiled twins (PREREG)

Runtime lane, 2026-12-03. Written before the seals exist and before any boot. These are levers 1a, 1b and 7 of the
2026-12-03 performance audit ("делай всё").

## The seals (filled in by Amendment 1 when the rtl lane grades them)

The rtl lane's batch, pre-registered at llvm-capstone land/rtl-gap-batch 20f3497bd8b3 (plans/2026-12-03-gap-batch.md):
- **Full:** capstone-ariane gap-batch 8cce17865 = b42c8c644 + F1-A + F2 + auipcgp decode.
- **+Spatial:** gap-batch-spatial 56a2b305f = the same change content on 14f2ef81a.

What each change does:
- **F1-A:** a FLU op no longer claims its rs1. In sim, a same-rs1 reader reads as the integer twin: optab +1.63 → 0
  cycles per op, and the ld-through-rs1 pair +2.25 → 0.
- **F2:** an LDC frees the load unit like a load.
- **auipcgp:** the decode only. It changes nothing for code that does not use it.
- 95-test sweep: on and off identical in status, every printed value and the full RVFI trace (03a39d99073c).

**Amendment 1 will give each seal's name, sha256, WNS and the gate's keys.** No boot on a seal before that amendment
is pushed, and every flash follows the board-run procedure.

## Images

**(a), unchanged campaign images.** Their hashes equal the campaign's (SHA256SUMS.camp; CF-g1b matches
592d6e9bef95d83c…, as cited in campaign Amendment 3):

| image | sha256 | bytes |
|---|---|---|
| CF-B5TL1-g4mk | e82d42ebe558cb18ba37eb63983fda8dc1b59902712dbdddb5d7a219244ec9ef | 19,565,064 |
| CS-B5TL1-g4mk | 323afc81e43818b189b7870fe723ba57ed157b2ec7e141e16324a7bfc3df47b5 | 19,565,064 |
| CF-B5TL1-g1b | 592d6e9bef95d83c51408fe739fb4a70b629dd2b1cf47525a388871360ed2f2b | 19,565,064 |
| CS-B5TL1-g1b | 9aa435b45cafab29a1842145c5038c1dd0c796b9e76ea01bb09a9bca871486d7 | 19,565,064 |
| CF-B5TL1-g2i | a7056375868e93af67f482ef1473f67902e6d4591854d2e1392c5537a2b0caa9 | 17,467,912 |
| CS-B5TL1-g2i | d4f6eca29a5cf00c2b12853067e9013307c8e042e3d6d2c404f1edcc70ffefba | 17,467,912 |
| CF-gtr (gcc train01, the train kit's gtr/img/CF) | 4db7ede22d62e5b51f28720453de35514ef4b5cd9f9ad54e5fb2f1eb291a41cd | 21,662,216 |
| CS-gtr | 90c0edeacde433a3a7cddbc1ed8a90146ff3fae42c3d85987ec2c982f3b0634a | 21,662,216 |

**(b), the same stages compiled with auipcgp** (the compiler lane's c4/agpkit, build.sh). Each campaign overlay is
copied, and only bin/native is replaced by arm B5TL1D1G. The compile is B5TL1's flags plus
`-Xclang -target-feature -Xclang +cap-auipcgp`, by dev's compiler (clang 256ba50b8238; llvm-c9 has no auipcgp).
- Identity arm B5TL1D1, dev's compiler without auipcgp: 10 of 11 executables are byte-identical to B5TL1.
- cpugcc_r differs only by its embedded version string (.rodata placement) and C-57's recorded reorder of three loads
  in mcf.o. Both are attributed in tests/measured-codegen-default check 1.
- So (b) − (a) is auipcgp everywhere, plus those two in gcc.

| image | sha256 | bytes |
|---|---|---|
| CF-AGP-g4mk | 83263fcba6a50e5fe9f0924ee8dfacc3c1d2bc2d7fb3c36d88d5cb36cb048496 | 19,565,064 |
| CS-AGP-g4mk | 1ff6f72a3c5a48776768326eaba53adb1704454f6d27200f6683bcd161ab3ac8 | 19,565,064 |
| CF-AGP-g1b | 2cc4bc4349928d1e9976b0ccb399078464d8adcc4ee51ed92a6f73277be338c2 | 19,565,064 |
| CS-AGP-g1b | 60f3f7f66a736f43b7ddd95ed0f5e68232ce1bcf6ea691ba24a7757fbb2aace8 | 19,565,064 |
| CF-AGP-g2i | aa3db6dbf1c6bed8233c71627de9645599cfcd4814d3645c059beef908629b28 | 17,467,912 |
| CS-AGP-g2i | c1533d91f7ce987ebb957ca6f8e2f87d50df0a6063b1ee17a91539b8b4d118e1 | 17,467,912 |
| CF-AGP-gtr | c59c5ac3fcb3704e8e611d7dd351e5db9f04863f4d0848ac4405f41a37b39518 | 21,662,216 |
| CS-AGP-gtr | 97cbe1069cd79f9b7d3a9d38f39593f3b6e5886c59a8678f32b4931d4ce22ea3 | 21,662,216 |

The (b) images boot only after their twin replay reads EQUAL on every stage's SPEC-HASH set against the campaign's
twin of the same group (compare.py, the compiler lane; the amendment that admits them cites it). A (b) image whose
twin reads DIFFERS is out.

## Sessions

One per seal, on one board, with every pair on the same board and seal:
- **short groups,** in the order (a) g4mk, (b) g4mk, (a) g2i, (b) g2i, then the same four again;
- **long groups,** (a) g1b, (b) g1b, (a) gtr, (b) gtr.
- The +Spatial session repeats the order with the CS and CS-AGP images.
- If the (b) images are not yet admitted when a seal is ready, its (a) boots run first, alone, and the (b) boots join
  the next free slot on the same seal and board.
- Boot 01 on each seal is its Tier 1: it must reach /init. On failure, one re-run, then STOP and flash back.
- Bounds, gates and graders are the campaign's: grade v2, SPEC_STAGE_ROOT per group as the campaign sets it, and
  g4mkroot for g4mk. The gtr images use the train kit's root.
- Every flash is sealed, its sha256 checked before the flash and the name read back after it. The known-good seal
  (b42c8c644, or 14f2ef81a for +Spatial) is restored at each session's end.

## Predictions (written before the seals and before any boot)

Every output hash equals the campaign's, or the train kit's twin for gtr. An unequal hash voids that row and is
reported as a defect of the batch.

**H1, the hardware levers: (a) on the new seal against the campaign mean of the same image on b42c8c644 / 14f2ef81a.**
The reference is the same board where the campaign has one. Otherwise it is the cross-board reference, with the
campaign's measured board offset (0.06-0.9 %) stated beside it.
- g4mk (perlbench makerand) is faster by 1.5-4.0 %. That is the compiler lane's F1 ceiling of 2.7-3.7 % (F1 census
  RESULTS-trainft, 25 MHz), plus F2.
- nab is faster by 0.5-2.0 % (F1 ceiling 1.1-1.6 %).
- imagick, lbm, xz and mcf are faster by 0-1.5 %.
- **No stage is slower by more than 0.3 %.** A slower stage is reported, not explained away.

**H2, auipcgp: (b) against (a) on the same seal and board.**
- perlbench makerand faster by 0.5-2.5 % (P1's AGP2 prior: 2.14 % fewer instructions).
- gcc train01 faster by 0.3-1.5 % (prior: 1.36 % fewer instructions).
- Every other stage within ±0.3 %.

**H3, the +Spatial session reads H1 and H2 in the same direction.** The bands are not tightened for it.

## Does not establish

- The gap at the paper's footing on its own. The Plain arm does not run here; Full/Plain from these rows uses the
  Plain campaign's means, cross-session.
- x264 and gcc test. gcc is read on train01 only, as the lead directed.
- The +Spatial arm's software, which is the same as Full's.

## Amendment 1 (runtime lane, 2026-12-03): the seals, the first-boot kit, and one band revised; before any boot

**The seals.** Graded PASS on every pre-registered key by the rtl lane. The record is llvm-capstone
land/rtl-gap-batch 9217d737554d (plans/2026-12-03-gap-batch.md), and the board lane holds the full names.

| arm | tag | source tree (GB_TAG) | bitstream sha256 | WNS clk_out1 | placed LUT / FF | fallback |
|---|---|---|---|---|---|---|
| Full | 8cce17865 | capstone-ariane gap-batch 8cce17865 | b5ed8a1c619f8f6a106656204e2042bb22815a3aff69e0657924d01adc0f2e4b | +0.804 (band [−3.135, +4.345]) | 149,222 / 68,826 | b42c8c644 |
| +Spatial | 56a2b305f | capstone-ariane gap-batch-spatial 56a2b305f | ac8a61d887f0d17b59323daed66dd233dc31e74a424f21dc17aedf30e358f31c | +1.190 (band [−1.382, +6.098]) | 140,760 / 63,640 | 14f2ef81a |

- Both are 11,443,722 B, with congestion 4 and 3, and 0 loops.
- The names end `…-r80-r77-gap_8cce17865.bit` and `…-r80-r77-spatial-gap_56a2b305f.bit`. Each tag is its seal's
  source-tree commit, so the first-boot kit's vector columns are keyed by those tags directly.

**First boot on each seal: gap-batch-bare-2026-12-03.** This is the rtl lane's kit (land/rtl-gap-batch e6d0a397ffca,
capstone/tests/rtl-smoke/gap-batch-bare-2026-12-03; images from capstone-ariane gap-kit fd8b41648). It runs right
after the flash and before any Linux image, in order:
- sublet-life (the control);
- b5b2-f1hazard;
- b5b2-f2ldc;
- b5b2-auipcgp-smoke.

It is graded against that kit's vectors for this seal's column.
- **Anything other than AS PREDICTED is STOP:** a VOID boot, a FAIL, a wedge, or a seal that does not read back after
  the loads. Then flash back, and no SPEC boot follows.
- **No re-run,** except for a load that never starts, which is re-run once (the bare runner's rule since 11-26).
- **auipcgp-smoke's AS PREDICTED is required.** It is the one image that tells the new Full seal from b42c8c644, which
  traps twice. sublet-life alone matches both.

**The gtr size proof.** The first gtr boot on each seal (21,662,216 B, never run on these seals) must reach /init. A
failure gets one re-run, then STOP and flash back, as the campaign did for 14f2ef81a.

**H2's band for perlbench makerand is revised before any boot.** The compiler lane's twin count (lane cc189b066610,
tests/auipcgp-lineb/RESULTS.md) reads makerand at −7.495 % instructions under auipcgp. The band in this PREREG
(0.5-2.5 %) came from P1's full-test prior (2.14 %), attached to an input the prior never measured; the compiler lane's
own pre-registration made the same mistake. The other stages' counts held their priors:
- gcc train01 −1.355 %;
- xz −0.12 %;
- the rest ≤ 0.04 %.

**New H2 band for g4mk:** faster by 2.0-7.5 %. The time share sits below the instruction share, because each auipcgp
replaces a cheap integer sequence. The other H2 bands are unchanged.

## Amendment 2 (runtime lane, 2026-12-03): the rtl lane's tag-expose kit rides on the Full session; before any boot

On board 1, on the Full seal 8cce17865, right after gap-batch-bare-2026-12-03 reads AS PREDICTED and before the first
SPEC boot, the session runs the rtl lane's **tag-expose-bare-2026-12-03**:
- llvm-capstone land/rtl-tagexpose-kit, kit 1b6de9e06174, grader baa07ae04f8e;
- three cold bare boots: sublet-life, tag-expose-21, tag-expose-64;
- graded by `grade-tag-expose.py <session dir> 8cce17865`, whose 15-case self-test passes from the committed tree.

It is the silicon check of lever 1's exposure. Its predictions and VOID rules are that kit's own.
- Its outcome does NOT gate the SPEC boots: every image is a cold JTAG load, so neither a MISS nor a VOID carries
  into the next boot.
- A wedge, or a seal that does not read back, is a STOP as for any boot.
- The SPEC rows, predictions and analysis of this kit are unchanged.

## Amendment 3 (runtime lane, 2026-12-03): the (b) images are admitted; before any (b) boot

The compiler lane replayed all eight (b) images on the auipcgp-decoding twins (the trap twin and the spatial twin,
both with x-capstone-auipcgp=true). Each was compared by c4/agpkit/compare.py against the campaign's own twin replay
of the same overlay (run-camp-<p>-<g>; run-gtr-<p> for gcc).
- **compare.py reads EQUAL on every stage of every image, compare rc 0**, each with rc 0, TRAPTEST: done and 0 sublet
  faults. Hash lines per stage: imagick 8, perlbench 557, gcc train01 5, mcf 5, lbm 4, nab 5, xz 26.
- The comparison fires: the CF gtr log with gcc's .s hash replaced reads DIFFERS.
- The gcc native holds 75,790 auipcgp instructions (0 without the feature), so the images execute the new decode.
- Record: compiler/stage2-trap-spec 1252a45d3c6c, tests/auipcgp-lineb/RESULTS.md (lines 112-123).
- The fw_payload sha256 prefixes equal this PREREG's (b) table on all eight: CF/CS g4mk 83263fcb/1ff6f72a, g1b
  2cc4bc43/60f3f7f6, g2i aa3db6db/c1533d91, gtr c59c5ac3/97cbe106.

**So the (b) images are admitted.** If a session is already running (a) alone, the (b) boots join the next free slot
on the same seal and board, in the PREREG's order.

## Amendment 4 (runtime lane, 2026-12-03): gbS's first-boot VOID was a kit defect; one re-run under the corrected column

**What happened.** gbS (board 2, +Spatial 56a2b305f, gbS-b2-20261203T1628) STOPped at gap-batch-bare, as Amendment 1
requires: `sublet-life: E positions differ from the 56a2b305f column at [15, 17, 19, 21, 23]`.
- No SPEC boot ran, and the board flashed back to 14f2ef81a.
- The seal read back before and after the loads.
- The control's causes (1-14) and trap count matched the +Spatial column, and f1hazard, f2ldc and auipcgp-smoke had no
  FAIL.

**Cause, read at source (runtime lane, capstone-ariane 56a2b305f:core/capstone_sublet_life_stub.sv:150-158).** The
spatial-only core's lifetime stub ties its memory channel off (`_mem_ch_write_req_valid = 1'b0`, "no table"). So
nothing in sublet-life writes the pool on +Spatial, and all 20 pool quadwords (positions 15-34) are DRAM residue on
silicon.
- The column's zeros came from the simulator's zeroed memory.
- Board 2, just after KG's Linux boots, held Linux leftovers there.
- The defect is in the kit's +Spatial column, not in the seal. The rtl lane's own account is the same.

**Correction.** llvm-capstone land/rtl-gap-batch bec5a9d2699a (the kit's Amendment 1). Class U is now per column and
machine-readable, as `class_u_positions_1based` in each expected-vectors JSON:
- 56a2b305f: 15-34;
- b42c8c644 and 8cce17865: 25-34, unchanged.
- No vector value changes.
- gbS's first grade stays VOID, and it is not regraded.

**One re-run of the gbS session is allowed** on board 2, after tsPLM250, with the grader reading that field. Everything
else in Amendments 1-3 holds:
- the first boot is still a STOP gate;
- there is no further re-run.

The Full session (gbF) is not affected: the full lifetime unit writes the pool from reset, and all 12 real b42c8c644
captures match every class-E position.

## Amendment 5 (runtime lane, 2026-12-04): a second Full session on 8cce17865 — the perl full test, and N = 2 on the long stages; before any of its boots

**Why.** The Full session (RESULTS 634a3d4377e9) read perlbench only on makerand. The paper's perlbench row is the full
test (makerand + test.pl). The long stages (g1b, gcc train01) are at N = 1 per arm.

**Session gbF2, board 3, after kfast.**
- It opens with FLASH-GAP 8cce17865 (read back), then gap-batch-bare-2026-12-03 on the 8cce17865 column. That first
  boot is a STOP gate with no re-run, as Amendment 1 sets it.
- Then the SPEC boots in this order, then the flash back to b42c8c644:

| # | arm | image (fw_payload.bin) | sha256 | bytes | stage, grader |
|---|---|---|---|---|---|
| 1 | (a) CF perl full test | <hdd>/nested/b5b2/fulltest/pay-kcf-1 | d21ba0b53db1224a48475358d5dbab20f69d2173e2ad17e1ee3c4a1fe5e25e20 | 21,662,216 | B5TL1-500.perlbench_r, bound 21,600 s; graded as below |
| 2 | (b) CF-AGP perl full test | only if a later amendment admits it, citing the compiler lane's twin EQUAL | — | — | — |
| 3 | (a) CF-gtr | as boot 11 of gbF (this PREREG's (a) table) | 4db7ede22d62e5b51f28720453de35514ef4b5cd9f9ad54e5fb2f1eb291a41cd | 21,662,216 | gcc train01, as gbF |
| 4 | (b) CF-AGP-gtr | as boot 12 of gbF | c59c5ac3fcb3704e8e611d7dd351e5db9f04863f4d0848ac4405f41a37b39518 | 21,662,216 | as gbF |
| 5 | (a) CF-B5TL1-g1b | as boot 09 of gbF | 592d6e9bef95d83c51408fe739fb4a70b629dd2b1cf47525a388871360ed2f2b | 19,565,064 | as gbF |
| 6 | (b) CF-AGP-g1b | as boot 10 of gbF | 2cc4bc4349928d1e9976b0ccb399078464d8adcc4ee51ed92a6f73277be338c2 | 19,565,064 | as gbF |

**The perl full-test image** is the nested lane's CF full-test payload, unchanged. It is the payload of all three CF
reference runs (nested-workloads 9f6d4b4fb6cc). Its sha256 was read from disk by this lane.
- It is 21,662,216 B, over C10's 20 MB budget. C10 is overridden by the size rule, as in its three runs.
- Its kernel is kcf: fpga-final plus the pselect6 sigset-pack loader (runtime 1d4ecda3f49f), Image 743df74020843af0.
  The firmware is sbi-keep with KEEP_TAGS and FAST_RDTIME, on caplifive-b5b2.dtb.
- **Boot 1 is that kernel's Tier 1 on 8cce17865, and the size proof.** It must reach /init. On failure, one re-run,
  then STOP and flash back. The campaign's dtb has run on 8cce17865 in gbF (12 boots).
- **Grading** is the nested lane's own:
  - first, `SPEC_STAGE_ROOT=<hdd>/nested/b5b2/fulltest/ovl1/stage-root grade-spec-chain-v2.py UART DIR
    B5TL1-500.perlbench_r` (grader b976d2884c8c42d5). It is expected to read MISS, exit 1, specdiff 1/2: the
    leaky-magic.t lines, as in all three CF runs;
  - then results-ft.py (f56047dac0156a0c) with HDD=<hdd>.
- **The read gate is that kit's expected reading:**
  - control rc 7;
  - @@PSEL protected equal to native, fails=0, rc 138/138;
  - makerand.out 539d02dc;
  - test.out d9e88cdc, differing from SPEC's only at the leaky-magic.t lines.
  Any other test.out is a defect of the batch and is reported.

**References** (b42c8c644): perl full test CF N = 3, 13,689.40 s (boards 1, 1, 2; spread 0.20 %). This run is on board
3, which none of them used, and the ratio names it. gtr and g1b are compared with gbF's own boots 09-12 on the same
seal (board 1), and with the b42c8c644 references as in RESULTS.

**Predictions (before any boot of this session):**
- **P5-1.** (a) perl full test is faster than 13,689.40 s by 1.0-5.0 %. makerand read −4.9 %. F1-A's census ceiling on
  test.pl is 0.7-1.0 %, against 2.7-3.7 % on makerand, so test.pl is expected to gain less.
- **P5-2.** If (b) is admitted, it is faster than (a) by 1.0-3.0 % (twin count: test.pl −1.854 % instructions).
- **P5-3.** Each gtr and g1b stage repeats gbF's reading of the same arm within ±0.3 %.
- **P5-4.** Every hash and output reads as in the reference runs.

## Amendment 6 (runtime lane, 2026-12-04): CF-AGP perl full test admitted as gbF2's boot 2; before any boot of gbF2

**The image.** <hdd>/c4/agpft/pay-kcf-agp/fw_payload.bin, sha256
db0e1010028da0fbbd0139c4696184960b02f09225df22ea54c61cfb26bc22ea, 21,662,216 B. This lane read the hash from disk.
- It was built by the compiler lane by the nested lane's make-payload-ft.sh recipe, on private copies of the kcf tree
  and the ovl1/cf overlay.
- It differs from Amendment 5's boot 1 (d21ba0b5…) in exactly one of 567 overlay files:
  stage/bin/native/perlbench_r_base.native, f3c8c80d → b6be0c481f26c99e (B5TL1D1G, +cap-auipcgp, dev's compiler
  256ba50b8238). B5TL1D1's perlbench is byte-identical to f3c8c80d.
- The kernel's vmlinux.o .text and .head.text are byte-equal to (a)'s.

**Admission.** compare to (a)'s twin reads EQUAL: compiler/stage2-trap-spec c54c1a8eaecc, tests/auipcgp-lineb/RESULTS.md,
section "CF-AGP-ft". On qemu-crv-agp with x-capstone-auipcgp=true:
- makerand.out 539d02dc10fabf70 (SPEC's);
- test.out d9e88cdc9c12ac02 and test.err 94638056a9848704, both equal to (a)'s twin;
- psel fails=0, rc 138/138;
- both commands rc 0;
- the same single leaky-magic.t fault;
- grader v2 perlbench MISS, specdiff 1/2, exactly as (a)'s twin.

**Session.** gbF2 runs it as SPEC boot 2, right after (a)'s boot 1, under the same grading and read gate as boot 1
(Amendment 5), with bound 21,600 s. The order becomes:
1. (a) CF perl full test;
2. (b) CF-AGP perl full test;
3. (a) CF-gtr;
4. (b) CF-AGP-gtr;
5. (a) CF-B5TL1-g1b;
6. (b) CF-AGP-g1b.

P5-2 applies: (b) is faster than (a) by 1.0-3.0 %.

## Amendment 7 (runtime lane, 2026-12-04): the deadline — gbF2 cut to the paper's missing rows, gbS2 extended; before any boot of either

The lead's deadline is Monday 2026-12-07. The paper's rows still missing on the gap seals are perlbench's full test and
x264w, on both seals. So the remaining sessions carry exactly those, and drop the repeats.

**gbF2 (board 3, Full 8cce17865), replacing Amendments 5-6's boot list.** First the flash and the first-boot gate, as
before. Then:

| # | arm | image | sha256 | bytes |
|---|---|---|---|---|
| 1 | (a) CF perl full test | <hdd>/nested/b5b2/fulltest/pay-kcf-1 | d21ba0b53db1224a48475358d5dbab20f69d2173e2ad17e1ee3c4a1fe5e25e20 | 21,662,216 |
| 2 | (b) CF-AGP perl full test | <hdd>/c4/agpft/pay-kcf-agp | db0e1010028da0fbbd0139c4696184960b02f09225df22ea54c61cfb26bc22ea | 21,662,216 |
| 3 | (a) CF-B5TL1-x264w | <hdd>/c4/x264fix/campimg/CF-B5TL1-x264w/out | c38c9680ed7fdb6689f044c055cd5590699bc26d593d220ecab73bb4da4bb1cd | 21,662,216 |

- Then the flash back.
- Amendment 5's gtr/g1b (a)/(b) repeats are dropped, and so is P5-3.
- Boots 1-2 are graded as Amendments 5-6 set.
- Boot 3 uses the x264w grader (dev b5b2-x264w-2026-12-01, e2c34cbb3ae243bc, CAPSTONE_HDD set), board-stages, and bound
  44,100 s.
- x264 runs (a) only: auipcgp removes 0.07 % of x264's instructions in P1's count, below any board resolution.

**gbS2 (board 2, +Spatial 56a2b305f), extended by Amendment 4's re-run:** after its 12 SPEC boots and before the flash
back, two more:

| # | arm | image | sha256 | bytes |
|---|---|---|---|---|
| 13 | (a) CS perl full test | <hdd>/nested/b5b2/fulltest/pay-kcs-1 | c690e2a849dadc306465c1aed8d58901bafbc3c4357c9546c6dd0e43aa935a1c | 21,662,216 |
| 14 | (a) CS-B5TL1-x264w | <hdd>/c4/x264fix/campimg/CS-B5TL1-x264w/out | dfc7be84f6ad58559560a51f0c370fe974230a27b34359422646b46f4a7b5499 | 21,662,216 |

- Boot 13 is graded as boot 1 above, with the nested lane's CS reading as its gate (its three CS runs, nested-workloads
  9f6d4b4fb6cc).
- Boot 14 is graded as boot 3.
- Both are 21,662,216 B: C10 is overridden by the size rule, as in their own campaigns.

**Predictions (before any of these boots):**
- **P7-1.** CF-x264w (a) on 8cce17865 is within −2.0 to +0.3 % of 32,792.56 s.
- **P7-2.** CS perl full test (a) on 56a2b305f is faster than 13,230.42 s by 1.0-5.0 %.
- **P7-3.** CS-x264w (a) on 56a2b305f is within −2.0 to +0.3 % of 32,675.18 s.
- P5-1 and P5-2 stand.

## Amendment 8 (runtime lane, 2026-12-04): the CS perl full test moves to board 1; before any of its boots

Board 1 is free from tsCF250's end (about 08:30Z) until the next-bitstream seals land (about 14-15Z). So Amendment 7's
gbS2 boot 13, the CS perl full test on 56a2b305f (pay-kcs-1, c690e2a8…), runs there as its own session **gbS3**:
- FLASH-GAP 56a2b305f, then gap-batch-bare on the 56a2b305f column under the corrected kit (bec5a9d2699a, class U per
  column). It is the STOP gate, as in Amendment 4.
- Then the CS perl full test, graded and gated as Amendment 7 says.
- Then the flash back to 14f2ef81a.

gbS2 on board 2 keeps its 12 boots plus boot 14 (CS-x264w), without boot 13. P7-2 applies to gbS3.

## Amendment 9 (runtime lane, 2026-12-04): gbS2 cut to the +Spatial fallback row; before any boot of gbS2

For the deadline, gbS2 (board 2, +Spatial 56a2b305f) runs the +Spatial fallback row only:
- FLASH-GAP 56a2b305f, then the gap-batch-bare STOP gate under bec5a9d2699a and grade-gbkit2, as in Amendment 4;
- then (b) CS-AGP-g4mk, CS-AGP-g2i, CS-AGP-gtr and CS-AGP-g1b, and (a) CS-B5TL1-x264w (dfc7be84…);
- then the flash back to 14f2ef81a.

The (a) twins of the short and long stages are dropped.
- **Lost:** H3's (a) against (b) on +Spatial. H3 is read instead as (b) against the campaign's CS means, in the same
  direction as Full's.
- **Kept:** the board lane's measured estimate puts board 2 free at about 22Z Friday instead of about 03Z Saturday,
  ahead of nb-spatial's seal.
