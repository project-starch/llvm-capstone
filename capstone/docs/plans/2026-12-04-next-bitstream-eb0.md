# The next bitstream on eb0eed044: scope, risks, build order, and the gates written before they run (rtl lane, 2026-12-04)

*The runtime lane applied the lead's rule, "the base that gives the smaller Capstone-vs-RISC-V gap", and named
eb0eed044 (Sstc + the time CSR + the one-pass CREVOKE at chunk 15) as the next base. It asked for the scope with its
risks and a build order for three seals: Full, Plain and +Spatial. Each must carry the same baseline
microarchitecture ("no deviations for or against us"). This file is that scope note. It also holds the simulation and
synthesis pre-registration, committed and pushed before any gate runs. The bitstream choice is delegated
(board-bitstream-choices-are-delegated); nothing here needs the lead's own word.*

## The three trees (capstone-ariane, all pushed 2026-12-04)

| seal | branch @ hash | built as | contents |
|---|---|---|---|
| Full | `nb-full` @ 8b8bb0ae8 | eb0eed044, then three `--no-ff` merges: the gap batch 8cce17865, ic64-lineb 047e42b1f, stage-2 CRVC 796af23d9 | Sstc + time CSR + L3 one-pass CREVOKE (K15); F1-A, F2, auipcgp; 64-byte I$ lines; the CRVC decode mode |
| +Spatial | `nb-spatial` @ 282cbfa6b | nb-full, then a merge of gap-batch-spatial 56a2b305f (brings 135364526 and the lint REF line) | the same, with CAPSTONE_SPATIAL_ONLY's stub in place of the Sublet lifetime unit |
| Plain | `nb-plain` @ 02aef4d75 | sstc-plain c2733742c (rvbase 8db8f9cda + Sstc + time CSR), then one config line | `CVA6ConfigIcacheLineWidth` 128 → 512 in `baseline_cv64a6_imafdc_sv39_config_pkg.sv` |

How the merges went (each a throwaway trial first, then rebuilt with messages; the rebuilt tree equals the trial's):
- **core/ and corev_apu/ merge without a conflict.** The only conflicts are in `verif/tests/testlist_b5b2.yaml`, where both
  sides appended tests. Both sides were kept, and the file still parses (86 entries; eb0eed044 has 79).
- CRVC and Sstc both edit `csr_regfile.sv` and `cva6.sv`. Git merged them automatically, and the hunks were read here.
  - They are disjoint: CRVC adds `crvc_q` (loaded from srevroot bit 0) and a port. Sstc adds mtime, stimecmp and
    menvcfg.STCE, and a `time_i` port.
  - Neither reads the other's state.
- F1-A, F2 and auipcgp touch decoder.sv, ex_stage.sv, issue_read_operands.sv, load_store_unit.sv, load_unit.sv and
  the config package. eb0eed044 changes none of those six files.
- **+Spatial:** nb-spatial's delta from nb-full equals 56a2b305f's delta from 8cce17865, hunk for hunk.
  - `capstone_sublet_life`'s ports are the same at eb0eed044 as at b42c8c644 (no port or parameter line in the diff),
    so the stub still fits.
  - L3 lives inside the unit that the stub replaces (`ex_stage.sv`, the `ifdef CAPSTONE_SPATIAL_ONLY` instance), so it
    is compiled but not instantiated.
- **Plain:** the stock `wt_axi_adapter` sizes everything from the parameter.
  - `AxiNumWords` = the larger line / 64 = 8, and the I$ burst length `AxiRdBlenIcache` = 7.
  - The I$ read shift register is 8 words. The D$ line stays 128.

**Fairness, item by item:**

| item | Full | +Spatial | Plain | why |
|---|---|---|---|---|
| Sstc + time CSR (DTB-switched) | yes | yes | yes | baseline microarchitecture |
| 64-byte I$ lines | yes | yes | yes | baseline microarchitecture |
| F1-A, F2, auipcgp | yes | yes | no | capability ops only (Sublet-gated defines) |
| CRVC decode mode | yes | yes | no | capability ops only; inert until the kernel sets srevroot bit 0 (`crvc_q` resets to 0) |
| L3 one-pass CREVOKE | yes | stubbed out | no | lifetime unit only |
| store-to-load forwarding | no | no | no | symmetric (sd;ld reads 3,842 cycles on Full and on Plain); in neither |

## Out of this bitstream, and why

- **The L2 verdict cache (1024x8 BRAM second level): OUT.** There is no design note, no RTL and no simulation yet.
  - Adding it here would hold the other items back for a design, sim and audit cycle on the verdict path (R-35/R-77
    ground).
  - It goes into the seal after this one. This base removes its precondition: under kernel Sstc, ticks no longer
    enter M, so nothing flushes the verdict cache per tick.
  - The design note (replay-cost sim plus design) is this lane's next item, written while these builds run. The first
    boot on nb-full should read the verdict-cache miss rate to size it; the note names the counter.
- **F4** (CSMINT off the commit-flush list): still needs its ordering arm. **F5** (the lazy namespace edge on M entry) is
  moot when the kernel uses Sstc, and is not built.
- **Lever 1** (tag-word write coalescing): CLOSED on silicon (dev 8ee06a4fef47); nothing to build.
- **The gap batch's seals** (gbf 8cce17865, gbs 56a2b305f) stay as named experiments. gbF's first-boot readings remain
  the silicon evidence for F1-A, F2 and auipcgp on their own.

## Risks, most serious first

1. **A first 8-beat I$ refill has never run on silicon, on any tree.** P1's variant was withdrawn before a boot.
   - Checked by source, the first fetch after reset is from the bootrom. It reaches `i_axi2rom`
     (`corev_apu/fpga/src/ariane_xilinx.sv` :859-867), an `axi2mem` that takes INCR bursts with an 8-bit `len`
     (`axi_mem_if/src/axi2mem.sv` :132, :184-193). A 64-byte, line-aligned burst never crosses 4 KiB.
   - DRAM is reached through `xlnx_axi_clock_converter` into the MIG, whose AXI slave takes bursts (it already serves
     2-beat I$ and D$ refills).
   - Every simulated 8-beat refill (ic64-lineb's gate) was served by the testbench's memory model. The FPGA's clock
     converter and MIG are not in it.
   - Mitigation: the previous seals stay registered as fallbacks (eb0eed044's and c2733742c's named experiments). A
     dead banner on the first boot is itself the reading. Both Full and Plain carry this risk, by design.
2. **k, the cost per extra beat, is unmeasured.**
   - The I$ return is raised on the last beat (no critical-word-first), so every miss waits for all eight.
   - Expected k = 1, from the clock arithmetic: the MIG side runs a 64-byte burst in about one 25 MHz core cycle.
   - Break-even is k ≈ 3.4 for Full and 4.8 for the excess (`2026-12-03-icache-64b-lineb.md`).
   - The first boot should time an I-side probe on the new seals and on the previous ones, so that k is a paired
     reading.
3. **The largest single Vivado process is already at 8.79-8.83 GB on gbf/gbs and 8.57 GB on Plain,** against the
   9 GB alarm, and every addition grows synthesis.
   - Crossing 9 GB is reported, not a failure: the run is killed only by the RSS ceiling.
   - The 68d0ffaf8 runaway (a worker going from 10.8 to 18.3 GB in 20 s) is the shape to watch for.
4. **Lever interactions that no parent tested.** Each is covered by a simulation arm below and by the claim-auditor
   before hand-off:
   - F2's pipelined LDC against L3's one-pass CREVOKE (verdict broadcasts while an LDC is past its tag);
   - F1-A's no-claim path for CRVC's compressed capability ops (c.scc and the others expand to the same FLU ops);
   - the faster front end against R-77's early-LDC ordering, now with L3 and F2 in the tree;
   - Sstc and CRVC's two port additions in `csr_regfile`. Lint is the check here, and its counters must not move.
5. **Timing.** Line B meets timing on clk_out1. The parents read +2.261 (eb0eed044), +0.804 (gbf) and +1.796 (CRVC's
   seal N), and P1's ic64 build moved slack +1.04 ns (neutral). Each was inside the null band [-3.135, +4.345], but
   the sum has not been built. A WNS on the bad side of the band goes to its worst-path family before any flash.
6. **Kit columns.** Every first-boot vector for the three new trees comes from image sims on those trees. Class U is
   set per column by naming each value's writer on that tree; that rule exists because of gbS's VOID.

## Build order

1. **Now, simulation:** lint on all three; the paired regression nb-full against eb0eed044; the 95-test sweep on
   nb-full and on eb0eed044 side by side (no eb0eed044 sweep exists); the +Spatial set; the Plain set (below).
   - One Anvil regeneration at a time; at most three containers.
   - Estimate: 6-8 hours of wall clock.
2. **The claim-auditor** over the merges, aimed at risk 4.
3. **Three synthesis-only gates,** each handed to synth with its lint numbers as soon as its simulation passes, Full
   first.
4. **Full builds:** Full and Plain together, since synth ran gbf and gbs side by side on 12-03. +Spatial follows: it
   carries least weight for the lead's rule, and its kit column is where the last defect was.
5. **Kits:** image-sim vectors for every first-boot kit runtime names, on the three trees, per column, before the
   flash.

## Simulation gates (written before any run; S12_MEM_DELAY 12; scaffold +CAPSTONE_SIM_DEBUG_MINT as every b5b2 run)

Grade **values**. Cycle counts are recorded, never graded, except where a key says otherwise.

**The timing class** (recorded, not graded). It is the union of what the parents' own records name as timing-dependent:
- the stop-position-dependent table checksums of crevint-sh and crevsv-kill. eb0eed044's own record says its key
  should have excluded them; the ids are graded;
- every other crevint and crevsv arm's cycle readings;
- b5b2-ldchold-irq's interrupt count;
- crevwin's stop-dependent positions, while the window-property positions are graded as in the crevx kit's grader;
- crevcost's cycles and walk counts;
- b5b2-sstci's cycles;
- in the legacy sweep, the +1 retirement of the final spin, and the RVFI store-data logging of an x0 store at a
  moving position (the s07-wbuf class read in sw-ic64).

**Full, nb-full (nbf-wt):**
- **N1 lint:** rtl-lint-gate.sh PASS with every counter at the value all four parents read:
  - LATCH 44, MULTIDRIVEN 3, ALWCOMBORDER 0, COMBDLY 0;
  - UNOPTFLAT 39 with the 39 names of the REF;
  - BLKSEQ 2, UNDRIVEN 24, UNUSEDSIGNAL 831, CASEOVERLAP 2, SELRANGE 100, ANVIL_UNOPTFLAT 0.
- **N2 paired regression,** all 86 tests of testlist_b5b2.yaml on nb-full, and eb0eed044's 79 on eb0eed044 (fresh, same
  harness):
  - **(a)** Every test in eb0eed044's list matches eb0eed044's run in every printed value, exception and tohost, apart
    from the timing class.
  - **(b)** The gap-batch tests (b5b2-optab, -f1hazard, -f2ldc, -auipcgp, -auipcgp-smoke) match ddf81b475's readings
    (comb-wt `.sup/chk-b5`) value for value.
    - That includes optab's 36 per-arm cycle readings, graded here: they are a warm second pass, and nothing in Sstc,
      L3, CRVC or the I$ line changes a resident loop's cost per op.
    - F1CHK reports 0 mismatches.
  - **(c)** b5b2-crvc's arms match a fresh run on 796af23d9 (crvc-wt). CRVC-NOFLUSH fires 0 times (SUP_TRACE), and
    CRVC-CHANGE has the same count.
  - **(d)** r77-early-ldc and -dly reach SUCCESS (tohost 1) with 0 exceptions. b5b2-sstci n-24 / n-40 read L1I misses
    of exactly 385 / 6,318, ic64-lineb's readings, because nothing else in the merge touches the I side.
  - **(e)** sstc reaches SUCCESS.
- **N3 sweep,** the legacy 95 on nb-full and on eb0eed044 (both fresh, time_out 2,000,000), plus a comparison against
  sw-ic64 (047e42b1f):
  - every printed value identical in all 92 that build, by sweep-compare.py;
  - RVFI identical by sweep-compare-rvfi.py, apart from the timing class;
  - the same 3 missing on every side;
  - cycles reported.
- **A miss in N1-N3** blocks the hand-off to synthesis until it is read and attributed. A difference outside the timing
  class is a finding, not noise.

**+Spatial, nb-spatial (nbs-wt):**
- **S1 lint:** PASS, with UNUSEDSIGNAL 833 and every other counter as N1.
- **S2:**
  - b5b2-optab matches nb-full's on all 36 arms;
  - b5b2-srvcost, -ldchold, -ldcexc, -ldcexc2, -f1hazard, -f2ldc, -auipcgp, -crvc and sstc reach SUCCESS, with 0 F1CHK
    mismatches;
  - each value equals gbS's tree (56a2b305f, fresh) apart from the timing class.

**Plain, nb-plain (nbp-wt, the stock flow, target baseline_cv64a6_imafdc_sv39):**
- **P1 lint:** at c2733742c's counts and names: errors 0, LATCH 41, UNOPTFLAT 33, UNDRIVEN 26, UNUSEDSIGNAL 269. Full's
  ic64 line left every counter unmoved.
- **P2:** the riscv-tests rv64ui/um/ua/uc/uf/ud-p, rv64mi-p and rv64si-p, and sstc, on nb-plain and c2733742c (paired,
  fresh):
  - identical verdicts and an identical RVFI instruction/value stream;
  - rv64mi-p-access and -breakpoint fail on both trees, as c2733742c's record found (the stock harness).
- **P3:** a plain-RV I-side probe (b5b2-sstci's straight-line no-timer block, with nothing Capstone-specific in it)
  reads L1I misses at 0.25 ± 0.02 of c2733742c's, as Full's did.

## Synthesis keys (written before any gate; synth's flow, 40 GB guard, 9 GB single-process alarm)

**Full gate, against eb0eed044's leffe gate** (mapping 5,250.9 MB, core LUT 126,949):
1. Technology-mapping peak within ±505 MB.
2. "Found timing loop" 0, Synth 8-326 0, check_timing 0 and LUTLP-1 0, each with its toy control firing.
3. Core LUT at most 126,949 + 500 (gap batch) + 1,055 (ic64, P1-measured) + 250 (CRVC's id_stage band) + 2,500 =
   131,254.

Reported, with bands:
- RAMB36: +48 exactly (i_cva6_icache 24 → 72);
- i_cva6_icache: LUT +869 ± 300;
- i_adapter: FF +386 ± 150;
- csr_regfile_i: FF +1 and LUT under +30 against eb0eed044's 4,611 / 2,896;
- issue + ex: read by stem, ± 2,500 (gbf's re-homing pattern: issue −5,178, ex +4,230).

**Full build:**
- placed LUT 151,814 (eb0eed044's seal) − 1,081 (gbf) − 412 (seal N) + 1,044 (ic64) = 151,365 ± 3,000;
- FF 69,851 + 320 + 1 + 463 = 70,635 ± 2,000;
- RAMB36 +48 against eb0eed044's seal;
- routed with 0 errors, congestion at most 5, loops 0;
- WNS clk_out1 inside [-3.135, +4.345].

Failure branches:
- on a routing failure: placed area and congestion windows, and no WNS;
- WNS on the bad side: the worst-path family before any flash.

**+Spatial gate, against gbsg 56a2b305f** (mapping 5,134.3 MB, core LUT 115,703):
1. Mapping within ±505 MB.
2. Loops as Full.
3. Core LUT at most 115,703 + 120 (Sstc csr) + 250 + 1,055 + 3,000 = 120,128.

RAMB36 +48 is reported.

**+Spatial build, against gbs's seal:**
- placed LUT 140,760 + 120 + 100 + 1,044 = 142,024 ± 3,000;
- FF 63,640 + 129 + 1 + 463 = 64,233 ± 2,000;
- WNS clk_out1 inside 14f2ef81a's band [-1.382, +6.098];
- the same routing, congestion and failure branches as Full.

**Plain gate, against c2733742c's leffe gate** (mapping 3,631.9 MB, i_cva6 47,395):
1. Mapping within 10 %.
2. Loops equal to the base (0), with no new member stem.
3. i_cva6 LUT 47,395 + 1,055 ± 1,000; RAMB36 +48 exactly; i_cva6_icache LUT +869 ± 300; adapter FF +386 ± 150.

**Plain build, against c2733742c's experiment seal:**
- placed LUT 72,131 + 1,044 ± 3,000;
- FF 42,825 + 463 ± 2,000;
- RAMB36 +48;
- 0 routing errors;
- WNS clk_out1 inside [+7.49, +14.97].

**All three:** a seal is a NAMED experiment under the ruling that sealed eb0eed044 and c2733742c. The registry's
default and fallbacks change only where the runtime lane's pre-registration names the new seals.

## Amendment 1 (2026-12-04 ~07:00Z, before any synthesis run): the order changes for the deadline

The runtime lane relayed the lead's deadline: everything by Monday 12-07. Its campaign, N=1 per stage on three arms
over about 18 hours, needs the seals and first-boot kits by Saturday 06:00-10:00Z. The runtime lane also asked that
Full and Plain go first, +Spatial last, and that only correctness gates stay in the sequence.

**Change.** A synthesis-only gate is handed over when its tree has passed **lint and the claim-auditor**. It no longer
waits for the simulation gates.
- **N2-N3, S2 and P2-P3 now bind the FULL BUILD instead.** A miss there stops that tree's full build until it is read
  and attributed, exactly as it would have stopped the gate.
- **The reason:** a gate spends synthesis time, never a reflash or a board session. Running it beside the simulations
  costs at most one gate's compute if a simulation later fails. Waiting costs about 3 hours of wall clock per tree.
- **What does not change:** every key above, the synthesis-only gate itself, the claim-auditor and the kits.
- **The sweep:** N3 stays as written. It is the side-by-side on nb-full that the runtime lane kept. No sweep was ever
  planned for +Spatial or Plain.

**Read at the time of this amendment:**
- **N1 PASS** (nb-full 8b8bb0ae8, `.sup/lint-nbf.txt`). Every counter equals the key: LATCH 44, MULTIDRIVEN 3,
  ALWCOMBORDER 0, COMBDLY 0, UNOPTFLAT 39 with the REF's 39 names, BLKSEQ 2, UNDRIVEN 24, UNUSEDSIGNAL 831,
  CASEOVERLAP 2, SELRANGE 100, ANVIL_UNOPTFLAT 0, and errors 0.
- **S1 PASS** (nb-spatial 282cbfa6b). UNUSEDSIGNAL 833, and the gate's other counters and loop names equal N1.
- **The claim-auditor over the nb-full merge** found nothing refuted. That verdict is PLAUSIBLE BUT UNPROVEN: it read
  the code and ran nothing, so the synthesis gates still decide.
  - F2 with L3, supported: CREVOKE issues only with no older instruction in flight (issue_read_operands.sv:1684-1687),
    and commit flushes the younger ones (commit_stage.sv:953). Both were re-read here.
  - F1-A with CRVC, supported.
  - ic64 with R-77, supported in structure; the r77 arms in N2 decide the timing.
  - csr_regfile.sv and cva6.sv are an exact union of the two parents, diffed both ways here.
- **An instrument miss, not an RTL reading.** N2(c)'s fresh reference on 796af23d9 did not build in crvc-wt. That
  worktree is a sparse checkout without `util/` (`ModuleNotFoundError: user_config`). The reference re-runs in a full
  worktree at the same commit (crvr-wt) and has no result yet.
