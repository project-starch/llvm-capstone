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
   - **Outcome (2026-12-05):** the paired reading could not measure k.
     - The probe's cycles per refill are the exposed stall: the latency minus what the instruction queue hides, and
       the hiding differs by line width.
     - The break-even figures above were withdrawn on dev at 8922caae5c32.
     - Simulated hiding applied to the silicon readings estimates k ≈ 0.94-0.99. This is an estimate, not a silicon
       reading; see `ik-probe-bare-2026-12-04/RESULTS.md`.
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

## Amendment 1 (2026-12-04, committed 06:41Z, before any synthesis run): the order changes for the deadline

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

## Readings (simulation gates; S12_MEM_DELAY 12; each run's PROVENANCE says dirty=no)

**N2 on nb-full 8b8bb0ae8,** graded by value with `rcmp.py` (status, retired count and every CAPPRINT with its pc).
- **(a)** 71 tests run on both eb0eed044 (`comb-wt .sup/eb0reg`) and nb-full (`nbf-wt .sup/nbreg`): 45 identical, 26 differ.
  - **Correction (2026-12-09): 33 identical, not 45.** `rcmp.py` printed SAME without comparing the retired count.
    12 of the 45 have the same status and every CAPPRINT value, but a different retired count:
    - 11 retire one more instruction on nb-full: ctxport-edgem, raw, rule2, sbdrain-sret, the four sbfwd-hold arms,
      scratch, sref and sref-gen. Their instruction streams are identical, and the extra one is the final `j pc + 0`
      self-loop at the end of the simulation.
    - sstc retires 8,340 against 8,346. The two streams part at its wait loop, where the timer interrupt comes in a
      different iteration. That is the timing class.
    - The tool now compares the retired count, and it names a difference that is only extra self-loop retires.
  Every one of the 26 differences is a cycle reading, a timer-tick count, or CRVC's designed change:
  - **cycle readings** (rdcycle windows, recorded and not graded): crevint, -ylcc and -yldc (1 each); crevint-lat (7:
    cycles, tick latencies and the calibration); crevcost-x1 to -x4 (1 each); sbdrain-cost and -cost0 (1 each);
    srvcost (5); cptag's reading 21e (a raw D$-miss cost, 0x65 → 0x47).
  - **tick-count class:** crevint-mt and -sh, and the five crevsv arms. Once the trap handler's cause prints are removed,
    each result block has the same shape on both trees. The cycles reading and the timer-trap counts differ (timer
    traps, at the site, S traps at the site). crevoke cause, the three ids, dead-o, the zero and the M trap count are
    identical. crevsv-derive's checksum also differs, and that is attributed, not noise: its S handler does one
    CDERIVE per S trap at the site (the test's header), and that count moved 3 → 2, so the table holds one fewer
    record. Its pre-registration recorded those ids rather than grading them. The letter of the timing class named
    only crevint-sh and crevsv-kill, so this one is recorded as outside the letter.
  - **crevwin w0-w7:** the 21-reading result block is identical once the handler prints are removed (12-19 per run).
  - **ldchold-irq:** the interrupt count (timing class).
  - **b5b2-mwrite readings 6 and 9, 0x1 → 0x0:** CRVC's change by design (796af23d9's commit record: mwrite's two
    read-back checks change because bit 0 reads back). It rests on that record: the crvcref2 rerun below did not
    include mwrite.
- **(b)** against ddf81b475:
  - f1hazard, f2ldc and auipcgp-smoke are identical.
  - auipcgp differs only in two cycle windows of part (d), 0x585 → 0x584. That is recorded: (b)'s key graded optab's
    cycles only.
  - **optab: all 36 per-arm cycle readings and all 36 instret readings are identical.** Two event-26 (tag write)
    counts differ: arm 26 16 → 15 and arm 27 26 → 27, with the sum 42 unchanged. One blind tag write is counted in the
    next arm's window.
    - Key (b) said "value for value", so this is a **miss by the letter**. It is attributed to the window edge, not to
      any change in cost.
    - nb-spatial reads the same as nb-full. gbS 56a2b305f reads ddf81b475's values, so the shift arrives with eb0eed044
      or ic64 timing, not with the gap batch.
- **(d)** r77-early-ldc and -dly: SUCCESS (the harness prints exit code 0) with 0 exceptions.
  - **b5b2-sstci n-24 reads exactly 385 L1I misses** (ic64-lineb 385), with cycles, accesses and fetch-empty identical
    to ic64s-var.
  - **n-40 reads 6,163, not 6,318: the key was mis-stated.** The I$ and frontend RTL are identical between ic64-lineb
    and nb-full (`git diff --stat 532a3549a 8b8bb0ae8 -- core/cache_subsystem core/frontend` is empty). A 40 KiB block
    overflows the 32 KiB I$. Its misses depend on which victim the LFSR picks (`update_lfsr = cache_wren &
    all_ways_valid`, cva6_icache.sv:434), and that depends on the refills before and during the block, wrong-path
    fetches included, so on core timing.
    - The same drift shows at 16-byte lines with no I$ change: 56ae0407c reads 25,267 and cafdac8e6 (eb0 lineage)
      reads 25,280.
    - "Exactly" holds only for a block that fits. The ik-probe kit grades its 24 KiB block only.
- **(e)** sstc: SUCCESS. Retired 8,346 → 8,340, the spin on the timer.

**P1 PASS** (nb-plain 02aef4d75 against c2733742c, the same fresh run): errors 0, LATCH 41, UNOPTFLAT 33, UNDRIVEN 26,
UNUSEDSIGNAL 269, BLKSEQ 1, SELRANGE 76. The set of (file, message) names is identical on the two trees.

**S2 on nb-spatial 282cbfa6b**, against a fresh gbS 56a2b305f (`gbs-wt .sup/gbsref`, `gbsrefc`), same harness:
- b5b2-optab is identical to nb-full's on all 110 readings. Against gbS it shows nb-full's one-tag-write shift (arm 26
  16 → 15, arm 27 26 → 27); every cycle reading is identical.
- srvcost (5 cycle readings) and auipcgp part (d) (two cycle windows, 0x585 → 0x584) differ. Both are recorded.
- ldchold, ldcexc, ldcexc2, f1hazard and f2ldc are identical.
- The four b5b2-crvc arms and sstc reach SUCCESS.
- **F1CHK:** 0 `F1CHK MISMATCH` lines in nbsp, nbspc, nbreg and nbcap (the `.log.iss` outputs).
  - The check's block in ex_stage.sv is byte-identical on ddf81b475, 8b8bb0ae8 and 282cbfa6b. Its positive control
    (+F1CHK_PC) fired on ddf81b475 (the gap batch record).
  - Its end-of-run `final` summary appears in no run of this runner, gbS's included. The per-event line is the reading.

**The claim-auditor over nb-plain** (02aef4d75, one line). Verdict PLAUSIBLE BUT UNPROVEN: no functional defect, and
the size question is left to the gate.
- **Adapter, re-read here:** the stock wt_axi_adapter gives AxiNumWords 8 and AxiRdBlenIcache 7 (wt_axi_adapter.sv
  :61-66). The I$ shift register is 8 words (:450). axi_shim's `rd_blen_i` is `$clog2(AxiNumWords)` bits (:35) and goes
  straight to `ar.len` (:256).
- **Where length-7 bursts go:** only the cacheable DRAM region (0x8000_0000). The ROM fetch is non-cacheable, length 0.
- **The I$:** 64 sets, a 6-bit offset, index 12.
- **The open point is size.** sram.sv splits each 512-bit way into 8 cuts of 64 × 64. cva6_icache.sv and sram.sv are
  byte-identical to 532a3549a (re-checked here), whose Full build put them in BRAM (RAMB36 24 → 72). Gate key 3 reads it.
- **Handed to synth** for the synthesis-only gate, under Amendment 1.

**The claim-auditor over nb-spatial:** SUPPORTED for the merge.
- **Stub ports:** all 94 equal the lifetime unit's at 8b8bb0ae8. L3 left the port list alone, changing only defines,
  the state enum, the chunk buffers and FSM arms. Every stub output is assigned.
- **Nothing waits on the stub.**
  - kill answers 2'd0 one cycle after accept (stub :126-127);
  - the probe ack is 1 (:95);
  - the memory channel is idle (:152-158), so `rev_busy` never holds.
- **No nb-full path waits on the unit.** ex_stage, load_store_unit, commit_stage, issue_read_operands and load_unit have
  the same content at 56a2b305f and 282cbfa6b.
- **The delta is the gbS delta.** `git diff 8b8bb0ae8 282cbfa6b` equals `git diff 8cce17865 56a2b305f` once index lines
  and hunk headers are normalised (re-checked here: 6 files, +193/−1). The auditor's correction stands: gbS 56a2b305f is
  built on 8cce17865, not on b42c8c644 (14f2ef81a is).
- **A residual, recorded so nobody rediscovers it:** a probe the stub accepted would wait RVC_PROBE_WAIT_POST and read
  DEAD. It cannot be sent here, because `rvc_lu_hit` is forced to 1 and capmode is tied 0 under the Sublet format.
- **Handed to synth** after the two running gates.

**P2 on nb-plain 02aef4d75 against c2733742c,** a fresh pair (`nbp-wt .sup/nbpreg`, `sstcp-wt .sup/sstpreg`): 124 ELFs on
each side, dirty=no, compared by `p2cmp.py` (the verdict, and a byte compare of the RVFI trace). PASS.
- **Verdicts:** identical in all 124. 122 SUCCESS. rv64mi-p-access and -breakpoint fail on both trees, as c2733742c's
  record found.
- **Traces:** identical in 112. The 12 that differ are all timing:
  - **11 tests** (amoxor_w, fmin d/f, addw, lhu, sd, slliw, sw, divw, mulw, remuw) differ only in one more retirement of
    the final `c.j .` spin (0xa001) on nb-plain. That is the final-spin entry of the timing class.
  - **sstc:** same length (17,016 lines). Its 10 differing lines are 5 `csrrs x6/x7, time` reads, the load of CLINT mtime
    (0x200bff8), and 3 addi of those values. nb-plain reads the time smaller, as a faster run would.

**P3 PASS.** The ik-probe image sims ran on nb-plain and c2733742c in the stock harness, both dirty=no. C24 L1I misses
are 3,072 against 12,304 = 0.2497 of c2733742c's (key 0.25 ± 0.02), at 384 against 1,538 per rep. The instret sums are
identical on both trees.

**Plain gate (synth, nbpg on 02aef4d75, base plsg c2733742c): PASS on all three keys.**
1. Mapping peak 3,686.8 MB against 3,631.9 MB (+1.5 %; band 10 %). The guard peaked at 22.67 GB. The largest single
   process was 8.58 GB, so the 9 GB alarm did not trip.
2. Loops: "Found timing loop", Synth 8-326, LUTLP-1 and check_timing are all 0, the base's are 0 too, and the controls
   on the S-10b dcp fire.
3. i_cva6 LUT 48,483 against 47,395 (+1,088; band 1,055 ± 1,000). FF +416.

Banded readings:
- RAMB36 113 against 65 (+48 exactly; i_cva6_icache 24 → 72).
- i_cva6_icache: LUT +816 (band 869 ± 300), LUTRAM 0 against 0. The I$ data went to BRAM, which closes the auditor's
  size point.
- wt_axi_adapter: FF +387 (band 386 ± 150), LUT +395.
- Gate dcp sha256 a474dc7085eeb121…

**The Plain full build launched at 07:34Z** under the conditional go, P1-P3 having passed.

**N2(a), the eight long crevcost arms** (time_out 20,000,000; `nbf-wt .sup/nbcc` against `comb-wt .sup/eb0cc`, both
dirty=no): PASS on value. Retired counts are equal where no timer runs.
- **c1k, c10k, s1k and s10k:** only reading 4, the CREVOKE's cycles, differs (for example c1k 0x102ed → 0x102af).
- **The four -t arms (timer):** with the handler's cause prints removed, the 15-reading block has the same shape.
  - Identical: cause, walks (ev29), record accesses (ev31), replays (ev23), the three ids, dead-o, the checksum and the
    M trap count.
  - Different: the cycles, the timer-trap and at-site counts (+1 or +2), the handler's cycles, and c10k-t's L1D misses
    (0x2150 → 0x2162). All of these are in the timing class.

**Full gate (synth, nbfg on 8b8bb0ae8, base cxsg eb0eed044): PASS on all three keys.**
1. Mapping peak 5,330.3 MB against 5,250.9 MB (+79.4; band ±505). The guard peaked at 26.18 GB, over the 25 GB warning
   line as gbfg's did. The largest single process was 8.06 GB, so the 9 GB alarm did not trip.
2. "Found timing loop", Synth 8-326, LUTLP-1 and check_timing are all 0, with the controls on the S-10b dcp firing
   (179 / 101 / 1 / 31).
3. Core LUT 126,683 against a limit of 131,254 (−266 against the base). FF +865.

Banded readings (reported, not graded):
- RAMB36 +48 exactly (I$ 24 → 72).
- I$ LUT +855 (band 869 ± 300). LUTRAM 0.
- Adapter FF +387 (band 386 ± 150).
- **Two outside their bands, written as they read:**
  - **csr_regfile_i FF +5,** where the band was +1 (crvc_q). Its LUT is −259.
  - **issue + ex by stem census −2,525,** just past ±2,500. The hierarchical rows give issue −2,547 and ex +1,467, a sum
    of −1,080, which is inside the band.

  Neither is attributed by a reading. The retiming counts differ from the base: forward/backward/added/deleted
  94/166/1,313/272 against 102/179/2,475/266. With the core flops moved by retiming, a per-module FF delta of a few
  flops, or a stem shift between issue and ex, is not attributable at this resolution. The pattern is gbf's re-homing
  (fu_data_q and its _bret renames, mem_q issue → dyn_unit).
- Gate dcp sha256 5e16f1d82f57ba26…

**N2(c) PASS.** The four b5b2-crvc arms on nb-full equal a fresh 796af23d9 run value for value, with retired counts equal
(`crvr-wt .sup/crvcref2`, dirty=no). crvr-wt is a full worktree at 796af23d9, because crvc-wt is a sparse checkout.
- CRVC-NOFLUSH fires 0 times on both trees.
- CRVC-CHANGE has the same count on both (2 / 2 / 0 / 2). Those nonzero counts show the monitor is compiled in.
- nb-spatial's four arms equal the reference as well.

**N3 PASS** (95-test sweep, time_out 2,000,000, fresh on both trees: `nbf-wt .sup/swnbf`, `comb-wt .sup/sweb0`). Both
sides ran 92 tests; rand, perf_tcache_random and perf_riscv_random are missing on every side.
- **Against ic64-lineb sw-ic64 (047e42b1f):** values (sweep-compare.py) 92/92 identical; RVFI (sweep-compare-rvfi.py)
  92/92 identical, 39 of them over the common prefix (parked).
- **Against eb0eed044:** exceptions and readings are identical in all 92.
  - Retired counts differ in 10 tests. The same 10 differ between eb0eed044 and sw-ic64, so they arrive with the
    64-byte line.
  - RVFI differs in those 10 and in nothing else, all in the timing class. Eight differ by one more retirement of the
    final spin (`j .` / `c.j .`). Two, s07-wbuf-tag-reorder and -ctl, differ in the logged store data of `sd x0`
    (0x0204b023 / 0x0004bc23) at a moving position, the s07-wbuf class named in the timing class.
  - domain-save-C's retired count differs (996,489 → 996,699): it is parked at the cycle limit, and its trace over the
    common prefix is identical.

**Hand-offs:**
- **nb-full:** full build GO sent to synth after N1-N3 and the gate; synth launched it at 08:25Z, beside the Plain
  build.
- **nb-spatial:** S1, S2 and its audit read; its full build is GO conditional on its gate.

**+Spatial gate (synth, nbsg on 282cbfa6b, base gbsg 56a2b305f): PASS on all three keys.**
1. Mapping peak 5,199.2 MB against 5,134.3 MB (+64.9; band ±505). The guard peaked at 26.99 GB and the largest single
   process at 8.77 GB.
2. Loops all 0, with the controls firing.
3. Core LUT 117,470 against a limit of 120,128 (+1,767).

RAMB36 +48 exactly, and i_cva6_icache equals nbfg's. Gate dcp sha256 218d82c1f1e2a58c…

The +Spatial full build launched at 08:27Z under the conditional go. **All three full builds are running:** Plain
since 07:34Z, Full since 08:25Z, +Spatial since 08:27Z.

**Plain's sstc-board column** (image sims of the kit image, stock harness, dirty=no): nb-plain 02aef4d75 and c2733742c
both read 0x600d 0xd 0x1. That is all 13 checks, with p3 = 1 inside [0, 63].

**nb-plain SEALED** (synth, full build 02aef4d75, launched 07:34Z, bitstream written 08:37Z, run.exit 0). It passes
every Plain build key:
- WNS clk_out1 +12.328 ns, inside [+7.49, +14.97]. TNS 0, with 0 of 80,173 endpoints failing. The design-wide +0.177
  is the MIG's mem_refclk.
- Placed LUT 73,251 (key 73,175 ± 3,000) and FF 43,294 (key 43,288 ± 2,000).
- RAMB36 113 against 65, +48 exactly.
- 0 routing errors. Routed check_timing 0 loops and LUTLP-1 0.
- Placer congestion max level 4 (not a Plain key).
- Guard peak 22.69 GB; the 9 GB alarm did not trip.

The bitstream is 11,443,722 B, sha256 465916d46b59c273269f620e52df66ace479241206889e6d0a0ad8bc91617082 (synth's
host, work-fpga/ariane_xilinx.bit). The artifact tarball is synth-02aef4d75a17-exit0.tar.gz, sha256 07e83ba96b75fb50…,
and the bit inside it has the same hash.

**nb-spatial SEALED** (synth, full build 282cbfa6b, launched 08:27Z, bitstream written 10:34Z after 2h07m including
Anvil, run.exit 0). It passes every +Spatial build key (base gbs 56a2b305f, placed):
- WNS clk_out1 (intra-clock) +0.873 ns, inside [−1.382, +6.098]; gbs read +1.190. TNS 0, with 0 of 119,491 endpoints
  failing. The design-wide +0.177 is the MIG.
- Placed LUT 142,646 (key 142,024 ± 3,000; gbs 140,760) and FF 64,745 (key 64,233 ± 2,000; gbs 63,640).
- RAMB36 163 against 115, +48 exactly.
- 0 nets with routing errors, 191,697 fully routed; router overlaps 55,577 → 1,610 → 5 → 0 in about 7 min.
- Placer congestion N 8x8, S 4x4, E 16x16, W 4x4: max level 4 (key ≤ 5).
- Routed check_timing 0 combinational loops and LUTLP-1 0; synthesis found 0 loops and 0 Synth 8-326.
- Guard peak 27.06 GB, largest single process 8.83 GB; the 9 GB alarm did not trip.

The bitstream is 11,443,722 B, sha256 c3cb992340164ae8f9c1278c306a695d6d28c593bb0e1f8062079bc70c1856d3 (synth's
host, work-fpga/ariane_xilinx.bit). The artifact tarball is synth-282cbfa6b46c-exit0.tar.gz, 327,666,866 B, sha256
c5b56f702027968aef41a0380d30fcf6e62070e35cbd11ae2a5ef20853818808; its PROVENANCE HEAD is 282cbfa6b46c and the bit
inside has the same hash.

**First-boot kit, pre-registered** (`capstone/tests/rtl-smoke/nb-first-boot-2026-12-04`, lane commit 0b68db84f6a9,
before any board run). It covers the minimum set, sublet-life plus the three gap-batch images, on nb-full and
nb-spatial.
- In image sims, each tree reads its gap-batch column exactly: 8cce17865's for nb-full and 56a2b305f's for nb-spatial.
- Class U is named by its writer:
  - nb-full: the lifetime unit writes pool idx 2-5 only, so positions 25-34 are U, as in the sibling kit;
  - nb-spatial: the stub writes nothing, so positions 15-34 are U.
- The grader is `grade-nb-kit.py`. It passed 22 self-test cases, and the board's five real gap-kit captures each
  graded PASS as their own tree and VOID as the other.
- nb-full's k probe is graded by `ik-probe-bare-2026-12-04`'s grader at seal 8b8bb0ae8.

**nb-full SEALED** (synth, full build 8b8bb0ae8, launched 08:25Z, bitstream written 10:42Z after 2h17m including
Anvil, run.exit 0). It passes every Full build key (synth's comparison base is gbf 8cce17865, placed):
- WNS clk_out1 (intra-clock) +2.512 ns, inside [−3.135, +4.345]; gbf read +0.804. TNS 0, with 0 of 138,672 endpoints
  failing. The design-wide +0.177 is the MIG.
- Placed LUT 151,801 (key 151,365 ± 3,000; gbf 149,222) and FF 70,765 (key 70,635 ± 2,000; gbf 68,826).
- RAMB36 163, +48 exactly on the Full lineage's 115 (gbf).
  - The key names eb0eed044's seal, whose RAMB36 is not on record.
  - Its RTL changes over the Full lineage (Sstc, the time CSR, one-pass CREVOKE) add no block RAM.
  - So the base read is 115, stated rather than measured.
- 0 nets with routing errors, 204,918 fully routed; router overlaps 59,941 → 8,509 → 365 → 2 → 0 in about 8 min.
- Placer congestion N 8x8, S 4x4, E 8x8, W 8x8: max level 3 (key ≤ 5; gbf level 4).
- Routed check_timing 0 combinational loops and LUTLP-1 0; synthesis found 0 loops and 0 Synth 8-326.
- Guard peak 26.28 GB, largest single process 8.12 GB; the 9 GB alarm did not trip.

The bitstream is 11,443,722 B, sha256 1634c7333632343018c9f90ed5657fd85e146099950222e7c2a499ad5c5f1ad6 (synth's
host, work-fpga/ariane_xilinx.bit). The artifact tarball is synth-8b8bb0ae8e9e-exit0.tar.gz, 350,284,429 B, sha256
dc891f4425f8c18860adcb0724166421a947bfe8e40408d9e92ff13d59a9ef7a; its PROVENANCE HEAD is 8b8bb0ae8e9e and the bit
inside has the same hash.

**All three next-bitstream seals pass every build key.** clk_out1 WNS: nb-plain +12.328, nb-full +2.512,
nb-spatial +0.873.

**First boots (2026-12-04/05): all three seals boot and read as predicted.** Risk 1's dead banner did not occur.
- nb-full: the full 19-image list passed on board 3, and the minimum four on board 1.
- nb-spatial: the minimum four passed on board 2. The campaign's Amendment 8 (runtime lane 5c09212babfc) kept it on
  the minimum set.
- nb-plain: ik-probe and sstc-board passed on board 3.
- The grades, sessions and image-hash checks are in `capstone/tests/rtl-smoke/nb-first-boot-2026-12-04/RESULTS.md`.
