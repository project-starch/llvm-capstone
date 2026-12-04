# 64-byte I-cache lines on Line B: a sizing note (rtl lane, 2026-12-03)

The runtime lane asked whether 64-byte I$ lines are buildable for the bitstream after the gap batch, beside the L2
verdict cache: what changes in `cva6_icache`, the BRAM count, and the refill latency at 64 B. This note answers from
one measured build of the same change on P1, from the RTL at the gap batch's Full tree, and from simulation of a Line B
variant. It is a sizing note, not a pre-registration of a build.

**Short answer.** It is a one-line config change. P1's build of it cost +48 RAMB36, about +1,050 LUT and +460 FF, and
was timing-neutral. On Line B that would leave about 163 of 445 RAMB36 used. A 64-byte miss costs about 6 core cycles
more than a 16-byte one if the read channel streams one beat per cycle (expected, not measured on silicon). That cuts
the model's perl figures from 790-950 s to about 670 s on Full, and from 360-430 s to about 340 s off the Full − Plain
excess. **The functional gate passes in simulation.** P1's variant was withdrawn when two sweep tests failed. On Line
B those two, the R-77 ordering pair and the whole 95-test sweep show no value difference, and lint is at baseline. What
stays open is silicon-only: the per-beat cost k and the first 8-beat refill on the board.

> **RETRACTION (2026-12-05): the "24 + 6k" pricing below is withdrawn.** Silicon read ik-probe (llvm-capstone
> land/rtl-ikprobe, PREREG 7c878b9de413):
> - P16 is 18.18 cycles per refill on b42c8c644;
> - P64 is 12.24 on both 8b8bb0ae8 and 02aef4d75.
>
> A 64-byte miss cost *less* per refill than a 16-byte one, and a cold 24 KiB pass cost 4,688 cycles against 27,947.
> - **What was wrong:** the note equated a miss's cost with its refill latency. The core sees only the *exposed*
>   stall, the latency minus what the instruction queue hides.
> - **Why the hiding grows with the line:** on a 2.0-CPI stream the front end runs ahead. At 64 B (16 instructions
>   per line) the queue is full when the next miss issues. At 16 B (4 per line) misses come back to back.
> - **So "k = (P64 - P16) / 6"** reads k minus the change in hiding, not the cost of a beat. Its −0.99 is not a
>   per-beat cost.
>
> **Void:** the k table under "What the model's figures become at that penalty", the break-even 3.4 / 4.8, and the
> 670 s / 340 s in the short answer.
>
> **What stands:** the measured per-miss reading is the better input, with one caveat. How much is hidden depends on
> the workload, so the probe's P64 is a lower bound on a real program's cost per miss, not a price. The latency
> split is in `capstone/tests/rtl-smoke/ik-probe-bare-2026-12-04/RESULTS.md`:
> - simulation measures the hidden part on the same trees;
> - the refill latency comes out at about 21 cycles at 16 B and 27 at 64 B;
> - so k is about 0.94-0.99 cycles per beat, an estimate rather than a silicon reading.

## What changes in the RTL

One line: `CVA6ConfigIcacheLineWidth` 128 → 512 in `core/include/capstone_cv64a6_imafdc_sv39_config_pkg.sv`. The
32 KiB size and 8 ways are kept, which gives 64 sets and 4 KiB per way. The 12-bit VIPT index is unchanged (6 index + 6
offset bits). The branch is capstone-ariane `ic64-lineb` 532a3549a: 8cce17865, the gap batch's Full tree, plus the
tests commit 56ae0407c, plus the config line. Its base for every comparison is `ic64-lineb-base` 56ae0407c.

The consumers are all stock, parameterised CVA6:
- **cva6_icache:** the data cuts become 512 bits × 64 sets per way, and the fetch select becomes an 8:1 choice of a
  64-bit word per way, in place of 2:1. The tag cuts and the valid and tag mirrors become 64 deep.
- **wt_axi_adapter:** `AxiNumWords` goes from 2 to 8, the I$ read burst length from 1 to 7, and the I$ read shift
  register from 2 to 8 words.
  - The I$ return is raised on the last beat and registered (`wt_axi_adapter.sv` :1471, :1376).
  - `cva6_icache` writes the whole line on that return (:363, :391).
  - So there is no critical-word-first path, and a miss waits for all eight beats.
- **Line B's adapter additions since P1 do not read the I$ line width:** TAG_FILL, CPTAG, the TBM and the TWC.
  - They write single beats, or the D$ shift register, which is sized by the D$ line and stays at 2 words (:1363).
  - The capability write burst stays at 2 beats (:655).
  - `AxiBlenWidth` grows from 1 to 3 bits. Every capstone use of it is width-generic (`{{AxiBlenWidth-1{1'b0}}, 1'b1}`
    or `'0`).

## Resources: P1's measured build of the same line

P1 (d83d3a633) has the same I$ geometry (32 KiB, 8 ways, 16-byte lines). Its variant perf/p1-ic64b 3ce15b957 differed
from it in this one line only. The board lane gated it and built it in full on 2026-11-20. The record is
llvm-capstone `board/meas-pw`, `capstone/docs/plans/2026-11-20-cache-sizing-on-p1.md`.

**Synthesis-only gate, against P1's gate:**

| Instance | LUT | FF | RAMB36 |
|---|---|---|---|
| core (i_cva6) | +1,055 | +414 | +48 |
| i_cva6_icache | +869 (1,034 → 1,903) | +28 | +48 (24 → 72) |
| i_adapter | +163 | +386 (the 8-word refill shift register) | 0 |
| i_frontend | +18 | 0 | 0 |

- **Block RAM was kept.** Vivado did not move the cuts to LUTRAM. The I$ went from 8 tag + 16 data cuts (256 × 64) to
  8 tag + 64 data cuts (64 × 64): 72 RAMB36, each data cut using 64 of its 512 rows.
- **Technology mapping:** +11.9 MB against P1's +8.0. No loops, by both instruments, each with a toy control.

**Full build, against P1's seal:**
- placed LUT +1,044, FF +463, slices −52;
- congestion 4, the same as P1;
- check_timing 0 loops, routed clean;
- WNS −12.136 against P1's −13.173: +1.04 ns, inside the null band.

The fetch path was not on P1's critical path, and it is not on Line B's: Line B's worst family runs from issue read
operands to fu_data.

**On Line B, by transfer (not built):**
- RAMB36: about 115 at B5b-2's seal (`2026-11-24-b5b2-trap-route.md`), so about 163 of 445 with the change. The I$ adds
  48; the L2 verdict cache's own BRAM is on top of that and is not sized here.
- LUT: Line B's Full seal placed 150,303 (about 74 % of the device), against P1's 187,368 (92 %). +1,050 LUT is small
  at either utilisation.
- Timing: Line B meets timing on clk_out1, which P1 did not. That is why the WNS key matters more here, although P1's
  reading moved the slack the right way.

## Refill latency at 64 B

| | 16-byte line | 64-byte line |
|---|---|---|
| AXI read beats per miss (64-bit data) | 2 | 8 |
| when the I$ sees the line | after the 2nd beat, +1 register | after the 8th beat, +1 register |
| extra cycles per miss, if the read channel streams one beat per core cycle | — | +6 |

**Silicon readings that bound the base cost:**
- A DRAM-resident dependent load costs 48.2 cycles against 9.0 in the D$: a 39.2-cycle miss at 16 bytes (E4,
  `fpga-silicon-measurements-for-paper.md` :1097, :5437).
- The runtime lane's HPM pass D on eb0eed044 reads about 24 visible fetch-empty cycles per extra L1I miss: 82 per
  1,000 instructions for 3.4 extra misses. Total cycles give about 21 per miss, 70 for 3.4
  (`b5b2-sstc-full-2026-12-02/RESULTS.md` item 9).

**Why one beat per cycle is the expected case, from the board's DRAM path** (`corev_apu/fpga/src/ariane_xilinx.sv`,
KINTEX7 branch, and `xlnx_mig_7_ddr3/mig_genesys2.prj`):
- The core's 64-bit AXI crosses an async `xlnx_axi_clock_converter` (64-bit, :1114) into the MIG.
- The MIG runs DDR3 x32 at 1,250 ps, 4:1, so ui_clk is 200 MHz. Its AXI slave is 64 bits wide
  (`C0_S_AXI_DATA_WIDTH 64`).
- A 64-byte burst is 8 MIG-side beats at 5 ns: 40 ns, one 25 MHz core cycle. The converter then delivers at most one
  beat per core cycle.
- So the six extra beats should cost about six core cycles (k = 1), unless the converter adds per-beat overhead.
- Not measured: no 8-beat read has ever run on silicon. The D$ and the capability path read 2 beats at most.

**Simulation cannot measure k.** The testbench memory delays every beat (`S12_MEM_DELAY` feeds `stream_delay`). On the
I-side arms below, a 64-byte miss costs about 127 cycles against 43 at 16 bytes: about 14 cycles per extra beat, which
is the testbench's per-beat delay and not the board's.

## What the model's figures become at that penalty

The compiler lane's twin I$ model is icache-64b RESULTS, llvm-capstone 5cf6fc326692. It is LRU and indexed by virtual
address, with absolute misses that are the model's own. Its B5TL1 test.pl misses fall from 2,134 M at 16 B to 1,149 M
at 64 B; Plain-matched's from 1,306 M to 773 M.

Runtime's 790-950 s assume a 64-byte miss costs the same as a 16-byte one, 20-24 cycles. With the six extra beats added
in full, because the fetch waits for the whole line, and 24 cycles at 16 B:

| cycles per extra beat (k) | cycles per 64 B miss | Full saves | Plain saves | Full − Plain excess falls |
|---|---|---|---|---|
| 0 (runtime's figure) | 24 | 945 s | 512 s | 434 s |
| **1 (expected)** | **30** | **669 s** | **326 s** | **343 s** |
| 2 | 36 | 394 s | 140 s | 253 s |
| 3 | 42 | 118 s | −45 s | 163 s |

- Break-even is about 3.4 cycles per beat for Full, and 4.8 for the excess.
- At k = 1, Full/Plain on the 13,690 s perl full test moves from 1.371 to about 1.35, the same as runtime's estimate.
  The ratio is insensitive to k because both arms lose misses.
- The limits of these figures are the compiler lane's own. Step 1 found the model's misses do not track board time on
  makerand or nab, and the model has no fetch alignment and no pseudo-random replacement. So the table is a bound on
  the scale, not a time prediction.

## The functional risk, and the gate

P1's variant routed and was then withdrawn. The 95-test sweep found `ldc` and `s06-query-route` failing:
- On that variant a faster front end put the first LDC into the verdict cache while the rev-node unit was still in its
  reset INIT_STAGE. The probe was refused for about 1 M cycles and timed out into a false cause 25 (R-77).
- The holder was never traced. R-77's entry names the I$-line variant as the one tree where it happened.
- Line B carries R-77's fix (b5b2-prefix 7861abcfa: the timeout counts only after acceptance). The same starvation
  there would be a hang, not a 25.
- Line B's lifetime unit is capstone_sublet_life, not P1's rev-node unit, so the INIT ordering may not exist at all.

**The gate, pre-registered in 56ae0407c before any run:**
- **r77-early-ldc and -dly** (an LDC right after reset): SUCCESS on both trees, no probe timeout, the CAPPRINT
  identical. A non-completion on the variant only blocks the build.
- **ldc and s06-query-route,** the two P1 failures: SUCCESS on both.
- **The 95-test sweep** of the variant against gap-wt `.sup/sw-on` (ddf81b475, the same synthesisable RTL as
  8cce17865), by name, with the RVFI compare: values identical; cycles reported. Any value difference is read before
  the variant goes anywhere.
- **Lint** at 8cce17865's counters.

**Readings (rtl lane, 2026-12-03, S12_MEM_DELAY 12, both trees dirty=no; base gap-wt `.sup/ic64*-base`, variant
comb-wt `.sup/ic64*-var`):**
- **ldc and s06-query-route: PASS on both trees.** Each stores 1 to its tohost, and the variant's RVFI traces are
  byte-identical to the base's, with 0 exceptions on either.
- **I-side arms (b5b2-sstci no-timer):** these also confirm that the variant's model has 64-byte lines.

  | arm | tree | cycles | L1I misses | L1I accesses | fetch-empty | ITLB |
  |---|---|---:|---:|---:|---:|---:|
  | n-24 | base | 367,326 | 1,540 | 226,114 | 77,049 | 0 |
  | n-24 | variant | 342,992 | 385 | 200,710 | 49,296 | 0 |
  | n-40 | base | 1,578,714 | 25,267 | 1,526,561 | 1,162,950 | 0 |
  | n-40 | variant | 1,290,973 | 6,318 | 1,126,896 | 818,442 | 0 |

  - Misses are 0.250× on both arms. n-24 predicted about 384 and reads 385; n-40 predicted 0.20-0.35× and reads 0.250×.
  - ITLB reads 0, as predicted.
  - **MISSED:** "n-24's cycles change by less than 2 %". They fall 6.6 %: in a run this short the cold misses are a
    visible share of the time.
  - A fit of cycles on instructions and misses across the two footprints gives about 43 cycles per miss on the base
    and 127 on the variant. That is the simulation-only per-beat cost above.
- **r77-early-ldc and -dly: PASS as pre-registered, on both trees** (`.sup/ic64r-*`).
  - Each completes: tohost 1, 0 exceptions.
  - The variant's RVFI traces are byte-identical to the base's.
  - R43_TRACE was not compiled in, so this shows no hang and no false 25; it does not show whether a probe waited.
  - The first build of the pair failed at cpp: a header comment line of the Line B paragraph began with the word
    "line". The fix is 7321aba1a / 047e42b1f, and the prediction is unchanged.
- **Lint on 047e42b1f: PASS, every counter at the gap batch's numbers.** LATCH 44, MULTIDRIVEN 3, UNOPTFLAT 39 (the
  same 39 names), UNDRIVEN 24, UNUSEDSIGNAL 831, ANVIL_UNOPTFLAT 0. That is 6,976 lint lines, comb-wt
  `.sup/lint-ic64.txt`.
- **95-test sweep against `.sup/sw-on` (comb-wt `.sup/sw-ic64`, 047e42b1f dirty=no, scaffold +CAPSTONE_SIM_DEBUG_MINT as
  sw-on, time_out 2,000,000; 95 ran, 92 logs, the same 3 missing on both sides): NO VALUE DIFFERENCE.**
  - **sweep-compare.py:** 82 identical in exceptions, readings and retired count. 10 differ in retired count only.
    - 9 of them by +1: the final spin instruction retires once more before the run ends.
    - domain-save-C parks at the cycle limit on both sides (996,489 against 996,699).
    - The detector fired 0 times on both sides.
  - **RVFI compare:** 82 identical; 39 parked are compared over their common prefix.
    - Eight traces differ only by that extra final spin.
    - s07-wbuf-tag-reorder (2 lines) and -ctl (6 lines) differ in a store's logged data. `sd x0, 24(s1)` at 0x800000a0
      logs 0x80003140 on the variant and 0 on the base.
    - The base itself logs 0x80003140 for the same test's `sd x0` stores at 0x800000ac and 0x800000b8. That is the
      cursor the preceding capability op wrote into x18.
    - So this is the RVFI store-data field reporting that value for an x0 store, already present on the base, at a
      position that moves with timing. The tests' printed readings are identical.
  - **Cycles:** 67 of 92 differ, 49 faster and 18 slower; geometric mean 0.950 over the 67. The extremes are lcc
    707 → 483 and stc-register-clear 6,868 → 7,262. These are simulation cycles at the testbench's per-beat cost.
  - **The P1 variant's two failures** (ldc, s06-query-route) are identical here in values, RVFI and retired count.

**Verdict on the functional gate: PASS.** Line B's 64-byte variant shows none of P1's failures, and no value
difference across the 95-test sweep, the R-77 pair or the I-side arms. Lint is at baseline. The remaining risk is
silicon-only: an 8-beat I$ refill has never run on the board (its NI-rule and DRAM path are Tier 1 questions), and k
is unmeasured.

## What a build would need, and what a kit would read

- **Synthesis:** the variant on whatever the next bitstream's base is, with the L2 verdict cache.
  - A synthesis-only gate first, since it would share the bitstream with another BRAM consumer.
  - Keys transferred from P1: I$ RAMB36 +48 exactly; core LUT +1,050 ± 1,000; FF +450 ± 300; mapping in class.
- **Silicon:** the per-miss cost at 64 B is the unknown. The runtime lane can measure it on the first boot with an
  I-side probe on both bitstreams.
  - Candidate: b5b2-sstci's no-timer arm as a bare kit, a straight-line block of 40 KiB with ev1/ev15 around it. It
    reads cycles and fetch-empty per miss at 16 B and 64 B. The k that matters comes from their difference.
  - Beside it, the perl test pair the runtime lane plans.
