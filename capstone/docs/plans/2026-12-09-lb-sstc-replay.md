# Verdict cache without tick flushes (the `_sstc` timer path): a board-free replay of mcf, pre-registered

*rtl lane, 2026-12-09. Asked by the runtime lane. This note is pushed before the replay. It ranks a lever; the timer
configuration is the lead's decision, for both arms.*

## Why

a7038b49974f decided LB 1024x8 NO BUILD on mcf from silicon's tick positions: every tick flushed the verdict cache. On
nb-full 8b8bb0ae8 the flush fires on any change of vctx_table or srevroot (`ex_stage.sv:1891`). Under
CAPSTONE_SUBLET_FMT, vctx_table is 1 in S and U while srevroot != 0, and 0 in M unless csupctl.table
(`csr_regfile.sv:3052-3055`).
- **Configuration (b)** is the nb campaign's (bc1ff7dfdc19: "The timer configuration is (b) on all three seals"). The
  kernel's sbi_set_timer ecall enters M on every tick, so every tick still flushes.
- **Configuration (c)** uses the `_sstc` DTB: the kernel writes stimecmp, and the tick stays in S. By source, a U → S → U
  round trip under one srevroot is no namespace change, so the tick does not flush. This has not been run on silicon.

(c) was measured at mcf −1.55 % against (b) (204c90d8b94e). That result is not attributed.

## The replay

- **Trace:** the nested lane's ic7 mcf trace `nested/rectrace-dc/traces/spec-mcf-ic7.1876342`: 65,510,018,752 B,
  1,001,357 ticks, every graded check listed in the record-cache-model README.
- **Tool:** the nested lane's `rcm-lb-dc-thin` (sha256 2a1ce394…), unchanged. `--thin K:PH` keeps tick t only when
  t % K == PH. A dropped tick has every flush bit cleared from its MTI edge through the first MRET after the
  sbi_set_timer ecall (cause 9), inclusive.
- **Arms:**
  - **R0 (control):** `--lb 1024x8 --thin 1:0`. It must reproduce `runs/spec-mcf-ic7/rcm-1024x8.out` exactly: LB
    176,901,864, LB0 184,032,220, flushes 4,013,054.
  - **R1:** `--lb 1024x8 --thin 4294967295:0`. Every tick is dropped (t starts at 1, so t % K is never 0 below K).
    This reads LB0 (64x4, the RTL's size) and LB 1024x8 together.
- **What R1 keeps:** table switches (T), srevroot writes, and every other M round trip.
- **What R1 can over-clear:** a dropped window also clears the flush bit of any other edge inside it. The tool counts
  those as root_writes_inside and other_traps_inside; both are reported.
- **Not modelled:** (c)'s kernel path, which has no ecall. The ecall's instructions stay in the trace, a negligible
  difference.

## Gates (before any reading is believed)

- **G1:** R0 equals the ic7 record on the three numbers above.
- **G2:** R1's thin line reads dropped = ticks = 1,001,357, closed = dropped, open_at_end 0.
- **G3:** R1's LB flushes are at most 4,013,054 − 2 × 2 × 1,001,357 + 100 = 8,726. That is the table flushes plus a few
  others.
- **G4:** R1 reads LB ≤ LB0, and LB0 ≤ R0's LB0.

## Predictions (written before the replay, from the measured points only)

64x4 (LB0) barely depends on ticks:
- ic7 with all ticks: 184,032,220;
- ic7 with half of them: 182,435,020;
- ic6 with all ticks: 182,301,573;
- ic6 with half of them: 181,540,710.

1024x8's removed n climbs steeply as ticks thin: 7.13 M at 1,001 k ticks, 23.3 M at 501 k, 26.6 M at 467 k, 56.0 M at
350 k, 85.2 M at 234 k, 129.1 M at 117 k.

1. **P1, 64x4 without tick flushes (R1 LB0): in [179.5 M, 181.5 M].** Linear in ticks from the ic7 pair, this gives
   about 180.8 M. Against silicon's placement (a7038: LB0 182,545,346), the removed misses are in [1.0 M, 3.0 M]: at
   most 0.07 % of 165.03 G at the cold 40.4 cycles. So the verdict cache at its own size explains essentially none of
   (c)'s −1.55 %.
2. **P2, 1024x8 without tick flushes: removed n = R1 LB0 − R1 LB in [130 M, 175 M].** The curve is still steep at
   117 k ticks, and a linear extrapolation to 0 overshoots LB0, so the curve must saturate below it.
3. **The rule** is the README's, on b42c8c644's mcf row (165.03 G; nb-full's own mcf time is the runtime lane's to
   supply):
   - BUILD-eligible at warm 15.6 if n ≥ 105.8 M (1 % of 165.03 G);
   - NO BUILD if n × 40.4 < 1.65 G, that is n < 40.85 M.
   P2 predicts BUILD-eligible, CONDITIONAL on (c). A reading in [40.85 M, 105.8 M] is UNDECIDED.
4. The cold fraction of the removed misses (`v3 pop removed_lb`) is reported. Under ticks it was 0.83. Without ticks,
   residency is not graded: the v3 residency bits were recorded under the trace's own ticks, which is why
   mismatch_vs_LB0 is nonzero on a thinned run.

## Plain stores to record memory (the RC's open condition, for the runtime lane)

An RC tagged by record address needs every writer of record memory to go through it, or to be snooped. On the twin
trace, writes come only from the lifetime operations (`LB op` mem_writes 362,469 on ic7). The trace does not see
ordinary stores to the table. Where to look first:
- the kernel module's table setup and growth, which write headers and free lists (the T events, "fresh tables": 3,805
  T events on ic7);
- any CSMINT or collection emulation in firmware or the module (Line B's runtime never writes csupctl 0x7C4, per the
  README);
- the capstone-qemu Line B tracer's store hook, to tell whether table-range plain stores could be traced at all.

## Readings (2026-12-09, 08:16-08:21Z, `perf/rvcm/lbsstc/R0.out`, `R1.out`, tool sha256 2a1ce394… recomputed)

| item | pre-registered | read | |
|---|---|---|---|
| G1 R0 = ic7 record | LB 176,901,864, LB0 184,032,220, flushes 4,013,054 | identical on all three | PASS |
| G2 thin line | dropped = ticks = 1,001,357, closed = dropped, open_at_end 0 | dropped 1,001,357, closed 1,001,353, reopened 4, open_at_end 0 | MISS by the letter |
| G3 R1 flushes | ≤ 8,726 | 7,626 (= 2 × 3,805 tables + 16) | PASS |
| G4 ordering | LB ≤ LB0 ≤ 184,032,220 | 667,282 ≤ 180,461,677 ≤ 184,032,220 | PASS |
| P1 64x4 without ticks | [179.5 M, 181.5 M] | 180,461,677 | PASS |
| P2 1024x8 removed n | [130 M, 175 M] | 179,794,395 | **MISS, above the band** |

- **G2:** four windows were still open when the next MTI arrived, so each merged into the next tick's window. closed +
  reopened = dropped. The flush bits cleared are 4,005,428, which equals 4 × 1,001,357 by coincidence (corrected after
  the audit, below). Of the 973,671 other traps inside the windows, all are STIs (irq 5) and none carries a flush bit.
  But all 8 srevroot writes inside the windows carried one, and the tool cleared them: they sit in the 4 reopened
  windows, which lack an ecall 9 and a second MRET. Impact is zero: each cleared srevroot edge follows a T event, which
  flushes LB unconditionally, with no record event between.
- **P1, the verdict cache at its own size.** Without tick flushes, 64x4 removes 182,545,346 − 180,461,677 = 2,083,669
  misses against silicon's placement (a7038). That is 0.051 % of 165.03 G at the cold 40.4 cycles, and 0.055 % of
  nb-full's timed mcf, 154.4 G (the runtime lane's figure, nbhpm g1b, 0883428f17bb). At the cold 40.4, the README's
  AVERAGE cold miss and not a proven maximum, that is about 3 % of (c)'s −1.55 %.
- **P2, 1024x8.** With no tick flushes, 1024x8 misses 667,282 times, against 1,963,116 installs. The 64x4 misses are
  almost all capacity misses of a working set that 8,192 ids hold. The curve saturates harder than predicted. The cold
  fraction of the removed misses is 0.9937 (residency bits recorded under the trace's own ticks; not graded).
- **The rule:**
  - On 165.03 G: removed × warm 15.6 = 2.805 G = 1.70 %; at cold, 4.40 %. That is BUILD-eligible (n ≥ 105.8 M).
  - On nb-full's 154.4 G: 1.82 % / 4.70 % (BUILD-eligible at n ≥ 99.0 M).
  - CONDITIONAL on configuration (c), the lead's call for both arms, and on (c) leaving few residual flushes (the
    audit's tolerance, below). The no-flush tick is measured in a directed simulation and seen on silicon for perl (both
    below, eb0eed044), not on 8b8bb0ae8 and not for mcf. "BUILD-eligible" means only that the removed-miss term clears
    the line. The README's premise that an LB-size candidate adds no new miss type was written for a flop LB. A
    block-RAM LB's added cost (a later verdict) is not established.

## Amendment 1 (before the size sweep): which size captures it

1024x8 is 8,192 ids, a size not yet costed in RTL. The size curve without ticks decides the candidate.
- **Run:** R1's flags (`--thin 4294967295:0`) with `--lb` 128x4, 256x4, 128x8, 256x8, 512x8, 512x4, 1024x4 and 2048x8.
- **Gates:**
  - every arm's LB0 equals R1's 180,461,677;
  - LB misses are non-increasing in total entries within each way count;
  - 1024x8 is not re-run (R1 is the anchor).
- **Prediction, written with low confidence:** misses fall steeply once the size exceeds the working set. 1,963,116
  installs against 667,282 misses at 8,192 ids put the working set in the low thousands of ids.
  - 2048 entries (256x8, 512x4) remove at least 50 % of 180.46 M;
  - 512 entries (128x4) remove under 25 %.
  - Each size is graded on the same rule (BUILD-eligible at n ≥ 105.8 M on 165.03 G / 99.0 M on 154.4 G) and reported,
    whichever band it lands in.

## Readings, Amendment 1 (2026-12-09, 08:22-08:27Z, `perf/rvcm/lbsstc/S-<geometry>.out`, all rc 0)

Every arm reads LB0 180,461,677 (the gate) and R1's thin line exactly. Misses are non-increasing in total entries
within each way count (the gate).

| geometry | ids | LB misses | removed n | share at warm 15.6 / cold 40.4, of 165.03 G | of 154.4 G (nb-full) | rule |
|---|---:|---:|---:|---|---|---|
| 128x4 | 512 | 178,254,211 | 2,207,466 | 0.021 / 0.054 % | 0.022 / 0.058 % | NO BUILD |
| 256x4 | 1,024 | 172,331,010 | 8,130,667 | 0.077 / 0.199 % | 0.082 / 0.213 % | NO BUILD |
| 128x8 | 1,024 | 172,731,423 | 7,730,254 | 0.073 / 0.189 % | 0.078 / 0.202 % | NO BUILD |
| 256x8 | 2,048 | 152,534,360 | 27,927,317 | 0.264 / 0.684 % | 0.282 / 0.731 % | NO BUILD |
| 512x4 | 2,048 | 149,844,480 | 30,617,197 | 0.289 / 0.750 % | 0.309 / 0.801 % | NO BUILD |
| 512x8 | 4,096 | 60,969,409 | 119,492,268 | 1.130 / 2.925 % | 1.207 / 3.127 % | BUILD-eligible |
| 1024x4 | 4,096 | 55,327,898 | 125,133,779 | 1.183 / 3.063 % | 1.264 / 3.274 % | BUILD-eligible |
| 1024x8 (R1) | 8,192 | 667,282 | 179,794,395 | 1.700 / 4.401 % | 1.817 / 4.704 % | BUILD-eligible |
| 2048x8 | 16,384 | 667,282 | 179,794,395 | as 1024x8 | as 1024x8 | (floor) |

- **Prediction:**
  - "512 entries remove under 25 %": PASS (1.2 %).
  - "2,048 entries remove at least 50 %": **MISS** (15.5 % and 17.0 %).
  - The working set lies between 2,048 and 8,192 ids. 8,192 already reaches the compulsory floor, since 16,384 reads the
    same 667,282.
- **The smallest BUILD-eligible size is 4,096 ids, 16x the RTL's 256.** It is eligible only under configuration (c).
  Under (b), every size is NO BUILD (a7038).
- **The no-flush tick is MEASURED in simulation, not only read from source.**
  - Source: b5b2-sstci.S's CAPB arm (lint-wt `.sup/sstcap`, eb0eed044's core, 2026-12-03, in that file's header).
  - Kernel re-arming through SBI, (b)'s shape: 14,934 R-43 replays over 453 ticks, about 33 per tick, one per id after
    each flush.
  - Kernel writing stimecmp itself, (c)'s shape: 0 replays and 0 walks over 410 ticks.
  - Not re-run on 8b8bb0ae8. nb-full's vctx_table key (`csr_regfile.sv:3052-3055`) is the one that read cites.

**What a BUILD would still need, none of it read here:**
- **RTL cost of a 4,096-id verdict cache.** Today's 64x4 holds full-id tags in flops. 4,096 × (id tag + live) is about
  130 Kbit, so it needs block RAM. A block-RAM lookup is registered, so a capability access's verdict could arrive a
  cycle later. That is a timing and pipeline question for the LSU, which this replay cannot see.
- **The other programs.** The README's rule asks for a gain on one program and no loss on any. A larger LB adds no new
  miss type, but a slower lookup would add cost on every program. Line B's gcc row on record is gcc TEST (8,921 misses),
  which the standing rule excludes. A gcc train row, and perl's, are owed under (c).
- **Configuration (c) itself.** It is the lead's decision for both arms. Perlbench read +3.0 % under (c) on eb0eed044,
  unattributed (204c90d8b94e).
- **The cost per removed miss on nb-full.** The shares above use the README's b42c8c644 pair: warm 15.6 and cold
  40.4. The runtime lane's 33.6 cycles is a per-L1D-miss figure, not a per-verdict-miss one.

## Audit (claim-auditor, 2026-12-09, after the readings and before the dev landing)

Verdict: PLAUSIBLE-BUT-UNPROVEN. Every count and share recomputes, and the pre-registrations were pushed before their
runs (remote reflog 08:16:13Z before START 08:16:21Z, and 08:21:55Z before 08:22:06Z). The readings above are corrected
where it found errors:
- **G2's "no flush bit of any other edge was cleared" was false** (corrected above). The 8 cleared srevroot edges change
  no count.
- **G3's pre-registered bound was mis-computed:** 4,013,054 − 4,005,428 + 100 = 7,726, not 8,726. The reading of 7,626
  passes either bound.
- **The non-tick flushes on the twin:** 3,821 flushing edges lie outside the windows (3,796 srevroot writes, 12 ecall 9,
  12 MRET, 1 illegal-instruction trap). With the T flushes that is R1's 7,626 exactly.
- **Silicon evidence, which the readings first said did not exist:** 204c90d8b94e's RESULTS (eb0eed044, perl's stage
  window, HPM pass B) read, from (b) to (c):
  - ev23 R-43 replays: 440,030 → 1,287 (−99.7 %);
  - ev29 walks: 54,709 → 100.

  That is the per-tick verdict-cache flush disappearing under (c) on silicon: perl, N = 1 per configuration, not mcf.
  Checked here in that commit's diff.
- **Residual-flush tolerance** (the auditor's runs, same tool, `--thin K:0` keeping every K-th tick as a stand-in for
  residual flushes under (c); removed n recomputed here from its output files):

| geometry | ticks still flushing | removed n | on 165.03 G (≥ 105.8 M) | on 154.4 G (≥ 99.0 M) |
|---|---:|---:|---|---|
| 512x8 | 10,013 | 116,849,160 | eligible | eligible |
| 512x8 | 33,378 | 109,771,839 | eligible | eligible |
| 512x8 | 111,261 | 88,836,451 | UNDECIDED | UNDECIDED |
| 1024x4 | 33,378 | 119,736,688 | eligible | eligible |
| 1024x4 | 111,261 | 100,781,961 | UNDECIDED | eligible |

  On 165.03 G, 4,096 ids stays eligible up to about 45 k (512x8) or 90 k (1024x4) residual flush events over mcf's run,
  interpolated. Against silicon's ~660 k ticks, (c) must remove about 93 % or 86 % of the per-tick flushes. perl's
  −99.7 % suggests it does; no mcf reading exists.
- **154.4 G** is the runtime lane's figure for nb-full's timed mcf (capture b63b41bcf29e242a, RESULTS runtime/b5b2-linux
  0883428f17bb), as reported to this lane. The auditor did not find it in that commit's diff, so it is unverified here.
  No verdict changes with 165.03 G, except 1024x4 at 111 k residual flushes.

**The cheapest settling readings:**
- an mcf-stage HPM boot under (c) on nb-full, reading ev23 and ev29;
- a firmware tally of M-mode traps under (c), to bound residual flushes against the tolerance above.

## Amendment 2 (2026-12-09, before the runtime lane's (c) HPM boot on board 1, ~19:30): how its mcf reading grades this note

The boot is the runtime lane's, pre-registered by them. It uses HPM-firmware images with the (c) DTB, Full events
1, 2, 23, 29, 30, 31, on board 1, and is compared with nbhpm's (b) readings from the same board. This amendment fixes
only how this lane reads its mcf row.

- **ev23 (R-43 replays ≈ verdict-cache misses) cannot settle the tolerance on mcf.** mcf's 64x4 misses are capacity
  misses; P1 removes only 2.08 M of 182.5 M. The prediction is ev23(c) / ev23(b) in [0.975, 0.995], a silicon check of
  P1. perl's −99.7 % was possible because perl's misses are flush-dominated; mcf's are not.
- **ev29 (record-TLB walks started) is the flush proxy.** The replay's record-TLB misses are 2,325,014 with ticks (R0)
  and 5,864 without (R1), so they track flushes. The residual-flush fraction is f = ev29(c) / ev29(b), same stage and
  same board. Against the audit's tolerance (45 k / 90 k residual flushes over about 660 k ticks):
  - f ≤ 0.068: 512x8 and 1024x4 both stay BUILD-eligible (conditions as above);
  - 0.068 < f ≤ 0.136: 1024x4 only;
  - f > 0.136: neither; 4,096 ids is UNDECIDED.
- **Limits:**
  - walks per flush on silicon are assumed equal to the twin's;
  - the no-flush floor is taken as the twin's (0.25 % of R0's);
  - if ev29(b) on mcf is under 100,000, f is not read (too few walks to resolve 0.068), and the row is reported as NO
    READING for this purpose.
- **Not changed by this amendment:** the RTL cost of a block-RAM LB, the gcc train and perl rows, and the lead's
  decision on (c).

**Amendment 2, source corrected (2026-12-09, after Amendment 3's sim and before any (c) reading).** Above, "compared with
nbhpm's (b) readings from the same board" cannot hold. nbhpm's Full firmware counted events 1, 2, 22, 28, 30 and 31, so
it has no ev23 and no ev29. The (b) side of f is instead sstchpm's own last Full boot: HPMbF-mcf (mcf alone, base DTB,
firmware events 1, 2, 23, 29, 30, 31, board 1; PREREG runtime/b5b2-linux 324803042d99). The rule, thresholds and
NO-READING floor are unchanged. ev30 (walk cycles) from nbhpm board 1, mcf 0.0612 % of the window, stays a cross-check
only. Correction relayed by the runtime lane.

## Amendment 3 (2026-12-09, before any run): keep the array across M instead of relying on (c), a sim check

The runtime lane asked whether the verdict array could survive the M round trip of timer (b) itself, so that the
4,096-id result above would not depend on (c). Read from 8b8bb0ae8's source:
- **Dropping the flag term alone is unsound.** Fills from the record unit carry no namespace (ex_stage.sv
  revnode_fill_*), and the array is keyed by id alone. A lifetime operation M runs on the physical pool would install a
  physical (g,i) that a virtual access then hits (a false ALLOW). The same operation's write of index i would also
  clear a live virtual entry (a spurious 25). b5b2-nsedge's NS_SIM_NOFLUSH mutant already reads the first of these.
- **Under the Sublet format a one-gate fix suffices.** The flag changes with srevroot unchanged only at M entry and
  MRET: csupctl is deleted (csr_regfile.sv, step 8a), so M is always the physical pool, and CSSUPERVISE and CSRUNV
  are illegal, so no supervised context exists. M and every mode with srevroot 0 are plain, so no lookup is ever made
  in the physical namespace. The array can therefore take the virtual namespace's traffic only, and drop the flag term
  from its own flush.
- capstone-ariane `nb-full-nstag` e919fa460 does exactly that:
  - `revnode_arr_flush` (srevroot change, strobe, pw_wr_drop);
  - `revnode_tap_vctx_q` registered beside the fill taps;
  - `rvc_ins_valid` and `rvc_inv_valid` gated by it.
  - Every other consumer of the namespace flush is unchanged.
- The base `nb-full-nstag-base` f5ba46198 = 8b8bb0ae8 + the tests only.
- The campaign firmware (sbi-keep 25b14da6, keep-tags + FW_FAST_RDTIME) runs no lifetime operation in M; its STC/LDC
  go to the M-private slots below scratch. The one condition not covered, plain stores into the current table's
  records, is the same in S as before.

Runs: `.sup/run-arm-l.sh`, S12_MEM_DELAY 12, +SUP_TRACE, the simulation mint; nbfnsb-wt (base) and nbfns-wt (nstag), each
on a committed tree.

Predictions:
1. **b5b2-nsmtrip** (the header's table; cause readings R1 R1b R2 R3 R4, then replay deltas d1..d4):
   - base: `0 0 0 0 0x19`, with d1 >= 2 and d2, d3, d4 >= 1.
   - nstag: `0 0 0 0 0x19`, with d1 >= 2, d2 = d3 = 0 and d4 >= 1.
   - nstag + NS_SIM_NOTAG: `0 0 0x19 0 0`, with d2 = d3 = d4 = 0.
   - Traps 1 in all three.
   - If the mutant leaves R2 and R4 at the build's values, the test is VOID as a hazard test.
2. **b5b2-nsedge** (the build): nstag equals the base value for value, trap count included.
3. **b5b2-sstci CAPB, FOOT 40, arms N/B/C/F**, with readings ev23 (replays) and ev29 (walks):
   - Base: each arm's ev23/ev29 within 1 % of eb0eed044's (B 14,934 / 453; F 14,932 / 453; C and N 0 / 0), ticks
     within 1.
   - nstag:
     - N and C equal the base's ev23 and ev29.
     - **B: ev23 <= 40 and ev29 <= 40.**
     - F, where srevroot edges still flush (the control that a real namespace change still empties the array): within
       1 % of the base's F.
     - B's cycles and L1I misses (ev1) above C fall to at most 25 % of the base's B-above-C gap.
4. **Lint** (rtl-lint-gate) on e919fa460: every counter at nb-full's (LATCH 44, MULTIDRIVEN 3, UNOPTFLAT 39,
   UNDRIVEN 24, UNUSEDSIGNAL 831), with the 39 loop names identical.

What it decides: a pass on 1-3 shows (b)'s per-tick flush can be removed in RTL by a gate rather than by the DTB. The
4,096-id row above then has a route that does not depend on (c). It stays a lever ranking, not a build: the BRAM
lookup cost is still unestablished, and the build and the timer configuration are the lead's.

### Readings, Amendment 3 (2026-12-09, 10:43-12:05Z)

Runs:
- base f5ba46198: nbfnsb-wt `.sup/nsb`, PROVENANCE `rtl_dirty=no`.
- nstag e919fa460: nbfns-wt `.sup/nst`, the same; `.sup/nsx` is the NS_SIM_NOTAG mutant.
- Values come from the retirement traces (`capprint-readings-fixed.py`, the lane's grader).
- The readings, the corrected header and a comment-only correction are on capstone-ariane `nb-full-nstag` 5fdcc1df0.

| item | pre-registered | read | |
|---|---|---|---|
| 1 nsmtrip, base | R 0 0 0 0 0x19; d1 >= 2, d2-d4 >= 1; traps 1 | R 0 0 0 0 0x19; d 2 1 1 1; traps 1 | PASS |
| 1 nsmtrip, nstag | R 0 0 0 0 0x19; d2 = d3 = 0, d4 >= 1 | R 0 0 0 0 0x19; d 2 0 0 1; traps 1 | PASS |
| 1 nsmtrip, NOTAG mutant | R 0 0 0x19 0 0; d2-d4 = 0 | R 0 0 0x19 0 0; d 2 0 0 0; traps 1 | PASS (the mutant fires on R2 and R4) |
| 2 nsedge | nstag = base | both 0 0x19 0 0 0 / 0x19 0 / 0x19 0 0x19 0 / 0 0x19 0x19 0 / 6 | PASS |
| 3 CAPB base, vs eb0eed044 | within 1 %, ticks within 1 | B 14,763 / 448 (old 14,934 / 453), F 14,751 / 447; C and N 0 / 0 | **MISS by the letter** |
| 3 CAPB nstag N, C | = base | identical in all nine values | PASS |
| 3 CAPB nstag B | ev23 <= 40, ev29 <= 40 | **0, 0** (base 14,763 / 448) | PASS |
| 3 CAPB nstag F (srevroot edges) | within 1 % of base F | identical in all nine values (14,751 / 447) | PASS |
| 3 CAPB nstag B above C | <= 25 % of base's gap | cycles 8,321 vs 411,344 (2.0 %); L1I misses 68 vs 3,396 (2.0 %) | PASS |
| 4 lint e919fa460 | nb-full's counters, 39 loop names | LATCH 44, MULTIDRIVEN 3, UNOPTFLAT 39, UNDRIVEN 24, UNUSEDSIGNAL 831, gate PASS, names identical | PASS |

Notes on the readings:
- **The CAPB base miss.** I banded absolute counts across two trees. 8b8bb0ae8 runs 448 ticks in the window where
  eb0eed044 ran 453, while replays per tick are 32.95 against 32.97. The band should have been per tick. Every nstag
  item is graded against the same-tree base and holds.
- **Why R4 still tests the physical-live install.** In the nsmtrip run, x17's stored word 1 reads 0x100000007: the
  pool recycled slot 3 as {1,3}. T1 holds slot 3 at generation 0, so the case is a physical live install of an index
  that T1 holds live at another generation.

**Audit (claim-auditor, static, before the readings):**
- SUPPORTED:
  - no lookup in the physical namespace under the Sublet format (sup_active stuck at 0, csupctl deleted, dynlt off, the
    PC verdict never reads the array);
  - every record write is tagged with the namespace its address went to (one vctx_rev_q flop selects both, and
    rev_busy covers every write cycle);
  - the born-dead install and the invalidate are gated by one bit;
  - ungated probe resolution is no worse than the base.
- REFUTED: my "(c) as in S before". Under timer (b) the base met the LSU's record-writer contract by the per-tick M
  edge (load_store_unit.sv, PRECONDITION -- WHO WRITES NODE RECORDS). Without that edge, only an srevroot change the
  held copy sees empties the array, and under the Sublet format the csupctl strobe does not exist.
  - That is exactly the base's exposure under (c).
  - The runtime lane read the Line B kernel patches (a reading, not a run):
    - switch_mm writes srevroot on every mm switch, and a dead table's root page is reused only after a switch to a
      task whose root differs;
    - the kernel's plain stores touch only the header, directory entries and freshly zeroed record pages.
  - The runtime lane offered to harden the first point (srevroot = 0 before a table's root page is freed).
  - The RTL alternative, independent of scheduling, is a candidate and is not in e919fa460: a sticky "srevroot written"
    bit, consumed as an array flush on the next idle cycle.
- Two pre-existing routes are identical in the base and nstag, and neither is opened by the change:
  - back-to-back lifetime operations across a privilege change run in the previous namespace;
  - a drained wrong-path operation after MRET can set the ALLOW record from pool liveness.
  Both need a lifetime operation in M, and the campaign firmware runs none.

**Conclusion.** (b)'s per-tick flush can be removed in RTL by a one-bit gate, with no dependence on the DTB. In sim:
- B's replays and walks go to 0;
- B's cycles and I$ misses come within 2 % of (c)'s shape;
- srevroot edges still flush;
- both hazards the gate exists for are shown to fire without it.

So the 4,096-id row (Amendment 1) has a route that does not depend on (c). At 64x4 alone the lever is about
3.6 M misses, under 0.1 % of mcf's cycles. This ranks the lever only: the BRAM lookup cost of a 4,096-id array is still
unestablished, and a build and the timer configuration are the lead's.

## Amendment 4 (2026-12-10, after the (c) mcf reading and before this replay): ev29 is not a flush proxy for the 64x4

**Correction to Amendment 2.**
- Amendment 2 calibrated ev29 on the twin's record-TLB misses, 2,325,014 (R0) and 5,864 (R1). Those are the tool's
  **LB row**: the TLB behind the 1024x8 array being sized, whose misses collapse to 667 k without ticks.
- Silicon's ev29 counts walks behind nb-full's **64x4** (8b8bb0ae8 `ex_stage.sv:2351`, LOOK to WALK). That is a 16-entry
  round-robin record TLB over 256-record pages (`:2219`, `:2394-2398`), probed by every verdict miss and every operation
  record access. Its probe stream stays near 180 M without ticks.
- The tool never printed LB0's TLB row. "Walks track flushes" held for the 1024x8 stream only. The rule's f and its
  thresholds are withdrawn, and the runtime lane's (c) row (f = 0.2255) is NO READING for this note.
- The twin's flush-free streams already sit near silicon's (c) 431,415:
  - GC: 178 M lookups, flushed only at the 3,805 table switches, 497,959 TLB misses;
  - NC: 452,168.
  Both use LRU.

**The check.** `rcm-lbtlb` (`perf/rvcm/lbtlb/`) is the tool above with two additions, nothing else changed:
- it prints LB0's TLB row;
- beside the LRU TLB it keeps the RTL's: 16 entries, round-robin install on a miss, all cleared by the same flushes, and
  a pointer not reset by a flush.

Runs are R0 (`--thin 1:0`) and R1 (`--thin 4294967295:0`), `--lb 1024x8`.

**Gates:**
- LB0 check misses are 184,032,220 (R0) and 180,461,677 (R1).
- The LB row's LRU TLB misses are 2,325,014 (R0) and 5,864 (R1): the new print reads the same counter as before.

**Predictions, written before the run.** Totals are check plus op:
- R1 LB0 TLB misses in [0.40 M, 0.65 M] (LRU) and [0.40 M, 1.0 M] (round robin).
- R0 LB0 TLB misses in [2.2 M, 3.2 M] in both forms.

**Grade against silicon** (runtime/b5b2-linux sstchpm RESULTS, board 1):
- (b) 1,913,502 is compared with R1 + (R0 − R1) × 660/1,001.4. That scales the twin's 1,001,357 ticks to the audit's
  ~660 k silicon ticks. Within ±30 %, the twin is calibrated for ev29.
- (c) 431,415 against R1 (round robin):
  - **At most 1.5 × R1:** the residual is the record TLB's capacity misses, with no evidence of non-tick flushes beyond
    the twin's 7,626.
  - **Above 1.5 × R1:** the excess, divided by (R0 − R1) / 1,001,357 walks per tick, estimates residual tick-equivalent
    M round trips. That estimate is graded against Amendment 1's 45 k / 90 k tolerance.

### Readings, Amendment 4 (2026-12-10, 01:30-01:35Z and 01:36-01:40Z, `perf/rvcm/lbtlb/`, all rc 0)

The tool is `rcm-lbtlb.c`, the thin tool plus the two additions. The diff against the copied `base.c` is the RTL TLB
struct, its two probes, its clear and one print line.

| item | pre-registered | read | |
|---|---|---|---|
| gate: LB0 check misses | 184,032,220 / 180,461,677 | identical | PASS |
| gate: LB LRU TLB misses | 2,325,014 / 5,864 | identical (op 42,022 / 439, as before) | PASS |
| R1 LB0 TLB misses, LRU | [0.40 M, 0.65 M] | 475,095 (check 452,286 + op 22,809) | PASS |
| R1 LB0 TLB misses, round robin | [0.40 M, 1.0 M] | 462,744 (443,770 + 18,974) | PASS |
| R0 LB0 TLB misses, both forms | [2.2 M, 3.2 M] | 2,367,036 in both (2,325,014 + 42,022) | PASS |
| (b) calibration, within ±30 % | 462,744 + (R0 − R1) × 660/1,001.4 = 1,717,874 | silicon 1,913,502, × 1.114 | PASS |
| (c) | ≤ 1.5 × R1 = capacity | silicon 431,415 = 0.932 × R1 (round robin) | **CAPACITY** |

**Reading.**
- Under ticks, LB and LB0 read the same TLB count, and so do LRU and round robin. Every tick window touches at most 16
  record pages, so each miss is the first touch of a page after a flush. That count then depends only on which pages
  the window touches, not on which array is in front of the TLB.
- Without ticks, the 64x4's 180 M probes keep about 0.46 M record-TLB capacity misses. That is where silicon's (c) reads.
- So the 431 k ev29 under (c) are record-TLB capacity misses behind the 64x4. They are not non-tick M entries, and
  nothing in them needs nstag.

**What it cannot resolve.**
- The twin gives 1.90 walks per tick-equivalent flush, so the 1.5× threshold leaves room for about 122 k residual
  round trips. That is coarser than Amendment 1's 90 k tolerance.
- The point estimate is below zero. With (b)'s calibration factor of 1.114, a flush-free (c) would read 515,440;
  silicon reads 84 k fewer.
- The residual count stays with ev23 and the A/B's own time. ev29 bounds it only at the few-hundred-k scale.

**1024x4 arm** (`S-1024x4.out`):
- LB check misses 55,327,898, and LRU TLB 354,181 / 26,713, equal to Amendment 1's sizing run. This is the gate.
- Round robin: 310,852 + 20,275 = 331,127.
- The vc4k lane's ev29 prediction is taken from this arm.
