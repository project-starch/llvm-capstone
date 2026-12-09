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
