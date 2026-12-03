# b5b2-tagpath-2026-12-03: RESULTS (runtime lane, 2026-12-04)

The pre-registration is PREREG.md (d3321a585235, Amendment 1 de416aab4e06).
- **TAGF** ran on board 1 on b42c8c644 (tagF-b1-20261203T0607), and **TAGS** on board 3 on 14f2ef81a
  (tagS-b3-20261203T0745).
- All 8 boots READ with grade v2 PASS. Every firmware line reads `HPMFW ev=24,25,26,6,28,2 inh=0x0 scen=0x1ff trap=0`,
  and the named and heartbeat snapshots are complete.
- Read with tag-read.py (this kit).
- Capture sha256, first 16:

| image | TAGF | TAGS |
|---|---|---|
| g4mk | 68f966986630725c | 63fddceff61d1329 |
| g2i | 5a5936cd9e26eaa1 | 4409bed9d3539b74 |
| gtr | 91bbccbdbfe1798e | 9da7b1d0fab2a027 |
| g1b | deeec687ce6463ee | 3ffd9fe90f79ef2f |

## Readings, stage bracket, per 1,000 instructions (ev28 also as a share of cycles)

Event meanings come from the rtl lane's source reading (b42c8c644 perf_counters and wt_axi_adapter.sv, sent
2026-12-03):
- **ev24:** tag reads.
- **ev25:** loads freed by the TWC. They reach the adapter only on L1D refills, never stores.
- **ev26:** tag-write requests, STCs and kernel stores included.
- **ev6:** committed store instructions, STC excluded.
- **ev28:** every non-idle cycle of the tag FSM, including TAG_FILL and CPTAG walks.

| stage | arm | ev24 | ev25 | ev26 | ev6 | ev28 (% cycles) | IPC |
|---|---|---|---|---|---|---|---|
| perlbench makerand | F | 0.000 | 0.184 | 10.309 | 63.83 | 111.65 (4.56 %) | 0.4080 |
| | S | 0.001 | 0.159 | 10.298 | 63.90 | 111.43 (4.54 %) | 0.4071 |
| imagick | F | 0.030 | 1.047 | 0.837 | 84.35 | 4.30 (0.17 %) | 0.4042 |
| | S | 0.030 | 0.998 | 0.826 | 84.40 | 4.02 (0.16 %) | 0.4043 |
| gcc train01 | F | 4.137 | 22.454 | 26.782 | 47.13 | 302.99 (8.31 %) | 0.2743 |
| | S | 4.140 | 22.220 | 26.878 | 47.01 | 303.89 (8.51 %) | 0.2799 |
| lbm | F | 0.002 | 2.062 | 0.442 | 124.89 | 5.46 (0.15 %) | 0.2678 |
| | S | 0.002 | 2.013 | 0.439 | 124.88 | 5.38 (0.14 %) | 0.2681 |
| nab | F | 0.001 | 2.897 | 0.504 | 70.11 | 5.15 (0.21 %) | 0.4037 |
| | S | 0.001 | 2.801 | 0.497 | 70.11 | 5.06 (0.20 %) | 0.4055 |
| xz | F | 0.005 | 1.064 | 1.409 | 67.06 | 17.79 (0.84 %) | 0.4721 |
| | S | 0.005 | 1.039 | 1.405 | 67.08 | 17.71 (0.84 %) | 0.4727 |
| mcf | F | 26.965 | 91.459 | 10.389 | 38.46 | 105.19 (1.94 %) | 0.1840 |
| | S | 26.772 | 91.754 | 10.976 | 37.97 | 107.19 (2.07 %) | 0.1934 |

## Predictions and controls

- **Negative control holds.** The sleep reads ev24-28 = 0 on all 8 boots.
- **Positive control holds.** mcf ev24 > 0: 26.97/ki × 29.47 G = 0.795 G on TAGF.
- **Consistency: CS ≈ CF within ±5 % on ev24-26.** It holds on every stage and event but one: mcf ev26 reads +5.6 %
  on TAGS (10.976 against 10.389). Reported, not explained. Tags are spatial, and the arms differ in seal, kernel and
  board.
- **H-freed holds.** gcc ev26 = 26.78/ki × 13.58 G = 0.364 G (band 0.15-0.6 G), and ev28 is 8.31 % of cycles (band
  3-12 %).
- **H-blind is refuted.** ev26 is below 1.0 G, and ev28 is below 20 %.
- **mcf near P1's F config:**
  - ev24 0.795 G (predicted ~0.8 G): holds;
  - ev26 0.306 G (predicted ~0.2 G): above;
  - ev28 1.94 % (predicted 2-2.5 %): just below.
- **The cost fit has no power.** Over gcc's 15 windows: cycles = 0.001·ins + 0.3·ev26 + 0·ev2 + 3.0e9 per window. So
  by the decision rule, lever 1's test moved to simulation, then to silicon bare kits (below).

## Withdrawn before this record

The runtime lane's message of 2026-12-03 called ev26/ev6 on gcc (57 %) "the unfreed fraction of stores". ev26 counts
tag-write requests including STCs, and ev6 counts store instructions excluding STC, so that ratio is not a fraction of
anything. It was never committed. The PREREG's "ev26/ev6 (the unfreed fraction of stores)" reading line has the same
defect and is not used here.

## Lever 1 after this kit (the follow-ups, each its own record)

1. **Directed sim** (capstone-ariane tag-expose e4b7991cc): at memory delay 12 the sim's store path saturates at gcc's
   density. Exposed cost there is about 15 cycles per unfreed tag write.
2. **Census** (compiler lane 7218247c59d3, tests/twc-census):
   - the rule statistic is 2.44 tag writes per distinct word in 8-write windows, neither verdict;
   - 59.9 % of tag writes have a same-word write within the previous 7 stores;
   - the model matches silicon on ev24 and ev26 (not on ev25, a mapping difference).
3. **The ev28 split from source** (rtl lane):
   - CPTAG acknowledge walks (≤ 91,894 on gcc, ~1,300-1,600 cycles each) and page fills (47,440) are ≤ ~4 % of gcc's
     ev28;
   - so gcc spends ~9.4 adapter cycles per tag op, against an idle floor of 1.
4. **Silicon bare kit TAGX** (tag-expose-bare, on 8cce17865 in the gap-batch session, AS PREDICTED): at GAP 21 the
   path is COMPUTE-BOUND. Drain is 41.79 cycles/store, X = −0.01, and ev28 = ev26 (no queueing). So at gcc's MEAN
   density a tag write costs the core nothing on silicon.
5. **Silicon bare kit TAGB** (tag-burst-bare, rtl lane 0472fb5d6002, board 3 on b42c8c644, tbB-b3-20261203T1847,
   19:05Z), graded TAGX AS PREDICTED:
   - bursts of 8 back-to-back stores at gcc's mean density: drain 41.84, X −0.00 (HIDDEN);
   - bursts at 5 instructions per store: drain 41.82, X −0.00 (HIDDEN);
   - the continuous saturated reference, 2 instructions per store: drain 14.05 cycles/store, X 0.00, ev28 = ev26.

**Lever 1 is CLOSED** by the pre-registered rule: "if the continuous reference itself is < 1, lever 1 closes
outright". On silicon a tag write costs the core nothing, even with the store path saturated. The sim's ~15 cycles per
write is a sim-memory artefact, not silicon.

So gcc's ~9.4 ev28 cycles per tag op measure the adapter's occupancy, not core stall, as the PREREG warned ("ev28 is
never decisive alone"). Tag-write coalescing would not move gcc's time, and it is not designed.
