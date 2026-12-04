# b5b2-fasttimer-2026-12-03: RESULTS (runtime lane, 2026-12-04)

The pre-registration is PREREG.md (95e0feb645da).
- **CFT** ran on board 3, b42c8c644 (ftmCF-b3-20261203T0745). **PLMT** ran on board 3, flashed to rvbase 8db8f9cda and
  back (ftmPLM-b3-20261203T0745).
- All 6 boots READ with grade PASS, and every hash equals its campaign's.
- Boot 01 of each arm passed as the Tier 1 of the FW_FAST_TIMER firmware on that seal. That is the first silicon run of
  the fpga/ariane fast path; QEMU had covered only the generic platform.

| boot | capture sha256 (16) |
|---|---|
| CFT-g4mk 01 | 7ee6e3811f2619bf |
| CFT-g1b 02 | 139ef68ebb40d020 |
| CFT-g4mk 03 | 0ee6661e134828b5 |
| PLMT-g4mk 01 | 26b82563cc95fd10 |
| PLMT-g1b 02 | d0d407e9989301dc |
| PLMT-g4mk 03 | cb7a426982deb11c |

## Readings against the campaign means

**References:**
- CF g1b: board 3, N = 3 (b5b2-campaign Amendment 4).
- CF g4mk: board 1 (Phase A), N = 3, 277.610 s.
**Correction (2026-12-04, runtime lane):** perlbench makerand's b42c8c644 reference was cited as 277.297 s "board 1". In b5b2-campaign RESULTS, 277.297 is board 2's Phase C mean; board 1's Phase A CF mean is 277.610 s. The rows below use 277.610 (found by the final-table generator's reference check).

- Plain: b5b2-plain-campaign, board 2: g1b N = 3, g4mk 230.43 s N = 3.

So Full's g1b comparison is same-board. Full's g4mk and every Plain comparison are cross-board (board 3 against 1 or
2). The campaign measured those offsets at 0.06-0.11 % on these stages.

| stage | Plain ref → fast | Δ Plain | Full ref → fast | Δ Full | Full/Plain ref → fast | Δ ratio |
|---|---|---|---|---|---|---|
| lbm | 960.09 → 950.93 | −0.95 % | 1,015.54 → 997.10 | −1.82 % | 1.0578 → 1.0486 | −0.87 % |
| nab | 628.35 → 623.67 | −0.74 % | 727.44 → 716.61 | −1.49 % | 1.1577 → 1.1490 | −0.75 % |
| xz | 4,415.44 → 4,377.04 | −0.87 % | 4,694.98 → 4,609.85 | −1.81 % | 1.0633 → 1.0532 | −0.95 % |
| mcf | 4,641.52 → 4,592.66 | −1.05 % | 6,367.35 → 6,240.61 | −1.99 % | 1.3718 → 1.3588 | −0.95 % |
| perlbench makerand | 230.43 → 227.02 (226.91, 227.14) | −1.48 % | 277.610 → 276.69 (275.82, 277.55) | −0.33 % | 1.2047 → 1.2188 | **+1.17 %** |

## Predictions

- **T1 holds.** Every boot passes, and every hash equals the campaign's.
- **T2 holds.** Plain is faster on every stage, by 0.74-1.48 % (band 0.3-1.5 %).
- **T3 holds on g1b and misses on perlbench.** Full is faster by 1.49-1.99 % on g1b (band 0.6-2.5 %). On perlbench it
  reads −0.33 %, below the band and inside the two boots' own 0.6 % spread.
- **T4 (on every stage Full gains more than Plain) is NOT met.**
  - It holds on all four g1b stages: Full gains about twice what Plain gains, and Full/Plain falls by 0.75-0.95 %.
  - It is reversed on perlbench makerand: Plain gains 1.48 % and Full 0.33 %, so Full/Plain rises by 1.17 %.

## What it means

- **The fast path is a gap lever on lbm, nab, xz and mcf.** There Full/Plain falls by about 0.9 points, the size the
  audit estimated (0.5-1.1).
- **On perlbench it widens the gap, and this is not explained.** That is the stage where the Sstc timer path also
  costs Full, through extra L1I misses inside perl (b5b2-sstc-full RESULTS item 9). Two timer-path changes now both
  behave differently for perl than for the other stages. The interrupt bracket (b5b2-sstc-full Amendment 9, pass E)
  is the next instrument.
- **Not shown:** gcc, imagick and x264, which are not run here. Anything with Sstc, where this path is not taken.
- **Adopting it is the lead's call, together with the Sstc question.** Both change the timer path of both arms.
