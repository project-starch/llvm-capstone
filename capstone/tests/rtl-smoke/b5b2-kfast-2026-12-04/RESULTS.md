# b5b2-kfast-2026-12-04: RESULTS (runtime lane, 2026-12-04)

The pre-registration is PREREG.md (97d970dde64d). The session was kf-b3-20261203T1724, board 3, on b42c8c644 with no
flash.
- **Boot 01:** CFK-g4mk passed as the 0022 kernel's Tier 1 on silicon (Run /init, smoke.dom rc 7).
- **Boots 01-03 READ**, every grade PASS with the hashes equal to the campaign's. Uarts 0b046fa883444c4b,
  6c4020f20a8d1380, eb0ab9bc9d96af69.
- **Boot 04 (CFK-x264w) was withdrawn** by the runtime lane for the lead's Monday deadline, and did not run. Its
  `STOP: payload sha256 or size changed since the gates` line is the withdrawal.

| stage | reference | 0022 kernel | Δ |
|---|---|---|---|
| perlbench makerand | 277.610 (campaign CF, board 1 Phase A, N = 3) | 274.29, 274.70 → 274.50 | −1.12 % (cross-board) |
| lbm | 1,015.54 (campaign CF, board 3, N = 3) | 1,015.59 | 0.00 % |
| nab | 727.44 | 727.23 | −0.03 % |
| xz | 4,694.98 | 4,688.04 | −0.15 % |
| mcf | 6,367.35 | 6,365.52 | −0.03 % |

## Predictions

- **K1 holds.** Every hash equals the campaign's.
- **K2 (x264w) is not tested:** that boot was withdrawn.
- **K3 holds on lbm, nab, xz and mcf,** all within ±0.15 % on the same board (band ±0.4 %, xz −1.0 to +0.4 %).
  perlbench reads −1.12 %, outside ±0.4 %. But its reference is board 1's, and board 3 has no b42c8c644 CF g4mk row on
  the stock kernel, so the board offset is not separable. Not attributed.
- **K4 holds:** no stage is slower.

## What it means

- **The 0022 kernel runs correctly on silicon,** with every output equal.
- **On the stages that make few system calls it changes nothing,** as predicted.
- **Whether it is a gap lever on SPEC stays open,** because x264w, the syscall-heavy stage, did not run. The patch is
  correct and cheaper per call (its twin record). Landing it is a separate decision.
