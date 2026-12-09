# nol3ab: RESULTS (runtime lane, 2026-12-09)

The pre-registration is PREREG.md (1a45c7d4f4e3).

## Sessions

- **Sessions:** b1, b2 and b3-20261209T0457, one per board. Board 1 and board 3 ran AB order, board 2 ran BA.
- **Boots:** all 18 READ.
  - Every grade passed: mcf PASS, gcc PASS, and the full test passed through ft-read-gate.
  - Every gtr and ft boot carries the registered C10-only preflight line.
- **Flash-back:** each session flashed its fallback seal back and read it as resident:

  | board | fallback seal |
  |---|---|
  | 1 | b42c8c644 |
  | 2 | 14f2ef81a |
  | 3 | 8db8f9cda |

## Readings

r = T(B, two-pass, no L3) / T(A, nb-full with L3), per board. mcf and gcc use run0 seconds. The full test uses
results-ft's command windows (the sum of up1 − up0 over both commands).

| stage | board 1 | board 2 | board 3 | geometric mean |
|---|---|---|---|---|
| mcf | 6181.32 → 6176.07, r 0.99915 | 6180.22 → 6180.70, r 1.00008 | 6175.73 → 6179.73, r 1.00065 | 0.99996 |
| gcc train01 | 1785.94 → 1784.45, r 0.99917 | 1784.79 → 1784.96, r 1.00010 | 1784.72 → 1784.74, r 1.00001 | 0.99976 |
| perlbench full test | 11901.38 → 11896.46, r 0.99959 | 11886.59 → 11899.66, r 1.00110 | 11910.98 → 11911.43, r 1.00004 | 1.00024 |

## Predictions

- **Q1, gcc train01, [1.000, 1.004]: MISSED at the low edge.** The geometric mean is 0.99976, and no board reads
  r < 0.999.
- **Q2, mcf, [1.000, 1.004]: MISSED at the low edge.** The geometric mean is 0.99996, and no board reads r < 0.999.
- **Q3, perlbench full test, [1.000, 1.004]: held,** at 1.00024.
- **No r < 0.999 and no r > 1.004** on any board and stage.

## What it means

- **The one-pass CREVOKE (L3) does not move SPEC time on silicon.** Every geometric mean is within ±0.03 % of 1.000.
- **No stage resolves an effect.** The per-board spread is about ±0.1 %, the same as the same-board repeat band, so the
  three readings cannot separate L3 from no effect.
- **The 0.2-0.4 % that Q1's upper bound allowed for gcc is not there.**
- **For the lead's goal** (every stage at Full/Plain ≤ 1.30): L3 is not a lever. It stays in nb-full because it costs
  nothing measurable either way.
