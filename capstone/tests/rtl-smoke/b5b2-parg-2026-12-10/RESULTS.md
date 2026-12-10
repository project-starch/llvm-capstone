# parg: RESULTS (runtime lane, 2026-12-10)

The pre-registration is PREREG.md (eba44a081686).

## Session

- **Session:** b2-20261210T0715, on board 2, nb-full 8b8bb0ae8, under timer (c).
- **Boots:** six, all READ and all graded PASS. The order was A B B A A B.
- **Flash-back:** 14f2ef81a, read back as resident.
- **Preflight:** every boot logged the registered C10-only line.

## Readings (gcc train01, run0 seconds)

| arm | boots | mean | spread |
|---|---|---|---|
| A, CF-SC-LPC-gtr (parity compiler, options off) | 1741.77, 1740.87, 1740.77 | 1741.137 | 1.00 |
| B, CF-SC-LPF-gtr (both options) | 1719.99, 1720.82, 1720.89 | 1720.567 | 0.90 |

- **r = 0.98819, which is −1.18 %.**
- **The rule passes on all three conditions:**
  - r ≤ 0.996;
  - every output PASS;
  - B's spread (0.90 s) is within A's × 2 (2.00 s).
- **The prediction holds.** r is in [0.985, 0.999], near the twin's −1.29 % of instructions: about 91 % of the
  instruction cut shows up as time.
- **A matches the nb-full row under (c).** A equals vc4kab board 1's CF-SC-gtr-A (1741.29 s) within 0.01 %: the
  parity compiler with its options off changes nothing.

## Full/Plain under (c)

- **Plain (c) gcc train01:** plainc board 3, PLM-SC-gtr 1333.48, 1332.90 and 1333.38 s; mean 1333.253, N = 3.
- **Full/Plain:** A 1.3059 and B **1.2905**.
- **What follows:**
  - With the parity options, gcc train01's Full/Plain is below 1.30 under (c) on nb-full.
  - vc4k adds −0.58 % on gcc (vc4kab board 1, N = 1). That has not been measured on top of LPF.
  - Both are Full-only: Plain's gcc objects are byte-identical with the options on or off (compiler lane's check).
