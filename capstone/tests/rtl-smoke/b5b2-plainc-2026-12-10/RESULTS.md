# plainc: RESULTS (runtime lane, 2026-12-10)

The pre-registration is PREREG.md (0b3c348bb2d9).

## Session

- **Session:** b3-20261210T0500, on board 3, nb-plain 02aef4d75, timer (c).
- **Boots:** seven, all READ and all graded PASS. The full test passed FT-READ-GATE-PLAIN.
- **Flash-back:** 8db8f9cda, read back as resident.

## Readings (run0 seconds; the full test is the sum of results-ft's two command windows)

| stage | boots | Plain (c) mean | campaign Plain (b) | (c)/(b) | band | verdict |
|---|---|---|---|---|---|---|
| gcc train01 | 1333.48, 1332.90, 1333.38 | 1333.253 | 1346.21 | 0.99038 | [0.985, 0.995] | held |
| mcf | 4563.90, 4562.62, 4564.29 | 4563.603 | 4601.92 | 0.99167 | [0.985, 0.995] | held |
| perlbench full test | 222.72 + 8825.57 = 9048.29 | 9048.29 (N = 1) | 9144.76 | 0.98945 | [0.975, 0.995] | held |

## Full/Plain under (c)

Full (c) is from vc4kab's A arms (nb-full) and B arms (vc4k), and from parg's LPF arm (the parity options on nb-full).

| stage | Full (c) | Full/Plain (c) | band | verdict |
|---|---|---|---|---|
| gcc train01, nb-full | 1741.29 (vc4kab b1 A) | 1.3060 | [1.300, 1.310] | held |
| gcc train01, parity options | 1720.567 (parg, N = 3) | 1.2905 | | |
| mcf, nb-full | 6081.22 (vc4kab b1 A) | 1.3326 | [1.328, 1.340] | held |
| mcf, vc4k | 5844.0 / 5848.19 (boards 1 and 2) | 1.2806 / 1.2815 | | |
| perlbench full test, nb-full | 11593.00 (vc4kab b1 A) | 1.2812 | [1.275, 1.300] | held |
| perlbench full test, vc4k | 11523.47 (vc4kab b1 B) | 1.2736 | | |

- **Every prediction held.**
- **Plain gains less from (c) than Full:**
  - Plain: −0.96 %, −0.83 % and −1.06 %;
  - Full: −2.50 %, −1.62 % and −2.59 %.
- **Each stage above 1.30 in the campaign reads below it under (c) with its lever:**
  - gcc with the parity options;
  - mcf with vc4k;
  - perlbench with (c) alone.
- **These are pieces of one configuration measured separately.** The one-configuration confirmation at N = 3 on both arms is still owed.
