# b5b2-vc4kab-2026-12-09: vc4k against nb-full under timer (c) (RESULTS)

Runtime lane, 2026-12-11. PREREG 6aae4a2e9f49, Amendment 1 4285cdff0ed4. Every boot read; every output PASS, the full
tests through ft-read-gate (PASS). Timer (c) by the rule fixed before any boot (sstchpm: ADOPTABLE).

## Readings (run0 seconds; the full test as makerand + test.pl from results-ft's command windows)

| stage | board | A = nb-full 8b8bb0ae8 | B = vc4k e4040462f | r = B/A |
|---|---|---|---|---|
| mcf | 1 (AB) | 6,081.22 | 5,844.00 | 0.96099 |
| mcf | 2 (BA) | 6,085.40 | 5,848.19 | 0.96102 |
| mcf | 3 (AB) | 6,087.26 | 5,844.53 | 0.96013 |
| gcc train01 | 1 (AB) | 1,741.29 | 1,731.25 | 0.99423 |
| gcc train01 | 2 (BA) | 1,741.25 | 1,731.60 | 0.99446 |
| gcc train01 | 3 (AB) | 1,740.33 | 1,731.12 | 0.99471 |
| perlbench full test | 1 (AB) | 236.99 + 11,356.01 = 11,593.00 | 236.99 + 11,286.48 = 11,523.47 | 0.99400 |

Geometric means: **mcf 0.96071 (−3.93 %)**, **gcc 0.99447 (−0.55 %)**, full test 0.99400 (N = 1, Amendment 1).

The two makerand windows are equal to 0.01 s. They were checked at source: each is the difference of the
`@@SPEC-END 0` line's uptimes (A 292.54 − 55.55, B 292.56 − 55.57), so they are two readings, not one value reused.

## Against the PREREG

- **mcf band [0.967, 0.987]: MISSED, on the good side.** 0.9607 is below it. The mechanism is in b5b2-vc4khpm: 131.1 M
  verdict-cache misses removed at 43.3 cycles each, −3.72 % of the HPM window.
- **gcc and full test "no gain": MISSED.** Both gained 0.55-0.60 %. For gcc the mechanism is in b5b2-vc4kgtr (H1: 76 %
  of the verdict-cache misses removed, 47.6 cycles each). The full test has no mechanism reading. The prediction's
  basis was an mcf-only replay (rtl's note).
- **Gate: PASS.** mcf geomean 0.9607 ≤ 0.995; gcc 0.9945 and the full test 0.9940 ≤ 1.001. vc4k is adopted. The rtl
  lane landed it on dev (efe2b97b2499).
- **A-arm consistency.** nb-full mcf under (c) reads 6,081-6,087 s on three boards (0.10 % spread); gcc 1,740.3-1,741.3 s.

## What this establishes

vc4k lowers Full (c) by 3.9 % on mcf and by 0.55-0.60 % on gcc train01 and the perlbench full test, with outputs
unchanged. Against Plain under (c) (b5b2-plainc), these are the lever readings behind mcf 1.281 and perlbench 1.274.
Those used lp64 AGP natives. The one-configuration run with lp64d parity natives is b5b2-vkc-2026-12-10.
