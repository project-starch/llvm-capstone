# Line B final results table (generated)

Generated 2026-12-13T08:56:35Z by `gen-table.py` (sha16 40972afe205987a2), sessions.json b5c7abb8e07cdf07, references.json 957e6dcb471f95c1; captures under `$CAPSTONE_HDD/b5b2linux`. Regenerate: `python3 -I gen-table.py` in final-table/. Do not edit by hand.

Each cell: Full/Plain (F/P) or +Spatial/Plain (S/P) as a ratio of means, then (variant; N arm / N Plain). Variant a = the campaign B5TL1 build, b = the auipcgp build; a track takes gap: b>a, nb: b>a, vkc: c (first variant with data); (a) and (b) are never pooled, and both are listed in the detail tables. "—" = no reading.

Plain denominators: Line B campaign: Full b42c8c644, +Spatial 14f2ef81a, Plain 8db8f9cda; gap seals: Full 8cce17865, +Spatial 56a2b305f; Plain = the campaign's Plain means (no Plain gap seal); nb seals: Full nb-full 8b8bb0ae8, +Spatial nb-spatial 282cbfa6b, Plain nb-plain 02aef4d75; Plain = nb-plain captures only; VC4K-C: Full vc4k e4040462f, +Spatial nb-spatial 282cbfa6b (lp64d parity natives), Plain nb-plain 02aef4d75; all timer (c).

| stage | P1 measured | P1 tick-free | Line B campaign F/P | Line B campaign S/P | gap seals F/P | gap seals S/P | nb seals F/P | nb seals S/P | VC4K-C F/P | VC4K-C S/P |
|---|---|---|---|---|---|---|---|---|---|---|
| gcc train01 | 1.201 | 1.3146 | 1.393 (N=3/3) | 1.363 (N=3/3) | 1.358 (b; N=1/3) | 1.328 (b; N=1/3) | 1.326 (b; N=3/3) | 1.295 (b; N=3/3) | 1.284 (c; N=4/3) | 1.271 (c; N=3/3) |
| imagick | 1.076 | 1.1644 | 1.153 (N=3/4) | 1.151 (N=3/4) | 1.148 (b; N=2/4) | 1.143 (b; N=1/4) | 1.141 (b; N=3/3) | 1.135 (b; N=3/3) | 1.131 (c; N=3/3) | 1.131 (c; N=3/3) |
| perlbench full test | 1.210 | 1.3533 | 1.371 (N=3/3) | 1.325 (N=3/3) | 1.332 (b; N=1/3) | 1.304 (a; N=1/3) | 1.301 (b; N=3/3) | 1.266 (a; N=3/3) | 1.259 (c; N=3/3) | 1.246 (c; N=3/3) |
| perlbench makerand (not in the geomean) | — | — | 1.205 (N=3/3) | 1.213 (N=3/3) | 1.109 (b; N=2/3) | 1.119 (b; N=1/3) | 1.098 (b; N=5/3) | 1.101 (b; N=3/3) | 1.103 (c; N=3/3) | 1.156 (c; N=3/3) |
| lbm | 0.985 | 1.062 | 1.058 (N=3/3) | 1.057 (N=3/3) | 1.040 (b; N=1/3) | 1.039 (b; N=1/3) | 1.036 (b; N=3/3) | 1.035 (b; N=3/3) | 1.031 (c; N=3/3) | 1.031 (c; N=3/3) |
| nab | 1.053 | 1.131 | 1.158 (N=3/3) | 1.152 (N=3/3) | 1.146 (b; N=1/3) | 1.142 (b; N=1/3) | 1.142 (b; N=3/3) | 1.136 (b; N=3/3) | 1.036 (c; N=3/3) | 1.035 (c; N=3/3) |
| xz | 1.058 | 1.141 | 1.063 (N=3/3) | 1.062 (N=3/3) | 1.038 (b; N=1/3) | 1.036 (b; N=1/3) | 1.035 (b; N=3/3) | 1.034 (b; N=3/3) | 1.029 (c; N=3/3) | 1.029 (c; N=3/3) |
| mcf | 1.219 | 1.325 | 1.372 (N=3/3) | 1.300 (N=3/3) | 1.348 (b; N=1/3) | 1.276 (b; N=1/3) | 1.343 (b; N=3/3) | 1.271 (b; N=3/3) | 1.289 (c; N=3/3) | 1.271 (c; N=3/3) |
| x264 | 0.928 | 1.0089 | 1.045 (N=3/1) | 1.042 (N=3/1) | — | 1.021 (a; N=1/1) | 1.009 (a; N=3/3) | 1.005 (a; N=3/3) | 0.999 (c; N=3/3) | 0.999 (c; N=3/3) |
| **geomean, 8 paper stages** | 1.0864 | 1.1814 | **1.1933** | **1.1753** | incomplete: missing x264 | **1.1550** | **1.1595** | **1.1419** | **1.1261** | **1.1213** |

The 8 paper stages are gcc train01, imagick, perlbench full test, lbm, nab, xz, mcf and x264 (perlbench makerand is shown, never averaged). A geomean is printed only when all 8 cells of its column are present.
Variants inside each complete geomean: gap seals S/P: (a) on perlbench full test, x264; (b) on gcc train01, imagick, lbm, nab, xz, mcf | nb seals F/P: (a) on x264; (b) on gcc train01, imagick, perlbench full test, lbm, nab, xz, mcf | nb seals S/P: (a) on perlbench full test, x264; (b) on gcc train01, imagick, lbm, nab, xz, mcf | VC4K-C F/P: (c) on gcc train01, imagick, perlbench full test, lbm, nab, xz, mcf, x264 | VC4K-C S/P: (c) on gcc train01, imagick, perlbench full test, lbm, nab, xz, mcf, x264.

Paper columns: capstone/docs/ref/fpga-silicon-measurements-for-paper.md @origin/dev 51cf4a1bfdbe (origin/dev tip a077dd5692d4 on 2026-12-04): P1 measured = the 'paper P1 Full / Plain' column of the first-readings table ('Line B against Plain, first readings'); P1 tick-free = the paper's ticks-removed estimate as given by the lead (doc cross-check: gcc 1.3146 in the gcctrain entry; lbm 1.0624, nab 1.1314, xz 1.1411, mcf 1.3248 in the tickshare table; imagick, perlbench and x264 not found verbatim in the doc).

## Detail: gap seals (Full 8cce17865, +Spatial 56a2b305f; Plain = the campaign's Plain means (no Plain gap seal))

| stage | arm | variant | N | mean, s | min–max, s | / Plain | Plain mean, s (N) |
|---|---|---|---|---|---|---|---|
| gcc train01 | Full | a | 1 | 1,887.02 | 1,887.02–1,887.02 | 1.3646 | 1,382.87 (3) |
| gcc train01 | Full | b | 1 | 1,877.34 | 1,877.34–1,877.34 | 1.3576 | 1,382.87 (3) |
| gcc train01 | +Spatial | b | 1 | 1,836.36 | 1,836.36–1,836.36 | 1.3279 | 1,382.87 (3) |
| imagick | Full | a | 2 | 11.205 | 11.200–11.210 | 1.1522 | 9.725 (4) |
| imagick | Full | b | 2 | 11.165 | 11.160–11.170 | 1.1481 | 9.725 (4) |
| imagick | +Spatial | b | 1 | 11.120 | 11.120–11.120 | 1.1434 | 9.725 (4) |
| perlbench full test | Full | a | 1 | 13,466.88 | 13,466.88–13,466.88 | 1.3484 | 9,987.33 (3) |
| perlbench full test | Full | b | 1 | 13,301.91 | 13,301.91–13,301.91 | 1.3319 | 9,987.33 (3) |
| perlbench full test | +Spatial | a | 1 | 13,020.94 | 13,020.94–13,020.94 | 1.3037 | 9,987.33 (3) |
| perlbench makerand | Full | a | 2 | 263.77 | 263.71–263.83 | 1.1447 | 230.43 (3) |
| perlbench makerand | Full | b | 2 | 255.47 | 255.28–255.66 | 1.1087 | 230.43 (3) |
| perlbench makerand | +Spatial | b | 1 | 257.77 | 257.77–257.77 | 1.1186 | 230.43 (3) |
| lbm | Full | a | 1 | 998.19 | 998.19–998.19 | 1.0397 | 960.09 (3) |
| lbm | Full | b | 1 | 998.34 | 998.34–998.34 | 1.0398 | 960.09 (3) |
| lbm | +Spatial | b | 1 | 997.39 | 997.39–997.39 | 1.0389 | 960.09 (3) |
| nab | Full | a | 1 | 720.02 | 720.02–720.02 | 1.1459 | 628.35 (3) |
| nab | Full | b | 1 | 720.23 | 720.23–720.23 | 1.1462 | 628.35 (3) |
| nab | +Spatial | b | 1 | 717.27 | 717.27–717.27 | 1.1415 | 628.35 (3) |
| xz | Full | a | 1 | 4,594.49 | 4,594.49–4,594.49 | 1.0406 | 4,415.44 (3) |
| xz | Full | b | 1 | 4,584.15 | 4,584.15–4,584.15 | 1.0382 | 4,415.44 (3) |
| xz | +Spatial | b | 1 | 4,575.34 | 4,575.34–4,575.34 | 1.0362 | 4,415.44 (3) |
| mcf | Full | a | 1 | 6,261.89 | 6,261.89–6,261.89 | 1.3491 | 4,641.52 (3) |
| mcf | Full | b | 1 | 6,257.22 | 6,257.22–6,257.22 | 1.3481 | 4,641.52 (3) |
| mcf | +Spatial | b | 1 | 5,921.51 | 5,921.51–5,921.51 | 1.2758 | 4,641.52 (3) |
| x264 | +Spatial | a | 1 | 32,025.25 | 32,025.25–32,025.25 | 1.0208 | 31,371.50 (1) |

## Detail: nb seals (Full nb-full 8b8bb0ae8, +Spatial nb-spatial 282cbfa6b, Plain nb-plain 02aef4d75; Plain = nb-plain captures only)

| stage | arm | variant | N | mean, s | min–max, s | / Plain | Plain mean, s (N) |
|---|---|---|---|---|---|---|---|
| gcc train01 | Full | b | 3 | 1,784.51 | 1,783.98–1,784.81 | 1.3256 | 1,346.21 (3) |
| gcc train01 | +Spatial | b | 3 | 1,743.78 | 1,743.34–1,744.40 | 1.2953 | 1,346.21 (3) |
| gcc train01 | Plain | - | 3 | 1,346.21 | 1,345.97–1,346.51 | — | 1,346.21 (3) |
| imagick | Full | b | 3 | 10.923 | 10.920–10.930 | 1.1406 | 9.577 (3) |
| imagick | +Spatial | b | 3 | 10.867 | 10.860–10.870 | 1.1347 | 9.577 (3) |
| imagick | Plain | - | 3 | 9.577 | 9.570–9.580 | — | 9.577 (3) |
| perlbench full test | Full | a | 2 | 12,004.83 | 12,003.75–12,005.90 | 1.3128 | 9,144.76 (3) |
| perlbench full test | Full | b | 3 | 11,901.20 | 11,894.25–11,911.26 | 1.3014 | 9,144.76 (3) |
| perlbench full test | +Spatial | a | 3 | 11,575.11 | 11,568.77–11,580.69 | 1.2658 | 9,144.76 (3) |
| perlbench full test | Plain | - | 3 | 9,144.76 | 9,139.56–9,149.02 | — | 9,144.76 (3) |
| perlbench makerand | Full | b | 5 | 245.99 | 244.64–248.08 | 1.0980 | 224.02 (3) |
| perlbench makerand | +Spatial | b | 3 | 246.61 | 246.56–246.66 | 1.1008 | 224.02 (3) |
| perlbench makerand | Plain | - | 3 | 224.02 | 223.92–224.09 | — | 224.02 (3) |
| lbm | Full | b | 3 | 987.28 | 987.13–987.55 | 1.0361 | 952.85 (3) |
| lbm | +Spatial | b | 3 | 986.24 | 986.08–986.39 | 1.0350 | 952.85 (3) |
| lbm | Plain | - | 3 | 952.85 | 952.76–952.90 | — | 952.85 (3) |
| nab | Full | b | 3 | 712.94 | 712.71–713.37 | 1.1422 | 624.19 (3) |
| nab | +Spatial | b | 3 | 709.34 | 709.14–709.68 | 1.1364 | 624.19 (3) |
| nab | Plain | - | 3 | 624.19 | 624.08–624.25 | — | 624.19 (3) |
| xz | Full | b | 3 | 4,531.55 | 4,529.40–4,533.68 | 1.0350 | 4,378.33 (3) |
| xz | +Spatial | b | 3 | 4,525.49 | 4,524.58–4,526.37 | 1.0336 | 4,378.33 (3) |
| xz | Plain | - | 3 | 4,378.33 | 4,378.21–4,378.53 | — | 4,378.33 (3) |
| mcf | Full | b | 3 | 6,180.01 | 6,177.43–6,183.78 | 1.3429 | 4,601.92 (3) |
| mcf | +Spatial | b | 3 | 5,849.19 | 5,847.74–5,851.65 | 1.2710 | 4,601.92 (3) |
| mcf | Plain | - | 3 | 4,601.92 | 4,601.60–4,602.11 | — | 4,601.92 (3) |
| x264 | Full | a | 3 | 30,788.99 | 30,778.08–30,805.30 | 1.0092 | 30,506.89 (3) |
| x264 | +Spatial | a | 3 | 30,666.05 | 30,652.73–30,681.66 | 1.0052 | 30,506.89 (3) |
| x264 | Plain | - | 3 | 30,506.89 | 30,503.98–30,510.68 | — | 30,506.89 (3) |

## Detail: VC4K-C (Full vc4k e4040462f, +Spatial nb-spatial 282cbfa6b (lp64d parity natives), Plain nb-plain 02aef4d75; all timer (c))

| stage | arm | variant | N | mean, s | min–max, s | / Plain | Plain mean, s (N) |
|---|---|---|---|---|---|---|---|
| gcc train01 | Full | c | 4 | 1,711.61 | 1,711.19–1,711.84 | 1.2836 | 1,333.43 (3) |
| gcc train01 | +Spatial | c | 3 | 1,695.37 | 1,695.16–1,695.62 | 1.2714 | 1,333.43 (3) |
| gcc train01 | Plain | - | 3 | 1,333.43 | 1,332.77–1,334.09 | — | 1,333.43 (3) |
| imagick | Full | c | 3 | 10.723 | 10.710–10.730 | 1.1308 | 9.483 (3) |
| imagick | +Spatial | c | 3 | 10.723 | 10.720–10.730 | 1.1308 | 9.483 (3) |
| imagick | Plain | - | 3 | 9.483 | 9.480–9.490 | — | 9.483 (3) |
| perlbench full test | Full | c | 3 | 11,393.36 | 11,388.48–11,398.47 | 1.2590 | 9,049.65 (3) |
| perlbench full test | +Spatial | c | 3 | 11,280.17 | 11,276.13–11,282.89 | 1.2465 | 9,049.65 (3) |
| perlbench full test | Plain | - | 3 | 9,049.65 | 9,047.35–9,053.24 | — | 9,049.65 (3) |
| perlbench makerand | Full | c | 3 | 245.50 | 245.45–245.55 | 1.1034 | 222.49 (3) |
| perlbench makerand | +Spatial | c | 3 | 257.29 | 257.22–257.35 | 1.1564 | 222.49 (3) |
| perlbench makerand | Plain | - | 3 | 222.49 | 222.36–222.58 | — | 222.49 (3) |
| lbm | Full | c | 3 | 974.36 | 974.19–974.52 | 1.0306 | 945.45 (3) |
| lbm | +Spatial | c | 3 | 974.32 | 974.15–974.55 | 1.0305 | 945.45 (3) |
| lbm | Plain | - | 3 | 945.45 | 945.42–945.49 | — | 945.45 (3) |
| nab | Full | c | 3 | 642.32 | 642.12–642.43 | 1.0356 | 620.23 (3) |
| nab | +Spatial | c | 3 | 642.22 | 642.04–642.54 | 1.0354 | 620.23 (3) |
| nab | Plain | - | 3 | 620.23 | 620.18–620.33 | — | 620.23 (3) |
| xz | Full | c | 3 | 4,474.91 | 4,473.68–4,475.99 | 1.0294 | 4,347.12 (3) |
| xz | +Spatial | c | 3 | 4,473.34 | 4,471.56–4,474.48 | 1.0290 | 4,347.12 (3) |
| xz | Plain | - | 3 | 4,347.12 | 4,346.47–4,347.63 | — | 4,347.12 (3) |
| mcf | Full | c | 3 | 5,879.33 | 5,876.72–5,881.44 | 1.2892 | 4,560.43 (3) |
| mcf | +Spatial | c | 3 | 5,795.63 | 5,794.36–5,797.67 | 1.2709 | 4,560.43 (3) |
| mcf | Plain | - | 3 | 4,560.43 | 4,560.04–4,560.94 | — | 4,560.43 (3) |
| x264 | Full | c | 3 | 30,243.64 | 30,234.90–30,249.94 | 0.9991 | 30,270.06 (3) |
| x264 | +Spatial | c | 3 | 30,240.50 | 30,225.62–30,249.51 | 0.9990 | 30,270.06 (3) |
| x264 | Plain | - | 3 | 30,270.06 | 30,266.75–30,273.49 | — | 30,270.06 (3) |

## Campaign reference means (copied, never recomputed)

| stage | Full, s (N) | +Spatial, s (N) | Plain, s (N) | F/P | S/P |
|---|---|---|---|---|---|
| gcc train01 | 1,926.82 (3) | 1,884.17 (3) | 1,382.87 (3) | 1.3933 | 1.3625 |
| imagick | 11.213 (3) | 11.197 (3) | 9.725 (4) | 1.1530 | 1.1514 |
| perlbench full test | 13,689.40 (3) | 13,230.42 (3) | 9,987.33 (3) | 1.3707 | 1.3247 |
| perlbench makerand | 277.61 (3) | 279.42 (3) | 230.43 (3) | 1.2047 | 1.2126 |
| lbm | 1,015.57 (3) | 1,014.72 (3) | 960.09 (3) | 1.0578 | 1.0569 |
| nab | 727.43 (3) | 723.90 (3) | 628.35 (3) | 1.1577 | 1.1521 |
| xz | 4,694.83 (3) | 4,690.18 (3) | 4,415.44 (3) | 1.0633 | 1.0622 |
| mcf | 6,367.27 (3) | 6,035.25 (3) | 4,641.52 (3) | 1.3718 | 1.3003 |
| x264 | 32,792.56 (3) | 32,675.18 (3) | 31,371.50 (1) | 1.0453 | 1.0416 |

Sources, per mean:

- Full gcc train01 1,926.82 (N=3): rs/b5b2-gcctrain-2026-12-01/RESULTS.md @1284d93e7bd1, Readings table, CF (Full) row (board 3)
- Full imagick 11.213 (N=3): rs/b5b2-campaign-2026-11-26/RESULTS.md @0ac50cee3b49, Phase A, CF mean (board 1); the same value is the CF column of rs/b5b2-plain-campaign-2026-11-28/RESULTS.md @5faf2c9c36b8 P2 table
- Full perlbench full test 13,689.40 (N=3): the nested lane's perl full test (nested-workloads 9f6d4b4fb6cc tests/perl-fulltest/results-board.txt) as quoted by capstone/docs/ref/fpga-silicon-measurements-for-paper.md @origin/dev 51cf4a1bfdbe ('Update 2026-12-03' under the first-readings table) and rs/b5b2-gapbatch-2026-12-03/PREREG.md Amendment 5 (boards 1, 1, 2); time = makerand + test.pl (both commands)
- Full perlbench makerand 277.61 (N=3): rs/b5b2-campaign-2026-11-26/RESULTS.md @0ac50cee3b49, Phase A, CF mean (board 1); = the CF column of the plain-campaign P2 table @5faf2c9c36b8. NOT gapbatch RESULTS' 277.297 (the campaign's Phase C board-2 mean, which gapbatch RESULTS labels board 1)
- Full lbm 1,015.57 (N=3): rs/b5b2-campaign-2026-11-26/RESULTS.md @0ac50cee3b49, Phase B table, 'CF mean, boards 2-3'; = plain-campaign P2 CF column
- Full nab 727.43 (N=3): as lbm
- Full xz 4,694.83 (N=3): as lbm
- Full mcf 6,367.27 (N=3): as lbm
- Full x264 32,792.56 (N=3): x264w (WORD_SIZE-patched), origin/dev capstone/tests/rtl-smoke/b5b2-x264w-2026-12-01/RESULTS.md @38fbe5f5424a, Full row (boards 3, 2, 1); measurements doc @51cf4a1bfdbe x264w entry
- +Spatial gcc train01 1,884.17 (N=3): rs/b5b2-gcctrain-2026-12-01/RESULTS.md @1284d93e7bd1, Readings table, CS (+Spatial) row (board 3)
- +Spatial imagick 11.197 (N=3): rs/b5b2-campaign-2026-11-26/RESULTS.md @0ac50cee3b49, Phase A, CS mean (board 1)
- +Spatial perlbench full test 13,230.42 (N=3): nested-workloads 9f6d4b4fb6cc tests/perl-fulltest/results-board.txt via the measurements doc @origin/dev 51cf4a1bfdbe; rs/b5b2-gapbatch-2026-12-03/PREREG.md P7-2; time = makerand + test.pl
- +Spatial perlbench makerand 279.42 (N=3): rs/b5b2-campaign-2026-11-26/RESULTS.md @0ac50cee3b49, Phase A, CS mean 279.420 (board 1)
- +Spatial lbm 1,014.72 (N=3): rs/b5b2-campaign-2026-11-26/RESULTS.md @0ac50cee3b49, Phase B (+Spatial, board 1)
- +Spatial nab 723.90 (N=3): as lbm
- +Spatial xz 4,690.18 (N=3): as lbm
- +Spatial mcf 6,035.25 (N=3): as lbm
- +Spatial x264 32,675.18 (N=3): x264w, origin/dev capstone/tests/rtl-smoke/b5b2-x264w-2026-12-01/RESULTS.md @38fbe5f5424a, +Spatial row (boards 3, 1, 3)
- Plain gcc train01 1,382.87 (N=3): rs/b5b2-gcctrain-2026-12-01/RESULTS.md @1284d93e7bd1, Readings table, Plain row (board 3)
- Plain imagick 9.725 (N=4): rs/b5b2-plain-campaign-2026-11-28/RESULTS.md @5faf2c9c36b8, P2 table, Plain mean (board 2)
- Plain perlbench full test 9,987.33 (N=3): nested-workloads 9f6d4b4fb6cc tests/perl-fulltest/results-board.txt via the measurements doc @origin/dev 51cf4a1bfdbe; rs/b5b2-tickshare2-2026-12-03/PREREG.md; time = makerand + test.pl
- Plain perlbench makerand 230.43 (N=3): rs/b5b2-plain-campaign-2026-11-28/RESULTS.md @5faf2c9c36b8, P2 table, Plain mean (board 2)
- Plain lbm 960.09 (N=3): rs/b5b2-plain-campaign-2026-11-28/RESULTS.md @5faf2c9c36b8, P2 table, Plain mean (board 2)
- Plain nab 628.35 (N=3): as lbm
- Plain xz 4,415.44 (N=3): as lbm
- Plain mcf 4,641.52 (N=3): as lbm
- Plain x264 31,371.50 (N=1): rs/b5b2-plain-campaign-2026-11-28/RESULTS.md @5faf2c9c36b8, session plm-b2 boot 11 (run phase); the denominator of the x264w RESULTS @38fbe5f5424a and the measurements doc ('Plain's x264 is N = 1'). Its v2 grade reads MISS on the malformed Capstone X264_REF; its stream is Plain's valid eddbb331. (The plain campaign's N = 3 x264b mean is 31,375.59, not used here.)

## Anomalies (ERROR: the run exits 1 while any is listed)

- none

## Notes

- reference +Spatial gcc_train01: constituents re-sum to 1884.1633, the copied mean is 1884.17: acknowledged in references.json (the RESULTS table prints 1,884.17, while its own three runs 1,883.63, 1,884.83, 1,884.03 average 1,884.163 (1,884.16); copied as printed, ratio effect < 0.00001)

## Excluded blocks and boots (with the reason) and pending boots

| session | boot | stage | reason |
|---|---|---|---|
| nfP2-b1-20261204T1112 | 03-G-LSHOFFL-K | * | image not in the table allowlist (not a table stage image) |
| nfP2-b1-20261204T1112 | 04-G-CRVCBN-K | * | image not in the table allowlist (not a table stage image) |
| nfP2-b1-20261204T1112 | 05-G-CRVCAGP-K | * | image not in the table allowlist (not a table stage image) |
| nfP2-b1-20261204T1112 | 06-CF-ft-dcj | * | image not in the table allowlist (not a table stage image) |
| nsP2-b2-20261204T1112 | 02-CS-ft-dcj | * | image not in the table allowlist (not a table stage image) |
| b3-PT-20261210T1646 | 02-CF-SC-LPF-gtrfix | * | image not in the table allowlist (not a table stage image) |
| b3-PT-20261210T1646 | 03-CF-SC-LPF-gtrpool | * | image not in the table allowlist (not a table stage image) |
| b3-PT-20261210T1646 | 04-CF-SC-LPF-ftsv | * | image not in the table allowlist (not a table stage image) |

## Appendix A: every time used from a session capture

| track | session | arm | seal | boot | variant | stage | time, s | runs | uart sha16 | accepted as |
|---|---|---|---|---|---|---|---|---|---|---|
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 01-CF-B5TL1-g4mk | a | perlbench makerand | 263.83 | 1 | `cbc7b4b0051b4f1a` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 02-CF-AGP-g4mk | b | perlbench makerand | 255.66 | 1 | `810b0aca10c4e39f` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 03-CF-B5TL1-g2i | a | imagick | 11.200 | 1 | `3db9af345e760c25` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 04-CF-AGP-g2i | b | imagick | 11.160 | 1 | `98d1cd793ccba37e` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 05-CF-B5TL1-g4mk | a | perlbench makerand | 263.71 | 1 | `67b05f94d352a8fb` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 06-CF-AGP-g4mk | b | perlbench makerand | 255.28 | 1 | `6204ea7bf33527a1` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 07-CF-B5TL1-g2i | a | imagick | 11.210 | 1 | `ea0dc85595e63fc0` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 08-CF-AGP-g2i | b | imagick | 11.170 | 1 | `49d0af093ae4bb1b` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 09-CF-B5TL1-g1b | a | lbm | 998.19 | 1 | `3afa5687cde9215c` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 09-CF-B5TL1-g1b | a | nab | 720.02 | 1 | `3afa5687cde9215c` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 09-CF-B5TL1-g1b | a | xz | 4,594.49 | 12 | `3afa5687cde9215c` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 09-CF-B5TL1-g1b | a | mcf | 6,261.89 | 1 | `3afa5687cde9215c` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 10-CF-AGP-g1b | b | lbm | 998.34 | 1 | `23871434cdef2bae` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 10-CF-AGP-g1b | b | nab | 720.23 | 1 | `23871434cdef2bae` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 10-CF-AGP-g1b | b | xz | 4,584.15 | 12 | `23871434cdef2bae` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 10-CF-AGP-g1b | b | mcf | 6,257.22 | 1 | `23871434cdef2bae` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 11-CF-gtr | a | gcc train01 | 1,887.02 | 1 | `1706a697b0004cde` | PASS |
| gap | gbF-b1-20261203T1628 | Full | 8cce17865 | 12-CF-AGP-gtr | b | gcc train01 | 1,877.34 | 1 | `9bd698f4b56d238d` | PASS |
| gap | gbF2-b3-20261204T0422 | Full | 8cce17865 | 01-CF-ft | a | perlbench full test | 13,466.88 | 2 | `ecf4dffc36dc4a2c` | MISS + specdiff 1/2 + gbF2-b3-20261204T0422-01-CF-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| gap | gbF2-b3-20261204T0422 | Full | 8cce17865 | 02-CF-AGP-ft | b | perlbench full test | 13,301.91 | 2 | `085e2aa17ff83172` | MISS + specdiff 1/2 + gbF2-b3-20261204T0422-02-CF-AGP-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| gap | gbS2-b2-20261203T1712 | +Spatial | 56a2b305f | 01-CS-AGP-g4mk | b | perlbench makerand | 257.77 | 1 | `8f5a5c75eb52a480` | PASS |
| gap | gbS2-b2-20261203T1712 | +Spatial | 56a2b305f | 02-CS-AGP-g2i | b | imagick | 11.120 | 1 | `8dd0b91f2c86aff0` | PASS |
| gap | gbS2-b2-20261203T1712 | +Spatial | 56a2b305f | 03-CS-AGP-gtr | b | gcc train01 | 1,836.36 | 1 | `053f2d455e78f967` | PASS |
| gap | gbS2-b2-20261203T1712 | +Spatial | 56a2b305f | 04-CS-AGP-g1b | b | lbm | 997.39 | 1 | `1a050fc7deef5edc` | PASS |
| gap | gbS2-b2-20261203T1712 | +Spatial | 56a2b305f | 04-CS-AGP-g1b | b | nab | 717.27 | 1 | `1a050fc7deef5edc` | PASS |
| gap | gbS2-b2-20261203T1712 | +Spatial | 56a2b305f | 04-CS-AGP-g1b | b | xz | 4,575.34 | 12 | `1a050fc7deef5edc` | PASS |
| gap | gbS2-b2-20261203T1712 | +Spatial | 56a2b305f | 04-CS-AGP-g1b | b | mcf | 5,921.51 | 1 | `1a050fc7deef5edc` | PASS |
| gap | gbS2-b2-20261203T1712 | +Spatial | 56a2b305f | 05-CS-B5TL1-x264w | a | x264 | 32,025.25 | 1 | `c1b8e79dc3577d97` | PASS |
| gap | gbS3-b1-20261204T0653 | +Spatial | 56a2b305f | 01-CS-ft | a | perlbench full test | 13,020.94 | 2 | `4b7be5b22a0bdadd` | MISS + specdiff 1/2 + gbS3-b1-20261204T0653-01-CS-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| nb | nbpP1-b1-20261204T0906 | Plain | 02aef4d75 | 01-PLM-g4mk | - | perlbench makerand | 224.06 | 1 | `df98454a801c6b3a` | PASS |
| nb | nbpP1-b1-20261204T0906 | Plain | 02aef4d75 | 02-PLM-g2i | - | imagick | 9.580 | 1 | `8e22a77202e3c87b` | PASS |
| nb | nbpP1-b1-20261204T0906 | Plain | 02aef4d75 | 03-PLM-gtr | - | gcc train01 | 1,345.97 | 1 | `0e3aa0a74496de56` | PASS |
| nb | nbpP1-b1-20261204T0906 | Plain | 02aef4d75 | 04-PLM-g1b | - | lbm | 952.76 | 1 | `3023009c9860aae4` | PASS |
| nb | nbpP1-b1-20261204T0906 | Plain | 02aef4d75 | 04-PLM-g1b | - | nab | 624.25 | 1 | `3023009c9860aae4` | PASS |
| nb | nbpP1-b1-20261204T0906 | Plain | 02aef4d75 | 04-PLM-g1b | - | xz | 4,378.21 | 12 | `3023009c9860aae4` | PASS |
| nb | nbpP1-b1-20261204T0906 | Plain | 02aef4d75 | 04-PLM-g1b | - | mcf | 4,602.11 | 1 | `3023009c9860aae4` | PASS |
| nb | nbpP1-b1-20261204T0906 | Plain | 02aef4d75 | 05-PLM-ft | - | perlbench full test | 9,145.69 | 2 | `603ea10c3e7975b3` | PASS |
| nb | nbpP1-b1-20261204T0906 | Plain | 02aef4d75 | 06-PLM-g4mk | - | perlbench makerand | 224.09 | 1 | `8270f6db664f6f8b` | PASS |
| nb | nbpP1-b1-20261204T0906 | Plain | 02aef4d75 | 07-PLM-g2i | - | imagick | 9.580 | 1 | `39c123219a32ea67` | PASS |
| nb | nbpP1-b1-20261204T0906 | Plain | 02aef4d75 | 08-PLM-gtr | - | gcc train01 | 1,346.15 | 1 | `4f5324505e29bdce` | PASS |
| nb | nfP1-b3-20261204T1112 | Full | 8b8bb0ae8 | 01-CF-AGP-g4mk | b | perlbench makerand | 245.21 | 1 | `41d6e15660a2bd66` | PASS |
| nb | nfP1-b3-20261204T1112 | Full | 8b8bb0ae8 | 02-CF-AGP-g2i | b | imagick | 10.930 | 1 | `4f0429ffb54efaa5` | PASS |
| nb | nfP1-b3-20261204T1112 | Full | 8b8bb0ae8 | 03-CF-AGP-gtr | b | gcc train01 | 1,784.81 | 1 | `4779ab1642e777cf` | PASS |
| nb | nfP1-b3-20261204T1112 | Full | 8b8bb0ae8 | 04-CF-AGP-g1b | b | lbm | 987.17 | 1 | `3a5d2116397c39c5` | PASS |
| nb | nfP1-b3-20261204T1112 | Full | 8b8bb0ae8 | 04-CF-AGP-g1b | b | nab | 712.74 | 1 | `3a5d2116397c39c5` | PASS |
| nb | nfP1-b3-20261204T1112 | Full | 8b8bb0ae8 | 04-CF-AGP-g1b | b | xz | 4,529.40 | 12 | `3a5d2116397c39c5` | PASS |
| nb | nfP1-b3-20261204T1112 | Full | 8b8bb0ae8 | 04-CF-AGP-g1b | b | mcf | 6,177.43 | 1 | `3a5d2116397c39c5` | PASS |
| nb | nfP1-b3-20261204T1112 | Full | 8b8bb0ae8 | 05-CF-AGP-ft | b | perlbench full test | 11,911.26 | 2 | `309bf3119e302f18` | MISS + specdiff 1/2 + nfP1-b3-20261204T1112-05-CF-AGP-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| nb | nfP1-b3-20261204T1112 | Full | 8b8bb0ae8 | 06-CF-AGP-g4mk | b | perlbench makerand | 245.84 | 1 | `8d6e24679a18d943` | PASS |
| nb | nfP1-b3-20261204T1112 | Full | 8b8bb0ae8 | 07-CF-AGP-g2i | b | imagick | 10.920 | 1 | `9cebe83f40d11de1` | PASS |
| nb | nfP1-b3-20261204T1112 | Full | 8b8bb0ae8 | 08-CF-AGP-gtr | b | gcc train01 | 1,783.98 | 1 | `ce795761486f4919` | PASS |
| nb | nfP2-b1-20261204T1112 | Full | 8b8bb0ae8 | 01-CF-ft | a | perlbench full test | 12,005.90 | 2 | `ec670b5e6ebd2663` | MISS + specdiff 1/2 + nfP2-b1-20261204T1112-01-CF-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| nb | nfP2-b1-20261204T1112 | Full | 8b8bb0ae8 | 02-CF-B5TL1-x264w | a | x264 | 30,783.60 | 1 | `784bd752d79f7356` | PASS |
| nb | nfP3-b1-20261204T2014 | Full | 8b8bb0ae8 | 01-CF-AGP-g1b | b | lbm | 987.13 | 1 | `831492f144068fdd` | PASS |
| nb | nfP3-b1-20261204T2014 | Full | 8b8bb0ae8 | 01-CF-AGP-g1b | b | nab | 713.37 | 1 | `831492f144068fdd` | PASS |
| nb | nfP3-b1-20261204T2014 | Full | 8b8bb0ae8 | 01-CF-AGP-g1b | b | xz | 4,533.68 | 12 | `831492f144068fdd` | PASS |
| nb | nfP3-b1-20261204T2014 | Full | 8b8bb0ae8 | 01-CF-AGP-g1b | b | mcf | 6,183.78 | 1 | `831492f144068fdd` | PASS |
| nb | nfP3-b1-20261204T2014 | Full | 8b8bb0ae8 | 02-CF-AGP-ft | b | perlbench full test | 11,898.10 | 2 | `c6a957159be47ae3` | MISS + specdiff 1/2 + nfP3-b1-20261204T2014-02-CF-AGP-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| nb | nfP4-b1-20261205T1635 | Full | 8b8bb0ae8 | 01-CF-B5TL1-x264w | a | x264 | 30,805.30 | 1 | `fc51cb998d455ac3` | PASS |
| nb | nfP5-b3-20261206T0210 | Full | 8b8bb0ae8 | 01-CF-ft | a | perlbench full test | 12,003.75 | 2 | `98a550e4838b6a36` | MISS + specdiff 1/2 + nfP5-b3-20261206T0210-01-CF-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| nb | nfP6-b1-20261206T0226 | Full | 8b8bb0ae8 | 01-CF-AGP-g4mk | b | perlbench makerand | 248.08 | 1 | `7a7fd335def9fc25` | PASS |
| nb | nfP6-b1-20261206T0226 | Full | 8b8bb0ae8 | 02-CF-AGP-g2i | b | imagick | 10.920 | 1 | `fbd940df8fa47b76` | PASS |
| nb | nfP6-b1-20261206T0226 | Full | 8b8bb0ae8 | 03-CF-AGP-gtr | b | gcc train01 | 1,784.75 | 1 | `bd41ecd897001cd5` | PASS |
| nb | nfP6-b1-20261206T0226 | Full | 8b8bb0ae8 | 04-CF-AGP-g1b | b | lbm | 987.55 | 1 | `cd8b1f9846ed70bb` | PASS |
| nb | nfP6-b1-20261206T0226 | Full | 8b8bb0ae8 | 04-CF-AGP-g1b | b | nab | 712.71 | 1 | `cd8b1f9846ed70bb` | PASS |
| nb | nfP6-b1-20261206T0226 | Full | 8b8bb0ae8 | 04-CF-AGP-g1b | b | xz | 4,531.57 | 12 | `cd8b1f9846ed70bb` | PASS |
| nb | nfP6-b1-20261206T0226 | Full | 8b8bb0ae8 | 04-CF-AGP-g1b | b | mcf | 6,178.82 | 1 | `cd8b1f9846ed70bb` | PASS |
| nb | nfP6-b1-20261206T0226 | Full | 8b8bb0ae8 | 05-CF-AGP-ft | b | perlbench full test | 11,894.25 | 2 | `b98a844f4cbcbc4d` | MISS + specdiff 1/2 + nfP6-b1-20261206T0226-05-CF-AGP-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| nb | nfP7-b1-20261206T1217 | Full | 8b8bb0ae8 | 01-CF-AGP-g4mk | b | perlbench makerand | 244.64 | 1 | `c079c86cbb7349fe` | PASS |
| nb | nfP7-b1-20261206T1217 | Full | 8b8bb0ae8 | 02-CF-AGP-g4mk | b | perlbench makerand | 246.16 | 1 | `160d4ca0398b1c93` | PASS |
| nb | nfP7-b1-20261206T1217 | Full | 8b8bb0ae8 | 03-CF-B5TL1-x264w | a | x264 | 30,778.08 | 1 | `8eb96c23eb98ac94` | PASS |
| nb | npP2-b3-20261204T1112 | Plain | 02aef4d75 | 01-PLM-x264b | - | x264 | 30,510.68 | 1 | `419fd12ddf433160` | PASS |
| nb | npP3-b3-20261204T2014 | Plain | 02aef4d75 | 01-PLM-g1b | - | lbm | 952.90 | 1 | `fffbc301dbccc613` | PASS |
| nb | npP3-b3-20261204T2014 | Plain | 02aef4d75 | 01-PLM-g1b | - | nab | 624.23 | 1 | `fffbc301dbccc613` | PASS |
| nb | npP3-b3-20261204T2014 | Plain | 02aef4d75 | 01-PLM-g1b | - | xz | 4,378.53 | 12 | `fffbc301dbccc613` | PASS |
| nb | npP3-b3-20261204T2014 | Plain | 02aef4d75 | 01-PLM-g1b | - | mcf | 4,601.60 | 1 | `fffbc301dbccc613` | PASS |
| nb | npP3-b3-20261204T2014 | Plain | 02aef4d75 | 02-PLM-ft | - | perlbench full test | 9,139.56 | 2 | `a827749f0b5fa764` | PASS |
| nb | npP4-b3-20261205T1635 | Plain | 02aef4d75 | 01-PLM-x264b | - | x264 | 30,503.98 | 1 | `dee8a078d344e840` | PASS |
| nb | npP6-b3-20261206T0226 | Plain | 02aef4d75 | 01-PLM-g4mk | - | perlbench makerand | 223.92 | 1 | `d8fcffdce2dfe48a` | PASS |
| nb | npP6-b3-20261206T0226 | Plain | 02aef4d75 | 02-PLM-g2i | - | imagick | 9.570 | 1 | `7938480c6b15a98a` | PASS |
| nb | npP6-b3-20261206T0226 | Plain | 02aef4d75 | 03-PLM-gtr | - | gcc train01 | 1,346.51 | 1 | `f0387fcae4c08425` | PASS |
| nb | npP6-b3-20261206T0226 | Plain | 02aef4d75 | 04-PLM-g1b | - | lbm | 952.89 | 1 | `1493c8c2f3ab42c7` | PASS |
| nb | npP6-b3-20261206T0226 | Plain | 02aef4d75 | 04-PLM-g1b | - | nab | 624.08 | 1 | `1493c8c2f3ab42c7` | PASS |
| nb | npP6-b3-20261206T0226 | Plain | 02aef4d75 | 04-PLM-g1b | - | xz | 4,378.24 | 12 | `1493c8c2f3ab42c7` | PASS |
| nb | npP6-b3-20261206T0226 | Plain | 02aef4d75 | 04-PLM-g1b | - | mcf | 4,602.04 | 1 | `1493c8c2f3ab42c7` | PASS |
| nb | npP6-b3-20261206T0226 | Plain | 02aef4d75 | 05-PLM-ft | - | perlbench full test | 9,149.02 | 2 | `cf58daf5a87306f0` | PASS |
| nb | npP7-b3-20261206T1217 | Plain | 02aef4d75 | 01-PLM-x264b | - | x264 | 30,506.02 | 1 | `b63b85c8da4c788c` | PASS |
| nb | nsP1-b2-20261204T1112 | +Spatial | 282cbfa6b | 01-CS-AGP-g4mk | b | perlbench makerand | 246.66 | 1 | `7bde45994ef177b8` | PASS |
| nb | nsP1-b2-20261204T1112 | +Spatial | 282cbfa6b | 02-CS-AGP-g2i | b | imagick | 10.860 | 1 | `25a4262142aeb8e3` | PASS |
| nb | nsP1-b2-20261204T1112 | +Spatial | 282cbfa6b | 03-CS-AGP-gtr | b | gcc train01 | 1,743.34 | 1 | `bc51a3828b896a61` | PASS |
| nb | nsP1-b2-20261204T1112 | +Spatial | 282cbfa6b | 04-CS-AGP-g1b | b | lbm | 986.24 | 1 | `f7472673d28cde7e` | PASS |
| nb | nsP1-b2-20261204T1112 | +Spatial | 282cbfa6b | 04-CS-AGP-g1b | b | nab | 709.68 | 1 | `f7472673d28cde7e` | PASS |
| nb | nsP1-b2-20261204T1112 | +Spatial | 282cbfa6b | 04-CS-AGP-g1b | b | xz | 4,525.52 | 12 | `f7472673d28cde7e` | PASS |
| nb | nsP1-b2-20261204T1112 | +Spatial | 282cbfa6b | 04-CS-AGP-g1b | b | mcf | 5,848.18 | 1 | `f7472673d28cde7e` | PASS |
| nb | nsP1-b2-20261204T1112 | +Spatial | 282cbfa6b | 05-CS-ft | a | perlbench full test | 11,568.77 | 2 | `9a927a189be26e68` | MISS + specdiff 1/2 + nsP1-b2-20261204T1112-05-CS-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| nb | nsP1-b2-20261204T1112 | +Spatial | 282cbfa6b | 06-CS-AGP-g4mk | b | perlbench makerand | 246.61 | 1 | `38cd49fe03e7967c` | PASS |
| nb | nsP1-b2-20261204T1112 | +Spatial | 282cbfa6b | 07-CS-AGP-g2i | b | imagick | 10.870 | 1 | `923c1e69a2bc29c4` | PASS |
| nb | nsP1-b2-20261204T1112 | +Spatial | 282cbfa6b | 08-CS-AGP-gtr | b | gcc train01 | 1,743.61 | 1 | `c4235fda9b613094` | PASS |
| nb | nsP2-b2-20261204T1112 | +Spatial | 282cbfa6b | 01-CS-B5TL1-x264w | a | x264 | 30,652.73 | 1 | `5eea902a09a33748` | PASS |
| nb | nsP3-b2-20261204T2014 | +Spatial | 282cbfa6b | 01-CS-AGP-g1b | b | lbm | 986.08 | 1 | `cbd5275a4e04c9b8` | PASS |
| nb | nsP3-b2-20261204T2014 | +Spatial | 282cbfa6b | 01-CS-AGP-g1b | b | nab | 709.14 | 1 | `cbd5275a4e04c9b8` | PASS |
| nb | nsP3-b2-20261204T2014 | +Spatial | 282cbfa6b | 01-CS-AGP-g1b | b | xz | 4,524.58 | 12 | `cbd5275a4e04c9b8` | PASS |
| nb | nsP3-b2-20261204T2014 | +Spatial | 282cbfa6b | 01-CS-AGP-g1b | b | mcf | 5,847.74 | 1 | `cbd5275a4e04c9b8` | PASS |
| nb | nsP3-b2-20261204T2014 | +Spatial | 282cbfa6b | 02-CS-ft | a | perlbench full test | 11,580.69 | 2 | `a68a8ae6cdcc00b5` | MISS + specdiff 1/2 + nsP3-b2-20261204T2014-02-CS-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| nb | nsP4-b2-20261205T1635 | +Spatial | 282cbfa6b | 01-CS-B5TL1-x264w | a | x264 | 30,681.66 | 1 | `5ecdbf2ae9d3a68e` | PASS |
| nb | nsP6-b2-20261206T0226 | +Spatial | 282cbfa6b | 01-CS-AGP-g4mk | b | perlbench makerand | 246.56 | 1 | `7ab02eec7f51b7f2` | PASS |
| nb | nsP6-b2-20261206T0226 | +Spatial | 282cbfa6b | 02-CS-AGP-g2i | b | imagick | 10.870 | 1 | `467e00e8bed3024b` | PASS |
| nb | nsP6-b2-20261206T0226 | +Spatial | 282cbfa6b | 03-CS-AGP-gtr | b | gcc train01 | 1,744.40 | 1 | `4c9f6c10c56a7535` | PASS |
| nb | nsP6-b2-20261206T0226 | +Spatial | 282cbfa6b | 04-CS-AGP-g1b | b | lbm | 986.39 | 1 | `886b9571d6d70d54` | PASS |
| nb | nsP6-b2-20261206T0226 | +Spatial | 282cbfa6b | 04-CS-AGP-g1b | b | nab | 709.20 | 1 | `886b9571d6d70d54` | PASS |
| nb | nsP6-b2-20261206T0226 | +Spatial | 282cbfa6b | 04-CS-AGP-g1b | b | xz | 4,526.37 | 12 | `886b9571d6d70d54` | PASS |
| nb | nsP6-b2-20261206T0226 | +Spatial | 282cbfa6b | 04-CS-AGP-g1b | b | mcf | 5,851.65 | 1 | `886b9571d6d70d54` | PASS |
| nb | nsP6-b2-20261206T0226 | +Spatial | 282cbfa6b | 05-CS-ft | a | perlbench full test | 11,575.87 | 2 | `37d5c9103b9946f3` | MISS + specdiff 1/2 + nsP6-b2-20261206T0226-05-CS-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| nb | nsP7-b2-20261206T1217 | +Spatial | 282cbfa6b | 01-CS-B5TL1-x264w | a | x264 | 30,663.77 | 1 | `0528a5d5626aee6e` | PASS |
| vkc | b1-F1-20261210T1646 | Full | e4040462f | 01-CF-SC-LPF-g4mk | c | perlbench makerand | 245.45 | 1 | `5bb0a327ee944cd1` | PASS |
| vkc | b1-F1-20261210T1646 | Full | e4040462f | 02-CF-SC-LPF-ft | c | perlbench full test | 11,388.48 | 2 | `7ebc783764a19f7e` | MISS + specdiff 1/2 + b1-F1-20261210T1646-02-CF-SC-LPF-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| vkc | b1-F1-20261210T1646 | Full | e4040462f | 03-CF-SC-LPF-gtr | c | gcc train01 | 1,711.73 | 1 | `e9049ff25feede77` | PASS |
| vkc | b1-F1-20261210T1646 | Full | e4040462f | 04-CF-SC-LPF-g1b | c | lbm | 974.19 | 1 | `b1c5a3d71d5e1718` | PASS |
| vkc | b1-F1-20261210T1646 | Full | e4040462f | 04-CF-SC-LPF-g1b | c | nab | 642.41 | 1 | `b1c5a3d71d5e1718` | PASS |
| vkc | b1-F1-20261210T1646 | Full | e4040462f | 04-CF-SC-LPF-g1b | c | xz | 4,475.05 | 12 | `b1c5a3d71d5e1718` | PASS |
| vkc | b1-F1-20261210T1646 | Full | e4040462f | 04-CF-SC-LPF-g1b | c | mcf | 5,881.44 | 1 | `b1c5a3d71d5e1718` | PASS |
| vkc | b1-F1-20261210T1646 | Full | e4040462f | 05-CF-SC-LPF-g2i | c | imagick | 10.710 | 1 | `c284c9052fee7011` | PASS |
| vkc | b1-Fx-20261210T1646 | Full | e4040462f | 01-CF-SC-LPF-x264w | c | x264 | 30,246.09 | 1 | `b66533340589ca3f` | PASS |
| vkc | b1-P1-20261210T1646 | Plain | 02aef4d75 | 01-PLM-SC-g4mk | - | perlbench makerand | 222.58 | 1 | `9576f2d6e6b62ccd` | PASS |
| vkc | b1-P1-20261210T1646 | Plain | 02aef4d75 | 02-PLM-SC-ft | - | perlbench full test | 9,053.24 | 2 | `3e54dd12c2da9fdf` | PASS |
| vkc | b1-P1-20261210T1646 | Plain | 02aef4d75 | 03-PLM-SC-gtr | - | gcc train01 | 1,333.42 | 1 | `a249504361afe7ec` | PASS |
| vkc | b1-P1-20261210T1646 | Plain | 02aef4d75 | 04-PLM-SC-g1b | - | lbm | 945.45 | 1 | `6557ed06d97ed1c0` | PASS |
| vkc | b1-P1-20261210T1646 | Plain | 02aef4d75 | 04-PLM-SC-g1b | - | nab | 620.19 | 1 | `6557ed06d97ed1c0` | PASS |
| vkc | b1-P1-20261210T1646 | Plain | 02aef4d75 | 04-PLM-SC-g1b | - | xz | 4,347.27 | 12 | `6557ed06d97ed1c0` | PASS |
| vkc | b1-P1-20261210T1646 | Plain | 02aef4d75 | 04-PLM-SC-g1b | - | mcf | 4,560.04 | 1 | `6557ed06d97ed1c0` | PASS |
| vkc | b1-P1-20261210T1646 | Plain | 02aef4d75 | 05-PLM-SC-g2i | - | imagick | 9.480 | 1 | `ca6fa7b155e6fe1b` | PASS |
| vkc | b1-Px-20261210T1646 | Plain | 02aef4d75 | 01-PLM-SC-x264b | - | x264 | 30,273.49 | 1 | `2a6550bd55feefd2` | PASS |
| vkc | b1-S1b-20261210T1646 | +Spatial | 282cbfa6b | 01-CS-SC-LPF-g4mk | c | perlbench makerand | 257.30 | 1 | `e527c721d5048388` | PASS |
| vkc | b1-S1b-20261210T1646 | +Spatial | 282cbfa6b | 02-CS-SC-LPF-ft | c | perlbench full test | 11,276.13 | 2 | `a72dabef8987de5c` | MISS + specdiff 1/2 + b1-S1b-20261210T1646-02-CS-SC-LPF-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| vkc | b1-S1b-20261210T1646 | +Spatial | 282cbfa6b | 03-CS-SC-LPF-gtr | c | gcc train01 | 1,695.62 | 1 | `775304c4de639832` | PASS |
| vkc | b1-S1b-20261210T1646 | +Spatial | 282cbfa6b | 04-CS-SC-LPF-g1b | c | lbm | 974.15 | 1 | `085480b2cea2fc69` | PASS |
| vkc | b1-S1b-20261210T1646 | +Spatial | 282cbfa6b | 04-CS-SC-LPF-g1b | c | nab | 642.07 | 1 | `085480b2cea2fc69` | PASS |
| vkc | b1-S1b-20261210T1646 | +Spatial | 282cbfa6b | 04-CS-SC-LPF-g1b | c | xz | 4,471.56 | 12 | `085480b2cea2fc69` | PASS |
| vkc | b1-S1b-20261210T1646 | +Spatial | 282cbfa6b | 04-CS-SC-LPF-g1b | c | mcf | 5,797.67 | 1 | `085480b2cea2fc69` | PASS |
| vkc | b1-S1b-20261210T1646 | +Spatial | 282cbfa6b | 05-CS-SC-LPF-g2i | c | imagick | 10.730 | 1 | `eeb267697f7b4157` | PASS |
| vkc | b1-Sx-20261210T1646 | +Spatial | 282cbfa6b | 01-CS-SC-LPF-x264w | c | x264 | 30,225.62 | 1 | `4ab5389cbebb7d35` | PASS |
| vkc | b1-Sxc-20261210T1646 | +Spatial | 282cbfa6b | 01-CS-SC-LPF-x264w | c | x264 | 30,246.37 | 1 | `70c1aa5ce26dc371` | PASS |
| vkc | b2-F1-20261210T1646 | Full | e4040462f | 01-CF-SC-LPF-g4mk | c | perlbench makerand | 245.55 | 1 | `dbbff30ce4a8d24d` | PASS |
| vkc | b2-F1-20261210T1646 | Full | e4040462f | 02-CF-SC-LPF-ft | c | perlbench full test | 11,398.47 | 2 | `3823ecc57599216f` | MISS + specdiff 1/2 + b2-F1-20261210T1646-02-CF-SC-LPF-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| vkc | b2-F1-20261210T1646 | Full | e4040462f | 03-CF-SC-LPF-gtr | c | gcc train01 | 1,711.84 | 1 | `9420568461239ea5` | PASS |
| vkc | b2-F1-20261210T1646 | Full | e4040462f | 04-CF-SC-LPF-g1b | c | lbm | 974.52 | 1 | `4517910ab2385ff3` | PASS |
| vkc | b2-F1-20261210T1646 | Full | e4040462f | 04-CF-SC-LPF-g1b | c | nab | 642.12 | 1 | `4517910ab2385ff3` | PASS |
| vkc | b2-F1-20261210T1646 | Full | e4040462f | 04-CF-SC-LPF-g1b | c | xz | 4,475.99 | 12 | `4517910ab2385ff3` | PASS |
| vkc | b2-F1-20261210T1646 | Full | e4040462f | 04-CF-SC-LPF-g1b | c | mcf | 5,879.82 | 1 | `4517910ab2385ff3` | PASS |
| vkc | b2-F1-20261210T1646 | Full | e4040462f | 05-CF-SC-LPF-g2i | c | imagick | 10.730 | 1 | `3d38a6df3491832c` | PASS |
| vkc | b2-Fx-20261210T1646 | Full | e4040462f | 01-CF-SC-LPF-x264w | c | x264 | 30,249.94 | 1 | `163d8039c6997b43` | PASS |
| vkc | b2-P1-20261210T1646 | Plain | 02aef4d75 | 01-PLM-SC-g4mk | - | perlbench makerand | 222.53 | 1 | `b1d3866ac26eca07` | PASS |
| vkc | b2-P1-20261210T1646 | Plain | 02aef4d75 | 02-PLM-SC-ft | - | perlbench full test | 9,047.35 | 2 | `d4387e54a4fa1f78` | PASS |
| vkc | b2-P1-20261210T1646 | Plain | 02aef4d75 | 03-PLM-SC-gtr | - | gcc train01 | 1,334.09 | 1 | `1f96e73344edb1a2` | PASS |
| vkc | b2-P1-20261210T1646 | Plain | 02aef4d75 | 04-PLM-SC-g1b | - | lbm | 945.49 | 1 | `b53245ae91ae53d7` | PASS |
| vkc | b2-P1-20261210T1646 | Plain | 02aef4d75 | 04-PLM-SC-g1b | - | nab | 620.18 | 1 | `b53245ae91ae53d7` | PASS |
| vkc | b2-P1-20261210T1646 | Plain | 02aef4d75 | 04-PLM-SC-g1b | - | xz | 4,346.47 | 12 | `b53245ae91ae53d7` | PASS |
| vkc | b2-P1-20261210T1646 | Plain | 02aef4d75 | 04-PLM-SC-g1b | - | mcf | 4,560.31 | 1 | `b53245ae91ae53d7` | PASS |
| vkc | b2-P1-20261210T1646 | Plain | 02aef4d75 | 05-PLM-SC-g2i | - | imagick | 9.480 | 1 | `a8ade047392bc34a` | PASS |
| vkc | b2-Px-20261210T1646 | Plain | 02aef4d75 | 01-PLM-SC-x264b | - | x264 | 30,266.75 | 1 | `b44f4a5f487f20f0` | PASS |
| vkc | b2-S1-20261210T1646 | +Spatial | 282cbfa6b | 01-CS-SC-LPF-g4mk | c | perlbench makerand | 257.22 | 1 | `9761070ca6b1fd19` | PASS |
| vkc | b2-S1-20261210T1646 | +Spatial | 282cbfa6b | 02-CS-SC-LPF-ft | c | perlbench full test | 11,282.89 | 2 | `6c31ad9ebc9bdba7` | MISS + specdiff 1/2 + b2-S1-20261210T1646-02-CS-SC-LPF-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| vkc | b2-S1-20261210T1646 | +Spatial | 282cbfa6b | 03-CS-SC-LPF-gtr | c | gcc train01 | 1,695.16 | 1 | `e585d1754599f03c` | PASS |
| vkc | b2-S1-20261210T1646 | +Spatial | 282cbfa6b | 04-CS-SC-LPF-g1b | c | lbm | 974.26 | 1 | `49c8f8bd07ad9a94` | PASS |
| vkc | b2-S1-20261210T1646 | +Spatial | 282cbfa6b | 04-CS-SC-LPF-g1b | c | nab | 642.04 | 1 | `49c8f8bd07ad9a94` | PASS |
| vkc | b2-S1-20261210T1646 | +Spatial | 282cbfa6b | 04-CS-SC-LPF-g1b | c | xz | 4,473.99 | 12 | `49c8f8bd07ad9a94` | PASS |
| vkc | b2-S1-20261210T1646 | +Spatial | 282cbfa6b | 04-CS-SC-LPF-g1b | c | mcf | 5,794.85 | 1 | `49c8f8bd07ad9a94` | PASS |
| vkc | b2-S1-20261210T1646 | +Spatial | 282cbfa6b | 05-CS-SC-LPF-g2i | c | imagick | 10.720 | 1 | `e08fe1441920207b` | PASS |
| vkc | b2-S1c-20261210T1646 | +Spatial | 282cbfa6b | 01-CS-SC-LPF-g4mk | c | perlbench makerand | 257.35 | 1 | `9ecb0cb82a87bacc` | PASS |
| vkc | b2-S1c-20261210T1646 | +Spatial | 282cbfa6b | 02-CS-SC-LPF-ft | c | perlbench full test | 11,281.50 | 2 | `8981ebc7da3b3acf` | MISS + specdiff 1/2 + b2-S1c-20261210T1646-02-CS-SC-LPF-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| vkc | b2-S1c-20261210T1646 | +Spatial | 282cbfa6b | 03-CS-SC-LPF-gtr | c | gcc train01 | 1,695.33 | 1 | `1abeb7e4811d38f0` | PASS |
| vkc | b2-S1c-20261210T1646 | +Spatial | 282cbfa6b | 04-CS-SC-LPF-g1b | c | lbm | 974.55 | 1 | `832a99b70eda6d23` | PASS |
| vkc | b2-S1c-20261210T1646 | +Spatial | 282cbfa6b | 04-CS-SC-LPF-g1b | c | nab | 642.54 | 1 | `832a99b70eda6d23` | PASS |
| vkc | b2-S1c-20261210T1646 | +Spatial | 282cbfa6b | 04-CS-SC-LPF-g1b | c | xz | 4,474.48 | 12 | `832a99b70eda6d23` | PASS |
| vkc | b2-S1c-20261210T1646 | +Spatial | 282cbfa6b | 04-CS-SC-LPF-g1b | c | mcf | 5,794.36 | 1 | `832a99b70eda6d23` | PASS |
| vkc | b2-S1c-20261210T1646 | +Spatial | 282cbfa6b | 05-CS-SC-LPF-g2i | c | imagick | 10.720 | 1 | `c87b94d7e8c7e874` | PASS |
| vkc | b3-F1-20261210T1646 | Full | e4040462f | 01-CF-SC-LPF-g4mk | c | perlbench makerand | 245.51 | 1 | `f44880ff890ff890` | PASS |
| vkc | b3-F1-20261210T1646 | Full | e4040462f | 02-CF-SC-LPF-ft | c | perlbench full test | 11,393.12 | 2 | `63599824f7b7a2f6` | MISS + specdiff 1/2 + b3-F1-20261210T1646-02-CF-SC-LPF-ft.ft-read-gate.txt: FT-READ-GATE PASS |
| vkc | b3-F1-20261210T1646 | Full | e4040462f | 03-CF-SC-LPF-gtr | c | gcc train01 | 1,711.19 | 1 | `50eadd7fcf666fd6` | PASS |
| vkc | b3-F1-20261210T1646 | Full | e4040462f | 04-CF-SC-LPF-g1b | c | lbm | 974.37 | 1 | `8ed206add205f866` | PASS |
| vkc | b3-F1-20261210T1646 | Full | e4040462f | 04-CF-SC-LPF-g1b | c | nab | 642.43 | 1 | `8ed206add205f866` | PASS |
| vkc | b3-F1-20261210T1646 | Full | e4040462f | 04-CF-SC-LPF-g1b | c | xz | 4,473.68 | 12 | `8ed206add205f866` | PASS |
| vkc | b3-F1-20261210T1646 | Full | e4040462f | 04-CF-SC-LPF-g1b | c | mcf | 5,876.72 | 1 | `8ed206add205f866` | PASS |
| vkc | b3-F1-20261210T1646 | Full | e4040462f | 05-CF-SC-LPF-g2i | c | imagick | 10.730 | 1 | `9a4efef4d8877bd4` | PASS |
| vkc | b3-Fx-20261210T1646 | Full | e4040462f | 01-CF-SC-LPF-x264w | c | x264 | 30,234.90 | 1 | `33bd2f9ead307362` | PASS |
| vkc | b3-P1-20261210T1646 | Plain | 02aef4d75 | 01-PLM-SC-g4mk | - | perlbench makerand | 222.36 | 1 | `abf93e64ab34e264` | PASS |
| vkc | b3-P1-20261210T1646 | Plain | 02aef4d75 | 02-PLM-SC-ft | - | perlbench full test | 9,048.37 | 2 | `3be43a43feb64bc8` | PASS |
| vkc | b3-P1-20261210T1646 | Plain | 02aef4d75 | 03-PLM-SC-gtr | - | gcc train01 | 1,332.77 | 1 | `3056373437cf955a` | PASS |
| vkc | b3-P1-20261210T1646 | Plain | 02aef4d75 | 04-PLM-SC-g1b | - | lbm | 945.42 | 1 | `065b0207e09f7d5c` | PASS |
| vkc | b3-P1-20261210T1646 | Plain | 02aef4d75 | 04-PLM-SC-g1b | - | nab | 620.33 | 1 | `065b0207e09f7d5c` | PASS |
| vkc | b3-P1-20261210T1646 | Plain | 02aef4d75 | 04-PLM-SC-g1b | - | xz | 4,347.63 | 12 | `065b0207e09f7d5c` | PASS |
| vkc | b3-P1-20261210T1646 | Plain | 02aef4d75 | 04-PLM-SC-g1b | - | mcf | 4,560.94 | 1 | `065b0207e09f7d5c` | PASS |
| vkc | b3-P1-20261210T1646 | Plain | 02aef4d75 | 05-PLM-SC-g2i | - | imagick | 9.490 | 1 | `47340ae8486163ca` | PASS |
| vkc | b3-PT-20261210T1646 | Full | e4040462f | 01-CF-SC-LPF-gtr | c | gcc train01 | 1,711.67 | 1 | `3d1b2602278d0432` | PASS |
| vkc | b3-Px-20261210T1646 | Plain | 02aef4d75 | 01-PLM-SC-x264b | - | x264 | 30,269.94 | 1 | `153feba2e1d7a691` | PASS |
| vkc | b3-Sxb-20261210T1646 | +Spatial | 282cbfa6b | 01-CS-SC-LPF-x264w | c | x264 | 30,249.51 | 1 | `5ef64f63c77a59af` | PASS |

uart path of each row: `$CAPSTONE_HDD/b5b2linux/<session>-<boot>/uart.txt`.

## Appendix B: the captures behind each campaign reference mean

Each constituent's block is re-summed only to check the copied mean (an ERROR above if they disagree); its grade verdict is shown as recorded (the Plain x264b MISS and the Capstone full-test MISS are the lanes' accepted readings).

| arm | stage | copied mean, s | constituent capture | its time, s | grade verdict | uart sha16 | cited prefix |
|---|---|---|---|---|---|---|---|
| Full | gcc train01 | 1,926.82 | gtr-b3-20261201T0344-01-GTR-CF | 1,925.34 | PASS | `985cee986484d3a8` | 985cee98 ok |
| Full | gcc train01 | 1,926.82 | gtr-b3-20261201T0344-02-GTR-CF | 1,927.62 | PASS | `4ad3b1475132f900` | 4ad3b147 ok |
| Full | gcc train01 | 1,926.82 | gtr-b3-20261201T0344-03-GTR-CF | 1,927.51 | PASS | `512ac7c19a8ef6cc` | 512ac7c1 ok |
| Full | imagick | 11.213 | camp8r2-b1-20261126T2156-02-CF-B5TL1-g2i | 11.210 | PASS | `a56810e4ee8410cb` | — |
| Full | imagick | 11.213 | camp8r2-b1-20261126T2156-05-CF-B5TL1-g2i | 11.210 | PASS | `e8c3fdee7bb3ac53` | — |
| Full | imagick | 11.213 | camp8r2-b1-20261126T2156-17-CF-B5TL1-g2i | 11.220 | PASS | `3286b34159fb354e` | — |
| Full | perlbench full test | 13,689.40 | ftCF-b1-20261201T0919-01-CF-ft | 13,675.49 | MISS | `2315ae53bba4385f` | — |
| Full | perlbench full test | 13,689.40 | ftCF2-b1-20261201T1242-01-CF-ft-r2 | 13,702.18 | MISS | `77cef6676c8948c7` | — |
| Full | perlbench full test | 13,689.40 | ftCF3-b2-20261202T1553-01-CF-ft-r3 | 13,690.54 | MISS | `c576ce792131bb4d` | — |
| Full | perlbench makerand | 277.61 | camp8r2-b1-20261126T2156-04-CF-B5TL1-g4mk | 276.91 | PASS | `ea5b8bd838cff783` | — |
| Full | perlbench makerand | 277.61 | camp8r2-b1-20261126T2156-07-CF-B5TL1-g4mk | 279.17 | PASS | `abdfcf202c240181` | — |
| Full | perlbench makerand | 277.61 | camp8r2-b1-20261126T2156-19-CF-B5TL1-g4mk | 276.75 | PASS | `1719fd4bcd354834` | — |
| Full | lbm | 1,015.57 | camp2cb1-b2-20261126T1809-14-CF-B5TL1-g1b | 1,015.37 | PASS | `1bd1249d163abc3b` | — |
| Full | lbm | 1,015.57 | camp8-b3-20261126T2207-02-CF-B5TL1-g1b | 1,015.56 | PASS | `077a32af616ead3a` | 077a32af ok |
| Full | lbm | 1,015.57 | camp8-b3-20261126T2207-04-CF-B5TL1-g1b | 1,015.78 | PASS | `30ac0fd8ad2d4e85` | 30ac0fd8 ok |
| Full | nab | 727.43 | camp2cb1-b2-20261126T1809-14-CF-B5TL1-g1b | 727.40 | PASS | `1bd1249d163abc3b` | — |
| Full | nab | 727.43 | camp8-b3-20261126T2207-02-CF-B5TL1-g1b | 727.44 | PASS | `077a32af616ead3a` | — |
| Full | nab | 727.43 | camp8-b3-20261126T2207-04-CF-B5TL1-g1b | 727.44 | PASS | `30ac0fd8ad2d4e85` | — |
| Full | xz | 4,694.83 | camp2cb1-b2-20261126T1809-14-CF-B5TL1-g1b | 4,694.02 | PASS | `1bd1249d163abc3b` | — |
| Full | xz | 4,694.83 | camp8-b3-20261126T2207-02-CF-B5TL1-g1b | 4,695.80 | PASS | `077a32af616ead3a` | — |
| Full | xz | 4,694.83 | camp8-b3-20261126T2207-04-CF-B5TL1-g1b | 4,694.66 | PASS | `30ac0fd8ad2d4e85` | — |
| Full | mcf | 6,367.27 | camp2cb1-b2-20261126T1809-14-CF-B5TL1-g1b | 6,367.95 | PASS | `1bd1249d163abc3b` | — |
| Full | mcf | 6,367.27 | camp8-b3-20261126T2207-02-CF-B5TL1-g1b | 6,366.06 | PASS | `077a32af616ead3a` | — |
| Full | mcf | 6,367.27 | camp8-b3-20261126T2207-04-CF-B5TL1-g1b | 6,367.81 | PASS | `30ac0fd8ad2d4e85` | — |
| Full | x264 | 32,792.56 | xwCF1-b3-20261201T1211-01-CF-x264w-r1 | 32,790.69 | PASS | `dd4e42d4c39a6413` | — |
| Full | x264 | 32,792.56 | xwCF2-b2-20261201T1613-01-CF-x264w-r2 | 32,782.93 | PASS | `23c9a5cc38ed4e07` | — |
| Full | x264 | 32,792.56 | xwCF3-b1-20261201T1613-01-CF-x264w-r3 | 32,804.05 | PASS | `fb655c9f0a2bc3a8` | — |
| +Spatial | gcc train01 | 1,884.17 | gtr-b3-20261201T0344-04-GTR-CS | 1,883.63 | PASS | `0f89e205e22833a3` | 0f89e205 ok |
| +Spatial | gcc train01 | 1,884.17 | gtr-b3-20261201T0344-05-GTR-CS | 1,884.83 | PASS | `3ef1cc5953fe6691` | 3ef1cc59 ok |
| +Spatial | gcc train01 | 1,884.17 | gtr-b3-20261201T0344-06-GTR-CS | 1,884.03 | PASS | `9712a2e2848d75f1` | 9712a2e2 ok |
| +Spatial | imagick | 11.197 | camp2-b1-20261126T1544-02-CS-B5TL1-g2i | 11.210 | PASS | `549a8f32acb890d1` | — |
| +Spatial | imagick | 11.197 | camp8r2-b1-20261126T2156-10-CS-B5TL1-g2i | 11.180 | PASS | `4b131c69dd581843` | — |
| +Spatial | imagick | 11.197 | camp8r2-b1-20261126T2156-13-CS-B5TL1-g2i | 11.200 | PASS | `f1d8b00d7da6b7e4` | — |
| +Spatial | perlbench full test | 13,230.42 | ftCS-b3-20261201T0919-01-CS-ft | 13,230.72 | MISS | `265571382ccccba9` | — |
| +Spatial | perlbench full test | 13,230.42 | ftCS2-b3-20261201T1211-01-CS-ft-r2 | 13,227.71 | MISS | `754ce425c219d87b` | — |
| +Spatial | perlbench full test | 13,230.42 | ftCS3-b2-20261202T2354-01-CS-ft-r3 | 13,232.82 | MISS | `08cfc1f8dde07d95` | — |
| +Spatial | perlbench makerand | 279.42 | camp2-b1-20261126T1544-04-CS-B5TL1-g4mk | 279.57 | PASS | `c11e782889d4f640` | — |
| +Spatial | perlbench makerand | 279.42 | camp8r2-b1-20261126T2156-12-CS-B5TL1-g4mk | 279.95 | PASS | `d163ea597e409392` | — |
| +Spatial | perlbench makerand | 279.42 | camp8r2-b1-20261126T2156-15-CS-B5TL1-g4mk | 278.74 | PASS | `77811690c4a924d8` | — |
| +Spatial | lbm | 1,014.72 | camp8r2-b1-20261126T2156-21-CS-B5TL1-g1b | 1,014.74 | PASS | `d2bf5f0a6748334f` | d2bf5f0a ok |
| +Spatial | lbm | 1,014.72 | camp8r2-b1-20261126T2156-23-CS-B5TL1-g1b | 1,014.66 | PASS | `ed4d527d203569a3` | ed4d527d ok |
| +Spatial | lbm | 1,014.72 | camp8r2-b1-20261126T2156-25-CS-B5TL1-g1b | 1,014.76 | PASS | `cc7d21785c1b5f34` | cc7d2178 ok |
| +Spatial | nab | 723.90 | camp8r2-b1-20261126T2156-21-CS-B5TL1-g1b | 723.93 | PASS | `d2bf5f0a6748334f` | — |
| +Spatial | nab | 723.90 | camp8r2-b1-20261126T2156-23-CS-B5TL1-g1b | 723.88 | PASS | `ed4d527d203569a3` | — |
| +Spatial | nab | 723.90 | camp8r2-b1-20261126T2156-25-CS-B5TL1-g1b | 723.89 | PASS | `cc7d21785c1b5f34` | — |
| +Spatial | xz | 4,690.18 | camp8r2-b1-20261126T2156-21-CS-B5TL1-g1b | 4,690.35 | PASS | `d2bf5f0a6748334f` | — |
| +Spatial | xz | 4,690.18 | camp8r2-b1-20261126T2156-23-CS-B5TL1-g1b | 4,691.05 | PASS | `ed4d527d203569a3` | — |
| +Spatial | xz | 4,690.18 | camp8r2-b1-20261126T2156-25-CS-B5TL1-g1b | 4,689.13 | PASS | `cc7d21785c1b5f34` | — |
| +Spatial | mcf | 6,035.25 | camp8r2-b1-20261126T2156-21-CS-B5TL1-g1b | 6,033.17 | PASS | `d2bf5f0a6748334f` | — |
| +Spatial | mcf | 6,035.25 | camp8r2-b1-20261126T2156-23-CS-B5TL1-g1b | 6,034.72 | PASS | `ed4d527d203569a3` | — |
| +Spatial | mcf | 6,035.25 | camp8r2-b1-20261126T2156-25-CS-B5TL1-g1b | 6,037.87 | PASS | `cc7d21785c1b5f34` | — |
| +Spatial | x264 | 32,675.18 | xwCS1-b3-20261201T1211-01-CS-x264w-r1 | 32,658.41 | PASS | `8e888290eb2b50cf` | — |
| +Spatial | x264 | 32,675.18 | xwCS2-b1-20261201T1242-01-CS-x264w-r2 | 32,676.90 | PASS | `6ede0e9e52d883ff` | — |
| +Spatial | x264 | 32,675.18 | xwCS3-b3-20261201T1613-01-CS-x264w-r3 | 32,690.24 | PASS | `b542dacdb54c5f1b` | — |
| Plain | gcc train01 | 1,382.87 | gtr-b3-20261201T0344-07-GTR-PLM | 1,382.91 | PASS | `8e972ee1ebef608f` | 8e972ee1 ok |
| Plain | gcc train01 | 1,382.87 | gtr-b3-20261201T0344-08-GTR-PLM | 1,382.96 | PASS | `998f1b95c608acf9` | 998f1b95 ok |
| Plain | gcc train01 | 1,382.87 | gtr-b3-20261201T0344-09-GTR-PLM | 1,382.73 | PASS | `207376e9049b9edd` | 207376e9 ok |
| Plain | imagick | 9.725 | plm-b2-20261128T0759-02-PLM-g2i | 9.720 | PASS | `3707e509091dd97f` | 3707e509 ok |
| Plain | imagick | 9.725 | plm-b2-20261128T0759-05-PLM-g2i | 9.720 | PASS | `869347cbc5710f9c` | 869347cb ok |
| Plain | imagick | 9.725 | plm-b2-20261128T0759-08-PLM-g2i | 9.730 | PASS | `fd6f10844129e3f2` | fd6f1084 ok |
| Plain | imagick | 9.725 | plm4-b2-20261130T0704-01-PLM-g2i | 9.730 | PASS | `39d42050d63d91ef` | 39d42050 ok |
| Plain | perlbench full test | 9,987.33 | ftPLM-b2-20261201T1242-01-PLM-ft | 9,992.17 | PASS | `3dcb72e31eed41e9` | — |
| Plain | perlbench full test | 9,987.33 | ftPLM2-b2-20261201T1613-01-PLM-ft-r2 | 9,990.38 | PASS | `de0f73fda1c3721f` | — |
| Plain | perlbench full test | 9,987.33 | ftPLM3-b2-20261201T1613-01-PLM-ft-r3 | 9,979.45 | PASS | `1a8a9e1e31c509f4` | — |
| Plain | perlbench makerand | 230.43 | plm-b2-20261128T0759-03-PLM-g4mk | 230.41 | PASS | `e8d6a3c7b6f31b5a` | e8d6a3c7 ok |
| Plain | perlbench makerand | 230.43 | plm-b2-20261128T0759-06-PLM-g4mk | 230.29 | PASS | `d052121aeb5b2d19` | d052121a ok |
| Plain | perlbench makerand | 230.43 | plm-b2-20261128T0759-09-PLM-g4mk | 230.58 | PASS | `adfb24925dcb7a92` | adfb2492 ok |
| Plain | lbm | 960.09 | plm-b2-20261128T0759-10-PLM-g1b | 960.09 | PASS | `11f68e6f82661adc` | 11f68e6f ok |
| Plain | lbm | 960.09 | plm-b2-20261128T0759-12-PLM-g1b | 959.97 | PASS | `edf52f533595c3f1` | edf52f53 ok |
| Plain | lbm | 960.09 | plm4-b2-20261130T0704-03-PLM-g1b | 960.20 | PASS | `39f08a416a8ba809` | 39f08a41 ok |
| Plain | nab | 628.35 | plm-b2-20261128T0759-10-PLM-g1b | 628.42 | PASS | `11f68e6f82661adc` | — |
| Plain | nab | 628.35 | plm-b2-20261128T0759-12-PLM-g1b | 628.26 | PASS | `edf52f533595c3f1` | — |
| Plain | nab | 628.35 | plm4-b2-20261130T0704-03-PLM-g1b | 628.38 | PASS | `39f08a416a8ba809` | — |
| Plain | xz | 4,415.44 | plm-b2-20261128T0759-10-PLM-g1b | 4,415.35 | PASS | `11f68e6f82661adc` | — |
| Plain | xz | 4,415.44 | plm-b2-20261128T0759-12-PLM-g1b | 4,414.99 | PASS | `edf52f533595c3f1` | — |
| Plain | xz | 4,415.44 | plm4-b2-20261130T0704-03-PLM-g1b | 4,415.97 | PASS | `39f08a416a8ba809` | — |
| Plain | mcf | 4,641.52 | plm-b2-20261128T0759-10-PLM-g1b | 4,641.99 | PASS | `11f68e6f82661adc` | — |
| Plain | mcf | 4,641.52 | plm-b2-20261128T0759-12-PLM-g1b | 4,640.59 | PASS | `edf52f533595c3f1` | — |
| Plain | mcf | 4,641.52 | plm4-b2-20261130T0704-03-PLM-g1b | 4,641.99 | PASS | `39f08a416a8ba809` | — |
| Plain | x264 | 31,371.50 | plm-b2-20261128T0759-11-PLM-x264b | 31,371.50 | MISS | `17b9282f3b420f29` | 17b9282f ok |

