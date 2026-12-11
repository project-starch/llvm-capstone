# b5b2-vkc-2026-12-10: VC4K-C as one configuration (RESULTS, interim: N = 1 of every stage)

Runtime lane, 2026-12-11 18:15 SGT. PREREG 7dcfe322c755, Amendment 1 9747845e486f. Interim: N = 1 Plain and N = 1-2
Full of every stage; the repeats to N = 3 are running (Amendment 1's order). Every boot read so far read with outputs
PASS (the full tests through their gates) and carried the kernel's sstc timer line.

The numbers come from `table/vkc-table.py`: the Dec-7 generator (b5b2-final-table/gen-table.py) with a VC4K-C track and
sessions under $CAPSTONE_HDD/vkc/run. Its positive control: run on the Dec-7 configuration, it reproduces
table-final-2026-12-07.md exactly, geomeans 1.1595 and 1.1419 included. A stage's time is the sum of every runK line
of its block, so xz is 12 runs.

| stage | Full VC4K-C, s (N; boards) | Plain (c), s (N; board) | Full/Plain | Dec-7 | prediction |
|---|---|---|---|---|---|
| perlbench full test | 11,390.80 (2; 1, 3) | 9,048.37 (1; 3) | **1.259** | 1.301 | [1.250, 1.320] IN |
| gcc train01 | 1,711.46 (2; 1, 3) | 1,332.77 (1; 3) | **1.284** | 1.326 | [1.275, 1.295] IN |
| mcf | 5,879.08 (2; 1, 3) | 4,560.94 (1; 3) | **1.289** | 1.343 | [1.272, 1.290] IN (at the edge) |
| imagick | 10.72 (2; 1, 3) | 9.49 (1; 3) | 1.130 | 1.141 | within 1.5 % of Dec-7: IN |
| nab | 642.42 (2; 1, 3) | 620.33 (1; 3) | 1.036 | 1.142 | at or below Dec-7: IN |
| lbm | 974.28 (2; 1, 3) | 945.42 (1; 3) | 1.031 | 1.036 | IN |
| xz | 4,474.36 (2; 1, 3) | 4,347.63 (1; 3) | 1.029 | 1.035 | IN |
| x264 | 30,246.09 (1; 1) | 30,266.75 (1; 2) | 0.999 | 1.009 | within 0.5 % of 1.009: **MISSED** (−1.0 %) |
| **geomean, 8 stages** | | | **1.1260** | 1.1595 | [1.135, 1.160]: **MISSED, lower** |
| perlbench makerand (not in the geomean) | 245.48 (2) | 222.45 (2; 3, 2) | 1.104 | 1.098 | |

- **Every stage is at or below 1.30 at N = 1.** mcf is closest, at 1.289. Same-board pairs (board 3) read perlbench
  1.2591, gcc 1.2839, mcf 1.2885.
- **x264 reads 0.999**, from two boards (Full on 1, Plain on 2; Amendment 1). Against Dec-7, Full is 1.8 % faster and
  Plain (c) 0.8 % faster, which closes the 0.9 % gap. The board-constant pairs arrive with the repeats. Until then this
  cell is the least certain one.
- **nab drops from 1.142 to 1.036.** Dec-7's Full nab ran lp64 natives and Plain ran lp64d. lp64d alone reads −8.8 % on
  nab (lpd, +Spatial, b2-p1-CS).
- **Plain (c) against Dec-7's Plain (b)** reads −0.6 % to −0.9 % on every stage. The plainc readings repeat within 0.04 %
  (perlbench 9,048.3, gcc 1,333.3, mcf 4,563.6).
- **The geomean misses its band on the low side.** The band assumed nab and x264 near Dec-7.

Raw table: `table/table.md`. Regenerate: `CAPSTONE_HDD=... python3 -I table/vkc-table.py --sessions table/sessions.json
--references table/references.json --out table/table.md`.
