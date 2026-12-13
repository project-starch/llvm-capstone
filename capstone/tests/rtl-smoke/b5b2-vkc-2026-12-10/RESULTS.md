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


## Update (2026-12-12 11:30 SGT): +Spatial N = 1 complete, the own-allocator ports, Plain N = 3

Same generator, same rules; Full 2-3 runs (boards 1, 3 and 2), Plain 3 runs (x264 1), +Spatial 1 run (boards 2 and 1).

| stage | +Spatial/Plain | Full/Plain | Full/+Spatial (temporal) | Baseline temporal |
|---|---|---|---|---|
| perlbench full test | 1.2468 | 1.2590 | +0.98 % | +2.8 % |
| gcc train01 | 1.2713 | 1.2836 | +0.97 % | +2.4 % |
| mcf | 1.2707 | 1.2892 | +1.45 % | +5.7 % |
| lbm | 1.0305 | 1.0305 | 0.00 % | +0.1 % |
| x264 | 0.9986 | 0.9991 | +0.05 % | +0.4 % |
| imagick | 1.1304 | 1.1304 | 0.00 % | +0.5 % |
| nab | 1.0352 | 1.0358 | +0.06 % | +0.5 % |
| xz | 1.0292 | 1.0293 | +0.01 % | +0.1 % |
| **geomean** | **1.1211** | **1.1260** | **+0.44 %** | +1.5 % |

- **Amendment 2's predictions:** every +Spatial/Plain is at or below Baseline's (IN); Full/+Spatial mcf 1.0145 in
  [1.00, 1.06], perlbench 1.0098 and gcc 1.0097 in [0.99, 1.03], the other five within ±0.5 % (all IN).
- **+Spatial runs on nb-spatial, Full on vc4k.** The rtl lane showed +Spatial never consults the verdict array and is
  cycle-identical with either array size in simulation, 195 of 195 tests (capstone-ariane e04db4922 vs 5fec728cc; dev
  71e7de7cc0aa), so Full/+Spatial is a matched-RTL temporal cost.
- **x264:** Full executes 0.95 % fewer user instructions than Plain in the run phase (twin count, dev 68dc17c5bd06),
  as Dec-7's lp64 build did; 0.999 therefore hides about 0.9 % per instruction.

**Own allocators also protected** (Amendments 3-4, board 3, session b3-PT, vc4k, N = 1 each; build record
nested-workloads 5a63b7d55178, regraded by the nested lane in a9673e70720a):

| port | stock, s | protected, s | cost | x Full/Plain (product) | direct / Plain | prediction |
|---|---|---|---|---|---|---|
| gcc pool (over the fix-only build, 1709.64 s; fix/stock 0.9988) | 1711.67 | 1802.18 | 1.0541 | 1.3530 | 1.3515 | [1.03, 1.07]; [1.32, 1.38]: IN |
| perl sv-heads (second stage of the stock boot) | 11390.42 | 11922.04 | 1.0467 | 1.3177 | 1.3174 | [1.03, 1.08]; [1.30, 1.36]: IN |

- As predicted (Amendment 3), the paper's bound "below 30 %" does not hold for the ports on this footing; it holds for
  the eight standard builds (max mcf 1.289). The paper PR (nested-allocators-paper #23) says so beside the bound.
- Caveats (nested lane): N = 1 per protected row; perl's stages are not counterbalanced; both Capstone perl stages MISS
  on leaky-magic.t, as every Capstone full test does, while Plain passes it.

## Final (2026-12-13 17:00 SGT): every arm at N = 3 on three boards; the ports at N = 3

| stage | Plain N | +Spatial N | Full N | +Spatial/Plain | Full/Plain | Full/+Spatial |
|---|---|---|---|---|---|---|
| perlbench full test | 3 | 3 | 3 | 1.2465 | 1.2590 | 1.0100 |
| gcc train01 | 3 | 3 | 4 | 1.2714 | 1.2836 | 1.0096 |
| mcf | 3 | 3 | 3 | 1.2709 | 1.2892 | 1.0144 |
| lbm | 3 | 3 | 3 | 1.0305 | 1.0306 | 1.0000 |
| x264 | 3 | 3 | 3 | 0.9990 | 0.9991 | 1.0001 |
| imagick | 3 | 3 | 3 | 1.1308 | 1.1308 | 1.0000 |
| nab | 3 | 3 | 3 | 1.0354 | 1.0356 | 1.0002 |
| xz | 3 | 3 | 3 | 1.0290 | 1.0294 | 1.0003 |
| **geomean** | | | | **1.1213** | **1.1261** | **1.0043** |

- Run-to-run spread per build and stage: at most 0.10 %, imagick (about 10 s per run) 0.19 %.
- Against the N = 1 interim: every printed percentage holds except the temporal cost on mcf, 1.5 % -> 1.4 % (+Spatial
  mcf's mean rose from 5,794.85 to 5,795.63 s).
- **Ports** (Amendments 4-6; b3-PT, b3-PT2 on board 3, b2-PT3 on board 2): gcc pool/fix 1.0541, 1.0541, 1.0539, mean
  1.0540, product with Full/Plain 1.353; perl sv-heads/stock 1.0467, 1.0470, 1.0471, mean 1.0469, product 1.318. All six
  inside Amendments 5-6's bands. Every gcc stage PASS; both perl stages MISS 1/2 (leaky-magic.t) with FT-READ-GATE PASS.
- The paper (nested-allocators-paper PR #23, 0fb6e75e) prints these through apply-paper.py.
