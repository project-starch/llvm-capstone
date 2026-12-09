# nbhpm RESULTS: where Full's cost against Plain sits, by hardware counter, on the nb seals (runtime lane, 2026-12-09)

**Sessions.** PREREG fc3bef5351c0. Sessions F-b1, S-b2 and P-b3, 20261209T0216: 12 of 12 boots READ, and every stage
grades PASS. Each seal was read back after its flash and after every boot. Each board flashed back to its fallback
(b42c8c644, 14f2ef81a, 8db8f9cda).

**Captures** (uart sha16):

| boot | F (nb-full) | S (nb-spatial) | P (nb-plain) |
|---|---|---|---|
| g4mk | 7a6ea08e465d03f6 | 5f7ec04400a69872 | c7c5cdda00d36d55 |
| g2i | 80c7b4c978765661 | 49504b49b1b32fb3 | c72c04045e816309 |
| gtr | cd3e0c311b26a53f | 9f20aaa3fea796b2 | c2d3e4bba9d9fa68 |
| g1b | b63b41bcf29e242a | ad416ddd101a728a | 8fecd5801c1e108a |

## Controls

- **C1 holds.** The idle pair reads 751.7-752.0 M cycles per 30 s (25.06 MHz) on all 12 boots. The lifetime-table
  events ev30 and ev31 read 0 at idle.
- **Representativeness holds.** Every stage's timed run lies within ±0.53 % of its nb campaign mean on the same arm.
  The largest is perlbench makerand on F, +0.53 %; all others are within ±0.14 %.
- **No event is NOT FIRING.** Each event reads non-zero on some stage of its arm.
- **The reader's positive control** (PREREG) holds: it reproduces sstc-full pass B exactly.

## Readings

The table is `compare.py` over the three sessions. Window ratios are against Plain, and "instr-share" is
ln(instret ratio) / ln(cycles ratio).

| stage | F/P cycles | F/P instret | F/P CPI | L1D per 1,000 instructions, F / S / P | F tag-phase | F walk cycles |
|---|---|---|---|---|---|---|
| perlbench (makerand) | 1.0715 | 1.0299 | 1.0405 | 5.90 / 5.94 / 5.92 | 4.98 % | 0.0048 % |
| gcc train01 | 1.3167 | 1.1275 | 1.1678 | 32.47 / 30.68 / 24.46 | 8.85 % | 0.4724 % |
| mcf | 1.3410 | 0.9997 | 1.3414 | 138.40 / 130.42 / 93.94 | 1.94 % | 0.0612 % |
| lbm | 1.0352 | 1.0176 | 1.0173 | 48.08 / 47.99 / 48.09 | 0.00 % | 0.0238 % |
| imagick | 1.0517 | 1.0272 | 1.0239 | 13.04 / 13.02 / 12.78 | 0.15 % | 0.0065 % |
| nab | 1.1405 | 1.1402 | 1.0003 | 5.27 / 4.86 / 5.10 | 0.05 % | 0.0169 % |
| xz | 1.0355 | 1.0085 | 1.0268 | 8.17 / 8.04 / 7.62 | 0.69 % | 0.0184 % |

- **The window is wider than the timed run.** It includes the input copy and the output hashing. imagick's 9.6 s run
  sits in a window of about 42 s; gcc's and mcf's windows are 98-99 % run.
- **mcf.** Instructions are equal on all three arms. Every extra cycle goes with extra L1D misses, at nearly the same
  cost per miss on both steps:
  - Plain to +Spatial: 31.28 G extra cycles over 1.044 G extra misses, 30.0 cycles each;
  - +Spatial to Full: 8.10 G over 0.241 G, 33.6 cycles each.
  - Full makes 0.184 G record accesses (ev31) against 0.241 G extra misses over +Spatial. Even if every record access
    missed, 0.057 G extra misses remain.
  - This agrees with the record-cache model of a7038b49974f: about 182.5 M record misses, of which LB 1024×8 removed
    4 %. The temporal cost is real, but a record cache does not capture it.
- **gcc.** Of the extra cycles:
  - about 40 % match the extra instructions (1.49 G at Plain's CPI);
  - about 40 % match the extra L1D misses (142.5 M at ~31 cycles);
  - about 6 % match the extra L1I misses (56 M at the ik-probe's 12.24 cycles per refill);
  - about 14 % are not attributed.
- **nab.** CPI equal; all of its cost is instructions.
- **perlbench makerand.** About 43 % instructions. The rest comes with no extra misses on either side, and the
  tag-phase share (5 %) is the candidate. That is not attributed.

## Predictions

- **P1 MISSED on gcc.** The prediction was walk cycles below 0.1 % of every Full stage; gcc reads 0.47 %. Every other
  stage reads below 0.07 %. gcc is below the 0.5 % reopen line, so the record cache is not reopened on this count.
- **P2's stated guess (a guess, no band):**
  - missed on gcc (instr-share 0.44, guessed above 0.5) and on perlbench makerand (0.43);
  - held on mcf (0.00, guessed below 0.5).
- **P3 held.** mcf L1D misses F/P per stage = 1.47 (at least 1.2 predicted); lbm 1.00 (below 1.1).
- **P4** has no band; the reading is in the table.

## Not pre-registered: the instruction census on the twin (census/)

`mixcount.c` and `mixcount2.c` are a TCG plugin counting executed instructions by encoding class inside the program's
own window:
- Full: the .dom image region;
- Plain: the static native at [0x10000, 0x800000). busybox is PIE and lies outside it.
- imagick's helper imagevalidate (identical binary) is counted apart and subtracted.
- Its controls: three Full imagick runs give identical counts, and a capture's helper shows up in the low window.

| stage | Full / Plain instructions in the program |
|---|---|
| nab | 1.1397 |
| gcc | 1.1122 |
| perlbench makerand | 1.0380 |
| lbm | 1.0121 |
| imagick | 1.0090 |
| xz | 1.0018 |
| mcf | 0.9737 |

- **gcc by function (`funcgroups.py`).** Encodings are folded: LDC with loads, STC with stores, MOVC with moves,
  CINCOFFSET[IMM] with adds. Changes as a share of Plain's count:

  | function | change |
  |---|---|
  | add/addi | +4.2 % |
  | register ALU | +3.4 % |
  | loads | +1.35 % |
  | stores | +0.56 % |
  | SHRINK and SCC | +1.24 % |
  | branches | +0.68 % |
  | address materialisation | −0.98 % |

  - MOVC equals the drop in c.mv one for one.
  - Compressed q2 f3=4 mixes c.mv and c.add, so the split between moves and adds is approximate.
