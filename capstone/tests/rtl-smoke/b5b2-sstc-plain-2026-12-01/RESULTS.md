# b5b2-sstc-plain-2026-12-01: RESULTS (runtime lane, 2026-12-02)

What a hardware time CSR and Sstc buy the Plain arm, on the rtl lane's experiment bitstream c2733742c. See PREREG.md
(f394ce194340) and Amendment 1 (259d699df9b4). Both were pushed before any boot.

## The session

The session was sstc-b2-20261201T1613 on board 2.
- **The flash.** FLASH-SSTC to c2733742c at 01:30:00Z; readback gave
  caplifive_rvbase-matched-ic32k-dtlb64-sstc_c2733742c.bit.
- **The readbacks.** After every boot they named the same file.
- **The end.** "SSTC SESSION END: board 2, c2733742c flashed, all 6 boots READ, b42c8c644 restored", 08:25:48Z.

| boot | config | image | uart sha256 (first 16) | grade |
|---|---|---|---|---|
| 01 | (b) | PLM-g4mk | b6b54465f478766c | PASS |
| 02 | (c) | PLMs-g4mk | bdb4e934c78ea4fb | PASS |
| 03 | (b) | PLM-g4mk | 59368f61a690d829 | PASS |
| 04 | (c) | PLMs-g4mk | 9bc9cf182cc5d416 | PASS |
| 05 | (b) | PLM-g1b | b18b82e3f984d5af | PASS on all four stages |
| 06 | (c) | PLMs-g1b | 5a8d149d3547fd89 | PASS on all four stages |

**The configuration checks held on every boot,** read on the raw capture:
- OpenSBI prints `Boot HART ISA Extensions  : time,sstc`.
- The kernel's "Timer interrupt in S-mode is available via sstc extension" is absent in every (b) boot and present in
  every (c) boot.

## Readings

- **Time.** A stage's time is the sum of its `@@SPEC-END up1 − up0`.
- **(a).** The Plain campaign's final means (dev adf5bf683a86, rvbase 8db8f9cda, N = 3).
- **perlbench.** The value is makerand. Its (b) and (c) values are means of two runs: (b) 228.75 and 228.71 s, (c)
  227.90 and 228.02 s.

| stage | (a), s | (b), s | (c), s | (b)/(a) − 1 | (c)/(a) − 1 | (c)/(b) − 1 |
|---|---|---|---|---|---|---|
| perlbench | 230.43 | 228.73 | 227.96 | −0.74 % | **−1.07 %** | −0.34 % |
| lbm | 960.09 | 953.54 | 946.30 | −0.68 % | **−1.44 %** | −0.76 % |
| nab | 628.35 | 624.54 | 620.78 | −0.61 % | **−1.20 %** | −0.60 % |
| xz | 4,415.44 | 4,384.77 | 4,353.73 | −0.69 % | **−1.40 %** | −0.71 % |
| mcf | 4,641.52 | 4,609.53 | 4,568.39 | −0.69 % | **−1.58 %** | −0.89 % |
| **geomean, the five** | | | | **−0.68 %** | **−1.34 %** | **−0.66 %** |

## The predictions, graded

- **X1 holds.** Every boot passes its grade against the Plain stage root, which means every output hash equals the
  Plain twin's.
- **X2 holds.** (c) is faster than (a) on every stage, by 1.07-1.58 %, inside 0.2-2.0 %.
- **X3 holds.** (b) lies between (a) and (c) on every stage.
- **The split, no band:** about half the gain comes from the bitstream step (a)→(b), the other half from the DTB step
  (b)→(c).

## What it means

- **Sstc with a hardware time CSR pays on Plain at about the rtl lane's bound:** −1.34 % in geomean.
  - That is roughly a third of Plain's tick share at 100 Hz (3.2-4.2 %, b5b2-tickshare).
  - The rest of a tick's cost is the kernel's tick work and cache refill, which Sstc does not touch.
- **The (a)→(b) step is a mixture.** It is no rdtime traps plus OpenSBI programming stimecmp in place of mtimecmp. It is
  not split further here.
- **This is not a campaign row.** The bitstream is an experiment. A campaign change applies to both arms, and is the
  lead's call. **It is not one yet:** on Full the kernel-side step (b)→(c) reads +3.0 % SLOWER on perlbench
  (b5b2-sstc-full Amendment 2, e318ac91320f). An interrupt-count probe for that is pre-registered (Amendment 3,
  c3c03678f061).

## Does not establish

- Anything about Full.
- gcc, imagick and x264, which were not run here.
- N beyond 2 for perlbench and 1 for the g1b stages. The (a) row is from other boots on the same board under
  campaign conditions, not interleaved.
