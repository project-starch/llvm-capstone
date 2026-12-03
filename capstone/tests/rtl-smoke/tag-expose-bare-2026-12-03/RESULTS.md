# tag-expose-bare on silicon: AS PREDICTED; silicon is compute-bound at gcc's mean store density (2026-12-03)

**The boot.** Board 1, gbF session gbF-b1-20261203T1628, on the gap batch's Full seal 8cce17865. The seal was resident by
readback (FLASH-GAP 17:41:35Z, read back before and after each kit's loads). The run came straight after
gap-batch-bare's AS PREDICTED. The images were three fresh cold loads, 17:44:35-17:46:44Z, graded by grade-tag-expose.py
pinned at d62e42a1cf2b. The board lane's runner checked the image hashes against SHA256SUMS before each load.
- uart sha16: sublet-life cb7d24e833e8cf30, tag-expose-21 701e2428b11d8a5f, tag-expose-64 07ec177e73159a26.
- Captures: `<mnt-hdd>/capstone/b5b2linux/gbF-b1-20261203T1628-tagx/NN-<image>/uart.txt`. Raw, uncommitted.

**Grade: AS PREDICTED** (rc 0). The board lane graded it, and the rtl lane re-graded it from the raw captures with the
same grader: the result was identical.
- The control is AS PREDICTED on the 8cce17865 column, with no class-U position differing.
- Every class-E position is exact, and the class-P positions read as simulated.

| GAP | U | B | F | M | drain (U/2,048) | X = (B − U)/2,048 | q | F − U |
|---|---|---|---|---|---|---|---|---|
| 21 | 85,582 | 85,554 | 85,601 | 92,764 | 41.79 | −0.01 | 0.00 | +0.02 % |
| 64 | 263,271 | 263,273 | 263,296 | 270,466 | 128.55 | 0.00 | 0.00 | +0.01 % |

- Counts as simulated:
  - ev26: U 0, B 2,048, F 13, M 1,164.
  - ev24: 256 in M only.
  - ev27: 0 everywhere.
  - ev6: 2,073 in every section.
  - ev14: 0 everywhere.
  - traps: 0.
- **ev28 equals ev26 in B at both GAPs (2,048), so q = 0**: each blind tag write spends exactly its one issue cycle in
  a tag phase and never queues. ρ is undefined (its denominator is 0), and the grader prints nan.

**Regime: COMPUTE-BOUND at GAP 21.** drain21 = 41.79 against drain64 × 21/64 = 42.18, which is within 1 %.
- Silicon runs the filler at about 2 cycles per instruction (128.55 / 64 = 2.01), as simulation does.
- Silicon's store and tag path keeps up with one store per 42 cycles, tag write included.
- Simulation's ~47-cycle drain per store at GAP 21 (14.9 cycles lost per blind write) is a testbench latency. It does
  not happen on silicon.

**What it decides, per the PREREG:**
- At gcc's mean store density silicon hides blind tag writes completely.
- gcc's own ev28 (~9.4 cycles per tag op, the rtl lane's split of TAGF-gtr) must therefore come from stores denser than
  one per ~42 cycles: bursts. How much of that queueing the core waits for is not measured here.
- Lever 1 becomes a burst-density question; it is not closed. The census supports bursts: 60 % of gcc's tag writes have
  a same-word write within the previous 7 stores (compiler lane 7218247c59d3).
- The next arm (the runtime lane's request) puts the same stores in bursts at the same mean density.

**Side reading, not graded.** M − U is 7,182 cycles at GAP 21 and 7,195 at GAP 64: about 28 cycles per load, for 256 D$
missing loads, each with a tag read, on marked pages. In simulation it was about 29,550 at GAP 21 (~115 per load). That
is the same testbench-latency gap.
