# tag-burst-bare on silicon: AS PREDICTED; tag writes are hidden even with the store path saturated, so lever 1 closes (2026-12-03)

**The boot.** Board 3, session tbB-b3-20261203T1847, on b42c8c644 with no flash. The resident name was read back
(nv-readback: `…-r80-r77_b42c8c644.bit`; the console exposes no sha256). The run started 19:02:13 (chain.log). The four
images were cold loads, checked by the board lane's runner against SHA256SUMS, and graded by grade-tag-burst.py at
0472fb5d6002.
- uart sha16: sublet-life cb7d24e833e8cf30, tag-burst-21-1 f545776605d16c83, tag-burst-21-5 ee165d377b504bf0,
  tag-expose-2 13385b10d5bb3370.
- Captures: `<mnt-hdd>/capstone/b5b2linux/tbB-b3-20261203T1847-run/NN-<image>/uart.txt`. Raw, uncommitted.

**Grade: AS PREDICTED** (rc 0). The board and runtime lanes graded it, and the rtl lane re-graded it from the raw
captures with the same grader: the result was identical.
- The control is AS PREDICTED on the b42c8c644 column, with no class-U position differing.
- Every class-E position is exact, and the class-P positions read as simulated.

| arm | U | B | F | M | drain | X | q | F − U | class |
|---|---|---|---|---|---|---|---|---|---|
| tag-burst-21-1 (bursts of 8, back to back) | 85,698 | 85,697 | 85,696 | 98,059 | 41.84 | −0.00 | 0.00 | −0.00 % | HIDDEN |
| tag-burst-21-5 (bursts of 8 at 5 instr/store) | 85,640 | 85,632 | 85,623 | 97,257 | 41.82 | −0.00 | 0.00 | −0.02 % | HIDDEN |
| tag-expose-2 (continuous; the reference) | 28,768 | 28,771 | 28,787 | 31,530 | 14.05 | 0.00 | 0.00 | +0.07 % | X 0.00 |

- **The continuous reference is store-bound:** 14.05 cycles per store for 2 instructions per store. Even so, its 2,048
  blind tag writes cost 0.00 cycles each, and B's ev28 equals its ev26 (2,048): no tag write queued.
- **The bursts:** eight back-to-back stores, each with a blind tag write, cost the core nothing at gcc's mean density.

Not graded:
- F's 13 tag writes spend 26, 16 and 117 tag-phase cycles in the three arms.
- M's ev28 is 1,901, 1,531 and 1,940 for 1,164 writes and 256 reads.
- M in tag-expose-2 counts 4,792 scoreboard-full cycles (ev14). That is its loads, which are D$ misses with tag reads.
None of this moves B against U.

**What it decides** (the rule registered in PREREG.md before the run): "tag-expose-2's X < 1: silicon hides tag writes
even at one store per two instructions; the burst arms then cannot expose them, and lever 1 closes." **Lever 1 (tag-word
write coalescing) is CLOSED. No design.**
- On silicon a blind tag write overlaps completely with the store stream, even when the store path is the bottleneck.
- gcc's ev28 (~9.4 tag-phase cycles per tag op on TAGF-gtr) is adapter occupancy, not core stall.

**The simulator is not a cost model for the tag path.** In simulation every arm here loses about 15 cycles per blind tag
write (S12_MEM_DELAY 12: 14.96-15.02 in the burst arms and at GAP 2, 14.9 at GAP 21). Silicon loses 0.00.
- The difference is the testbench memory, which delays every AXI beat and makes the adapter's serialised tag phase
  visible.
- Do not reuse the simulated per-write cost, or ev28 from simulation, to size any tag-path lever. Measure on the board
  (this kit and tag-expose-bare-2026-12-03 are the instruments).
- The same caveat is in capstone-ariane tag-expose.S's header.
