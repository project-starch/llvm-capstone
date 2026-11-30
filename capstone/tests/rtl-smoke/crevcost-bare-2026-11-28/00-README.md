# crevcost-bare-2026-11-28

The cost of CREVOKE on Line B's final core b42c8c644, for the paper's revocation-latency rows (item 2.6 of
docs/plans/2026-11-28-line-b-completion.md). It also carries two fold-ins: CSMINT on the final seal, and R-80's fixed arm
read on b42c8c644 itself (ISSUES S-35's owed reading). Bare JTAG images; no image holds a custom-3 encoding.

**Siblings:**
- `crevoke4b-bare-2026-11-25`: the interruptible CREVOKE's correctness kit. Its `inc/` and its `sublet-life` control are
  used here byte-identical (control sha256 ecbfe9171c0dbbbf).
- `csmint-bare-2026-11-23`: CSMINT on d0afdb40f. Its images record nothing on b42c8c644 (custom-3 recorder), so
  csmint-vm, csmint-vm-nc and csmint-pmp are rebuilt here from b42c8c644's sources. csmint.S is a legacy scaffold at
  b42c8c644 and is not built.
- `b5b2-ldcfix-bare-2026-11-25`: R-80's fix kit. Its b5b2-ldcexc2 image is used unchanged, from its own images/.

**The test** is `tests/b5b2-crevcost.S` (capstone-ariane b5b2-crevcost 9c8cff3c2, byte-identical; the design is in its header):
- an M-built paged table at 0x81000000, fully written;
- a run of N + 1 records, contiguous or scattered over record pages, with consecutive records P >= 32 pages apart in
  the free list, so they miss the 16-entry record TLB;
- CREVOKE timed in mcycle with HPM 29 / 31 / 23 / 2 across the site, without and with a 100 Hz M timer.

**What silicon can and cannot show:**
- **Graded:** the answers, the ids by the free-list formula, the checksum's independence of where an execution stopped,
  and the walks and accesses per node.
- **Recorded:** the cycles, the restarts and the handler's cost. Those are the cost rows.
- The chunk path (resumed or rescanned) is read only in simulation.

`build.sh` builds the images and `images/SHA256SUMS` pins them. `PREREG.md` holds the boot order, the predictions and
the void rules. `expected-vectors.json` holds the exact vectors of the control and fold-ins. `crevcost-grade.py` grades
a session from the raw captures; `crevcost-grade-selftest.py` and its output show that it passes a good session, misses
on each perturbation, and reads NO DATA on an empty one.

## Silicon readings

**Board 3, 2026-11-30.** The board lane's session was cc-b3-20261130T0741, booking 1716, 07:41-07:53Z. b42c8c644 read
back resident before and after, with no flash. The 15 images ran in the PREREG's order, each RUN END rc=0, with no
rerun. Records: board/meas-pw 40e2fef41d9c, capstone/tests/rtl-smoke/crevcost-board-2026-11-30/. PREREG at
bed655bf6dd5, plus Amendment 1 (board 3) at ce3991a12b9c, both pushed before the boot.

**Graded here from the raw captures** (crevcost-grade.py, `grade-rtl/board3-cc-b3-20261130T0741.grade.txt`; every
capture's sha256 equals the board lane's record): **ALL PASS over 15 images.**
- The control, csmint-vm, csmint-vm-nc and csmint-pmp read EXACT.
  - So CSMINT's Sv39 faults, its non-canonical arms and its PMP probe hold on the final seal at N = 1. These are the
    vectors silicon read on d0afdb40f.
- b5b2-ldcexc2 reads EXACT, 0x18 0x1. R-80's fixed arm is now read on b42c8c644 itself.
  - The discriminating unfixed control on 28fcbb646 is still unrun (S-35).
- Every crevcost image passes its E, B and P rules:
  - cause 0, dead-o 0x19, M traps 1, and the ids as predicted;
  - scattered walks of 2.978-3.033 per node, contiguous at most 0.008;
  - record accesses of 4.078-4.082 per node;
  - all four timer arms' checksums equal their no-timer twins'.

**The cost** (recorded; per node = (cycles, less the timer handler's cycles) / (N + 1); 25 MHz):

| run | cycles | per node | time | P1 (ebc1700a) |
|---|---:|---:|---:|---:|
| contiguous 100,000 | 7,043,527 | 70.4 | 0.282 s | 32.2 per node, 129 ms |
| scattered 100,000 | 10,749,760 | 107.5 | 0.430 s | 38.5 per node, 154 ms |
| contiguous 450,000 | 31,948,492 | 71.0 | 1.278 s | 32.24 per node, 0.580 s |
| scattered 450,000 | 48,685,914 | 108.2 | 1.947 s | 38.36 per node, 0.690 s |
| (1,000, contiguous / scattered) | 26,051 / 99,976 | 26.0 / 99.9 | | |

- As on P1, the cost per node is flat from 100,000 to 450,000. At those sizes it is about 2.2x P1's contiguous figure
  and 2.8x its scattered one, inside the bands the PREREG stated (30-160 and 80-400).
- The difference is Line B's CREVOKE itself: a forward scan, then a chunked backward check and release. That is 4.08
  record accesses per node, against P1's one-pass walk.
- At 1,000 nodes the run stays in the L1D (one miss), and contiguous costs 26.0 per node, as b5b2-crevint read on
  88db40027.

**Under the 100 Hz M timer** (TICK 125,000 mtime ticks, about 250,000 cycles):

| run | restarts (replays) | timer traps at the site | ticks the run spans | handler cycles | interrupted minus uninterrupted |
|---|---:|---:|---:|---:|---:|
| contiguous 100k | 17 | 28 | 28.2 | 3,085 | +6,234 |
| scattered 100k | 29 | 29 | 43.0 | 1,986 | -5,279 |
| contiguous 450k | 77 | 148 | 127.9 | 15,049 | +18,813 |
| scattered 450k | 131 | 131 | 194.7 | 8,256 | +35,411 |

- Each CREVOKE completed with the same table as its uninterrupted twin.
- The interrupted runs cost within about 0.1 % of the uninterrupted ones. The signs scatter (s100k reads 5,279 cycles
  less), so the difference is inside run-to-run noise at this N = 1.
- Contiguous runs took about one trap per tick, the excess being the MTIP latency b5b2-crevint-mt read.
- Scattered runs took fewer traps than ticks (29 of 43, 131 of 195), and every trap there was a restart.
  - A likely mechanism, NOT tested: ticks that land in the non-interruptible forward scan wait for the first chunk
    boundary (capstone_sublet_life.sv :51, "no scan-phase stop"), and the scattered scan is longer.
  - The chunk-stop latency itself is b5b2-crevint-lat's reading: 1,130 cycles per resumed chunk on silicon.
- N = 1, one board.
