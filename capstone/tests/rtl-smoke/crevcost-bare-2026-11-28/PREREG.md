# crevcost-bare-2026-11-28: pre-registration (written before any board run)

*RTL lane, 2026-11-30. Item 2.6 of docs/plans/2026-11-28-line-b-completion.md: the cost of CREVOKE on Line B's final
core, for the paper's revocation-latency rows. Also folded into the same boot, as the runtime lane agreed: CSMINT on the
final seal, and R-80's fixed arm b5b2-ldcexc2 read on b42c8c644 itself (ISSUES S-35's owed reading).*

**The seal:** b42c8c644, `caplifive_ids55-…-r80-r77_b42c8c644.bit`, sha256 6a09f34d50842e01deff19296c79c5e06021730ce0da37ec01d0fd86270b190a.
It is the default for new board work (the board lane's registry, dev 90b9d164b2c5). The name is read back before and
after the session.

**The sources:**
- tests/b5b2-crevcost.S: capstone-ariane b5b2-crevcost 9c8cff3c2 (on b42c8c644), byte-identical; its header has the design.
- tests/csmint-vm.S and tests/csmint-pmp.S: b42c8c644's, unchanged.
- tests/sublet-life.S: crevoke4b-bare-2026-11-25's control, unchanged.
- inc/: crevoke4b's plain-M recorder, byte-identical.
- build.sh builds every image with riscv64-unknown-elf-gcc. images/SHA256SUMS pins them, and no image holds a custom-3
  encoding.

**Not in this kit:** csmint.S. At b42c8c644 it is a legacy scaffold (its header :37-38: the custom-3 debug family, no
CSMINT variant), so its 18 physical-pool arms have no Line B silicon form. The csmint-bare-2026-11-23 kit's own images
record nothing on b42c8c644: they ran to the cycle cap with count 0 in simulation, because their wrapper records through
the custom-3 CAPCREATE/CAPPRINT, which is illegal since B5b-2 step 9. CSMINT's ordinary mint is exercised by every image
below, whose key check requires the minted root to be {0,3}.

## The boot order (one session, board's runner run_sup_bare.py, SUP_IMG and SUP_REC_ADDR from each .rec)

Every image is expected to return. The largest runs go last.

| # | image | sha256 (16) | board_rec | SR |
|---|---|---|---|---|
| 1 | sublet-life (the known-good control) | ecbfe9171c0dbbbf | 80003200 | 35 |
| 2 | csmint-vm | 7bc7a16c589d3a7a | 8000c000 | 30 |
| 3 | csmint-vm-nc | 82ed750eb81bf4fa | 8000c000 | 30 |
| 4 | csmint-pmp | 51d9ef628e99cfde | 800071c0 | 16 |
| 5 | b5b2-ldcexc2 (from b5b2-ldcfix-bare-2026-11-25/images, unchanged) | 704f139900248efc | 8000d000 | 2 |
| 6 | crevcost-c1k | a3a6b926942bcc48 | 80007000 | 15 |
| 7 | crevcost-s1k | d665deadb8f293d4 | 80008000 | 15 |
| 8 | crevcost-c100k | cde30a06ba7ccff7 | 80007000 | 15 |
| 9 | crevcost-s100k | 3c4c04f643e90165 | 80008000 | 15 |
| 10 | crevcost-c100k-t | 72212dd74e8c5980 | 80007000 | 15 |
| 11 | crevcost-s100k-t | 7559c964c3914fea | 80008000 | 15 |
| 12 | crevcost-c450k | 965b14471205b82b | 80007000 | 15 |
| 13 | crevcost-s450k | 66b2009b89507e05 | 80008000 | 15 |
| 14 | crevcost-c450k-t | d688bc1be083885a | 80007000 | 15 |
| 15 | crevcost-s450k-t | 4d9f12343308b62e | 80008000 | 15 |

**VOID rules:**
- A boot whose control (#1) does not read its vector is VOID.
- A timer arm (#10, #11, #14, #15) with zero timer traps at the site is VOID: the timer never landed inside the CREVOKE.
- An image whose SR differs from the table is a different program and is not graded.

## The predictions, from simulation of THESE images and of the same source in-tree (b42c8c644, memory delay 12)

### #1-#5, the controls and fold-ins (exact, every position E except the control's U positions)
- **sublet-life:** crevoke4b's registered b42c8c644 vector (expected-vectors-b42c8c644.json), which its image sim here
  reproduces: 0x0 0x0 0x0 0x19 0x0 0x0 0x19 0x0 0x0 0x0 0x19 0x19 0x2 0x2 0x8000000000010000 0x6 0x300000003 0x8
  0x0 0x0 0x1000000000 0x100000000 0x1400000000 0x400000000, then positions 25-34 unwritten (U), then 0x6.
- **csmint-vm:** 0x0 0x3 0x6 0xf 0x80003000 0x5a5a5a5a5a5a5a5a 0xf 0x80004000 0x5a5a5a5a5a5a5a5a 0xd 0x40000000 0xf 0x40000000 0xf 0x80003000 0x5a5a5a5a5a5a5a5a 0xd 0x80008100 0x0 0x4 0x8 0x77 0x77 0x77 0x77 0x8000000000010000 0x5 0x0 0x3 0x6. This equals csmint-bare-2026-11-23's registered d0afdb40f vector, which silicon read exactly on d0afdb40f (board 2, booking 1457).
- **csmint-vm-nc:** 0x0 0x3 0x6 0xf 0x80003000 0x5a5a5a5a5a5a5a5a 0xf 0x80004000 0x5a5a5a5a5a5a5a5a 0xd 0x40000000 0xf 0x40000000 0xf 0x80003000 0x5a5a5a5a5a5a5a5a 0xd 0x80008100 0x0 0x4 0x8 0xd 0x800080008100 0xf 0x800080008140 0x8000000000010000 0x5 0x0 0x3 0x8. This equals that kit's d0afdb40f vector.
- **csmint-pmp:** 0x0 0x0 0x5a5a5a5a5a5a5a5a 0x7 0x80002000 0x5a5a5a5a5a5a5a5a 0x7 0x80002010 0x5a5a5a5a5a5a5a5a 0x0 0x3 0x77 0x77 0x77 0x2 0x2. This equals that kit's d0afdb40f vector (R-79's fixed row).
- **b5b2-ldcexc2:** 0x18 0x1. One cause-24 trap and no wedge: R-80's fixed arm, as read on a5c45a46d and 14f2ef81a.

### #6-#15, crevcost

The 15 positions are:
- p1 crevoke's cause; p2 its cycles;
- across the site: p3 record-table walks (HPM 29, a record-TLB miss), p4 record accesses (HPM 31), p5 R-43 replays
  (HPM 23, the restarts), p6 L1D misses;
- p7 timer traps, p8 timer traps at the site, p9 the M timer handler's own cycles;
- p10-p12 the ids of three CDERIVEs from the root after the CREVOKE;
- p13 the dead-o CDERIVE's cause, p14 the table's checksum, p15 the M trap count.

**Exact (E) on every crevcost image:**
- p1 = 0x0, p13 = 0x19, p15 = 0x1.
- Without the timer, p5 = p7 = p8 = p9 = 0x0.
- p10-p12 by the free-list formula. The released records are pushed from the run's end backward and o last, so the free
  list's head is o, then the run's first two records. This was checked against all 8 in-tree simulations at 1k and 10k.
  - contiguous N: 0x80000007, 0x80000000 | (7 + N), 0x80000000 | (6 + N).
  - scattered N: 0x80000100, 0x80000000 | f(N), 0x80000000 | f(N - 1), with f(k) = 256 + (k mod P) * 256 + (k div P)
    and P = max(32, ceil((N + 1) / 256)).

| image | p10 | p11 | p12 |
|---|---|---|---|
| c1k | 0x80000007 | 0x800003ef | 0x800003ee |
| s1k | 0x80000100 | 0x8000091f | 0x8000081f |
| c100k, c100k-t | 0x80000007 | 0x800186a7 | 0x800186a6 |
| s100k, s100k-t | 0x80000100 | 0x800128ff | 0x800127ff |
| c450k, c450k-t | 0x80000007 | 0x8006ddd7 | 0x8006ddd6 |
| s450k, s450k-t | 0x80000100 | 0x8006afff | 0x8006aeff |

- **p14 at 1k** is exact, from the image sims: c1k 0x2d9d2bfa18d767f6, s1k 0xb0960c49bc8df32f. These equal the in-tree
  values, and the in-tree timer arms read the same checksums.

**Paired (P):**
- p14 of each timer arm equals p14 of its no-timer twin on the board: c100k-t = c100k, s100k-t = s100k, c450k-t = c450k,
  s450k-t = s450k.
- No result depends on where an execution stopped, as all 4 in-tree timer arms read.

**Banded (B), per node, n = N + 1** (from the in-tree sims at 1k and 10k):
- p3:
  - contiguous at most 0.02 n (sims: 0, 51 at 10k; 17 and 91 under a timer);
  - scattered in [2.8 n, 3.2 n] (sims: 2.978 and 3.027 per node, 3.03-3.04 under a timer).
  - That is the check that "scattered" misses the record TLB on every visit. A scattered p3 under 2.8 n means the
    layout did not scatter, and the scattered rows of the cost table are then VOID.
- p4:
  - without the timer in [4.07 n, 4.09 n] (sims 4.082, 4.079);
  - with it in [4.07 n, 4.25 n] (sims 4.13-4.17 at 1k, 4.087-4.090 at 10k).
- p5 with the timer: at least 1, and at most p8.

**Recorded (R), with the expected value stated:**
- **p2, the cost.** Silicon read b5b2-crevint's 201-record run (the same unit, 88db40027) at 5,281 cycles against its
  simulated 14,320 (0.37x), about 26 cycles per node with the run resident.
  - Here the runs are far larger than the L1D, so sim's per-node cost grows from 1k to 10k: contiguous 70 to 161,
    scattered 211 to 207 cycles.
  - Expected on silicon, a band and not a grade: contiguous 100k and 450k at 30-160 cycles per node, scattered at
    80-400.
  - P1's paper figures, 32 and 39 per node, came from a one-pass, non-interruptible CREVOKE. Line B's is a forward scan
    plus a chunked backward check and release (capstone_sublet_life.sv :34-51), about 4.08 record accesses per node, so
    a different figure is the expected finding, not a defect.
- **p5, p7, p8 and p9 under the timer.** TICK is 125,000 mtime ticks, 10 ms at silicon's 12.5 MHz mtime, so about
  250,000 cycles.
  - Expected restarts (p5) are about p2 / 250,000.
  - Expected p8 is at least p5. The extra traps at the site, taken at the re-fetched CREVOKE before the handler's mtimecmp
    store lands, are the MTIP latency that b5b2-crevint-mt also read.
  - The interrupted run's cost over the uninterrupted one, p2(t) - p2, is recorded beside p9, the handler's own cycles.
    The difference is the restart overhead.
- p6 is recorded.

## How it is graded

By the rtl lane, from the raw captures. A script reads SR/SV and this file's tables, with a perturbed-vector negative
that must read a miss. The board lane's grader is welcome as a second reading.
- E positions must match exactly.
- B positions must fall in their bands.
- P pairs must be equal.
- R positions are reported, with the cost table per node: (p2 - for a timer arm, p9) / n.

## Amendment 1 (2026-11-30, before any boot): the board

The session runs on **board 3**, with b42c8c644 resident and no flash. Board 2 is busy with the Plain arm on rvbase.
- The resident name is read back before and after, as above.
- This file named no board, and my hand-off message had said board 2.
- Nothing else changes: the images, their hashes, the boot order, the predictions, the bands and the void rules stand
  as written.
