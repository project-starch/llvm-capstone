# crevcost-vc4k-2026-12-14: pre-registration (written before any board run)

*RTL lane, 2026-12-14. The runtime lane's request: re-measure the revocation cost the paper still prints from P1, on the
Optimized (Dec 11) Full seal. This kit runs the crevcost-bare-2026-11-28 images (the four uninterrupted runs, the four
timer arms, the 1k runs and the fold-ins), and L3's functional gates from crevoke-sstc-exp-2026-12-01. README.md says why
vc4k needs its own reading.*

**The seal:** capstone-ariane e4040462f (nb-full-vc4k).
- Name: `caplifive_ids55-native-tagcache-mlp-fpieee-hpmreplay-dynbypass3-dtlb64-shrinkfix-ic32k-r72-stcnoclaim-twc16k-merge-f2-hpmtag-lrscfix-tagoverlap6c-pagedtbl-r76-r75d-b5b2n-crev4b-wap-flu-r80-r77-ic64b-crvc2-nstag-vc4k_e4040462f.bit`.
- sha256 968ff1feae02b59834c2283de9ad78cbaf25bafa997f5b25a7a24f9d6416a55b, 11,443,722 B. SEAL.txt is in
  `/mnt/hdd/<user>/synth/vc4k-e4040462f-full-out`, and the record is dev's `docs/plans/2026-12-09-vc4k-seal.md`.
- **The board: board 1** (the runtime lane's grant, 2026-12-14). b42c8c644 is resident there and is the fallback.
- The runner flashes vc4k with its sha256 checked, reads the name back before the loads and after them, then flashes
  b42c8c644 back and reads it back.

## The boot order (one session, run_sup_bare.py, SUP_IMG and SUP_REC_ADDR from each .rec)

Every image is expected to return. The largest runs go last. The source column names the kit whose `images/` holds
the byte-identical image; `kit-images-ccv.py` checks each row against that kit's SHA256SUMS.

| # | image | source kit | sha256 (16) | board_rec | SR |
|---|---|---|---|---|---|
| 1 | sublet-life | crevcost-bare-2026-11-28 | ecbfe9171c0dbbbf | 80003200 | 35 |
| 2 | csmint-vm | crevcost-bare-2026-11-28 | 7bc7a16c589d3a7a | 8000c000 | 30 |
| 3 | csmint-vm-nc | crevcost-bare-2026-11-28 | 82ed750eb81bf4fa | 8000c000 | 30 |
| 4 | csmint-pmp | crevcost-bare-2026-11-28 | 51d9ef628e99cfde | 800071c0 | 16 |
| 5 | b5b2-ldcexc2 | b5b2-ldcfix-bare-2026-11-25 | 704f139900248efc | 8000d000 | 2 |
| 6 | sstc-board | crevoke-sstc-exp-2026-12-01 | b91a982d912c1458 | 80003000 | 3 |
| 7 | crevx1 | crevoke-sstc-exp-2026-12-01 | ba33d6fcb8884b82 | 80007000 | 15 |
| 8 | crevx2 | crevoke-sstc-exp-2026-12-01 | 4ee5fda99421710f | 80007000 | 15 |
| 9 | crevx3 | crevoke-sstc-exp-2026-12-01 | 5a067d55e0176e5e | 80007000 | 15 |
| 10 | crevx4 | crevoke-sstc-exp-2026-12-01 | afae103d43ad3170 | 80007000 | 15 |
| 11 | crevwin-w0 | crevoke-sstc-exp-2026-12-01 | 14c9deb2217adf23 | 80008000 | 21 |
| 12 | crevwin-w1 | crevoke-sstc-exp-2026-12-01 | cec36f7dd8f741f4 | 80008000 | 21 |
| 13 | crevwin-w2 | crevoke-sstc-exp-2026-12-01 | d77773bee984e45a | 80008000 | 21 |
| 14 | crevwin-w4 | crevoke-sstc-exp-2026-12-01 | a499d5c31dff1f6b | 80008000 | 21 |
| 15 | crevwin-w7 | crevoke-sstc-exp-2026-12-01 | 3c46481729c3b674 | 80008000 | 21 |
| 16 | crevcost-c1k | crevcost-bare-2026-11-28 | a3a6b926942bcc48 | 80007000 | 15 |
| 17 | crevcost-s1k | crevcost-bare-2026-11-28 | d665deadb8f293d4 | 80008000 | 15 |
| 18 | crevcost-c100k | crevcost-bare-2026-11-28 | cde30a06ba7ccff7 | 80007000 | 15 |
| 19 | crevcost-s100k | crevcost-bare-2026-11-28 | 3c4c04f643e90165 | 80008000 | 15 |
| 20 | crevcost-c100k-t | crevcost-bare-2026-11-28 | 72212dd74e8c5980 | 80007000 | 15 |
| 21 | crevcost-s100k-t | crevcost-bare-2026-11-28 | 7559c964c3914fea | 80008000 | 15 |
| 22 | crevcost-c450k | crevcost-bare-2026-11-28 | 965b14471205b82b | 80007000 | 15 |
| 23 | crevcost-s450k | crevcost-bare-2026-11-28 | 66b2009b89507e05 | 80008000 | 15 |
| 24 | crevcost-c450k-t | crevcost-bare-2026-11-28 | d688bc1be083885a | 80007000 | 15 |
| 25 | crevcost-s450k-t | crevcost-bare-2026-11-28 | 4d9f12343308b62e | 80008000 | 15 |

Every image's ELF in its kit's `out/` reproduces the pinned .bin by objcopy (checked here for all 25).

**VOID rules** (those of crevoke-sstc-exp-2026-12-01, without its pre-flash control and its chaining):
- A boot whose control (#1) does not read its vector is VOID.
- **A functional gate (#6-#15) that misses any exact (E) position voids every cost reading (#16-#25).** That is a result
  about the bitstream, and it goes to the runtime lane first. A window arm whose p3 is not 1 opened no window, or more
  than one: that arm is VOID, not a miss, and the cost readings stand.
- A timer arm with zero timer traps at the site is VOID.
- An image whose SR differs from the table is a different program and is not graded.
- If vc4k is not read back resident after the loads, nothing in the session is graded.

## Predictions, from simulation of THESE images on e4040462f (memory delay 12, rtl dirty=no)

The images were simulated from their kits' own ELFs on e4040462f. The trees were nbfns-wt `.sup/ccv1` (#1-#10) and
nbfnsb-wt `.sup/ccv2` (#11-#17), with `time_out` 4M, and the recorder area was read by board-vector.py. The positions
and their classes are those of crevoke-sstc-exp-2026-12-01's PREREG (dev, that kit's folder) unless stated.

**Every exact position equals the earlier seals' predictions. Only recorded positions differ.**

| # | image | vc4k image sim (SR values) | against the earlier prediction |
|---|---|---|---|
| 1 | sublet-life | 0x0 0x0 0x0 0x19 0x0 0x0 0x19 0x0 0x0 0x0 0x19 0x19 0x2 0x2 0x8000000000010000 0x6 0x300000003 0x8 0x0 0x0 0x1000000000 0x100000000 0x1400000000 0x400000000, U x10, 0x6 | = expected-vectors.json at every E position |
| 2 | csmint-vm | 0x0 0x3 0x6 0xf 0x80003000 0x5a5a5a5a5a5a5a5a 0xf 0x80004000 0x5a5a5a5a5a5a5a5a 0xd 0x40000000 0xf 0x40000000 0xf 0x80003000 0x5a5a5a5a5a5a5a5a 0xd 0x80008100 0x0 0x4 0x8 0x77 0x77 0x77 0x77 0x8000000000010000 0x5 0x0 0x3 0x6 | = crevcost-bare's (d0afdb40f's, silicon-read) |
| 3 | csmint-vm-nc | ... 0x8 0xd 0x800080008100 0xf 0x800080008140 0x8000000000010000 0x5 0x0 0x3 0x8 | = crevcost-bare's, all 30 |
| 4 | csmint-pmp | 0x0 0x0 0x5a5a5a5a5a5a5a5a 0x7 0x80002000 0x5a5a5a5a5a5a5a5a 0x7 0x80002010 0x5a5a5a5a5a5a5a5a 0x0 0x3 0x77 0x77 0x77 0x2 0x2 | = crevcost-bare's |
| 5 | b5b2-ldcexc2 | 0x18 0x1 | = R-80's fixed arm |
| 6 | sstc-board | 0x600d 0xd 0x1 | p1-p2 = eb0eed044's; p3 (R, band [0, 63]) 1 against eb0eed044's 2 |
| 7 | crevx1 | 0x1d 0xf67 0x1 0x91 0x0 0x1 0x0 0x0 0x0 0x80000094 0x80000095 0x80000096 0x0 0x535c9b2521cadb5 0x1 | E = eb0eed044's; p2 (R) 3,943 against 4,049 |
| 8 | crevx2 | 0x1d 0xf67 0x1 0x90 0x0 0x1 0x0 0x0 0x0 0x80000094 0x80000095 0x80000096 0x0 0x535c9b2521cac97 0x1 | E = eb0eed044's; p2 3,943 against 4,049 |
| 9 | crevx3 | 0x1d 0x1006 0x2 0x91 0x0 0x2 0x0 0x0 0x0 0x80000094 0x80000095 0x80000096 0x0 0x535c9b2521c8b89 0x1 | E = eb0eed044's; p2 4,102 against 4,210 |
| 10 | crevx4 | 0x1d 0x13b 0x1 0x10 0x0 0x1 0x0 0x0 0x0 0xd0 0xd1 0xd2 0x0 0x915a34c62d5ffeac 0x1 | E = eb0eed044's; p2 315 against 284 |
| 11-15 | crevwin-w0/1/2/4/7 | identical to eb0eed044's image vectors at all 21 positions | stop-dependent positions included |
| 16 | crevcost-c1k | 0x0 0x10385 0x0 0x8e5 0x0 0x2 0x0 0x0 0x0 0x80000007 0x80000008 0x80000009 0x19 0xb77fa93c5df4673f 0x1 | E = eb0eed044's; p2 66,437 against 66,378 |
| 17 | crevcost-s1k | 0x0 0x1c7b9 0x423 0x8e5 0x0 0x348 0x0 0x0 0x0 0x80000100 0x80000200 0x80000300 0x19 0x2dba475a39a09af7 0x1 | E = eb0eed044's; p2 116,665 against 116,751 |

So the grading rules for #6-#17 are crevoke-sstc-exp's, with the vc4k vectors above in `ccv-grade.py`'s tables. The
fold-ins #2-#5 are graded exactly. All four held on b42c8c644 or earlier silicon. Every one of them now also holds in
the vc4k simulation.

**#18-#25, the cost runs.** There is no vc4k simulation at 100k or 450k. Every exact position depends only on the
lifetime unit, which is file-identical to eb0eed044's, so its predictions are eb0eed044's:
- E: p1 0x0, p13 0x19, p15 0x1. Without the timer, p5 = p7 = p8 = p9 = 0.
- E: p10-p12 under list-order release. Contiguous runs read 0x80000007 0x80000008 0x80000009, and scattered runs read
  0x80000100 0x80000200 0x80000300.
- E: p14 at 100k is c100k 0xc88f880d32cb97b5 and s100k 0x1c53590c08cecfb6, from eb0eed044's image sims, which
  eb0eed044's silicon read exactly.
- **E: p14 at 450k is c450k 0xa3ad50b06e70469a and s450k 0xdc01753bbfd369ea.** These are eb0eed044's silicon readings,
  because 450k was never simulated. They are new as E positions: the eb0eed044 kit only recorded them. A miss there,
  with every other E position and P pair holding, is reported as a 450k checksum difference against eb0eed044, and
  the cost readings stand.
- P: each timer arm's p14 equals its twin's.
- B: p4 in [2.26 n, 2.28 n] without the timer and in [2.26 n, 2.35 n] with it; p3 contiguous at most 0.02 n; p3
  scattered in [0.95 n, 1.40 n]; with the timer, p5 at least 1 and at most p8. These are eb0eed044's bands, which
  its silicon met at 2.267 n, 0.004 n and 1.128-1.133 n.

**Recorded (R): p2, the cost per node, with the expected value.**
- eb0eed044 silicon read 40.8 and 41.2 cycles per node contiguous, and 47.1 and 47.6 scattered.
- The expected value is the same within ±10 %: 37-45 contiguous and 42-52 scattered.
- Basis:
  - The CREVOKE path itself is unchanged.
  - vc4k's verdict array takes the lifetime unit's record reads and writes as fill taps, and only invalidates or installs
    on them (load_store_unit.sv, rvc_ports).
  - The array's one stall is the miss probe, which commit waits for (rvc_probe_pending_o). It acts on an instruction's
    verdict lookup, so at most a constant per CREVOKE, not a per-record cost. That is a reading of the source, not a
    proof.
  - The 1k sims agree: p2 is +0.1 % (c1k) and -0.1 % (s1k) against eb0eed044's.
- A reading outside the band is reported as a difference between the seals, with its p3/p4/p6 beside it. It is not
  graded as a miss, because the functional gates decide whether the path ran.
- Also recorded: the time at 25 MHz (p2 / 25,000 ms), the restarts (p5) and the timer traps at the site (p8) under
  the 100 Hz M timer, and p6.

## How it is graded

By the rtl lane, from the raw captures, with this folder's `ccv-grade.py <session dir>`. It is crevoke-sstc-exp's
`crevx-grade.py` with three changes:
- the vc4k image-sim vectors above;
- the fold-ins graded exactly;
- p14 at 450k exact.

Exit status: 0 all pass; 1 no data; 2 any miss or VOID. `ccv-grade-selftest.py` feeds it the predicted vectors, which
must read ALL PASS, and perturbed copies, each of which must read a miss.

## Board record (2026-12-14, board 1, session ccv-b1-20261214T0530), written after the run

The session ran from this file at 6fe76e96d770, pushed before the boot. The orchestrator (orch-ccv.sh, off-repo in
`c4bkit/`) was dry-run stubbed through both branches first: ALL PASS on fixture captures, and a failed flash leading to
the flash-back.
- Booking 2378.
- vc4k was flashed and its sha256 checked; it read back resident after the flash and again after the 25 loads (rc 3
  both times).
- b42c8c644 was flashed back and read back resident at 06:01Z.
- Every image's sha16 and rec in the runner's log equal the table: 25 rows, 0 mismatches.
- One load failed to start (OpenOCD timeout at load_image, no UART byte): csmint-vm-nc. The runner reran it once, as it
  is built to, and the rerun read EXACT. The raw captures stay off the repo, in
  `/mnt/hdd/<user>/capstone/b5b2linux/ccv-b1-20261214T0530-ccv/`.

**Two grader defects, found on the first real grade and fixed before the grade below.** Both are in how the grader
counts images; no reading changed.
- It counted the runner's kept failed-start directory as a 26th image and read it NO READING. It now notes such a
  directory and does not grade it.
- The self-test case added for that exposed the converse: an image missing from the session still gave ALL PASS over
  24. The grader now requires every image of the table, and a missing one is NO READING.
- The self-test covers both (`ccv-grade-selftest.txt`).

**Grade (`board1-20261214-grade.txt`): ALL PASS over 25 images, rc 0.**
- The control is EXACT, and so are all four fold-ins. csmint-vm, csmint-vm-nc and csmint-pmp read d0afdb40f's
  silicon vectors; b5b2-ldcexc2 reads 0x18 0x1, R-80's fixed arm.
- Every functional gate reads: sstc-board 0x600d 0xd, with time - mtime = 2; crevx1-4 at every E position; crevwin
  w0/1/2/4/7 at every E position, their stop-dependent positions equal to the sim.
- Every cost image passes its E, B and P rules.
  - The ids read list-order release, and p14 is exact at 1k, 100k and 450k.
  - All four timer pairs are equal.
  - Walks are 1.128-1.133 per node scattered and 0.004 contiguous; accesses are 2.267 per node.

| run | image (sha16) | cycles | per node | ms at 25 MHz | restarts (p5) | timer traps at the site | eb0eed044 | b42c8c644 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| contiguous 100,000 | cde30a06ba7ccff7 | 4,076,325 | 40.8 | 163.1 | 0 | 0 | 40.8 | 70.4 |
| scattered 100,000 | 3c4c04f643e90165 | 4,725,957 | 47.3 | 189.0 | 0 | 0 | 47.1 | 107.5 |
| contiguous 450,000 | 965b14471205b82b | 18,480,192 | 41.1 | 739.2 | 0 | 0 | 41.2 | 71.0 |
| scattered 450,000 | 66b2009b89507e05 | 21,370,083 | 47.5 | 854.8 | 0 | 0 | 47.6 | 108.2 |
| contiguous 100,000, timer | 72212dd74e8c5980 | 4,085,326 | 40.8 | 163.4 | 16 | 31 | | |
| scattered 100,000, timer | 7559c964c3914fea | 4,730,916 | 47.3 | 189.2 | 18 | 35 | | |
| contiguous 450,000, timer | d688bc1be083885a | 18,509,319 | 41.1 | 740.4 | 73 | 145 | | |
| scattered 450,000, timer | 4d9f12343308b62e | 21,390,907 | 47.5 | 855.6 | 85 | 169 | | |

How the columns are computed:
- **Per node** is (p2, less the M handler's own cycles p9 on a timer arm) / (N + 1).
- **ms at 25 MHz** is p2 / 25,000, the whole CREVOKE including any restarts.
- A timer arm costs +0.22 %, +0.10 %, +0.16 % and +0.10 % over its uninterrupted twin, handler included. The timer is
  the 100 Hz M timer.

Against the prediction, and what this does not establish:
- **The prediction held:** 37-45 contiguous and 42-52 scattered. vc4k reads 0.997x-1.004x of eb0eed044 on all four
  runs, so the verdict array does not move CREVOKE's cost.
- **Not established:**
  - which P1 case (32 or 39 cycles per object) corresponds to which layout here; that is for the paper's owner to
    match;
  - L3's campaign status, which is the lead's ruling (README).
- N = 1, one board.
