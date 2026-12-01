# crevoke-sstc-exp board session: pre-registration (written before any board run)

*RTL lane, 2026-12-01. The project lead's ask (a): one short bare session on the experiment bitstream. It measures the
CREVOKE levers that synthesis carried (L3, a one-pass CREVOKE in chunks of 15) and reads Sstc on silicon. The README
in this folder lists what the bitstream is and its divergences.*

**The bitstream:** capstone-ariane crevoke-sstc-exp eb0eed044. It is a NAMED experiment seal, not a campaign seal:
it runs only where a pre-registration names it, as this one does.
- Name: `caplifive_ids55-native-tagcache-mlp-fpieee-hpmreplay-dynbypass3-dtlb64-shrinkfix-ic32k-r72-stcnoclaim-twc16k-merge-f2-hpmtag-lrscfix-tagoverlap6c-pagedtbl-r76-r75d-b5b2n-crev4b-wap-flu-r80-r77-crevx-sstc_eb0eed044.bit`. The registry abbreviates it as `caplifive_…-r80-r77-crevx-sstc_eb0eed044.bit`.
- sha256 3e1a57b06efd52cda16fbd28f0e26caa57d0faddf515c17519eae3c0ac5b07ba, 11,443,722 B.
- Built and graded as in README.md's build record.
- The name is read back before and after the session.
- The known-good fallback stays b42c8c644 (sha256 6a09f34d50842e01deff19296c79c5e06021730ce0da37ec01d0fd86270b190a).
- **Chained session (the runtime lane, 2026-12-01):** runtime's b5b2-sstc-full (runtime/b5b2-linux 32babc3c6665) runs
  right after this session on the same board, with this seal still resident. This session therefore ends WITHOUT
  its flash-back, and runtime's session flashes back to b42c8c644.
  - If this session is cut short, or runtime's is not run, the board goes back to b42c8c644 at this session's end.
  - On any functional-gate E miss (VOID rules below), runtime's chained session is SKIPPED: the board goes back to
    b42c8c644 at this session's end, and the miss goes to the runtime lane first (runtime's ruling, 2026-12-01).

**The images:**
- #1 and #12-#21 are crevcost-bare-2026-11-28's own images, byte-identical, so its b42c8c644 silicon session is the
  matched control. The b42c8c644 readings are in that kit and on dev a0c33d16b2a3.
- #2-#11 are new, built by this folder's build.sh:
  - `sstc-board`. It is a FUNCTIONAL GATE too: runtime's (d), "sstc passes, and the old-seal control fails at check
    9";
  - the FUNCTIONAL GATES #3-#11. These are eb0eed044's own b5b2-crevcost.S (the corrupt-pointer arms CC_CORRUPT 1-4)
    and b5b2-crevwin.S (the window arms, CW_ARM 0/1/2/4/7), byte-identical, with testlist_b5b2.yaml's flags at
    eb0eed044.
- Why the functional gates: the synthesis gate's sublet_life row lost 729 LUT against a predicted gain. The cause is
  unexplained, and a candidate (saved-position pruning) was refuted by a cell census. That shape is what synthesis
  pruning live logic looks like, and simulation cannot see it (runtime's request, 2026-12-01). So silicon checks the
  CREVOKE path's function before any cost is read.

## The boot order (one session, run_sup_bare.py, SUP_IMG and SUP_REC_ADDR from each .rec)

Every image is expected to return.

| # | image | sha256 (16) | board_rec | SR |
|---|---|---|---|---|
| 1 | sublet-life (the known-good control) | ecbfe9171c0dbbbf | 80003200 | 35 |
| 2 | sstc-board | b91a982d912c1458 | 80003000 | 3 |
| 3 | crevx1 | ba33d6fcb8884b82 | 80007000 | 15 |
| 4 | crevx2 | 4ee5fda99421710f | 80007000 | 15 |
| 5 | crevx3 | 5a067d55e0176e5e | 80007000 | 15 |
| 6 | crevx4 | afae103d43ad3170 | 80007000 | 15 |
| 7 | crevwin-w0 | 14c9deb2217adf23 | 80008000 | 21 |
| 8 | crevwin-w1 | cec36f7dd8f741f4 | 80008000 | 21 |
| 9 | crevwin-w2 | d77773bee984e45a | 80008000 | 21 |
| 10 | crevwin-w4 | a499d5c31dff1f6b | 80008000 | 21 |
| 11 | crevwin-w7 | 3c46481729c3b674 | 80008000 | 21 |
| 12 | crevcost-c1k | a3a6b926942bcc48 | 80007000 | 15 |
| 13 | crevcost-s1k | d665deadb8f293d4 | 80008000 | 15 |
| 14 | crevcost-c100k | cde30a06ba7ccff7 | 80007000 | 15 |
| 15 | crevcost-s100k | 3c4c04f643e90165 | 80008000 | 15 |
| 16 | crevcost-c100k-t | 72212dd74e8c5980 | 80007000 | 15 |
| 17 | crevcost-s100k-t | 7559c964c3914fea | 80008000 | 15 |
| 18 | crevcost-c450k | 965b14471205b82b | 80007000 | 15 |
| 19 | crevcost-s450k | 66b2009b89507e05 | 80008000 | 15 |
| 20 | crevcost-c450k-t | d688bc1be083885a | 80007000 | 15 |
| 21 | crevcost-s450k-t | 4d9f12343308b62e | 80008000 | 15 |

**Before the flash, if b42c8c644 is resident** (the board lane reads the name): `sstc-board` once on b42c8c644 is
the silicon half of the Sstc control. Predicted: 0xbad 0x9 (it fails at check 9, as its simulation does). This is
optional and costs one image load. If it runs and does not read 0xbad 0x9, Sstc's test does not discriminate on
silicon: that counts as a functional-gate miss, like #2 missing. If it does not run, the two-sided sim control
(exkit2: b42c8c644's tokens 0xbad 0x9, eb0eed044 0x600d 0xd) stands, and the record says so.

**VOID rules:**
- A boot whose control (#1) does not read its vector is VOID.
- **A functional gate (#2-#11, and the optional pre-flash Sstc control) that misses any exact (E) position voids every
  cost reading (#12-#21)** (runtime's request: a mismatch in any of the functional checks voids the cost readings). It is a result
  about the bitstream, reported to the runtime lane before anything else. A window arm whose p3 is not 1 opened no
  window, or more than one. That arm is VOID, not a miss, and the cost readings stand.
- A timer arm with zero timer traps at the site is VOID: the timer never landed inside the CREVOKE.
- An image whose SR differs from the table is a different program and is not graded.
- If the resident name is not the experiment's, nothing in the session is graded.

## Predictions, from simulation of THESE images on eb0eed044 (memory delay 12, rtl dirty=no)

**#1 sublet-life:** crevcost-bare-2026-11-28's expected vector (expected-vectors.json), unchanged.
- E at positions 1-24 and 35; U at 25-34.
- Its image sim on eb0eed044 reads it exactly, U positions included: L3 does not move this control.

**#2 sstc-board** (eb0eed044's sstc.S, 13 checks, with the board recorder):
- E: p1 = 0x600d and p2 = 0xd. All 13 checks passed, the last being 13.
- p3 is in [0, 63] by the test's own check 13. It is time CSR minus CLINT mtime, the CSR read after the MMIO read.
  Sim reads 2. Silicon's value is recorded.
- Without Sstc, the control (b42c8c644's tokens, simulated) reads 0xbad 0x9: it fails at check 9, OpenSBI's probe.
- A silicon read of 0xbad means Sstc failed on silicon, and p2 names the check.

**#3-#6, the corrupt-pointer arms** (b5b2-crevcost.S, CC_N 200, contiguous, one corrupt next pointer):
- The positions are crevcost's (below). With no timer, the arms are deterministic.
  - E (exact, from the image sims on eb0eed044): p1 cause, p4 record accesses, p5 replays, p7-p9 timer, p10-p12 ids,
    p13 dead-o cause, p14 checksum, p15 M traps. These carry the function.
  - R (recorded beside the sim's value): p2 cycles, p3 record-table walks and p6 L1D. Walks count record-TLB misses,
    which depend on the TLB contents an earlier image leaves, not on the function. b42c8c644's s1k did read sim's
    walks exactly on silicon (2,981). Still, a walk count of 1 or 2 is not a property, and a false miss here would
    void the session and runtime's chained one.
- Sim gate on eb0eed044 (in-tree, Addendum 9 part 7):
  - crevx1-crevx3: p1 0x1d (detection), ids 0x80000094 (60 released).
  - crevx4: equals the old path's vector at p1 and p10-p15 (checksum 0x915a34c62d5ffeac).
- Image vectors (exkit4, eb0eed044 clean, time_out 4M, recorder area by board-vector.py; SR 15 each):
  - crevx1: 0x1d 0xfd1 0x1 0x91 0x0 0x1 0x0 0x0 0x0 0x80000094 0x80000095 0x80000096 0x0 0x535c9b2521cadb5 0x1
  - crevx2: 0x1d 0xfd1 0x1 0x90 0x0 0x1 0x0 0x0 0x0 0x80000094 0x80000095 0x80000096 0x0 0x535c9b2521cac97 0x1
  - crevx3: 0x1d 0x1072 0x2 0x91 0x0 0x2 0x0 0x0 0x0 0x80000094 0x80000095 0x80000096 0x0 0x535c9b2521c8b89 0x1
  - crevx4: 0x1d 0x11c 0x1 0x10 0x0 0x1 0x0 0x0 0x0 0xd0 0xd1 0xd2 0x0 0x915a34c62d5ffeac 0x1
  - Against the in-tree gate: x1-x3 equal it at p1, ids and checksums; x4 equals xbase at p1 and p10-p15.
    0xd0-0xd2 are never-released slots, generation 0, as Addendum 9 recorded.

**#7-#11, the window arms** (b5b2-crevwin.S). They are timer-driven, so where the stop falls depends on silicon timing.
- The property positions are exact (E) whatever the stop position:
  - p1 0x0, the CREVOKE's cause;
  - p3 0x1, one window;
  - p8 0x6 and p9 0x186b000006ba48, the list's count and hash after the restart;
  - p10 = p11 = 0x1, Z and Z2 unchanged;
  - p12-p15 0x19 (o, A, a_200, B dead);
  - p16-p18 each 0x19 (made and dead) or 0x18 (never made), and never 0x0 (made and live);
  - p19 = p20 = 0x0 (Z and Z2 live).
- p2 (replays) is at least 1.
- p4-p7, p16-p18's choice between 0x19 and 0x18, and p21 depend on where the stop fell. Each is recorded beside the
  image sim's value. A difference from the sim there is a different stop, not a miss.
- p3 not 1 makes that arm VOID (no window was tested).
- That p8-p15 and p19-p20 do not depend on the stop position is a sim check, not an assumption. w0/w1/w7 were rebuilt
  with a larger CW_TICK to move the stop (scratch ELFs, not board images) and run on eb0eed044, clean. wsnap reads
  word 1 of A, B and a_1 at the window's entry, which names where each stop fell.
  - **First cut VOID, CW_TICK 48 and 160 (w1, w7 at both; w0 at 160).** The stop did not move: at entry A was released
    and B and a_1 were live in all five, the default's first-chunk stop, and the vectors equal the defaults.
    - The test's re-arm grows the delay by CW_TICK until the CREVOKE issues. Any delay shorter than one chunk still
      stops at the first boundary.
    - The control did not create its condition, so it is recorded and not counted.
  - **CW_TICK 300, 700 and 1400 (w1, w7 at each; w0 at 700).** B's generation was already 1 at the window's entry in all
    seven: at least two chunks were released before the stop. In the defaults B is live at entry.
    - a_1 was live at entry in all seven, so the run had not finished.
    - Every property position equals the default's: p1 0, p3 1, p8 6, p9 0x186b000006ba48, p10 = p11 = 1,
      p12-p15 0x19, p19 = p20 = 0.
    - The stop-dependent positions read as the defaults: w1 0x0 0x1 0x1 0x0 0x0 0x0 0x0 ... p16 0x19 ... p21 7; w7 p6
      0x19, p7 0x19, p21 9; w0 as its default.
    - So the property held at a second stop position. All three ticks gave identical vectors and identical retired
      counts, so this is ONE moved position (at least the second boundary), not a sweep. A silicon stop elsewhere is
      graded by the same E positions.
- Image vectors on eb0eed044 (exkit4, as above; SR 21 each):
  - crevwin-w0: 0x0 0x1 0x1 0x0 0x0 0x0 0x0 0x6 0x186b000006ba48 0x1 0x1 0x19 0x19 0x19 0x19 0x18 0x18 0x18 0x0 0x0 0x7
  - crevwin-w1: 0x0 0x1 0x1 0x0 0x0 0x0 0x0 0x6 0x186b000006ba48 0x1 0x1 0x19 0x19 0x19 0x19 0x19 0x18 0x18 0x0 0x0 0x7
  - crevwin-w2: 0x0 0x1 0x1 0x0 0x0 0x0 0x0 0x6 0x186b000006ba48 0x1 0x1 0x19 0x19 0x19 0x19 0x18 0x19 0x18 0x0 0x0 0x7
  - crevwin-w4: 0x0 0x1 0x1 0x0 0x0 0x0 0x19 0x6 0x186b000006ba48 0x1 0x1 0x19 0x19 0x19 0x19 0x18 0x18 0x18 0x0 0x0 0x8
  - crevwin-w7: 0x0 0x1 0x1 0x0 0x0 0x19 0x19 0x6 0x186b000006ba48 0x1 0x1 0x19 0x19 0x19 0x19 0x19 0x18 0x18 0x0 0x0 0x9
  - Every E position above holds in all five.
  - The stop-dependent positions equal 891afd594's in-tree wl3 readings exactly: p6 w7 0x19; p7 w4/w7 0x19; X made
    in w1/w7; Y made in w2; W never made; p21 7 7 7 8 9.

**#12-#21, crevcost.** Positions as crevcost-bare-2026-11-28's PREREG: p1 cause, p2 cycles, p3 walks, p4 accesses,
p5 replays, p6 L1D, p7-p9 timer, p10-p12 ids, p13 dead-o cause, p14 checksum, p15 M traps.

Exact (E) on every image:
- p1 0x0, p13 0x19, p15 0x1. Without the timer, p5 = p7 = p8 = p9 = 0.
- **p10-p12 under list-order release:**
  - contiguous: 0x80000007 0x80000008 0x80000009;
  - scattered: 0x80000100 0x80000200 0x80000300, at every N (f(1) = 0x200 and f(2) = 0x300 for any P).
  - The b42c8c644 kit's ids (release from the end) are the old path's. These ids alone show the L3 path ran on
    silicon.
- p14 exact at 1k, from the image sims: c1k 0xb77fa93c5df4673f, s1k 0x2dba475a39a09af7. They differ from b42c8c644's
  (0x2d9d2bfa18d767f6 and 0xb0960c49bc8df32f) by the release order.
- p14 exact at 100k, from the image sims (exkit3, eb0eed044 clean, time_out 90M): c100k 0xc88f880d32cb97b5,
  s100k 0x1c53590c08cecfb6. The s100k value equals cand-s64's in-tree reading. At 450k p14 is not simulated: it is
  recorded, and graded only as the P pair below.

Paired (P): each timer arm's p14 equals its twin's: c100k-t = c100k, s100k-t = s100k, c450k-t = c450k, s450k-t = s450k.

Banded (B), per node, n = N + 1:
- p4 without the timer: the sims read 2.275 n at 1k, 2.267 at 10k and 2.267 at 100k (226,677 on both c100k and
  s100k). The band is [2.26 n, 2.28 n]. b42c8c644 read 4.08 n, and its sims read 4.082 / 4.079, so this counter has
  tracked sim to silicon within 0.01 n.
- p4 with the timer: at least 2.26 n and at most 2.35 n. No timer arm was simulated at 100k. The upper edge is
  extrapolated: the 10k timer arms added 0.005 n over their twins (2.053 against 2.048), and the margin is for
  silicon's ~50 restarts at 100k.
- p3 contiguous: at most 0.02 n.
- **p3 scattered: in [0.95 n, 1.40 n].** This is the lever's silicon test. b42c8c644 read 2.98-3.03 n. The sims at
  K15 read 1.058 n at 1k, 1.074 n at 10k and 1.128 n at 100k (112,795). The value grows with N, and 450k is not
  simulated, so the upper edge carries margin for it. A scattered p3 at or above 2.8 n means the one-pass path did
  not run, and is a MISS. Contiguous at 100k reads 0.004 n (399).
- p5 with the timer: at least 1, and at most p8.

Recorded (R), with the expected band:
- **p2, the cost per node.** b42c8c644 silicon read 70.4-71.0 contiguous and 107.5-108.2 scattered, at 100k and 450k.
  - Sim on eb0eed044 at 100k: c 120.3 and s 125.2 cycles per node. That is 0.686 and 0.548 of base100 (175.5 and 228.6).
    base100 is the in-tree 100k sim on b42c8c644's tokens (the levers plan, Addendum 9). These ratios match the
    in-tree K16 ratios, 0.685 and 0.548.
  - Expected value, if the sim ratio transfers to silicon: c about 48.5 (0.686 x 70.4-71.0), s about 59.1
    (0.548 x 107.5-108.2). This is recorded, not graded.
  - Sim memory delay is not silicon memory (sim read 175.5 where silicon read 70.7), so whether the ratio transfers
    is itself the reading. A silicon ratio outside 0.5x-1.5x of the sim's is reported as the ratio not
    transferring, not as a defect, and the functional gates decide whether the path ran.
- p6, p7-p9 are recorded as in the b42c8c644 kit.

## How it is graded

By the rtl lane, from the raw captures, with this folder's `crevx-grade.py <session dir>`. It encodes the tables
above: the control from crevcost-bare-2026-11-28's expected-vectors.json, the functional gates and the crevcost E, B
and P rules.
- Its first verdict line says whether the functional gates read. That is the line that decides runtime's chained
  session.
- A perturbed vector must read a miss. `crevx-grade-selftest.py` (output in `crevx-grade-selftest.txt`, written
  before the session) checks this:
  - the sims' own vectors PASS;
  - 14 perturbations each MISS or VOID with the right verdict line. These include the old path's walks and ids, a
    live o, a live p16, two windows, a short SR, a control miss, sstc 0xbad, and a pre-flash control that passes;
  - a different stop position in w7 still PASSes;
  - an empty session reads NO DATA.
- E positions match exactly, B positions fall inside their bands, P pairs are equal.
- R positions are reported in the cost table beside b42c8c644's.
