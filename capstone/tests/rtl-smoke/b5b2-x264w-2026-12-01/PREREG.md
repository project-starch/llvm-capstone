# b5b2-x264w-2026-12-01: the campaign's x264 rows with the WORD_SIZE patch (pre-registration)

Written 2026-12-01 by the compiler lane, before any board boot of these images.

**The decision.** The lead adopted x264's WORD_SIZE patch for the campaign's x264 rows, on a conditional yes ("honest
and no degradation"), relayed by the runtime lane on 2026-12-01. The conditions were checked first:
- **No-op on Plain.** Plain-matched x264 rebuilt with the patch is byte-identical to its campaign image,
  fe7092b29993f6e5, and the patched header reached the compile.
- **The same work as Plain.** The patched B5TL1 x264 writes Plain's stream, eddbb331…, which decodes completely and
  exactly (tests/x264-word-size/FULL-STREAM.md). On the twin its whole 11-file hash set equals Plain-matched x264's
  (tests/lineb-codegen-count RESULTS, dev ee71b6cf276d).
- **No instruction cost.** The encode runs 506,602,146,926 instructions against 506,620,171,651 unpatched, −0.0036 %
  (same RESULTS).

**The campaign's CF-B5TL1-x264b and CS-B5TL1-x264b rows are superseded** by the rows registered here (b5b2-campaign-
2026-11-26). They stay recorded as readings of the malformed-stream build (the retraction at dev 59f229e2579d), and
are not the campaign's x264 rows.

## Images

Built exactly as trapk/build-campaign.sh builds the campaign's x264b images:
- the overlay is SP-B5TL1-x264b/ovl with only stage/bin/native/x264_r_base.native replaced: f686fe9679b04d69 (the
  campaign's) becomes 0dcbce43a7be0d65 (B5TL1's own x264 build, osdep.h patched, 36 objects recompiled, relinked);
- the payload is built by trapk/{fpga-final,fpga-final-spatial}/make-payload.sh, FW_EXTRA="FW_FAST_RDTIME=y";
- both builds rc 0, fast-path-refs=2;
- each build's overlay-files.sha256 differs from its campaign x264b counterpart in that one line (diff read).

| image | seal | fw_payload.bin sha256 | bytes |
|---|---|---|---:|
| CF-B5TL1-x264w | b42c8c644 | c38c9680ed7fdb6689f044c055cd5590699bc26d593d220ecab73bb4da4bb1cd | 21,662,216 |
| CS-B5TL1-x264w | 14f2ef81a | dfc7be84f6ad58559560a51f0c370fe974230a27b34359422646b46f4a7b5499 | 21,662,216 |

Files: c4/x264fix/campimg/{CF,CS}-B5TL1-x264w/out/ (fw_payload.bin, Image, SHA256SUMS, overlay-files.sha256).

**C10.** 21,662,216 B is the campaign x264b images' size. It has booted on both seals: CF-B5TL1-x264b on b42c8c644
(boards 2 and 3), and CS-B5TL1-x264b on 14f2ef81a (board 1). Each boot's preflight line reads "C10 BLOCK at 21662216
B (21.66 MB), proceeded by runtime's ruling; this size ran on this seal as CF-B5TL1-x264b / CS-B5TL1-x264b".

## Twin reference

Each image booted once on the trap twin before this pre-registration, under the QEMU lock (CF on capstone-qemu
qemu-crv, CS on the spatial gate's qemu-on.sh, as the campaign twins; trapk/run-trap-q-long.sh, fw-y, 962M). The
reading rule was written before either twin ended (c4/x264fix/campimg/PREDICTION.txt), and each check was run first on
a case that must fail it. Both readers, x264w-read.py and x264w-plm.py, are in this folder.

| twin | capture sha256 | x264w-read vs the campaign x264b twin | x264w-plm vs Plain-matched x264 | x264w grader |
|---|---|---|---|---|
| CF-B5TL1-x264w | bc1661429b831df2 | READS | EQUAL, 11/11 | PASS 7/7 |
| CS-B5TL1-x264w | ae0f831b9fa2f334 | READS | EQUAL, 11/11 | PASS 7/7 |

- **Against the campaign twin of the same seal's x264b image** (CF e8ded6d320be2e19, CS becc124c81614827):
  - smoke.dom rc=7, gen and run rc 0, QSTEP rc 0, no sublet fault;
  - the stream is Plain's eddbb3318627f3b0…, where the campaign twin wrote 0e453c440e686acc…;
  - every other file is equal except x264's .err, whose summary line now describes Plain's stream, and on CF log.dec
    (equal on CS; it differs between the two campaign twins as well).
- **Against Plain-matched x264** (stage PLM-525.x264_r of the codegen count boot, capture bd2f6ff3ca473c4e): all 11
  files of its set are equal, x264's .err included (929e89e37e32f748).
- **Controls:**
  - x264w-plm on the campaign CF x264b twin reads NOT EQUAL on exactly the stream and x264's .err;
  - on a log carrying Plain-matched's own block it reads EQUAL;
  - x264w-read FAILs the campaign twin's own log, PASSes a synthetic pass, and FAILs a synthetic frame change.
- **The grader** (this folder) passes both twin captures 7/7. That is its positive control on the image it grades. The
  negative control on a campaign board capture is under "Reading".
- Twin times are not readings of the board and are not compared.

## Design

- **N = 2 per seal this week, three if a board frees.** One image per boot. Boards and slots are the board lane's and
  runtime's.
  - CF: a b42c8c644 board. Boards 2 and 3 carry CF-x264b readings to compare against.
  - CS: 14f2ef81a, board 1, which carries CS-x264b's readings.
- **Procedure as the campaign** (b5b2-campaign PREREG, "What each boot is, and how it is read"):
  - the smoke.dom rc=7 control first;
  - preflight-board-run.sh before each boot, its exit line kept;
  - the seal read back before and after;
  - a VOID boot re-run once, both recorded.
- **Bound:** x264b's, 44,100 s.

## Reading

- **Grader:** grade-spec-chain-v2-x264w.py (this folder, sha256 e2c34cbb3ae243bc).
  - It is grade-spec-chain-v2.py (dev copy dd666675) with ONE change: X264_REF's BuckBunny_New.264 key is Plain's
    eddbb3318627f3b0…, in place of the malformed 0e453c44…. `diff` shows exactly that line and the docstring.
  - The other six data keys (frame_0/50/100/150/155.yuv, BuckBunny.yuv) are unchanged: Plain-matched x264's equal
    B5TL1's.
  - SPEC_STAGE_ROOT is c4/b5b2spec/board-stages, as for x264b.
  - Its controls, run before this pre-registration:
    - on the campaign's CF-B5TL1-x264b capture camp8-b3-20261126T2207-03 (uart c8370d78b617fb66), v2 reads PASS 7/7
      and the x264w grader reads MISS, 6/7, differing only on BuckBunny_New.264 (0e453c44);
    - on that capture with its stream hash replaced by eddbb331…, the x264w grader reads PASS 7/7.
- **A row passes** only with:
  - C=ok;
  - QSTEP rc=0, gen and run rc 0;
  - all seven data outputs equal to the x264w key, so the stream is Plain's.
- **Time:** the stage's @@SPEC-END run line (up1 − up0); gen separately.

## Predictions

1. **Every boot that reads passes the x264w grader 7/7,** with the stream eddbb331….
2. **The drift control holds.** ldecod, the unchanged binary, generates the input. Its gen time on each seal lies
   within the campaign's x264b gen readings on that seal ± 1.0 s:
   - CF: 2,056.43-2,056.88 s on boards 2 and 3, so [2,055.43, 2,057.88].
   - CS: 2,056.00-2,056.33 s on board 1, so [2,055.00, 2,057.33].
   A gen outside that band flags the boot's timing, not its outputs.
3. **Run time against x264b on the same seal: |Δ| ≤ 1.0 %, no direction predicted.**
   - CF x264b: 32,819.30 s, mean over boards 2-3.
   - CS x264b: 32,726.66 s, board 1, three runs.
   - The readings, from the captures:

     | seal, board | uart | gen | run |
     |---|---|---:|---:|
     | CF, 3 | c8370d78 | 2,056.62 | 32,838.90 |
     | CF, 3 | 532112ce | 2,056.88 | 32,802.60 |
     | CF, 2 | 8ace6f6c | 2,056.43 | 32,816.41 |
     | CS, 1 | 039a722d | 2,056.00 | 32,732.00 |
     | CS, 1 | 341fd823 | 2,056.33 | 32,709.89 |
     | CS, 1 | 5e7892f5 | 2,056.16 | 32,738.09 |
   - The instruction change is −0.0036 %. But the patch recompiled 36 objects and moved x264's code layout, and code
     placement has not been measured on x264 (stage2-placement-b42 relinked four other programs, moving perlbench up
     to 4.1 %). So 1.0 % is a bound for reading the result, not a gate.
4. **Full against +Spatial on x264w** is read as the campaign read it (cross-board unless one board runs both). No
   value is predicted.

## Amendment 1 (2026-12-01 17:20Z, before any x264w run reading)

When this was written, CS run 1's partial capture already held its gen line. This lane had not read its value, and
nothing below changes how gen is read. No run line existed on any board.

The board lane slotted the rows (its relay, 2026-12-01):
- CS run 1: board 3, reflashed to 14f2ef81a, started 12:11Z (xwCS1-b3-20261201T1211-01-CS-x264w-r1);
- CF run 1: board 3, 2 Dec;
- CS run 2: board 1, 2 Dec;
- CF run 2: board 2, 2 Dec.

The design named board 1 for CS. CS run 1 on board 3 is therefore read as follows:
- **Prediction 3** (run |Δ| ≤ 1.0 % against CS x264b, 32,726.66 s, all from board 1) is a **cross-board** reading for
  CS run 1, marked as such. CS run 2 on board 1 is the same-board comparison.
- **Prediction 2** keeps its band. The campaign's CF x264b gen readings agree across boards 2 and 3 within 0.45 s
  (2,056.43-2,056.88 s), inside the ±1.0 s band, so the band does not depend on which board of a seal runs.
- Predictions 1 and 4, the grader and the pass rule are unchanged.

## What this does not show

- Anything about x264's protection; its time effect beyond these rows.
- Placement's share of any difference from x264b. It is reported beside the rows as the placement band
  (measurements doc).
