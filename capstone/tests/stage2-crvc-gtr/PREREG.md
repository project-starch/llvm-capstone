# Stage 2 on gcc's paper input: the CRVC pair on seal N with gcc train01 (pre-registration, 2026-12-03)

Written by the compiler lane before any board or twin boot of these images, at the runtime lane's request.
It continues tests/stage2-crvc-board, whose GO rests on gcc t1.c, the test input:
- **The reading there:** −0.090 s (−1.62 %), r = 0.179 of its 9.068 % fetch saving (RESULTS on compiler/stage2-trap-spec).
- **The lead's rule** reads gcc on train01 only, so stage 2 has no reading on the paper's footing (measurements doc,
  "Stage 2 … GO on gcc alone", Caveat).
- **This kit** is that pair, repeated with gcc's train01 stage in place of t1.c.

## The images

Built by c4/spec8/board/make-board-KG.sh, which is make-board-K.sh with the stage list changed. The kernel, the
firmware, init, probes and smoke.dom are the stage-2 kit's:
- **the kernel:** K-fpga;
- **the firmware:** the sbi-crvc copy, FW_FAST_RDTIME=y;
- **init, probes, smoke.dom:** from g2i, byte-equal to the gcc train kit's.

| order | stage | source | bound |
|---|---|---|---|
| 1 | B5TL1-502.gcc_r, train01 | the gcc train kit's CF stage (gtr/ovl/CF), only bin/native replaced | 10,800 s |
| 2 | B5TL1-538.imagick_r | g2i, only bin/native replaced; its val phase is the drift control | 3,600 s |
| 3 | K-crvcmis | the stage-2 kit's firmware control, unchanged | 120 s |

| image | natives | fw_payload.bin sha256 | bytes |
|---|---|---|---|
| G-LSHOFFL-K (K0, OFF) | LSHOFFL's cpugcc_r (87ef79e20e4cdf1c) and imagick_r | 28ecbcbe2475966cf924d02f5c20dd3ad989e4792dd920256aecbbcfd91fcd5f | 23,759,368 |
| G-CRVCBN-K (ON) | CRVCB's cpugcc_r (805a16a986162c8f) and imagick_r | 256cafd30d67b40f8f15f175d043d18e378c073d5f1059b92fb227a771ad1ecd | 23,759,368 |

- The arm pair is the stage-2 kit's (LSHOFFL against CRVCBN), so the result reads against its t1.c reading.
- Each overlay check: 10 files equal to their source, 2 natives equal to the arm, 0 mismatches. keep=y,
  fast-path-refs=2.
- Both images are under C10's 26,000,000-byte cap.

## Before the board: the twin (harness tests, not measurements)

Each image's own initramfs is booted on the CRVC trap twin, under the QEMU lock, by ktest/board-twin2.py:
- K-twin plain, the fw-crvc twin build, and the board's bootargs;
- BTG-ON with x-capstone-crvc=true; BTG-OFF without it.

Each must run all three stages to "TRAPTEST: done" with every timed stage rc 0, and gcc's .s must equal SPEC's train01
reference (c786c07f51d56232). The crvcmis window must read as the stage-2 kit's:
- BTG-ON: N's predicate (Amendment 5/6 there);
- BTG-OFF: K0's predicate, rc 2 and the refusal line.

The readings go in an amendment before any board boot. A twin failure stops the kit.

## The boots

**boot: K0, FLASH-N, OFF1, ON1, OFF2, ON2, OFF3, ON3, FLASH-B42**

The board is the board lane's choice, among those that ran the stage-2 kit or b42c8c644.
- **K0:** G-LSHOFFL-K on b42c8c644, the seal control's reference.
- **The flashes:** N (796af23d9, the stage-2 kit's Amendment 1 sha256) and back, each read back.
- A reflash or another bitstream's boot between OFF1 and ON3 voids the six.
- **The slot:** after the campaign, ahead of the fillers (runtime lane, 2026-12-03).

**Reading.** t = up1 − up0 on gcc's @@SPEC-END run line; imagick the same; the val phase is the drift control.
Graded as the gcc train kit graded its boots: every .s equals c786c07f51d56232.

## Rule (the stage-2 kit's form)

1. **A gain on gcc train01:** max(ON) < min(OFF) − 0.02 s, and −Δ ≥ 0.01 × mean(OFF), where Δ = mean(ON) − mean(OFF).
2. **No stage worse:** imagick Δ ≤ 0.0005 × mean(OFF) + range(OFF) + 0.02 s.
3. **The drift control** (imagick val, the same plain binary in all six): |mean(val, ON) − mean(val, OFF)| ≤ range(val,
   OFF) + 0.02 s. If it fires, the session is UNDECIDED.
4. **Outputs:** every .s equals the reference. A boot that misses is VOID, re-run once.

**Verdicts:**
- 1, 2 and 3 hold: **GO on train01.** Stage 2's gcc reading then stands on the paper's footing.
- 1 fails with 2 and 3 holding: **NO-GO on train01.** The t1.c GO is then not carried to the paper's input.

**The seal control:** seal = mean(OFF on N) − t(K0), reported with K0's single reading, as in the stage-2 kit.

**Placement is not separated on train01.** CRVCB's gcc is a different layout from LSHOFFL's. The placement band on gcc
was 0.00 s on t1.c (stage2-placement-b42), but gcc was never relinked on train01. A GO therefore reads "CRVC, its
layout included", as the stage-2 kit's gcc row does.

## Predictions

- **The fetch saving is not measured on Line B's train01.** P1's twin read 14.88 % on train01 (stage2-lineb-step4
  PREREG, the prior table); Line B's t1.c read 9.068 %.
- **With t1.c's r = 0.179,** the time saving is therefore 1.6-2.7 %. Predicted: **GO, with −Δ / mean(OFF) in
  [1.0 %, 3.5 %].**
- **imagick and the drift control:** flat, as in the stage-2 kit.
- **seal (N against b42c8c644 on OFF):** within ±0.5 % of K0.

## What this does not show

- Any stage other than gcc on train01, or perlbench's full test.
- Stage 2 replacing the campaign seal: N has not run the qualification kits.
- Placement's share (above).

## Amendment 1 (2026-12-03, before any board boot): BTG-ON and BTG-OFF, read; every twin requirement holds

Both images' board-form replays ran by ktest/board-twin2.py under the QEMU lock:
- K-twin plain (Image-plain), the fw-crvc twin build, the board's bootargs, -m 963M;
- BTG-ON with x-capstone-crvc=true, BTG-OFF without it;
- TWBOUND 10,800 s.

| replay | log | sha256 (first 16) |
|---|---|---|
| BTG-ON (G-CRVCBN-K) | c4/kernels/ktest/BTG-ON.log | e5439ec3b8745357 |
| BTG-OFF (G-LSHOFFL-K) | c4/kernels/ktest/BTG-OFF.log | 573c7f903d558443 |

- **Both:** "TRAPTEST: done"; gcc, imagick and K-crvcmis each rc 0; 0 "sublet: fault" lines; gcc's .s equals
  c786c07f51d56232.
- **BTG-ON meets N's predicate (the stage-2 kit's Amendments 5/6):** gcc and imagick bind in the CRVC mode; inside the
  K-crvcmis window there is exactly one `FWCRVC redirect=1 emulate-u=0` and `@@CRVCMIS rc=135`.
- **BTG-OFF meets K0's:** the boot probe reads "no CRVC mode, flagged images are refused"; within the window, "sh[267]
  CRVC image refused: this hart has no CRVC mode" and `@@CRVCMIS rc=2`. There is no FWCRVC redirect line.
- **The twin times** (gcc 222.65 s ON, 287.92 s OFF) are host times, not readings of the board, and are not compared.

**The crvcmis predicates are logged, not gated,** as in the stage-2 kit (its Amendment 5: "A boot whose control reads
otherwise is reported as that reading. It is not VOID, and it does not stop the session").

**The grade line** a READ boot must reach: `B5B2-SPECCHAIN C=ok B5TL1-502.gcc_r=PASS B5TL1-538.imagick_r=PASS done=yes`.

The kit may be armed. The board lane's dry run uses these two captures, with ticks spliced as silicon puts them.
