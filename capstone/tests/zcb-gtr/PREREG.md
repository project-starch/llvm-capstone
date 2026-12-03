# Zcb on gcc's paper input: ZCBB against LSHOFFL on gcc train01, b42c8c644 (pre-registration, 2026-12-03)

Written by the compiler lane before any boot. This is the runtime lane's audit item 1: Zcb was dropped as WEAK, not
refuted.
- **stage2-zcb-b42** (RESULTS d0c5af96e033) failed its one-sided gate on perlbench and nab, inside the placement band.
- **On gcc t1.c** all 3 ON boots read below all 3 OFF (−0.24 %), but the 2-tick rule could not certify under 0.36 % on
  a 5.5 s stage.
- **gcc train01** runs about 1,930 s, so 0.24 % is about 4.6 s, far above a tick. The paper reads gcc on train01.
- b42c8c644 already decodes Zcb, so this needs no flash and no build beyond the images.

## The images

Built by c4/spec8/board/make-board-ZG.sh. That is make-board-KG.sh's two stages, relinked by the campaign's
trapk/fpga-final/make-payload.sh (b42c8c644's kernel and firmware) with FW_FAST_RDTIME=y:
- gcc train01: the gcc train kit's CF stage, 10,800 s;
- imagick: g2i, 3,600 s.

| image | natives | fw_payload.bin sha256 | bytes |
|---|---|---|---|
| Z-LSHOFFL (OFF) | LSHOFFL's cpugcc_r 87ef79e20e4cdf1c, imagick_r a666e331f10d73cc | a093522fe3963587fcc674c09b876e2a6c5a8556110368e5a8ca9dd2cde1f54c | 23,759,368 |
| Z-ZCBB (ON) | ZCBB's cpugcc_r 9f1a3dcbb04740bf, imagick_r b69494c1d2552ded | aa5e2dc7495c35118349a91af151cd5879506d7318306155603543d55a5a3e7e | 23,759,368 |

- The pair is stage2-zcb-b42's: ZCBB is LSHOFFL plus +cap-base-zcb.
- Each overlay check: 10 files equal to their source, 2 natives equal to the arm, 0 mismatches.
- **imagick's val phase is the drift control.** It runs imagevalidate_538, a plain binary in the stage directory,
  8828829698d1d674 in both images, so it is the same binary in all six boots.

## Before the board: the twin (harness tests, not measurements)

Each image's own initramfs (out/initramfs.cpio) is booted by ktest/board-twin2.py, under the QEMU lock:
- qemu-crvc-trap without the CRVC property, the plain trap twin;
- the image's own kernel (out/Image), fw-y, the board's bootargs;
- logs: c4/kernels/ktest/BTZ-OFF.log and BTZ-ON.log.

Each must reach "TRAPTEST: done" with both stages rc 0 and gcc's .s equal to c786c07f51d56232. A failure stops the
kit. The board lane's dry run uses these captures.

## The boots

**boot: OFF1, ON1, OFF2, ON2, OFF3, ON3**, all on one board with b42c8c644 resident.
- The board lane's choice; no flash.
- Another bitstream's boot or a flash inside the six voids them.
- Graded as the gcc train kit graded: every .s equals c786c07f51d56232; imagick by v2.
- **The expected grade line:** `B5B2-SPECCHAIN C=ok B5TL1-502.gcc_r=PASS B5TL1-538.imagick_r=PASS done=yes`.

**Reading.** t = up1 − up0 on gcc's @@SPEC-END run line; imagick the same; the val phase separately.

## Rule (stage2-zcb-b42's form)

1. **A gain on gcc train01:** max(ON) < min(OFF) − 0.02 s, and −Δ ≥ 0.001 × mean(OFF), where Δ = mean(ON) − mean(OFF).
   0.1 % is about 1.9 s.
2. **No stage worse:** imagick Δ ≤ 0.0005 × mean(OFF) + range(OFF) + 0.02 s.
3. **The drift control:** |mean(val, ON) − mean(val, OFF)| ≤ range(val, OFF) + 0.02 s. If it fires, the session is
   UNDECIDED.
4. **Outputs:** every .s equals the reference. A boot that misses is VOID and re-runs once.

**Verdicts:**
- 1, 2 and 3 hold: **GO on gcc train01.** Zcb is proposed for gcc's images on the paper's footing.
- 1 fails with 2 and 3 holding: **NO-GO.** Zcb stays dropped.

**Placement is not separated on train01.** ZCBB's gcc is a different layout from LSHOFFL's. gcc t1.c's placement
band was 0.00 s (stage2-placement-b42), but gcc was never relinked on train01. A GO reads "Zcb, its layout included".

## Predictions

- **ON faster, with −Δ / mean(OFF) in [0.1 %, 0.6 %].**
  - The t1.c reading was −0.24 %.
  - The twin fetch saving was 0.593 % on P1's gcc (ZCB9) and 0.07-1.29 % per stage on Line B (stage2-zcb-b42).
- imagick and the drift control: flat.
- **So: GO.**

## What this does not show

- Any stage other than gcc on train01.
- The +Spatial seal.
- Placement's share (above).

## Amendment 1 (2026-12-03, before any board boot): the twin replays; BTZ-ON reruns with zcb=true

Both images' own initramfs were booted by ktest/board-twin2.py under the QEMU lock, on qemu-crvc-trap with the
image's own Image and fw-y, -m 963M, TWBOUND 10,800 s.

| replay | -cpu extra | log (c4/kernels/ktest) | sha256 (first 16) | result |
|---|---|---|---|---|
| BTZ-OFF (Z-LSHOFFL) | none | BTZ-OFF.log | c7fc4a652a9c9b95 | PASS |
| BTZ-ON (Z-ZCBB) | none | BTZ-ON.log | 7855c0ee43446d2e | gcc and imagick rc=132 (SIGILL) within 3 s |
| BTZ-ON-zcb (Z-ZCBB) | `,zcb=true` | BTZ-ON-zcb.log | e82843abdeb869cd | PASS |

**The first BTZ-ON failed on the twin's configuration, not the image.**
- qemu-crvc-trap defaults Zcb off. stage2-lineb-step4 (PREREG:40) ran its ZCBB image with zcb=true for that reason,
  and the step registered above omitted it.
- The kernel's lines read `unhandled signal 4 code 0x1`, 2 of them, in gcc and imagick.
- So the ON image executes Zcb instructions, which is a positive check that the arm differs.
- b42c8c644 decodes Zcb (stage2-zcb-b42 PREREG, compressed_decoder.sv:152-153, CVA6ConfigZcbExtEn = 1). The board
  images are unchanged.

**BTZ-OFF and BTZ-ON-zcb each meet every requirement registered above:**
- "TRAPTEST: done", with smoke.dom rc=7;
- gcc and imagick rc 0, and imagick's val phase rc 0;
- 0 "sublet: fault" lines and 0 unhandled-signal lines;
- gcc's .s equal to c786c07f51d56232.

The twin times are host times and are not compared.

**The board lane's dry run uses BTZ-OFF.log and BTZ-ON-zcb.log,** never BTZ-ON.log. The images, the boots and the rule
are unchanged. The kit may be armed.
