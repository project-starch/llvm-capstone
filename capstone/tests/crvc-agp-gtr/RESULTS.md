# CRVC and auipcgp together on gcc train01: G-CRVCAGP-K's twin and its nb-full reading (results, 2026-12-04/05)

Pre-registration: PREREG.md, 1c356633d168, pushed before the twin.

**The bar passes, so the image goes to the runtime lane for nb-full.** fw_payload.bin
`48b0618c1f9e6a524d86e406c5dedb17bca122241da0a39743495928f03b3354`, 23,759,368 B.

**On nb-full 8b8bb0ae8 (one boot each), the prediction holds:** G-CRVCAGP-K runs gcc train01 9.52 s (0.537 %) faster
than G-CRVCBN-K, inside the 0-2 % band. The KG pair's CR1 holds too: CRVC is 25.26 s (1.405 %) faster than LSHOFFL. Both
are N = 1, and the first difference is not attributed to auipcgp alone.

## The twin

- **The command:** board-twin2.py's, with capstone-qemu compiler/crvc-agp-trap 811c0b8ba6 (binary 565717dbe7b3f08c) in
  place of qemu-crvc-trap.
  - K-twin Image-plain, the fw-crvc twin build, -m 963M and the board's bootargs.
  - `-cpu …,x-capstone-crvc=true,x-capstone-auipcgp=true`.
- **The run:** it got the QEMU lock at once and QEMU exited rc 0.
- **The log:** c4/kernels/ktest/BTG-CAGP.log, sha256 (first 16) 028d06167bc381e4.

**The bar,** read by cagpcheck.py (this folder) against BTG-ON.log, the KG ON image's twin:

| | check | reading | |
|---|---|---|---|
| 1 | "TRAPTEST: done", every stage rc 0, no "sublet: fault" | gcc, imagick and K-crvcmis rc 0; 0 faults | holds |
| 2 | gcc's .s equals c786c07f51d56232 | equal | holds |
| 3 | imagick's hash lines equal BTG-ON's | 8 of 8 | holds |
| 4 | "the CRVC mode is present"; gcc and imagick bind in the mode | all three | holds |
| 5 | in the K-crvcmis window, one `FWCRVC redirect=1 emulate-u=0` and `@@CRVCMIS rc=135` | one each; no other redirect line | holds |

**The checker fires:**
- BTG-ON passes.
- BTG-OFF fails 4 and 5: no probe line, no binds and no redirect.
- A copy of BTG-ON with the .s hash changed by one digit fails 2.

**What 811c0b8ba6 decodes:** gcc carries 75,790 auipcgp words, and it ran to the reference output in the CRVC mode. So
the merged QEMU decodes both extensions together on this binary. The twin's uptimes (gcc 233.2 s against BTG-ON's
222.7 s) are emulation times, not measurements.

## On silicon: nb-full 8b8bb0ae8 (board 1, session nfP2, 2026-12-05)

The three CRVC payloads ran at the end of nb-full's P2 (nb campaign Amendments 1, 6 and 7), in the order G-LSHOFFL-K,
G-CRVCBN-K, G-CRVCAGP-K, one boot each. The figures are read from the three uart captures by nbread.py (this folder),
independently of the board lane's grader.

| boot | image | uart sha256 (first 16) | gcc train01 (s) | imagick run (s) | imagick val (s) | .s |
|---|---|---|---:|---:|---:|---|
| 03 | G-LSHOFFL-K (OFF) | 11598f5bf62a33c1 | 1,797.59 | 10.96 | 5.32 | REF |
| 04 | G-CRVCBN-K (ON) | ba01292304db6fb4 | 1,772.33 | 10.98 | 5.32 | REF |
| 05 | G-CRVCAGP-K | 0cc53735020009f8 | 1,762.81 | 11.00 | 5.32 | REF |

- t = up1 − up0 on each stage's @@SPEC-END line. REF: the one `.s` hash line in gcc's block equals c786c07f51d56232.
- **Every boot:** "TRAPTEST: done", every stage rc 0, 0 "sublet: fault" lines.
- **The board lane's grade v2** reads `B5B2-SPECCHAIN C=ok B5TL1-502.gcc_r=PASS B5TL1-538.imagick_r=PASS done=yes` on all
  three. v1 reads gcc MISS on 04 and 05, the interleaved-tick case recorded in stage2-crvc-gtr's RESULTS.
- **The CRVC read gate holds on all three** ("CRVCMIS N HOLDS"):
  - the boot probe reads "the CRVC mode is present";
  - exactly one `FWCRVC redirect=1 emulate-u=0` and `@@CRVCMIS rc=135`.
  - Each probe and bind line appears twice, on the console and in the TRAPTEST dmesg replay, as in KG's captures.
- **Which images bind in the CRVC mode:** cpugcc_r, imagick_r and crvcmis.dom on 04 and 05; only crvcmis.dom on 03.
- **imagick's 8 hash lines** are equal across the three boots, and equal to KG's ON1 on seal N.

**The same-seal comparisons on gcc train01 (N = 1 each):**

| | Δ (s) | Δ / reference | prediction | |
|---|---:|---:|---|---|
| G-CRVCBN-K − G-LSHOFFL-K | −25.26 | −1.405 % | CR1 (nb Amendment 1): ON faster by 1.0-3.5 % | holds |
| G-CRVCAGP-K − G-CRVCBN-K | −9.52 | −0.537 % | this PREREG: faster by 0-2 % | holds |
| G-CRVCAGP-K − G-LSHOFFL-K | −34.78 | −1.935 % | none | |

- imagick reads +0.02 s (04) and +0.04 s (05) against 03 (+0.18 %, +0.36 %); val is 5.32 s on all three.
- **CRVC's gain on nb-full is smaller than on seal N:** −1.405 % here against −2.195 % (3+3 boots, KG). The two seals differ
  in the I$ line (64 B on nb-full, 16 B on N) and in the gap batch. A larger line already hides some of the fetch cost
  that CRVC saves, which would fit the smaller gain. That is a hypothesis, not attributed: one boot per image here, and
  no fetch reading on nb-full.
- **Boot-to-boot spread:** the 9.52 s between 04 and 05 is about seven times the largest within-image range KG read on
  seal N (OFF 1.35 s, ON 0.51 s over three boots each). That range is the only spread on record for these images, and it
  is from another seal.

## What this does not show

- auipcgp's effect alone: 05 differs from 04 by auipcgp and by the compiler revision (llvm-devf048 against
  llvm-sinkland), so the −0.537 % is not attributed to auipcgp (PREREG).
- A spread on nb-full: every row is one boot.
- Why CRVC gains less on nb-full than on seal N (above).
