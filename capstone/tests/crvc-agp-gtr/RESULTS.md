# CRVC and auipcgp together on gcc train01: the twin of G-CRVCAGP-K (results, 2026-12-04)

Pre-registration: PREREG.md, 1c356633d168, pushed before the twin.

**The bar passes, so the image goes to the runtime lane for nb-full.** fw_payload.bin
`48b0618c1f9e6a524d86e406c5dedb17bca122241da0a39743495928f03b3354`, 23,759,368 B.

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

## What this does not show

- Any time on silicon: that is the nb-full row.
- auipcgp's effect alone (PREREG).
