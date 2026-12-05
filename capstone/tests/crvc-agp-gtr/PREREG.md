# CRVC and auipcgp together on gcc train01: the image G-CRVCAGP-K for nb-full (pre-registration, 2026-12-04)

Written by the compiler lane before the twin boot and before any board boot, at the runtime lane's request. The test
burden is the lighter one the lead allowed on 2026-12-04 for quick levers: one twin and the self-checks, nothing beyond.

## The arm and the image

- **The arm CRVCAGP** (perf/cclever/arms/CRVCAGP):
  - B5TL1D1G's sdk.json, which is dev's compiler (llvm-devf048) with B5TL1's flags and `+cap-auipcgp`;
  - plus `-Xclang -target-feature -Xclang +cap-crvc`, and nothing else;
  - only 502.gcc_r and 538.imagick_r are built;
  - every executable has e_flags 0x101 (EF_CAPSTONE_CRVC).
- **The control arm CRVCD**, built beside it, is CRVCB's sdk.json with dev's compiler in place of llvm-sinkland. It
  enters no image.
  - Its imagick is byte-identical to CRVCB's (f6a8d2f349c6a064).
  - Its gcc is not (ac4df79f5c9a867f against 805a16a986162c8f), and that difference is not attributed here.
- **The image G-CRVCAGP-K** is built by c4/spec8/board/make-board-KG.sh CRVCAGP, the stage-2 gtr kit's builder
  (tests/stage2-crvc-gtr), unchanged:
  - the kernel K-fpga and the firmware copy sbi-crvc, with FW_FAST_RDTIME=y and caplifive-b5b2.dtb;
  - stages: gcc train01 (10,800 s), imagick (3,600 s) and K-crvcmis (120 s);
  - only bin/native is replaced, by CRVCAGP's.
- **Built 2026-12-04:**
  - fw_payload.bin `48b0618c1f9e6a524d86e406c5dedb17bca122241da0a39743495928f03b3354`, 23,759,368 B, keep=y,
    fast-path-refs=2;
  - overlay check: 10 files equal to their source, 2 natives equal to the arm, 0 mismatches;
  - crvcmis.dom 41088a87663588e1;
  - CRVCAGP's cpugcc_r holds 75,790 opcode-0x2b words, the same count as B5TL1D1G's, read with llvm-objdump
    `--mattr=+c,+cap-auipcgp,+cap-crvc`.
  - Its board Image differs from G-CRVCBN-K's before the embedded initramfs: 22,465 short runs, 1-2 bytes each. KG's
    own OFF/ON pair differ in the same pattern (23,107 runs), and both of those images ran on silicon. The cause is not
    attributed here, and the twin boots its own kernel.
- **It differs from G-CRVCBN-K (KG's ON image) in the natives only:** auipcgp, plus dev's compiler in place of
  llvm-sinkland.

## The twin (a harness test, not a measurement)

- **The QEMU** is capstone-qemu compiler/crvc-agp-trap: the CRVC trap twin c42ff84d07 with the auipcgp commit
  e21859f4cc cherry-picked as 811c0b8ba6, which applied without conflict. Both sit on qemu-crv 3a9fc391678e.
- **The boot** is board-twin2.py's, with this QEMU in place of qemu-crvc-trap, run under the QEMU lock:
  - K-twin Image-plain, the fw-crvc twin build, -m 963M and the board's bootargs;
  - `x-capstone-crvc=true,x-capstone-auipcgp=true` appended to BTG-ON's -cpu.

**The bar.** All five must hold:
1. "TRAPTEST: done", with every stage rc 0 and 0 "sublet: fault" lines.
2. gcc's .s hash line equals c786c07f51d56232, SPEC's train01 reference.
3. imagick's hash lines equal BTG-ON's.
4. The boot probe reads "the CRVC mode is present", and gcc and imagick each "bind in the CRVC mode".
5. Inside the K-crvcmis window there is exactly one `FWCRVC redirect=1 emulate-u=0` and `@@CRVCMIS rc=135`.

If any of them fails, the image is not sent.

## On the board (the runtime lane's row on nb-full, N = 1)

- **It runs beside G-CRVCBN-K,** in nb-campaign Amendment 1's KG pair, read by the board lane's grade v2 and the same
  self-checks.
- **Prediction:** gcc train01 on G-CRVCAGP-K is faster than G-CRVCBN-K's by 0-2 %.
  - The auipcgp gcc effect has no silicon reading. This band is a guess, written down so the reading can falsify it.
  - The row compares two N = 1 boots that differ by two things, auipcgp and the compiler revision, so the difference
    is not attributed to auipcgp alone.

## Does not establish

- auipcgp's effect on CRVC code by itself, since the compiler revision changes too.
- Anything on imagick beyond its outputs: its row is a drift control.
