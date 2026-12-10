# parg: the Capstone parity options on gcc train01, nb-full under timer (c) (runtime lane, 2026-12-10)

*Written and pushed before any boot.*

## Why

- **The goal.** The lead's goal is every stage at Full/Plain ≤ 1.30.
- **gcc train01 reads 1.3058 under (c):** Full CF-SC-gtr 1741.29 s on board 1 (vc4kab A), Plain PLM-SC-gtr 1333.48 s on
  board 3 (plainc). It needs about −0.45 % of Full time.
- **The compiler lane's parity options restore Plain's code shape in two places:**
  - `-capstone-no-pre-lla`: MachineCSE PRE no longer hoists PseudoLLA string addresses out of cold blocks;
  - `-capstone-cap-addr-trunc-free`: capability-address truncations are free in the inline cost, so
    bitmap_element_allocate inlines as on Plain.
- **On the twin they cut gcc's instructions by 1.291 %,** with outputs SAME (compiler/capstone-parity 4168b5123577,
  capstone/tests/capstone-parity-gcc/RESULTS.md).
- **Plain's gcc objects are byte-identical** with the options on or off.

## Images (nb-full 8b8bb0ae8, timer (c))

- **Both are lp64dkit's ovl-gtr** with only stages/B5TL1-502.gcc_r/stage/bin/native/cpugcc_r_base.native swapped:
  - A: LPC, the parity compiler with the options off, 888ca5f49d95f39d;
  - B: LPF, both options on, f4177e47e7f5dfbe.
- **Built by** the fpga-final maker with FW_FAST_RDTIME=y and the _sstc DTB (build.sh).
- **LPC is the control,** not LP64D, because toplev's `__VERSION__` moves rodata (the compiler lane's note).

| image | sha256 | bytes |
|---|---|---|
| CF-SC-LPC-gtr | bbbcefce5d97d249b251368c2ae691643699f9cd189ee08c3efb1bb6f7b97c70 | 21662216 |
| CF-SC-LPF-gtr | cf6284451694aaf53d106d8c60c28405ddb988af59b756f32dafb4b1e8052211 | 21662216 |

## Run

- **`orch-parg.sh`:** on board 2, flash nb-full, six gtr boots A B B A A B, then flash back to 14f2ef81a.
- **When:** board 2 after its kf2 session, before its vc4kab session.
- **Gates:** grader v2 b976d2884c8c42d5, preflight 18a42a151b49, the seal line, and the rows above.

## Reading and predictions (written before any boot)

- **r = mean T(B) / mean T(A),** gcc run0 seconds, N = 3 each.
- **Prediction:** r in [0.985, 0.999]. The twin's −1.29 % of instructions is the upper bound if CPI is unchanged; part
  of the removed work is stack traffic.
- **Lever rule:** adopt (with the lp64d default) only if r ≤ 0.996, all outputs PASS, and the B boots' spread is
  within the A boots' spread × 2.
  - 0.996 is about what takes 1.3058 to ≤ 1.30 with Plain unchanged.

## Dry run

dry-b2.orch.txt: a stubbed session on nol3ab's recorded gtr console. All six boots READ, and the session ended with the fallback resident. The first dry run's gate log line carried text inherited from orch-kf2/nol3ab (a seal B and an ft gate that this kit does not have). The line was fixed before this run; the gates themselves were unchanged.
