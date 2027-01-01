# b5b2-fcopy-2027-01-02: RESULTS, session 1 (runtime lane, 2027-01-02)

PREREG 8ab8a0f5b952, Amendment 1 7197588ffd63. Session b2-FC2-20270102, board 2, vc4k e4040462f, flash read back before and after. Eight boots, all READ.

## imagick, test input

| image | run 1 | run 2 | run 3 | mean |
|---|---:|---:|---:|---:|
| A, CF-SC-LPF-g2i (production kernel) | 10.71 | 10.71 | 10.72 | 10.713 s |
| C, FCPY-g2i (the patch) | 10.41 | 10.42 | 10.41 | 10.413 s |

- **s = 0.9720, -2.8 %.** Every output PASSes; both spreads are 0.01 s. All three conditions of the rule hold: **the patch is a lever for imagick.**
- Against Plain's campaign mean (9.483 s), imagick's Full/Plain goes from 1.130 to 1.098. That alone would move the 8-stage geometric mean from
  1.1261 to 1.1221. It is a computed figure: no other stage has run with the patch.
- **The hypothesis is right in part.** The copies were 0.30 s of the 1.23 s that separates Full from Plain on this stage. The other 0.93 s is not explained.
- The prediction [0.88, 1.00] holds.

## The copy test

- **UCPY-NEW: PASS.** Two runs of 56,320 + 56,320 + 1,760 cases, no bad one, 67 refusals.
- **UCPY-MUT: PASS too, against the prediction.** The firmware emulates misaligned loads (`sbi_trap.c:295`), so the board does not fault on them either. By the
  registered rule, that the real routine never makes one rests on the code review.
- **Post hoc:** the mutant is visible in time. Its first run takes 138.7 s against 106.9 s for the real routine, the cost of the emulation. Real misaligned loads
  in the patch would show the same way; this does not bound a few of them.

## Record

| boot | uart sha16 |
|---|---|
| 01-UCPY-NEW | dfe80b3ada84fec4 |
| 02-UCPY-MUT | bb4c6c9e6c2c4c12 |
| 03-CF-SC-LPF-g2i | b6ce7484625a7967 |
| 04-FCPY-g2i | 076750cfd381305d |
| 05-FCPY-g2i | 57d850e90be1a9dc |
| 06-CF-SC-LPF-g2i | 1c178eae918ccc39 |
| 07-CF-SC-LPF-g2i | 7342d6bbd4d756fa |
| 08-FCPY-g2i | 018e6f9882d41b8a |

- Session b2-FC-20270102 before it: one boot, UCPY-NEW, VOID by the script's control check (Amendment 1). Its capture also reads PASS.
- **Correction to Amendment 1:** the TLBF-ft session was stopped during its flash, not before it. The flash completed and read e4040462f back.

## Not done yet

- The perl full test pair (session 2). The defect of the production kernel's `write` path, which the patch ends, is not yet in ISSUES.
