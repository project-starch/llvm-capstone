# b5b2-fcopy-2027-01-02: block and shift copies between the kernel and a protected program (PREREG)

Runtime lane, 2027-01-02. Written and pushed before any boot of this kit. Part of the performance round the lead asked for on 2027-01-01.

## Why

- `__sublet_copy_in` and `__sublet_copy_out` move a protected program's system-call data. They copy 8 bytes per loop when both addresses agree
  modulo 8, and **one byte per loop otherwise**. Linux's own routine, which Plain uses, unrolls to 64 bytes and shifts when the alignment differs.
- imagick, test input: in the counter windows (b5b2-tlbhpm), Full spends 19.37 s in the kernel against Plain's 16.71 s, and 26.29 s in user mode
  against 26.54 s, with equal forks and nearly equal faults. So its extra time is kernel time. **That the copies are the cause is a hypothesis.**

## The change (`uaccess-block-copy.patch`, one file, Full only)

- 64-byte blocks when the alignment agrees; aligned doublewords with shifts, 32 bytes per loop, when it does not; 64-byte blocks in the clear.
- Every access still goes through the program's reference, so the processor checks bounds and lifetime as before. No doubleword outside the call's n
  bytes is touched through it. A block that faults is not counted: the byte loop resumes at its start and stops at the exact byte.
- Not a parity question: it brings Full's routine to the shape Plain's already has.

## Tested before the board (twin)

`ucopy.c`: 56,320 reads and 56,320 writes over 32 file offsets, 16 buffer offsets and 110 lengths, 1,760 clears, with guard bytes, then refusals
(an object shorter than the length, a freed object, an unreadable second page).
- The fast-copy kernel passes. A mutant with a wrong shift fails (33,488 and 37,688 bad cases).
- A second mutant, which makes the shift loop load at misaligned addresses, **passes on the twin**: QEMU allows misaligned loads. Only the board can show that
  the real routine never does this. Hence UCPY-MUT below.
- **A defect of the production kernel, found here:** `write` from an object shorter than the length can loop for ever. The doubleword at the object's end
  faults, no byte is counted, and the kernel retries. The program must pass a wrong length to reach it. The new routine ends it at the exact byte.

## Images

| image | sha256 | bytes |
|---|---|---|
| UCPY-NEW | b9aba2ddfa7058a0d1bc39974219847b83e9d6badfb92f155d1571390c23bbc4 | 17467912 |
| UCPY-MUT | ad1e6a3ab478eea136d5952ce3e2e2708576b70ef76280e24c43a64154dba12a | 17467912 |
| CF-SC-LPF-g2i | 82f4f093c4d7d371554d12d757e617e4fea6364bb1f6db9f2a9fcfee101d9cfa | 17467912 |
| FCPY-g2i | 907799bbcc33ef0a116271de3b21ceb31e3cee290c9dfc254bc19e8b12354c25 | 17467912 |
| CF-SC-LPF-ft | ffe6e150f312cc2bccaf7ff2947f6701a06199d1612e539b25fdf05055e24575 | 21662216 |
| FCPY-ft | 23a25fac1bfe1b5b0dd55e3d3b6d1d4ff5f5c25105a117bdb8565ebb7a7afc33 | 21662216 |

FCPY-g2i and FCPY-ft are the campaign's overlays on copies of the campaign's kernel trees (fpga-final and kcf) with the patch and nothing else. All carry
the (c) DTB daf7b7ffffc3afd2. Seal: vc4k e4040462f.

## Sessions (`orch-fc.sh`; gates, void rules and graders as the Optimized campaign's)

1. Board 2: UCPY-NEW (Tier 1), UCPY-MUT, then imagick: A C C A A C, with A = CF-SC-LPF-g2i and C = FCPY-g2i. Leaves 14f2ef81a.
2. The perl full test, C then A, on a board named in an amendment, only if session 1 gives UCPY-NEW PASS.

## Reading rules

- **Reader:** ucopy-read.py sha16 7afe48778e9d778a. UCPY-NEW must PASS, or the session stops and the patch is withdrawn.
- **UCPY-MUT must not PASS.** If it passes, the copy test on the board does not see misaligned loads, and that property then rests on the code review.
- **imagick:** s = C / A, ratio of the means of three. The patch is a lever for imagick if s <= 0.99, every output PASSes and C's spread is at most twice A's.
- **The perl full test, N = 1 pair,** is reported, not graded.

## Predictions (before any boot)

- UCPY-NEW PASS; UCPY-MUT fails.
- s in [0.88, 1.00]. At 0.885 imagick would equal Plain.
- perl full test: -0.1 to -1.5 %.

## Does not establish

- Anything on Plain, +Spatial or the train inputs; why imagick's kernel time differs, if s is close to 1.

## Amendment 1 (2027-01-02): the session stopped on my control check; the copy test itself passed

- **b2-FC-20270102, boot 01, UCPY-NEW: VOID by the script's rule.** `orch-fc.sh` wanted the SPEC grader's `C=ok` line, and that grader refuses a stage it does
  not know. The dry run missed it because its console was an imagick capture with the test's lines added.
- **What the capture shows:** smoke.dom rc=7 (the control) and the kernel's Sstc line are there, and ucopy-read.py reads PASS: both runs, 56,320 + 56,320 +
  1,760 cases, no bad one, 67 refusals. It is reported, and it does not count as session 1's reading.
- **Session 1 runs again in full** with `orch-fc2.sh`, which reads the control from the console for these two images. Its dry run uses this real capture. Nothing
  else changes, and the rules and predictions stand. It goes ahead of b5b2-tlbhpm's TLBF-ft boot, which was withdrawn before its flash and follows.
