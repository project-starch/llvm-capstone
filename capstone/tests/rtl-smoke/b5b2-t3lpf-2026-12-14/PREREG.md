# b5b2-t3lpf-2026-12-14: Table 3 (nested allocators) on the Optimized configuration (runtime lane, PREREG)

Written before any boot it names. The paper's Table 3 (run time and cycles outside the kernel, stock against protected nested
allocator, both on the Full build) is P1's. The lead asked to re-measure on the Optimized configuration everything the paper
still prints from P1 (2026-12-14). This kit measures the **run-time column only**: the Optimized payloads carry no tick-log
kernel, and none has been checked under Sstc; whether the cycles column is dropped or measured later is the lead's call.

**Images (the nested lane's, nested/t3lpf, LPFA = the LPF SDK, lp64d + the two parity options; timer (c) DTB daf7b7ffffc3afd2,
FW_FAST_RDTIME=y, fpga-final kernel, no wide grants; init-t3 with one discarded warm-up, then u1 p1 p2 u2 per stage).** Each
row names the payload sha256 and the sha16 of the image's QEMU twin capture (CF auipcgp twin, fw-y, 962M, PASS by the nested
lane), which is the reader's reference:

| image | fw_payload.bin sha256 | twin capture sha16 |
|---|---|---|
| CF-SC-LPF-t3ff | c3c3e4d28fe757265ae104196c18612a707ba29dcf22cf8a80543079b4e2fd67 | 3f82266b039f76c7 |
| CF-SC-LPF-t3mc | 4201df6044aba8ec1aadb4527a8629dda0020035281cede2ff2fb1c46ec36093 | 9188fc621d3fac35 |

Further rows (sm, pg, cpy, php) are added by amendment, each before its boot.

**Reader:** the nested lane's t3-read-rt.py, pinned:

| reader | sha16 |
|---|---|
| t3-read-rt.py | 7f33fa7fbaa8d97f |

Per stage and command u1 p1 p2 u2: rc and run time (@@SPEC-END up1 - up0), outputs graded against the twin's same command
(sha256 plus check/oracle lines). Exit 0 = ok, 1 = DIFFERS, fault or VOID, 2 = missing. Its controls (the nested lane's): four
Line B board/twin pairs read SAME; a changed sha and a changed SQLite oracle line read DIFFERS; a dropped @@SPEC-END exits 2.
The change per application is the reader's (protected p1, p2 against stock u1, u2).

**Board and order.** One session per board on vc4k e4040462f (orch-t3v.sh = orch-vkc2.sh with these groups, the reader as the
grader and READ iff GRADE rc=0; the timer (c) console line, the readback and the 20 MB size rule unchanged). Session T3A on
board 2: t3ff, then t3mc; fallback 14f2ef81a. N = 1 per pair, as the paper's Table 3.

**Predictions** (run time, protected against stock), from the Line B readings on b42c8c644 (nested-workloads
tests/table3-twin/results-board.txt, N = 1) and the paper's P1:
- FFmpeg: in [-0.5, +1.0] % (Line B +0.19 %, P1 below 0.1 %);
- memcached: in [+0.5, +3.5] % (Line B +1.95 %, P1 +2.4 %);
- every output equal to the twin's; no fault.
