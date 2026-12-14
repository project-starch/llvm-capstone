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

## Amendment 1 (runtime lane, 2026-12-14, before its boot): SQLite + mruby (t3sm) on board 3

| image | fw_payload.bin sha256 | twin capture sha16 |
|---|---|---|
| CF-SC-LPF-t3sm | c515851f68cb44ff6b3c070a170d46215a095c429df46098440f5f85364be684 | c74a14e9f6a9737e |

Two stages (T1-sqlite, T2-mruby), each warm-up then u1 p1 p2 u2; bound 30,600 s. Twin PASS by the nested lane (all 8
outputs equal to Line B's board capture; SQLite graded by its 32 oracle lines per command). Session T3B on board 3, vc4k,
fallback 8db8f9cda; the reader and orchestrator as the PREREG. Predictions (run time, protected against stock): SQLite in
[+0.5, +4.0] % (Line B +2.75 %, P1 +1.6 %); mruby in [+2.5, +7.0] % (Line B +5.33 %, P1 +4.1 %); every output equal to the
twin's; no fault.

## Amendment 2 (runtime lane, 2026-12-14, before its boot): PostgreSQL (t3pg) on board 2, after T3A

| image | fw_payload.bin sha256 | twin capture sha16 |
|---|---|---|
| CF-SC-LPF-t3pg | a9f901e5522881379cef55129911da23bacbabc0eb5f46c871980cc4fd91d802 | b53982b6008baea1 |

One stage (T1-postgres), warm-up then u1 p1 p2 u2; bound 16,200 s. Twin PASS by the nested lane (4 outputs equal to Line
B's board capture, 12 graded lines each), no wide grants (the shims suffice). The payload is 25,856,520 B: under the 26 MB
cap, over the 20 MB working budget (the size rule passes it, as the suites'); it is the first payload of this size on vc4k,
so its boot is its own size proof, and a boot that does not reach /init is VOID. Session T3C on board 2 after T3A, vc4k,
fallback 14f2ef81a. Prediction (run time, protected against stock): in [+5.0, +13.0] % (Line B +9.74 %, P1 +4.9 %); every
output equal to the twin's; no fault.

## Amendment 3 (runtime lane, 2026-12-14, before its boots): PHP (t3phpa, t3phpb) on board 3

| image | fw_payload.bin sha256 | twin capture sha16 |
|---|---|---|
| CF-SC-LPF-t3phpa | 1ae4062b87f7f90db3c4d47e1d3e2a729f8e7349244387a9fe0baf4587e9996e | 53c3483ac24f208b |
| CF-SC-LPF-t3phpb | e1524b965a6844479fe6630739650f2544a3999031eae91e9ab80990deb3f575 | aa0b1fb18d5698d2 |

| reader | sha16 |
|---|---|
| t3-read-rt2.py | d5a202aed34a9426 |

One image (PHP_CAP_MODE 4 and 6, as Line B), two boots: php-a runs u1 p1, php-b runs p2 u2, each after a discarded
warm-up of its first command; bound 30,600 s each. Each boot is graded alone by reader v2 (the nested lane's: a stage needs
the commands its reference has; on the four whole-stage pairs its output is byte-identical to v1's; a php-a capture against
the php-b twin exits 2), READ iff GRADE rc=0. The row is the joined reading t3-read-rt2.py capA twinA capB twinB, run by this
lane after both boots. orch-t3v2.sh = orch-t3v.sh with reader v2 for the PHP groups (v1 for every other group). Session
T3D on board 3, vc4k, fallback 8db8f9cda. Prediction (run time, protected against stock): in [+0.5, +4.5] % (Line B
+2.00 %, P1 +2.3 %); every output equal to the twin's; no fault.

## Amendment 4 (runtime lane, 2026-12-14, before its boots): CPython (t3cpya, t3cpyb) on board 2, after T3C

| image | fw_payload.bin sha256 | twin capture sha16 |
|---|---|---|
| CF-SC-LPF-t3cpya | f84e79d70dc0e4bb53de693c23f57cd01008afbea90f77155785febae540745d | 801d06e13d7b319c |
| CF-SC-LPF-t3cpyb | dd7adf07481e216d42778270d1f0ca3d468e369b4e51a232bb38aaabff090da0 | 93cc0e24d5281207 |

As PHP (Amendment 3): two boots of one image pair, cpython-a runs u1 p1 and cpython-b p2 u2, each after a discarded
warm-up of its first command, each graded alone by reader v2 (pinned in Amendment 3), the row from the joined call; bound
30,600 s each. Both payloads are 25,856,520 B (under the 26 MB cap; PostgreSQL's T3C boot is the size proof on vc4k).
orch-t3v3.sh = orch-t3v2.sh with reader v2 also for t3cpya and t3cpyb. Session T3E on board 2 after T3C, vc4k, fallback
14f2ef81a. Prediction (run time, protected against stock; pyperformance, 7 benchmarks): in [+2.0, +8.0] % (Line B
+5.23 %, P1 +3.8 %); every output equal to the twin's; no fault.

## Amendment 5 (runtime lane, 2026-12-14, before its boots): CPython moves to board 1

Board 1 freed (the rtl lane's revocation session ended) while T3E still waited behind T3C on board 2, before any booking
or flash. T3E is cancelled unrun; the same groups (t3cpya, t3cpyb), payloads, twins, readers, bounds and prediction as
Amendment 4 run as session T3F on board 1, vc4k, fallback b42c8c644. Nothing else changes.

## Amendment 6 (runtime lane, 2026-12-14, before its boot): a second run of ff, mc, sm and pg on board 2

Board 2 is free after T3C. The rows read so far (FFmpeg, memcached, SQLite + mruby, PostgreSQL) run once more there, so that
each has N = 2 on two boards (ff and mc read on board 2, sm on board 3, pg on board 2: the repeat of sm is on a second
board, the others on the same board a day apart in session order). Same images, twins, reader v1, bounds and predictions
as the PREREG and Amendments 1-2; session T3G on board 2, vc4k, fallback 14f2ef81a, groups t3ff t3mc t3sm t3pg. The row
is reported per run and as the mean of the two runs' changes.

## Amendment 7 (runtime lane, 2026-12-14, before its boots): a second run of CPython on board 1; PHP's second run follows T3D

CPython read +3.418 % on board 1 (T3F, joined reading). Board 1 then runs t3cpya and t3cpyb once more (session T3H,
orch-t3v3.sh, same images, twins, reader v2, bounds and prediction as Amendments 4-5), so CPython has N = 2 like the other
rows. PHP's second run (t3phpa, t3phpb) is queued on board 3 behind T3D as session T3I (orch-t3v2.sh, Amendment 3's
images, twins and reader). Each row is reported per run and as the mean of the two runs' changes.

## Amendment 8 (runtime lane, 2026-12-14, before its boots): PHP's second run moves to board 2

Board 2 freed after T3G while T3I still waited behind T3D on board 3, before any booking or flash. T3I is cancelled unrun; the
same groups, images, twins and reader v2 run as session T3J on board 2 (orch-t3v2.sh, vc4k, fallback 14f2ef81a), in parallel
with T3D. Nothing else changes.
