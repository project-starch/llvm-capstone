# b5b2-gcctrain-2026-12-01: RESULTS (runtime lane, 2026-12-01)

gcc on train01, the paper's gcc footing, on Line B's three arms (PREREG.md; Amendment 1 8a399a760631, the twin replay
read; Amendment 2 af3e7d8d2575, the C10 size rule; all before any boot).

## The session

- **Run.** gtr-b3-20261201T0344 on board 3, all 9 boots READ ("GCCTRAIN SESSION END: board 3, all 9 boots READ,
  b42c8c644 restored", 2026-12-01T11:08:13Z).
- **Order.** CF ×3 on b42c8c644, then a flash to 14f2ef81a and CS ×3, then a flash to rvbase 8db8f9cda and Plain ×3,
  then the flash back. Each flash was read back.
- **Read gate.** The board lane's: RUN END rc=0, `TRAPTEST: done` seen, and the grade's done=yes.
- **Graders.** grade-spec-chain-v2.py for CF and CS, grade-spec-chain-v2-plain.py for Plain. The time is the grade's
  run0, the `@@SPEC-END` up1 − up0 of the one train01 command.
- **Its place in board 3's queue.** It was re-armed once while still waiting, and ran after the suites session's
  first attempt, whose boot 01 stopped on ctrgate (b5b2-suites Amendment 2). The board records hold the order.

| boot | arm | uart sha256 (first 8) | run, s | train01 .s |
|---|---|---|---|---|
| 01 | CF | 985cee98 | 1,925.34 | c786c07f51d56232 |
| 02 | CF | 4ad3b147 | 1,927.62 | c786c07f51d56232 |
| 03 | CF | 512ac7c1 | 1,927.51 | c786c07f51d56232 |
| 04 | CS | 0f89e205 | 1,883.63 | c786c07f51d56232 |
| 05 | CS | 3ef1cc59 | 1,884.83 | c786c07f51d56232 |
| 06 | CS | 9712a2e2 | 1,884.03 | c786c07f51d56232 |
| 07 | Plain | 8e972ee1 | 1,382.91 | c786c07f51d56232 |
| 08 | Plain | 998f1b95 | 1,382.96 | c786c07f51d56232 |
| 09 | Plain | 207376e9 | 1,382.73 | c786c07f51d56232 |

Every boot's five output hashes are equal across the arms. The .s is SPEC's train01 reference, the same hash the twin
replay read byte-equal (Amendment 1).

## Readings

| arm | mean, s (range) | over Plain | over CS |
|---|---|---|---|
| Plain | 1,382.87 (0.23) | 1 | |
| CS (+Spatial) | 1,884.17 (1.20) | **1.3625** | 1 |
| CF (Full) | 1,926.82 (2.28) | **1.3934** | **1.0226** |

The paper's figures (P1, ebc1700a generated/spec-runtime/spec-runtime.dat, gcc row) give 1.2015 for Full over Plain
and 1.1885 for +Spatial over Plain, as measured. With ticks removed, the paper's own estimate gives Full 1.3146: on P1,
Plain paid 9.02 % of its run to 100 Hz ticks and Full's kernel deferred them. On Line B both arms take ticks, at a cost
not measured yet (b5b2-tickshare).

## The predictions, graded

- **G1 holds.** Every boot passes, and the .s equals SPEC's train01 reference on all three arms.
- **G2 holds.** CF over Plain is 1.3934, above 1.
- **G3 MISSES.** It predicted CF over CS within ±2 %. The reading is +2.26 %, and each arm's spread is under 0.12 %, so
  the miss is resolved, not noise. P1's Full over +Spatial on train01 was 1.0109. The step from +Spatial to Full on
  gcc costs more on Line B. Not attributed.

## Does not establish

- Why gcc's Full-over-Plain on Line B exceeds P1's tick-free estimate (1.393 against 1.315). The attribution kit puts
  gcc test's whole step in the Capstone builds (×1.616), but gcc test is a record only.
- The tick shares on Line B (b5b2-tickshare).
- Any board other than board 3. N = 3 per arm on one board.
