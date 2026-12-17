# b5b2-train-opt: the Amendment 2 sessions, read (N=1, interim; RESULTS.md comes after the last row)

Sessions `TF-a2` (board 2, Full on e4040462f), `TS-a2` (board 1, +Spatial on 282cbfa6b) and `TP-a2` (board 3, Plain on
02aef4d75), orch-train2.sh, PREREG Amendment 2 (9a1b91badb9d). The three sessions ended DONE rc=0 with "no reading: none".
Every row: gates PASS on the PREREG's image rows (sha256 above in PREREG.md), READBACK after each run named the session's
seal, Tier 1 C=ok, every output PASS by specdiff, no fault line in the console. Each session ended with its FLASH-BACK read
back (14f2ef81a, b42c8c644, 8db8f9cda). Times are the sum of the stage's commands, as each grade's `runN:` lines give them.

| stage | Plain (s) | +Spatial (s) | Full (s) | +Spatial/Plain | Full/Plain | Full/+Spatial | band (Amendment 2), +Spatial / Full |
|---|---|---|---|---|---|---|---|
| 538.imagick_r train (1 command) | 28,716.29 | 29,723.26 | 29,715.73 | 1.0351 | 1.0348 | 0.9997 | 1.131 ± 0.10 / 1.131 ± 0.10 |
| 544.nab_r train (2 commands) | 45,040.52 | 47,569.08 | 47,571.47 | 1.0561 | 1.0562 | 1.0001 | 1.035 ± 0.10 / 1.036 ± 0.10 |
| 557.xz_r train c1 only (1 command) | 4,054.85 | 4,490.49 | 4,489.94 | 1.1074 | 1.1073 | 0.9999 | none: xz's second command, never an xz row |
| 500.perlbench_r train (5 commands) | 19,688.96 | 24,366.43 | 24,104.29 | 1.2376 | 1.2243 | **0.9892** | 1.247 ± 0.10 / 1.259 ± 0.10 |

Per command:
- nab: Plain 3,631.01 + 41,409.51; +Spatial 3,760.61 + 43,808.47; Full 3,760.06 + 43,811.41.
- perlbench: Plain 9,201.11 + 2,158.34 + 3,369.40 + 4,776.31 + 183.80; +Spatial 11,283.12 + 3,074.97 + 4,259.31 +
  5,501.83 + 247.20; Full 11,150.02 + 3,066.14 + 4,274.60 + 5,360.24 + 253.29.

**Inside the bands:** every arm-to-Plain ratio of imagick, nab and perlbench; Full/+Spatial on imagick and nab (xz c1
reads 0.9999 and has no band of its own).
imagick sits 0.004 above its band's lower edge.

**Outside its band: perlbench Full/+Spatial 0.9892 against [0.99, 1.05].** The PREREG's check for an out-of-band ratio:
- outputs: both arms 5/5 commands rc 0, specdiff 6/6 PASS, 126 hashes;
- faults: none (no `cause` line; the two "Oops" strings in each console are inside perl's base64 output);
- kernel time and peak memory: NOT checkable from these captures; the grade reads `instret None ... peak_pages None` on
  every command.
- The per-command Full/+Spatial ratios are 0.988, 0.997, 1.004, 0.974, 1.025: no common sign.
- Not attributed. Line B's placement control moved perl by 11.38 s from relinking alone (prior art, not a cause shown here).

Not established here: N > 1; the xz row (c0-red + c1, Amendment 4); the geomean.
