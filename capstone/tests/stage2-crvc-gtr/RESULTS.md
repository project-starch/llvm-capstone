# Stage 2 on gcc's paper input: the CRVC pair on seal N with gcc train01 (results, 2026-12-03)

Pre-registration: PREREG.md, f9b8534e2763, with Amendment 1 (c69e5851e053), both pushed before any board boot.

**GO on train01.** CRVC (its layout included) runs gcc train01 **42.31 s (2.195 %) faster** than LSHOFFL on seal N:
- every ON boot is at least 41.5 s below every OFF boot;
- imagick and the drift control are flat;
- every output equals the reference.

The prediction was GO with −Δ / mean(OFF) in [1.0 %, 3.5 %]; it holds. Stage 2's gcc reading therefore stands on the
paper's footing.

## The session

- **Where:** board 2, run by the board lane (session kg-b2-20261203T0607), in the registered order with no other boot
  between OFF1 and ON3.
  - The gates passed at 12:15:00Z.
  - K0 ran on b42c8c644 and ended at 12:54:26Z.
  - FLASH-N 12:56:46Z: 796af23d9 read back resident.
  - The six alternated OFF1 to ON3; the last ended at 16:51:27Z.
  - FLASH-B42 16:53:47Z: b42c8c644 read back resident.
- **Every boot:** ran to "TRAPTEST: done", every stage rc 0, 0 "sublet: fault" lines.
- **The figures** are read from the seven uart captures by kgread.py (this folder), independently of the board lane's
  grader.

| boot | seal | image | uart sha256 (first 16) | gcc train01 (s) | imagick run (s) | imagick val (s) | .s |
|---|---|---|---|---:|---:|---:|---|
| K0 | b42c8c644 | G-LSHOFFL-K | 25076754f6effcca | 1,928.02 | 11.23 | 5.43 | REF |
| OFF1 | N | G-LSHOFFL-K | 5bd0fd074468b37d | 1,928.42 | 11.24 | 5.44 | REF |
| ON1 | N | G-CRVCBN-K | 287607e490c36637 | 1,885.25 | 11.23 | 5.43 | REF |
| OFF2 | N | G-LSHOFFL-K | f6290e2e5dfd8af8 | 1,927.23 | 11.23 | 5.42 | REF |
| ON2 | N | G-CRVCBN-K | 900533450aec0f59 | 1,885.52 | 11.23 | 5.42 | REF |
| OFF3 | N | G-LSHOFFL-K | 29e63b5dd13a84ab | 1,927.07 | 11.23 | 5.43 | REF |
| ON3 | N | G-CRVCBN-K | 772dd244972c70cf | 1,885.01 | 11.23 | 5.43 | REF |

- t = up1 − up0 on each stage's @@SPEC-END line.
- REF: the one `.s` hash line in gcc's block equals c786c07f51d56232, SPEC's train01 reference.

## The rule

| | reading | bar | |
|---|---|---|---|
| 1a. max(ON) < min(OFF) − 0.02 s | 1,885.52 | < 1,927.05 | holds |
| 1b. −Δ ≥ 1 % of mean(OFF) | −Δ = 42.313 s (mean OFF 1,927.573, mean ON 1,885.260) | ≥ 19.276 s | holds |
| 2. imagick Δ ≤ 0.0005 × mean(OFF) + range(OFF) + 0.02 s | −0.003 s | ≤ 0.036 s | holds |
| 3. \|val Δ\| ≤ range(val, OFF) + 0.02 s | 0.003 s | ≤ 0.040 s | holds |
| 4. every .s equals the reference | 7 of 7 | | holds |

- OFF ranges over 1.35 s and ON over 0.51 s.

**Verdict: GO on train01.**

**The seal control:** mean(OFF on N) − t(K0) = −0.447 s (−0.023 %), against a prediction of ±0.5 %. K0 is a single
reading. imagick is +0.003 s and val −0.000 s.

## The CRVC predicates (logged, not gated)

- **K0 on b42c8c644:** K0's predicate holds. The board lane's check printed "CRVCMIS K0 HOLDS".
  - The capture reads `@@CRVCMIS rc=2` and "CRVC image refused".
  - No image binds in the CRVC mode, and no FWCRVC redirect line appears.
- **All six on N:** N's predicate holds ("CRVCMIS N HOLDS" on each).
  - The boot probe reads "the CRVC mode is present".
  - Inside the window, there is exactly one `FWCRVC redirect=1 emulate-u=0` and `@@CRVCMIS rc=135`.
- **Which images bind in the CRVC mode:**
  - ON boots: cpugcc_r, imagick_r and crvcmis.dom, so the measured binaries ran in the mode.
  - OFF boots: only crvcmis.dom, the flagged control.

## The board lane's two graders

- **The board lane's v2** (b976d288, the binding grader) reads `B5B2-SPECCHAIN C=ok B5TL1-502.gcc_r=PASS
  B5TL1-538.imagick_r=PASS done=yes` on all seven boots. That is Amendment 1's grade line.
- **v1** (4fa95eaf, run beside it) reads gcc MISS on ON1, ON2 and ON3, and PASS on the rest.
- **What v1 missed:** in the ON boots a TRAPTEST tick (1,966.81 s in ON1) lands inside gcc's @@SPEC-FILE dump. That
  happens because ON's gcc ends about 42 s sooner, so the tick falls in the dump instead of the run. v2 removes the one
  interleaved line ("INBAND B5TL1-502.gcc_r: 1 interleaved line(s) removed").
- The .s hash line itself is intact and equals the reference on every boot (above), so rule 4 does not depend on which
  grader reads it.

## Addendum (2026-12-05): the same pair on nb-full 8b8bb0ae8

nb campaign Amendment 1 ran G-LSHOFFL-K then G-CRVCBN-K once each on nb-full (board 1, session nfP2). Its CR1, ON faster
than OFF on gcc train01 by 1.0-3.5 %, holds: 1,797.59 s against 1,772.33 s, −25.26 s (−1.405 %). Every output equals the
reference, and both boots pass the CRVC read gate. It is one boot per image, on a seal with 64-byte I$ lines; this kit
read −2.195 % from three boots per image on seal N, which has 16-byte lines. The rows, captures and reader are in
crvc-agp-gtr's RESULTS.

## What this does not show

- The fetch saving on Line B's train01 was not measured, so the share of it that silicon realises is not computed.
  P1's twin read 14.88 % on train01; Line B's t1.c read 9.068 %.
- Placement: CRVCB's gcc is a different layout from LSHOFFL's, and gcc was never relinked on train01. The reading is
  "CRVC, its layout included", as the stage-2 kit's gcc row is.
- Any stage other than gcc train01 and imagick, or perlbench's full test.
- Stage 2 replacing the campaign seal: N has not run the qualification kits.
