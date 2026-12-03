# b5b2-x264w-2026-12-01: results

Pre-registration: PREREG.md (this folder), 2637df8901b4, with Amendment 1 (b899647900d2), both pushed before any run reading.

## Correction to Amendment 1

Amendment 1 says CS run 1 "started 12:11Z". That is the session name's stamp (xwCS1-b3-20261201T1211). Board 3 was
flashed to 14f2ef81a at 15:05:30Z and boot 01 started at 15:05:35Z (the board lane's relay; run.log agrees). Nothing
else in the amendment depends on the time.

## The boots

| row | session / boot | board | resident | image | uart sha256 | grader | stream | gen (s) | run (s) |
|---|---|---|---|---|---|---|---|---:|---:|
| CS run 1 | xwCS1-b3-20261201T1211-01-CS-x264w-r1 | 3 | 14f2ef81a | dfc7be84f6ad5855 | 8e888290eb2b50cf | PASS 7/7, C=ok, done=yes | eddbb3318627f3b0 | 2,056.52 | 32,658.41 |
| CF run 1 | xwCF1-b3-20261201T1211-01-CF-x264w-r1 | 3 | b42c8c644 | c38c9680ed7fdb66 | dd4e42d4c39a6413 | PASS 7/7, C=ok, done=yes | eddbb3318627f3b0 | 2,057.49 | 32,790.69 |
| CF run 2 | xwCF2-b2-20261201T1613-01-CF-x264w-r2 | 2 | b42c8c644 | c38c9680ed7fdb66 | 23c9a5cc38ed4e07 | PASS 7/7, C=ok, done=yes | eddbb3318627f3b0 | 2,056.43 | 32,782.93 |
| CS run 2 | xwCS2-b1-20261201T1242-01-CS-x264w-r2 | 1 | 14f2ef81a | dfc7be84f6ad5855 | 6ede0e9e52d883ff | PASS 7/7, C=ok, done=yes | eddbb3318627f3b0 | 2,055.96 | 32,676.90 |
| CF run 3 | xwCF3-b1-20261201T1613-01-CF-x264w-r3 | 1 | b42c8c644 | c38c9680ed7fdb66 | fb655c9f0a2bc3a8 | PASS 7/7, C=ok, done=yes | eddbb3318627f3b0 | 2,056.98 | 32,804.05 |
| CS run 3 | xwCS3-b3-20261201T1613-01-CS-x264w-r3 | 3 | 14f2ef81a | dfc7be84f6ad5855 | b542dacdb54c5f1b | PASS 7/7, C=ok, done=yes | eddbb3318627f3b0 | 2,056.22 | 32,690.24 |

- Six boots, three per seal, every one READ; none VOID. Each uart sha256 was checked against the board lane's relay and
  each run.log names the row's image and the resident seal.
- Grader: grade-spec-chain-v2-x264w.py, e2c34cbb3ae243bc, run by this lane on each capture.
- Every boot listed: smoke.dom rc=7, QSTEP rc=0, gen and run rc 0, 0 "sublet: fault" lines.
- On every boot listed the grader removed 9 interleaved console lines from the stage's output (its INBAND line) and
  reads 7/7 after that.

## Predictions graded

1. **7/7 with Plain's stream:** all six boots HOLD.
2. **Drift control (gen within the seal's band):** CS run 1, 2,056.52 s in [2,055.00, 2,057.33]: HOLDS.
   - CF run 1, 2,057.49 s in [2,055.43, 2,057.88]: HOLDS.
   - CF run 2, 2,056.43 s in [2,055.43, 2,057.88]: HOLDS.
   - CS run 2, 2,055.96 s in [2,055.00, 2,057.33]: HOLDS.
   - CF run 3 (board 1), 2,056.98 s in [2,055.43, 2,057.88]: HOLDS.
   - CS run 3 (board 3), 2,056.22 s in [2,055.00, 2,057.33]: HOLDS.
3. **Run |Δ| ≤ 1.0 % against x264b on the same seal:**
   - CS run 1, cross-board (board 3 against board 1's 32,726.66 s): −68.25 s, −0.209 %: HOLDS.
   - CF run 1 (board 3) against 32,819.30 s, the registered mean of boards 2-3: −28.61 s, −0.087 %: HOLDS. Against
     board 3's own two x264b readings (mean 32,820.75 s) it is −0.092 %.
   - CF run 2 (board 2) against 32,819.30 s, the registered mean of boards 2-3: −36.37 s, −0.111 %: HOLDS. Against
     board 2's own x264b reading (32,816.41 s) it is −0.102 %.
   - CS run 2, same board (board 1): −49.76 s, −0.152 %: HOLDS.
   - CF run 3, cross-board (board 1 against 32,819.30 s, the registered mean of boards 2-3): −15.25 s, −0.046 %:
     HOLDS. No CF x264b reading exists on board 1.
   - CS run 3, cross-board (board 3 against board 1's 32,726.66 s): −36.42 s, −0.111 %: HOLDS.
4. **Full against +Spatial (no value was predicted):** +Spatial is faster on x264w, by 117.37 s (−0.358 %).

   | seal | runs (board) | mean run (s) | range (s) | mean gen (s) |
   |---|---|---:|---:|---:|
   | Full, b42c8c644 | 32,790.69 (3), 32,782.93 (2), 32,804.05 (1) | 32,792.56 | 21.12 | 2,056.97 |
   | +Spatial, 14f2ef81a | 32,658.41 (3), 32,676.90 (1), 32,690.24 (3) | 32,675.18 | 31.83 | 2,056.23 |

   - **Every +Spatial run is below every Full run:** max(CS) 32,690.24 < min(CF) 32,782.93.
   - **Same board, where one board ran both:**
     - board 3: mean(CS runs 1 and 3) − CF run 1 = −116.37 s (−0.355 %);
     - board 1: CS run 2 − CF run 3 = −127.15 s (−0.388 %).
     Both agree with the cross-board means.
   - **Against x264b:** the superseded x264b rows read the same sign, −92.64 s (−0.282 %).
   - **The drift control does not explain it:** the two seals' mean gen times differ by 0.73 s.
   - **Not attributed here:** this folder does not explain why +Spatial runs x264 faster than Full. The superseded
     x264b rows showed the same.

## What this does not show

- Anything about x264's protection; its time effect beyond these rows.
- Placement's share of any difference from x264b. The placement band (measurements doc) stands beside these rows.
