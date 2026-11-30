# Stage 2's x264 bracket on the seal N: results (2026-11-30)

Pre-registration: PREREG.md, d3cf62ccd327, and Amendment 1, a9d7b41313aa (x264's run is about 32,840 s on silicon).
Both were pushed before the first X boot.

**x264 does not read worse with CRVC on N: no worse HOLDS.**
- **The difference:** Δ = -257.41 s (-0.784 %) against the threshold of +23.28 s.
- **The reduction** is larger than the threshold, so it is reported, but **as "indistinguishable from placement", not
  as a gain**: x264 has no placement control, and the pre-registration fixed that reading in advance.
- **r = 0.363,** near the top of the band [0, 0.37]. It is twice gcc's 0.179, and perlbench read about 0.
- **The controls:** the drift control holds, outputs are equal across the three boots, and the firmware control held
  on all three.
- **The GO verdict is not reopened.** It could not be: x264's band is under 1 %.

## The session

x264n-20261128T0828, on board 3, run by the board lane. Its orchestrator, orch-x264n.sh 49886e91e6b19a33, gated on
d3cf62ccd327's boot line. The crossed C10 control BLOCKED before booking, as required.

| step | image | uart sha256 | RUN END | readback |
|---|---|---|---|---|
| FLASH-N | 796af23d9 | | 2026-11-28T20:16:48Z | 796af23d9 RESIDENT, the seal's name |
| X-OFF | X-LSHOFFL-K (ce7c46d2…) | 9c47e99103afb945 | 2026-11-29T06:22:14Z, rc=0 | 796af23d9 |
| X-ON | X-CRVCBN-K (5effe596…) | d5f6131258abb041 | 2026-11-29T16:22:50Z, rc=0 | 796af23d9 |
| X-OFF2 | X-LSHOFFL-K | 5a2b22b74fd9f3c6 | 2026-11-30T02:27:48Z, rc=0 | 796af23d9 |
| FLASH-BACK | b42c8c644 | | 2026-11-30T02:30:01Z | b42c8c644 RESIDENT |

- **First attempts:** every boot read on its first attempt, with no retry and no stop. X-OFF was the size proof on N.
- **This lane read every number below from the captures,** after checking each sha256 against the board lane's row.
  - The board lane's readout (x264n-read.py fa9dfe4f6108ca58) agrees to the hundredth.
- No capture has a "sublet: fault" line.
- x264_r binds in the CRVC mode in X-ON (the console line and its dmesg copy) and in neither OFF boot.

## The reading

t is up1 - up0 on the x264 stage's SPEC-END lines, in seconds.

| boot | t_gen (ldecod) | t_run (x264_r) |
|---|---:|---:|
| X-OFF | 2,058.35 | 32,837.63 |
| X-ON | 2,057.82 | 32,583.64 |
| X-OFF2 | 2,056.84 | 32,844.47 |

- **The run phase:**
  - B = |32,844.47 - 32,837.63| = 6.84 s, and mean(OFF) = 32,841.05 s.
  - Δ = 32,583.64 - 32,841.05 = **-257.41 s (-0.784 %)**.
- **No worse:** Δ ≤ 0.0005 × mean + B + 0.02 = 23.28 s. **HOLDS.**
- **A reduction:** -Δ = 257.41 > 23.28 s, so it is reported as "a reduction indistinguishable from placement". It is
  not attributed to CRVC.
- **r** = (257.41 / 32,841.05) / 0.02162 = **0.363**.
- **The drift control:** t_gen(X-ON) = 2,057.82 s, inside [2,055.79, 2,059.40] (the OFF gens ± q, q = 1.05 s). **It
  holds.**
- **Outputs:** the hash block, sorted, with tick lines and log.dec removed, is 14 files. It is equal across all three
  boots.
- **crvcmis, on each of the three boots:** exactly one `FWCRVC redirect=1 emulate-u=0`, `@@CRVCMIS rc=135`, "binds in
  the CRVC mode", no "no trap", the banner before Linux, and no FWCRVC line inside the x264 stage. **It holds on all
  three.**

## Predictions

1. **No worse holds: HOLDS.**
2. **Δ lies in [-263, 0] s: HOLDS,** at -257.41 s.
   - **The point prediction, "-Δ below 127 s, so r below gcc's": REFUTED.** It read 257 s, r = 0.363, twice gcc's and
     at the band's top.
3. **crvcmis holds on all three boots: HOLDS.**
4. **Outputs equal across the three boots: HOLDS.**

## What it does and does not decide

- **For stage 2:**
  - The GO is unchanged: gcc carries it, and x264 cannot be a GO stage.
  - x264 adds that the seal reads no worse on a four-hour stage. It also shows the largest r of any stage read so far,
    which is not attributable.
  - The lead's question, whether to adopt the seal, now has gcc -1.6 %, x264 -0.8 % (not attributed), perlbench, imagick
    and nab flat, and no detected seal cost.
- **Both arms carry x264's word-size defect** (tests/x264-word-size, 48218363baac). Their bit writer runs the branch
  written for 32-bit words, and their stream is invalid H.264.
  - The defect is the same in both, so the comparison is internally fair.
  - But it is a comparison of the defective build. With the port fixed, both arms' bit writers change.
- **Not shown:**
  - which part of x264 the -257 s comes from: CRVC's fetch saving, or the placement that every CRVC relink also
    changes;
  - a placement control for x264;
  - the seal's own cost on x264 (no X boot on b42c8c644 under K).
