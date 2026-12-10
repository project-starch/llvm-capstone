# b5b2-vc4kgtr-2026-12-10: the counters behind vc4k's gcc train01 gain (RESULTS)

Runtime lane, 2026-12-11. PREREG d5dea704dec3. Board 1, timer (c), one HPM gcc train01 boot on vc4k e4040462f; READ,
HPM rc 0, output PASS. The nb-full side is sstchpm's HPMcF-gtr boot of 2026-12-09 (board 1), the reference the
PREREG names. Files: `$CAPSTONE_HDD/vc4kab/run/gtr-b1-20261210T1315-01-HPMcF-gtr-B.hpm.txt` and
`$CAPSTONE_HDD/sstchpm/run/F-b1-20261209T1258-04-HPMcF-gtr.hpm.txt`, gcc_r window.

| counter | nb-full | vc4k | vc4k / nb-full |
|---|---|---|---|
| cycles | 44,633,620,821 | 44,424,959,824 | Δc **−0.467 %** |
| instret | 13,128,508,697 | 13,127,588,445 | 0.99993 |
| ev23 | 5,777,873 | 1,394,550 | r23 **0.2414** |
| ev29 | 3,077,754 | 1,154,635 | 0.375 |
| ev30 | 95,697,948 | 32,247,916 | 0.337 |

- **Precondition** Δc in [−0.9 %, −0.3 %]: −0.467 %, PASS.
- **k = Δcycles / Δev23** = 208,660,997 / 4,383,323 = **47.6** cycles per removed miss.
- **Outcome H1** (r23 ≤ 0.25 and k in [30, 80]). r23 is 0.009 under the 0.25 edge, which is stated rather than
  rounded.
- **Two further points from rtl's grading (land/rtl-vc4k 67c13b53617f):**
  - Walk cycles fall by about 63.5 M, 30 % of the 208.7 M removed.
  - The timed gain (−0.55 %, vc4kab N = 3) exceeds the HPM window's −0.467 % by about 0.1 point. That share is
    recorded as cross-day or outside the window.
- **Caveat (PREREG):** the two sides were booted on different days. vc4khpm's nb-full ev23 repeat within 0.002 % across
  days is the evidence that this footing is stable.
