# b5b2-libc-2027-01-02: the C library with the application's Capstone options, and aligned function entries on both arms (PREREG)

Runtime lane, 2027-01-02. Written and pushed before any boot of this kit. Part of the performance round the lead asked for on 2027-01-01. Builds and twins
are the compiler lane's.

## Why

- Full's C library, malloc included, is compiled at -O1 like Plain's, but without the Capstone code-generation options the SPEC programs get (direct calls,
  auipcgp, shrinkto for globals and others). perl's test.pl executes 10.7 % more instructions on Full than on Plain, and 45 % of that gap is in the allocator.
- A reviewed allocator change of November (trap-route patch 0015: calloc's zero check before the object is issued, an inline unlock test) is on dev but never
  reached the measured SDK.
- gcc with reordered functions crashed on silicon at a function whose first 4-byte instruction straddles two pages (b5b2-tlbhpm, Amendments 5-9; cause open).
  `-mllvm -align-all-functions=2` removes such entries. It is applied to **both arms** here.

## Arms

| arm | build |
|---|---|
| LPFAL (Full control) | the Optimized natives plus the alignment flag |
| L3AL (Full, the libc arm) | LPFAL with the libc rebuilt at the same -O1 with the application's Capstone options and Plain's section flags, plus 0015 |
| PLMA (Plain) | the Plain natives plus the alignment flag |

- The flag cannot change either arm's libc or the Capstone runtime: they hold no compressed instructions, and the rebuilt objects are byte-identical.
- Every image has no function entry at 2 mod 4 and none at page offset 0xffe (fentry.py).
- **Safety, on the twin:** with both changes, 18 heap cases (overflow, use after free, double free, interior free, stale realloc) give the current libc's verdict
  and fault cause. A libc whose free does not end lifetimes and one that issues objects 16 bytes too large both fail (c4/lp64d/heapq/RESULTS.txt).
- **Parity debt:** 0015's inline unlock test is generic, and Plain would gain under 0.1 % of test.pl's instructions from it. PLMA does not have it. Before any
  adoption Plain gets it too, and its effect is measured or bounded.

| image | sha256 | bytes |
|---|---|---|
| CF-SC-LPFAL-gtr | 154e2434ed76883c696b036da0ce48f6d3dee1f83ff5610f056dd03689ac35aa | 21662216 |
| CF-SC-LPFAL-ft | af92548bffcb59f4ecb80b97c8d432723a918186524d21ba3b2e13a6135acf35 | 21662216 |
| CF-SC-LPFAL-g2i | 35cd583620a9dffd098afe5367f127d0f6093f9ccadeeb697cf6c2fc520e99b7 | 17467912 |
| CF-SC-L3AL-gtr | 472e189ceb6ae659c8927c8e86cf2bd00581f96222495305913f54209ab6cb12 | 21662216 |
| CF-SC-L3AL-ft | 0a00adda777b3107f5229d6b5fdfe0a4e3126161d08c14e933471d458effaa8b | 21662216 |
| CF-SC-L3AL-g2i | d6241ca426a6d812a4dfd75cb434f55db7a1189d2e996d1a05a4427c9894d4e2 | 17467912 |
| PLM-SC-PLMA-gtr | 53a57d3b7ff4e149703a408517d031100b123539e9885d33d7c953f503447be2 | 21661704 |
| PLM-SC-PLMA-ft | 3322bcab3f67f0fda4036d2e429c46d2bd8323dec2dafbb63a6d15b1367980df | 21661704 |
| PLM-SC-PLMA-g2i | d70e23b087a60623886a493f82f44a204cbe9211265c37d42acdc25394c284f6 | 17467400 |

Seals: Full vc4k e4040462f, Plain nb-plain 02aef4d75. (c) DTBs as in the Optimized campaign.

## Gate before arming

A payload boots only after the compiler lane's twin grade for it is PASS (alcheck.py). The arming commit of this branch records the grades.

## Runs (`orch-lc.sh`; gates, void rules and graders as the Optimized campaign's)

- gcc train01 and imagick: A C C A A C per pair on one board (A = LPFAL, C = L3AL), N = 3. perl full test: A and C, N = 3 each, board-constant pairs.
- Plain: PLMA on gcc train01, imagick and the perl full test, N = 3, on one board.
- Boards are named when armed. Board 1 takes one boot per flash (b5b2-tlbhpm, Amendment 7).

## Reading rules

- **The libc arm:** l = L3AL / LPFAL per stage, ratio of means. It is a lever for a stage if l <= 0.997, every output PASSes and its spread is at most twice
  the control's. It is proposed for the Full configuration if it is a lever on perl or gcc and no stage reads above 1.003.
- **The alignment flag:** a_F = LPFAL / the Optimized Full mean, a_P = PLMA / the Optimized Plain mean. Both are placement changes and are reported as such.
  The flag's effect on Full/Plain is a_F / a_P.
- **New Full/Plain** for a stage is L3AL / PLMA, never L3AL against an unaligned Plain.
- **Any crash or wrong output** ends this kit's use of the image, and goes to b5b2-tlbhpm's crash record.

## Predictions (before any boot)

| quantity | prediction | basis |
|---|---|---|
| l, perl full test | [0.965, 0.995] | L1 alone -1.48 % of test.pl's instructions on the twin; perl's time moves with placement |
| l, gcc train01 | [0.985, 1.000] | the allocator is about 20 % of gcc's 9.8 % gap |
| l, imagick | [0.99, 1.005] | few allocations |
| a_F / a_P | [0.985, 1.015] | placement |

## Does not establish

- mcf, lbm, nab, xz and x264; +Spatial; the share of 0015 alone. A cure for the crash.

## Amendment 1 (2027-01-02, before any boot): twin grades and boards

- **Twins, compiler lane, each from the payload's own Image, graded by alcheck.py, read at source by this lane:** CF-SC-LPFAL-gtr, CF-SC-L3AL-gtr, PLM-SC-PLMA-gtr,
  CF-SC-LPFAL-g2i, CF-SC-L3AL-g2i and PLM-SC-PLMA-g2i: PASS. The three perl full-test twins are still running, and no ft image boots before its grade.
- **Board 1, Full** (`chain-lc.sh`, one boot per flash, stops at a failed start): gcc train01 LPFAL, L3AL, L3AL, LPFAL, LPFAL, L3AL, then imagick in the same order.
- **Board 3, Plain** (`orch-lc.sh`), after b5b2-tlbhpm's PCG session: PLMA on gcc train01 three times, then on imagick three times.
- **The crash that motivated the alignment is explained in simulation** (rtl lane, 2027-01-02): stock CVA6 can lose the page fault of a fetch that jumps to the last
  two bytes of an unmapped page. Aligned entries avoid it. Both arms carry the same logic.

## Amendment 2 (2027-01-02, before any perl full-test boot): perl's twins and boards

- **Twins PASS, read at source:** CF-SC-LPFAL-ft, CF-SC-L3AL-ft, and PLM-SC-PLMA-ft on its corrected grade. (The grader knew only Full's reference hash for test.out at
  first; Plain's output equals SPEC's own, as on the board in December.)
- **First pair on board 2:** LPFAL then L3AL, after b5b2-strad. **Plain's first run on board 3:** PLMA, after b5b2-strad.
- The remaining runs, up to N = 3 per arm, are armed after these. If a later build replaces L3AL before that, the pair is reported at its N and not completed.

## Amendment 3 (2027-01-02, before any boot of these images): the combined arm, without and with the fast kernel copy

- **L4AL (Full)** = L3AL plus the compiler lane's write-first allocator: the mapping table's home slot and a new group's metadata are written before they are
  read, so a fresh page takes one fault and not two. No check is removed. On the twin perl's full test takes 499,772 faults against 597,928. All mapping-reuse
  cases and the mutant read as before (compiler/heap-writefirst 2764ccf5ac46).
- **FCL4 (Full)** = the same natives on the kernel of b5b2-fcopy (`uaccess-block-copy.patch`). It measures the sum of the software changes of this round.
- **L3AL is not booted on the perl full test.** L4AL takes its place, as Amendment 2 allows. b2-LCft was withdrawn while it waited, before any boot, and its
  control LPFAL was armed alone (b2-LCfta).

| image | sha256 | bytes |
|---|---|---|
| CF-SC-L4AL-ft | 2973d9cf5a6e7643509b8b71ade7bcfd144655a7c91a9b45e32aafbb3556ff76 | 21662216 |
| CF-SC-L4AL-gtr | 3974cc5934e26525d0c70795e8116e3d6f17e14387ab3085b68945135c7ba838 | 21662216 |
| CF-SC-L4AL-g2i | 5dffde34e0928c1bbca305a81257041d915a5df8aadde7addd2cb49cd7bf5486 | 17467912 |
| FCL4-ft | b5512baa200720274d994d4a32da07ed490c240124c6790c25cb031749d304fa | 21662216 |
| FCL4-gtr | b677a2c18bee19461d73affe68b82d8023f9e8446e20f22680c12837752f2afe | 21662216 |
| FCL4-g2i | 0ffd0f16afa7d84fd7b7e3681199513f95ca9f2c9b1e1b0e0ea14559030e41ff | 17467912 |

- **Gate:** as above, each image only after its own twin grade is PASS.
- **Runs (`orch-l4.sh`, groups d = L4AL, e = FCL4):** board 2, perl full test, after LPFAL: L4AL, then FCL4. Then more rounds of the three, in rotated order, to
  N = 3. Board 1 (`chain-l4.sh`, one boot per flash), after the L3AL pairs: FCL4 on gcc train01 and imagick, N = 3, read against that board's LPFAL.
- **Parity:** the kernel copy is generic. Before any adoption Plain gets the same kernel change, the inline unlock test, and its own measurement. Until then
  FCL4 / LPFAL is a Full-side speed-up and is **not** quoted as a Full/Plain gain.
- **Rules:** the lever rule above, applied to L4AL / LPFAL, FCL4 / L4AL (perl) and FCL4 / LPFAL.

| quantity | prediction | basis |
|---|---|---|
| L4AL / LPFAL, perl full test | [0.970, 0.995] | libc -1.9 % of user instructions; 98,156 faults at 15-25 k cycles are 0.5-0.9 % |
| FCL4 / L4AL, perl full test | [0.985, 1.003] | not modelled |
| FCL4 / LPFAL, gcc train01 | [0.985, 0.999] | L3AL's first two readings are 0.4 % below LPFAL's first |
| FCL4 / LPFAL, imagick | [0.960, 0.985] | the copy alone is -2.8 % |

## Amendment 4 (2027-01-02, before any boot of these images): Plain's final arm, and a correction on parity

- **Correction to Amendment 3.** It said the kernel copy is generic and Plain must get it too. That is wrong. The patch changes only Full's own routine
  (`kernel/sublet/uaccess-asm.S`). Plain already runs Linux's unrolled and shifting copy, as b5b2-fcopy's PREREG says. There is no parity debt on the copy.
- **The one parity debt is the inline unlock test, and it is paid here:** PLMULA (Plain) = PLMA linked against the matched musl with that test. Every application
  object is byte-identical to PLMA's. No function entry is at 2 mod 4.
- **New Full/Plain** for a stage is therefore FCL4 / PLMULA, N = 3 on each side. It is a candidate configuration and not the Optimized one.

| image | sha256 | bytes |
|---|---|---|
| PLM-SC-PLMULA-ft | eb01ad020a1c429b0b3d2d04360ae95b00ffbadabe94750945b696a8eede0b74 | 21661704 |
| PLM-SC-PLMULA-gtr | 9f85d4893c5403ee69fb7fe2646bcc1752048d6d86ae91ed1216ea24abeff087 | 21661704 |
| PLM-SC-PLMULA-g2i | eeb5bb19f84c9d05178c1b6a4b6aca6424b811f3e7a6069808534f576535c340 | 17467400 |

- **Gate:** each image only after its own twin grade is PASS. **Runs (`orch-l5.sh`, groups uF uG uI):** board 3. uF takes the place of PLMA's waiting perl run if its
  twin passes in time; otherwise PLMA's run stands and uF follows.
- **Prediction:** PLMULA / PLMA in [0.995, 1.003] on each stage.

## Amendment 5 (2027-01-02, before any boot of these images): compressed capability code on top

- **CRVC-L5AL (Full)** = L4AL's natives with the compiler lane's compressed capability code (`+cap-crvc`) in the application only. libc, runtime and every other
  flag are L4AL's. .text: gcc -9.53 %, perl -8.11 %, imagick -6.14 %. The seal e4040462f already decodes it. Plain needs nothing for it: its application code is
  compressed already.
- **Differences from FCL4:** the compressed code; five kernel files that switch the mode on per process; the firmware build with the mode's redirect; one extra
  control stage (K-crvcmis, under 1 s) after the SPEC stage. Same DTB, same kernel configuration, same fast copy.

| image | sha256 | bytes |
|---|---|---|
| CRVC-SC-L5AL-gtr | 5f887f4148630c3ee465ad8df02f6979cd0d528e4b18b2ac8879e2ded3e376ea | 21662216 |
| CRVC-SC-L5AL-g2i | f646cd2b5083f350b2286508de45aa9c0e980772c168dfafc1c47c89a066b2e5 | 17467912 |
| CRVC-SC-L5AL-ft | 6eeff7b5103a688fb3653cc2d63d91dee6243320f900d8da94d5cbb88eef17b4 | 21662216 |

- **Gate:** each image only after its twin passes k1check.py, and gcc and perl also only after the page trace of that image shows no exposed entry (the trace that
  the other images passed). **Runs (`orch-l6.sh`, `chain-l6.sh`, groups fG fF fI):** board 1, gcc train01 and imagick, N = 3, after FCL4's; board 2, the perl full test.
- **A reading needs** everything above plus k1check.py PASS on the board's console.
- **Rule:** the lever rule above for CRVC-L5AL / FCL4, per stage, on the same board. Whether it joins the main configuration is the lead's decision.

| quantity | prediction | basis |
|---|---|---|
| CRVC-L5AL / FCL4, gcc train01 | [0.980, 0.995] | -1.41 % on the December seal, N = 1 |
| CRVC-L5AL / FCL4, perl full test | [0.980, 1.000] | 8 % less code; 22.9 L1I misses per 1,000 instructions |
| CRVC-L5AL / FCL4, imagick | [0.990, 1.005] | flat in December |

## Amendment 6 (2027-01-02, before any perl full-test boot of CRVC-L5AL): the CRVC / FCL4 perl pairs on board 1 as well

- **Read so far on board 1, N = 3 each:** CRVC-L5AL gcc train01 1677.94, 1677.97, 1678.37 s and imagick 10.38, 10.38, 10.38 s; all PASS, k1check.py PASS on every
  boot. Against FCL4's means (1702.23 s, 10.353 s) that is 0.9858 and 1.0026.
- **Added:** board 1 runs the perl full test as pairs on one board, CRVC-SC-L5AL-ft then FCL4-ft, three times (`chain-l6.sh`, groups fF eF fF eF fF eF). Images,
  gates, bounds and graders are Amendment 5's and Amendment 3's, unchanged. Board 2's queue stays as armed.
- **Reading:** CRVC-L5AL / FCL4 on perl is the ratio of means over board 1's own pairs. Board 2's readings of the same images are reported beside it and not pooled.
- **Prediction:** unchanged, [0.980, 1.000].

## Amendment 7 (2027-01-02, before any boot of these images): the five remaining stages, so that the 8-stage Full/Plain is measured

- **Why:** gcc, perl and imagick have the candidate configuration on both arms. mcf, xz, nab, lbm and x264 have only Optimized's readings, and the candidate's geomean
  fills them in from there. These images remove that.
- **Images** (compiler lane): the three arms' own recipes, flags and libraries with no per-stage exception. Each overlay differs from the measured one in the listed
  natives only. g1b = lbm, nab, xz, mcf in that order. CRVC adds the K-crvcmis control stage at the end.

| image | sha256 | bytes |
|---|---|---|
| FCL4-g1b | 3534797cb301b413c6abf40da47afbe43a63dd14c78a355f349fea8086b339b9 | 19565064 |
| FCL4-x264 | 0fee3380ab3ed8714615d6f3a84fb0c5fa4c9ce164619d9b4c4e131f53bd65e5 | 21662216 |
| CRVC-SC-L5AL-g1b | 67a4d6561227660ed116330be54da6a7ab1d00691908fc8a7c64c44b05e8d111 | 19565064 |
| CRVC-SC-L5AL-x264 | 4031c97dfd343633efb46d1b0a133dbcab781441428fe56c43e2f9ed9465cebd | 21662216 |
| PLM-SC-PLMULA-g1b | 9b8fb41c12d36a2b2f2e13dfe14caeb7e75e9e3354cb7360c2378a7737673931 | 19564552 |
| PLM-SC-PLMULA-x264 | 0f999d60a776dd8fc16e71a8273f0e89e758e32c595f9be1adf841100594752e | 21661704 |

- **Gate:** each image only after its own twin grade is PASS. CRVC images also only after their exposure trace shows no exposed entry.
- **Runs (`orch-l7.sh`, `chain-l7.sh`; suffix M = g1b, X = x264; groups eM eX fM fX uM uX):** Plain on board 3, Full on board 1 or 2, N = 3 for g1b. x264 takes 8.4 h
  per run, so it is read at N = 1 per arm first and repeated only if a ratio to Optimized lies outside [0.995, 1.005].
- **A reading needs** every output PASS. CRVC also needs k1check.py PASS and each of the group's natives bound in the CRVC mode.
- **No aligned control exists for these five** (LPFAL and PLMA have mcf alone, and only for the twin). So a ratio to Optimized is the sum of alignment, libc,
  allocator and kernel copy, and is not split.
- **Rule:** the lever rule per stage. A stage where CRVC-L5AL / FCL4 reads above 1.003 is reported as a loss for CRVC.

| quantity | prediction | basis |
|---|---|---|
| FCL4 / Optimized Full: mcf, lbm, nab, xz, x264 | [0.990, 1.005] each | the hot loops are the same code; few faults, few kernel copies |
| PLMULA / Optimized Plain: each of the five | [0.997, 1.005] | gcc 0.9993, perl 1.0032 |
| CRVC-L5AL / FCL4: each of the five | [0.993, 1.004] | small programs, few L1I misses |
| Full/Plain, mcf | [1.27, 1.30] | 1.289 on Optimized; no lever of this round touches its data layout |

## Amendment 8 (2027-01-02, before any boot of an x264 image of this kit): Full's two x264 images are replaced

- **Withdrawn, never booted:** FCL4-x264 and CRVC-SC-L5AL-x264 of Amendment 7. They were built from the stock x264 source. Every measured Full x264 of this campaign
  is x264w, whose one source difference is WORD_SIZE = sizeof(intptr_t) in osdep.h (b5b2-x264w-2026-12-01). Without it the program writes a malformed stream on
  16-byte pointers, and the twin of FCL4-x264 failed on exactly that (BuckBunny_New.264 = 0e453c44).
- **Replacements:** the same arms with x264w's osdep.h. The same replay with the stock header reproduces the withdrawn L4AL native byte for byte.

| image | sha256 | bytes |
|---|---|---|
| FCL4-x264w | c4746f5b106afa947aefa2d6ff9e88ad6a4686f2f9dddde1ad1ace28c6a230a7 | 21662216 |
| CRVC-SC-L5AL-x264w | deb9c2549617ab6640e733763025af45157bffc257752cd5727d555393aad253 | 21662216 |

- Plain's PLM-SC-PLMULA-x264 stands: the measured Plain x264 is built from the stock source, and its twin is PASS.
- **Runs:** `orch-l8.sh` (groups eX fX); everything else in Amendment 7 is unchanged, its gates, N and predictions included.

## Amendment 9 (2027-01-03, before any boot of this image): why Plain's nab is slower in PLMULA

- **Read on 2027-01-02, N = 1:** PLM-SC-PLMULA-g1b reads nab 627.59 s, 1.0119 of Optimized Plain (620.23 s; PLM-SC-g1b read 620.18, 620.19 and 620.33 s on three
  boards). Amendment 7 predicted [0.997, 1.005]: **the prediction failed on nab.** mcf 1.0013, xz 1.0007 and lbm 0.9996 held. Full's nab did not move (FCL4 642.20 s,
  Optimized 642.32 s), so the lower Full/Plain on nab (1.023 against 1.035) comes from a slower Plain and is not counted as a narrowed gap. Until a cause is found
  both ratios are reported, and the geomean is quoted with the larger one.
- **Board-free comparison (compiler lane): no cause found.** The hot functions are the same code at shifted addresses, and no static placement measure explains 1.2 %.
- **This boot:** the two nab natives, unchanged bytes, as four stages OLD1 NEW1 NEW2 OLD2 (OLD = PLM-SC-g1b's 1d8f590910692234, NEW = PLM-SC-PLMULA-g1b's
  61b0961dc65f77f6) on the tlbhpm kit's Plain counter firmware, events 1, 2, 3, 4, 10, 15 (L1I miss, L1D miss, ITLB miss, DTLB miss, branch mispredict, fetch empty).

| image | sha256 | bytes |
|---|---|---|
| PLM-HPM-nab4 | 691dbe1a7ec67bf6e2a418a654c49a3d9ea04e29b8ddd3ee9b10998e494d2b92 | 17467400 |

- **Gate:** its twin grade is PASS (four stages, eight counter brackets). Runner `orch-l9.sh`, group nH, board 3, N = 1; reader `nab4-read.py` (sha16 d83cc66a73d3d49d).
- **Rules, in this order:**
  1. Reproduction: both NEW runs slower than both OLD runs, and the means 5 to 10 s apart. Otherwise NOT REPRODUCED, and the counters explain nothing.
  2. instret of NEW and OLD within 0.1 %. Otherwise DIFFERENT WORK.
  3. An event is named when both NEW runs exceed both OLD runs and its mean difference, at a generous price, covers at least half of the cycle difference. Prices, in
     cycles per event: mispredict 8, L1I and L1D miss 60, TLB miss 100. They are ceilings, not measurements, so a named event is consistent with being the cause and
     not proven. Fetch-empty cycles are shown and never named. No event named: UNRESOLVED, and the question is closed there.
- **Expectation, weak:** the predictor. +7.4 s is 185 M cycles, or 23 M more mispredicts at 8 cycles, on top of about 40 M in the OLD native (tlbhpm, 2027-01-01).
- **No image is chosen by this result.** PLMULA stays Plain's final arm.
