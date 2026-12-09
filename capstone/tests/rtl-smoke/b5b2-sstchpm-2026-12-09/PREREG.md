# sstchpm: timer configuration (c) on the nb seals, with hardware counters (runtime lane, 2026-12-09)

*Written and pushed before any boot. The lead, 2026-12-09: "try Sstc (c), but Capstone must not degrade". Under (c) the
DTB names `_sstc` and the kernel writes stimecmp itself, so a tick no longer traps to M-mode. On eb0eed044 (16-byte I$
lines), (c) read perlbench +3.0 % on Full, with L1I misses +54 %, and the other four stages −1.3…−1.6 % (M:8511). That
cause is unexplained. The nb seals have 64-byte I$ lines, and (c) has not run on them.*

## Arms and images

- **Images.** nbhpm's HPM images (PREREG fc3bef5351c0), with ONLY the DTB changed to `caplifive-b5b2-sstc.dtb`
  (Full, +Spatial) or `caplifive-plain-sstc.dtb` (Plain).
  - The one difference is riscv,isa "rv64imafdc" → "rv64imafdc_sstc".
  - Each overlay's file list is byte-identical to nbhpm's.
  - Full's firmware counts events 1, 2, 23, 29, 30, 31: L1I miss, L1D miss, R-43 replays, lifetime-table walks, walk
    cycles, record accesses. +Spatial and Plain keep nbhpm's sets.
- **One extra Full boot, HPMbF-mcf:** mcf alone under (b) (the base DTB), on the same firmware. It gives mcf's ev23 and
  ev29 under (b) on the same board, which rtl's Amendment 2 (land/rtl-l1d-rec 8b667d47e582) needs.
- **Boards and seals as nbhpm's:**
  - board 1: nb-full 8b8bb0ae8;
  - board 2: nb-spatial 282cbfa6b;
  - board 3: nb-plain 02aef4d75.

  Each session waits for its board's nol3ab session to end.
- **Boots:** g4mk, then g4mk again (perlbench twice, since it is the stage the condition turns on), then g2i, gtr and
  g1b. On Full, HPMbF-mcf runs last.

| image | sha256 | bytes |
|---|---|---|
| HPMcF-g4mk | 74753c1e5a58a716a83cbed0261daf2dc26628214e433287f7958ec030eac5b0 | 19565064 |
| HPMcF-g2i | 4b07eed3016f6a20d145c284eb155eb194ceee9e817ad9fff977b99f1abad50f | 17467912 |
| HPMcF-gtr | f864c1b71c73d1616e16843a5c5c6fb2da9fddbf4211bab3b235da5f98490d28 | 21662216 |
| HPMcF-g1b | d1214617594b657ec0565a80f9319498bf8bae5d053cc87910361be433f7881a | 19565064 |
| HPMbF-mcf | 52746493415bf8a928c51167afe998fefd6337073544e45a53bc94e00a394e00 | 17467912 |
| HPMcS-g4mk | f65c9a3fbb7b9db903f6e1488be3cf57bbaa7f3af830dc9db80c5258abcdeb7a | 19565064 |
| HPMcS-g2i | 2232c0f1fd81cf629a6904858e25e1bf10690ff4ee9bffed62889cabd79e2b1b | 17467912 |
| HPMcS-gtr | c54c4f33bd978a614018902ece2add538d07c3a5b609ef3f34b465132ad0147d | 21662216 |
| HPMcS-g1b | c212fd1d0f0bf846c854ebd6ada051e5ccb06ac2c8b2e61e648bae235dc65d40 | 19565064 |
| HPMcP-g4mk | 76c790ddb906b5d8cc604dcc39b97bbe9be47bb1ca32a0380ccd6697c3ba975d | 19564552 |
| HPMcP-g2i | 34eb271c6de7d5cee64021256a29f0e85575d723ba0b75104bb3179307678574 | 17467400 |
| HPMcP-gtr | 2af4d5f29c8b101f332752540bacc80e99bfca392737711441a2c239c038de7e | 21661704 |
| HPMcP-g1b | 88a8353735d8f88cbe3ccd617cd855c9e1b741d64737c882e175a6d330e56bb2 | 19564552 |

- **Gates:** nbhpm's: this PREREG on origin, the rows and their sha256s, graders, the preflight at 18a42a151b49, the
  seal lines, and hpm-stage.py sha16 de036f63b29c75da.
- **The orchestrator** is `orch-sstchpm.sh` (sha16 2686a454756cdfe4). It is orch-nbhpm.sh with the image names, a wait
  for the predecessor, the boot list and the kit path changed.

## Reading

- **r = T(c) / T(b) per stage, on the same board.** T(b) is nbhpm's timed run on that board: HPM firmware, the same
  overlay, the base DTB.
  - For perlbench, T(c) is the mean of the two (c) boots.
  - The nb campaign means are shown beside it.
- **Full/Plain under (c)** is compared with the same under (b), both from HPM images.

## The lead's condition, applied as a rule (written before any boot)

- **(c) is ADOPTABLE only if Full's r ≤ 1.003 on EVERY stage read:** perlbench makerand, imagick, gcc train01, lbm,
  nab, xz and mcf.
- **Any stage above 1.003 means (c) is not adopted.** That stage gets an attribution step (L1I, ITLB and stalls
  against the (b) readings) before anything else.
- **The full test and x264 are not in this kit.** Adoption also needs them read under (c), so ADOPTABLE here means
  "proceed to those".

## Predictions

- **Full perlbench:** if eb0eed044's +3.0 % came from its 16-byte I$ lines, r ≤ 1.003 and L1I per 1,000 instructions
  within ±5 % of nbhpm's 6.95. If it reproduces, r is in [1.02, 1.04] and L1I rises by more than 30 %.
- **Full, the other six stages:** r in [0.980, 0.995]. **Plain:** r in [0.982, 0.995] (sstc-plain (c)/(a), −1.07…−1.58 %).
- **mcf, rtl's Amendment 2:**
  - ev23(c)/ev23(b) in [0.975, 0.995];
  - f = ev29(c)/ev29(b) from HPMcF-g1b's mcf window against HPMbF-mcf's. f ≤ 0.068 keeps both 4,096-entry
    verdict-cache shapes BUILD-eligible.

## Dry run

Stubbed dry runs of F (six boots, the (b) mcf boot included) and P (five boots) reached SESSION END on nbhpm's dry
consoles plus an injected mcf-only console (dry-run.txt). The first try stopped at the gates on a line-wrapped
hpm-stage.py hash in this file, which is fixed. HPMbF-mcf was built by hand: nbhpm's ovl-F-g1b cut to mcf, made by
mp-F2.sh with the base DTB.
