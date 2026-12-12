# vc4kgtr: gcc train01's vc4k gain, a mechanism check (runtime lane, 2026-12-10)

*Written and pushed before the boot. It gates nothing.*

## Why

- **vc4kab board 1 read gcc train01 at r 0.99423 (−0.58 %) on vc4k,** against a prediction of "no gain". That
  prediction had no gcc evidence behind it.
- **rtl's Amendment 4 holds the prediction.** It is in llvm-capstone land/rtl-vc4k d4bc88ab9be9,
  capstone/docs/plans/2026-12-09-vc4k-seal.md, and was written before this boot.

## What

- **One boot of sstchpm's HPMcF-gtr on nb-full-vc4k e4040462f,** board 1, timer (c), firmware events 1, 2, 23, 29,
  30 and 31.
- **The nb-full side already exists:** sstchpm F-b1-20261209T1258-04-HPMcF-gtr, the same image, firmware and board.
- **Image:**

  | image | sha256 | bytes |
  |---|---|---|
  | HPMcF-gtr | f864c1b71c73d1616e16843a5c5c6fb2da9fddbf4211bab3b235da5f98490d28 | 21662216 |

- **hpm-stage.py sha16 de036f63b29c75da** (sstchpm's).
- **Orchestrator:** `orch-vc4kgtr.sh`, which is orch-vc4khpm.sh with seal B only and this image and stage. Grader v2
  b976d2884c8c42d5.
- **When:** board 1, after vc4khpm, before kf2.

## Reading

As rtl's Amendment 4 sets it, from the gcc_r window:

- **Ratios:**
  - r23 = ev23 vc4k / nb-full;
  - Δc = Δcycles / nb-full cycles;
  - k = Δcycles / Δev23.
- **Precondition:** Δc in [−0.9 %, −0.3 %]. Outside it, there is no mechanism reading.
- **Hypotheses:**
  - H1: r23 ≤ 0.25 and k in [30, 80];
  - H2: r23 ≤ 0.25 and k > 80;
  - H3: r23 > 0.5 or k > 150.
- **Caveat:** the nb-full side was booted on 12-09. vc4khpm's nb-full mcf ev23 ±1 % check is cited beside it.

## Dry run

dry-b1.orch.txt: a stubbed session on sstchpm's recorded F-gtr console. It flashed seal B, the boot READ with HPM rc 0, and the session flashed back to b42c8c644.
