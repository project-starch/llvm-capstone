# b5b2-strad-2027-01-02: does silicon lose the page fault of a jump to the last two bytes of an unmapped page? (PREREG)

Runtime lane, 2027-01-02. Written and pushed before any boot of this kit. The program and its twins are the compiler lane's (`gen.py`, `strad.c`, `stage-board.sh`).

## Why

- gcc with reordered functions crashed in 4 of 10 boots on board 2 and in none of 3 on board 1, at the first call of a function that starts at page offset 0xffe
  (b5b2-tlbhpm, Amendments 5-9). In the twin's page trace this is the only jump in the program to a 4-byte instruction whose first page is unmapped and whose
  second is mapped.
- The rtl lane reproduced a defect of that shape in simulation, on both arms: the fetch fault of the first half is dropped, and a stale halfword of the instruction
  cache, paired with the second half, executes. The logic is stock CVA6.
- Whether **silicon** does this, and how often, is not measured. That is this kit.

## The program

66 units of two 64 KB fault-around windows each. A caller on page B (mapped, hot) jumps to an entry at A+0xffe (get_best_mode's own bytes). After the return it checks
sp, the saved ra and s0-s8. Every run is a fresh exec, so every first entry takes a real page fault. Order in the stage:

| mode | runs | units | first page at the entry | expected if the hypothesis holds |
|---|---:|---|---|---|
| broken | 3 | 2, a nop in place of the straddler | unmapped | the check fires in every run |
| atouch | 30 | 48 | mapped, in the ITLB | clean |
| sib | 30 | 48 | mapped by fault-around, not in the ITLB | clean |
| plain | 30 | 16, the straddler does not touch sp | unmapped | some runs fail |
| cold | 100 | 48, as gcc's | unmapped | some runs fail |
| warm | 10 | 48, twice | unmapped on pass 1 | fails on pass 1 only |

| image | sha256 | bytes |
|---|---|---|
| CF-SC-STRAD | 3f1a2e171f32ffed8a195261cb6b5ff49e23f3546ef9cfa010839dc807029e2d | 17467912 |
| PLM-SC-STRAD | 2b8631462e1bbeaced6997186a35329af208565e683845cb20a9f334f380ed42 | 17467400 |

CF-SC-STRAD runs on Full, vc4k e4040462f. PLM-SC-STRAD is the same program for RV64GC, with Plain's own get_best_mode, on nb-plain 02aef4d75.

## Gate and runs

- No boot before the compiler lane's twin grade of that payload is PASS: on the twin every mode but broken is clean.
- `orch-st.sh`, one boot per arm: Full on board 2, Plain on board 3, when each is free. Gates and void rules as the Optimized campaign's.

## Reading rules (strad-read.py sha16 b486ad9ccbf8d880)

- **NO READING** if a mode is missing or short, the stage did not end, or broken did not fire in every run.
- **The hypothesis is confirmed on silicon, for an arm,** if cold fails or dies in at least one run and both sib and atouch are clean.
- **It is refuted for the gcc crash** if cold is clean in all 100 runs (4,800 entries). The crash is then open again.
- **Any failure in sib or atouch** means the condition is wider than an unmapped page. The alignment workaround would not be enough, and the measured binaries need a new look.
- The failure rate per entry is reported for cold, as a lower bound: a run that dies stops counting its later units.

## Predictions (before any boot)

- Both arms: cold and plain fail or die in most runs, because the stale halfword looks like a 4-byte instruction perhaps one time in three, and a run has 48 or 16
  chances. sib and atouch are clean.

## Does not establish

- The rate in real programs; behaviour when the second page is unmapped too; anything about other processors.

## Amendment 1 (2027-01-02, before any boot): new payloads, twins PASS

- **The payloads in the table above are withdrawn.** On the twin the Full one never ran: a protected program may not start with / as its directory. After that fix, its
  callers faulted on their context pointer, which was copied with an integer move. Both were faults of the test program. No board ran either image.

| image | sha256 | bytes |
|---|---|---|
| CF-SC-STRAD | 8dc4ee9794b8578bc84695cf45bee11f1c64b819ab2bceec713d6b99057c7b8d | 17467912 |
| PLM-SC-STRAD | 3f37fa92048290f3f6675cc3ee5c938e4bbc99ed5d87afb07585cdd9eafb8b65 | 17467400 |

- **Twins PASS on both arms** (compiler lane; re-read by this lane with strad-read.py): broken fires 3 of 3 with two failed units each; atouch, sib, plain, cold and warm are clean in
  every run.
- Rules and predictions are unchanged. Full runs on board 2 after its counter session, Plain on board 3 after the PCG session and before b5b2-libc's Plain boots.

## Amendment 2 (2027-01-02): a better broken control; both arms again

- **Why:** the first boots ran Full on board 1 (not board 2 as planned; it was free earlier) and Plain on board 3. Plain's is NO READING by the rule above: broken did
  not fire in every run. The broken units were cold like the others, so they could meet the condition under test before their own check.
- **The change:** mode broken first runs a stub on each unit's page A, as atouch does. Only the missing straddler is then wrong. The units are byte-identical.

| image | sha256 | bytes |
|---|---|---|
| CF-SC-STRAD | 173c545a818e617ce6d0edae2f103a5a42ea03e2a68fcaa9d4e27814a009ff9d | 17467912 |
| PLM-SC-STRAD | 58993ccddb2ae8022fda157611464e132eb2f93e5fe7b8b710d86f9b6708e764 | 17467400 |

- Twins PASS on both arms. Rules, predictions and `orch-st.sh` are unchanged. Full on board 2 after its counter session, Plain on board 3 after b5b2-libc's Plain boots.
- The readings are reported in RESULTS when the kit is complete.

## Amendment 3 (2027-01-02): payload v5

- v5 adds two modes after the others, 100 runs each, and replaces v4. The other modes, their counts and the rules are unchanged. The twins PASS on both arms.
- The question and the rule for the new modes are in a note that stays local for now, sha256
  4d05eee7e11911a7a548b4522d0c8fe065aeb43e9152664c1f56e7c5ff44d269. The reader is strad-read5.py sha16 2b2418cfff886c69, run by `orch-st5.sh`.

| image | sha256 | bytes |
|---|---|---|
| CF-SC-STRAD | 55846577e77f3a30eb37daa284e7b7e13347332b7d36f7a9c7acb9860a2a4404 | 17467912 |
| PLM-SC-STRAD | 8583a4ce7a5f5f42964a35a98a291626963041db77fdeed100a4a30360d0e190 | 17467400 |

- Full on board 2 before the compressed perl run of b5b2-libc, Plain on board 3 after b5b2-libc's Plain runs.
