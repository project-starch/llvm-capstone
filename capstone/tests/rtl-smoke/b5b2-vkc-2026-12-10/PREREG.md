# b5b2-vkc-2026-12-10: VC4K-C, the one-configuration run behind "every stage ≤ 1.30" (PREREG)

Runtime lane, 2026-12-10. Written and pushed before any boot.

## Why

The lead's goal is every SPEC stage at Full/Plain ≤ 1.30. Each of the three stages above it has been read below 1.30 with one
lever at a time, each on a different footing:

| stage | reading | footing |
|---|---|---|
| mcf | 1.281 | vc4k e4040462f + timer (c), **lp64 AGP** native (vc4kab, boards 1 and 2) |
| gcc train01 | 1.2905 | **nb-full** 8b8bb0ae8 + timer (c), lp64d native with the parity options (parg) |
| perlbench full test | 1.274 | vc4k + timer (c), **lp64 AGP** native (vc4kab board 1, N = 1) |

Against Plain under timer (c) (plainc). The levers were never read together. This kit reads the whole configuration,
named **VC4K-C**, on all eight stages, N = 3 per arm, in board-constant Full/Plain pairs.

**The open risk is perlbench.** VC4K-C runs lp64d natives; lp64d perl makerand read +8.4 % on silicon at an equal
instruction count (a layout effect, earlier this week), and the lp64d full test has no silicon reading yet. The 1.274 is an
lp64 reading. So perlbench's prediction below is wide and may miss the goal.

## The configuration (names fixed by the lead, 2026-12-10)

- **VC4K-C, Full:** the vc4k seal e4040462f (nb-full + the 1024x4 verdict cache + nstag); the timer (c) DTB
  (`riscv,isa = "rv64imafdc_sstc"`, the kernel writes stimecmp); lp64d natives with `-capstone-no-pre-lla` and
  `-capstone-cap-addr-trunc-free` (LPF, the compiler lane's lpfkit-sc).
- **Plain:** nb-plain 02aef4d75, the timer (c) DTB, the stock Plain software of the Dec-7 campaign.
- **+Spatial:** nb-spatial 282cbfa6b with lpfkit-sc's CS images. There is no +Spatial seal with the vc4k cache, so
  Full against +Spatial here is not on matched RTL (see "Does not establish").
- **Dec-7** is the reference: the 4-7 Dec campaign (b5b2-nb-campaign-2026-12-04), timer (b), stock compiler.

**One compiler for every stage.** No stage is read on a different native to pass the goal. If a stage reads above 1.30 it
is reported so.

## Images

| image | sha256 | bytes |
|---|---|---|
| CF-SC-LPF-g4mk | 6565cfbcb660b89ad7e985bb70403910802b36b16cf023c1a7042b4017c3f0fe | 19565064 |
| CF-SC-LPF-g2i | 82f4f093c4d7d371554d12d757e617e4fea6364bb1f6db9f2a9fcfee101d9cfa | 17467912 |
| CF-SC-LPF-gtr | a91a7248f79688fcb3221f9f41ab883142e779a2a21274367ad0f95a66d32121 | 21662216 |
| CF-SC-LPF-g1b | 2b916e1ba8ad513c8005d7a40d951ca3075ea67b6a7dcde24f951df87cf5817f | 19565064 |
| CF-SC-LPF-ft | ffe6e150f312cc2bccaf7ff2947f6701a06199d1612e539b25fdf05055e24575 | 21662216 |
| CF-SC-LPF-x264w | 0df18fdd5679db8760ac611ac75346e82a3cd3d73ae19766399bd865593606d7 | 21662216 |
| PLM-SC-g4mk | 36656f81ed24abd1f168ecf668c53071fc2dc0bd2cb6a714839ffe987e242153 | 19564552 |
| PLM-SC-g2i | b2acaac3a18958ce14ff89f47f1992e0f90245aef9b1530d1b26f2c3b8a7942a | 17467400 |
| PLM-SC-gtr | 4b422f4a418089e5f90a143a7920a9227211885c508be07249344008e6cd68dd | 21661704 |
| PLM-SC-g1b | 55f8f98604677ccb817f1c0bb25d63d91b8e6255715d8ab3f4fe485c32f0d4b7 | 19564552 |
| PLM-SC-ft | d3b4a82e21c2e7812a2006347132e473821b3db58088cd04907ed71ff0a7fbe8 | 21661704 |
| PLM-SC-x264b | 401ecdd9d87ae779fdae76aa091547a71955d6a9b4c708499ca5b45c85a1382d | 21661704 |
| CS-SC-LPF-g4mk | 55372fe5c37d05d2cc0d35da8865fd664b7783bca05662a6bbd99cf0e9aeef24 | 19565064 |
| CS-SC-LPF-g2i | ee51de8c4dbf68231063d99c245478d7df3cb9831f23ca3dfe020a68f80fe032 | 17467912 |
| CS-SC-LPF-gtr | f097441620c22e22c10e817fcc66e581752e44f70450ecdf319289a3da283486 | 21662216 |
| CS-SC-LPF-g1b | cc575c1859699e812ac8e643d1a733c17450cc1b3d4754ab71d179b45eac061d | 19565064 |
| CS-SC-LPF-ft | 853d9ddd00916412e30ee821a834003794e20629b18f5899dd191a34027761ae | 21662216 |
| CS-SC-LPF-x264w | 1a2b23c594cf1863ca8217d307d49378900967c3229f566e62f505371a57cd2a | 21662216 |

Checked by the runtime lane before this PREREG (not taken from the builder's report):
- **Full and +Spatial (lpfkit-sc).** Each image's overlay and base initramfs have the same entries, modes and contents
  as lpfkit's (b) image of the same name, which the compiler lane twin-replayed on 10 Dec: B5B2-SPECCHAIN PASS on every
  stage of g4mk, g2i, gtr and g1b; FT-READ-GATE PASS on both ft (test.out d9e88cdc, makerand.out 539d02dc); the x264w
  grader PASS on both x264w (lpfkit/twin.out). The comparer is a cpio-member hash diff; its positive control, LPF against
  lp64dkit's LPD gtr, reads exactly one difference (the gcc native).
- **CF-SC-LPF-gtr** has the same overlay and initramfs as parg's CF-SC-LPF-gtr (cf6284451694), the image that read gcc
  1.2905. The two payloads differ in hash only.
- **Plain.** PLM-SC-{g4mk, g2i, g1b, x264b} equal the Dec-7 Plain images (plaincamp/img/PLM-*) in overlay and initramfs;
  PLM-SC-gtr equals gtr/img/PLM; PLM-SC-ft equals pay-plm-1/PLM-ft (plainc's PREREG).
- **The DTB.** Every Full and +Spatial payload carries the one FDT daf7b7ffffc3afd2 (`_sstc`), the DTB of vc4kab's
  CF-SC-mcf and CF-SC-ft, which booted under (c). Every Plain payload carries 270d7732324042ec, the DTB of plainc's
  PLM-SC images. lpfkit's (b) payload carries 072ae3cc77753c0f (`dtb16.py`'s negative control).

## Run (`orch-vkc.sh`, one arm per session)

- **Gates before any boot:** this PREREG on origin/runtime/b5b2-linux; each payload's single row above; each payload's
  DTB hash as above; the Dec-7 campaign's graders and gates at their sha16 (grader v2 b976d2884c8c42d5, Plain grader
  15847123c9ca5236, x264w e2c34cbb3ae243bc, Plain x264w f08daef953bbc953, results-ft f56047dac0156a0c, ft-read-gate
  0886435ece7b5c44, ft-read-gate-plain e6aa83e85eb51141); preflight 18a42a151b49 (C10's 20 MB rule overridden as in the
  Dec-7 campaign); the seal's SEAL.txt and bitstream sha256.
- **Per boot:** flash readback before and after; C=ok in the grade; the console must carry the kernel's line
  `riscv-timer: Timer interrupt in S-mode is available via sstc extension`. That line is present on vc4kab's CF-SC-mcf
  and plainc's PLM-SC-gtr consoles (c) and absent from nol3ab's CF-AGP-mcf (b). Without it the boot is VOID.
  The full test is READ only through its gate; x264 through its grader; every other stage only with done=yes and every
  output PASS. The first boot of a session is its Tier 1: if it is VOID, the session stops and flashes back.
- **Sessions per board:** phase 1 (groups g4mk ft gtr g1b g2i: the problem rows first, g4mk the Tier 1), then phase 2
  (x264), each as one Full and one Plain session on the same board:

  | board | order | after | fallback left |
  |---|---|---|---|
  | 1 | F1, P1, Fx, Px | vc4kgtr (unchanged) | b42c8c644 |
  | 3 | F1, P1, Fx, Px | vc4kab board 3 (unchanged) | 8db8f9cda |
  | 2 | P1, F1, Px, Fx | lpd b2-p1-CS (running, unchanged) | 14f2ef81a |

  The waiting kf2 and lpd sessions on each board follow the VC4K-C sessions, re-armed under new output names. No
  running session is interrupted.
- **+Spatial** (S1 and Sx per board) is added by an amendment after phase 2, or earlier if a board frees.

## Reading

- Per stage and arm: the mean of its N = 3 timed readings (run0 seconds; the full test from results-ft's command
  windows; x264's run phase as in Dec-7). Full/Plain = mean Full / mean Plain. The geomean is over the eight Dec-7 stages
  (perlbench = full test, gcc = train01). Board-constant pair ratios are reported beside the means.
- Reported beside it: each arm against its Dec-7 mean, and Full/Plain against Dec-7's Full/Plain.
- **The goal is met** only if every stage's Full/Plain mean is ≤ 1.300 with outputs PASS on every boot read.

## Predictions (before any boot)

| stage | Full/Plain (c), VC4K-C | basis |
|---|---|---|
| gcc train01 | [1.275, 1.295] | parg 1.2905 on nb-full; vc4k −0.55 % on gcc (vc4kab boards 1 and 2) |
| mcf | [1.272, 1.290] | 1.281 on vc4k; the compiler lane reports the LPF mcf binary unchanged from lp64d's, and mcf's lp64d instruction count unchanged |
| perlbench full test | [1.250, 1.320] | 1.274 on lp64 AGP; LPF −1.07 % instructions on the twin; the lp64d layout effect (+8.4 % on makerand) unmeasured on the full test |
| lbm, nab, xz, imagick | each within 1.5 % of Dec-7's Full/Plain, nab at or below it | timer (c) is gap-neutral on these (sstc kits); lp64d removes the lp64 FP-ABI share of nab's instructions (+14 % under lp64) |
| x264 | within 0.5 % of Dec-7's 1.009 | |
| geomean | [1.135, 1.160] | Dec-7 1.1595 |

Every output PASSes on every boot (P0).

## Does not establish

- Full against +Spatial on matched RTL (no +Spatial seal has the vc4k cache).
- The share of each lever in the result (the lever kits did that one at a time).
- LFC (call-graph order for gcc), CRVC, and any HPM attribution.

## Dry run

`dry-run.txt` (pushed right after this PREREG, before any boot): stubbed sessions F1, P1, Fx, Px on recorded consoles
(lp64dkit's dry set, the Dec-7 Plain consoles, plainc's, lpfkit's x264w twin log). Those consoles were taken under (b) or
on the twin, so the timer (c) line was inserted after the kernel banner for the positive sessions. Plus two negative
sessions (a console with its timer (c) line removed must VOID its Tier 1 and stop; a full-test console cut before its
end must give NO READING through the gate while the session continues).

## Amendment 1 (runtime lane, 2026-12-11 07:55 SGT, before any Plain or x264 boot): N = 1 of every stage first, today

The lead asked for the whole table today, starting with one repeat, and authorised stopping the lp64d x264 boot on
board 2 (lpd b2-p1-CS, boot 06) so that board 2 joins at once. That boot ends as NO READING; lpd keeps it as unread.
The session order changes so that each stage has one Full and one Plain reading as early as possible:

| board | order (before: see Run) | first N = 1 |
|---|---|---|
| 1 | F1 (running), **Fx**, P1, Px | Full x264 |
| 2 | **Px**, P1, F1, Fx | Plain x264 |
| 3 | F1 (running), P1, Fx, Px (unchanged) | Plain, all five groups |

- Nothing else changes: images, gates, graders, the reading and the predictions are as above.
- **Pairing.** The first x264 Full and Plain readings come from different boards (1 and 2). They are reported as such.
  Board-constant pairs, as the Run section has them, arrive with the repeats. The table states N and the boards behind
  every cell.
- The displaced kf2 and lpd sessions follow as before.

## Amendment 2 (runtime lane, 2026-12-11 21:45 SGT, before any +Spatial boot): +Spatial N = 1 first

The lead asked for +Spatial under Optimized urgently, N = 1, at the highest priority, for the paper's +Spatial
column and its temporal-protection numbers (Full over +Spatial). The sessions are inserted ahead of the queued repeats:

| board | inserted | after | then (unchanged order) |
|---|---|---|---|
| 2 | **S1** (g4mk ft gtr g1b g2i) | P1 (running) | F1, Fx, lpd p2 |
| 1 | **Sx** (x264) | P1 (running) | Px, kf2, lpd p1, p2 |

- **Arm.** +Spatial = nb-spatial 282cbfa6b with lpfkit-sc's CS-SC-LPF images (rows above), the same (c) DTB, the same
  graders and gates as Full (orch-vkc.sh ARM=S).
- **Dry run.** dry-run-S.txt: stubbed S1 and Sx sessions on the Full dry consoles.
- **Reading.** +Spatial/Plain per stage. Full/+Spatial (the temporal cost) is computed from the Full means of this kit;
  the +Spatial reading is N = 1.
- **Predictions (before any +Spatial boot).**
  - Each +Spatial/Plain is at or below Baseline's +Spatial/Plain on the same stage.
  - Full/+Spatial: mcf in [1.00, 1.06], perlbench in [0.99, 1.03], gcc in [0.99, 1.03], the other five within ±0.5 %.

## Amendment 3 (runtime lane, 2026-12-11 22:20 SGT, before any boot it names): +Spatial to N = 3; the own-allocator ports

**The lead's decision.** The queued kf2 and lpd sessions are cancelled ("why run what is not for the paper"). They
were lever trials and are not run. The board time goes to the paper.

**+Spatial repeats** (the same S sessions as Amendment 2), so that every arm reaches N = 3:

| board | session | after |
|---|---|---|
| 1 | S1b (g4mk ft gtr g1b g2i) | Px |
| 1 | Sxc (x264) | S1b |
| 3 | Sxb (x264) | Px |
| 2 | S1c (g4mk ft gtr g1b g2i) | Fx |

**The own-allocator ports.** The paper's bound "below 30 %" includes them (`\evalSpecOverheadBound`; introduction
and conclusion). The nested lane built them on the Optimized footing:
- the stock natives replayed from LPF's build trees byte for byte (gcc f4177e47e7f5dfbe, perl ba409ffa4881319e);
- the P1 ports on top: gcc fix-stale plus alloc-pool, and perl sv-heads.

| image | sha256 | bytes | contents |
|---|---|---|---|
| CF-SC-LPF-gtrfix | b287d65391df6d0b6f619a82ecec05f1847578cb51adc15271279b12b756f62f | 21662216 | CF-SC-LPF-gtr with cpugcc 6712d2bce212a63b (stock + fix-stale) |
| CF-SC-LPF-gtrpool | f24e6233b6c45f8941feee294032b927fb72cef550d3ea3c88043895d3d4328e | 21662216 | CF-SC-LPF-gtr with cpugcc 13015cd6834c35e2 (fix + pool) |
| CF-SC-LPF-ftsv | e2d8a27ed0080cd42de6529ff90529c539bd9592b517f5d76191d2833f6a06f3 | 23759368 | CF-SC-LPF-ft plus a second stage B5TL1P-500.perlbench_r with perl 2aeb893af5a2b2b4 (sv-heads) |

- **Run.** On vc4k, one board, back to back: CF-SC-LPF-gtr (stock), gtrfix, gtrpool, then ftsv (stock then sv-heads,
  in one boot).
- **Reading.**
  - The pool cost is gtrpool / gtrfix, as on P1; gtrfix / gtr is reported beside it.
  - The Perl allocator cost is sv-heads / stock within the ftsv boot.
  - Against Plain: the Full/Plain of this kit times that cost.
- **Gate.** The images boot only after their twin replays PASS. The verdicts are recorded in the amendment that arms
  them, before their first boot. Both ftsv stages must pass the full-test read gate.
- **Predictions.**
  - Pool cost in [1.03, 1.07]; Perl allocator cost in [1.03, 1.08] (P1: 1.0509 and 1.0528).
  - Against Plain: gcc with pool in [1.32, 1.38], perl with sv-heads in [1.30, 1.36].
  - So the bound "below 30 %" is predicted NOT to hold for the ports on this footing. That is the reason to measure them.

## Amendment 4 (runtime lane, 2026-12-12 01:00 SGT, before any port boot): the ports' twin verdicts; their session on board 3

**Twin verdicts** (nested lane, kit-twin replays on the (b)-DTB twins of the same software):
- **CF-SC-LPF-gtrfix:** PASS (502.gcc_r train, specdiff 1/1).
- **CF-SC-LPF-gtrpool:** PASS (specdiff 1/1).
- **CF-SC-LPF-ftsv:** both stages MISS at specdiff 1/2 (leaky-magic test.out, as every Capstone full test reads),
  makerand.out 539d02dc, test.out d9e88cdc, FT-READ-GATE PASS on both stages. Each stage has one cause-28 fault at
  pc 0x3ff7c01528. The twin's times are QEMU times, not a measurement.

**Session.** orch-vkc2.sh (orch-vkc.sh plus the port groups), ARM=F on vc4k, board 3 right after its Full x264, groups
gtr gtrfix gtrpool ftsv. gtr is the Tier 1. Then the queued Px and Sxb, in that order.
- **ftsv is graded as the nested lane grades it:** root nested/lpfports/root-ftsv; results-ft.py and ft-read-gate.py once
  per stage. results-ft reads the whole capture, so its gate cannot tell the two stages apart by itself.
- **So each stage must also read =MISS in the grader's own SPECCHAIN line,** or the boot is NO READING. A cut second
  stage reads NO READING there.

**Dry run.** dry-run-T.txt holds the stubbed PT session on the twin boot logs (timer line inserted) and a negative
session whose ftsv console ends inside the second stage. The negative must give NO READING.

Build record of the port images: nested-workloads 5a63b7d55178 (tests/lpf-ports/).

## Amendment 5 (runtime lane, 2026-12-13 06:15 SGT, before any boot it names): the own-allocator ports at N = 2 (session PT2, board 3)

Board 3 is free after Sxb; every other repeat of this campaign is running on boards 1 and 2. The ports are the paper's only
SPEC numbers still at N = 1 (gcc with its pool 1.353, perl with sv-heads 1.318; Amendments 3-4). So board 3 repeats the PT
session as PT2:
- same orchestrator (orch-vkc2.sh), same images, groups gtr gtrfix gtrpool ftsv, same grading and gates as Amendment 4,
  Full on vc4k e4040462f, fallback 8db8f9cda;
- the order within ftsv stays stock then sv-heads (one image; a reversed image does not exist), so the perl pair is still
  not counterbalanced. The repeat measures the pair's run-to-run spread, not the order effect.
**Predictions:** gcc pool/fix in [1.0511, 1.0571] and perl heads/stock in [1.0437, 1.0497] (the N = 1 readings ±0.3 %); every
stage graded as in PT (gcc PASS; ftsv MISS 1/2 on both stages with FT-READ-GATE PASS). A reading outside a band is reported
as it is, and the paper's 35 % / 32 % are re-derived from the mean of the two runs.

## Amendment 6 (runtime lane, 2026-12-13 08:25 SGT, before any boot it names): the ports at N = 3 (session PT3, board 2)

Board 2 frees after S1c (imagick), and no other repeat of this campaign is left for it. PT3 repeats Amendment 5's session
on board 2, so that the ports reach N = 3 like every other number of the paper, on two boards:
- the same orchestrator, images, groups, grading and gates as Amendments 4-5; Full on vc4k e4040462f; fallback 14f2ef81a;
- the same bands as Amendment 5 (gcc pool/fix [1.0511, 1.0571], perl heads/stock [1.0437, 1.0497]) and the same grades.
