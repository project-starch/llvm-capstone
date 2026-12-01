# b5b2-train-2026-12-01: Line B's SPEC train kit (runtime lane, plan item 2.7)

Built and twin-checked during the Line B completion plan's phase 2; **booted only in phase 5**, the very end, on the
lead's word. gcc train01 is its own kit (b5b2-gcctrain). Nothing here has run on a board.

## The recipe

- **Stages** (`build-train.py OUT`). A Line B test stage is P1's native test stage with only the image changed: its run.sh
  is byte-identical to `perf/natstage/stages-frcdkmsa3/<bench>-native`'s (checked on mcf and imagick). So a Line B
  train stage is P1's native TRAIN stage (`perf/natstage/stages-frcdkmsa3-train/<stage>`) with its one native image
  swapped:
  - B5TL1's image (the campaign's test stage, `c4/b5b2spec/board-stages/B5TL1`) for CF and CS;
  - the Plain-matched image (`c4/plain/plain-stages/MANIFEST.json`, sha256 checked) for PLM.

  plan.json's `native.exes` points at the new image and carries a `line_b` note. A full-tree compare asserts that the
  image and plan.json are the only differences. P1's train run.sh sets no sysfs or /proc value.
- **Overlays.** The campaign's g1b overlay (`trapk/fpga/spec/SP-B5TL1-g1b/ovl`) with its stages replaced by ONE train
  stage, `stages.order` and `stages.bound` rewritten, as b5b2-gcctrain. PLM's overlay also takes the Plain campaign's
  one control change (smoke.dom → plain-smoke 42e1f6d1b289fa93). Every other file is asserted byte-identical, and each
  overlay has a `.manifest`.
- **Payloads** (`build-train-images.sh`). Each arm's campaign builder with `FW_EXTRA="FW_FAST_RDTIME=y"`:
  - CF: `trapk/fpga-final` (b42c8c644);
  - CS: `trapk/fpga-final-spatial` (14f2ef81a), from the CF overlay;
  - PLM: `trapk/plain/make-payload-plain.sh`.
- **Per-stage bounds** are about 3x P1's Full train time on the board:

  | stage | perl | mcf | lbm | x264 | imagick | nab | xz c0 | xz c1 |
  |---|---|---|---|---|---|---|---|---|
  | bound, s | 43,200 | 21,600 | 7,200 | 108,000 | 7,200 | 7,200 | 21,600 | 21,600 |

## Native images (sha256, first 16)

| stage | CF and CS (B5TL1) | PLM (Plain-matched) |
|---|---|---|
| perlbench | f3c8c80d71844564 (= the Plain MANIFEST's b5tl1_partner) | b91c1c2fbfe816b1 |
| mcf | a1daec395a9e7260 | d1dafbfa6715e115 |
| lbm | 0d9105dab2bccdfe | e20167555db0c00e |
| x264 | f686fe9679b04d69 | fe7092b29993f6e5 |
| imagick | a666e331f10d73cc | b461c489b84ebfbc |
| nab | da57e5473a33e6fd | 1d8f590910692234 |
| xz (c0, c1) | ecb70755f9ee1690 | d6df063ae6ba293a |

## Payload sizes (fw_payload.bin; buildroot pads in 2 MiB steps)

| stage | CF and CS, bytes | PLM, bytes | against the limits |
|---|---|---|---|
| mcf, lbm, imagick, nab | 17,467,912 | 17,467,400 | under the 20 MB working budget |
| perlbench | 21,662,216 | 21,661,704 | over 20 MB; the size gcc train boots, with a size proof (b5b2-gcctrain Amendment 2) |
| x264 | 23,759,368 | 23,758,856 | over 20 MB; the size the suites kit boots (b5b2-suites Amendment 1), not proven for this kit |
| xz c0 | 25,856,520 | 25,856,008 | over 20 MB, under the 26,000,000 B cap; **no boot of this size has been proven** |
| xz c1 | 32,147,976 | 32,147,464 | **over the 26,000,000 B cap** (the builder's WARNING) |

Each image's sha256 is in `$CAPSTONE_HDD/trainlb/build-images.out` and its own SHA256SUMS.

## What phase 5 still needs

- **xz c1 needs the external-initrd route** that P1 used (Addenda 229 and 231): a second JTAG `load_image` at
  0x98000000, passed with `initrdmem=`. The Line B kernel (Linux 6.1) has `initrdmem` and the same CMA at 0xac000000.
  Still owed: a DTB with initrdmem in its bootargs, the driver's second load, a twin probe, and a board probe.
- **xz c0 and x264** each need a size proof as their first boot. PLM's perl size proof is owed too: the gcc train proof
  is per arm.
- **x264 on CF and CS** writes the malformed stream that every Capstone x264 build writes (WORD_SIZE = sizeof(void*),
  retraction 59f229e2579d). Its grade will MISS against SPEC's reference unless the lead adopts the portability patch.
  The decision is the lead's.

## Grading, and what a PASS means

`grade-train-twin.sh` runs the board's graders on every twin boot: grade-spec-chain-v2.py for CF and CS,
grade-spec-chain-v2-plain.py for PLM, with `SPEC_STAGE_ROOT=trainlb/stage-root`. For each boot it also counts the
capture's OOM and kill lines.

**A specdiff PASS is SPEC's tolerance, not equality.** SPEC's lbm rule (`-m -l 10 --abstol 1e-07`) passed a copy of
lbm.out with 475366 → 475367 in one place, and another with "100_100_130" → "101_100_130". The same file fails without
`--abstol` (rc 1). Gross changes fail through the full grader: maxRho 1.056181 → 2.056181 reads MISS, rc 1, "specdiff
0/1 PASS". So the grader fires, and the exact check across arms is output-hash equality, as in the gcc train kit.

## Twin replay at 962 MiB (plan item 6)

`twin-train.sh` runs each arm and stage on its campaign twin, shortest stage first. CF and CS use
run-trap-q-long.sh with fw-y. PLM uses twin-plain.py. Each boot takes the global QEMU lock.

The twin's time is not a prediction of the board's. Its job is the functional check and the memory check.

**Record, 2026-12-01 (runtime lane).** Read with grade-train-twin.sh:
- CF lbm: PASS, specdiff 1/1, 0 OOM or kill lines, 790 s on the twin.
- CF nab: PASS, specdiff 2/2, 0 OOM or kill lines, 79 min on the twin, inside its 7,200 s bound.
- CF imagick: killed mid-boot by this lane to free the QEMU lock for the week's non-train work. It reads NO READING
  ("the capture ended inside the stage"), which also shows that the grader refuses a cut capture.

The series was paused there (trainlb/twin.out) and resumes from CF imagick. Every other arm and stage is unread.
