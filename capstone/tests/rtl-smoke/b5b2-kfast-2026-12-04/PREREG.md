# b5b2-kfast-2026-12-04: the trap kernel's syscall fast paths (0022) on silicon, Full arm (PREREG)

Runtime lane, 2026-12-04. Written before any boot of these images. This is lever 5 of the 2026-12-03 performance
audit (kernel fast paths).

## The change

0022-riscv-sublet-fast-paths.patch (this kit; sha256 2b2069708fa892f5…, 9 files), on top of the campaign's Full kernel
tree trapk/fpga-final (Linux 6.1 + the series + the msghdr loader). Built as trapk/kfast-final; all 9 patched files
equal the tested tree (kfast-wt). It changes five things:
1. Up to 8 embedded references per call go in a per-task array instead of a 64 KiB kvzalloc.
2. The allow-list is indexed by syscall number.
3. The six tag reads of a0-a5 share one interrupts-off window.
4. The user copy routines move 64-byte rounds, with a shift-merge for different alignment.
5. srevroot is written only when its value changes.

**Twin evidence (kfast-out/REPORT.md):**
- Copy routines, old against new: 0 mismatches in 533,638 sampled and 38,850 exhaustive cases, and all 7 sabotaged
  variants are caught. An independent reviewer found 0 mismatches in 5,125,824 cases.
- The protected syscall test: 490,510 checks, 0 fails. All 375 readings equal on both kernels, including faults.
- Kernel instructions per call fall by 25-86 % on the measured calls, for example writev ×2 13,552 → 1,955. Calls
  with more than 8 references are unchanged.

**Only protected processes take these paths.** Plain does not run this kernel's sublet paths, so this is a Full-arm
change and narrows Full/Plain directly.

## Images (b42c8c644; the campaign's overlays unchanged, kernel 0022)

| image | sha256 | bytes |
|---|---|---|
| CFK-g4mk | 0ccc691268181bb977023250a0289bdd36fd59786f47741201f805810b03b082 | 19565064 |
| CFK-g1b | a6a7228cb632cb98213e412cade17e940fb9cb695cf3076b1a376dc66541fbf1 | 19565064 |
| CFK-x264w | d633aac2161c7b6fd5a0e04ba19e4fcd06617333c0f95971bd60a6e72fa6e73f | 21662216 |

- The overlays are SP-B5TL1-g4mk and SP-B5TL1-g1b, and the x264w overlay (c4/x264fix/campimg/ovl, whose files equal
  CF-B5TL1-x264w's overlay-files.sha256).
- Firmware is FW_FAST_RDTIME=y, as the campaign's.
- Build scripts are in this kit.

**Twin** (qemu-crv, camp-twin's recipe; run-kfast-CFK-*):
- CFK-g4mk: grade v2 on g4mkroot, PASS.
- CFK-g1b: grade v2 on board-stages, all four stages PASS.
- CFK-x264w: the x264w grader (dev b5b2-x264w-2026-12-01, e2c34cbb3ae243bc), PASS.

## Session (proposed; the first free b42c8c644 slot after the gap batch and the tickshare runs)

- On b42c8c644, no flash: CFK-g4mk, CFK-g4mk, CFK-g1b, CFK-x264w.
- **Boot 01 is the 0022 kernel's Tier 1:** it must reach /init. On failure, one re-run, then STOP.
- Gates and graders are the campaign's, and x264w uses the x264w grader.
- **References:** the campaign's CF means on b42c8c644, the same board's where the campaign has one:
  - g4mk: 277.297 s, N = 3, board 1;
  - g1b: board 3 N = 3 (campaign Amendment 4) and board 2 (Amendment 5);
  - x264w: 32,792.56 s, boards 3, 2 and 1.

## Predictions (before any boot)

- **K1.** Every hash equals the campaign's, and the x264w grade is 7/7.
- **K2.** x264w is faster by 0.2-2.0 %. Its trap kernel ran 4,678 M instructions in the twin against P1's 1,205 M, and
  its I/O is writev/pread-heavy.
- **K3.** perlbench makerand, lbm, nab and mcf are within ±0.4 % of their references. They make few system calls.
  xz is within −1.0 to +0.4 %.
- **K4.** No stage is slower by more than 0.4 % beyond its reference's board offset.
- **If K2 fails** (x264w within ±0.2 %), the kernel path is not a gap lever on SPEC. The patch still lands, as it is
  correct and cheaper per call, but no further kernel work is spent on SPEC.

## Does not establish

- +Spatial (a separate seal and kernel tree).
- perlbench's full test, where test.pl's process-per-script harness is the syscall-heavy part. That needs its own run.
- Calls with more than 8 references.
