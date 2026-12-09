# nbhpm: hardware counters over the nb campaign's SPEC stages, on all three nb seals (runtime lane, 2026-12-09)

*Written and pushed before any boot. Asked by the lead on 2026-12-09: test whether the one-pass CREVOKE and a record
cache would give anything, and look for further performance levers. This kit gives the counter readings those
questions need; the L3 A/B itself is a separate kit on the rtl lane's nb-full-nol3 seal.*

## Questions

- **Q1, the record-cache ceiling.** What share of each stage's cycles does nb-full spend in lifetime-table walks (ev30),
  and how many record accesses (ev31) per 1,000 instructions does each stage make?
- **Q2, where the Capstone build's cost sits.** Per stage, does Full/Plain (and +Spatial/Plain) come from executing
  more instructions or from more cycles per instruction?
- **Q3, the memory side.** L1D and L1I misses per 1,000 instructions on each arm, mcf above all.
- **Q4, the tag path.** The share of cycles in a tag phase (ev28) on Full and +Spatial.

## Configuration

- **Seals and boards**, as the nb campaign's P7: nb-full 8b8bb0ae8 on board 1, nb-spatial 282cbfa6b on board 2, nb-plain
  02aef4d75 on board 3. Each session flashes its seal, runs four boots and flashes back to the arm's fallback (b42c8c644,
  14f2ef81a, 8db8f9cda).
- **Images.** The nb campaign's images for the groups g4mk (perlbench makerand), g2i (imagick), gtr (gcc train01) and g1b
  (lbm, nab, xz, mcf):
  - CF-AGP-*, CS-AGP-* (c4/agpkit), PLM-* (plaincamp/img), PLM gtr (gtr/img/PLM).
  - Each is rebuilt by `build.sh` from its own campaign overlay, after `verify.py` confirms that overlay file by file
    against the campaign image's `overlay-files.sha256`.
  - Two files change: `/init`, where `patch-init.py` brackets each stage's run.sh with `/hpmread stage0-<n>` and
    `/hpmread stage1-<n>` and adds one idle pair (`/hpmread idle0; sleep 30; /hpmread idle1`) before the control;
    and `/hpmread`, which is added. It is the sstc-full kit's binary (hpmread.c, sha16 954ea6e3ed1759d7).
  - Natives, stages, kernel tree, makers and FW_FAST_RDTIME are the campaign's.
- **Firmware.** One clone per arm of sbi-keep 25b14da6, with sbi-hpm-apply.py (the sstc-full kit's, sha16
  bc67614cacc4e6f9) applied with that arm's events. `git diff 25b14da6` shows lib/sbi/sbi_init.c only.

| arm | mhpmevent3..8 | meaning |
|---|---|---|
| F (nb-full) | 1, 2, 22, 28, 30, 31 | L1I miss, L1D miss, issue stall, tag-phase cycle, lifetime-table walk cycle, record access |
| S (nb-spatial) | 1, 2, 22, 28, 5, 4 | L1I miss, L1D miss, issue stall, tag-phase cycle, load, DTLB miss |
| P (nb-plain) | 1, 2, 22, 5, 4, 3 | L1I miss, L1D miss, issue stall, load, DTLB miss, ITLB miss |

- `/hpmread` also prints cycle and instret. Instret counts every mode, so a stage window includes its kernel work.

| image | sha256 | bytes |
|---|---|---|
| HPMF-g4mk | 762d453f9b21a74beeb655cfc28d9163fa64135eb638247189da2c28dfd8e734 | 19565064 |
| HPMF-g2i | fe16c2bfd89f5509123f2e16168c0bb74d02077f9815e230de46437402d67a97 | 17467912 |
| HPMF-gtr | 2cd1dd398121281b80dacf2aa6fc42c30f271afb32d503cd43caa7346b9e01b8 | 21662216 |
| HPMF-g1b | e951eba65e263e373914252da82756c7a9999200b8f20373b4f186515f0ced91 | 19565064 |
| HPMS-g4mk | 76cde717e957fb57cd18c12ec6bfec5e3bdf7655ac80bd2edb3ab720f7145e34 | 19565064 |
| HPMS-g2i | 2922a8a4d1c703c8d0afabdd9a360ef5ad8cdd55fca6ad6912933328184039a5 | 17467912 |
| HPMS-gtr | 73a5427fdb4e27ebfa972a2de9b96edbc34e3af13f09a6d3978a1fc15c0cd9b8 | 21662216 |
| HPMS-g1b | 77eed13a051849023777e451ee2949c73afe842e6d901c4a7e144f9f0e648538 | 19565064 |
| HPMP-g4mk | 0b69f53c9770b498eb7c2fe7001b366f742484c15bdd3b8cb4512c325f97b96c | 19564552 |
| HPMP-g2i | 05d814fa99a25bd48591725c1e0d94d435cf2e1490205b5b8a2980f4d9d344c5 | 17467400 |
| HPMP-gtr | ef00e62b5e2e28825613b41048fb8414d095e1fba5551d692013579219e803ae | 21661704 |
| HPMP-g1b | aeb097525a0c02af02050e131796108eea779a23baf1802cdbbe5771e0225523 | 19564552 |

Every size is within the 21,662,216 B the nb campaign ran on each seal.

## Run

- `orch-nbhpm.sh` (env ARM, BRD, PR = this commit), one per board.
- **Gates:**
  - this PREREG on origin/runtime/b5b2-linux, with exactly one row per image and that image's sha256 on disk;
  - graders v2 b976d2884c8c42d5 and Plain 15847123c9ca5236;
  - hpm-stage.py sha16 de036f63b29c75da;
  - the preflight worktree clean at 18a42a151b49, with the nb campaign's size rule;
  - the seal's SEAL.txt line and the local .bit sha256.
- **Boots:** g4mk, g2i, gtr, g1b, through run-one-i-rt.sh with the campaign's stage lists, bounds and stage roots. g4mk is
  the Tier 1 of the HPM firmware on each seal. If it does not read, or gives no HPM reading, the session stops and flashes back.
- **No twin run.** The firmware change is the sstc-full kit's, which booted on eb0eed044 in its passes A to D. The
  QEMU twin cannot test rvbase's counters. The Tier 1 is the check.
- **Stubbed dry run** (`dry-run.txt`): every board call stubbed, through flash-seal9.sh and run-one-i DRY with the fake
  console, on the nb campaign's P6 captures with the added lines injected (`mk-dry.py`). Run with this file at a local
  commit, and orch-nbhpm.sh at sha16 2b22223f2278c785, the copy kept here.
  - F, S and P reached SESSION END: four boots READ, the gtr boot through the size-rule branch, and the flash back.
  - A negative run on P, whose Tier 1 console lacks the control line, stopped after the Tier 1 and flashed back. That
    console never reached the banner the fake runner needs, so it read as a failed start; the stop branch is the same.
  - The run found two defects, both fixed before this commit:
    - the gate's hash-cut offset;
    - mk-dry.py placing the idle pair after plain-smoke's `ok`, where /init never prints it.
  - The readback-after check is skipped in DRY, because the stub prints no readback line. On the board it is read.
- **Environment:** CAPSTONE_HDD, CAPSTONE_REPO_ROOT and CAPSTONE_SYNTH (the synthesis output root); no path is
  hard-coded.

## Reading rules

- **A boot is VOID** when it has no uart, no control C=ok, or a readback after the run that does not name the seal.
- **A stage reads** when grader v2 / Plain grades it PASS (outputs equal to the reference), and hpm-stage.py gives its
  stage0/stage1 pair.
- **hpm-stage.py exits 1 with NO DATA** when the HPMFW line, the idle pair or a stage's pair is missing. An event
  that reads 0 in every stage window of an arm is reported as NOT FIRING, never as zero.
- **Positive control of the reader:** on the sstc-full pass-B capture (sleep labels mapped to idle) it reproduces that
  RESULTS' perlbench window exactly: ev29 54,709, ev30 611,758, ev23 440,030. On a campaign capture without counters
  it exits 1.
- **Representativeness check:** a stage's timed run, as the grader reads it from the same capture, must lie within
  ±1.5 % of that stage's nb campaign mean on the same arm. Outside that, its counters are reported but flagged as
  unrepresentative.
- **The window is wider than the timed run.** run.sh also copies inputs and hashes outputs. The report gives the window
  cycles against the timed run's cycles (timed seconds times the clock from the idle pair) beside every ratio.

## Predictions (written before any boot)

- **C1, the idle pair:** cycles 30 s ± 5 % of the clock; walk events (ev30, ev31) 0.
- **P1, record-cache ceiling:** ev30 / cycles below 0.1 % on every stage of nb-full. On eb0eed044 perlbench read 0.005 %.
  Any stage at or above 0.5 % reopens the record cache for that stage, and is reported as such.
- **P2, the instruction split:** no band. The reading per stage is ln(instret F/P) / ln(cycles F/P), the share of
  the Full/Plain ratio carried by the instruction count (likewise S/P).
  - Stated hypothesis (a guess): above 0.5 on gcc and perlbench, where the Capstone build adds code; below 0.5 on mcf,
    where pointer size adds misses.
- **P3, mcf's memory side (a guess):** L1D misses per stage F/P ≥ 1.2 on mcf and below 1.1 on lbm. A reading against
  this is reported as one.
- **P4, the tag path:** no band; ev28 / cycles on F and S, per stage.

## Out of scope

- x264 and perlbench full test.
- The L3 A/B: the rtl lane's nb-full-nol3, 1013fb95f, with its own plan at land/rtl-nol3 fadfa81b8397. Runtime
  registers its board run after the seal.
