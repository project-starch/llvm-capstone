# gp relaxation on the lp64d footing, both arms, with its attribution, and two pool-base options re-graded (pre-registration, 2026-12-09)

Written by the compiler lane before any treatment arm below is counted or booted, at the runtime lane's request: the
lead allowed re-testing rejections an audit called premature, and gp relaxation (P1 Addendum 120) is one. It passed
Addendum 110's adoption rule and failed only Addendum 114's, on silicon (board 1, kit bkit75):

| row | GPC → GPR2 (Capstone) | RVF3 → RVGP (riscv-base) |
|---|---|---|
| perl makerand | −8.7 % | −6.2 % |
| gcc train01 | +0.62 % | −0.60 % |

The footing has since changed: the lp64d virtual profile (compiler/lp64d-virtual) and auipcgp (`+cap-auipcgp`, one
instruction where GPC had `auipc; scc gp`). The question is whether any of the gain is left, and what made gcc
lose. Readings are twin (QEMU) instruction counts; board time is the runtime lane's, pre-registered separately.

## The builds

- **Compiler, `compiler/gp-relax-auipcgp` 8776d15678c5:** devf048's source (256ba50b8238, the B5TL1D1G/LP64D
  compiler) + the gp-relaxation commits 784137547b99 and 81193d42edb0 (ported as e41c22605aa3, 07d19ba1960a) + the
  marked-auipcgp form.
  - With the mark on, a relaxable site is `auipcgp rd, %pcrel_hi(x), %gp_scc(label)`, and lld --relax-gp deletes that
    one instruction when x lies within 2 KiB of `__global_pointer$`.
  - Without that form the mark blocked auipcgp, and every marked site out of reach would have cost one instruction
    more than LP64D.
  - Built as llvm-gpagp, with the version string forced to devf048's (`LLVM_FORCE_VC_REVISION`) so that gcc's
    `__VERSION__` string cannot move its layout.
- **Runtime, `runtime/gp-cursor-trap` 700e059b659a** (compiler/lp64d-virtual a37ed94c5a89 + one commit):
  - `_start` sets gp's cursor to `__global_pointer$`;
  - link.ld gets the small-data block, with `__global_pointer$` 0x800 into it.
  - SDK sdk-gp-lp64d, by the lp64d SDK's recipe: against sdk-lp64d only `start.S.obj` differs (libc and builtins
    byte-identical).
- **Plain:** plain-matched's compiler + `-msmall-data-limit=8` + `-Wl,--relax-gp` of llvm-c9's own lld (the same lld
  binary; this `-fno-pie` code is lui/%lo, which upstream lld relaxes).
  - The policy is Addendum 110's RVGP on this arm's base.
  - A rebuild with plain-matched's own compiler in the same tree equals plain-matched on all 11 executables.

## Arms

Capstone arms are LP64D's sdk.json and flags (`+cap-auipcgp`, lp64d), and they differ as listed.

| arm | compiler, SDK | added flags | role |
|---|---|---|---|
| LGX | llvm-gpagp, sdk-lp64d | none | compiler gate: **equals LP64D on all 11 executables** (read, holds) |
| LGC | llvm-gpagp, sdk-gp-lp64d | none | control |
| LGM | as LGC | `-capstone-small-data-limit=16 -global-merge-min-data-size=17` | placement and GlobalMerge alone |
| LGR | as LGC, lld --relax-gp | LGM's + `-capstone-mark-gp-relaxable` | treatment |
| LGN | llvm-gpagp, sdk-lp64d's runtime with sdk-gp's link.ld, lld --relax-gp | LGR's | positive control: relaxed, gp's cursor never set |
| PLM | plain-matched | none | Plain control (the census run's own natives) |
| PGM | plain-matched | `-msmall-data-limit=8` | Plain placement and GlobalMerge alone |
| PGP | plain-matched, lld --relax-gp | `-msmall-data-limit=8` | Plain treatment |
| LUD | llvm-gpagp, sdk-lp64d | `-capstone-pool-base-at-use-dominator` | re-grade under lp64d |
| LPE | llvm-gpagp, sdk-lp64d | `-capstone-pool-base-at-entry` | re-grade under lp64d |

GlobalMerge policy: the November rule (gp-relax-prereg aa1e91b0628e, read on riscv-base) chose the LLVM default on
both arms; it is kept, so LGR carries GPR2's flags. LGM and PGM exist to measure that policy's share.

## Static readings (taken; no treatment count exists)

Program-wide instruction counts in the linked images (`.full`):

| image | auipcgp | gp-relative accesses | instructions |
|---|---:|---:|---:|
| LP64D perl | 17,484 | 0 | 521,349 |
| LGC perl | 17,484 | 0 | 521,352 |
| LGM perl | 17,522 | 0 | 521,367 |
| LGR perl | 11,765 | 11,376 | 515,507 |
| LP64D gcc | 75,791 | 0 | 2,244,807 |
| LGC gcc | 75,791 | 0 | 2,244,810 |
| LGM gcc | 80,987 | 0 | 2,254,575 |
| LGR gcc | 78,409 | 4,296 | 2,251,933 |

- **LGC:** LP64D plus `_start`'s three instructions (lla, scc).
- **LGM on gcc:** +5,196 derivations. The GlobalMerge flag stops merging small globals, so each needs its own base.
- **LGR:** of all auipcgp, perl loses 5,719 of 17,484 and gcc only 2,578 of 80,987 (data-targeting sites alone, by
  gpest: perl 6,992 → 1,785, gcc 27,301 → 28,968, a rise). gcc's code stays 7,123
  instructions longer than LGC's.
- **LGN, first build:** with the old link script, lld defines no `__global_pointer$` for Capstone and relaxes
  nothing, so it would have been no control. It is rebuilt with sdk-gp's script: 11,376 gp-relative accesses, as
  LGR, and a `_start` that never moves gp's cursor.

**The estimator** (gpest.py; method fixed before any treatment count). The tools, by sha256 prefix: gpest.py
57553e1c5c778e49, pcfunc_lib.py 8c0eec3282a89c46, run-pc3.sh 08bc8c7e9b3ad7f3, same-initramfs.py 5b608d854b9a5520,
mixpc.so b7b6228a948c7506 (the compiler lane's mixcen/pc folder, outside the repo).
- A site is a derivation whose target lies in the writable data segment: an auipcgp on Capstone, a lui with its
  first partner on Plain.
- For each function, E = the control's executions of its sites (from its per-address census), and S_C, S_T = its
  static site counts in the control and the treatment.
- removed = Σ E · max(0, S_C − S_T) / S_C;
- net = Σ E · (S_C − S_T) / S_C, which also charges functions that gained sites.

Control profiles: LP64D's per-address census for Capstone; PLM's for Plain.

| row, arm against its control | removed | net |
|---|---:|---:|
| Capstone perl makerand, LGR | 6.459 % | 6.459 % |
| Capstone perl makerand, LGM | 0 | 0 |
| Capstone gcc train01, LGR | 0.024 % | −0.167 % |
| Capstone gcc train01, LGM | 0.002 % | −0.223 % |
| Plain gcc train01, PGP | 0.250 % | 0.056 % |
| Plain gcc train01, PGM | 0.003 % | −0.425 % |
| Plain perl makerand, PGP | 8.617 % | 8.617 % |
| Plain perl makerand, PGM | 0 | 0 |

Plain perl relaxes almost all of its sites (static 10,784 → 305; every hot function goes to 0), Capstone perl most of
LP64D's data-targeting auipcgp sites in LGR (6,992 → 1,785; executed, 184.9 M of 193.9 M site executions go). The
per-site shares are close; the predicted ratio loss comes mostly from Plain executing more removable sites (237.7 M,
on a 4 % smaller total): one lui per access where Capstone often shares one derivation. That reading is not
established here. Both estimates count only the relaxation's own deletions; placement and register-allocation changes
are outside them (LGM and PGM measure those).

## The counts

- **Boots:** runtime's mixcen census runs, each re-booted with mixpc.so, with the run's own QEMU, Image, firmware,
  -cpu and window, by run-pc3.sh. That is run-pc2.sh with the Plain arm added (cpu `rv64,sstc=false`, window
  [0x10000, 0x800000)).
  - Each arm copies the run's overlay and swaps the natives, keeping mode and mtime.
  - The control arms' rebuilt initramfs must hold the census run's files (same-initramfs.py). That check has read
    equal for PLM's two runs.
- **Stages:**
  - perl makerand: run-F-B5TL1-500.perlbench_r and run-P-PLM-500.perlbench_r;
  - gcc train01: r7-F-B5TL1-502.gcc_r and r7-P-PLM-502.gcc_r;
  - LUD and LPE: r7-F-B5TL1-544.nab_r, run-F-B5TL1-538.imagick_r and run-F-B5TL1-500.perlbench_r.
- **Control readings already taken** (window totals):
  - LP64D perl 2,862,681,263; gcc 12,063,094,407; nab 6,557,048,610; imagick 94,121,698;
  - PLM perl 2,758,003,693 (the census run's own count, exact); gcc 10,845,791,490 (census 10,846,366,716).
- **Order:** LGN first, then LGC, LGR, LGM, PGP, PGM, LUD, LPE.
- **Instrument noise:** gcc train01's count moves by up to ~7×10⁻⁵ between boots of identical images (Plain, the
  same initramfs: 10,845,791,490, 10,845,976,868 and 10,846,558,977; the census run read 10,846,366,716). perl, nab and imagick have read exact.

## Predictions

1. **LGN (positive control):** perl's outputs differ from LGC's, or the run faults or exits non-zero. If LGN reads
   SAME, the outputs check cannot see a wrong gp cursor, and no treatment output reading counts until that is
   explained.
2. **LGC against LP64D:** perl +3 instructions exactly; gcc within ±0.01 %.
3. **Outputs:** LGR, LGM, PGP, PGM, LUD and LPE read SAME against their controls (outcmp.py: hash blocks, file dumps,
   every QSTEP rc 0). A difference is a correctness failure, whatever the counts read.
4. **Capstone perl, LGR/LGC:** in [0.930, 0.950] (estimate 0.935). **LGM/LGC:** within ±0.1 %.
5. **Capstone gcc, LGR/LGC:** in [0.998, 1.008]. **LGM/LGC:** in [1.000, 1.008]. LGM carries most of LGR's
   change: |LGR − LGM| ≤ 0.3 % of LGC. If so, gcc's November loss is the GlobalMerge policy, not the relaxation.
6. **Plain gcc, PGP/PLM:** in [0.994, 1.001]. **PGM/PLM:** in [1.001, 1.008].
7. **Plain perl, PGP/PLM:** in [0.908, 0.922] (estimate 0.914). **PGM/PLM:** within ±0.2 %.
8. **The ratio, (LGR/LGC) / (PGP/PLM):**
   - perl: in [1.009, 1.046] (estimate 1.023), a LOSS for Capstone: after auipcgp a relaxed Capstone derivation
     saves one instruction where GPC's saved two (`auipc; scc gp`), and Plain relaxes nearly every perl site.
     November's ratio gain (0.973 on silicon) is predicted gone;
   - gcc: in [1.000, 1.010] (a loss).
   - The runtime lane's threshold for a placement-controlled board pair is a ratio gain of ≥0.3 % on a row.
9. **LUD and LPE against LP64D:**
   - nab: a cost, the largest term mme34 (statically +23 instructions in both, ephi −19, as under lp64); no
     magnitude predicted;
   - imagick: in [0.985, 1.000];
   - perl: within ±0.05 %.
   - Under lp64 (spec8-udom, 31cce656db60), UDOM read nab +0.382 %, imagick −1.164 %, perl 0.

## Does not establish

- Board time. The runtime lane pre-registers the board pair, placement-controlled if a row's twin ratio gain is
  ≥0.3 % (perl's relink band on silicon is 4.1 %).
- Whether a better-filled gp window (another small-data limit, or hot-first small-data ordering) would recover a
  perl ratio loss: untested here.
- The full perl test, mcf, lbm, x264, xz and nab under gp relaxation: not counted here.
- The gp-cursor convention beyond the trap route: the delegated route keeps its identity scheme in gp's cursor, so
  this runtime commit is for the trap route only.

## Addendum 1 (2026-12-09, after the chain above, before these counts): LUD and LPE on gcc train01 and mcf

The lead ranks the stages above Full/Plain 1.30 first (mcf, gcc train01, the perl full test), so the two pool-base
options are counted on gcc train01 too. Built with the same arm recipe and compiler as LUD and LPE above.
- **mcf:** `mcf_r` is byte-identical to LP64D's under both flags (strip.dom 29800a788c58d004), so its count cannot
  move; it is not counted.
- **gcc static:** LP64D 2,244,807 instructions, LUD 2,244,804 (4 functions change: mcf_smooth_cfg −7,
  tree_estimate_probability +7, mpz_cmp_d −2, spec_qsort −1), LPE 2,244,813 (8 functions).
- **Prediction:** LUD/LP64D and LPE/LP64D on gcc train01 within ±0.02 %; outputs SAME. The perl full test is not
  counted (see the runtime lane's rule: only if gcc shows a ratio gain of 0.3 % or more).

## Addendum 2 (2026-12-10, after the controls below, before any treatment count): the perl full test

The runtime lane asked for the full test if cheap. It is cheap: about 28 min of twin time for each Capstone arm and 8.5
min for each Plain arm. An earlier estimate of ~16 h for each arm, sent to the runtime lane, priced lock waits and was corrected
the same evening.
- **Workload:** SPEC perlbench's test input, makerand.pl then test.pl under the natperl harness (each script a
  domain leaf through `../sw/perl`). The overlay is the nested lane's (tests/perl-fulltest, 9f6d4b4fb6cc), with only
  `perlbench_r_base.native` replaced.
- **Footing:** each arm boots on its census run's own QEMU, Image, firmware, -cpu and window (run-ft.sh), as the
  makerand counts did. That Image has no pselect6 sigset loader: protected `select` returns ENOSYS, so
  `op/sselect.t` fails at test 14. LGC's test.out differs from the board-era twin's (nested lane, twin-ft1cf) only at
  that line; leaky-magic fails as it does on the board. PLM's test.out equals SPEC's. The twin's workload is the
  board's except for op/sselect.t's tail.
- **Plain's window holds natperl too:** natperl is a native perl linked at 0x10000, like Plain's perl. Capstone's
  window holds only the domains. mixpc counts per address, so it merges the two programs.
  - Plain arms are therefore counted with mixpcw.so, which counts per (address, bytes), and filtered to perl's rows
    by perlonly.py. Rows whose bytes are both programs' are kept and reported.
  - Positive control for mixpcw: on Plain makerand it reproduces mixpc's per-address totals exactly (IN
    2,758,003,693).
- **Controls (taken):**
  - LGC 82,520,048,426 (mixpc).
  - PLM 77,935,378,191 in the window, of which perl is 74,890,826,690 (95,696 ambiguous) and natperl 3,044,551,501.
  - An earlier PLM boot with mixpc read 77,936,551,304 in the window, a 1.5×10⁻⁵ spread, so test.pl's count is
    not exactly deterministic.
- **Estimates (gpest, as above; Plain on the perl-only profile):**
  - Capstone LGR removed 1.300 % (upper 1.450 %);
  - Plain PGP removed 2.362 % (upper 2.390 %);
  - LGM and PGM 0 (not counted).
- **Arms and order:** LGR (mixpc), PGP (mixpcw, then perlonly), then a repeat of LGC to measure Capstone's
  run-to-run spread.
- **Predictions:**
  - LGR/LGC in [0.982, 0.990]. The estimate is 0.987; on makerand the measured gain was 1.06× the estimate.
  - PGP/PLM (perl only) in [0.973, 0.979]; the estimate is 0.976.
  - The ratio is in [1.003, 1.017], a loss for Capstone.
  - test.out equals LGC's (resp. PLM's), and makerand.out equals SPEC's, on every arm.
  - The LGC repeat is within 10⁻⁴ of LGC.
- **Tools, by sha256 prefix:**
  - mixpcw.c 0ef89362f8442f58 (mixpc.c keyed by address and bytes), mixpcw.so 4773025923b116b4;
  - perlonly.py 2c54367e8e385789, run-ft.sh f1d0ea91ccd06be9;
  - run-pc3w.sh c6b63882e333a171 (run-pc3.sh with a plugin and tag override, used for the control).
