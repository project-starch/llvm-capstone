# perlbench's full test on Line B (nested lane, 2026-12-01)

SPEC's perlbench test input on the paper's footing (makerand.pl, then test.pl under the native harness natperl,
each script a domain leaf through `../sw/perl`), in three arms. The lane doc's section "perlbench's full test on
Line B" gives the decisions, the twin readings and the board pre-registration. Paths read `<hdd>/` for the lab disk.

| arm | seal | image | kernel |
|---|---|---|---|
| CF | Full b42c8c644 | B5TL1 `f3c8c80d` | kcf: live trapk/fpga-final + the pselect6 sigset loader |
| CS | +Spatial 14f2ef81a | B5TL1 `f3c8c80d` | kcs: live trapk/fpga-final-spatial + the loader |
| Plain | rvbase 8db8f9cda | Plain-matched `b91c1c2f` | runtime's Plain kernel |

**Files.**
- `build-loader-kernels.sh`: copies the two live runtime trees (cp -a, never edited in place), applies runtime
  1d4ecda3f49f's `sublet-pselect-sigset-loader.patch` (its .orig files equal the live trees'), builds both.
- `make-ft-overlays.py`: the overlays. The campaign's perlbench full-test stage with one added line,
  `export PATH=/sbin:/usr/sbin:/bin:/usr/bin`. CF/CS: the campaign /init plus a block that runs runtime's psel.native
  and psel.dom before the stage (`@@PSEL` lines). Plain: make-plain-overlays.py's rules (PLM- stage, plain-smoke).
- `make-payload-ft.sh`: the CF/CS payloads from the copied trees (sbi-keep, KEEP_TAGS=y, FAST_RDTIME=y,
  caplifive-b5b2.dtb). Plain's payload is runtime's make-payload-plain.sh with FW_EXTRA="FW_FAST_RDTIME=y".
- `twin-ft.sh NAME cf|cs PAYLOADDIR`: a payload's Image on the trap-route twin (qemu-crv for cf, the spatial-gates
  QEMU for cs), the overlay as -initrd, 962 MB, graded by the campaign's grade-spec-chain-v2.py. Plain is booted by
  runtime's twin-plain.py and graded by its Plain grader (CAPSTONE_HDD set).
- `results-ft.py BOOTLOG GRADEDIR STAGE` (HDD=<hdd>/capstone): the result lines of one capture: control, @@PSEL,
  stage bound and rc, @@SPEC-END, the grade, the distinct-pid fault lines, and makerand.out / test.out against SPEC's
  with the diff. Exit 2 when the capture has no second @@SPEC-END. Controls on recorded captures: e3p reads EQUALS with
  no fault, e3f reads the two sselect lines, d0a reads its cause-28 fault.
- `env5/` and `twin-sel.sh`: the select() count. `selcount.c` is a system-mode TCG plugin that counts executions of
  given guest pcs, each matched by address AND instruction encoding (natperl's `select` entry, its two pselect6 ecalls,
  Perl_pp_sselect). `B5TLP-sel0` runs a 50-call program under the same harness (the control: it must read 50);
  `B5TLP-sel` runs test.pl natively.
- `results-twin.txt`: the three twins' result lines and the select count. `RAN-SHA256.txt`: what ran.
- `results-board.txt`: the nine board runs' result lines (N=3 per arm, Amendment 1), each regraded by this lane
  from its capture with results-ft.py and the campaign's grader. `ft-board.py FULLTESTDIR OUT SUMMARY` assembles it
  from the regrade directories and prints each run's seconds, each arm's mean and spread, and the ratios. It states
  the ratios only when every arm has three counted runs, and exits 2 while any registered run is absent.

**Twin times are not cost readings.** These twins run without -icount, so their seconds follow the host's load (CF's
test.pl 1,602 s and CS's 1,231 s on one kernel family). The board's seconds are predicted from silicon, not from them.

## `stack/`: the stacked stock image for a full-test board row (2026-12-04)

This is the build record in the lane doc's section "Build record: a stacked stock image for a full-test board row". It
contains stock perl (B5TL1's tree and flags), a dev a638d7956e6b SDK, and libc built with `-capstone-direct-calls
-fjump-tables`.
- `build-sdk.sh` builds the SDK. `STACK_LIBC_FLAGS` builds the control without the two flags.
- `build-perl.sh` builds perl-dcj and the perl-base control.
- `make-stack-ovl.py` makes the overlay and the grader root.
- `twin-stack.sh` and `chain-twin.sh` run the two twin replays.
- `results-stack.txt` has the archive, image and payload identities, the musl series, and both twins' result lines.

The copies replace the account's paths with `<hdd>/`, so they do not run as committed. `RAN-SHA256.txt` gives the
sha256 prefixes of the files as they ran.
