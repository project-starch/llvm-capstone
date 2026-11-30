# perlbench test.pl on Line B: the $0 compatibility arm and the environment probe (nested lane, 2026-11-30)

These are the instruments behind three sections of `capstone/docs/ref/nested-allocator-workloads.md`:
- "Pre-registration: the $0 compatibility arm, perlbench test on the trap-route twin";
- its Result;
- "Pre-registration: env1, PATH exported and a select probe".

**These scripts are experiment arms, not port scripts.** The arm enters a campaign only on the project lead's word.
- `dollar0.py` edits a perlbench 5.22 tree's `perl.c`. Under `PERL_CAPSTONE_DOLLAR0_ARGV0_ONLY`, PL_origalen (the
  area a write to `$0` may overwrite) becomes argv[0]'s own string instead of the contiguous argv[] + environ[] block.
  Without the define the source is the tree's own.
- `build-dollar0.sh` builds three arms the way the port's `build-ports.sh` builds perl-stock and perl-full:
  - perl-d00 is the replay control, byte-identical to perl-stock and to B5TL1's image;
  - perl-d0 adds the edit;
  - perl-fulld0 is the perl-full port plus the edit.

  `inputs.txt` lists the compiler and the hashed inputs.
- `twin-d0.sh` runs the first boot: B5TL1's perlbench test stage three times, with each image.
- `twin-env.sh` runs the second boot:
  - `probe.pl`, run by `probes.list` under natperl and under B5TL1's image, with /init's environment;
  - one stage, the perl-d0 stage with `PATH` exported in its run.sh.
- `twin-psel.sh NAME KERNEL` runs env1 again on a chosen kernel, the pselect6 loader pair (e3f on fpga-final, e3p on
  the loader's kernel), with `init-twin-onlyp`: init-twin plus one line that runs only `B5TLP-*` stages.
- `RAN-SHA256.txt` gives the hashes of the files as they ran, including both stages' run.sh.
- `results-d0a.txt` holds the first boot's result lines: the grades, the faults, the failing tests and the test.out
  diff. It is not the capture.
- `results-e2.txt` holds the result lines of env1's boot (twin-env.sh, `twin-e2`): the probes' PROBE lines, the B5TLP
  grade, the fault count, and the test.out difference from SPEC's.
- `results-e3.txt` holds the result lines of the loader pair (twin-psel.sh, `twin-e3f` and `twin-e3p`), made by
  `results-e3.py`: results-e2.txt's lines plus the unified diff of test.out against SPEC's and every sselect line.
  Run on twin-e2, the script reproduces every line of results-e2.txt (the control).
- `twin-child.sh NAME KERNEL` runs `env2/probe2.pl` under natperl and B5TL1's perl image, with no stage. Each child
  started by `system()`, a backtick, a pipe open or `fork` leaves a file, so the boot tells a child that never ran
  from a status that never came back (boots ch-f on fpga-final and ch-p on fpga-psel).
- `results-ch.txt` holds the result lines of ch-f and ch-p: every CHILD line, the smoke control and the fault count.
- `twin-child3.sh NAME KERNEL` runs env3: probe2.pl under natperl, and under pdom's image in four launch contexts. The
  contexts are init's direct call, a shell parent (`env3/psh.dom`), a shell parent with the stage's exports
  (`env3/pshe.dom`) and a stage run.sh (`env3/stage/B5TLP-probe`).
- `results-ch3.txt` holds env3's result lines, and the count of test.pl's script domains in e2, e3f and e3p.
- `twin-env4.sh NAME KERNEL` runs env4: test.pl with every script a native natperl process. `env4/T3Times.pm`, loaded
  through PERL5OPT, logs each perl's own CPU and its descendants' CPU at exit. The stage's run.sh is
  `env4/B5TLP-native/stage/run.sh`; its inputs are SPEC's and are not committed.
- `results-env4.txt` holds nat4d's result lines, made by `results-env4.py`.
- `results-env4f.txt` holds nat4f's (env4 v5: per-script forks and wall time, no background sampler).

The edited perl.c and SPEC's test tree are not committed, because they are licensed SPEC source. Paths read `<hdd>/`
for the lab disk.
