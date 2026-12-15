# The security corpus on Line B's trap route (nested lane, 2026-12-01)

The paper's security corpus has 159 cases in 9 applications. This directory carries them onto B5b-2's trap route, as
`.dom` images started by the kernel's `sublet.dom_binfmt` loader. The lane doc's section "The security corpus on
Line B" gives the readings. Paths read `<hdd>/` for the lab disk.

**The method: `lineb-cases.py`.** It is trap/eval's own one-boot corpus runner, `bug-corpora/tools/run-virtual-cases.py`
(b5b2/wt-trap, which contains the paper's corpus commit ea9e89bea), imported and reused unchanged:
- the plan: which image runs with which argv, controls first;
- the observations: `observe`, `observe_hosted`, `observe_control`, `fixed_ok`, `fixed_hosted`;
- the judge: `verdicts.judge`, with the arm's configuration from corpus.json and arms.json.

Only the transport differs, with one deviation:
- **Transport.** A stage (run.sh, an xz tar of the images, trap/eval's `trap-vexec.sh`) runs under `/init`. Each step
  is read back from the console between `@@CASE-BEGIN` and `@@CASE-END rc=` lines.
- **The one deviation.** A zero-size symbol no longer shadows the sized function that contains the pc. wmem's
  driver.c:53 places the label `wm_defect_probe` at the probe's load, inside `wm_probe`. In these -O3 builds that load
  is the function's first instruction, so the label named every fault and every control read "none". The corpus's
  vp2 records read the same faults "in wm_probe", at offset 56. The change touches only which NAME a fault carries. A case's
  declared label sites are still matched by link address (the runner's `label_addresses()`), separately from this
  lookup.

Commands:
- `stage` builds one arm's plan into a stage directory, with its plan.json (steps, image sha256s, build);
- `ovl` assembles stages under trapk/fpga/boot5's `/init`;
- `read` judges a console log.

**Builds.**
- `build-wmem.sh`: Wireshark wmem-repros. The port's capstone-application preset, `WM_SUBLET` OFF/ON.
- `build-pg-mmgr.sh`: PostgreSQL mmgr-repros. `PG_SUBLET` OFF/ON. The pinned 17.0 archive is fetched and its sha256 is
  checked by the port.
- `build-hosted.sh`: FFmpeg pool-repros and memcached allocator-repros, by each corpus's own `shared/build-cases.sh`
  with HOSTED's options.

The plain-temporal corpora are built by `lineb-cases.py stage` itself (`-O0 -DCORPUS_VIRTUAL`, as the runner). Every
build uses the corpus SDK of the SQLite and PHP builds (`corpus/php/vr/sdk`: mallocng with heap lifetimes,
`-fno-builtin`) and llvm-c9. Every image is scanned (`scan_illegal.py`, ILLEGAL=0) and carries `trap_altstack`.

**PostgreSQL** is not in run-virtual-cases.py's HOSTED table. Its runner is its own `mmgr-repros/shared/run-defects.py`,
and `read-pgmm.py` reuses that runner's `observe_hosted`, `qualify_fault` and the judge the same way.
`make-corpus-ovl.py` stages it.

**Twin.** `twin-plain.sh NAME OVERLAY` boots an overlay the way the corpus twin twin-board4 did: Image.twin
`749fed26`, the keep-tags firmware, wide grants, 962 MB.

**Splice safety.** Both readers cut every console splice out of the whole capture first, with read-ticklog.py's two
rules (`clean()`), as t3-read-board.py does. `reader-controls.txt` records the controls, run on recorded twin captures:
- `splice-corpus.py` splices a kernel or ticker fragment into every matched line (681 lines in twin-lb1), and the
  reading stays identical;
- a deleted fault line moves that row out of CAUGHT;
- a missing end line exits 2;
- a broken control turns the stage NO-READING.

`results-twin-1.txt` holds part 1's result lines: three captures, every control, every row and the plans' hashes. The
splice-safe readers reproduce it byte for byte. `RAN-SHA256.txt` hashes the scripts as they ran, the imported runner
files, the SDK and the twin kernel.

## Part 2 (2026-12-01): SQLite, CPython, mruby, Perl, Juliet

`lineb-cases.py` v7 adds engines that reuse each remaining corpus's own runner unchanged, as `stage --engine X`:
- `sqlite`: engine-repros' `shared/run-virtual.py` (plan, `observe`, `control_seen`), all three arms, the platform arm
  being the paper's "17 control runs";
- `pymalloc`: pymalloc-repros' `runners/virtual/run-virtual.py` (its fixture and `observe`);
- `abr`: allocator-boundary-repros' `runners/virtual/run-virtual.py` (its `stage_stdlib`, launcher, workload, control
  rule and `attribute_by_control`, whose `run_script` is pointed at the recorded runs; probes and negative controls run
  unconditionally, as the runner's collect pass does);
- `perl`, `mruby`: each runner's `outcome()`, judged by the corpus's registered pair rule (in the code, with sources);
  a run is MISSED only when it ENDED (v7);
- `juliet-stage` / `juliet-read`: juliet/run.py's batch plan, turned back into run.py's own observations.json through
  its `observe()`, then juliet/judge.py unchanged.

Builds: `build-sqlite-platform.sh`, `build-pym.sh`, `build-cpy-corpus.sh` (`CPY_TEST_CAPI=1`, and
`CAPSTONE_SDK_EXTRA_CODEGEN=-fno-builtin` so the relink SDK passes the C-81 gate), `build-perl-corpus.sh`,
`build-mruby-corpus.sh`, `build-juliet.sh` (written down after the commands ran by hand). `run-part2.sh` waits for
the twins and reads them. `battery-2.py` is part 2's negative battery (splice, deleted fault line, missing end line,
broken control) on every capture. `results-twin-2.txt` holds the result lines.

**v8 and the board side (main session, 2026-12-01).**
- `lineb-cases.py` v8 is v7 plus `stage --closure FILE` for the perl and abr engines: only the library files the
  corpus's own board closure lists, as the runners' `--lib-closure` and `stage_stdlib(closure)` stage them, so a
  stage fits the board's 26,000,000-byte firmware cap. Readings are unchanged (v8 reads lb4c as v7 did, lb5 as the
  fork's v7). `run-closure-ab.sh` runs the twin A/B of the closure stages against the full ones.
- `cpy-malloc-s8.txt`: the CPython image for Line B with an 8 MiB `.capstone_domreq` added by llvm-objcopy, every
  loaded section byte-equal (allocator-boundary case 21 overflows the trap-route loader's default 1 MiB stack).
- `grade-lineb.py`: grades a board capture against the twin's reading of the same overlay, cell by cell, with the
  twin's own reader (`emit` freezes the twin's cells; `grade` exits 0 equal, 1 a cell differs, 2 a stage or a step
  absent). It adds no splice repair; the readers cut splices themselves. `grade-lineb-controls.sh` runs its controls
  on recorded captures (self 0, spliced 0, cut 2, a removed fault line 1); `grade-lineb-controls.txt` is the record.
- `results-board.txt`: the six board boots' result lines (CB1-CB6, board 1, b42c8c644, 2026-12-01 15:10-18:31Z): the
  gate lines, each stage's end, the guest spans beside the twins', and `grade-lineb.py grade`'s output, rerun by this
  lane on each capture. 265 of 266 cells equal; the one that differs is SQLite malloc 11's registered infra/inconclusive pair.
- `results-board-vc4k.txt`: the same six boots on vc4k e4040462f (boards 1-3, 2026-12-15 02:54-04:08Z, PREREG
  4d89f3e4af61), regraded by this lane: 265 of 266 cells equal, the same SQLite malloc 11 timing pair; every tally
  equals the b42c8c644 reading.
