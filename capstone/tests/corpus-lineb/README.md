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
