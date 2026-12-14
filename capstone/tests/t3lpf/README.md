# Table 3 on the Optimized footing (nested lane, 2026-12-14)

The runtime lane asked for Table 3's seven nested-allocator rows to be rebuilt on the paper's "Optimized (Dec 11)"
footing:
- vc4k e4040462f;
- the timer (c) DTB `caplifive-b5b2-sstc.dtb` (`daf7b7ff…`);
- LPFA: the lp64d SDK, plus `-capstone-no-pre-lla -capstone-cap-addr-trunc-free`.

Each row's images are the Line B images' recipe (`tests/table3-twin/`, board-read on the Full seal b42c8c644 on
2026-12-01), rebuilt with that SDK and those flags. The perl row is the SPEC sv-heads pair (`tests/lpf-ports/`).

Paths read `<hdd>/` for the lab disk. Hashes of what ran are in `RAN-SHA256.txt`.

## What changed against Line B, per image

`env.sh` is `nested/b5b2/env.sh` with these changes:
- `CC` is the compiler lane's LPF arm SDK (`perf/cclever/arms/LPF/sdk/capstone-cc`: llvm-parity clang, the lp64d SDK
  `c4/lp64d/sdk-lp64d`);
- `FULLF` is the cclever BASE set plus `LPF/extra-flags`, exactly as LPF's `compile.txt` lines carry them;
- the tools come from llvm-parity.

The lp64d runtime headers (`c4/wt-lp64d`) are byte-equal to wt-trap's and oneop's.

| row | script | change beyond env.sh |
|---|---|---|
| FFmpeg | `build-ffmpeg-lpf.sh` | none (w4's prepared trees, as Line B) |
| memcached | `build-mcdrv-lpf.sh` | none |
| SQLite | `build-sqlite-lpf.sh` | none |
| mruby | `build-mruby-lpf.sh` | MRBD_SDK is `t3lpf/sdk`, a copy of the lp64d SDK with LPF's sdk.json and a capstone-cc that appends the LPF flags (`sdk-capstone-cc`), as `b5b2/sdk` was for the trap SDK |
| PostgreSQL | `build-pg-lpf.sh`, `build-pg-lpf-run.sh` | CF's target ABI is lp64d (see below) |
| PHP | `build-php-lpf.sh` | see below |
| CPython | `build-cpython-lpf.sh` | see below |

**PostgreSQL.** CF compiles only `static_modules.o`, the modules' symbol table. It is compiled directly, not through the
SDK, so its hard-coded `-target-abi lp64` produced an object that the LPF SDK's link refuses ("built for another
floating-point calling convention"). CF now reads lp64d. The failed first run is kept in `<hdd>/…/t3lpf/pg/attic-lp64`.

**PHP and CPython.** Line B built both with the trap tree's `build-virtual.sh`, which builds its own SDK. Here the lp64d
runtime tree `c4/wt-lp64d` (a37ed94c5a89) takes its place. Its php and cpython ports and `build-virtual.sh` equal
wt-trap's. The tree is read only, and its `git status` is checked clean before and after.
- **Common to both:**
  - `CAPSTONE_VIRTUAL_FLOAT_ABI=lp64d`, which the tree's CMake and musl builds read;
  - llvm-parity;
  - the SDK's codegen given LPF's four target features (`+relax +c +cap-base-rvc +cap-auipcgp`) and the LPF flags.
    They go in the joined `-Xclang=` form, because the codegen append drops any word already present.
- **CPython** runs through `t3lpf/cpytree`: symlinks to the tree, except `capstone/ports`, which is a copy (made
  12:43 SGT) with two edits, in `cpytree-ports.diff`:
  - `prepare-cpython-capstone.sh`'s two hard-coded `-target-abi lp64` lines read the variable;
  - `prepare-musl-capstone.sh` stamps the applied patch set, so the second prepare of one tree (build-musl-capstone.sh
    re-prepares) is a no-op. The tree's own fails on a second run at 0009, because 0012-0014 stack on its context (rc 0,
    then rc 1 on a scratch cache; the stamped copy gives rc 0 twice and the same tree).
  - cpytree is also its own local git repository (one empty commit, never pushed), because `build.py` records the tree's
    revision with `git rev-parse`.
  - **The recipe is a37ed94c5a89 plus `cpytree-ports.diff`.** The compiler lane confirmed both defects and fixed them on
    the dev-based compiler/lp64d-virtual-dev (4a2b32a78ca2, plus dev's series stamp 738afdb9dc94). That branch also carries
    musl 0015 and dev's later runtime, so it is not this image's recipe.
- **PHP** runs the driver's php steps one by one, with the SDK built by the tree's `runtime/virtual/build-sdk.sh` (as the
  driver does). The port prepares its musl in a cache of its own, which avoids the re-prepare defect above.
  - v1 (through the driver) failed at that defect.
  - v2 used the LPF arm's prebuilt SDK, which has no `fork` for PHP's translation units.
  - PHP's recipe compiles at -O0, as on Line B, so the image has no auipcgp although its SDK's codegen carries
    `+cap-auipcgp`. A probe through the same SDK gives 0 auipcgp at -O0 and 2 at -O1.

**A merge window in the lp64d tree, and CPython rebuilt.** The compiler lane reported that c4/wt-lp64d briefly held an
uncommitted merge of origin/dev, from 12:50:40 to 12:53:18 SGT. The first CPython build (12:52:33-12:56) read the tree's
non-ports files through cpytree's symlinks during that window.
- The `git status` checks before and after the build were both clean, so they could not see the window.
- The images were rebuilt twice on the clean tree. The two clean builds differ from each other: the compiler lane traced
  every differing byte to CPython's `__TIME__` string (getbuildinfo), which lld's string merging places by content.
  Everything after it shifts by 9 bytes: .rodata strings, .data pointers, and the low-12 immediates in .text. The
  compiler is deterministic.
- All three builds have identical section sizes and identical symbol name/size/address-order sets, so the window build
  shows no sign of dev code. The images used are still the second clean build: stock `fbb69043`, prot `8761f499`. The
  window build is kept in attic/cpython-v4-mergewindow, the first clean build in attic/cpython-v5-clean1.
- A later CPython build should export `SOURCE_DATE_EPOCH`, which this clang honours, so that two builds compare by hash.

Every image's float-ABI flag is checked: e_flags 0x5 (RVC and double), against 0x0 on Line B's trap images.

Each port changes the opcode census (`scan_illegal.py`) exactly as on Line B:

| row | protected minus stock |
|---|---|
| FFmpeg | +10 CDERIVE, +3 CREVOKE |
| memcached | +16 CDERIVE, +5 CREVOKE |
| SQLite | +10 CDERIVE, +5 CREVOKE, +14 CRENEW |
| mruby | +2 CDERIVE, +2 CREVOKE |
| PostgreSQL | +82 CDERIVE, +6 CREVOKE |
| CPython | +6 CDERIVE, +2 CREVOKE |
| PHP | one image for both arms (modes 4 and 6); runtime 6/5 plus the nested layer's 1/1, against Line B's 4/3 plus 1/1 |

Every ILLEGAL that the scanner reports is custom-1, the class LPF's own SPEC images carry.

## Payloads (`make-t3-lpf.py`, `build-payloads.sh`)

**Overlay.** `make-t3-lpf.py` is make-t3.py v11 with two changes: images are read from t3lpf, and there is no
ZZ-TICK-dump stage, because the Optimized kernel has no tick log.
- `T3_WARMUP=1`: each stage first runs one discarded u1, as Line B's wq1 did. The boot's first command carries a kernel
  excess.
- Then u1 p1 p2 u2.
- `/init` is Line B's init-t3 (`f452e46b`), with smoke `8a464c11`.

**Payload.** Each is made as lpfkit-sc made CF-SC-LPF-gtr:
- `trapk/fpga-final/make-payload.sh`, `FW_FAST_RDTIME=y`, the sstc DTB;
- the fpga-final kernel, not the kcf loader kernel the perl full test uses;
- the initramfs is base-rootfs.cpio unchanged plus the overlay;
- the boot arguments carry no `dom_wide_grants`.

| payload | stages | fw_payload.bin sha256 | bytes |
|---|---|---|---:|
| CF-SC-LPF-t3ff | T1-ffmpeg | `c3c3e4d28fe757265ae104196c18612a707ba29dcf22cf8a80543079b4e2fd67` | 19,565,064 |
| CF-SC-LPF-t3mc | T1-memcached | `4201df6044aba8ec1aadb4527a8629dda0020035281cede2ff2fb1c46ec36093` | 17,467,912 |
| CF-SC-LPF-t3sm | T1-sqlite, T2-mruby | `c515851f68cb44ff6b3c070a170d46215a095c429df46098440f5f85364be684` | 19,565,064 |
| CF-SC-LPF-t3pg | T1-postgres | `a9f901e5522881379cef55129911da23bacbabc0eb5f46c871980cc4fd91d802` | 25,856,520 |
| CF-SC-LPF-t3phpa | T1-php-a (u1 p1) | `1ae4062b87f7f90db3c4d47e1d3e2a729f8e7349244387a9fe0baf4587e9996e` | 17,467,912 |
| CF-SC-LPF-t3phpb | T1-php-b (p2 u2) | `e1524b965a6844479fe6630739650f2544a3999031eae91e9ab80990deb3f575` | 17,467,912 |
| CF-SC-LPF-t3cpya | T1-cpython-a (u1 p1) | `f84e79d70dc0e4bb53de693c23f57cd01008afbea90f77155785febae540745d` | 25,856,520 |
| CF-SC-LPF-t3cpyb | T1-cpython-b (p2 u2) | `dd7adf07481e216d42778270d1f0ca3d468e369b4e51a232bb38aaabff090da0` | 25,856,520 |

- **PHP and CPython split.** Each is split into two boots, as on Line B. The warm-up repeats the stage's first command,
  so php-b's and cpython-b's discarded run is a protected one.
- **CPython's stdlib tree.** It is Line B's trimmed tree (`cpy-keep.txt`): `tree.tar.xz` `f4151604` equals Line B's
  board cpya overlay's. Its .py sources are the same CPython 3.13.7. Its `_sysconfigdata` differs from this build's only
  in build paths.

## Twin and reader

**Twin.** `t3twin.sh` runs each payload as the port images' twins ran: run-trap-q-long.sh, the CF auipcgp twin, fw-y,
962M, under the lock.

**Reader: `t3-read-rt.py CAPTURE REFERENCE` (v1, `7f33fa7f`), and `t3-read-rt2.py` (v2, `d5a202ae`) for the PHP
halves.** It reads run time only, from `@@SPEC-END` up0/up1. Without a tick log
there is no cycles column.
- Each command's output is graded against the reference's same command: the sha256 and the check/oracle lines.
  SQLite is graded by its oracle lines alone, because its st.out carries timings.
- The control line and `TRAPTEST: done` are required, and faults are listed.
- Exit 0 is ok, 1 is DIFFERS / fault / VOID, 2 is missing data.
- v2 requires of a stage only the commands its reference carries, so a half boot (php-a: u1 p1) grades alone against
  its own twin. The PAIR line still needs all four, so the row comes from the joined call. On whole stages v2's output
  is byte-identical to v1's.

**Controls** (`reader-controls.txt`):
- the four Line B whole-stage board/twin pairs read SAME (exit 0), with v1 and v2 identical;
- a changed sha reads DIFFERS (exit 1);
- a changed SQLite oracle digit reads DIFFERS (exit 1);
- a dropped `@@SPEC-END` exits 2;
- php-a alone exits 2 under v1 and 0 under v2;
- php-a against php-b's twin exits 2 under v2;
- the joined PHP call reproduces Line B's published +1.995 %.

**Twin readings** (`results-twin.txt`, graded against the Line B board captures). FFmpeg, memcached, SQLite+mruby,
PostgreSQL, php-a, php-b, cpy-a and cpy-b all PASS: every output SAME, rc as Line B's, no fault. No boot passes wide
grants. The twins' seconds are QEMU's, not a measurement.

## Board readings (runtime lane's boots; regraded here, `results-board.txt`)

Each capture is regraded at source with the reader the pre-registration pins (runtime/b5b2-linux b5b2-t3lpf PREREG
d43a7d1a7356, Amendment 1 4624075497d8, Amendment 5 86d293bfbfb5), against its image's twin boot.log.
- The payload hash is checked against the runner's run.log.
- The readback after each boot names vc4k_e4040462f.
- Every output is SAME, there are no faults, and N=1 per pair. These are run times only.

| row | boot | stock s | protected s | change | repeat spreads | repeat boot | repeat change | Line B board (b42c8c644) |
|---|---|---:|---:|---:|---|---|---:|---:|
| FFmpeg | b2-T3A-01 | 69.00 | 68.85 | -0.203 % | 0.014 / 0.334 % | b2-T3G-01 | -0.217 % | +0.192 % |
| memcached | b2-T3A-02 | 227.59 | 229.12 | +0.670 % | 0.004 / 0.026 % | b2-T3G-02 | +0.630 % | +1.950 % |
| SQLite | b3-T3B-01 | 25.35 | 26.25 | +3.571 % | 0.039 / 0.152 % | b2-T3G-03 | +3.551 % | +2.745 % (wq1) |
| mruby | b3-T3B-01 | 415.39 | 430.45 | +3.624 % | 0.106 / 0.072 % | b2-T3G-03 | +3.741 % | +5.334 % |
| PostgreSQL | b2-T3C-01 | 507.87 | 547.37 | +7.777 % | 0.018 / 0.011 % | b2-T3G-04 | +7.696 % | +9.739 % (wq1) |
| CPython | b1-T3F-01 + 02 | 957.09 | 989.80 | +3.418 % | 0.010 / 0.086 % | b1-T3H-01 + 02 | +3.391 % | +5.233 % |
| PHP | b3-T3D-01 + 02 | 2364.84 | 2410.67 | +1.938 % | 0.344 / 0.144 % | b2-T3J-01 + 02 | +1.849 % | +1.995 % |

CPython and PHP each ran as two boots joined by reader v2: u1 p1 in the first, p2 u2 in the second, each after its own
warm-up. CPython ran on board 1 (Amendment 5). Line B's CPython and PHP figures are its 2026-11-30 boot pairs, which
had no warm-up. The repeats (runtime's Amendments 6-7) boot the same payloads; every one is regraded the same way, and
each differs from its first reading by at most 0.12 points.

- **The warm-ups.** SQLite's warm-up was the boot's first command, at 27.86 s against u1's 25.34 s. So the first-command
  kernel excess (wq1) fell in the discarded run.
- **Absolute protected cost against Line B** (arithmetic, not a measured cause):
  - SQLite: +0.90 s here, +0.87 s there, while its stock arm fell 20 % (31.70 to 25.35 s). Its percentage therefore rose.
  - mruby: +15.1 s here, +26.7 s there.
  - memcached: +1.53 s here, +4.65 s there.
  - PostgreSQL: +39.5 s here, +67.4 s there.
  - CPython: +32.7 s here, +58.7 s there.
  - PHP: +45.8 s here, +55.1 s there, while its stock arm fell 14 % (2760.05 to 2364.84 s).
  - No counter on these boots says where the difference goes.
