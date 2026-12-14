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
- **CPython** runs through `t3lpf/cpytree`: symlinks to the tree, except `capstone/ports`, which is a copy. In that copy
  one edit is made: `prepare-cpython-capstone.sh`'s two hard-coded `-target-abi lp64` lines read the variable.
- **PHP** runs the driver's php steps one by one. The port prepares its musl in a cache of its own, because the tree's
  `prepare-musl-capstone.sh` is not idempotent with its stacked mallocng patches 0012-0014: once 0013 is in, 0012 no
  longer reverses. So the driver's second prepare in one cache fails.

Every image's float-ABI flag is checked: e_flags 0x5 (RVC and double), against 0x0 on Line B's trap images.

Each port changes the opcode census (`scan_illegal.py`) exactly as on Line B:

| row | protected minus stock |
|---|---|
| FFmpeg | +10 CDERIVE, +3 CREVOKE |
| memcached | +16 CDERIVE, +5 CREVOKE |
| SQLite | +10 CDERIVE, +5 CREVOKE, +14 CRENEW |
| mruby | +2 CDERIVE, +2 CREVOKE |
| PostgreSQL | +82 CDERIVE, +6 CREVOKE |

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

## Twin and reader

**Twin.** `t3twin.sh` runs each payload as the port images' twins ran: run-trap-q-long.sh, the CF auipcgp twin, fw-y,
962M, under the lock.

**Reader: `t3-read-rt.py CAPTURE REFERENCE`.** It reads run time only, from `@@SPEC-END` up0/up1. Without a tick log
there is no cycles column.
- Each command's output is graded against the reference's same command: the sha256 and the check/oracle lines.
  SQLite is graded by its oracle lines alone, because its st.out carries timings.
- The control line and `TRAPTEST: done` are required, and faults are listed.
- Exit 0 is ok, 1 is DIFFERS / fault / VOID, 2 is missing data.

**Controls:**
- four Line B board captures against their twin captures all read SAME (exit 0);
- a changed FFmpeg sha reads DIFFERS (exit 1);
- a changed SQLite oracle line reads DIFFERS (exit 1);
- a dropped `@@SPEC-END` exits 2.

**Twin readings** (`results-twin.txt`, graded against the Line B board captures):
- FFmpeg PASS: four outputs SAME, rc 5 each.
- memcached PASS: four SAME, rc 0 each.

Neither boot passes wide grants. The twin's seconds are QEMU's, not a measurement.
