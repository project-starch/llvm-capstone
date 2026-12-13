# su1c: the suites kit rebuilt for Optimized (compiler lane, 2026-12-13)

The 103 programs of su1 (README.md above), rebuilt with the native configuration of Optimized: lp64d, and the two
parity options `-capstone-no-pre-lla` and `-capstone-cap-addr-trunc-free`, with the timer (c) device tree. Board-free
preparation, asked by the runtime lane, which pre-registers any boot. Recipe a, agreed with runtime: the suites row was
built by B5TL1's recipe (no auipcgp), and each Optimized native kept its own row's recipe.

## Images

- **One change from su1's build:** the SDK is perf/cclever/arms/LPFA (the SDK of the Optimized x264 and +Spatial perl
  natives) instead of B5TL1. It is lp64d, uses llvm-parity's clang and lld, and adds the two options to B5TL1's three
  flags. Everything else is su1's command: build.py `--mode capstone --layout default`, `-DBENCH_USER_COUNTERS`, K0.
- **Checked on the build log:**
  - all 321 compile lines carry the LPFA driver, both options, B5TL1's flags and `-DBENCH_USER_COUNTERS`;
  - all 148 links use llvm-parity's ld.lld, the lp64d runtime and the SDK's own link.ld.
- ELF e_flags read 0x5 (RVC, double-float ABI) against su1's 0x1. All 103 images differ from su1's.
- build.py also requires a heap-layout file that records the SDK's allocator objects. su1's records B5TL1's only, so
  heap-layout.py was run over the LPFA SDK (sha16 b018dc2e689c72f7). Under `--layout default` the link does not use it.
- **Control:** the same command on the B5TL1 SDK reproduces su1's 103 K0 images byte for byte.
- Image hashes: su1c-images.sha256.

## Overlay and payloads

- **Overlay:** make-suite-stages.py (this folder's) with su1's arguments. Over su1's images the same command reproduces
  su1's overlay, steps.tsv and images.sha256 byte for byte. Over the new images the overlay has su1's 112 files, and only
  the 103 images differ. steps.tsv is su1's (440 steps, seed 20261026); init is 6462764bf874814d, as su1 and the
  Optimized SPEC kits. The PERF lines keep su1's arm label B5TL1, which make-suite-stages.py writes.
- **Payloads:** trapk's make-payload.sh, CF from fpga-final and CS from fpga-final-spatial, FW_FAST_RDTIME=y, and the
  device tree caplifive-b5b2-sstc.dtb (daf7b7ffffc3afd2, the same file in both trees), as the Optimized SPEC kits.

  | arm | fw_payload.bin sha256 | bytes | Image sha256 |
  |---|---|---:|---|
  | CF | f53014e7fdef081c8082c76595afcd41254ba0983d99ce8abac248bf8741b4aa | 23,759,368 | bb4fa9d852eababd |
  | CS | 6d982d33d86f32d779ed6fbfda22ba92ff1d4fedf263ecaa98d25660f45b73bb | 23,759,368 | 4099da4364346eeb |

  - Both share overlay.cpio 7b644d01d814c2f4 and initramfs c5fab2f00ca0146a.
  - Each Image is found byte for byte inside its fw_payload.bin at 0x200000.
  - Each payload holds `rv64imafdc_sstc` once and no plain `rv64imafdc`.
  - The size is su1's (buildroot padding): under the 26,000,000 B cap, above C10's 20 MB working budget.

## The twin replay: SUITE-TWIN PASS

The recipe is su1's: each payload's own Image, CF on qemu-crv and CS on the spatial-only QEMU, fw-y, BOOT_MEM=962M,
run-trap-q-long.sh, under the global QEMU lock. One change: the twin cpu runs with sstc=true, the board's timer (c);
su1's twin ran sstc off. The firmware reports `time,sstc`.

| arm | boot.log sha256 | stages | END lines, rc=0 | BENCH lines | programs |
|---|---|---|---|---:|---:|
| CF | 4a3c370f586ac2ad | SU-ctrprobe rc=0, SU-su1 rc=0, TRAPTEST done | 440, 440 | 2,420 | 103 |
| CS | 5570ab478fb51ea4 | SU-ctrprobe rc=0, SU-su1 rc=0, TRAPTEST done | 440, 440 | 2,420 | 103 |

- suite-twin-read.py exits 0: every program's check is one value, and all 103 are equal between CF and CS. The counter
  probe's four runs end rc=132.
- The same reader over su1's CF twin log and this CF log also exits 0: the lp64d images compute su1's check values.
- **The reader fired on this capture:** one BENCH line's `check=0x0` set to `0x1` in a copy of the CS log exits 1
  (two distinct checks); the same change on all 24 of one program's lines exits 1 (CF and CS differ).
- **A limit of the reader:** a BENCH line that does not match its pattern is skipped, not counted as an error. It
  requires at least one line per process and prints the total, so the total must still be read against the
  schedule's 2,420.
- ctrgate.py and ctrgate2.py FAIL on both arms, as on su1's twin; the twin is not instruction-exact, and the gates are
  for the board.

**Does not establish:** any timing. Whether the kit runs is the lead's decision.
