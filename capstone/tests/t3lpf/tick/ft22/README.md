# A tick log for the perl full test: TICKLOG_CAP 2^22, its kernel, payload and memory twin (board-free)

Nested lane, 2026-12-24. The runtime lane asked for this. It is board-free work only: no board session is
pre-registered here. Whether the cell gets a board, and whether it enters Table 3, is the project lead's call.

## Why

Table 3's perl run-time cell is the SPEC full test, about 23,750 s of board uptime per boot. The tickc tick log holds
2^20 records, which is 10,485 s at HZ=100 (`../PREREG-board-pl.md`). So the cycles cell was read on makerand alone, as
"perl (makerand)".

## 1. The cap alone keeps tickc's layout (`try-cap22.sh`, `try-cap22.out`)

The test was run on a cp -a of tickc/linux-6.1, with tickc itself untouched. It changes one line,
`#define TICKLOG_CAP (1UL << 20)` to `(1UL << 22)`, rebuilds the Image, and compares with the copy's own build from
before the change.
- **System.map is equal** in every symbol and address.
- **The vmlinux section sizes are equal:** text 3,383,666, data 6,235,924, bss 347,714.
- **.text differs in 2 bytes,** at the cap's immediates in `ticklog_record` and one more site.
- **.rodata differs in 10 bytes,** all in the version banner (build number and date).

The cap is a power of two, so the compare keeps one instruction. A cap that is not a power of two could change the code
size.

## 2. But the full test needs the pselect6 loader patch, so the kernel is tickc22p, a fourth layout

- **The patch is required.** The full test needs the pselect6 sigset-pack loader patch (1d4ecda3f49f). Without it,
  musl's select fails in the domain, sselect.t fails, and the full test's read gate (`@@PSEL protected = native`)
  fails. ftsv ran on kcf for this reason.
- **tickc does not have it.** tickc is fpga-final plus the tick log.
- **tickc22p** (`tickc22p-build-kernel.sh`) is tickc + TICKLOG_CAP 2^22 + that patch. The patch applied cleanly to its
  four files. The config equals fpga-final's apart from INITRAMFS_SOURCE.
- **Against the cap-22 tickc build:**
  - text size is equal, at 3,383,666;
  - one symbol is new, `sublet_copy_sigset_argpack_from_user`;
  - 11,551 of 17,574 text symbols moved, 11,504 of them by +52 bytes, starting at `sublet_kslot_tagged`.
- **This is the kcf against fpga-final difference again,** on the tick kernel. On makerand that difference alone came
  with a 2 to 3-point change in run time (`../results-board.txt`, the 2×2). A cycles cell read on this kernel sits on
  its own layout, and says so.

## 3. The payload, TK-SC-LPF-ft22 (`tickc22p-make-payload.sh`, `SHA256SUMS-TK-SC-LPF-ft22.txt`)

- fw_payload.bin `8a8fabf57c73b20b99cebbbd08f56297f82287eb4ce7daf6c697bc9fb550d0f5`, 23,759,368 bytes, keep=y,
  fast-path-refs=2. The Image is `a9c90f7b`.
- **Overlay `ovlt-ft22`:**
  - ftsv's overlay (`lpfports/ovl-ftsv`, stock stage then heads stage);
  - plus the ZZ-TICK-dump stage (`bf839e557b6de538`, the other TK images' stage), appended to stages.order with a
    stage bound of 14,400 s.
  - Its /init is ftsv's, unchanged.
- **Firmware, DTB and FW_FAST_RDTIME** are the TK images': tickc/sbi-tick, fpga-final's sstc DTB.

## 4. The memory twin, `tktwin/ft22-mem` (`tick-twin-ft22.sh`, 2026-12-24 08:27-09:40 +08)

The twin is tick-twin.sh with -icount shift=7, Sstc on, 962M, and the M-path twin firmware.
- **The only change** is a twin-only /init (`twin-init-mem`). It is ftsv's /init plus a silent sampler that reads
  MemAvailable every 15 s and prints the minimum after each stage. The payload does not carry it.
- The twin boot.log sha16 is `70217cec92a503bc`. Its result lines are in `twin-result-lines.txt`.

| reading | value |
|---|---|
| tick table allocated | 4,194,304 records of 44 bytes (176 MiB, vmalloc) |
| MemTotal | 956,048 kB |
| min MemAvailable, stock stage | 679,640 kB |
| min MemAvailable, through the heads stage | 673,280 kB |
| records at freeze | n = 2,438,786, lost = 0 (58 % of the cap) |
| dumped table | 107,307,208 bytes; the sha256 and the size decoded from the console both match `@@TICKLOG-SHA`; header TICKLOG3, cap 4,194,304, rsz 44 |
| dump on the console | 7,122,391 base64 characters |
| perl stages | both MISS on specdiff 1/2 (leaky-magic.t), as ftsv on the board and its twin; FT-READ-GATE PASS on each (PSEL native = protected = 138, makerand.out `539d02dc`, test.out `d9e88cdc`) |

The ZZ-TICK-dump stage reads MISS in grade-spec-chain-v2.py because it is not a SPEC stage, and that grader is not the
cell's reader. The QEMU seconds are not a measurement.

## What this establishes, and what it does not

- **Establishes:**
  - a 2^22 table fits a full-test boot, with about 657 MiB still available at the sampled minimum;
  - the cap does not overflow (58 % used);
  - the dump survives the console intact;
  - the full test's outputs and read gate are unchanged on tickc22p.
- **Does not establish:**
  - **Board memory.** The sampler is 15 s, so short peaks can fall between samples. QEMU's 962M is not the board's
    memory map, though MemTotal agrees to 1 MB.
  - **The board dump time.** Twin tables compress far better than board tables, because -icount deltas are regular. The
    t3pl board capture was about 6 times its twin's (1,672,752 against 284,293 bytes). By that ratio, about 40-45 MB of
    console. At the 5.1-6.7 KB/s the phpa and t3pl dumps ran at, that is roughly 6,000-9,000 s of dump. A boot would
    then need a bound of at least 36,000 s.
  - **A reader.** No grader reads a full-test tick capture yet. t3tick-grade.py expects init-t3's stages.
  - **Layout.** Anything about which layout is "the" layout. tickc22p is a fourth one.

## 5. The reader, the row twin and the board pre-registration (2026-12-26, `../PREREG-board-pl.md` Amendment 5)

These close two of the gaps listed above, the reader and the dump-time estimate. The pre-registration covers memory,
layout and N.
- **`ft-tick-read.py`** reads a full-test tick capture with `t3-read-board.py`'s arithmetic on the full test's own
  markers. Its fifteen controls are in `reader-controls.txt`, made by `controls.sh`, and all fifteen give the expected
  exit status.
- **`tick-twin-ft22-on.sh`** is the twin run with the payload's own /init, so without the memory sampler. Its counts
  are within 0.09 % of the opcount reference for makerand on both arms. The memory twin's were 0.90 % high, which is
  the sampler. Result lines: `twin-on-result-lines.txt`.
- **`orch-ft22.sh`** is the board session: the runtime lane's orch-kff.sh, with the reader as a read gate and a bound
  of 40,000 s.
