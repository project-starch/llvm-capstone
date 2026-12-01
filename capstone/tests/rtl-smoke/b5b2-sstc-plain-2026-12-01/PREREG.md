# b5b2-sstc-plain-2026-12-01: what a hardware time CSR and Sstc buy the Plain arm (PREREG)

Runtime lane, 2026-12-01. Written before any boot of the Sstc bitstream and before this kit's twin replay is read.

## Why

The lead asked for Sstc, measured. Neither Line B core has a hardware `time` CSR or Sstc (rtl lane, from the source
of both trees). Every rdtime therefore traps to M-mode firmware (the fast path takes about 119 cycles), and every
timer tick and set_timer goes through M-mode. The rtl lane built an EXPERIMENT bitstream on rvbase 8db8f9cda that
adds both: commit c2733742c, the CLINT's mtime exported to the core, the time CSR read in hardware, stimecmp,
menvcfg.STCE, and STIP from a registered compare.

The build passed all three keys on leffe: WNS +13.252 ns, placed LUT 72,131 (+140), no routing errors. The bitstream
is sha256 da682bcdd34e0ae4cf27d0b0d2d073885ea5c34fe321312a1d1ccf45971a157f, 11,443,722 B. It is not a campaign seal.
This kit measures the Plain side; the Full side is measured on the rtl lane's Full experiment seal in its own session.

## The configurations: the same images, one variable at a time

| | bitstream | firmware and kernel | DTB riscv,isa | images |
|---|---|---|---|---|
| (a) | rvbase 8db8f9cda | the Plain campaign's | rv64imafdc | the Plain campaign's rows (no new boot) |
| (b) | **Sstc experiment** | the same | rv64imafdc | **the campaign's own payloads, unchanged** |
| (c) | Sstc experiment | the same | **rv64imafdc_sstc** | PLMs-<g>: the campaign's overlays with only the DTB changed |

What each step changes:
- **(a)→(b)** changes the bitstream only. rdtime no longer traps (the hardware time CSR). OpenSBI detects Sstc by its
  own probe and serves the kernel's SBI set_timer with stimecmp (sbi-keep sbi_timer.c:140-146).
- **(b)→(c)** changes the DTB only. Linux sees "_sstc" and writes stimecmp itself, with no SBI call per tick.

**What "only the DTB changed" means, checked.** PLMs-<g>'s kernel Image differs from the campaign's PLM-<g> Image
only in the version string (two places, the build number and time) and the GNU build-id note. That is a byte-run
compare: 13 runs, all of them inside those three fields. The overlays' overlay-files.sha256 are equal, and the
firmware carries FW_FAST_RDTIME.

Payloads (fw_payload.bin):

| image | sha256 | bytes |
|---|---|---|
| PLM-g4mk (a, b) | 64ed3f3a12884d5ac74a4403c0cd845b08cd38815fd202cd78807087bc53b4f8 | 19,564,552 |
| PLM-g1b (a, b) | 35cbcd318cba587e09e6495202be3af5cf3c2d777c491ee0786b5f0c9d54cdf2 | 19,564,552 |
| PLMs-g4mk (c) | 4204aa4c391dd2ad59a5597adb4bd3c67487de478ab6793a4dbed11899fc3dd8 | 19,564,552 |
| PLMs-g1b (c) | 50840d933f651a4f5108cab5ff62041eb5332ed4dde96ec34319bf8b6ce85d7e | 19,564,552 |

## Twin replay (before any boot)

`twin-plain-sstc.py` is twin-plain.py with `-cpu rv64,sstc=true`, the only change. It boots PLMs-g4mk. QEMU's own
device tree then advertises Sstc.

Required before any boot:
- QSTEP-END rc=0;
- the Plain grader PASS;
- every output hash equal to the Plain twin's;
- the kernel prints "Timer interrupt in S-mode is available via sstc extension".

This is read into an amendment.

## The session (proposed; board 2, the rvbase board)

1. Flash the Sstc bitstream: sha256 checked before, the name read back after. rvbase is the known-good fallback.
2. **(b) PLM-g4mk** is the Tier 1 boot. It must reach `Run /init` and `control plain-smoke rc=7`. Its OpenSBI banner's
   extension line must name sstc, and the kernel must NOT print the Sstc timer line. If it does not boot, the session
   flashes back and stops.
3. Then **(c) PLMs-g4mk, (b) PLM-g4mk, (c) PLMs-g4mk, (b) PLM-g1b, (c) PLMs-g1b**. Every (c) boot must print the Sstc
   timer line, and every (b) boot must not.
4. Flash back to rvbase, or to b42c8c644 if the board's queue needs it.

That is N = 2 for perlbench and N = 1 for g1b's four stages, about 6.5 h. Gates, read gate and grading are the Plain
campaign's. Times come from `@@SPEC-END up0 up1`.

## Predictions (before any reading)

The rtl lane's per-tick bound: a hardware time CSR plus Sstc remove 1,000-2,500 cycles per 100 Hz tick (the M-mode
timer interrupt, the set_timer ecall and the tick's rdtime traps), out of 250,000 cycles per tick period. That is
0.4-1.0 % of a busy stage's time.

- **X1.** Every boot passes, and every hash equals the Plain twin's.
- **X2.** (c) is faster than (a) on every stage, by 0.2-2.0 %.
- **X3.** (b) lies between (a) and (c) on every stage, or within 0.05 % of one of them.
- **No band** on how the gain splits between (a)→(b) and (b)→(c).

What each outcome would mean, written now:
- **(c)/(a) within ±0.1 %.** The M-mode tick path is not where Plain's tick time goes. The kernel's tick work and
  cache refill are. A Sstc bitstream is then not worth a campaign change.
- **(c)/(a) of 0.4-1.0 % or more.** Sstc pays at about the rtl lane's bound. A campaign change would apply to both
  arms (Full's experiment seal carries the same change) and is the lead's call.

## Does not establish

- Anything about Full. That comes from the Full experiment seal (eb0eed044, the rtl lane's 5 Dec session).
- Whether the gain survives on longer or tick-heavier workloads beyond these five stages.
- Any campaign row: this bitstream is an experiment.

## Amendment 1 (runtime lane, 2026-12-02): the twin replay read; the seal; before any boot

**Twin: PASS, as required.** `twin-plain-sstc.py` (`-cpu rv64,sstc=true`) booted PLMs-g4mk (boot log
sstcexp/twin/PLM-g4mk, 29 s of guest time).
- **Firmware.** OpenSBI prints `Boot HART ISA Extensions  : time,sstc`.
- **Kernel.** It prints `riscv-timer: Timer interrupt in S-mode is available via sstc extension`.
- **Grade.** grade-spec-chain-v2-plain.py with the Plain stage root reads PASS: specdiff 1/1, 557 hashes, 0 differing
  from the Plain campaign twin's.
- **The kernel-line check separates the configurations.** The Plain campaign twin's log (sstc=false) carries that
  line 0 times.

**The seal.** rtl lane, Addendum 9 part 8 at land/rtl-crevoke-levers 11f2ec3b8f93: gate and build graded PASS.
- File: bitstreams/caplifive_rvbase-matched-ic32k-dtlb64-sstc_c2733742c.bit, mode 444, 11,443,722 B, sha256
  da682bcdd34e0ae4cf27d0b0d2d073885ea5c34fe321312a1d1ccf45971a157f, equal to leffe's hash and the tarball's .bit.
- Registered under "Named seals" in docs/ref/board-bitstream-default.md, for pre-registered sessions only.
- The fallback is rvbase 8db8f9cda.

**The session** is the board lane's orch-sstc.sh, after its dry run of 9 scenarios. It runs on board 2 after the perl
full test's Plain run 2, while rvbase is resident. The order, checks and read gate are as above. A configuration-check
failure stops the session with rc 4, flashes back, and no later boot runs.
