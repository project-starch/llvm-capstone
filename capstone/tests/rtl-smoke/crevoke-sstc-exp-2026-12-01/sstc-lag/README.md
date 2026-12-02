# sstc-lag: is a stale STIP taken after a stimecmp write? (2026-12-02, sim, Full eb0eed044 and Plain c2733742c)

## The question

On the board, b5b2-sstc-full's perl makerand stage on eb0eed044 ran +3.0 % SLOWER with Linux writing stimecmp itself
(the "_sstc" DTB, arm c) than with Linux calling SBI set_timer (arm b). On Plain c2733742c the same change ran
-0.34 %. The runtime lane reported this.

The runtime lane's hypothesis:
- On both cores, STIP is registered twice after the compare. A `csrw stimecmp` drives stimecmp_q, then
  stip_q <= (mtime_q >= stimecmp_q), then mip_q (csr_regfile.sv:2361-2362 and :3559-3561 at eb0eed044). mip.STIP
  therefore keeps its old level for about 3 cycles after the write.
- If Linux re-opens the interrupt inside that window, every tick takes a spurious second S-timer interrupt. That
  would be expensive on Full's trap route.

## The test

`sstc-lag.S` is a bare M→S test; the same ELF ran on both cores. The header lists the bits.
- **Setup:** each arm makes STIP stale-high first (stimecmp = 0, sip.STIP polled to 1, SIE and STIE clear).
- **Arms:** each arm follows the kernel's order, `csrs sie, STIE` then `csrw stimecmp, <far future>`. It then opens
  the S interrupt k = 0, 1, 2, 3, 4, 6 or 8 instructions later:
  - by `csrsi sstatus, SIE` (bits 2-8);
  - by `sret` with SPIE = 1 (bits 9-15).
- **wfi:** right after the write (bit 16), 200 instructions after it (bit 17), and with no write (bit 18).
- **Controls:** an expected-taken arm (bit 0) and an expected-not-taken arm (bit 1).
- **Handler:** the S handler has the kernel's shape: it counts the interrupt, clears sie.STIE and srets.

The kernel's order is the same in 6.1 (the board kernel, trapk/fpga-final/linux-6.1
drivers/clocksource/timer-riscv.c:32-46, handler :109-117) and in 6.4.14. The header and PREDICTIONS.txt name 6.4.14,
which is the tree first read here, and are kept as run.

PREDICTIONS.txt was written at 06:16:21Z, before either run. It predicts gp 0xA50001: no spurious interrupt, both
controls as designed, a wfi straight after the write waking at once, and the same reading on both cores.

## The readings

| core | tree | result |
|---|---|---|
| Full | comb-wt eb0eed044, clean | gp 0xA50001 (printed `tohost = 10813441`), 26,640 cycles |
| Plain | sstcp-wt c2733742c, clean | gp 0xA50001 (printed `tohost = 10813441`), 7,931 cycles |

- ELF sha256 97beca70c4c630b0…. The harness prints gp, not the raw tohost value; PREDICTIONS.txt's tohost figure
  assumed the raw value.
- **No spurious S-timer interrupt** was taken in any of the 14 arms on either core: bits 2-15 are all 0. The
  expected-taken control fired (bit 0); the expected-not-taken control did not (bit 1).
- A wfi right after the write wakes at once (bit 16 = 1), because wfi's wake test (`mip_q & mie_q`,
  csr_regfile.sv:3241) sees the stale level in its commit cycle and the core does not halt. 200 instructions later it
  sleeps to the compare (bit 17 = 0). With no write it wakes at once (bit 18 = 1, the positive control).
- **First cut:** in m_handler, the branch to `1f` resolved to RVTEST_FAIL's own `1:` label, so the run ended in the
  fail loop after completing every arm. Full's commit trace of that cut still shows x20 = 0x50001 at its last update,
  and the S handler entered exactly once (the control). The label is renamed to `7:`.

## Conclusion

The runtime lane's mechanism is not in the RTL, on either core:
- The kernel's order writes stimecmp with SIE clear.
- Neither re-opening path takes the stale level, even with no instructions between the write and the re-open.
- The lag can only turn a wfi placed immediately after the write into a non-sleeping wfi. The kernel's idle path
  programs the timer hundreds of instructions before that wfi.

The +3.0 % therefore needs another explanation. The runtime lane is measuring interrupt and context-switch rates in
(b) and (c) on the board.

## The board side

The runtime lane's record is llvm-capstone 204c90d8b94e, capstone/tests/rtl-smoke/b5b2-sstc-full-2026-12-02/RESULTS.md.
It lists this test as exclusion 2. On the board, lbm, nab, xz and mcf run 1.3-1.6 % faster in (c), so the direct write
has no general cost per tick. perlbench's 2.3-3.0 % slowdown in (c) stays unattributed there, after the interrupt
rate, the clock, the TWC, the DTB's length and CREVOKE restarts were also excluded.
