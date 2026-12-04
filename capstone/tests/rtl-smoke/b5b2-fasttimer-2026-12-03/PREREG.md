# b5b2-fasttimer-2026-12-03: a firmware fast path for the timer, on both arms (PREREG)

Runtime lane, 2026-12-03. Written before any boot of these images. This is lever 2 of the 2026-12-03 performance audit,
which the lead approved ("делай всё").

## Why

Without Sstc, every 100 Hz tick takes two machine-mode round trips: the machine timer interrupt, and the kernel's SBI
set_timer call. Each runs the full OpenSBI trap path, and on Full the keep-tags path saves and restores all 31
registers with STC/LDC.
- A round trip costs 1,932 cycles with keep-tags against 1,138 stock (b5b2-linux RESULTS:49-59).
- Full pays 0.9-1.5 pp more per tick than Plain (b5b2-tickshare).

Only rdtime had a fast path (FW_FAST_RDTIME: 1,940 → 119 cycles).

## The change

FW_FAST_TIMER, on the sbi-keep branch runtime/fast-timer (fw-fast-timer.diff in this kit; base 25b14da6). It is enabled
only on a single-hart ACLINT mtimer with 64-bit MMIO and no Sstc. From S or U, in the trap entry, without the C part, it
answers:
- **the machine timer interrupt,** as sbi_timer_process() does without Sstc: MIE.MTIE cleared, MIP.STIP set;
- **SBI TIME set_timer** (ecall from S, a7 = SBI_EXT_TIME, a6 = 0), as sbi_timer_event_start() does without Sstc:
  mtimecmp = a0 by one 64-bit MMIO store, MIP.STIP cleared, MIE.MTIE set, a0 = a1 = 0, mepc + 4. The one difference: the
  firmware PMU counter SBI_PMU_FW_SET_TIMER is not incremented.

It uses only t0 and t1, saved with STC/LDC on keep-tags and sd/ld on stock.

**QEMU validation (generic platform, keep-tags, the IRQ probe image IRQb-g4mk):**
- **Real build.** Boots, timer interrupts 100.00/s in the busy loop and during the stage, perlbench grade v2 PASS.
- **Positive control:** a sabotaged build whose set_timer fast path writes mtimecmp = a0 + 2^40. It shows 0 timer
  interrupts, and the 30 s sleep never returns (boot TIMEOUT). So the fast path is the one that runs.

## Images

The campaign's own overlays unchanged (CF: SP-B5TL1-<g>; Plain: plaincamp/ovl/<g>) on the campaign kernels. Firmware is
built from the branch with FW_FAST_RDTIME=y FW_FAST_TIMER=y, by build-fasttimer.sh.

| image | sha256 | bytes |
|---|---|---|
| CFT-g4mk | 7009e240a8fd4c065d38aa3bb4222dbc63c88254c916b742aac4213af84b1ee5 | 19565064 |
| CFT-g1b | 76fbf1833e1916ca26603738dd5c3162ce5bb2359021cb399db8848be3a1f624 | 19565064 |
| PLMT-g4mk | 2460ebaf43ee676b379cb8b4a629911d808d4f15426bd848c3ffff9d08fe0771 | 19564552 |
| PLMT-g1b | c2102667dc3634d7114e1dc6c6bd6b806329fdb1aa9196041c77debface63c8c | 19564552 |

## Sessions (proposed)

- **CFT on b42c8c644:** CFT-g4mk, CFT-g1b, CFT-g4mk.
- **PLMT on rvbase 8db8f9cda:** PLMT-g4mk, PLMT-g1b, PLMT-g4mk, with a flash and flash back.
- Boot 01 of each arm is the Tier 1 of the fast-timer firmware on that seal.
- Gates and grading are the campaign's.

The references are the campaign means (CF: b5b2-campaign; Plain: b5b2-plain-campaign). The campaign measured the board
offset at about 0.06 %.

## Predictions (before any reading)

- **T1.** Every boot passes, and every hash equals the campaign's.
- **T2.** Plain is faster than its campaign mean on every stage, by 0.3-1.5 %.
- **T3.** Full is faster than its campaign mean on every stage, by 0.6-2.5 %.
- **T4, the lever's point.** On every stage Full gains more than Plain, so Full/Plain falls. No band on the size.
- **If T4 fails,** the fast path is not a gap lever. It stays an absolute speed-up of both arms, which is the lead's
  call.

## Does not establish

- Anything with Sstc. With Sstc the timer never enters M, and this path is not taken.
- gcc, imagick and x264, which are not run here.
