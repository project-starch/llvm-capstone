# b5b2-sstc-full-2026-12-02: RESULTS (runtime lane, 2026-12-02)

Sstc and the time CSR on the Full arm, on the rtl lane's named experiment seal eb0eed044. See PREREG.md: 32babc3c6665,
then Amendments 1 to 6 (4b2d3ca3b808, e318ac91320f, c3c03678f061, 6463e884e479, f8397ed8fe62, 6cc3a77f1b59). Each was
pushed before the boots it governs.

## The sessions (all on eb0eed044, every flash read back, b42c8c644 restored at each end)

| session | board | boots | captures (uart sha256, first 16) |
|---|---|---|---|
| sstcf-b3-20261201T1830 | 3 | 6 READ | (b) effa8c72354e40d9, 3883dbf149bc2dd6, 9f72dd010ddafbcb; (c) a66dec31adf7f5fb, 1ac7baf9c01eb65a, 77bf09eb814e714e |
| irq-b3-20261202T0633 | 3 | 2 READ | IRQb 7cd8077ba1c05ff6; IRQc 44df21d0c67160ad |
| hpm-b1-20261202T1431 | 1 | 3 READ | HPMb 0d2f2587cc0f0692; HPMc 3b212c0a646b7dde; HPMx 10f7d194efc6a525 |
| hpmB-b1-20261202T1550 | 1 | 2 READ | HPMBb 3676930d214306ca; HPMBc 42c91f436503a862 |

- **Configuration checks held on every boot.** OpenSBI's extension line names sstc. The kernel's Sstc timer line is
  present in each (c) image (CFs, IRQc, HPMc, HPMBc) and absent in every other.
- **Every perlbench and g1b grade is PASS.**
- **The probe gates held.** The IRQ boots carry 5 + 5 lines. The HPM boots carry 5 `@@HPM` lines and the HPMFW line
  with trap=0 and counters 3..8 enabled and U-readable.

## The timings (sstcf)

(a) is the b5b2-campaign CF means on b42c8c644. perlbench is makerand, N = 2; g1b's stages are N = 1.

| stage | (a), s | (b), s | (c), s | (b)/(a) − 1 | (c)/(a) − 1 | (c)/(b) − 1 |
|---|---|---|---|---|---|---|
| perlbench | 277.61 | 275.44 | 283.70 | −0.78 % | +2.20 % | **+3.00 %** |
| lbm | 1,015.57 | 1,005.05 | 991.61 | −1.04 % | −2.36 % | **−1.34 %** |
| nab | 727.43 | 721.16 | 711.46 | −0.86 % | −2.20 % | **−1.35 %** |
| xz | 4,694.83 | 4,648.29 | 4,584.03 | −0.99 % | −2.36 % | **−1.38 %** |
| mcf | 6,367.27 | 6,297.11 | 6,199.39 | −1.10 % | −2.64 % | **−1.55 %** |
| **geomean, the five** | | | | **−0.96 %** | **−1.49 %** | **−0.54 %** |

- **F1 holds.** Every boot passes, with every hash equal to the twin's.
- **F2 holds on the four g1b stages,** each beyond its upper bound, and **misses on perlbench.** The probe sessions
  repeat perlbench's step: +2.44 % (IRQ), +2.27 % (HPM pass A), +2.74 % (HPM pass B).
- **F3, no band:** (b)/(a) is −0.8 % to −1.1 % per stage. It mixes the time CSR, OpenSBI's stimecmp and the one-pass
  CREVOKE, and is not split.

## Why perlbench is slower in (c): the probes

What the probes rule out, and what they show only over the stage window. Checked by a claim-auditor pass over the raw
captures before landing. Its corrections are included here.

1. **Not the interrupt count (IRQ session, Q2).**
   - Timer interrupts during the stage read 99.58/s in both.
   - All interrupts read 108.97/s against 108.92/s.
   - Context switches read 18.29/s against 18.10/s.
   - A 200,000-iteration shell loop is 1.4 % faster in (c).
2. **Not a spurious interrupt from STIP's lag.** The rtl lane's sstc-lag.S in simulation, on both cores, took 0
   interrupts in 14 arms, and its controls fired.
3. **Not a clock artefact.** Stage cycles per uptime-second are 24.892-24.896 MHz in every probe boot.
4. **perl's gap in cycles is a wall-clock conversion, not a counter of perl's cycles.**
   - The gap is 6.3-8.3 s, which is 156-206 M cycles at 24.89 MHz: 156 M in pass A, 187 M in pass B, 206 M in sstcf.
   - The stage window's cycle delta agrees with it once the stage's other phases are subtracted.
5. **Not the TWC as the main carrier (HPM pass A, H2).**
   - Cycles in a tag phase grow by 7.4 M (+1.37 %) over the stage window, and tag writes by +0.07 %.
   - ev25 (TWC-freed loads) swings widely between boots: +20.7 % in (c), and −63.6 % in HPMx, which also takes the SBI
     timer path.
6. **Not the DTB's length or layout (HPMx).**
   - A DTB of the Sstc DTB's exact length, rv64imafdc_xpad, keeps the SBI timer path. It times perlbench at 275.02 s,
     −0.39 % against HPMb.
   - That is inside the five (b) readings (274.52-276.29 s) and 7 s below the lowest (c) reading.
   - ev24/26/27/28 and L1D are within ±1.2 % of HPMb's.
   - This does not show that physical placement differs between (b) and (c) at all.
7. **Not CREVOKE restarts.** By the rtl lane's source reading, an interrupted L3 CREVOKE resumes at the next chunk,
   bounded near 750 cycles. Covering the gap would need thousands of cycles per tick.
8. **The instruction side, over the STAGE WINDOW only (HPM pass B, B2 fires as pre-registered).** Net of the sleep
   background:

| event, perlbench stage window | HPMBb | HPMBc | (c)/(b) − 1 |
|---|---|---|---|
| ev3 ITLB misses | 25,037,749 | 28,220,172 | **+12.71 %** |
| ev1 L1I misses | 63,885,346 | 71,940,701 | **+12.61 %** |
| ev4 DTLB misses | 200,502 | 194,299 | −3.09 % |
| ev29 lifetime-table walks | 54,709 | 100 | −99.8 % |
| ev30 cycles in those walks | 611,758 | 7,887 | −98.7 % |
| ev23 R-43 replays | 440,030 | 1,287 | −99.7 % |
| instret | 4,822,560,996 | 4,811,166,732 | −0.24 % |

- **The window is not perl alone.** The stage window is setup (~16 s), perl (274.5 / 282.0 s), and ~180 s of run.sh's
  per-file `sha256sum` loop with gzip and base64.
  - That loop is CPU-bound shell and exec work, and ITLB-heavy: the shell loop misses 6.3 ITLB per k instructions.
  - So how much of the +3.18 M ITLB and +8.06 M L1I misses lies inside perl is **not measured**.
  - The only guide is directional. In every other fixed-work window (c) reads lower: busy loop ITLB −2.4 % and L1I
    −6.7 %; sleep −31 % and −4.6 %.
- **N = 1 per configuration for the counters.** The busy loop's L1I differs by 6.7 % between two boots doing identical
  work. So +12.6 % is about twice the largest same-work difference seen: suggestive, not established. The timing gap
  itself is solid: five pairs on two boards do not overlap.
- **M-mode fetch is untranslated,** so (b)'s firmware path cannot add ITLB misses. Any extra misses in (c) are S- or
  U-mode.
- **Lifetime-table walks occur only while a capability context runs.** They read 0 over the sleep and the shell loop.
  In (b) that is about 2 walks per tick of perl's window, and 0 in (c). They cost about 0.6 M cycles, too small to
  matter.
- **Gate note.** Amendment 5 quoted the twin's `inh=0xfffffe00`. On silicon every HPMFW line reads `inh=0x0`, because
  mcountinhibit resets to 0 on this core. The board gate applied the intended condition, bits 3-8 clear (and scounteren
  bits 3-8 set), not the literal string.
- **H3's 0.5 % band is missed by HPMBc:** 282.03 s, −0.59 % against the sstcf (c) mean, on a different board. Pass A is
  inside.

9. **Inside perl itself (HPM passes C and D, Amendments 7-8): settled as instruction-side, demand misses.**
   - Each pass reads (b), (c), (b), (c) on board 2, on eb0eed044. The window is the 121 s of heartbeat snapshots that
     fall entirely inside perl: 517.5..639.4 s of uptime in all eight boots.
   - Per 1,000 instructions:

| boot | L1I misses (ev1) | ITLB misses (ev3) | mispredicts (ev10) | fetch-empty cycles (ev15) | I$ accesses (ev16) | IPC |
|---|---|---|---|---|---|---|
| C-01 (b) | 6.694 | 7.996 | | | | 0.4606 |
| C-03 (b) | 5.848 | 7.502 | | | | 0.4616 |
| D-01 (b) | 6.682 | 7.762 | 36.821 | 404.2 | 1,645.9 | 0.4605 |
| D-03 (b) | 6.300 | 7.565 | 36.948 | 395.9 | 1,636.3 | 0.4618 |
| C-02 (c) | 10.428 | 8.533 | | | | 0.4456 |
| C-04 (c) | 9.152 | 8.935 | | | | 0.4491 |
| D-02 (c) | 10.614 | 8.583 | 36.259 | 491.4 | 1,752.1 | 0.4454 |
| D-04 (c) | 9.612 | 8.683 | 36.033 | 473.5 | 1,733.3 | 0.4490 |

   - **The ranges do not overlap in four boots per arm:**
     - L1I misses 5.85-6.69 in (b) and 9.15-10.61 in (c), +54 % on the means;
     - ITLB misses 7.50-8.00 against 8.53-8.94, +12 %;
     - IPC 0.4605-0.4618 against 0.4454-0.4491, −3.0 %.
   - **Not wrong-path fetch.** Mispredicts are equal: −1.8 % in (c).
   - **The extra misses carry the slowdown.** Fetch-empty cycles rise by 82 per 1,000 instructions, while total cycles
     rise by 70 per 1,000 instructions (from the IPCs). That is about 24 cycles for each of the 3.4 extra misses per
     1,000 instructions.
   - **perl's own cost.** Lifetime-table walks inside perl are 199/s in (b), about 2 per tick, and 0.8/s in (c). At
     the 11-15 cycles each that ev30 reads, they are far too small to offset.
   - **The cause is still open.** HPMx (the (c) kernel with Sstc off) times like (b), so the misses follow the timer
     path and not the kernel image. At 100 Hz, the extra ~38,000 misses/s are ~380 per tick if they are tick-bound.
     Whether they are tick-bound, or bound to perl's own native time reads, is not measured.
   - **Not a core mechanism (the rtl lane, sim, capstone-ariane sstci 4a07156ae, pre-registered at cafdac8e6).**
     - The setup: eb0eed044, with U running straight-line code of 24 or 40 KiB, and S re-arming the timer (B) by ecall to
       M or (C) by csrw stimecmp. Arm (F) is C plus B's two namespace-key edges, done from S.
     - Per tick above no timer, at 40 KiB: B 1.14, C 0.94, F 1.03 L1I misses. At 24 KiB every arm is under 0.2.
     - Silicon's difference is about 380 per tick, two orders of magnitude more. So the timer re-arm path does not by
       itself evict or invalidate the I$.
     - From source: I$ invalidation comes only from fence.i or the I$ enable's rising edge, and ITLB flushes only from
       sfence.vma. None is on either timer path.
   - **Not the kernel's tick path either.** Over pass D's busy1 window (the 113 s shell loop before perl, ~11,350
     ticks), (c) takes FEWER L1I misses than (b): 14.78 M and 14.80 M against 15.93 M and 15.93 M. The hash loop after
     perl is also lower in (c). If the tick path itself added ~380 misses per tick, that loop would show +4.3 M. The
     extra misses are perl's alone.
   - **Still open, two branches:** the tick evicts perl's near-capacity working set differently, or perl itself
     executes differently under (c). A kernel-side bracket (L1I misses at IRQ entry and exit) separates them.

10. **Pass E, the interrupt bracket (Amendment 9, adf9350bf844).**
   - Run: irqbE-b3-20261203T1242, board 3, eb0eed044, IRQBb, IRQBc, IRQBb, IRQBc, all READ. Uarts 901af094ce335bf3,
     67e916e10c2bbfcc, c1fb2b95429daa65 and 8ea0edc5c04bf321. Every boot printed 5 named IRQHPM lines with n rising.
   - Window: perl's heartbeat pair, about 520..643 s (122.2 s), with 12,236-12,238 interrupts in each boot (100.1/s).
   - Means of two boots per configuration (L1I misses are ev1, h6 in the bracket):

| | (b) SBI timer path | (c) Sstc | (c) − (b) |
|---|---|---|---|
| L1I misses, whole window | 8,874,178 (6.23/ki) | 11,510,662 (8.24/ki) | +2,636,484 (+2.00/ki) |
| L1I misses inside interrupt handling | 50.2 per interrupt | 36.8 per interrupt | −13.4 per interrupt |
| L1I misses outside it | 8,260,032 | 11,060,614 | +2,800,582 |
| cycles inside interrupt handling | 7,892 per interrupt | 5,934 per interrupt | −1,958 (the M round trip) |

   - **E2 holds.** Per interrupt, (c) − (b) is −13.4 (under +50), and the outside-handler share carries 106 % of the
     excess. **E1 is refuted.**
   - **E0 misses on the low side:** +2.00/ki against the band +2.5 to +4.5. Passes C and D read +3.4/ki. The excess is
     smaller in this pair, though in the same direction in all four boots.
   - **So the extra misses are not taken in the kernel's tick path.** Under (c), perl's own user-mode execution, after
     each return, misses the I-cache more. The handler itself is cheaper and misses less under (c).
   - **What would cause it is not measured.** Two candidates remain: a different eviction pattern of perl's
     near-capacity working set, or a different execution of perl itself (instret over the same 122 s is 1.1-1.6 %
     lower in (c), as the lower IPC implies).
   - Separating them needs user-mode sampling (PC or I-side by address), which no instrument here has.

## What it means

- **On Full, the kernel writing stimecmp itself makes four of five stages 1.3-1.6 % faster.** perlbench is 2.3-3.0 %
  slower.
- **The perlbench slowdown follows the timer path, not the DTB.** HPMx times like (b).
- **Inside perl, (c) takes 30-54 % more L1I demand misses, and they account for its lower IPC** (items 9-10). They
  are taken in perl's own user-mode execution, not in the interrupt handler (pass E). The core's re-arm path is
  excluded in simulation. What raises them is open.
- **Not tested: perlbench's 4.1 % placement band** (measurements doc) might share an instruction-side cause. It has
  been attributed only by suspicion to BHT/BTB aliasing.
- **Geomean over the five stages:** (c)/(b) −0.54 % and (c)/(a) −1.49 % against the campaign's Full. On Plain the same
  configurations read −1.34 % for (c)/(a) (b5b2-sstc-plain).
  - So Sstc with the time CSR is not against Full on these stages.
  - Adopting it is the lead's call, for both arms, together with the one-pass CREVOKE that this seal also carries.

## Does not establish

- Gcc, imagick and x264, which were not run.
- The per-miss costs. No counter here attributes cycles to ITLB or L1I misses.
- Whether the stage window's extra ITLB and L1I misses are perl's own, and why the tick path would change them.
- Plain's counters. The HPM images are Full-only.
